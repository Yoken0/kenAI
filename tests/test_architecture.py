"""Checks for the optional architecture choices, cached generation, and special tokens."""

import unittest

import torch

from kenai.bpe import BPETokenizer
from kenai.model import GPT, GPTConfig

VARIANTS = [
    {},
    {"positions": "rope"},
    {"norm": "rmsnorm"},
    {"mlp": "swiglu"},
    {"positions": "rope", "norm": "rmsnorm", "mlp": "swiglu", "tie_weights": True},
]


def build(fused=False, **options):
    config = GPTConfig(vocab_size=50, block_size=24, n_embd=32, n_head=4, n_layer=2, dropout=0.0,
                       fused_attention=fused, **options)
    return GPT(config).eval()


class ArchitectureTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)

    def test_cached_logits_match_full_forward(self) -> None:
        for options in VARIANTS:
            for fused in (False, True):
                with self.subTest(options=options, fused=fused):
                    model = build(fused, **options)
                    x = torch.randint(0, 50, (2, 18))
                    full = model(x)[0][:, -1]
                    logits, past = model.forward_cached(x[:, :5])
                    for i in range(5, 18):
                        logits, past = model.forward_cached(x[:, i:i + 1], past)
                    torch.testing.assert_close(logits, full, rtol=0, atol=1e-5)

    def test_later_tokens_do_not_change_earlier_predictions(self) -> None:
        for options in VARIANTS:
            with self.subTest(options=options):
                model = build(**options)
                x = torch.randint(0, 50, (1, 20))
                changed = x.clone()
                changed[0, 12] = (changed[0, 12] + 1) % 50
                torch.testing.assert_close(model(x)[0][:, :12], model(changed)[0][:, :12])

    def test_greedy_generation_past_the_window_matches_uncached(self) -> None:
        for options in VARIANTS:
            with self.subTest(options=options):
                model = build(**options)
                prompt = torch.randint(0, 50, (1, 4))
                output = model.generate(prompt, 40, temperature=1.0, top_k=1)
                reference = prompt
                for _ in range(40):
                    window = reference[:, -model.config.block_size:]
                    reference = torch.cat((reference, model(window)[0][:, -1].argmax(-1, keepdim=True)), dim=1)
                self.assertTrue(torch.equal(output, reference))

    def test_generation_stops_at_stop_token(self) -> None:
        model = build()
        prompt = torch.randint(0, 50, (1, 3))
        first = model.generate(prompt, 1, temperature=1.0, top_k=1)[0, -1].item()
        output = model.generate(prompt, 30, temperature=1.0, top_k=1, stop_ids=[first])
        self.assertEqual(output.shape[1], 4)

    def test_variant_sizes_and_defaults(self) -> None:
        default = build()
        self.assertTrue(hasattr(default, "position_embedding"))
        self.assertFalse(hasattr(build(positions="rope"), "position_embedding"))
        # SwiGLU at width 512 holds about as many weights as the 4x GELU layer.
        wide = dict(vocab_size=10, block_size=8, n_embd=512, n_head=8, n_layer=1)
        gelu = GPT(GPTConfig(**wide)).blocks[0].feedforward
        swiglu = GPT(GPTConfig(**wide, mlp="swiglu")).blocks[0].feedforward
        count = lambda module: sum(p.numel() for p in module.parameters())
        self.assertLess(abs(count(swiglu) - count(gelu)) / count(gelu), 0.03)
        with self.assertRaises(ValueError):
            GPTConfig(vocab_size=10, positions="alibi")
        with self.assertRaises(ValueError):
            GPTConfig(vocab_size=10, n_embd=12, n_head=4, positions="rope")  # odd head size


class SpecialTokenTests(unittest.TestCase):
    def test_special_tokens_extend_vocabulary_without_changing_ids(self) -> None:
        base = BPETokenizer.train(["the cat sat on the mat " * 20], vocab_size=280)
        extended = base.with_special_tokens(["<|user|>", "<|end|>"])
        self.assertEqual(extended.vocab_size, base.vocab_size + 2)
        self.assertEqual(extended.encode("the cat"), base.encode("the cat"))
        self.assertEqual(extended.end_of_text_id, base.end_of_text_id)
        user = extended.special_id("<|user|>")
        self.assertEqual(extended.decode([user]), "<|user|>")
        self.assertNotIn(user, extended.encode("<|user|>"))
        reloaded = BPETokenizer.from_dict(extended.to_dict())
        self.assertEqual(reloaded.special_id("<|end|>"), extended.special_id("<|end|>"))
        with self.assertRaises(KeyError):
            base.special_id("<|user|>")


if __name__ == "__main__":
    unittest.main()
