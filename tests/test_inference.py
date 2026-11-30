"""Tests for the shared inference engine and compatible generation CLI."""

from dataclasses import asdict
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from kenai import generate
from kenai.inference import (
    CheckpointError,
    GenerationRequest,
    InferenceEngine,
    UnsupportedCharactersError,
)
from kenai.model import GPT, GPTConfig
from kenai.tokenizer import CharTokenizer


def save_tiny_checkpoint(
    path: Path,
    *,
    chars: str = "abc\n",
    block_size: int = 8,
    step: int | None = 12,
    extra_keys: dict | None = None,
    overrides: dict | None = None,
) -> Path:
    tokenizer = CharTokenizer.from_text(chars)
    config = GPTConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=block_size,
        n_embd=16,
        n_head=4,
        n_layer=1,
        dropout=0.1,
    )
    torch.manual_seed(99)
    model = GPT(config)
    payload: dict = {
        "format_version": 1,
        "config": asdict(config),
        "tokenizer": tokenizer.to_dict(),
        "model": model.state_dict(),
        "optimizer": {"state": {}, "param_groups": []},
        "step": step,
    }
    if extra_keys:
        payload.update(extra_keys)
    if overrides:
        payload.update(overrides)
    torch.save(payload, path)
    return path


class InferenceEngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.original_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls) -> None:
        torch.set_num_threads(cls.original_threads)

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def test_load_once_metadata_and_fixed_seed_cpu_repeatability(self) -> None:
        checkpoint_path = save_tiny_checkpoint(self.root / "tiny.pt", step=15)
        engine = InferenceEngine.from_checkpoint(checkpoint_path, device="cpu", threads=1)

        self.assertFalse(engine.model.training)
        self.assertEqual(engine.metadata.checkpoint_label, "tiny.pt")
        self.assertEqual(engine.metadata.step, 15)
        self.assertEqual(engine.metadata.block_size, 8)
        self.assertEqual(engine.metadata.vocab_size, 4)
        self.assertEqual(engine.metadata.device, "cpu")
        self.assertGreater(engine.metadata.num_parameters, 0)

        with patch("kenai.inference.torch.load", side_effect=AssertionError("reloaded!")):
            first = engine.generate(
                GenerationRequest(
                    prompt="ab",
                    max_new_tokens=12,
                    temperature=0.8,
                    top_k=3,
                    seed=1337,
                )
            )
            second = engine.generate(
                prompt="ab",
                max_new_tokens=12,
                temperature=0.8,
                top_k=3,
                seed=1337,
            )
            all_chars = engine.generate(
                prompt="ab",
                max_new_tokens=6,
                temperature=1.0,
                top_k=None,
                seed=1337,
            )

        self.assertEqual(first.prompt, "ab")
        self.assertEqual(first.effective_prompt, "ab")
        self.assertEqual(first.text, first.effective_prompt + first.completion)
        self.assertEqual(first.generated_characters, 12)
        self.assertEqual(len(first.completion), 12)
        self.assertEqual(first.text, second.text)
        self.assertEqual(first.completion, second.completion)
        self.assertEqual(all_chars.generated_characters, 6)
        self.assertGreaterEqual(first.elapsed_seconds, 0.0)

        payload = first.to_dict()
        self.assertEqual(payload["model"]["checkpoint_label"], "tiny.pt")
        self.assertEqual(payload["model"]["step"], 15)
        self.assertEqual(payload["model"]["device"], "cpu")
        self.assertEqual(payload["settings"]["top_k"], 3)

    def test_empty_prompt_fallback_with_and_without_newline(self) -> None:
        with_newline = InferenceEngine.from_checkpoint(
            save_tiny_checkpoint(self.root / "nl.pt", chars="abc\n"),
            device="cpu",
            threads=1,
        )
        res_nl = with_newline.generate(prompt="", max_new_tokens=5, seed=7)
        self.assertEqual(res_nl.prompt, "")
        self.assertEqual(res_nl.effective_prompt, "\n")
        self.assertEqual(res_nl.text, "\n" + res_nl.completion)
        self.assertEqual(res_nl.generated_characters, 5)

        without_newline = InferenceEngine.from_checkpoint(
            save_tiny_checkpoint(self.root / "no_nl.pt", chars="xyz"),
            device="cpu",
            threads=1,
        )
        res_first = without_newline.generate(prompt="", max_new_tokens=4, seed=7)
        self.assertEqual(res_first.prompt, "")
        self.assertEqual(res_first.effective_prompt, "x")
        self.assertEqual(res_first.text, "x" + res_first.completion)
        self.assertEqual(res_first.generated_characters, 4)

    def test_zero_characters_and_long_prompt_semantics(self) -> None:
        engine = InferenceEngine.from_checkpoint(
            save_tiny_checkpoint(self.root / "long.pt", chars="abcd\n", block_size=4),
            device="cpu",
            threads=1,
        )
        zero = engine.generate(prompt="abc", max_new_tokens=0, seed=1)
        self.assertEqual(zero.completion, "")
        self.assertEqual(zero.text, "abc")
        self.assertEqual(zero.generated_characters, 0)

        long_prompt = "abcdabcdab"
        long_result = engine.generate(prompt=long_prompt, max_new_tokens=6, seed=1)
        self.assertTrue(long_result.text.startswith(long_prompt))
        self.assertEqual(long_result.effective_prompt, long_prompt)
        self.assertEqual(long_result.generated_characters, 6)
        self.assertEqual(len(long_result.text), len(long_prompt) + 6)

    def test_unknown_characters_raise_structured_error(self) -> None:
        engine = InferenceEngine.from_checkpoint(
            save_tiny_checkpoint(self.root / "vocab.pt", chars="abc\n"),
            device="cpu",
            threads=1,
        )
        with self.assertRaises(UnsupportedCharactersError) as ctx:
            engine.generate(prompt="a🙂z🙂", max_new_tokens=3)
        self.assertEqual(ctx.exception.characters, ["z", "🙂"])

    def test_invalid_checkpoints_fail_safely_with_weights_only(self) -> None:
        missing = self.root / "missing.pt"
        with self.assertRaises(CheckpointError):
            InferenceEngine.from_checkpoint(missing, device="cpu", threads=1)

        corrupt = self.root / "corrupt.pt"
        corrupt.write_bytes(b"not a torch checkpoint")
        with patch("kenai.inference.torch.load", wraps=torch.load) as mock_load:
            with self.assertRaises(CheckpointError):
                InferenceEngine.from_checkpoint(corrupt, device="cpu", threads=1)
            self.assertEqual(mock_load.call_count, 1)
            self.assertEqual(mock_load.call_args.kwargs.get("weights_only"), True)
            self.assertEqual(mock_load.call_args.kwargs.get("map_location"), "cpu")

        bad_version = save_tiny_checkpoint(
            self.root / "bad_version.pt", overrides={"format_version": 2}
        )
        with self.assertRaisesRegex(CheckpointError, "format_version"):
            InferenceEngine.from_checkpoint(bad_version, device="cpu", threads=1)

        vocab_mismatch = save_tiny_checkpoint(
            self.root / "vocab_mismatch.pt",
            overrides={
                "tokenizer": CharTokenizer.from_text("ab").to_dict(),
            },
        )
        with self.assertRaisesRegex(CheckpointError, "vocabulary size"):
            InferenceEngine.from_checkpoint(vocab_mismatch, device="cpu", threads=1)

        bad_weights = save_tiny_checkpoint(
            self.root / "bad_weights.pt",
            overrides={"model": {"unexpected": torch.zeros(2)}},
        )
        with self.assertRaisesRegex(CheckpointError, "incompatible"):
            InferenceEngine.from_checkpoint(bad_weights, device="cpu", threads=1)

        bad_step = save_tiny_checkpoint(
            self.root / "bad_step.pt",
            overrides={"step": -1},
        )
        with self.assertRaisesRegex(CheckpointError, "step"):
            InferenceEngine.from_checkpoint(bad_step, device="cpu", threads=1)

    def test_cli_compatibility(self) -> None:
        checkpoint_path = save_tiny_checkpoint(self.root / "cli.pt", chars="abc\n")
        engine = InferenceEngine.from_checkpoint(checkpoint_path, device="cpu", threads=1)
        expected = engine.generate(
            prompt="ab",
            max_new_tokens=5,
            temperature=0.8,
            top_k=2,
            seed=42,
        )

        stdout = io.StringIO()
        with patch("sys.stdout", stdout), patch(
            "sys.argv",
            [
                "kenai.generate",
                "--checkpoint",
                str(checkpoint_path),
                "--prompt",
                "ab",
                "--tokens",
                "5",
                "--temperature",
                "0.8",
                "--top-k",
                "2",
                "--seed",
                "42",
                "--device",
                "cpu",
                "--threads",
                "1",
            ],
        ):
            generate.main()
        self.assertEqual(stdout.getvalue(), expected.text + "\n")

        with self.assertRaises(SystemExit) as exit_ctx, patch("sys.stderr", io.StringIO()), patch(
            "sys.argv",
            [
                "kenai.generate",
                "--checkpoint",
                str(checkpoint_path),
                "--prompt",
                "z",
                "--device",
                "cpu",
                "--threads",
                "1",
            ],
        ):
            generate.main()
        self.assertEqual(exit_ctx.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
