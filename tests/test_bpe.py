"""Checks for the byte-level BPE tokenizer, token datasets, and BPE training."""

import argparse
from contextlib import redirect_stdout
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from kenai import generate
from kenai.bpe import BPETokenizer
from kenai.dataset import build
from kenai.model import GPT, GPTConfig
from kenai.tokenizer import CharTokenizer, load_tokenizer
from kenai.train import PRESETS, learning_rate_at, train

CORPUS = (
    "The cat sat on the mat. The dog sat on the log. "
    "Then the cat and the dog sat together in the sun.\n"
) * 20


class BPETokenizerTests(unittest.TestCase):
    def test_round_trips_any_text_including_unseen_characters(self) -> None:
        tokenizer = BPETokenizer.train([CORPUS], vocab_size=300)
        for text in [CORPUS, "", "café ünïcode 😀 日本語", "x_y  \t\n\n  12345 it's", "\x00￿"]:
            with self.subTest(text=text[:20]):
                self.assertEqual(tokenizer.decode(tokenizer.encode(text)), text)

    def test_learns_frequent_merges_and_compresses(self) -> None:
        tokenizer = BPETokenizer.train([CORPUS], vocab_size=300)
        self.assertLessEqual(tokenizer.vocab_size, 300)
        self.assertLess(len(tokenizer.encode(CORPUS)), len(CORPUS.encode("utf-8")) / 3)
        learned = {tokenizer.decode([i]) for i in range(256, 256 + len(tokenizer.merges))}
        self.assertIn(" the", learned)
        # Merges never cross the chunk boundary between words.
        self.assertFalse(any(" " in token.strip() for token in learned))

    def test_training_is_deterministic_and_matches_encoding(self) -> None:
        first = BPETokenizer.train([CORPUS], vocab_size=320)
        second = BPETokenizer.train([CORPUS], vocab_size=320)
        self.assertEqual(first.merges, second.merges)
        # Each learned token, encoded as text, must come back as that one token.
        for token_id in range(256, 256 + len(first.merges)):
            text = first.decode([token_id])
            if len(first._regex.findall(text)) == 1:
                self.assertEqual(first.encode(text), [token_id])

    def test_saved_tokenizer_round_trip_and_dispatch(self) -> None:
        tokenizer = BPETokenizer.train([CORPUS], vocab_size=280)
        saved = json.loads(json.dumps(tokenizer.to_dict()))
        loaded = load_tokenizer(saved)
        self.assertIsInstance(loaded, BPETokenizer)
        self.assertEqual(loaded.encode(CORPUS), tokenizer.encode(CORPUS))
        self.assertIsInstance(load_tokenizer(CharTokenizer.from_text("ab").to_dict()), CharTokenizer)
        with self.assertRaisesRegex(ValueError, "Invalid BPE merge"):
            BPETokenizer.from_dict({"type": "bpe", "merges": [[0, 999]]})

    def test_end_of_text_is_a_separate_token(self) -> None:
        tokenizer = BPETokenizer.train([CORPUS], vocab_size=270)
        self.assertEqual(tokenizer.end_of_text_id, tokenizer.vocab_size - 1)
        self.assertNotIn(tokenizer.end_of_text_id, tokenizer.encode("<|endoftext|>"))
        self.assertEqual(tokenizer.decode([tokenizer.end_of_text_id]), "<|endoftext|>")
        with self.assertRaisesRegex(ValueError, "Invalid BPE token"):
            tokenizer.decode([tokenizer.vocab_size])


class LearningRateTests(unittest.TestCase):
    def test_warmup_then_cosine_decay(self) -> None:
        self.assertAlmostEqual(learning_rate_at(0, 1.0, "cosine", 10, 110), 0.1)
        self.assertAlmostEqual(learning_rate_at(9, 1.0, "cosine", 10, 110), 1.0)
        self.assertAlmostEqual(learning_rate_at(10, 1.0, "cosine", 10, 110), 1.0)
        self.assertAlmostEqual(learning_rate_at(60, 1.0, "cosine", 10, 110), 0.55)
        self.assertAlmostEqual(learning_rate_at(110, 1.0, "cosine", 10, 110), 0.1)
        self.assertEqual(learning_rate_at(50, 0.3, "constant", 0, 100), 0.3)
        self.assertTrue(math.isclose(learning_rate_at(500, 1.0, "cosine", 10, 110), 0.1))

    def test_warmup_stable_decay(self) -> None:
        # 100 steps, final 20% decays linearly from 1.0 to 0.1.
        self.assertAlmostEqual(learning_rate_at(4, 1.0, "wsd", 5, 100), 1.0)
        self.assertAlmostEqual(learning_rate_at(50, 1.0, "wsd", 5, 100), 1.0)
        self.assertAlmostEqual(learning_rate_at(79, 1.0, "wsd", 5, 100), 1.0)
        self.assertAlmostEqual(learning_rate_at(90, 1.0, "wsd", 5, 100), 0.55)
        self.assertAlmostEqual(learning_rate_at(100, 1.0, "wsd", 5, 100), 0.1)
        # Extending the run during the stable phase leaves the rate unchanged.
        self.assertEqual(learning_rate_at(50, 1.0, "wsd", 5, 100), learning_rate_at(50, 1.0, "wsd", 5, 200))


class TokenDatasetTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        documents = self.root / "docs"
        documents.mkdir()
        for index in range(12):
            (documents / f"{index:02d}.txt").write_text(f"Document {index}. " + CORPUS[: 400 + index * 10], encoding="utf-8")
        self.dataset = self.root / "tokens"
        args = argparse.Namespace(
            parquet=None, text=[documents], out=self.dataset, vocab_size=300, max_chars=10**9,
            min_chars=1, validation_docs=3, tokenizer_sample_chars=2000, workers=1,
        )
        with redirect_stdout(io.StringIO()):
            self.meta = build(args)

    def test_dataset_holds_out_whole_documents(self) -> None:
        self.assertEqual(self.meta["documents"], {"train": 9, "validation": 3})
        tokenizer = load_tokenizer(self.meta["tokenizer"])
        validation = np.fromfile(self.dataset / "validation.bin", dtype=np.uint16).tolist()
        self.assertEqual(validation.count(tokenizer.end_of_text_id), 3)
        text = tokenizer.decode(validation)
        self.assertTrue(text.startswith("Document 0."))
        self.assertIn("Document 2.", text)
        self.assertNotIn("Document 3.", text)
        self.assertEqual(len(validation), self.meta["tokens"]["validation"])
        # Every training document is written once, including the tokenizer sample.
        train = tokenizer.decode(np.fromfile(self.dataset / "train.bin", dtype=np.uint16).tolist())
        for index in range(3, 12):
            self.assertEqual(train.count(f"Document {index}."), 1)
        self.assertNotIn("Document 0.", train)

    def test_train_resume_and_generate_from_token_dataset(self) -> None:
        tiny = dict(block_size=8, n_embd=16, n_head=4, n_layer=1, tie_weights=True, fused_attention=True)
        args = argparse.Namespace(
            data=self.dataset, out=self.root / "run", preset=None, steps=4, batch_size=2,
            block_size=None, learning_rate=0.003, eval_every=2, eval_batches=1, seed=5,
            device="cpu", threads=1, resume=None, dropout=0.2, lr_schedule="cosine", warmup_steps=2,
            decay_fraction=None, precision="bf16",
        )
        with patch.dict(PRESETS, {"starter": tiny}), redirect_stdout(io.StringIO()):
            train(args)
        checkpoint_path = self.root / "run" / "latest.pt"
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        self.assertEqual(checkpoint["config"]["dropout"], 0.2)
        self.assertEqual(checkpoint["config"]["vocab_size"], self.meta["vocab_size"])
        self.assertEqual(checkpoint["training"]["lr_schedule"], "cosine")
        self.assertEqual(checkpoint["training"]["precision"], "bf16")
        self.assertTrue(checkpoint["config"]["tie_weights"])
        restored = GPT(GPTConfig(**checkpoint["config"]))
        restored.load_state_dict(checkpoint["model"])
        self.assertIs(restored.lm_head.weight, restored.token_embedding.weight)
        metrics = [json.loads(line) for line in (self.root / "run" / "metrics.jsonl").read_text().splitlines()]
        self.assertLess(metrics[-1]["learning_rate"], 0.003)

        resume = argparse.Namespace(**{**vars(args), "data": None, "out": checkpoint_path.parent,
                                       "resume": checkpoint_path, "steps": 6, "dropout": None,
                                       "lr_schedule": None, "warmup_steps": None, "learning_rate": None,
                                       "batch_size": None, "seed": None})
        with redirect_stdout(io.StringIO()):
            train(resume)
        self.assertEqual(torch.load(checkpoint_path, weights_only=True)["step"], 6)
        with self.assertRaisesRegex(ValueError, "keeps its dropout"):
            train(argparse.Namespace(**{**vars(resume), "steps": 8, "dropout": 0.0}))

        for prompt in ["The cat", ""]:
            with redirect_stdout(io.StringIO()) as output, patch(
                "sys.argv",
                ["kenai.generate", "--checkpoint", str(checkpoint_path), "--prompt", prompt,
                 "--tokens", "5", "--device", "cpu", "--threads", "1"],
            ):
                generate.main()
            self.assertTrue(output.getvalue().startswith(prompt))


if __name__ == "__main__":
    unittest.main()
