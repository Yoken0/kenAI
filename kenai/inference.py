"""Load checkpoints for serving and generate text from them."""

import threading
import time

import torch

from .model import GPT, GPTConfig
from .tokenizer import load_tokenizer


class ModelCache:
    """Load each checkpoint once, and again whenever its file is replaced.

    Training replaces best.pt atomically, so a server or playground that is
    left running always uses the latest improved weights.
    """

    def __init__(self, paths, device):
        self.paths = {str(path): path for path in paths}
        self.device = device
        self.loaded = {}
        self.lock = threading.Lock()

    def get(self, key):
        path = self.paths[key]
        modified = path.stat().st_mtime
        cached = self.loaded.get(key)
        if cached and cached["modified"] == modified:
            return cached
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        model = GPT(GPTConfig(**checkpoint["config"]))
        model.load_state_dict(checkpoint["model"])
        model.to(self.device).eval()
        entry = {
            "model": model, "tokenizer": load_tokenizer(checkpoint["tokenizer"]), "modified": modified,
            "step": checkpoint["step"], "validation_loss": checkpoint.get("best_validation_loss"),
            "parameters": model.num_parameters(), "path": str(path),
        }
        self.loaded[key] = entry
        return entry

    def sample(self, entry, prompt_ids, max_tokens, temperature, top_k, seed=None, stop_ids=None):
        """Return (new token IDs, seconds). Callers hold self.lock."""
        if seed is not None:
            torch.manual_seed(seed)
        started = time.monotonic()
        idx = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        output = entry["model"].generate(idx, max_tokens, temperature, top_k, stop_ids=stop_ids)[0].tolist()
        return output[len(prompt_ids):], round(time.monotonic() - started, 3)

    def generate(self, key, prompt, tokens, temperature, top_k, seed):
        """Continue plain text (used by the playground)."""
        with self.lock:  # one generation at a time keeps CPU use predictable
            entry = self.get(key)
            tokenizer = entry["tokenizer"]
            if hasattr(tokenizer, "end_of_text_id"):
                prompt_ids = tokenizer.encode(prompt) if prompt else [tokenizer.end_of_text_id]
            else:
                prompt_ids = tokenizer.encode(prompt or "\n")
            new_ids, seconds = self.sample(entry, prompt_ids, tokens, temperature, top_k, seed)
            return {
                "continuation": tokenizer.decode(new_ids), "step": entry["step"],
                "validation_loss": entry["validation_loss"], "parameters": entry["parameters"], "seconds": seconds,
            }
