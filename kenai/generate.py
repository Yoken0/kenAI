"""Continue a prompt with weights that you trained yourself."""

import argparse
from pathlib import Path

import torch

from .model import GPT, GPTConfig
from .runtime import choose_device, configure_threads
from .tokenizer import load_tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/shakespeare/best.pt"))
    parser.add_argument("--prompt", default="", help="Text to continue. Character models need characters found in their corpus")
    parser.add_argument("--tokens", type=int, default=400, help="New tokens to generate (characters, or word pieces for BPE models)")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    try:
        configure_threads(args.threads)
        device = choose_device(args.device)
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        tokenizer = load_tokenizer(checkpoint["tokenizer"])
        model = GPT(GPTConfig(**checkpoint["config"]))
        model.load_state_dict(checkpoint["model"])
        model.to(device).eval()
        torch.manual_seed(args.seed)
        if hasattr(tokenizer, "end_of_text_id"):
            # BPE: an empty prompt starts a fresh document after an end-of-text marker.
            prompt_ids = tokenizer.encode(args.prompt) if args.prompt else [tokenizer.end_of_text_id]
        else:
            prompt = args.prompt or ("\n" if "\n" in tokenizer.chars else tokenizer.chars[0])
            prompt_ids = tokenizer.encode(prompt)
        tokens = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        result = model.generate(tokens, args.tokens, args.temperature, args.top_k)
        ids = result[0].tolist()
        if hasattr(tokenizer, "end_of_text_id") and not args.prompt:
            ids = ids[1:]
        print(tokenizer.decode(ids))
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(2, f"Generation error: {exc}\n")


if __name__ == "__main__":
    main()
