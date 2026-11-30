"""Continue a prompt with weights that you trained yourself."""

import argparse
from pathlib import Path

from .inference import (
    DEFAULT_CHECKPOINT,
    DEFAULT_DEVICE,
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_SEED,
    DEFAULT_TEMPERATURE,
    DEFAULT_THREADS,
    DEFAULT_TOP_K,
    GenerationRequest,
    InferenceEngine,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument(
        "--prompt",
        default="",
        help="Text to continue; use characters found in your corpus",
    )
    parser.add_argument(
        "--tokens",
        type=int,
        default=DEFAULT_MAX_NEW_TOKENS,
        help="New characters to generate",
    )
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "mps", "cuda"],
        default=DEFAULT_DEVICE,
    )
    parser.add_argument("--threads", type=int, default=DEFAULT_THREADS)
    args = parser.parse_args()
    try:
        engine = InferenceEngine.from_checkpoint(
            args.checkpoint,
            device=args.device,
            threads=args.threads,
        )
        request = GenerationRequest(
            prompt=args.prompt,
            max_new_tokens=args.tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            seed=args.seed,
        )
        result = engine.generate(request)
        print(result.text)
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(2, f"Generation error: {exc}\n")


if __name__ == "__main__":
    main()
