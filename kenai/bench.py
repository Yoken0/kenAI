"""Time training steps for a saved run under different speed settings.

Loads the checkpoint, then runs a few warm-up steps and a timed stretch for
each combination of precision (fp32, tf32, bf16) and attention (explicit,
fused). Nothing is saved; the checkpoint is only read.

    python -m kenai.bench runs/fineweb-medium/latest.pt --steps 60

A preset can be timed from random weights instead, for planning a new run:

    python -m kenai.bench --preset medium-modern --data data/fineweb-edu-2files --batch-size 32
"""

import argparse
import itertools
import time
from pathlib import Path

import torch

from .model import GPT, GPTConfig
from .train import PRESETS, autocast, get_batch, load_corpus


def time_steps(checkpoint, splits, precision, fused, steps, warmup, batch_size):
    torch.backends.cuda.matmul.allow_tf32 = precision == "tf32"
    torch.backends.cudnn.allow_tf32 = precision == "tf32"
    config = GPTConfig(**{**checkpoint["config"], "fused_attention": fused})
    model = GPT(config).cuda()
    if checkpoint.get("model"):
        model.load_state_dict(checkpoint["model"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-6, weight_decay=0.01)
    generator = torch.Generator().manual_seed(0)
    amp = "bf16" if precision == "bf16" else "fp32"
    model.train()
    for index in range(warmup + steps):
        if index == warmup:
            torch.cuda.synchronize()
            started = time.perf_counter()
        x, y = get_batch(splits["train"], config.block_size, batch_size, "cuda", generator)
        optimizer.zero_grad(set_to_none=True)
        with autocast("cuda", amp):
            _, loss = model(x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    torch.cuda.synchronize()
    seconds = (time.perf_counter() - started) / steps
    memory = torch.cuda.max_memory_allocated() / 2**30
    del model, optimizer
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    return seconds, memory, loss.item()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, nargs="?", help="Saved run to time (or use --preset and --data)")
    parser.add_argument("--preset", choices=PRESETS, help="Time this preset from random weights")
    parser.add_argument("--data", type=Path, help="Dataset for --preset")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size for --preset (default: 32)")
    parser.add_argument("--precision", choices=["fp32", "tf32", "bf16"], action="append",
                        help="Only these precisions (repeatable; default: all)")
    parser.add_argument("--attention", choices=["explicit", "fused"], action="append",
                        help="Only these attention kinds (repeatable; default: both)")
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--warmup", type=int, default=10)
    args = parser.parse_args()
    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        _, splits, _, _ = load_corpus(Path(checkpoint["data_path"]), checkpoint["tokenizer"], checkpoint["data_sha256"])
        batch_size = checkpoint["training"]["batch_size"]
    elif args.preset and args.data:
        tokenizer, splits, _, _ = load_corpus(args.data, None)
        checkpoint = {"config": {"vocab_size": tokenizer.vocab_size, "dropout": 0.0, **PRESETS[args.preset]}}
        batch_size = args.batch_size
    else:
        parser.error("give a checkpoint, or --preset and --data")
    print(f"{torch.cuda.get_device_name(0)} | batch {batch_size} | context {checkpoint['config']['block_size']}"
          + (f" | preset {args.preset}" if args.preset and not args.checkpoint else ""))
    precisions = args.precision or ["fp32", "tf32", "bf16"]
    attentions = [kind == "fused" for kind in (args.attention or ["explicit", "fused"])]
    for precision, fused in itertools.product(precisions, attentions):
        seconds, memory, loss = time_steps(checkpoint, splits, precision, fused, args.steps, args.warmup, batch_size)
        print(f"{precision:5s} fused={fused!s:5s} | {seconds * 1000:7.1f} ms/step | peak {memory:.2f} GiB | loss {loss:.3f}", flush=True)


if __name__ == "__main__":
    main()
