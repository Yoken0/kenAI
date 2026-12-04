"""Time training steps for a saved run under different speed settings.

Loads the checkpoint, then runs a few warm-up steps and a timed stretch for
each combination of precision (fp32, tf32, bf16) and attention (explicit,
fused). Nothing is saved; the checkpoint is only read.

    python -m kenai.bench runs/fineweb-medium/latest.pt --steps 60
"""

import argparse
import itertools
import time
from pathlib import Path

import torch

from .model import GPT, GPTConfig
from .train import autocast, get_batch, load_corpus


def time_steps(checkpoint, splits, precision, fused, steps, warmup, batch_size):
    torch.backends.cuda.matmul.allow_tf32 = precision == "tf32"
    torch.backends.cudnn.allow_tf32 = precision == "tf32"
    config = GPTConfig(**{**checkpoint["config"], "fused_attention": fused})
    model = GPT(config).cuda()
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
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--warmup", type=int, default=10)
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    _, splits, _, _ = load_corpus(Path(checkpoint["data_path"]), checkpoint["tokenizer"], checkpoint["data_sha256"])
    batch_size = checkpoint["training"]["batch_size"]
    print(f"{torch.cuda.get_device_name(0)} | batch {batch_size} | context {checkpoint['config']['block_size']}")
    for precision, fused in itertools.product(["fp32", "tf32", "bf16"], [False, True]):
        seconds, memory, loss = time_steps(checkpoint, splits, precision, fused, args.steps, args.warmup, batch_size)
        print(f"{precision:5s} fused={fused!s:5s} | {seconds * 1000:7.1f} ms/step | peak {memory:.2f} GiB | loss {loss:.3f}", flush=True)


if __name__ == "__main__":
    main()
