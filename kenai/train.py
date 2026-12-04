"""Train a small GPT from random weights, or continue one of your checkpoints.

--data accepts a text file (character tokens) or a folder made by
`python -m kenai.dataset` (BPE tokens).
"""

import argparse
import contextlib
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import signal
import sys
import time

import numpy as np
import torch

from .model import GPT, GPTConfig
from .runtime import choose_device, configure_threads
from .tokenizer import CharTokenizer, load_tokenizer


PRESETS = {
    "starter": dict(block_size=128, n_embd=128, n_head=4, n_layer=4),
    "studio": dict(block_size=256, n_embd=256, n_head=8, n_layer=6),
    # For BPE token datasets: about 17M parameters with an 8K vocabulary.
    "base": dict(block_size=256, n_embd=384, n_head=6, n_layer=6),
    # About 36M parameters with an 8K vocabulary; input and output embeddings
    # share weights. Roughly 10,600 tokens/s on an M2 Pro at batch size 32.
    "medium": dict(block_size=256, n_embd=512, n_head=8, n_layer=10, tie_weights=True),
    # The same size with rotary positions, RMSNorm, and a SwiGLU feed-forward
    # layer, as used in most current open models. Compare against "medium"
    # at equal tokens before adopting it.
    "medium-modern": dict(block_size=256, n_embd=512, n_head=8, n_layer=10, tie_weights=True,
                          positions="rope", norm="rmsnorm", mlp="swiglu"),
}


def load_corpus(data_path, saved_tokenizer, expected_digest=None):
    """Return (tokenizer, splits, digest, unit) for a text file or token dataset folder.

    A folder made by `python -m kenai.dataset` holds BPE token IDs with
    separate held-out documents. A text file is tokenized by character and
    split 90/10.
    """
    if data_path.is_dir():
        meta = json.loads((data_path / "meta.json").read_text(encoding="utf-8"))
        if meta.get("dtype") != "uint16":
            raise ValueError("Token dataset must store uint16 IDs.")
        tokenizer = load_tokenizer(saved_tokenizer or meta["tokenizer"])
        splits = {}
        for name in ("train", "validation"):
            ids = np.memmap(data_path / f"{name}.bin", dtype=np.uint16, mode="r")
            if len(ids) != meta["tokens"][name]:
                raise ValueError(f"{name}.bin has {len(ids):,} tokens; meta.json expects {meta['tokens'][name]:,}.")
            splits[name] = ids
        digest = hashlib.sha256(json.dumps(meta["sha256"], sort_keys=True).encode("utf-8")).hexdigest()
        if expected_digest and digest != expected_digest:
            raise ValueError("Corpus changed since this checkpoint. Start a new run for new writing.")
        return tokenizer, splits, digest, "tokens"
    text = data_path.read_text(encoding="utf-8")
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    if expected_digest and digest != expected_digest:
        raise ValueError("Corpus changed since this checkpoint. Start a new run for new writing.")
    tokenizer = load_tokenizer(saved_tokenizer) if saved_tokenizer else CharTokenizer.from_text(text)
    tokens = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    boundary = int(0.9 * len(tokens))
    return tokenizer, {"train": tokens[:boundary], "validation": tokens[boundary:]}, digest, "characters"


def learning_rate_at(step, base, schedule, warmup_steps, total_steps, min_ratio=0.1, decay_fraction=0.2):
    """Learning rate for one step, after a linear warmup.

    constant: stay at base.
    cosine:   decay along a cosine to min_ratio * base by total_steps.
    wsd:      warmup-stable-decay. Hold base, then decay linearly to
              min_ratio * base over the final decay_fraction of the steps.
              Extending a run during the stable phase changes nothing
              already trained, unlike stretching a cosine.
    """
    if step < warmup_steps:
        return base * (step + 1) / warmup_steps
    if schedule == "constant":
        return base
    if schedule == "wsd":
        decay_steps = max(1, int(decay_fraction * total_steps))
        decay_start = total_steps - decay_steps
        if step < decay_start:
            return base
        progress = min(1.0, (step - decay_start) / decay_steps)
        return base * (1 - (1 - min_ratio) * progress)
    progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
    return base * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress)))


def get_batch(data, block_size, batch_size, device, generator):
    # y is x shifted one token ahead: every position predicts the next one.
    starts = torch.randint(len(data) - block_size, (batch_size,), generator=generator)
    if isinstance(data, np.ndarray):
        # Token files are read from disk on demand rather than copied into memory.
        windows = np.stack([data[i:i + block_size + 1] for i in starts.tolist()]).astype(np.int64)
        batch = torch.from_numpy(windows)
        return batch[:, :-1].to(device), batch[:, 1:].to(device)
    x = torch.stack([data[i:i + block_size] for i in starts])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in starts])
    return x.to(device).long(), y.to(device).long()


def autocast(device, precision):
    """bf16 runs matrix math in 16-bit on the GPU; weights and optimizer stay 32-bit."""
    if precision == "bf16":
        return torch.autocast(device_type=device, dtype=torch.bfloat16)
    return contextlib.nullcontext()


@torch.no_grad()
def evaluate(model, splits, batch_size, device, batches, seed, precision="fp32"):
    model.eval()
    # Fixed held-out windows make loss at different steps comparable.
    generator = torch.Generator().manual_seed(seed)
    losses = {}
    for name, data in splits.items():
        total = 0.0
        for _ in range(batches):
            x, y = get_batch(data, model.config.block_size, batch_size, device, generator)
            with autocast(device, precision):
                _, loss = model(x, y)
            total += loss.float().item()
        losses[name] = total / batches
    model.train()
    return losses


def on_cpu(value):
    """Keep checkpoint tensors portable across CPU, Apple GPU, and CUDA."""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: on_cpu(item) for key, item in value.items()}
    if isinstance(value, list):
        return [on_cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(on_cpu(item) for item in value)
    return value


def save_checkpoint(path, payload):
    temporary = path.with_suffix(".tmp")
    torch.save(on_cpu(payload), temporary)
    temporary.replace(path)


def train(args):
    configure_threads(args.threads)
    device = choose_device(args.device)
    if args.steps < 1 or args.eval_every < 1 or args.eval_batches < 1:
        raise ValueError("steps, eval-every, and eval-batches must be positive")
    checkpoint = None
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True)
        if args.preset or args.block_size is not None:
            raise ValueError("A resumed model keeps its architecture; omit --preset and --block-size.")
    data_path = args.data or Path(checkpoint["data_path"] if checkpoint else "data/shakespeare.txt")
    dropout = getattr(args, "dropout", None)
    if checkpoint and dropout is not None:
        raise ValueError("A resumed model keeps its dropout; omit --dropout.")
    tokenizer, splits, digest, unit = load_corpus(
        data_path, checkpoint["tokenizer"] if checkpoint else None, checkpoint["data_sha256"] if checkpoint else None
    )
    if checkpoint:
        config = GPTConfig(**checkpoint["config"])
    else:
        settings = PRESETS[args.preset or "starter"].copy()
        if args.block_size is not None:
            settings["block_size"] = args.block_size
        if dropout is not None:
            settings["dropout"] = dropout
        config = GPTConfig(vocab_size=tokenizer.vocab_size, **settings)
    attention = getattr(args, "attention", None)
    if attention:
        # Same math and weights either way, so this may change between resumes.
        config.fused_attention = attention == "fused"
    if device == "cuda":
        # Let any matmul left in fp32 use TF32 tensor cores (Ampere and newer).
        torch.backends.cuda.matmul.allow_tf32 = True
    if min(len(part) for part in splits.values()) <= config.block_size:
        raise ValueError(f"Need more text for training and validation with context {config.block_size}. Add text or lower --block-size.")
    previous = checkpoint["training"] if checkpoint else {}
    seed = args.seed if args.seed is not None else previous.get("seed", 1337)
    batch_size = args.batch_size if args.batch_size is not None else previous.get("batch_size", 16)
    learning_rate = args.learning_rate if args.learning_rate is not None else previous.get("learning_rate", 3e-4)
    schedule = getattr(args, "lr_schedule", None) or previous.get("lr_schedule", "constant")
    warmup_steps = getattr(args, "warmup_steps", None)
    warmup_steps = warmup_steps if warmup_steps is not None else previous.get("warmup_steps", 0)
    if batch_size < 1 or not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("batch-size and learning-rate must be positive and finite")
    decay_fraction = getattr(args, "decay_fraction", None)
    decay_fraction = decay_fraction if decay_fraction is not None else previous.get("decay_fraction", 0.2)
    precision = getattr(args, "precision", None) or previous.get("precision", "fp32")
    if schedule not in ("constant", "cosine", "wsd") or warmup_steps < 0:
        raise ValueError("lr-schedule must be constant, cosine, or wsd, and warmup-steps nonnegative")
    if not 0 < decay_fraction <= 1:
        raise ValueError("decay-fraction must be in (0, 1]")
    if precision not in ("fp32", "bf16"):
        raise ValueError("precision must be fp32 or bf16")
    start_step = checkpoint["step"] if checkpoint else 0
    if args.steps <= start_step:
        raise ValueError(f"--steps is the total target; choose a value larger than the saved step {start_step}.")
    out = args.out or (args.resume.parent if args.resume else Path("runs/shakespeare"))
    if not checkpoint and any((out / name).exists() for name in ["latest.pt", "best.pt", "metrics.jsonl"]):
        raise ValueError(f"Run already exists at {out}; use --resume or choose a new --out folder.")
    if checkpoint and out.resolve() != args.resume.parent.resolve():
        if any((out / name).exists() for name in ["latest.pt", "best.pt", "metrics.jsonl"]):
            raise ValueError("The new output folder already contains a run. Choose an empty folder.")
    out.mkdir(parents=True, exist_ok=True)
    # Creating this file asks a running job to save and stop, like Ctrl+C.
    # Other programs (for example kenai.gpu_guard) can do that on any system.
    stop_file = out / "STOP"
    if stop_file.exists():
        print(f"Removing old stop request {stop_file}", flush=True)
        stop_file.unlink()
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    model = GPT(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    if checkpoint:
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
        generator.set_state(checkpoint["batch_rng"])
        torch.set_rng_state(checkpoint["cpu_rng"])
    best = checkpoint["best_validation_loss"] if checkpoint else float("inf")
    # A new output folder starts its own best-checkpoint history. The source
    # run's best model may be different from the checkpoint being resumed.
    if checkpoint and not (out / "best.pt").exists():
        best = float("inf")
    print(f"Device: {device} | Parameters: {model.num_parameters():,} | Vocabulary: {tokenizer.vocab_size:,} | Dropout: {config.dropout}", flush=True)
    print(f"Training: {len(splits['train']):,} {unit} | Validation: {len(splits['validation']):,} | Context: {config.block_size}", flush=True)
    decay_note = f", final {decay_fraction:.0%} decays" if schedule == "wsd" else ""
    print(f"Learning rate: {learning_rate:g} ({schedule}, warmup {warmup_steps}{decay_note}) | Batch: {batch_size} | Precision: {precision}", flush=True)
    print(f"Run: {out} | Step {start_step} → {args.steps}. Ctrl+C or a {stop_file.name} file saves your progress.", flush=True)
    training = {"seed": seed, "batch_size": batch_size, "learning_rate": learning_rate,
                "lr_schedule": schedule, "warmup_steps": warmup_steps,
                "decay_fraction": decay_fraction, "precision": precision}
    step = start_step
    started = time.monotonic()

    def payload():
        return {
            "format_version": 1, "config": asdict(config), "tokenizer": tokenizer.to_dict(),
            "model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step,
            "best_validation_loss": best, "data_path": str(data_path), "data_sha256": digest,
            "training": training, "batch_rng": generator.get_state(), "cpu_rng": torch.get_rng_state(),
        }

    def record_evaluation():
        nonlocal best
        losses = evaluate(model, splits, batch_size, device, args.eval_batches, seed + 1, precision)
        if not all(math.isfinite(loss) for loss in losses.values()):
            raise ValueError("Loss is not finite. Try a lower learning rate in a new run.")
        improved = losses["validation"] < best
        if improved:
            best = losses["validation"]
        row = {"step": step, "train_loss": losses["train"], "validation_loss": losses["validation"],
               "learning_rate": optimizer.param_groups[0]["lr"],
               "elapsed_seconds": round(time.monotonic() - started, 2)}
        with (out / "metrics.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row) + "\n")
        saved = payload()
        save_checkpoint(out / "latest.pt", saved)
        if improved:
            save_checkpoint(out / "best.pt", saved)
        print(f"step {step:6d} | train {losses['train']:.4f} | validation {losses['validation']:.4f} | {row['elapsed_seconds']:.1f}s", flush=True)

    try:
        if not checkpoint or not (out / "best.pt").exists():
            record_evaluation()
        model.train()
        while step < args.steps:
            for group in optimizer.param_groups:
                group["lr"] = learning_rate_at(step, learning_rate, schedule, warmup_steps, args.steps,
                                               decay_fraction=decay_fraction)
            x, y = get_batch(splits["train"], config.block_size, batch_size, device, generator)
            optimizer.zero_grad(set_to_none=True)
            with autocast(device, precision):
                _, loss = model(x, y)
            if not torch.isfinite(loss).item():
                raise ValueError("Training loss is not finite. Try a lower learning rate in a new run.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            step += 1
            if step % args.eval_every == 0 or step == args.steps:
                record_evaluation()
            if step < args.steps and stop_file.exists():
                save_checkpoint(out / "latest.pt", payload())
                print(f"\nStop requested by {stop_file}; stopped at step {step}; saved {out / 'latest.pt'}", flush=True)
                return
    except KeyboardInterrupt:
        save_checkpoint(out / "latest.pt", payload())
        print(f"\nStopped at step {step}; saved {out / 'latest.pt'}", flush=True)
        return
    print(f"Saved {out / 'latest.pt'} (resume) and best.pt (generate).", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--preset", choices=PRESETS)
    parser.add_argument("--steps", type=int, default=500, help="Total optimizer steps, including already saved steps")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--block-size", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--lr-schedule", choices=["constant", "cosine", "wsd"],
                        help="cosine decays to 10%% of the rate by --steps; wsd holds the rate, then decays over "
                             "the final --decay-fraction of steps (default: constant)")
    parser.add_argument("--decay-fraction", type=float, help="wsd only: share of steps spent decaying (default: 0.2)")
    parser.add_argument("--precision", choices=["fp32", "bf16"],
                        help="bf16 runs matrix math in 16-bit on supported GPUs (default: fp32)")
    parser.add_argument("--attention", choices=["explicit", "fused"],
                        help="fused uses PyTorch's attention kernel; same math, may change between resumes "
                             "(default: the run's saved setting, explicit for new runs)")
    parser.add_argument("--warmup-steps", type=int, help="Steps to ramp the learning rate up from zero (default: 0)")
    parser.add_argument("--dropout", type=float, help="New runs only (default: 0.1). Higher values slow memorization of small corpora")
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--eval-batches", type=int, default=10)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    # Windows consoles and pipes default to a legacy code page that cannot
    # print characters such as the arrow in the run summary.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    # Background jobs can start with Ctrl+C ignored; restore it so
    # `kill -INT <pid>` still stops training and saves a checkpoint.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        train(args)
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(2, f"Training error: {exc}\n")


if __name__ == "__main__":
    main()
