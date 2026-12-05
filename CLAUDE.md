# kenAI: notes for Claude Code

A decoder-only GPT trained from scratch in PyTorch (`kenai/`). Read `README.md` for usage and
`ROADMAP.md` for the staged plan and progress record.

> **Note: this CLAUDE.md is only a port for running kenAI on Windows** (the PC with the
> RTX 3060). It records how training was moved from the Mac and run there: setup, speed
> settings, the GPU temperature guard, and the state of the runs. It does not change the
> project's plan; `ROADMAP.md` stays the source of truth for that.
>
> The Windows port code was written with Claude (Claude Code): `kenai/bench.py`,
> `kenai/gpu_guard.py`, the `--attention` flag, STOP-file handling and UTF-8 output in
> `kenai/train.py`, and their tests and documentation.

## Working agreements

- Commit and push straight to `main`; no pull requests (single maintainer).
- Current focus: improve the model and train it. Pike integration (ROADMAP section 10) is parked
  until the owner asks for it; `kenai/chat.py`, `kenai/serve.py` and the chat special tokens in
  `kenai/bpe.py` are groundwork for it.
- Measure before claiming a speedup. On the Apple GPU, fused attention and bf16 were slower;
  CUDA may differ, so benchmark there before choosing.
- Run the tests with `python -m unittest discover -s tests` (29 tests, about 3 s on CPU).

## Training state (fineweb-medium finished 2026-12-04 on the Windows PC)

- Run `runs/fineweb-medium`: preset `medium` (35.9M parameters), dataset
  `data/fineweb-edu-2files` (1.78B training tokens, BPE vocabulary 8,192), wsd schedule,
  learning rate 6e-4, warmup 2,000, batch 32, context 256.
- Finished at step 50,934: validation loss 3.1695 (train 3.1963), down from 3.409 at step 25,000;
  the wsd decay from step 40,748 gave most of the drop. Steps 25,033-50,934 took about 58 minutes
  on the 3060 (two restarts included). The run is complete; extending it now would need a new
  decay phase.
- Earlier run for comparison: `runs/fineweb-base/best.pt` (17M, validation 3.395 at step 79k).
  Samples (temperature 0.8, top-k 50, seed 7): both write fluent, on-topic web prose with wrong
  facts; medium stays on topic slightly longer. Expected at this size; no benchmark exists yet.
- Data and checkpoints are not in Git (too large). They were copied from the Mac's
  `~/kenAI-windows-transfer` folder into the same relative paths; `SHA256SUMS.txt` there
  verifies the copy.
- Windows PC: RTX 3060 12 GB, Python 3.12 venv in `.venv`, PyTorch 2.11 + CUDA 12.8. Data and
  checkpoints were downloaded from the Mac on 2026-12-04; the four files in
  `D:\kenAI-transfer-SHA256SUMS.txt` matched.
- Speed on the 3060 (`python -m kenai.bench runs/fineweb-medium/latest.pt`, batch 32, context 256):
  fp32 374 ms/step, fp32 + fused attention 337, TF32 286 / 244, bf16 184, bf16 + fused 132
  (2.8x fp32, about 4.6x the Mac's 610 ms). Use bf16 + fused attention here.
- Resume (Windows, see README "Windows with an NVIDIA GPU"):
  `.venv\Scripts\python -u -m kenai.train --resume <run>/latest.pt --steps <total> --eval-every 1000 --eval-batches 20 --precision bf16 --attention fused`
  The fineweb-medium output is in `runs/fineweb-medium.log`.
- Run the GPU guard beside training on this PC (owner's request: stop above 92 C). It writes
  `runs/<run>/STOP`, which makes `kenai.train` save `latest.pt` and exit within one step:
  `.venv\Scripts\python -u -m kenai.gpu_guard runs/fineweb-medium --limit 92 --pid <PID>`
  Use the PID of the base `Python312\python.exe` child (the venv launcher spawns it). Log:
  `runs/fineweb-medium-gpu-guard.log`. Under load the 3060 runs at about 69-73 C.

## Next steps

1. A/B test the `medium-modern` preset (RoPE, RMSNorm, SwiGLU) against `medium`, both from
   scratch with equal training time, compared by validation loss. On the Mac it trained 28%
   slower per step; CUDA may differ.
2. Benchmark a ~110M configuration (12 layers, width 768, context 1,024) on the 3060 to decide
   whether ROADMAP Stage 2 runs here. Estimate before measuring: about 18,000 tokens/s, so
   2B tokens in about 1.3 days. Stage 2 also needs gradient accumulation in `train.py`, a larger
   dataset with a 16K-32K vocabulary, and the Stage 0 evaluation harness.
3. Other machines: the Mac (M2 Pro) and a GTX 1060 3 GB PC are too slow to help train; use them
   for evaluation, data preparation and samples.
