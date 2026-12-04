# kenAI: notes for Claude Code

A decoder-only GPT trained from scratch in PyTorch (`kenai/`). Read `README.md` for usage and
`ROADMAP.md` for the staged plan and progress record.

## Working agreements

- Commit and push straight to `main`; no pull requests (single maintainer).
- Current focus: improve the model and train it. Pike integration (ROADMAP section 10) is parked
  until the owner asks for it; `kenai/chat.py`, `kenai/serve.py` and the chat special tokens in
  `kenai/bpe.py` are groundwork for it.
- Measure before claiming a speedup. On the Apple GPU, fused attention and bf16 were slower;
  CUDA may differ, so benchmark there before choosing.
- Run the tests with `python -m unittest discover -s tests` (29 tests, about 3 s on CPU).

## Training state (resumed 2026-12-04 on the Windows PC)

- Run `runs/fineweb-medium`: preset `medium` (35.9M parameters), dataset
  `data/fineweb-edu-2files` (1.78B training tokens, BPE vocabulary 8,192), wsd schedule,
  learning rate 6e-4, warmup 2,000, batch 32, context 256.
- Paused at step 25,033 of a 50,934-step target; validation loss 3.409 at step 25,000 and still
  falling about 0.009 per 1,000 steps. The learning-rate decay starts at step 40,748, so the run
  can still be lengthened by passing a larger `--steps` before then.
- Earlier run for comparison: `runs/fineweb-base/best.pt` (17M, validation 3.395 at step 79k).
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
  `.venv\Scripts\python -u -m kenai.train --resume runs/fineweb-medium/latest.pt --steps 50934 --eval-every 1000 --eval-batches 20 --precision bf16 --attention fused`
  Output is appended to `runs/fineweb-medium.log`.
- Run the GPU guard beside training on this PC (owner's request: stop above 92 C). It writes
  `runs/<run>/STOP`, which makes `kenai.train` save `latest.pt` and exit within one step:
  `.venv\Scripts\python -u -m kenai.gpu_guard runs/fineweb-medium --limit 92 --pid <PID>`
  Use the PID of the base `Python312\python.exe` child (the venv launcher spawns it). Log:
  `runs/fineweb-medium-gpu-guard.log`. Under load the 3060 runs at about 69-73 C.

## Next steps

1. Let the resumed run finish (step 50,934) and record its final validation loss.
2. A/B test the `medium-modern` preset (RoPE, RMSNorm, SwiGLU) against `medium`, both from
   scratch with equal training time, compared by validation loss. On the Mac it trained 28%
   slower per step; CUDA may differ.
3. After the run finishes, compare samples from `fineweb-base` and `fineweb-medium` with
   `python -m kenai.generate` or the playground (`python -m kenai.playground`).
