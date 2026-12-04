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
- Run the tests with `python -m unittest discover -s tests` (28 tests, about 2 s on CPU).

## Training state (paused 2026-12-04 to move to a Windows PC)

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
- Resume (Windows, see README "Windows with an NVIDIA GPU"):
  `.venv\Scripts\python -u -m kenai.train --resume runs/fineweb-medium/latest.pt --steps 50934 --eval-every 1000 --eval-batches 20`
  Try `--precision bf16` on RTX 30-series or newer, after a short speed check against fp32.

## Next steps

1. Resume the run above on the Windows GPU; record seconds per step for fp32 and bf16.
2. A/B test the `medium-modern` preset (RoPE, RMSNorm, SwiGLU) against `medium`, both from
   scratch with equal training time, compared by validation loss. On the Mac it trained 28%
   slower per step; CUDA may differ.
3. After the run finishes, compare samples from `fineweb-base` and `fineweb-medium` with
   `python -m kenai.generate` or the playground (`python -m kenai.playground`).
