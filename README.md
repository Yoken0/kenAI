# kenAI — building an LLM from scratch

An open project to learn how language models work by building and training one from the ground up. Start with text, turn it into tokens, build a Transformer, and teach it to predict what comes next.

Inspired by Green Code’s [**I Built an LLM from Scratch**](https://www.youtube.com/watch?v=s9w3gtgvNSU).

**Long-term objective:** train a model from scratch toward the original GPT-3’s level of capability. The [capability roadmap](ROADMAP.md) defines evaluation targets, development stages, data requirements, and compute estimates. The current implementation is the first prototype on that path.

Every model here starts from random weights and is trained with this repository's own code. PyTorch provides tensors and automatic differentiation; the tokenizers, attention, Transformer blocks, training loop, and generation are implemented here.

## Where it stands

| Model | Parameters | Data | Validation loss | Trained on |
| --- | ---: | --- | ---: | --- |
| `runs/shakespeare` (included in Git) | 0.8M | Tiny Shakespeare, characters | 1.99 per character | Apple M-series Mac |
| `fineweb-base` | 17M | FineWeb-Edu, 8,192-token BPE | 3.395 per token | M2 Pro Mac |
| `fineweb-medium` | 36M | FineWeb-Edu, 8,192-token BPE | **3.170** per token | M2 Pro Mac, then an RTX 3060 PC |

`fineweb-medium` writes fluent, on-topic web prose but often gets facts wrong, which is expected at this size. It is a base model: it continues text and has not yet been taught to answer questions. Next steps, from chat tuning to larger models, are in the [roadmap](ROADMAP.md). The FineWeb models and their data are too large for Git; see [Train on a large corpus with BPE tokens](#train-on-a-large-corpus-with-bpe-tokens) to build your own.

## What we’re building

kenAI is a **decoder-only Transformer** that learns to predict the next token of text. The project includes:

- Two tokenizers: characters taken from the corpus, and a byte-level BPE tokenizer for large corpora.
- Learned or rotary position embeddings; LayerNorm or RMSNorm; GELU or SwiGLU feed-forward layers.
- Multi-head causal self-attention (an explicit version to learn from, and PyTorch's fused kernel for speed).
- Training with held-out validation, learning-rate schedules, bf16 mixed precision, and resumable checkpoints.
- Text generation with temperature and top-k sampling, a local web playground, and an OpenAI-style HTTP server.
- CPU, Apple Silicon MPS, and NVIDIA CUDA support, on macOS, Linux, and Windows.

The sections below start with the small character model, which trains in minutes, then scale up to the BPE models.

## How it learns

During training, each input character is paired with the character immediately after it:

```text
Text:     hello
Input:    h e l l
Target:   e l l o
```

The model turns character IDs into vectors, combines information from earlier positions through attention, and produces scores for the next character. A causal mask prevents it from reading future characters. Cross-entropy loss measures prediction error, and the optimizer adjusts the weights to reduce that error.

```text
Text → character IDs → character + position embeddings
     → Transformer blocks → next-character scores → sampled character
```

Generation repeats the last step: append a sampled character, feed the updated text back into the model, and continue.

## Build your first model

The commands below use Python 3.12 and a macOS/Linux shell. Run them from the project folder after cloning.

### 1. Set up the project

```bash
git clone https://github.com/Yoken0/kenAI.git
cd kenAI
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

### 2. Get the training text

Start with [Tiny Shakespeare](https://github.com/karpathy/char-rnn/blob/master/data/tinyshakespeare/input.txt), a public practice corpus of approximately 1.1 million characters.

```bash
.venv/bin/python -m kenai.download
```

The repository already includes this corpus at `data/shakespeare.txt`; the command keeps an existing file. Its source and checksum are recorded in [data/shakespeare.source.json](data/shakespeare.source.json). Dependencies and missing datasets require an internet connection; training and generation run locally.

### 3. Train from random weights

```bash
.venv/bin/python -m kenai.train \
  --data data/shakespeare.txt \
  --out runs/first-model \
  --steps 2000
```

This creates a **new model** in `runs/first-model`. It does not load the bundled checkpoint. Each step updates the weights using a batch of text. Expect rough output at first; 2,000 steps is a starting experiment, not a guarantee of fluent writing.

The trainer uses the first 90% of the corpus for training and the final 10% for validation. These are separate, contiguous text segments. Watch validation loss to see whether predictions on held-out text improve. Because validation is used to select checkpoints, it is not a separate final test set.

The run folder contains:

| File | Purpose |
| --- | --- |
| `best.pt` | Model with the lowest measured validation loss; use it to generate text. |
| `latest.pt` | Most recently saved model and optimizer state; use it to resume training. |
| `metrics.jsonl` | Training and validation loss measurements. |

Existing run folders are protected from overwriting. To start another experiment, choose a new `--out` folder. To continue this one, use `--resume`. Pressing `Ctrl+C` during training saves a checkpoint before stopping.

### 4. Generate text

```bash
.venv/bin/python -m kenai.generate \
  --checkpoint runs/first-model/best.pt \
  --prompt "ROMEO:" \
  --tokens 400 \
  --temperature 0.8
```

One token is one character in this implementation. `--tokens 400` asks for 400 new characters after the prompt. Use prompt characters that exist in the training vocabulary.

Lower temperatures, such as `0.6`, favor more probable characters. Higher temperatures, such as `1.0`, produce more varied output. `--top-k 20` limits each sampling step to the 20 highest-scoring candidates. Compare several prompts and settings alongside validation loss to understand what the model has learned.

### 5. Keep training

```bash
.venv/bin/python -m kenai.train \
  --resume runs/first-model/latest.pt \
  --steps 5000
```

`--steps` is the **total target**. A checkpoint at step 2,000 needs 3,000 more updates to reach 5,000. Resume with the same corpus and architecture. To change the dataset or model size, start a new run.

## Try the included model

A trained example is included in `runs/shakespeare/` so you can try generation before running your own experiment:

```bash
.venv/bin/python -m kenai.generate \
  --checkpoint runs/shakespeare/best.pt \
  --prompt "ROMEO:" \
  --tokens 400
```

This example has **826,368 parameters** and completed **2,000 training steps** on Apple MPS. Its validation loss fell from **4.2400 to 1.9931**. The output is still rough, with fragments of words and Shakespeare-like formatting rather than consistently coherent prose.

See the [generated sample](runs/shakespeare/sample.txt) and [training measurements](runs/shakespeare/metrics.jsonl). The example demonstrates the training pipeline; it has not learned anyone’s personal writing style.

## Use your own writing

To experiment with a personal style, collect examples as UTF-8 `.txt` or `.md` files. Choose text representative of the writing you want to generate, and remove unwanted boilerplate or pasted material.

```bash
.venv/bin/python -m kenai.prepare "/path/to/my-writing" \
  --output data/my_style.txt

.venv/bin/python -m kenai.train \
  --data data/my_style.txt \
  --out runs/my-style \
  --steps 2000

.venv/bin/python -m kenai.generate \
  --checkpoint runs/my-style/best.pt \
  --prompt "I " \
  --tokens 400
```

Preparation combines the documents and skips empty or exactly duplicated text. Review the combined corpus before training. More varied, relevant writing provides more examples to learn from; very small datasets can lead to memorization. See [the data guide](data/README.md) for preparation details.

## Model sizes and hardware

| Preset | Parameters with the Shakespeare vocabulary | Context in characters | Embedding width | Attention heads | Transformer blocks |
| --- | ---: | ---: | ---: | ---: | ---: |
| `starter` | 826,368 | 128 | 128 | 4 | 4 |
| `studio` | 4,837,888 | 256 | 256 | 8 | 6 |

`starter` is the default and was trained on an Apple Silicon Mac with 16 GB of memory. Both presets default to a batch size of 16. The larger `studio` preset is an optional next experiment for a machine such as an M2 Mac with 32 GB of memory:

```bash
.venv/bin/python -m kenai.train \
  --data data/shakespeare.txt \
  --out runs/studio-model \
  --preset studio \
  --steps 2000
```

The larger preset has passed a full-context forward/backward check on CPU; a full training run on the planned 32 GB machine has not been verified. Changing presets creates a new model. More memory allows larger experiments, while generation quality still depends on the data and training.

`--device auto` selects CUDA when available, then Apple MPS, otherwise CPU. Use `--device cpu` to force CPU execution. Reduce `--batch-size`, for example to `4`, if memory is tight. `--threads 4` controls CPU threads and is the default.

Explore the remaining settings with:

```bash
.venv/bin/python -m kenai.train --help
.venv/bin/python -m kenai.generate --help
```

## Train on a large corpus with BPE tokens

Tiny Shakespeare is about 1 MB, so a model of a few million parameters learns what it can in minutes and then starts memorizing it: training loss keeps falling while validation loss rises. More text is the fix. This workflow uses [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) (ODC-By 1.0), educational web pages filtered for quality, and a byte-level BPE tokenizer implemented in [bpe.py](kenai/bpe.py).

**1. Download FineWeb-Edu files.** The `sample-10BT` set has 14 files of about 2.1 GB each, roughly 726,000 documents or 900M tokens per file. Pin a dataset revision so the data cannot change underneath you:

```bash
mkdir -p data/fineweb-edu
REV=87f09149ef4734204d70ed1d046ddc9ca3f2b8f9
for n in 001 002; do
  curl -L -o data/fineweb-edu/${n}_00000.parquet \
    "https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/resolve/$REV/sample/10BT/${n}_00000.parquet"
done
```

**2. Build token files.** Documents are streamed, so the corpus can be larger than memory. The first `--validation-docs` documents are held out for validation, an 8,192-token BPE vocabulary is trained on the next 30M characters, and everything is encoded with all CPU cores:

```bash
.venv/bin/python -m kenai.dataset \
  --parquet data/fineweb-edu/001_00000.parquet data/fineweb-edu/002_00000.parquet \
  --out data/fineweb-edu-2files --max-chars 100000000000 --validation-docs 1500
```

On an M2 Pro this takes about 2.5 minutes and produces about 1.78B training tokens (about 3.9 characters per token, 3.3 GB on disk). Training reads the token files from disk on demand, so they do not need to fit in memory. `--text` accepts your own `.txt`/`.md` files instead, one document per file.

**3. Size the model to the time you have.** A common rule of thumb from the Chinchilla scaling study is about 20 training tokens per parameter. Measured on an M2 Pro (32 GB, PyTorch 2.15), batch size 32, context 256:

| Preset | Parameters | Tokens/second | Tokens in 19 hours | Tokens per parameter |
| --- | ---: | ---: | ---: | ---: |
| `base` | 17M | ~25,600 | ~1.75B | ~100 |
| `medium` | 36M | ~10,600 | ~730M | ~20 |

For an overnight run of about 19 hours, `medium` is the better fit; `base` would be trained far past the point where extra tokens help much.

**4. Train.** The `medium` preset shares one matrix between the input embeddings and the output layer (weight tying). The `wsd` (warmup-stable-decay) schedule warms up, holds the learning rate, then decays it linearly to 10% over the final `--decay-fraction` of steps:

```bash
.venv/bin/python -m kenai.train --data data/fineweb-edu-2files --out runs/fineweb-medium \
  --preset medium --batch-size 32 --learning-rate 6e-4 \
  --lr-schedule wsd --warmup-steps 2000 --decay-fraction 0.2 --dropout 0.0 \
  --steps 88000 --eval-every 1000 --eval-batches 20
```

Each step covers 32 × 256 tokens and takes about 0.78 seconds, so 88,000 steps take about 19 hours and see about 720M tokens, less than half of the data. With that much fresh text, the model has little chance to memorize, so dropout is set to 0. Use `--dropout` (default 0.1) to raise it for small corpora that are repeated many times.

With `wsd`, `--steps` can be changed on resume during the flat phase without disturbing what was already trained. Resuming with a smaller target starts the decay sooner. A `cosine` schedule (`--lr-schedule cosine`) is fitted to `--steps` instead: resuming with a larger target pushes the learning rate back up, and validation loss rises for a while before falling again.

**Speed options.** `--precision bf16` runs matrix math in 16-bit, and `--attention fused` uses PyTorch's fused attention kernel; both can be changed when resuming. Whether they help depends on the hardware, so both are off by default. Measured on the `medium` preset, batch 32, context 256:

| Hardware | Default (fp32) | bf16 + fused attention |
| --- | ---: | ---: |
| M2 Pro Mac (MPS) | ~0.6–0.8 s/step | slower: bf16 by 33–40%, fused by 3–9% |
| RTX 3060 12 GB (CUDA) | 0.374 s/step | **0.132 s/step** (about 62,000 tokens/s) |

Measure your own hardware with `python -m kenai.bench runs/<run>/latest.pt`, which times every combination on a saved run, or `python -m kenai.bench --preset medium --data data/fineweb-edu-2files` for a new model.

**5. Generate.** With no `--prompt`, a BPE model starts a new document. `--tokens` counts word pieces rather than characters:

```bash
.venv/bin/python -m kenai.generate --checkpoint runs/fineweb-medium/best.pt \
  --prompt "The history of science" --tokens 200
```

BPE validation loss is measured per token, not per character, so it cannot be compared directly with the character models above.

**6. Try it in the browser, or serve it.** The playground is a local web page for trying prompts and comparing checkpoints side by side; open http://127.0.0.1:8765 after starting it. The server offers OpenAI-style `/v1/completions` and `/v1/chat/completions` endpoints on http://127.0.0.1:8766 for other programs. Both listen only on this computer:

```bash
.venv/bin/python -m kenai.playground runs/fineweb-medium/best.pt runs/fineweb-base/best.pt
.venv/bin/python -m kenai.serve runs/fineweb-medium/best.pt
```

## Continue on another machine

Clone the repository and recreate `.venv` using the setup commands. The public Shakespeare corpus and example checkpoints are included in Git, so the bundled model is ready to load after installing dependencies.

For your own experiments, also copy the relevant corpus and run folder. Other datasets and run folders are ignored by Git by default. Run commands from the new project folder, or use `--data` to point to the moved corpus when resuming.

Checkpoints store model weights, optimizer state, vocabulary, and step count. Tensors are saved on CPU so they can be loaded onto another supported device. A copied GPU checkpoint has been verified to resume on CPU in a different folder. Exact numerical reproduction across devices is not guaranteed; accelerator random-number state is not currently saved.

### Windows with an NVIDIA GPU

> The Windows port was written with Claude (Claude Code): `kenai/bench.py`, `kenai/gpu_guard.py`, the `--attention` flag, STOP-file handling and UTF-8 output in `kenai/train.py`, and their tests and documentation.

The code has no macOS-only parts: paths are relative, files are read as UTF-8, and `--device auto` picks CUDA first. Install Python 3.12 if needed (for example `winget install -e --id Python.Python.3.12`), then in PowerShell, from the project folder:

```powershell
py -3.12 -m venv .venv   # or: & "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe" -m venv .venv
# CUDA build of PyTorch: copy the current pip command for your CUDA version
# from https://pytorch.org/get-started/locally/ , for example:
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
.venv\Scripts\python -m unittest discover -s tests
```

To continue a run from another machine, copy its dataset folder and run folder into the same relative places (for example `data\fineweb-edu-2files\` and `runs\fineweb-medium\`) and check the copies against SHA-256 sums made on the source machine (`Get-FileHash -Algorithm SHA256`). The dataset is checked by its fingerprint on resume, so it must be the identical copy, not a rebuild. Resume with the run's `--steps` total so the learning-rate schedule is unchanged. On RTX 30-series or newer cards, add `--precision bf16 --attention fused`, which made the `medium` run 2.8 times faster on an RTX 3060:

```powershell
.venv\Scripts\python -u -m kenai.train --resume runs/fineweb-medium/latest.pt --steps 50934 --eval-every 1000 --eval-batches 20 --precision bf16 --attention fused
```

Press Ctrl+C to stop, or create a file named `STOP` in the run folder; either way the trainer saves `latest.pt` before it exits.

**Overheating guard.** In a second window, `kenai.gpu_guard` reads the GPU temperature with `nvidia-smi` every 5 seconds and creates that `STOP` file if it goes above the limit. With `--pid`, it also ends the training process if it has not stopped within 2 minutes, and exits by itself when training ends:

```powershell
.venv\Scripts\python -m kenai.gpu_guard runs/fineweb-medium --limit 92 --pid <training process ID>
```

The venv's `python.exe` starts a second Python process that does the work; pass that child's ID (`Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Select ProcessId,ParentProcessId,CommandLine`). On the RTX 3060 the card stayed at 69–74 °C under full load. To keep the PC awake while training, run `powercfg /change standby-timeout-ac 0` (restore later with your previous value, for example `30`).

## Explore the implementation

| File | What to study |
| --- | --- |
| [tokenizer.py](kenai/tokenizer.py) | Building a vocabulary and converting between text and character IDs. |
| [model.py](kenai/model.py) | Embeddings, attention, Transformer blocks, prediction loss, and sampling. |
| [train.py](kenai/train.py) | Batching, optimization, validation, and checkpoints. |
| [generate.py](kenai/generate.py) | Loading a trained model and continuing a prompt. |
| [prepare.py](kenai/prepare.py) | Combining your writing into a training corpus. |
| [bpe.py](kenai/bpe.py) | Learning byte-pair merges and encoding text into word pieces. |
| [dataset.py](kenai/dataset.py) | Holding out documents, training the tokenizer, and writing token files. |
| [playground.py](kenai/playground.py) | A local web page for trying prompts on one or more checkpoints. |
| [inference.py](kenai/inference.py) | Loading checkpoints for serving, and reloading them when the file changes. |
| [chat.py](kenai/chat.py) | Turning chat messages into tokens, with a mask for training on assistant replies. |
| [serve.py](kenai/serve.py) | An OpenAI-style HTTP API for other programs. |
| [bench.py](kenai/bench.py) | Timing training steps under each precision and attention setting. |
| [gpu_guard.py](kenai/gpu_guard.py) | Stopping training cleanly when an NVIDIA GPU gets too hot. |
| [runtime.py](kenai/runtime.py) | Choosing CPU, MPS, or CUDA, and the CPU thread count. |

The tests check causal attention, gradient flow, learning a small pattern, tokenizer round trips, special tokens, architecture options, cached generation, learning-rate schedules, checkpoint loading, exact resumption, stopping with a `STOP` file, and corpus integrity.

```bash
.venv/bin/python -m unittest discover -s tests -v
```

## Inspiration and learning resources

- [Green Code — I Built an LLM from Scratch](https://www.youtube.com/watch?v=s9w3gtgvNSU): the inspiration for this project.
- [Andrej Karpathy’s char-rnn](https://github.com/karpathy/char-rnn): source of the Tiny Shakespeare practice corpus.
- [Sebastian Raschka — Build a Large Language Model (From Scratch)](https://sebastianraschka.com/llms-from-scratch/).
- [Stanford CS336 — Language Modeling from Scratch](https://cs336.stanford.edu/).
- [Andrej Karpathy’s videos](https://www.youtube.com/@AndrejKarpathy).
