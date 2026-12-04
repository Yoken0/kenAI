"""A local web page for trying your trained models: type a prompt, read the continuation.

    .venv/bin/python -m kenai.playground runs/fineweb-medium/best.pt runs/fineweb-base/best.pt

Open http://127.0.0.1:8765 in a browser. The server listens only on this
computer. Models run on the CPU by default so a training run on the GPU is
not slowed down. A checkpoint is reloaded when its file changes, so a
best.pt that training is still improving always shows its latest version.
"""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time

import torch

from .model import GPT, GPTConfig
from .runtime import choose_device, configure_threads
from .tokenizer import load_tokenizer

MAX_TOKENS = 500


class ModelCache:
    """Load each checkpoint once, and again whenever its file is replaced."""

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
            "parameters": model.num_parameters(),
        }
        self.loaded[key] = entry
        return entry

    def generate(self, key, prompt, tokens, temperature, top_k, seed):
        with self.lock:  # one generation at a time keeps CPU use predictable
            entry = self.get(key)
            tokenizer, model = entry["tokenizer"], entry["model"]
            bpe = hasattr(tokenizer, "end_of_text_id")
            if bpe:
                prompt_ids = tokenizer.encode(prompt) if prompt else [tokenizer.end_of_text_id]
            else:
                prompt_ids = tokenizer.encode(prompt or "\n")
            if seed is not None:
                torch.manual_seed(seed)
            started = time.monotonic()
            idx = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
            output = model.generate(idx, tokens, temperature, top_k)[0].tolist()
            text = tokenizer.decode(output[len(prompt_ids):])
            return {
                "continuation": text, "step": entry["step"], "validation_loss": entry["validation_loss"],
                "parameters": entry["parameters"], "seconds": round(time.monotonic() - started, 2),
            }


PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>kenAI playground</title>
<style>
  :root { color-scheme: light dark; --accent: #2f6fde; --muted: #888; --line: rgba(128,128,128,.3); }
  body { font: 16px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; max-width: 860px; margin: 2rem auto; padding: 0 1rem; }
  h1 { font-size: 1.4rem; margin: 0 0 .25rem; }
  p.lead { color: var(--muted); margin: 0 0 1.25rem; }
  label { display: block; font-size: .85rem; color: var(--muted); margin-bottom: .2rem; }
  textarea, select, input { font: inherit; width: 100%; box-sizing: border-box; padding: .5rem .6rem;
    border: 1px solid var(--line); border-radius: 8px; background: transparent; color: inherit; }
  textarea { min-height: 5.5rem; resize: vertical; }
  .row { display: grid; grid-template-columns: 2fr 1fr 1fr 1fr; gap: .75rem; margin: .75rem 0; }
  button { font: inherit; font-weight: 600; padding: .55rem 1.2rem; border: 0; border-radius: 8px;
    background: var(--accent); color: white; cursor: pointer; }
  button:disabled { opacity: .5; cursor: wait; }
  .actions { display: flex; gap: .75rem; align-items: center; }
  .examples { display: flex; flex-wrap: wrap; gap: .4rem; margin: .5rem 0 1rem; }
  .examples button { background: transparent; color: inherit; border: 1px solid var(--line); font-weight: 400; padding: .25rem .7rem; font-size: .85rem; }
  .result { border: 1px solid var(--line); border-radius: 10px; padding: 1rem 1.1rem; margin-top: 1rem; white-space: pre-wrap; }
  .result b { font-weight: 650; }
  .meta { font-size: .8rem; color: var(--muted); margin-top: .5rem; white-space: normal; }
  .error { color: #d33; }
</style>
</head>
<body>
<h1>kenAI playground</h1>
<p class="lead">Type the start of some text. The model continues it one token at a time. It was trained on educational web pages, so it writes fluently but often gets facts wrong.</p>

<label for="prompt">Prompt</label>
<textarea id="prompt">The history of science</textarea>
<div class="examples" id="examples"></div>

<div class="row">
  <div><label for="model">Model</label><select id="model"></select></div>
  <div><label for="temperature">Temperature</label><input id="temperature" type="number" min="0.1" max="2" step="0.1" value="0.7"></div>
  <div><label for="tokens">Tokens</label><input id="tokens" type="number" min="1" max="500" step="10" value="120"></div>
  <div><label for="topk">Top-k</label><input id="topk" type="number" min="1" max="500" value="40"></div>
</div>
<div class="actions">
  <button id="go">Generate</button>
  <button id="compare" style="background:transparent;color:inherit;border:1px solid var(--line)">Compare all models</button>
  <span class="meta">Ctrl+Enter generates. Lower temperature = safer, more repetitive; higher = more varied.</span>
</div>
<div id="results"></div>

<script>
const models = __MODELS__;
const examples = ["The history of science", "Photosynthesis is the process", "The best way to learn a new language is", "In 1492,", "Once upon a time", "Here are three tips for studying:"];
const $ = (id) => document.getElementById(id);
for (const m of models) { const o = document.createElement("option"); o.value = m.key; o.textContent = m.label; $("model").append(o); }
for (const e of examples) { const b = document.createElement("button"); b.textContent = e; b.onclick = () => { $("prompt").value = e; }; $("examples").append(b); }

function card(prompt, data, label) {
  const div = document.createElement("div"); div.className = "result";
  const b = document.createElement("b"); b.textContent = prompt;
  const meta = document.createElement("div"); meta.className = "meta";
  if (data.error) { div.append(b); const e = document.createElement("div"); e.className = "error"; e.textContent = data.error; div.append(e); return div; }
  div.append(b, document.createTextNode(data.continuation));
  meta.textContent = `${label} · ${(data.parameters / 1e6).toFixed(1)}M parameters · step ${data.step.toLocaleString()} · validation loss ${data.validation_loss?.toFixed(3)} · ${data.seconds}s`;
  div.append(meta); return div;
}

async function run(keys) {
  const prompt = $("prompt").value;
  for (const b of document.querySelectorAll(".actions button")) b.disabled = true;
  const group = document.createElement("div");
  $("results").prepend(group);
  const seed = Math.floor(Math.random() * 1e9);
  for (const key of keys) {
    const body = { model: key, prompt, tokens: +$("tokens").value, temperature: +$("temperature").value, top_k: +$("topk").value, seed };
    let data;
    try { data = await (await fetch("/generate", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) })).json(); }
    catch (err) { data = { error: String(err) }; }
    group.append(card(prompt, data, models.find(m => m.key === key).label));
  }
  for (const b of document.querySelectorAll(".actions button")) b.disabled = false;
}
$("go").onclick = () => run([$("model").value]);
$("compare").onclick = () => run(models.map(m => m.key));
$("prompt").addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) run([$("model").value]); });
</script>
</body>
</html>
"""


def make_handler(cache, models_json):
    page = PAGE.replace("__MODELS__", models_json).encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, status, body, content_type):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self.send(200, page, "text/html; charset=utf-8")
            else:
                self.send(404, b"Not found", "text/plain")

        def do_POST(self):
            if self.path != "/generate":
                self.send(404, b"Not found", "text/plain")
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
                if length > 100_000:
                    raise ValueError("Request too large.")
                request = json.loads(self.rfile.read(length))
                key = request["model"]
                if key not in cache.paths:
                    raise ValueError("Unknown model.")
                prompt = str(request.get("prompt", ""))[:5000]
                tokens = int(request.get("tokens", 120))
                temperature = float(request.get("temperature", 0.7))
                top_k = int(request.get("top_k", 40))
                seed = request.get("seed")
                if not 1 <= tokens <= MAX_TOKENS:
                    raise ValueError(f"Tokens must be between 1 and {MAX_TOKENS}.")
                if not 0 < temperature <= 5:
                    raise ValueError("Temperature must be above 0 and at most 5.")
                if top_k < 1:
                    raise ValueError("Top-k must be at least 1.")
                result = cache.generate(key, prompt, tokens, temperature, top_k, int(seed) if seed is not None else None)
                self.send(200, json.dumps(result).encode("utf-8"), "application/json")
            except (ValueError, KeyError, TypeError, OSError, json.JSONDecodeError) as exc:
                self.send(400, json.dumps({"error": str(exc)}).encode("utf-8"), "application/json")

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoints", type=Path, nargs="*", default=[Path("runs/shakespeare/best.pt")])
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    try:
        configure_threads(args.threads)
        device = choose_device(args.device)
        missing = [str(path) for path in args.checkpoints if not path.is_file()]
        if missing:
            raise ValueError(f"Checkpoint not found: {', '.join(missing)}")
        cache = ModelCache(args.checkpoints, device)
        labels = []
        for path in args.checkpoints:
            entry = cache.get(str(path))
            labels.append({"key": str(path), "label": f"{path.parent.name} ({entry['parameters'] / 1e6:.0f}M)"})
        server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(cache, json.dumps(labels)))
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(2, f"Playground error: {exc}\n")
    print(f"kenAI playground: http://127.0.0.1:{args.port}  (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
