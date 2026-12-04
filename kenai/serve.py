"""Serve a kenAI checkpoint over HTTP, in a shape most chat clients understand.

    .venv/bin/python -m kenai.serve runs/fineweb-medium/best.pt

Endpoints (JSON):

    GET  /health                 checkpoint, step, context length, chat format
    GET  /v1/models              the served model, OpenAI list format
    POST /v1/completions         {"prompt", "max_tokens", "temperature", "top_k", "seed"}
    POST /v1/chat/completions    {"messages": [{"role", "content"}], ...same options}

Chat requests that do not fit the model's context window are shortened
(oldest turns first, then the end of the system message) and the response
reports "truncated": true. The server listens on 127.0.0.1 unless --host is
given, generates one request at a time, and reloads the checkpoint when
its file changes.
"""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import time
import uuid

from .chat import clean_reply, encode_chat, fit_messages, has_chat_tokens, stop_ids
from .inference import ModelCache
from .runtime import choose_device, configure_threads

MAX_BODY_BYTES = 2_000_000
MODEL_NAME = "kenai"


def read_options(request, block_size, max_tokens_cap):
    max_tokens = request.get("max_tokens", 256)
    temperature = request.get("temperature", 0.7)
    top_k = request.get("top_k", 40)
    seed = request.get("seed")
    if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens < 1:
        raise ValueError("max_tokens must be a positive integer.")
    if not isinstance(temperature, (int, float)) or isinstance(temperature, bool) or not 0 <= temperature <= 5:
        raise ValueError("temperature must be between 0 and 5.")
    if top_k is not None and (not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1):
        raise ValueError("top_k must be a positive integer.")
    if seed is not None and (not isinstance(seed, int) or isinstance(seed, bool)):
        raise ValueError("seed must be an integer.")
    # Leave at least half the window for the prompt.
    max_tokens = min(max_tokens, max_tokens_cap, block_size // 2)
    if temperature == 0:  # greedy decoding, as OpenAI-style clients expect
        temperature, top_k = 1.0, 1
    return max_tokens, float(temperature), top_k, seed


class Service:
    def __init__(self, checkpoint: Path, device: str, max_tokens_cap: int):
        self.cache = ModelCache([checkpoint], device)
        self.key = str(checkpoint)
        self.max_tokens_cap = max_tokens_cap

    def info(self):
        entry = self.cache.get(self.key)
        return {
            "status": "ok", "model": MODEL_NAME, "checkpoint": entry["path"], "step": entry["step"],
            "parameters": entry["parameters"], "context_length": entry["model"].config.block_size,
            "validation_loss": entry["validation_loss"],
            "chat_format": "special_tokens" if has_chat_tokens(entry["tokenizer"]) else "plain_text",
        }

    def completion(self, request):
        prompt = request.get("prompt", "")
        if not isinstance(prompt, str):
            raise ValueError("prompt must be text.")
        with self.cache.lock:
            entry = self.cache.get(self.key)
            tokenizer, block_size = entry["tokenizer"], entry["model"].config.block_size
            max_tokens, temperature, top_k, seed = read_options(request, block_size, self.max_tokens_cap)
            prompt_ids = tokenizer.encode(prompt) if prompt else [getattr(tokenizer, "end_of_text_id", 0)]
            truncated = len(prompt_ids) > block_size - max_tokens
            prompt_ids = prompt_ids[-(block_size - max_tokens):]
            new_ids, seconds = self.cache.sample(entry, prompt_ids, max_tokens, temperature, top_k, seed)
        text = tokenizer.decode(new_ids)
        return {
            "id": f"cmpl-{uuid.uuid4().hex[:24]}", "object": "text_completion", "created": int(time.time()),
            "model": MODEL_NAME,
            "choices": [{"index": 0, "text": text, "finish_reason": "length"}],
            "usage": {"prompt_tokens": len(prompt_ids), "completion_tokens": len(new_ids),
                      "total_tokens": len(prompt_ids) + len(new_ids)},
            "kenai": {"truncated": truncated, "seconds": seconds, "step": entry["step"]},
        }

    def chat(self, request):
        with self.cache.lock:
            entry = self.cache.get(self.key)
            tokenizer, block_size = entry["tokenizer"], entry["model"].config.block_size
            max_tokens, temperature, top_k, seed = read_options(request, block_size, self.max_tokens_cap)
            messages, truncated = fit_messages(tokenizer, request.get("messages"), block_size - max_tokens)
            prompt_ids, _ = encode_chat(tokenizer, messages)
            stops = stop_ids(tokenizer)
            new_ids, seconds = self.cache.sample(entry, prompt_ids, max_tokens, temperature, top_k, seed, stop_ids=stops)
        stopped = bool(new_ids) and new_ids[-1] in stops
        raw = tokenizer.decode(new_ids[:-1] if stopped else new_ids)
        reply = clean_reply(tokenizer, raw)
        finish = "stop" if stopped or len(reply) < len(raw.strip()) else "length"
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:24]}", "object": "chat.completion", "created": int(time.time()),
            "model": MODEL_NAME,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": reply}, "finish_reason": finish}],
            "usage": {"prompt_tokens": len(prompt_ids), "completion_tokens": len(new_ids),
                      "total_tokens": len(prompt_ids) + len(new_ids)},
            "kenai": {"truncated": truncated, "seconds": seconds, "step": entry["step"],
                      "chat_format": "special_tokens" if has_chat_tokens(tokenizer) else "plain_text"},
        }


def make_handler(service: Service):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send_json(self, status, payload):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def error(self, status, message):
            self.send_json(status, {"error": {"message": message, "type": "invalid_request_error"}})

        def do_GET(self):
            if self.path == "/health":
                self.send_json(200, service.info())
            elif self.path == "/v1/models":
                self.send_json(200, {"object": "list", "data": [{"id": MODEL_NAME, "object": "model", "owned_by": "kenai"}]})
            else:
                self.error(404, "Not found.")

        def do_POST(self):
            routes = {"/v1/completions": service.completion, "/v1/chat/completions": service.chat}
            if self.path not in routes:
                self.error(404, "Not found.")
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
                if length > MAX_BODY_BYTES:
                    self.error(413, "Request too large.")
                    return
                request = json.loads(self.rfile.read(length) or b"{}")
                if not isinstance(request, dict):
                    raise ValueError("Request body must be a JSON object.")
                if request.get("stream"):
                    raise ValueError("Streaming is not supported; omit stream or set it to false.")
                self.send_json(200, routes[self.path](request))
            except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
                self.error(400, str(exc))
            except Exception as exc:  # keep the server up and report the failure
                self.error(500, f"{type(exc).__name__}: {exc}")

    return Handler


def make_server(checkpoint: Path, host="127.0.0.1", port=8766, device="cpu", max_tokens_cap=512):
    service = Service(checkpoint, device, max_tokens_cap)
    service.info()  # load now so a bad checkpoint fails at startup
    return ThreadingHTTPServer((host, port), make_handler(service))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--host", default="127.0.0.1", help="Use 0.0.0.0 only on a trusted network")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=512, help="Upper limit on tokens per reply")
    args = parser.parse_args()
    try:
        configure_threads(args.threads)
        if not args.checkpoint.is_file():
            raise ValueError(f"Checkpoint not found: {args.checkpoint}")
        server = make_server(args.checkpoint, args.host, args.port, choose_device(args.device), args.max_tokens)
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(2, f"Server error: {exc}\n")
    print(f"kenAI server: http://{args.host}:{args.port}  (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
