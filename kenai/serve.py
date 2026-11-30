"""Loopback HTTP service for the kenAI local text-generation harness."""

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import math
from pathlib import Path
import threading
from typing import Any
from urllib.parse import urlsplit

from .inference import (
    DEFAULT_CHECKPOINT,
    DEFAULT_DEVICE,
    DEFAULT_THREADS,
    GenerationDefaults,
    GenerationRequest,
    InferenceEngine,
    UnsupportedCharactersError,
)

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765
DEFAULT_WEB_DIR = Path(__file__).resolve().parent / "web"

MAX_BODY_BYTES = 256 * 1024  # 256 KiB
MAX_PROMPT_CHARACTERS = 8192
MAX_NEW_TOKENS_LIMIT = 2000
MAX_TEMPERATURE_LIMIT = 5.0
MAX_TOP_K_LIMIT = 100_000
MAX_SEED_LIMIT = 2_147_483_647

ALLOWED_GENERATE_FIELDS = frozenset(
    {"prompt", "max_new_tokens", "temperature", "top_k", "seed"}
)

STATIC_ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "application/javascript; charset=utf-8"),
    "/styles.css": ("styles.css", "text/css; charset=utf-8"),
}

logger = logging.getLogger("kenai.serve")


class RequestValidationError(ValueError):
    """Raised when an HTTP request fails boundary, schema, or type checks."""

    def __init__(
        self,
        status: HTTPStatus,
        code: str,
        message: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.details = details


def input_limits_dict() -> dict[str, Any]:
    return {
        "max_body_bytes": MAX_BODY_BYTES,
        "max_prompt_characters": MAX_PROMPT_CHARACTERS,
        "min_max_new_tokens": 0,
        "max_max_new_tokens": MAX_NEW_TOKENS_LIMIT,
        "min_temperature": 0,
        "max_temperature": MAX_TEMPERATURE_LIMIT,
        "min_top_k": 1,
        "max_top_k": MAX_TOP_K_LIMIT,
        "min_seed": 0,
        "max_seed": MAX_SEED_LIMIT,
    }


def validate_generate_payload(payload: Any) -> GenerationRequest:
    """Validate JSON body fields against the HTTP API contract and bounds."""
    if not isinstance(payload, dict):
        raise RequestValidationError(
            HTTPStatus.BAD_REQUEST,
            "invalid_request",
            "Request body must be a JSON object.",
        )

    unknown = sorted(set(payload.keys()) - ALLOWED_GENERATE_FIELDS)
    if unknown:
        raise RequestValidationError(
            HTTPStatus.BAD_REQUEST,
            "unknown_fields",
            "Request contains unsupported fields.",
            {"fields": unknown},
        )

    defaults = GenerationDefaults()

    prompt = payload.get("prompt", "")
    if not isinstance(prompt, str):
        raise RequestValidationError(
            HTTPStatus.BAD_REQUEST,
            "invalid_settings",
            "prompt must be a string.",
            {"field": "prompt"},
        )
    if len(prompt) > MAX_PROMPT_CHARACTERS:
        raise RequestValidationError(
            HTTPStatus.BAD_REQUEST,
            "invalid_settings",
            f"prompt exceeds the {MAX_PROMPT_CHARACTERS}-character limit.",
            {"field": "prompt", "max_characters": MAX_PROMPT_CHARACTERS},
        )

    max_new_tokens = payload.get("max_new_tokens", defaults.max_new_tokens)
    if (
        not isinstance(max_new_tokens, int)
        or isinstance(max_new_tokens, bool)
        or not 0 <= max_new_tokens <= MAX_NEW_TOKENS_LIMIT
    ):
        raise RequestValidationError(
            HTTPStatus.BAD_REQUEST,
            "invalid_settings",
            f"max_new_tokens must be an integer between 0 and {MAX_NEW_TOKENS_LIMIT}.",
            {"field": "max_new_tokens"},
        )

    temperature = payload.get("temperature", defaults.temperature)
    if (
        not isinstance(temperature, (int, float))
        or isinstance(temperature, bool)
        or not math.isfinite(temperature)
        or not 0 < temperature <= MAX_TEMPERATURE_LIMIT
    ):
        raise RequestValidationError(
            HTTPStatus.BAD_REQUEST,
            "invalid_settings",
            f"temperature must be a finite number > 0 and <= {MAX_TEMPERATURE_LIMIT}.",
            {"field": "temperature"},
        )

    top_k = payload.get("top_k", defaults.top_k) if "top_k" in payload else defaults.top_k
    if top_k is not None and (
        not isinstance(top_k, int)
        or isinstance(top_k, bool)
        or not 1 <= top_k <= MAX_TOP_K_LIMIT
    ):
        raise RequestValidationError(
            HTTPStatus.BAD_REQUEST,
            "invalid_settings",
            f"top_k must be null or an integer between 1 and {MAX_TOP_K_LIMIT}.",
            {"field": "top_k"},
        )

    seed = payload.get("seed", defaults.seed)
    if (
        not isinstance(seed, int)
        or isinstance(seed, bool)
        or not 0 <= seed <= MAX_SEED_LIMIT
    ):
        raise RequestValidationError(
            HTTPStatus.BAD_REQUEST,
            "invalid_settings",
            f"seed must be an integer between 0 and {MAX_SEED_LIMIT}.",
            {"field": "seed"},
        )

    return GenerationRequest(
        prompt=prompt,
        max_new_tokens=max_new_tokens,
        temperature=float(temperature),
        top_k=top_k,
        seed=seed,
    )


class KenAIServer(ThreadingHTTPServer):
    """Threaded loopback HTTP server holding one loaded InferenceEngine."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        engine: InferenceEngine,
        *,
        web_dir: Path = DEFAULT_WEB_DIR,
    ) -> None:
        self.engine = engine
        self.web_dir = web_dir.resolve()
        self.generation_lock = threading.Lock()
        super().__init__(server_address, KenAIRequestHandler)
        self.actual_port = int(self.server_address[1])
        self.allowed_hosts = frozenset(
            {f"127.0.0.1:{self.actual_port}", f"localhost:{self.actual_port}"}
        )


class KenAIRequestHandler(BaseHTTPRequestHandler):
    """Explicit route dispatcher and strict validator for local requests."""

    server: KenAIServer
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        logger.debug(format, *args)

    def _send_bytes(
        self,
        status: HTTPStatus,
        body: bytes,
        content_type: str,
        *,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.send_response(int(status))
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        if extra_headers:
            for name, value in extra_headers.items():
                self.send_header(name, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _send_json(
        self,
        status: HTTPStatus,
        payload: dict[str, Any],
        *,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        headers = {"Cache-Control": "no-store"}
        if extra_headers:
            headers.update(extra_headers)
        encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send_bytes(
            status,
            encoded,
            "application/json; charset=utf-8",
            extra_headers=headers,
        )

    def _send_error(
        self,
        status: HTTPStatus,
        code: str,
        message: str,
        *,
        details: dict[str, Any] | None = None,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        # Close after errors so unread request bodies cannot desync keep-alive sockets.
        self.close_connection = True
        error_obj: dict[str, Any] = {"code": code, "message": message}
        if details is not None:
            error_obj["details"] = details
        self._send_json(status, {"error": error_obj}, extra_headers=extra_headers)

    def _validate_host_and_origin(self) -> bool:
        host = (self.headers.get("Host") or "").strip().lower()
        if host not in self.server.allowed_hosts:
            self._send_error(
                HTTPStatus.FORBIDDEN,
                "forbidden_host",
                "Requests must target the configured loopback address and port.",
            )
            return False

        origin = self.headers.get("Origin")
        if origin is not None:
            normalized = origin.strip().lower()
            if normalized != f"http://{host}":
                self._send_error(
                    HTTPStatus.FORBIDDEN,
                    "forbidden_origin",
                    "Cross-origin requests are not allowed.",
                )
                return False
        return True

    def _route_allowed_methods(self, path: str) -> tuple[str, ...] | None:
        if path in STATIC_ASSETS or path == "/api/model":
            return ("GET",)
        if path == "/api/generate":
            return ("POST",)
        return None

    def _dispatch(self, method: str) -> None:
        if not self._validate_host_and_origin():
            return

        path = urlsplit(self.path).path
        allowed_methods = self._route_allowed_methods(path)
        if allowed_methods is None:
            self._send_error(
                HTTPStatus.NOT_FOUND,
                "not_found",
                "The requested route does not exist.",
            )
            return

        if method not in allowed_methods:
            self._send_error(
                HTTPStatus.METHOD_NOT_ALLOWED,
                "method_not_allowed",
                f"Method {method} is not allowed on {path}.",
                extra_headers={"Allow": ", ".join(allowed_methods)},
            )
            return

        if path in STATIC_ASSETS:
            self._handle_static(path)
        elif path == "/api/model":
            self._handle_model()
        elif path == "/api/generate":
            self._handle_generate()

    def _handle_static(self, path: str) -> None:
        filename, content_type = STATIC_ASSETS[path]
        asset_path = (self.server.web_dir / filename).resolve()
        if not asset_path.is_file() or asset_path.parent != self.server.web_dir:
            self._send_error(
                HTTPStatus.NOT_FOUND,
                "not_found",
                "Requested interface asset is unavailable.",
            )
            return
        content = asset_path.read_bytes()
        headers = {
            "Cache-Control": "no-cache",
            "Content-Security-Policy": "default-src 'self'",
        }
        self._send_bytes(HTTPStatus.OK, content, content_type, extra_headers=headers)

    def _handle_model(self) -> None:
        metadata = self.server.engine.metadata
        payload = {
            **metadata.to_dict(),
            "defaults": GenerationDefaults().to_dict(),
            "limits": input_limits_dict(),
        }
        self._send_json(HTTPStatus.OK, payload)

    def _read_json_body(self) -> Any:
        raw_content_type = self.headers.get("Content-Type", "")
        media_type = raw_content_type.split(";", 1)[0].strip().lower()
        if media_type != "application/json":
            raise RequestValidationError(
                HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
                "unsupported_media_type",
                "Content-Type must be application/json.",
            )

        raw_length = self.headers.get("Content-Length")
        if raw_length is None:
            raise RequestValidationError(
                HTTPStatus.BAD_REQUEST,
                "invalid_content_length",
                "A valid Content-Length header is required.",
            )
        try:
            content_length = int(raw_length)
        except ValueError as exc:
            raise RequestValidationError(
                HTTPStatus.BAD_REQUEST,
                "invalid_content_length",
                "Content-Length must be a valid integer.",
            ) from exc
        if content_length < 0:
            raise RequestValidationError(
                HTTPStatus.BAD_REQUEST,
                "invalid_content_length",
                "Content-Length cannot be negative.",
            )
        if content_length > MAX_BODY_BYTES:
            raise RequestValidationError(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                "payload_too_large",
                f"Request body exceeds the {MAX_BODY_BYTES}-byte limit.",
            )

        raw_bytes = self.rfile.read(content_length)
        if len(raw_bytes) != content_length:
            raise RequestValidationError(
                HTTPStatus.BAD_REQUEST,
                "incomplete_body",
                "Request body was truncated.",
            )

        try:
            text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise RequestValidationError(
                HTTPStatus.BAD_REQUEST,
                "invalid_utf8",
                "Request body must be valid UTF-8.",
            ) from exc

        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            raise RequestValidationError(
                HTTPStatus.BAD_REQUEST,
                "invalid_json",
                "Request body is not valid JSON.",
            ) from exc

    def _handle_generate(self) -> None:
        try:
            body = self._read_json_body()
            request = validate_generate_payload(body)
        except RequestValidationError as exc:
            self._send_error(exc.status, exc.code, exc.message, details=exc.details)
            return

        if not self.server.generation_lock.acquire(blocking=False):
            self._send_error(
                HTTPStatus.CONFLICT,
                "model_busy",
                "Another generation request is already in progress. Wait for it to finish and try again.",
            )
            return

        try:
            result = self.server.engine.generate(request)
        except UnsupportedCharactersError as exc:
            self._send_error(
                HTTPStatus.BAD_REQUEST,
                "unsupported_characters",
                "The prompt contains characters outside this model's vocabulary.",
                details={"characters": exc.characters},
            )
            return
        except Exception:
            logger.exception("Unexpected failure during inference")
            self._send_error(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                "inference_failed",
                "Text generation failed unexpectedly.",
            )
            return
        finally:
            self.server.generation_lock.release()

        self._send_json(HTTPStatus.OK, result.to_dict())

    def do_GET(self) -> None:
        self._dispatch("GET")

    def do_POST(self) -> None:
        self._dispatch("POST")

    def do_PUT(self) -> None:
        self._dispatch("PUT")

    def do_DELETE(self) -> None:
        self._dispatch("DELETE")

    def do_PATCH(self) -> None:
        self._dispatch("PATCH")

    def do_HEAD(self) -> None:
        self._dispatch("HEAD")

    def do_OPTIONS(self) -> None:
        self._dispatch("OPTIONS")


def create_server(
    engine: InferenceEngine,
    *,
    port: int = DEFAULT_PORT,
    web_dir: Path = DEFAULT_WEB_DIR,
) -> KenAIServer:
    """Create a loopback-only HTTP server for a loaded InferenceEngine."""
    if not isinstance(port, int) or isinstance(port, bool) or not 0 <= port <= 65535:
        raise ValueError("port must be an integer between 0 and 65535.")
    return KenAIServer((DEFAULT_HOST, port), engine, web_dir=web_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "mps", "cuda"],
        default=DEFAULT_DEVICE,
    )
    parser.add_argument("--threads", type=int, default=DEFAULT_THREADS)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        engine = InferenceEngine.from_checkpoint(
            args.checkpoint,
            device=args.device,
            threads=args.threads,
        )
        server = create_server(engine, port=args.port)
    except (ValueError, OSError) as exc:
        parser.exit(2, f"Server startup error: {exc}\n")

    print(f"http://{DEFAULT_HOST}:{server.actual_port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
