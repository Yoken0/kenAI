"""Integration and contract tests for the local HTTP inference service."""

import http.client
from html.parser import HTMLParser
import io
import json
from pathlib import Path
import re
import socket
import tempfile
import threading
import unittest
from unittest.mock import patch

from kenai import serve
from kenai.inference import InferenceEngine
from test_inference import save_tiny_checkpoint


class ServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        cls.web_dir = cls.root / "web"
        cls.web_dir.mkdir()
        (cls.web_dir / "index.html").write_text("<!doctype html><html><body>kenAI</body></html>", encoding="utf-8")
        (cls.web_dir / "app.js").write_text("console.log('kenai');", encoding="utf-8")
        (cls.web_dir / "styles.css").write_text("body { margin: 0; }", encoding="utf-8")

        cls.checkpoint_path = save_tiny_checkpoint(cls.root / "tiny.pt", chars="abc\n", block_size=8, step=24)
        cls.engine = InferenceEngine.from_checkpoint(cls.checkpoint_path, device="cpu", threads=1)
        cls.server = serve.create_server(cls.engine, port=0, web_dir=cls.web_dir)
        cls.port = cls.server.actual_port
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=2)
        cls.temporary.cleanup()

    def request(
        self,
        method: str,
        path: str,
        *,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, http.client.HTTPMessage, bytes]:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            req_headers = dict(headers or {})
            if body is not None and "Content-Length" not in req_headers:
                req_headers["Content-Length"] = str(len(body))
            conn.request(method, path, body=body, headers=req_headers)
            resp = conn.getresponse()
            data = resp.read()
            return resp.status, resp.headers, data
        finally:
            conn.close()

    def post_json(
        self,
        payload: dict | list | str,
        *,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, http.client.HTTPMessage, dict]:
        raw = json.dumps(payload).encode("utf-8")
        req_headers = {"Content-Type": "application/json"}
        if headers:
            req_headers.update(headers)
        status, resp_headers, data = self.request(
            "POST", "/api/generate", body=raw, headers=req_headers
        )
        return status, resp_headers, json.loads(data.decode("utf-8"))

    def test_model_metadata_static_allowlist_and_load_once_generation(self) -> None:
        status, headers, body = self.request("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn("text/html", headers.get("Content-Type", ""))
        self.assertIsNone(headers.get("Access-Control-Allow-Origin"))
        self.assertIn(b"kenAI", body)

        for asset, mime in (
            ("/app.js", "application/javascript"),
            ("/styles.css", "text/css"),
        ):
            s, h, _ = self.request("GET", asset)
            self.assertEqual(s, 200)
            self.assertIn(mime, h.get("Content-Type", ""))

        status, _, raw_model = self.request("GET", "/api/model")
        self.assertEqual(status, 200)
        model_info = json.loads(raw_model.decode("utf-8"))
        self.assertEqual(model_info["checkpoint_label"], "tiny.pt")
        self.assertEqual(model_info["step"], 24)
        self.assertEqual(model_info["block_size"], 8)
        self.assertEqual(model_info["vocab_size"], 4)
        self.assertEqual(model_info["device"], "cpu")
        self.assertEqual(model_info["defaults"]["max_new_tokens"], 400)
        self.assertEqual(model_info["limits"]["max_prompt_characters"], 8192)

        with patch("kenai.inference.torch.load", side_effect=AssertionError("reloaded!")):
            s1, _, res1 = self.post_json(
                {
                    "prompt": "ab",
                    "max_new_tokens": 6,
                    "temperature": 0.8,
                    "top_k": 3,
                    "seed": 1337,
                }
            )
            s2, _, res2 = self.post_json(
                {
                    "prompt": "ab",
                    "max_new_tokens": 6,
                    "temperature": 0.8,
                    "top_k": None,
                    "seed": 1337,
                }
            )
            s_empty, _, res_empty = self.post_json({"max_new_tokens": 3})
            s_zero, _, res_zero = self.post_json({"prompt": "ab", "max_new_tokens": 0})

        self.assertEqual(s1, 200)
        self.assertEqual(res1["prompt"], "ab")
        self.assertEqual(res1["effective_prompt"], "ab")
        self.assertEqual(res1["text"], res1["effective_prompt"] + res1["completion"])
        self.assertEqual(res1["generated_characters"], 6)
        self.assertEqual(res1["model"]["checkpoint_label"], "tiny.pt")
        self.assertEqual(res1["model"]["step"], 24)
        self.assertEqual(res1["model"]["device"], "cpu")
        self.assertEqual(s2, 200)
        self.assertIsNone(res2["settings"]["top_k"])
        self.assertEqual(s_empty, 200)
        self.assertEqual(res_empty["prompt"], "")
        self.assertEqual(res_empty["effective_prompt"], "\n")
        self.assertEqual(res_empty["generated_characters"], 3)
        self.assertEqual(s_zero, 200)
        self.assertEqual(res_zero["completion"], "")
        self.assertEqual(res_zero["generated_characters"], 0)

    def test_validation_and_error_status_mapping(self) -> None:
        # 400: unsupported characters
        status, _, err = self.post_json({"prompt": "a🙂"})
        self.assertEqual(status, 400)
        self.assertEqual(err["error"]["code"], "unsupported_characters")
        self.assertEqual(err["error"]["details"]["characters"], ["🙂"])

        # 400: unknown fields, booleans, bad types, out of bounds
        invalid_payloads = [
            ["not-an-object"],
            {"prompt": "a", "extra": 1},
            {"prompt": 123},
            {"prompt": "a" * 8193},
            {"max_new_tokens": True},
            {"max_new_tokens": -1},
            {"max_new_tokens": 2001},
            {"temperature": False},
            {"temperature": 0},
            {"temperature": 5.1},
            {"top_k": True},
            {"top_k": 0},
            {"top_k": 100001},
            {"seed": True},
            {"seed": -1},
            {"seed": 2147483648},
        ]
        for payload in invalid_payloads:
            with self.subTest(payload=str(payload)[:60]):
                st, _, body = self.post_json(payload)
                self.assertEqual(st, 400)
                self.assertIn("error", body)

        # 400: invalid UTF-8 and malformed JSON / NaN
        for raw in (b"\xff\xfe", b"{not json", b'{"temperature": NaN}'):
            st, _, _ = self.request(
                "POST",
                "/api/generate",
                body=raw,
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(st, 400)

        # 403: disallowed Host or cross-origin Origin
        st, _, _ = self.request(
            "GET",
            "/api/model",
            headers={"Host": "evil.example:8765"},
        )
        self.assertEqual(st, 403)
        st, _, _ = self.post_json(
            {"prompt": "a"},
            headers={"Origin": "http://evil.example"},
        )
        self.assertEqual(st, 403)
        st, _, _ = self.post_json(
            {"prompt": "a"},
            headers={"Origin": f"http://127.0.0.1:{self.port}"},
        )
        self.assertEqual(st, 200)

        # 404: unknown routes and blocked repo files
        for path in ("/unknown", "/kenai/train.py", "/../PLAN.md", "/api/unknown"):
            st, _, _ = self.request("GET", path)
            self.assertEqual(st, 404)

        # 405: unsupported methods
        for method, path in (
            ("POST", "/api/model"),
            ("GET", "/api/generate"),
            ("DELETE", "/api/generate"),
        ):
            st, hdrs, _ = self.request(method, path)
            self.assertEqual(st, 405)
            self.assertTrue(hdrs.get("Allow"))

        # 413: oversized body (> 256 KiB)
        oversized = b'{"prompt": "' + (b"a" * (serve.MAX_BODY_BYTES + 1)) + b'"}'
        st, _, _ = self.request(
            "POST",
            "/api/generate",
            body=oversized,
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(st, 413)

        # 415: unsupported Content-Type
        st, _, _ = self.request(
            "POST",
            "/api/generate",
            body=b'{"prompt": "a"}',
            headers={"Content-Type": "text/plain"},
        )
        self.assertEqual(st, 415)

    def test_concurrent_request_returns_409_and_lock_recovers_after_failure(self) -> None:
        entered = threading.Event()
        release = threading.Event()
        original_generate = self.engine.generate

        def slow_generate(req):
            entered.set()
            release.wait(timeout=5)
            return original_generate(req)

        first_result: dict = {}

        def run_first():
            first_result["response"] = self.post_json({"prompt": "ab", "max_new_tokens": 2})

        with patch.object(self.engine, "generate", side_effect=slow_generate):
            t1 = threading.Thread(target=run_first)
            t1.start()
            self.assertTrue(entered.wait(timeout=5))

            st_busy, _, body_busy = self.post_json({"prompt": "ab", "max_new_tokens": 2})
            self.assertEqual(st_busy, 409)
            self.assertEqual(body_busy["error"]["code"], "model_busy")

            release.set()
            t1.join(timeout=5)

        self.assertEqual(first_result["response"][0], 200)

        # Simulate unexpected failure and verify lock is released and no trace leaks.
        with patch.object(self.engine, "generate", side_effect=RuntimeError("/secret/path boom")), patch.object(
            serve.logger, "exception"
        ):
            st_err, _, body_err = self.post_json({"prompt": "ab", "max_new_tokens": 2})
        self.assertEqual(st_err, 500)
        self.assertEqual(body_err["error"]["code"], "inference_failed")
        self.assertNotIn("/secret/path", json.dumps(body_err))

        st_ok, _, _ = self.post_json({"prompt": "ab", "max_new_tokens": 2})
        self.assertEqual(st_ok, 200)

    def test_default_web_assets_are_served_with_strict_csp(self) -> None:
        real_server = serve.create_server(self.engine, port=0)
        real_thread = threading.Thread(target=real_server.serve_forever, daemon=True)
        real_thread.start()
        try:
            port = real_server.actual_port
            for path, mime in (
                ("/", "text/html"),
                ("/app.js", "application/javascript"),
                ("/styles.css", "text/css"),
            ):
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                try:
                    conn.request("GET", path)
                    resp = conn.getresponse()
                    body = resp.read().decode("utf-8")
                    self.assertEqual(resp.status, 200)
                    self.assertIn(mime, resp.headers.get("Content-Type", ""))
                    self.assertEqual(
                        resp.headers.get("Content-Security-Policy"),
                        "default-src 'self'",
                    )
                    if path == "/":
                        self.assertIn('<script src="/app.js" defer></script>', body)
                        self.assertNotIn("innerHTML", body)
                finally:
                    conn.close()
        finally:
            real_server.shutdown()
            real_server.server_close()
            real_thread.join(timeout=2)

    def test_web_ui_dom_ids_labels_and_text_only_safety(self) -> None:
        web_dir = serve.DEFAULT_WEB_DIR
        html_text = (web_dir / "index.html").read_text(encoding="utf-8")
        js_text = (web_dir / "app.js").read_text(encoding="utf-8")

        ids: set[str] = set()
        label_targets: list[str] = []

        class Inspector(HTMLParser):
            def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
                attr_map = dict(attrs)
                if "id" in attr_map and attr_map["id"]:
                    ids.add(attr_map["id"])
                if tag == "label" and "for" in attr_map and attr_map["for"]:
                    label_targets.append(attr_map["for"])
                for key in attr_map:
                    if key.lower().startswith("on"):
                        raise AssertionError(f"Inline event handler not allowed: {key}")
                if tag == "script" and "src" not in attr_map:
                    raise AssertionError("Inline <script> not allowed under strict CSP")
                if tag == "style":
                    raise AssertionError("Inline <style> not allowed under strict CSP")

        Inspector().feed(html_text)
        for target in label_targets:
            self.assertIn(target, ids, f"Label target missing id: {target}")

        referenced_ids = set(re.findall(r'getElementById\("([^"]+)"\)', js_text))
        self.assertTrue(referenced_ids)
        self.assertTrue(
            referenced_ids.issubset(ids),
            f"Missing DOM IDs referenced by app.js: {referenced_ids - ids}",
        )
        self.assertNotIn("innerHTML", js_text)
        self.assertNotIn("document.write", js_text)
        self.assertNotIn("localStorage", js_text)
        self.assertNotIn("sessionStorage", js_text)

    def test_startup_errors_for_missing_checkpoint_and_occupied_port(self) -> None:
        missing = self.root / "missing.pt"
        stderr = io.StringIO()
        with self.assertRaises(SystemExit) as ctx, patch("sys.stderr", stderr), patch(
            "sys.argv",
            ["kenai.serve", "--checkpoint", str(missing), "--device", "cpu", "--threads", "1"],
        ):
            serve.main()
        self.assertEqual(ctx.exception.code, 2)
        self.assertIn("Server startup error", stderr.getvalue())

        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        occupied_port = sock.getsockname()[1]
        try:
            stderr2 = io.StringIO()
            with self.assertRaises(SystemExit) as ctx2, patch("sys.stderr", stderr2), patch(
                "sys.argv",
                [
                    "kenai.serve",
                    "--checkpoint",
                    str(self.checkpoint_path),
                    "--device",
                    "cpu",
                    "--threads",
                    "1",
                    "--port",
                    str(occupied_port),
                ],
            ):
                serve.main()
            self.assertEqual(ctx2.exception.code, 2)
            self.assertIn("Server startup error", stderr2.getvalue())
        finally:
            sock.close()


if __name__ == "__main__":
    unittest.main()
