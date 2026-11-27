"""tf-console — the HTTP surface.

    sudo-free, stdlib-only panel on :8899 that loads, ejects and chats with the
    TensorFold models on this box, one at a time.

Routes
    GET  /                          the panel
    GET  /api/state                 registry + live status + job log
    POST /api/refresh               rescan the disk for models
    POST /api/models/<id>/load      202, job runs in a thread
    POST /api/models/<id>/eject     202 or 409 when it is not running
    POST /api/models/<id>/recipe    bind a recipe to a model
    GET  /api/recipes               the recipe library
    POST /api/chat                  SSE: delta events, then one stats event
"""
from __future__ import annotations

import json
import os
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import core  # noqa: E402
import runtime  # noqa: E402

HERE = Path(__file__).resolve().parent

# Any address a phone/laptop on the tailnet or home LAN will use to reach this page.
TAILNET = re.compile(
    r"^(localhost|127\.0\.0\.1|\[::1\]"
    r"|100\.\d{1,3}\.\d{1,3}\.\d{1,3}"          # Tailscale CGNAT range
    r"|10\.\d{1,3}\.\d{1,3}\.\d{1,3}"
    r"|192\.168\.\d{1,3}\.\d{1,3}"
    r"|172\.(1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}"
    r"|[a-z0-9-]+\.ts\.net"
    r")(:\d+)?$",
    re.I,
)


def index_bytes() -> bytes:
    path = HERE / "static" / "index.html"
    try:
        return path.read_bytes()
    except OSError:
        return (
            b"<!doctype html><meta charset=utf-8><title>tf-console</title>"
            b"<p>static/index.html is missing. The API is up: try /api/state.</p>"
        )


def make_handler(console: runtime.Console):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "tf-console/1.0"

        def log_message(self, fmt, *args):  # keep the journal readable
            sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

        def end_headers(self):
            origin = self._cors_origin()
            if origin:
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Access-Control-Allow-Headers", "Content-Type")
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.send_header("Vary", "Origin")
            super().end_headers()

        def _cors_origin(self):
            """Let the standalone file:// page and any Tailscale/LAN host talk here.

            A page opened from disk sends Origin: null; anything on the tailnet or a
            private range is allowed. Arbitrary public origins are not, so a random
            website cannot eject a model just because it guessed the address.
            """
            origin = self.headers.get("Origin")
            if not origin or origin == "null":
                return "*"
            m = re.match(r"^https?://([^/]+)$", origin)
            return origin if (m and TAILNET.match(m.group(1))) else None

        def do_OPTIONS(self):  # noqa: N802
            self.send_response(204)
            self.send_header("Content-Length", "0")
            self.end_headers()

        # ---- helpers -------------------------------------------------
        def _json(self, obj, code: int = 200) -> None:
            body = json.dumps(obj, default=str).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _body(self) -> dict:
            raw = getattr(self, "_raw", b"")
            if not raw:
                return {}
            try:
                return json.loads(raw) or {}
            except ValueError:
                return {}

        def _sse(self, obj) -> None:
            self.wfile.write(b"data: " + json.dumps(obj).encode() + b"\n\n")
            self.wfile.flush()

        # ---- routes --------------------------------------------------
        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                body = index_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path == "/api/state":
                self._json(console.state())
                return
            if path == "/api/recipes":
                self._json(console.recipes)
                return
            if path == "/api/system":
                self._json(console.gauges())
                return
            if path == "/api/job":
                self._json(console.job.as_dict() if console.job else {"state": "idle"})
                return
            if path == "/healthz":
                self._json({"ok": True})
                return
            self._json({"error": "not found", "path": path}, 404)

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?")[0]
            # Always drain the body: leaving bytes unread desyncs keep-alive and the
            # leftover shows up as "Bad request syntax" on the next request.
            length = int(self.headers.get("Content-Length") or 0)
            self._raw = self.rfile.read(length) if length else b""
            try:
                if path == "/api/refresh":
                    reg = console.refresh(force=True)
                    self._json({"models": reg["models"], "last_diff": reg.get("last_diff", {})})
                    return
                if path == "/api/chat":
                    self._chat(self._body())
                    return
                m = re.fullmatch(r"/api/models/([^/]+)/(load|eject|reload|recipe|overrides|overrides-clear|hermes)", path)
                if m:
                    mid, action = m.group(1), m.group(2)
                    if action == "recipe":
                        body = self._body()
                        self._json(console.set_recipe(mid, body.get("recipe") or None))
                        return
                    if action == "hermes":
                        body = self._body()
                        self._json(console.set_hermes_backend(mid, bool(body.get("on", True))))
                        return
                    if action == "overrides":
                        body = self._body()
                        self._json(console.set_overrides(mid, body.get("context"), body.get("parallel"),
                                                         body.get("temperature")))
                        return
                    if action == "overrides-clear":
                        self._json(console.clear_overrides(mid))
                        return
                    if action == "reload":
                        body = self._body()
                        job = console.reload_model(mid, body.get("recipe"), body.get("context"),
                                                  body.get("parallel"), body.get("temperature"))
                        self._json({"job": job.as_dict(20)}, 202)
                        return
                    job = console.start_job(action, mid)
                    self._json({"job": job.as_dict(20)}, 202)
                    return
            except KeyError as exc:
                self._json({"error": f"unknown model {exc.args[0]}"}, 404)
                return
            except ValueError as exc:
                self._json({"error": str(exc)}, 409)
                return
            except RuntimeError as exc:
                self._json({"error": str(exc)}, 409)
                return
            self._json({"error": "not found", "path": path}, 404)

        def _chat(self, body: dict) -> None:
            messages = body.get("messages") or []
            if not messages and body.get("prompt"):
                messages = [{"role": "user", "content": str(body["prompt"])}]
            model_id = body.get("model") or "qwen38-flash-next"
            models = console.registry.get("models", [])
            model = next((m for m in models if m["id"] == model_id), None)
            if model is None:
                self._json({"error": f"unknown model {model_id}"}, 404)
                return
            served = runtime.served_models(int(model.get("port") or 8888))
            if not served:
                self._json({"error": "that model is not serving right now"}, 409)
                return
            served_name = next((s.get("id") for s in served if s.get("id")), model["label"])

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            try:
                for kind, payload in console.runtime.chat_stream(
                    int(model.get("port") or 8888),
                    served_name,
                    messages,
                    max_tokens=int(body.get("max_tokens") or 4096),
                    temperature=float(body.get("temperature") or 0.7),
                ):
                    self._sse({"type": kind, kind: payload})
            except (BrokenPipeError, ConnectionResetError):
                return
            finally:
                self.close_connection = True

    return Handler


def main() -> None:
    home = Path(os.environ.get("TF_CONSOLE_HOME", Path.home()))
    root = Path(os.environ.get("TF_CONSOLE_ROOT", HERE))
    port = int(os.environ.get("TF_CONSOLE_PORT", "8899"))
    console = runtime.Console(root, home)
    console.refresh(force=True)
    httpd = ThreadingHTTPServer(("0.0.0.0", port), make_handler(console))
    httpd.daemon_threads = True
    print(f"tf-console on http://0.0.0.0:{port}  (root={root} home={home})", flush=True)
    httpd.serve_forever()


if __name__ == "__main__":
    main()
