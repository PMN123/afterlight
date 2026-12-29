"""Loopback-only UI for fixed synthetic experiments. No input text, files or DSNs."""

import base64
import contextlib
import json
import mimetypes
from http.server import BaseHTTPRequestHandler, HTTPServer

from .film import MODES
from .model import MAX_READS
from .study import ROOT, snapshot
from .telemetry import capture

STATIC = {
    "/": "index.html",
    **{
        "/" + name: name
        for name in (
            "index.html",
            "static/app.js",
            "static/style.css",
            "static/mark.svg",
            "static/art/light-on.png",
            "static/art/light-off.png",
            "static/art/light-gap.png",
            "evidence/captures.js",
            "evidence/summary.json",
            "evidence/sweep.csv",
        )
    },
}


class Handler(BaseHTTPRequestHandler):
    timeout = 5

    def handle(self):
        # The browser may close a request while navigating.
        with contextlib.suppress(BrokenPipeError, ConnectionResetError):
            super().handle()

    def log_message(self, *args):
        pass

    def respond(self, body, mime="application/json", status=200):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; style-src 'self' 'unsafe-inline'; object-src 'none'; "
            "frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
        )
        self.end_headers()
        self.wfile.write(body)

    def origin(self):
        return f"127.0.0.1:{self.server.server_port}"

    def do_GET(self):
        if self.headers.get("Host") != self.origin():
            return self.respond(b"{}", status=403)
        name = STATIC.get(self.path)
        if not name or not (ROOT / name).is_file():
            return self.respond(b"{}", status=404)
        mime = mimetypes.guess_type(name)[0] or "application/octet-stream"
        self.respond((ROOT / name).read_bytes(), mime)

    def do_POST(self):
        if (
            self.path != "/run"
            or self.headers.get("Host") != self.origin()
            or self.headers.get("Origin") != "http://" + self.origin()
        ):
            return self.respond(b"{}", status=403)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 1 <= length <= 100 or self.headers.get("Content-Type") != "application/json":
                raise ValueError
            body = json.loads(self.rfile.read(length))
            if not isinstance(body, dict) or set(body) != {"phase", "budget"}:
                raise ValueError
            p, b = body["phase"], body["budget"]
            if type(p) is not int or type(b) is not int or not (0 <= p <= 23 and 1 <= b <= MAX_READS):
                raise ValueError
        except (ValueError, TypeError):
            return self.respond(b"{}", status=400)
        traces, raw = [], {}
        for mode in MODES:
            view, envelope = snapshot(self.server.recorder, p, mode, b)
            traces.append(view)
            raw[mode] = base64.b64encode(envelope).decode("ascii")
        self.respond(json.dumps({"traces": traces, "raw": raw}).encode())


def serve(port=0):
    with HTTPServer(("127.0.0.1", port), Handler) as server, capture() as recorder:
        server.recorder = recorder
        print(f"Afterlight  http://127.0.0.1:{server.server_port}/  ·  Ctrl+C to close", flush=True)
        with contextlib.suppress(KeyboardInterrupt):
            server.serve_forever()
