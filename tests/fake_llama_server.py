#!/usr/bin/env python3
"""Stand-in for llama-server: serves /health, logs argv, exits on SIGTERM."""

import json
import os
import signal
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer


def arg(flag, default=None):
    return sys.argv[sys.argv.index(flag) + 1] if flag in sys.argv else default


model = arg("-m")
host = arg("--host", "127.0.0.1")
port = int(arg("--port", "8080"))
ready_at = time.time() + float(os.environ.get("FAKE_LLAMA_DELAY", "0"))

print(json.dumps(sys.argv), flush=True)
if not model or not os.path.exists(model):
    print(f"error: model file not found: {model}", flush=True)
    sys.exit(1)


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path != "/health":
            self.send_response(404)
            self.end_headers()
            return
        ok = time.time() >= ready_at
        self.send_response(200 if ok else 503)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps({"status": "ok" if ok else "loading model"}).encode())

    def do_POST(self):
        """Chat completion with llama-server's timings: speed is 10 x --spec-draft-n-max (or 10), half the drafts accepted."""
        if self.path != "/v1/chat/completions":
            self.send_response(404)
            self.end_headers()
            return
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        print(json.dumps({"request": body}), flush=True)
        n_max = int(arg("--spec-draft-n-max", "1"))
        timings = {"predicted_n": body.get("max_tokens", 0), "predicted_per_second": 10.0 * n_max}
        if "--spec-type" in sys.argv:
            timings.update(draft_n=4 * n_max, draft_n_accepted=2 * n_max)
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps({"choices": [], "timings": timings}).encode())

    def log_message(self, *a):
        pass


signal.signal(signal.SIGTERM, lambda *a: sys.exit(0))
HTTPServer(("127.0.0.1" if host == "0.0.0.0" else host, port), Handler).serve_forever()
