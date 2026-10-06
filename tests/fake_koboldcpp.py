#!/usr/bin/env python3
"""Stand-in for KoboldCpp: logs argv and the keys of its --config file (never values), serves /api/v1/model."""

import json
import os
import signal
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer


def arg(flag, default=None):
    return sys.argv[sys.argv.index(flag) + 1] if flag in sys.argv else default


model = arg("--model")
port = int(arg("--port", "5001"))
host = arg("--host", "127.0.0.1")
ready_at = time.time() + float(os.environ.get("FAKE_KCPP_DELAY", "0"))

print(json.dumps(sys.argv), flush=True)
with open(arg("--config")) as f:
    print(json.dumps({"config_keys": sorted(json.load(f))}), flush=True)
if not model or not os.path.exists(model):
    print(f"error: model file not found: {model}", flush=True)
    sys.exit(1)


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/api/extra/perf":
            busy = os.path.exists(os.environ.get("FAKE_KCPP_BUSY", "/nonexistent"))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({"idle": 0 if busy else 1, "queue": 0}).encode())
            return
        ok = self.path == "/api/v1/model" and time.time() >= ready_at
        self.send_response(200 if ok else 404)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps({"result": arg("--hordemodelname")} if ok else {}).encode())

    def log_message(self, *a):
        pass


signal.signal(signal.SIGTERM, lambda *a: sys.exit(0))
time.sleep(max(0.0, ready_at - time.time()))  # KoboldCpp only listens once the model is loaded
HTTPServer(("127.0.0.1" if host == "0.0.0.0" else host, port), Handler).serve_forever()
