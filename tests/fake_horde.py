"""In-process stand-in for the AI Horde API: the worker lookup and maintenance calls, recorded."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class FakeHorde:
    def __init__(self, worker_name="w"):
        self.calls = []  # (method, path, body)
        self.maintenance = []
        self.worker_name = worker_name
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def reply(self, data, code=200):
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(data).encode())

            def handle_any(self, method):
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(n)) if n else None
                fake.calls.append((method, self.path, body, self.headers.get("apikey")))
                if self.headers.get("User-Agent", "").startswith("Python-urllib"):
                    self.reply({"message": "blocked like Cloudflare does"}, 403)
                    return
                if self.path == "/api/v2/find_user":
                    self.reply({"worker_ids": ["other", "wid"]})
                elif self.path.startswith("/api/v2/workers/"):
                    wid = self.path.rsplit("/", 1)[1]
                    if method == "PUT":
                        fake.maintenance.append(body["maintenance"])
                    self.reply({"id": wid, "name": fake.worker_name if wid == "wid" else "someone-else"})
                else:
                    self.reply({"message": "not found"}, 404)

            def do_GET(self):
                self.handle_any("GET")

            def do_POST(self):
                self.handle_any("POST")

            def do_PUT(self):
                self.handle_any("PUT")

            def log_message(self, *a):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
