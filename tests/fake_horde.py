"""In-process stand-in for the AI Horde API: the worker lookup and maintenance calls, recorded."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class FakeHorde:
    def __init__(self, worker_name="w"):
        self.calls = []  # (method, path, body)
        self.maintenance = []
        self.updates = []  # PUT bodies other than maintenance
        self.deleted = []
        self.online = True
        self.others = {"Other-Worker": {"id": "oid", "name": "Other-Worker", "online": False}}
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
                name = self.path.removeprefix("/api/v2/workers/name/")
                if name in fake.others:
                    self.reply(fake.others[name])
                elif self.path == f"/api/v2/workers/name/{fake.worker_name}":
                    self.reply({"id": "wid", "name": fake.worker_name, "online": fake.online, "maintenance_mode": False,
                                "models": ["koboldcpp/Model-A"], "bridge_agent": "KoboldCppEmbedWorker:2:x",
                                "max_context_length": 16384, "max_length": 512, "requests_fulfilled": 42,
                                "performance": "15.8 tokens per second", "uptime": 90061, "kudos_rewards": 1234.5})
                elif self.path.startswith("/api/v2/workers/name/"):
                    self.reply({"message": "Worker not found"}, 404)
                elif self.path == "/api/v2/status/models?type=text":
                    self.reply([{"name": "koboldcpp/Small", "queued": 10.0, "jobs": 1.0, "count": 3, "eta": 4},
                                {"name": "koboldcpp/Busy", "queued": 7708.0, "jobs": 23.0, "count": 2, "eta": 120}])
                elif self.path == "/api/v2/stats/text/totals":
                    self.reply({"day": {"requests": 400, "tokens": 2_500_000}, "month": {"requests": 9000, "tokens": 1}})
                elif self.path == "/api/v2/stats/text/models":
                    self.reply({"day": {"koboldcpp/Small": 100, "koboldcpp/Busy": 300, "koboldcpp/Gone": 0},
                                "month": {}, "total": {}})
                elif self.path == "/api/v2/find_user":
                    self.reply({"worker_ids": ["other", "wid"]})
                elif self.path.startswith("/api/v2/workers/"):
                    wid = self.path.rsplit("/", 1)[1]
                    if method == "PUT" and "maintenance" in body:
                        fake.maintenance.append(body["maintenance"])
                    elif method == "PUT":
                        fake.updates.append((wid, body))
                    elif method == "DELETE":
                        fake.deleted.append(wid)
                    self.reply({"id": wid, "name": fake.worker_name if wid == "wid" else "someone-else"})
                else:
                    self.reply({"message": "not found"}, 404)

            def do_GET(self):
                self.handle_any("GET")

            def do_POST(self):
                self.handle_any("POST")

            def do_PUT(self):
                self.handle_any("PUT")

            def do_DELETE(self):
                self.handle_any("DELETE")

            def log_message(self, *a):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
