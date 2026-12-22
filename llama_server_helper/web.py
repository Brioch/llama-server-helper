"""Flask web UI. Imports the core directly; state comes from process.status()."""

import hmac
import io
import json
import secrets
import shlex
import threading
import time
import uuid
from urllib.parse import urlsplit

from flask import Flask, Response, abort, jsonify, redirect, render_template, request, url_for

from . import config as C
from . import gguf as G
from . import meta as M
from . import process as P
from . import runner as R

JOBS: dict[str, dict] = {}
EVENTS_INTERVAL = 10  # seconds between status checks of /api/events
KEEP_ALIVE = 30  # seconds of silence before a stream sends a comment, so a closed tab's thread ends
LOG_LINES = 200
FOLLOW_INTERVAL = 1  # seconds between checks of a followed log or job
WEB_THREADS = 32  # each open tab holds up to three streams, one thread each
CSRF_FIELD = "csrf_token"  # hidden field of every form; fetch() sends the X-CSRF-Token header instead

# Bumped by web actions that change the status, so /api/events sends the change at once.
_changed = threading.Condition()
_generation = 0


def _bump() -> None:
    global _generation
    with _changed:
        _generation += 1
        _changed.notify_all()


def _event(data) -> str:
    return f"data: {json.dumps(data)}\n\n"


def _sse(snapshot, wait, done=None):
    """Yield snapshot() as server-sent events when it changes, calling wait() between checks."""
    last, sent = None, time.monotonic()
    while True:
        data = snapshot()
        text = _event(data)
        if text != last:
            yield text
            last, sent = text, time.monotonic()
            if done and done(data):
                return
        elif time.monotonic() - sent >= KEEP_ALIVE:
            yield ": keep-alive\n\n"
            sent = time.monotonic()
        wait()


def _log_stream(path):
    """The log's last LOG_LINES lines, then whole new lines as they are written."""
    pos, sent = None, time.monotonic()
    while True:
        size = path.stat().st_size if path.is_file() else 0
        if pos is None or size < pos:  # first event, or a new start rewrote the log
            data = path.read_bytes() if size else b""
            pos = data.rfind(b"\n") + 1
            lines = data[:pos].decode(errors="replace").splitlines(keepends=True)
            yield _event({"reset": True, "text": "".join(lines[-LOG_LINES:])})
            sent = time.monotonic()
        elif size > pos:
            with open(path, "rb") as f:
                f.seek(pos)
                chunk = f.read(size - pos)
            end = chunk.rfind(b"\n") + 1  # whole lines only
            if end:
                pos += end
                yield _event({"text": chunk[:end].decode(errors="replace")})
                sent = time.monotonic()
        if time.monotonic() - sent >= KEEP_ALIVE:
            yield ": keep-alive\n\n"
            sent = time.monotonic()
        time.sleep(FOLLOW_INTERVAL)


def _stream(gen) -> Response:
    return Response(gen, mimetype="text/event-stream", headers={"Cache-Control": "no-cache"})


def _pull_job(job: dict, cfg: C.Config, repo_id: str, filename: str, label: str | None) -> None:
    from huggingface_hub.utils import tqdm as hf_tqdm

    from . import hf

    class Progress(hf_tqdm):
        def __init__(self, *a, **kw):
            kw.update(disable=False, file=io.StringIO(), mininterval=3600)
            super().__init__(*a, **kw)

        def update(self, n=1):
            super().update(n)
            job["done"], job["total"] = self.n, self.total

    try:
        existing = cfg.models.get(label) if label else None
        force = existing is not None and existing.source.startswith("models.d/")
        path = hf.pull(cfg, repo_id, filename, label, tqdm_class=Progress, force=force)
        job.update(state="done", path=str(path))
    except Exception as e:  # surfaced to the page, not lost in a thread
        job.update(state="error", error=str(e))


def _find_job(job: dict, cfg: C.Config, label: str, base_model: str | None) -> None:
    from . import hf

    def progress(phase, done, total, detail=""):
        job.update(phase=phase, done=done, total=total, detail=detail)

    try:
        m = cfg.get(label)
        job.update(state="done", result=hf.find_repo(cfg.settings.models_dir, m.file, base_model, progress))
    except Exception as e:
        job.update(state="error", error=str(e))


def create_app(config_path=None, runner=None) -> Flask:
    app = Flask(__name__)
    app.jinja_env.filters["bytes"] = G.human_bytes
    app.jinja_env.filters["ctx"] = lambda n: f"{n // 1024}k" if n and n % 1024 == 0 else n
    app.config["LSH_CONFIG"] = config_path
    app.config["LSH_RUNNER"] = runner
    app.config["CSRF_TOKEN"] = secrets.token_urlsafe(32)  # new on each start: open pages must be reloaded

    def load() -> C.Config:
        cfg = C.load(app.config["LSH_CONFIG"])
        if app.config["LSH_RUNNER"]:
            cfg.settings.runner = app.config["LSH_RUNNER"]
        return cfg

    def live() -> dict:
        return {st.instance.label: st for st in P.status() if st.state != "dead"}

    def status_json() -> dict:
        sts = P.status()
        try:
            cfg = load()
        except C.Error:
            cfg = None  # config being edited by hand and broken: still report what runs
        return {
            "instances": [
                {"label": st.instance.label, "state": st.state, "health": st.health, "port": st.instance.port,
                 "pid": st.instance.pid, "runner": st.instance.runner, "engine": st.instance.engine,
                 "started_at": st.instance.started_at,
                 "config_changed": cfg is not None and P.config_changed(cfg, st.instance)}
                for st in sts if st.state != "dead"],
            "exited": [
                {"label": st.instance.label, "exited_at": st.exited_at, "log_tail": st.log_tail,
                 "log": st.instance.log}
                for st in sts if st.state == "dead"],
        }

    @app.context_processor
    def csrf():
        return {"csrf_token": app.config["CSRF_TOKEN"]}

    @app.before_request
    def same_origin_only():
        """Refuse changes sent by other sites: a foreign Origin/Referer, or no token from one of our pages."""
        if request.method in ("GET", "HEAD", "OPTIONS"):
            return None
        source = request.headers.get("Origin") or request.headers.get("Referer")
        foreign = source is not None and urlsplit(source).netloc != request.host
        token = request.headers.get("X-CSRF-Token") or request.form.get(CSRF_FIELD, "")
        if not foreign and hmac.compare_digest(token, app.config["CSRF_TOKEN"]):
            return None
        msg = "refused: this request did not come from a page of this web UI (reload the page and try again)"
        if request.path.startswith("/api/"):
            return jsonify(error=msg), 403
        return render_template("error.html", error=msg), 403

    @app.errorhandler(P.NeedsConfirm)
    def on_needs_confirm(e):
        return jsonify(error=str(e), confirm={"running": [i.label for i in e.running], "alongside": e.alongside_ok}), 409

    @app.errorhandler(C.Error)
    def on_error(e):
        msg = str(e)
        if request.path.startswith("/api/"):
            conflict = ("already running", "is running on port", "already in use", "not tracked", "stop it first")
            code = 409 if any(c in msg for c in conflict) else 400
            return jsonify(error=msg), code
        return render_template("error.html", error=msg), 400

    @app.get("/")
    def index():
        cfg = load()
        models = [m for m in cfg.models.values() if m.exists]
        missing = [m for m in cfg.models.values() if not m.exists]
        infos = M.model_infos(cfg, models)
        models.sort(key=lambda m: not m.favorite)  # stable: favorites first, otherwise unchanged order
        cards = [(m, infos[m.label]) for m in models]
        return render_template("index.html", cfg=cfg, cards=cards, missing=missing, live=live(),
                               facets=_facets(cards), hf_missing=M.missing_repos(cfg),
                               has_hf=any(m.hf_repo for m in models))

    def _facets(cards) -> dict:
        def count(values):
            counts = {}
            for v in values:
                if v:
                    counts[v] = counts.get(v, 0) + 1
            return counts

        order = [label for _, label in G.SIZE_BUCKETS] + ["unknown"]
        sizes = count(i["bucket"] for _, i in cards)
        return {
            "family": sorted(count(i.get("family") for _, i in cards).items(), key=lambda kv: kv[0].lower()),
            "quant": sorted(count(i.get("quant") for _, i in cards).items()),
            "size": sorted(sizes.items(), key=lambda kv: order.index(kv[0])),
            "tags": sorted(count(t for m, _ in cards for t in m.tags).items()),
            "task": sorted(count(i.get("task") for _, i in cards).items()),
            "hftags": sorted(count(t for _, i in cards for t in i.get("hf_tags", [])).items()),
        }

    @app.get("/missing")
    def missing_page():
        cfg = load()
        return render_template("missing.html", cfg=cfg, missing=[m for m in cfg.models.values() if not m.exists])

    def _hints(defaults: dict) -> dict:
        """Display values of inherited defaults, for placeholders."""
        return {k: (shlex.join(v) if k == "extra_args" else "true" if v is True else "false" if v is False else v)
                for k, v in defaults.items()}

    @app.route("/defaults", methods=["GET", "POST"])
    def defaults():
        cfg = load()
        if request.method == "POST":
            entry = {k: v for k, v in request.form.items() if v != "" and k != CSRF_FIELD}
            try:
                C.write_defaults(cfg, entry)
            except C.Error as e:
                return render_template("defaults.html", cfg=cfg, fields=C.FIELDS, form=request.form,
                                       hints=_hints(cfg.defaults_from_config), error=str(e)), 400
            return redirect(url_for("index"))
        return render_template("defaults.html", cfg=cfg, fields=C.FIELDS, form=_hints(cfg.defaults_from_file),
                               hints=_hints(cfg.defaults_from_config), error=None)

    def find_jobs(label: str | None = None) -> list[dict]:
        return [j for j in list(JOBS.values()) if j.get("kind") == "find" and (label is None or j["label"] == label)]

    def dismiss_find_jobs(label: str) -> None:
        for j in find_jobs(label):
            j["dismissed"] = True

    @app.post("/api/find-repo/<label>")
    def api_find_repo(label):
        running = [j for j in find_jobs(label) if j["state"] == "running"]
        if running:  # e.g. the page was reloaded mid-search: rejoin instead of hashing twice
            return jsonify(job=running[0]["id"]), 202
        cfg = load()
        m = cfg.models.get(label) or abort(404)
        base = M.model_infos(cfg, [m])[label].get("base_model")
        dismiss_find_jobs(label)
        job_id = uuid.uuid4().hex[:8]
        JOBS[job_id] = {"id": job_id, "kind": "find", "state": "running", "label": label, "phase": "starting",
                        "done": 0, "total": 0, "detail": "", "result": None, "error": None, "dismissed": False}
        threading.Thread(target=_find_job, args=(JOBS[job_id], cfg, label, base), daemon=True).start()
        return jsonify(job=job_id), 202

    @app.post("/api/models/<label>/favorite")
    def api_favorite(label):
        on = bool((request.get_json(silent=True) or {}).get("on"))
        cfg = load()
        if on and label not in cfg.models:
            abort(404)
        return jsonify(favorite=C.set_favorite(cfg, label, on))

    @app.post("/api/models/<label>/review")
    def api_review(label):
        data = request.get_json(silent=True) or {}
        cfg = load()
        if label not in cfg.models:
            abort(404)
        C.set_review(cfg, label, {k: data[k] for k in ("rating", "comment") if k in data})
        m = load().models[label]
        return jsonify(rating=m.rating, comment=m.comment)

    @app.get("/api/find-jobs")
    def api_find_jobs():
        """Latest undismissed search per model, so the page can resume them after a reload."""
        latest = {j["label"]: j for j in find_jobs() if not j["dismissed"]}
        return jsonify(jobs=list(latest.values()))

    @app.post("/api/jobs/<job_id>/dismiss")
    def api_dismiss_job(job_id):
        job = JOBS.get(job_id) or abort(404)
        job["dismissed"] = True
        return jsonify(dismissed=job_id)

    @app.post("/api/models/<label>/hf-repo")
    def api_set_hf_repo(label):
        repo = C.parse_repo_id((request.get_json(silent=True) or {}).get("repo") or "")
        cfg = load()
        C.set_hf_repo(cfg, label, repo)
        dismiss_find_jobs(label)
        M.refresh_repos([repo], force=True)
        return jsonify(hf_repo=repo)

    @app.post("/api/refresh-meta")
    def api_refresh_meta():
        done = M.refresh(load(), force=True)
        errors = {repo: e["error"] for repo, e in done.items() if e.get("error")}
        return jsonify(refreshed=len(done) - len(errors), errors=errors)

    @app.get("/api/hf/files")
    def api_hf_files():
        from . import hf
        repo = request.args.get("repo", "").strip()
        if not repo:
            return jsonify(error="repo is required"), 400
        repo = C.parse_repo_id(repo)
        return jsonify(repo=repo, files=hf.list_gguf(repo))

    def _prefill(m: C.Model) -> dict:
        out = {"label": m.label, "file": m.file}
        for k, v in m.raw.items():
            if k == "extra_args":
                out[k] = shlex.join(v)
            elif k == "tags":
                out[k] = ", ".join(v)
            elif isinstance(v, bool):
                out[k] = "true" if v else "false"
            else:
                out[k] = v
        return out

    def model_form(cfg: C.Config, editing: C.Model | None):
        form = request.form if request.method == "POST" else (_prefill(editing) if editing else request.args)
        keys = list(C.FIELDS) + ["extra_args"]
        copy_sources = {}
        for m in cfg.models.values():
            if editing is None or m.label != editing.label:
                p = _prefill(m)
                copy_sources[m.label] = {k: p.get(k, "") for k in keys}  # "" clears: copy replaces
        files = C.discover(cfg.settings.models_dir)
        headers = G.infos(cfg.settings.models_dir, files)
        loras = [f for f in files if headers.get(f, {}).get("adapter")]
        ctx = {"cfg": cfg, "fields": C.FIELDS, "files": [f for f in files if f not in loras], "loras": loras,
               "form": form, "editing": editing, "hints": _hints(cfg.model_defaults), "copy_sources": copy_sources}
        if request.method == "POST":
            entry = {k: v for k, v in request.form.items() if v != "" and k not in ("force", CSRF_FIELD)}
            try:
                if editing:
                    entry = {**{k: editing.raw[k] for k in ("rating", "comment") if k in editing.raw}, **entry}
                    C.write_model(cfg, entry, force=True)
                    if entry.get("label") != editing.label and editing.source.startswith("models.d/"):
                        C.remove_model(cfg, editing.label)
                    if entry.get("label") != editing.label and editing.favorite:
                        cfg = C.load(app.config["LSH_CONFIG"])  # the renamed model now exists
                        C.set_favorite(cfg, editing.label, False)
                        C.set_favorite(cfg, entry["label"], True)
                else:
                    C.write_model(cfg, entry, force="force" in request.form)
            except C.Error as e:
                return render_template("add.html", error=str(e), **ctx), 400
            return redirect(url_for("index"))
        return render_template("add.html", error=None, **ctx)

    @app.route("/add", methods=["GET", "POST"])
    def add():
        return model_form(load(), None)

    @app.route("/edit/<label>", methods=["GET", "POST"])
    def edit(label):
        cfg = load()
        m = cfg.models.get(label) or abort(404)
        if m.source == cfg.path.name:
            raise C.Error(f"'{label}' is defined in {cfg.path}; edit that file by hand")
        return model_form(cfg, m)

    def start_job(cfg: C.Config, repo_id: str, filename: str, label: str | None) -> str:
        if not repo_id or not filename:
            raise C.Error("repo id and filename are required")
        repo_id = C.parse_repo_id(repo_id)
        if label:
            C.check_label(label)
        job_id = uuid.uuid4().hex[:8]
        JOBS[job_id] = {"id": job_id, "state": "running", "repo_id": repo_id, "filename": filename,
                        "label": label, "done": 0, "total": 0, "error": None, "path": None}
        threading.Thread(target=_pull_job, args=(JOBS[job_id], cfg, repo_id, filename, label), daemon=True).start()
        return job_id

    @app.route("/pull", methods=["GET", "POST"])
    def pull():
        cfg = load()
        if request.method == "POST":
            f = request.form
            try:
                job_id = start_job(cfg, f.get("repo_id", "").strip(), f.get("filename", "").strip(), f.get("label", "").strip() or None)
            except C.Error as e:
                return render_template("pull.html", error=str(e), form=f, job=None), 400
            return redirect(url_for("pull_job", job_id=job_id))
        return render_template("pull.html", error=None, form=request.args, job=None)

    @app.get("/pull/<job_id>")
    def pull_job(job_id):
        job = JOBS.get(job_id) or abort(404)
        return render_template("pull.html", error=None, form={}, job=job)

    # ---- JSON API

    @app.get("/api/status")
    def api_status():
        return jsonify(status_json())

    @app.get("/api/events")
    def api_events():
        """Server-sent events: the status_json() payload, sent when it changes."""
        seen = _generation

        def wait():
            nonlocal seen
            with _changed:
                _changed.wait_for(lambda: _generation != seen, EVENTS_INTERVAL)
                seen = _generation

        return _stream(_sse(status_json, wait))

    @app.post("/api/start")
    def api_start():
        data = request.get_json(silent=True) or {}
        label = data.get("label")
        if not label:
            return jsonify(error="label is required"), 400
        inst = P.start(load(), label, port=data.get("port"), others=data.get("others") or "ask",
                       horde=bool(data.get("horde")))
        _bump()
        return jsonify(label=inst.label, pid=inst.pid, port=inst.port, notes=inst.notes)

    @app.post("/api/restart")
    def api_restart():
        data = request.get_json(silent=True) or {}
        label = data.get("label")
        if not label:
            return jsonify(error="label is required"), 400
        inst = P.restart(load(), label)
        _bump()
        return jsonify(label=inst.label, pid=inst.pid, port=inst.port)

    @app.post("/api/stop")
    def api_stop():
        data = request.get_json(silent=True) or {}
        stopped = P.stop(load(), data.get("label") or None)
        _bump()
        return jsonify(stopped=stopped)

    @app.post("/api/dismiss")
    def api_dismiss():
        data = request.get_json(silent=True) or {}
        cleared = P.dismiss(data.get("label") or None)
        _bump()
        return jsonify(cleared=cleared)

    @app.post("/api/models/<label>/delete")
    def api_delete(label):
        cfg = load()
        if label in live():
            raise C.Error(f"'{label}' is running; stop it first")
        purge = bool((request.get_json(silent=True) or {}).get("purge"))
        removed = C.remove_model(cfg, label, purge)
        return jsonify(removed=[str(p) for p in removed])

    @app.get("/api/command/<label>")
    def api_command(label):
        cfg = load()
        m = cfg.models.get(label) or abort(404)
        argv = R.command(cfg, m)
        inherited = {k: v for k, v in cfg.model_defaults.items() if k not in m.raw}
        return jsonify(argv=argv, command=shlex.join(argv), inherited=inherited)

    @app.get("/api/logs/<label>")
    def api_logs(label):
        if not C.LABEL_RE.match(label):
            abort(404)
        n = min(int(request.args.get("n", 200)), 5000)
        return Response(P.tail_log(label, n), mimetype="text/plain")

    @app.get("/api/logs/<label>/events")
    def api_log_events(label):
        if not C.LABEL_RE.match(label):
            abort(404)
        return _stream(_log_stream(P.log_path(label)))

    @app.post("/api/pull")
    def api_pull():
        data = request.get_json(silent=True) or {}
        job_id = start_job(load(), data.get("repo_id", ""), data.get("filename", ""), data.get("label") or None)
        return jsonify(job=job_id), 202

    @app.get("/api/jobs/<job_id>")
    def api_job(job_id):
        return jsonify(JOBS.get(job_id) or abort(404))

    @app.get("/api/jobs/<job_id>/events")
    def api_job_events(job_id):
        """The job's progress every FOLLOW_INTERVAL, ending with its final state."""
        job = JOBS.get(job_id) or abort(404)
        return _stream(_sse(lambda: dict(job), lambda: time.sleep(FOLLOW_INTERVAL), done=lambda j: j["state"] != "running"))

    return app


def serve(app: Flask, host: str, port: int) -> None:
    """Run app on gunicorn: one process, since JOBS and _changed live in memory, with a thread per request."""
    from gunicorn.app.base import BaseApplication

    class _App(BaseApplication):
        def load_config(self):
            # Streams never finish on their own, so don't wait 30 s for them on Ctrl-C.
            for k, v in {"bind": f"{host}:{port}", "workers": 1, "worker_class": "gthread", "threads": WEB_THREADS,
                         "graceful_timeout": 2, "control_socket_disable": True}.items():
                self.cfg.set(k, v)

        def load(self):
            return app

    _App().run()
