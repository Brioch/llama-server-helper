"""Flask web UI. Imports the core directly; state comes from process.status()."""

import io
import shlex
import threading
import uuid

from flask import Flask, Response, abort, jsonify, redirect, render_template, request, url_for

from . import config as C
from . import process as P
from . import runner as R

JOBS: dict[str, dict] = {}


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


def create_app(config_path=None, runner=None) -> Flask:
    app = Flask(__name__)
    app.config["LSH_CONFIG"] = config_path
    app.config["LSH_RUNNER"] = runner

    def load() -> C.Config:
        cfg = C.load(app.config["LSH_CONFIG"])
        if app.config["LSH_RUNNER"]:
            cfg.settings.runner = app.config["LSH_RUNNER"]
        return cfg

    def live() -> dict:
        return {st.instance.label: st for st in P.status() if st.state != "dead"}

    def status_json() -> dict:
        sts = P.status()
        return {
            "instances": [
                {"label": st.instance.label, "state": st.state, "health": st.health, "port": st.instance.port,
                 "pid": st.instance.pid, "runner": st.instance.runner, "started_at": st.instance.started_at}
                for st in sts if st.state != "dead"],
            "exited": [
                {"label": st.instance.label, "exited_at": st.exited_at, "log_tail": st.log_tail,
                 "log": st.instance.log}
                for st in sts if st.state == "dead"],
        }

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
        return render_template("index.html", cfg=cfg, models=models, missing=missing, live=live())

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
            entry = {k: v for k, v in request.form.items() if v != ""}
            try:
                C.write_defaults(cfg, entry)
            except C.Error as e:
                return render_template("defaults.html", cfg=cfg, fields=C.FIELDS, form=request.form,
                                       hints=_hints(cfg.defaults_from_config), error=str(e)), 400
            return redirect(url_for("index"))
        return render_template("defaults.html", cfg=cfg, fields=C.FIELDS, form=_hints(cfg.defaults_from_file),
                               hints=_hints(cfg.defaults_from_config), error=None)

    @app.get("/api/hf/files")
    def api_hf_files():
        from . import hf
        repo = request.args.get("repo", "").strip()
        if not repo:
            return jsonify(error="repo is required"), 400
        return jsonify(files=hf.list_gguf(repo))

    def _prefill(m: C.Model) -> dict:
        out = {"label": m.label, "file": m.file}
        for k, v in m.raw.items():
            if k == "extra_args":
                out[k] = shlex.join(v)
            elif isinstance(v, bool):
                out[k] = "true" if v else "false"
            else:
                out[k] = v
        return out

    def model_form(cfg: C.Config, editing: C.Model | None):
        form = request.form if request.method == "POST" else (_prefill(editing) if editing else request.args)
        ctx = {"cfg": cfg, "fields": C.FIELDS, "files": C.discover(cfg.settings.models_dir),
               "form": form, "editing": editing, "hints": _hints(cfg.model_defaults)}
        if request.method == "POST":
            entry = {k: v for k, v in request.form.items() if v != "" and k != "force"}
            try:
                if editing:
                    C.write_model(cfg, entry, force=True)
                    if entry.get("label") != editing.label and editing.source.startswith("models.d/"):
                        C.remove_model(cfg, editing.label)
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

    @app.post("/api/start")
    def api_start():
        data = request.get_json(silent=True) or {}
        label = data.get("label")
        if not label:
            return jsonify(error="label is required"), 400
        inst = P.start(load(), label, port=data.get("port"))
        return jsonify(label=inst.label, pid=inst.pid, port=inst.port)

    @app.post("/api/stop")
    def api_stop():
        data = request.get_json(silent=True) or {}
        return jsonify(stopped=P.stop(load(), data.get("label") or None))

    @app.post("/api/dismiss")
    def api_dismiss():
        data = request.get_json(silent=True) or {}
        return jsonify(cleared=P.dismiss(data.get("label") or None))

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

    @app.post("/api/pull")
    def api_pull():
        data = request.get_json(silent=True) or {}
        job_id = start_job(load(), data.get("repo_id", ""), data.get("filename", ""), data.get("label") or None)
        return jsonify(job=job_id), 202

    @app.get("/api/jobs/<job_id>")
    def api_job(job_id):
        return jsonify(JOBS.get(job_id) or abort(404))

    return app
