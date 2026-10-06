"""AI Horde support: models are served by KoboldCpp's embedded Horde worker (see runner.koboldcpp_command).

This module names the model after the Horde text model reference
(https://github.com/Haidra-Org/AI-Horde-text-model-reference), so the Horde knows its size, and
switches the worker's maintenance mode around starts and stops, like ~/bin/horde-*-worker.sh did.
"""

import difflib
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from . import __version__
from . import config as C
from .config import Config, Error, state_dir

REFERENCE_URL = "https://raw.githubusercontent.com/Haidra-Org/AI-Horde-text-model-reference/main/db.json"
REFERENCE_TTL = 86400  # seconds before the cached reference is downloaded again
BACKEND_PREFIXES = ("koboldcpp/", "aphrodite/")
KEY_ENV = "AI_HORDE_API_KEY"
AGENT = f"llama-server-helper:{__version__}:local"  # also the User-Agent: Cloudflare blocks urllib's default one


def _get_json(url: str, data=None, method: str | None = None, headers: dict | None = None, timeout: float = 30):
    body = json.dumps(data).encode() if data is not None else None
    req = urllib.request.Request(url, body, method=method or ("POST" if body is not None else "GET"),
                                 headers={"Content-Type": "application/json", "User-Agent": AGENT, **(headers or {})})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read() or b"null")


def _reference_path() -> Path:
    return state_dir() / "horde-models.json"


def reference() -> dict:
    """The Horde text model reference, {name: entry}. Downloaded at most once a day; stale if offline."""
    path = _reference_path()
    if not path.is_file() or time.time() - path.stat().st_mtime > REFERENCE_TTL:
        try:
            data = _get_json(REFERENCE_URL)
            if not isinstance(data, dict):
                raise ValueError("not a mapping")
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data))
            os.replace(tmp, path)
            return data
        except (OSError, ValueError) as e:
            if not path.is_file():
                raise Error(f"cannot download the AI Horde model reference: {e}")
    return json.loads(path.read_text())


def _candidates(cfg: Config, model: C.Model) -> list[str]:
    """Repo ids that are this very model, then their bare names: hf_repo and what it quantizes.

    Fine-tunes, merges and adapters are other models, so the lineage is only followed through
    quantizations. The GGUF header's base_model is not used: it can't tell a quantization of a model
    from a fine-tune of it.
    """
    if not model.hf_repo:
        return []
    from . import meta
    repos = [model.hf_repo]
    for step in meta.model_infos(cfg, [model])[model.label].get("lineage") or []:
        relation = step.get("relation")
        if relation is None and len(repos) == 1 and re.search(r"gguf$", model.hf_repo, re.IGNORECASE):
            relation = "quantized"  # a GGUF repo whose card names its base without saying how: a quantization
        if relation != "quantized":
            break
        repos.append(step["repo"])
    out = [re.sub(r"[-_.]gguf$", "", r, flags=re.IGNORECASE) for r in repos]
    return list(dict.fromkeys(out + [r.split("/")[-1] for r in out]))


def resolve(cfg: Config, label: str) -> tuple[str, dict | None]:
    """(name advertised to the Horde, reference entry). Raises Error when the model is not in the reference."""
    model = cfg.get(label)
    db = reference()
    override = cfg.settings.horde.models.get(label)
    if override:
        return override, db.get(override)
    base = {k: v for k, v in db.items() if not k.startswith(BACKEND_PREFIXES)}
    by_repo = {k.lower(): v for k, v in base.items()}
    by_name = {}
    for v in base.values():
        by_name.setdefault(str(v.get("model_name", "")).lower(), v)
    candidates = _candidates(cfg, model)
    for c in candidates:
        entry = by_repo.get(c.lower()) or by_name.get(c.lower())
        if entry:
            return f"koboldcpp/{entry['model_name']}", entry
    pool = {**{k.lower(): k for k in base}, **{str(v.get("model_name", "")).lower(): k for k, v in base.items()}}
    close = []
    for c in candidates:
        close += [pool[m] for m in difflib.get_close_matches(c.lower(), pool, n=3, cutoff=0.6)]
    close = list(dict.fromkeys(close))[:5]
    if not candidates:
        raise Error(f"'{label}' has no hf_repo, so it can't be looked up in the AI Horde text model reference; "
                    f"set it (llama-helper find-repo {label})")
    hint = f" Similar names in the reference: {', '.join(close)}." if close else ""
    raise Error(f"'{label}' is not in the AI Horde text model reference (tried {', '.join(candidates)}).{hint} "
                f"To serve it, add it to https://github.com/Haidra-Org/AI-Horde-text-model-reference, or name it "
                f"in config.yaml under horde: models: {{{label}: koboldcpp/<model_name>}}.")


def api_key(cfg: Config) -> str:
    key = os.environ.get(KEY_ENV, "").strip()
    if not key:
        raise Error(f"no AI Horde API key: set {KEY_ENV} in the environment or in {cfg.dir / '.env'}")
    return key


def key_file() -> Path:
    return state_dir() / "horde-key.kcpps"


def write_key_file(cfg: Config) -> Path:
    """A KoboldCpp config holding only the API key, so the key never appears in argv or state files."""
    path = key_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump({"hordekey": api_key(cfg)}, f)
    os.replace(tmp, path)
    return path


def _public(cfg: Config, path: str):
    """GET a public AI Horde endpoint (no API key)."""
    try:
        return _get_json(f"{cfg.settings.horde.url}/api{path}", timeout=20)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            raise
        raise Error(f"AI Horde: HTTP {e.code} for {path}")
    except (OSError, ValueError) as e:
        raise Error(f"cannot reach the AI Horde: {e}")


def worker(cfg: Config, name: str | None = None) -> dict:
    """A worker's public record, by name; the configured worker_name by default."""
    name = name or cfg.settings.horde.worker_name
    if not name:
        raise Error(f"give a worker name, or set horde: worker_name: in {cfg.path}")
    try:
        return _public(cfg, f"/v2/workers/name/{urllib.parse.quote(name, safe='')}")
    except urllib.error.HTTPError:
        raise Error(f"no worker named '{name}' on the AI Horde")


def demand(cfg: Config) -> list[dict]:
    """Text models currently served, most queued first."""
    return sorted(_public(cfg, "/v2/status/models?type=text"), key=lambda m: -(m.get("queued") or 0))


def stats(cfg: Config, period: str) -> tuple[dict, list[tuple[str, int]]]:
    """(text totals for period, [(model, requests)] most used first). period: day, month or total."""
    totals = _public(cfg, "/v2/stats/text/totals").get(period) or {}
    models = _public(cfg, "/v2/stats/text/models").get(period) or {}
    return totals, sorted(models.items(), key=lambda kv: -kv[1])


def _owner_call(cfg: Config, method: str, worker_id: str, data=None):
    """PUT or DELETE one of the user's workers, raising Error with the Horde's own message."""
    headers = {"apikey": api_key(cfg), "Client-Agent": AGENT}
    try:
        return _get_json(f"{cfg.settings.horde.url}/api/v2/workers/{worker_id}", data, method, headers, timeout=20)
    except urllib.error.HTTPError as e:
        try:
            detail = json.loads(e.read()).get("message")
        except (ValueError, AttributeError):
            detail = None
        raise Error(f"AI Horde refused: HTTP {e.code}" + (f": {detail}" if detail else ""))
    except (OSError, ValueError) as e:
        raise Error(f"cannot reach the AI Horde: {e}")


def _offline(w: dict, action: str) -> None:
    if w.get("online"):
        raise Error(f"worker '{w['name']}' is online; stop the model serving it before you {action} it, "
                    f"or its next poll recreates '{w['name']}'")


def rename(cfg: Config, new: str, old: str | None = None) -> dict:
    """Rename a worker (the configured one by default), keeping its id and history. Returns its old record."""
    w = worker(cfg, old)
    _offline(w, "rename")
    try:
        worker(cfg, new)
    except Error:
        pass
    else:
        raise Error(f"a worker named '{new}' already exists")
    _owner_call(cfg, "PUT", w["id"], {"name": new})
    return w


def delete(cfg: Config, name: str) -> dict:
    """Delete a worker and its statistics (not the kudos it earned). Returns its record."""
    w = worker(cfg, name)
    _offline(w, "delete")
    _owner_call(cfg, "DELETE", w["id"])
    return w


def set_maintenance(cfg: Config, on: bool) -> str:
    """Turn the worker's maintenance mode on or off. Never raises: returns what happened, for display."""
    h = cfg.settings.horde
    what = "on" if on else "off"
    try:
        headers = {"apikey": api_key(cfg), "Client-Agent": AGENT}
        for wid in _get_json(f"{h.url}/api/v2/find_user", headers=headers, timeout=10).get("worker_ids") or []:
            if _get_json(f"{h.url}/api/v2/workers/{wid}", headers=headers, timeout=10).get("name") == h.worker_name:
                _get_json(f"{h.url}/api/v2/workers/{wid}", {"maintenance": on}, "PUT", headers, timeout=10)
                return f"AI Horde maintenance {what}"
        return f"AI Horde maintenance not set {what}: no worker named '{h.worker_name}' yet"
    except (Error, OSError, ValueError, AttributeError) as e:
        return f"AI Horde maintenance not set {what}: {e}"
