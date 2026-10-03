"""Per-model display metadata: GGUF header data, overlaid with cached Hugging Face repo data.

Rendering only reads caches. Hugging Face is contacted by refresh_repos(), which runs after `pull`,
from `llama-helper refresh` and from the web UI's refresh button.
"""

import json
import os
from datetime import datetime
from pathlib import Path

from . import gguf
from .config import Config, Error, Model, state_dir


META_VERSION = 2  # bump when repo_meta() output changes, so stale entries are refetched


def _fresh(entry: dict | None) -> bool:
    return bool(entry) and not entry.get("error") and entry.get("v") == META_VERSION


def _hf_cache_path() -> Path:
    return state_dir() / "hf-cache.json"


def load_hf_cache() -> dict:
    try:
        return json.loads(_hf_cache_path().read_text())
    except (OSError, ValueError):
        return {}


def _save_hf_cache(cache: dict) -> None:
    _hf_cache_path().parent.mkdir(parents=True, exist_ok=True)
    tmp = _hf_cache_path().with_suffix(".tmp")
    tmp.write_text(json.dumps(cache, indent=1))
    os.replace(tmp, _hf_cache_path())


def refresh_repos(repos, force: bool = False) -> dict[str, dict]:
    """Fetch repo metadata into the cache. Returns {repo: entry}; failed entries carry an 'error'."""
    from . import hf
    cache = load_hf_cache()
    done = {}
    for repo in dict.fromkeys(r for r in repos if r):
        if not force and _fresh(cache.get(repo)):
            continue
        now = datetime.now().astimezone().isoformat(timespec="seconds")
        try:
            cache[repo] = {**hf.repo_meta(repo), "fetched_at": now, "v": META_VERSION}
        except Error as e:
            cache[repo] = {"error": str(e), "fetched_at": now}
        done[repo] = cache[repo]
    if done:
        _save_hf_cache(cache)
    return done


def refresh(cfg: Config, force: bool = False) -> dict[str, dict]:
    return refresh_repos(sorted({m.hf_repo for m in cfg.models.values() if m.hf_repo}), force)


def missing_repos(cfg: Config) -> list[str]:
    cache = load_hf_cache()
    return sorted({m.hf_repo for m in cfg.models.values()
                   if m.hf_repo and m.exists and not _fresh(cache.get(m.hf_repo))})


def model_infos(cfg: Config, models: list[Model]) -> dict[str, dict]:
    """{label: info}. Header/filename data, with family, task and tags from Hugging Face when cached."""
    files = gguf.infos(cfg.settings.models_dir, [m.file for m in models if m.exists])
    hf_cache = load_hf_cache()
    out = {}
    for m in models:
        info = dict(files.get(m.file, {}))
        info.setdefault("family_source", "filename")
        info.setdefault("base_model", None)
        info.update(task=None, hf_tags=[], license=None, variant=None, lineage=[])
        repo = hf_cache.get(m.hf_repo) if m.hf_repo else None
        if repo and not repo.get("error"):
            if repo.get("family"):
                info["family"] = repo["family"]
                info["family_source"] = "hf"
            info.update(task=repo.get("pipeline_tag"), hf_tags=repo.get("tags") or [], license=repo.get("license"),
                        variant=repo.get("variant"), lineage=repo.get("lineage") or [])
            info["base_model"] = repo.get("base_model") or info["base_model"]
        info["bucket"] = gguf.size_bucket(info.get("params"))
        out[m.label] = info
    return out
