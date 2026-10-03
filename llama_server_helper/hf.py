"""Download a GGUF from Hugging Face into models_dir and register it."""

import os
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from huggingface_hub.errors import HfHubHTTPError

from . import config as C


def list_gguf(repo_id: str) -> list[dict]:
    """GGUF files of a repo: [{path, size, shards}], sharded sets collapsed to their first shard."""
    try:
        entries = list(HfApi().list_repo_tree(repo_id, recursive=True))
    except HfHubHTTPError as e:
        raise C.Error(f"cannot list {repo_id}: {e}")
    out: dict[str, dict] = {}
    for e in entries:
        path = getattr(e, "path", "")
        if not path.endswith(".gguf"):
            continue
        size = getattr(e, "size", None) or 0
        m = C.SHARD_RE.search(path)
        if m:
            total = m.group(0).split("-of-")[1]
            key = f"{path[:m.start()]}-00001-of-{total}"
            item = out.setdefault(key, {"path": key, "size": 0, "shards": 0})
            item["size"] += size
            item["shards"] += 1
        else:
            out[path] = {"path": path, "size": size, "shards": 1}
    return sorted(out.values(), key=lambda d: d["path"])


def pull(cfg: C.Config, repo_id: str, filename: str, label: str | None = None,
         extra: dict | None = None, force: bool = False, tqdm_class=None) -> Path:
    """Download repo_id/filename into models_dir, then write models.d/<label>.yaml."""
    if label:
        C.check_label(label)
    kwargs = {"tqdm_class": tqdm_class} if tqdm_class else {}
    shard = C.SHARD_RE.search(filename)
    try:
        if shard:
            # a sharded model: fetch every shard, register the first one
            total = shard.group(0).split("-of-")[1]
            base = filename[:shard.start()]
            filename = f"{base}-00001-of-{total}"
            snapshot_download(repo_id=repo_id, allow_patterns=[f"{base}-*-of-{total}"],
                              local_dir=str(cfg.settings.models_dir), **kwargs)
            path = os.path.join(cfg.settings.models_dir, filename)
            if not os.path.isfile(path):
                raise C.Error(f"{repo_id} has no file matching {base}-*-of-{total}")
        else:
            path = hf_hub_download(repo_id=repo_id, filename=filename,
                                   local_dir=str(cfg.settings.models_dir), **kwargs)
    except HfHubHTTPError as e:
        raise C.Error(f"download failed for {repo_id}/{filename}: {e}")
    rel = os.path.relpath(path, cfg.settings.models_dir)
    entry = {"label": label or C._label_from_file(os.path.basename(rel)), "file": rel,
             "hf_repo": repo_id, **(extra or {})}
    return C.write_model(cfg, entry, force=force)
