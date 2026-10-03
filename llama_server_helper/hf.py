"""Download a GGUF from Hugging Face into models_dir and register it."""

import os
from pathlib import Path

from huggingface_hub import hf_hub_download
from huggingface_hub.errors import HfHubHTTPError

from . import config as C


def pull(cfg: C.Config, repo_id: str, filename: str, label: str | None = None,
         extra: dict | None = None, force: bool = False, tqdm_class=None) -> Path:
    """Download repo_id/filename into models_dir, then write models.d/<label>.yaml."""
    if label:
        C.check_label(label)
    kwargs = {"tqdm_class": tqdm_class} if tqdm_class else {}
    try:
        path = hf_hub_download(repo_id=repo_id, filename=filename,
                               local_dir=str(cfg.settings.models_dir), **kwargs)
    except HfHubHTTPError as e:
        raise C.Error(f"download failed for {repo_id}/{filename}: {e}")
    rel = os.path.relpath(path, cfg.settings.models_dir)
    entry = {"label": label or C._label_from_file(os.path.basename(rel)), "file": rel,
             "hf_repo": repo_id, **(extra or {})}
    return C.write_model(cfg, entry, force=force)
