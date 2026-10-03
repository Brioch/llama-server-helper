"""Download a GGUF from Hugging Face into models_dir and register it."""

import hashlib
import json
import os
import re
import threading
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from huggingface_hub.errors import HfHubHTTPError

from . import config as C


DERIVED = ("finetune", "merge", "adapter")


def _card(info) -> dict:
    card_data = getattr(info, "card_data", None)
    return card_data.to_dict() if card_data is not None else {}


def _base_of(info) -> tuple[str | None, str | None]:
    """(base repo, relation) declared by a repo's model card; relation falls back to HF's derived tags."""
    card = _card(info)
    base = card.get("base_model")
    if isinstance(base, list):
        base = base[0] if base else None
    if not base:
        return None, None
    relation = card.get("base_model_relation")
    if not relation:
        for tag in getattr(info, "tags", None) or []:
            parts = tag.split(":", 2)
            if len(parts) == 3 and parts[0] == "base_model" and parts[2] == base:
                relation = parts[1]
                break
    return base, relation


def repo_meta(repo_id: str, max_hops: int = 6) -> dict:
    """Family, task and tags of a model repo, following base_model links up to the original model.

    A GGUF repo usually points at the model it quantizes, which may itself be a fine-tune of another
    model: the family comes from the root, and the fine-tune is kept as `variant`.
    """
    from .gguf import family_from_name
    api = HfApi()
    try:
        info = api.model_info(repo_id)
    except Exception as e:  # network errors vary by transport; all become a user-facing message
        raise C.Error(f"cannot fetch {repo_id}: {e}")
    tags = [t for t in (getattr(info, "tags", None) or []) if ":" not in t and t.lower() != "gguf"]
    task = getattr(info, "pipeline_tag", None)
    license_ = _card(info).get("license")
    lineage: list[dict] = []  # nearest ancestor first; relation is how the previous repo derives from it
    current, seen = info, {repo_id}
    while len(lineage) < max_hops:
        base, relation = _base_of(current)
        if not base or base in seen:
            break
        lineage.append({"repo": base, "relation": relation})
        seen.add(base)
        try:
            current = api.model_info(base)
        except Exception:
            break  # gated, private or deleted ancestor: keep what we have
        task = task or getattr(current, "pipeline_tag", None)
    root = lineage[-1]["repo"] if lineage else repo_id
    variant = None
    if lineage and lineage[-1]["relation"] in DERIVED:
        variant = lineage[-2]["repo"] if len(lineage) > 1 else repo_id
        if variant.split("/")[0].lower() == root.split("/")[0].lower():
            variant = None  # the vendor's own instruct/chat tune of its base model, not a third-party variant
    return {
        "base_model": root,
        "variant": variant,
        "lineage": lineage,
        "family": family_from_name(root),
        "pipeline_tag": task,
        "tags": sorted(set(tags)),
        "license": license_,
    }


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
    path = C.write_model(cfg, entry, force=force)
    from . import meta
    meta.refresh_repos([repo_id], force=True)  # failures are recorded in the cache, never raised
    return path


# ---------------------------------------------------------------- find a local file's repo

def search_query(name: str) -> str:
    """'Qwen3-30B-A3B-Instruct-2507-UD-Q4_K_XL.gguf' -> 'Qwen3-30B-A3B-Instruct-2507'."""
    from .gguf import QUANT_RE
    stem = C.SHARD_RE.sub("", name).removesuffix(".gguf")
    stem = QUANT_RE.sub("", stem)
    stem = re.sub(r"[.-]i1$|[.-]imat(rix)?$", "", stem.strip("-_. "))
    return stem.strip("-_. ")


def search_queries(name: str, base_model: str | None = None) -> list[str]:
    """Queries from most to least specific. Uploaders often name files differently from the repo
    (e.g. 'Artemis-31B-v1m-Q4_K_M.gguf' in 'Artemis-31B-v1.1-GGUF'), so the search widens step by step."""
    from .gguf import SIZE_RE
    stem = search_query(name)
    queries = [stem]
    size = SIZE_RE.search(stem)
    if size:
        queries.append(stem[:size.end()])                 # 'Artemis-31B'
    if base_model:
        queries.append(base_model.split("/")[-1])         # original model name from the GGUF header
    if size:
        queries.append(stem[:size.start()].strip("-_. "))  # 'Artemis'
    return [q for q in dict.fromkeys(queries) if len(q) >= 3]


_HASH_LOCK = threading.Lock()  # guards the cache file and _PATH_LOCKS
_PATH_LOCKS: dict[str, threading.Lock] = {}


def _hash_cache_path() -> Path:
    return C.state_dir() / "hash-cache.json"


def _read_hash_cache() -> dict:
    try:
        return json.loads(_hash_cache_path().read_text())
    except (OSError, ValueError):
        return {}


def file_sha256(path: Path, progress=None) -> str:
    """SHA-256 of a file, cached by size and mtime (hashing a large model takes a while).

    Safe to call from several web jobs at once: a file is hashed by one caller at a time (others wait
    and then hit the cache), and cache writes merge instead of overwriting each other.
    """
    with _HASH_LOCK:
        path_lock = _PATH_LOCKS.setdefault(str(path), threading.Lock())
    with path_lock:
        st = path.stat()
        with _HASH_LOCK:
            hit = _read_hash_cache().get(str(path))
        if hit and hit["size"] == st.st_size and hit["mtime_ns"] == st.st_mtime_ns:
            return hit["sha256"]
        h, done = hashlib.sha256(), 0
        with open(path, "rb") as f:
            while chunk := f.read(8 << 20):
                h.update(chunk)
                done += len(chunk)
                if progress:
                    progress("hashing", done, st.st_size, path.name)
        digest = h.hexdigest()
        with _HASH_LOCK:
            cache = _read_hash_cache()
            cache[str(path)] = {"size": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": digest}
            _hash_cache_path().parent.mkdir(parents=True, exist_ok=True)
            tmp = _hash_cache_path().with_suffix(".tmp")
            tmp.write_text(json.dumps(cache))
            os.replace(tmp, _hash_cache_path())
        return digest


def find_repo(models_dir: Path, file: str, base_model: str | None = None, progress=None, limit: int = 20) -> dict:
    """Repos holding a file with the same name; size decides, SHA-256 breaks ties.

    Returns {file, size, queries, matches: [{repo, path, size, sha256, downloads, size_match, hash_match}],
    best: repo id or None, verified: 'size' | 'sha256' | None}.
    """
    paths = C.shard_files(models_dir, file)
    if not paths:
        raise C.Error(f"{file} not found in {models_dir}")
    local = paths[0]
    name, size = local.name, local.stat().st_size
    queries = search_queries(name, base_model)
    api = HfApi()
    seen: set[str] = set()
    matches: list[dict] = []
    for query in queries:
        if progress:
            progress("searching", 0, 0, query)
        try:
            candidates = list(api.list_models(search=query, filter="gguf", sort="downloads", limit=limit))
        except Exception as e:
            raise C.Error(f"Hugging Face search failed: {e}")
        for i, cand in enumerate(candidates, 1):
            if cand.id in seen:
                continue
            seen.add(cand.id)
            if progress:
                progress("listing", i, len(candidates), cand.id)
            try:
                entries = list(api.list_repo_tree(cand.id, recursive=True))
            except Exception:
                continue  # gated or vanished repo: not a candidate we can verify
            for e in entries:
                path = getattr(e, "path", "")
                if path.rsplit("/", 1)[-1] != name:
                    continue
                lfs = getattr(e, "lfs", None)
                remote_size = getattr(e, "size", None)
                matches.append({"repo": cand.id, "path": path, "size": remote_size,
                                "sha256": getattr(lfs, "sha256", None) if lfs else None,
                                "downloads": getattr(cand, "downloads", None),
                                "size_match": remote_size == size, "hash_match": None})
        if any(m["size_match"] for m in matches):
            break  # later queries are only broader fallbacks
    exact = [m for m in matches if m["size_match"]]
    best = verified = None
    if len(exact) == 1:
        best, verified = exact[0]["repo"], "size"
    elif len(exact) > 1:
        digest = file_sha256(local, progress)
        for m in exact:
            m["hash_match"] = m["sha256"] == digest
        hits = [m for m in exact if m["hash_match"]]
        if len(hits) == 1:
            best, verified = hits[0]["repo"], "sha256"
    matches.sort(key=lambda m: (not m["size_match"], not m["hash_match"], -(m["downloads"] or 0)))
    return {"file": name, "size": size, "queries": queries, "matches": matches, "best": best, "verified": verified}
