"""Model metadata from GGUF headers (architecture, size, quantization), cached by file size and mtime."""

import json
import os
import re
import struct
from pathlib import Path

from .config import SHARD_RE, shard_files, state_dir

# llama.cpp `general.file_type` (llama_ftype) values; the filename usually says more (e.g. UD-Q4_K_XL).
FILE_TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 7: "Q8_0", 8: "Q5_0", 9: "Q5_1", 10: "Q2_K", 11: "Q3_K_S",
    12: "Q3_K_M", 13: "Q3_K_L", 14: "Q4_K_S", 15: "Q4_K_M", 16: "Q5_K_S", 17: "Q5_K_M", 18: "Q6_K",
    19: "IQ2_XXS", 20: "IQ2_XS", 21: "Q2_K_S", 22: "IQ3_XS", 23: "IQ3_XXS", 24: "IQ1_S", 25: "IQ4_NL",
    26: "IQ3_S", 27: "IQ3_M", 28: "IQ2_S", 29: "IQ2_M", 30: "IQ4_XS", 31: "IQ1_M", 32: "BF16",
    36: "TQ1_0", 37: "TQ2_0", 38: "MXFP4_MOE",
}
QUANT_RE = re.compile(r"(?<![A-Za-z0-9])((?:UD-)?(?:IQ\d_[A-Z]+|Q\d_K(?:_[A-Z]+)?|Q\d_\d|BF16|F16|F32|MXFP4(?:_MOE)?|TQ\d_\d))(?![A-Za-z0-9])", re.I)
SIZE_RE = re.compile(r"(?<![A-Za-z0-9.])(\d+(?:\.\d+)?)B(?:-A\d+(?:\.\d+)?B)?(?![A-Za-z0-9])", re.I)
WANTED = re.compile(r"^general\.(architecture|basename|size_label|file_type|type)$|^adapter\.type$|\.(context_length|expert_count)$"
                    r"|^general\.base_model\.0\.repo_url$|^general\.source\.(url|huggingface\.repository)$")
HF_URL_RE = re.compile(r"^https?://huggingface\.co/([\w.-]+/[\w.-]+)")
CACHE_VERSION = 4
SIZE_BUCKETS = [(4e9, "<4B"), (14e9, "4-14B"), (40e9, "14-40B"), (100e9, "40-100B"), (float("inf"), "100B+")]

_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
_LIMIT = 10_000_000  # sanity bound on counts read from a corrupt header


def _read(f, fmt: str):
    size = struct.calcsize(fmt)
    data = f.read(size)
    if len(data) != size:
        raise ValueError("truncated GGUF header")
    return struct.unpack(fmt, data)[0]


def _string(f, keep: bool = True):
    n = _read(f, "<Q")
    if n > _LIMIT:
        raise ValueError("string too long")
    if not keep:
        f.seek(n, 1)
        return None
    data = f.read(n)
    if len(data) != n:
        raise ValueError("truncated GGUF header")
    return data.decode("utf-8", "replace")


def _value(f, vtype: int, keep: bool):
    if vtype in _SCALAR:
        if keep:
            return _read(f, _SCALAR[vtype])
        f.seek(struct.calcsize(_SCALAR[vtype]), 1)
        return None
    if vtype == 8:
        return _string(f, keep)
    if vtype == 9:  # array: skipped (tokenizer vocabularies etc.)
        etype, count = _read(f, "<I"), _read(f, "<Q")
        if count > _LIMIT:
            raise ValueError("array too long")
        if etype in _SCALAR:
            f.seek(count * struct.calcsize(_SCALAR[etype]), 1)
        else:
            for _ in range(count):
                _value(f, etype, False)
        return None
    raise ValueError(f"unknown GGUF value type {vtype}")


def read_header(path: Path) -> tuple[dict, int]:
    """(wanted metadata keys, number of parameters in this file). Reads the header only."""
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError("not a GGUF file")
        if _read(f, "<I") < 2:
            raise ValueError("GGUF v1 is not supported")
        n_tensors, n_kv = _read(f, "<Q"), _read(f, "<Q")
        if n_tensors > _LIMIT or n_kv > _LIMIT:
            raise ValueError("corrupt GGUF header")
        meta = {}
        for _ in range(n_kv):
            key = _string(f)
            keep = bool(WANTED.search(key))
            value = _value(f, _read(f, "<I"), keep)
            if keep:
                meta[key] = value
        params = 0
        for _ in range(n_tensors):
            _string(f, False)
            n_dims = _read(f, "<I")
            count = 1
            for _ in range(n_dims):
                count *= _read(f, "<Q")
            f.seek(4 + 8, 1)  # type, offset
            params += count
    return meta, params


def format_params(n: int | float | None) -> str | None:
    if not n:
        return None
    if n >= 1e9:
        return f"{n / 1e9:.0f}B" if n >= 10e9 else f"{n / 1e9:.1f}B"
    return f"{n / 1e6:.0f}M"


def size_bucket(params: int | float | None) -> str:
    if not params:
        return "unknown"
    return next(label for limit, label in SIZE_BUCKETS if params < limit)


def family_from_name(name: str) -> str | None:
    """'Qwen3.6-27B-Instruct' -> 'Qwen3.6', 'gemma-3-12b-it' -> 'gemma-3': everything before the size."""
    name = re.sub(r"[-_]gguf$", "", name.split("/")[-1], flags=re.I)
    m = SIZE_RE.search(name)
    if m:
        name = name[:m.start()]
    return name.strip("-_. ") or None


def _from_name(name: str) -> dict:
    stem = SHARD_RE.sub("", name).removesuffix(".gguf")
    out = {"family": family_from_name(stem) if SIZE_RE.search(stem) else re.split(r"[-_]", stem)[0] or None}
    q = QUANT_RE.findall(stem)
    out["quant"] = q[-1].upper() if q else None
    s = SIZE_RE.search(stem)
    if s:
        out["size_label"] = s.group(0).upper()
        out["params"] = int(float(s.group(1)) * 1e9)
    return out


def base_repo(meta: dict) -> str | None:
    """The original model's repo id recorded by the converter, e.g. 'Qwen/Qwen3-8B'."""
    for key in ("general.base_model.0.repo_url", "general.source.url"):
        m = HF_URL_RE.match(str(meta.get(key) or ""))
        if m:
            return m.group(1)
    repo = meta.get("general.source.huggingface.repository")
    return repo if repo and "/" in repo else None


def _compute(files: list[Path]) -> dict:
    info = {"disk": sum(p.stat().st_size for p in files), "arch": None, "family": None, "size_label": None,
            "params": None, "quant": None, "ctx_train": None, "experts": None, "from_header": False,
            "family_source": "filename", "base_model": None, "adapter": None}
    guess = _from_name(files[0].name)
    try:
        meta, params = read_header(files[0])
        for p in files[1:]:
            params += read_header(p)[1]
    except (OSError, ValueError, struct.error):
        info.update(guess)
        return info
    arch = meta.get("general.architecture")
    ftype = meta.get("general.file_type")
    base = base_repo(meta)
    info.update(
        arch=arch,
        base_model=base,
        family=(base and family_from_name(base)) or meta.get("general.basename") or guess["family"] or arch,
        family_source="gguf" if base or meta.get("general.basename") else "filename",
        params=params or guess.get("params"),
        size_label=meta.get("general.size_label") or format_params(params) or guess.get("size_label"),
        quant=guess["quant"] or FILE_TYPES.get(ftype),
        ctx_train=meta.get(f"{arch}.context_length"),
        experts=meta.get(f"{arch}.expert_count"),
        adapter=(meta.get("adapter.type") or "adapter") if meta.get("general.type") == "adapter" else None,  # e.g. "lora"
        from_header=True,
    )
    return info


def _cache_path() -> Path:
    return state_dir() / "gguf-cache.json"


def infos(models_dir: Path, files: list[str]) -> dict[str, dict]:
    """Metadata per file (relative to models_dir). Missing files are left out."""
    try:
        cache = json.loads(_cache_path().read_text())
    except (OSError, ValueError):
        cache = {}
    out, dirty = {}, False
    for file in dict.fromkeys(files):
        paths = shard_files(models_dir, file)
        if not paths:
            continue
        try:
            stamp = [[str(p), p.stat().st_size, p.stat().st_mtime_ns] for p in paths]
        except OSError:
            continue
        key = str(paths[0])
        hit = cache.get(key)
        if hit and hit.get("stamp") == stamp and hit.get("v") == CACHE_VERSION:
            out[file] = hit["info"]
            continue
        out[file] = _compute(paths)
        cache[key] = {"stamp": stamp, "info": out[file], "v": CACHE_VERSION}
        dirty = True
    if dirty:
        try:
            _cache_path().parent.mkdir(parents=True, exist_ok=True)
            tmp = _cache_path().with_suffix(".tmp")
            tmp.write_text(json.dumps(cache))
            os.replace(tmp, _cache_path())
        except OSError:
            pass  # cache is an optimisation only
    return out


def human_bytes(n: int | None) -> str:
    if not n:
        return ""
    return f"{n / 2**30:.1f} GiB" if n >= 2**30 else f"{n / 2**20:.0f} MiB"
