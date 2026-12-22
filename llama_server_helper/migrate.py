"""Convert a v1 config.yaml (defaults: block + per-model params string) to the v2 layout."""

import shlex
from pathlib import Path

import yaml

from . import config as C

SETTING_RENAMES = {"host_model_path": "models_dir", "model_dir": "container_models_dir",
                   "llama_server_path": "llama_server"}
MODEL_RENAMES = {"model": "file"}
ALIASES = {"-c": "ctx_size", "-ngl": "n_gpu_layers", "-n": "n_predict", "-np": "parallel", "-b": "batch_size",
           "-ub": "ubatch_size", "-t": "threads", "-fa": "flash_attn", "-fit": "fit", "-ctk": "cache_type_k",
           "-ctv": "cache_type_v", "--n-gpu-layers": "n_gpu_layers", "--gpu-layers": "n_gpu_layers",
           "--predict": "n_predict", "--temp": "temperature", "--threads": "threads", "-kvu": "kv_unified",
           "--swa-checkpoints": "ctx_checkpoints", "-ctxcp": "ctx_checkpoints", "-mg": "main_gpu", "-ts": "tensor_split", "-sm": "split_mode",
           "-s": "seed", "-md": "spec_draft_model", "--model-draft": "spec_draft_model"}
# --lora-scaled takes FILE:SCALE[,...]; leave it in extra_args
FLAG_TO_FIELD = {**{flag: name for name, (flag, _) in C.FIELDS.items() if name != "lora_scale"}, **ALIASES}


def parse_params(params: str) -> dict:
    """Split a llama-server flag string into structured fields plus extra_args."""
    tokens = shlex.split(params or "")
    out: dict = {}
    extra: list[str] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        name = FLAG_TO_FIELD.get(tok)
        nxt = tokens[i + 1] if i + 1 < len(tokens) else None
        has_value = nxt is not None and not nxt.startswith("-")
        if name is None:
            extra.append(tok)
            i += 1
            continue
        kind = C.FIELDS[name][1]
        if kind == "bool":
            out[name] = True
            i += 1
        elif kind == "tristate" and not has_value:
            out[name] = "on"  # old bare `-fa` style
            i += 1
        elif has_value:
            out[name] = nxt
            i += 2
        else:
            extra.append(tok)
            i += 1
    if extra:
        out["extra_args"] = extra
    return C.coerce(out, "params", allow_meta=False)


def convert(raw: dict, config_path: Path) -> tuple[dict, dict[str, dict]]:
    """Return (new config.yaml mapping, {label: models.d entry})."""
    old = dict(raw.get("defaults") or {})
    settings = {}
    for key, value in old.items():
        new_key = SETTING_RENAMES.get(key, key)
        if new_key == "models_dir":
            p = Path(str(value)).expanduser()
            value = str(p if p.is_absolute() else (Path.cwd() / p).resolve())
        settings[new_key] = value
    if not settings.get("models_dir"):
        settings["models_dir"] = "~/models  # FIXME: host_model_path was not set"
    settings.setdefault("runner", "native")
    if settings.get("llama_server") in ("", None):
        settings["llama_server"] = "llama-server"
    new_config = {**settings, "model_defaults": {}, "models": []}

    entries = {}
    for i, m in enumerate(raw.get("models") or []):
        if not isinstance(m, dict) or "label" not in m:
            raise C.Error(f"{config_path}: models[{i}] has no label")
        entry = {}
        for key, value in m.items():
            if key == "params":
                continue
            entry[MODEL_RENAMES.get(key, key)] = value
        parsed = parse_params(m.get("params", ""))
        if "extra_args" in entry and "extra_args" in parsed:
            parsed["extra_args"] = C.coerce({"extra_args": entry["extra_args"]}, "x")["extra_args"] + parsed["extra_args"]
        entry.update(parsed)
        entry = {"label": entry.pop("label"), "file": entry.pop("file", None), **entry}
        if not entry["file"]:
            raise C.Error(f"{config_path}: model '{entry['label']}' has no file")
        label = C.check_label(entry["label"])
        if label in entries:
            raise C.Error(f"{config_path}: label '{label}' appears twice")
        entries[label] = C.coerce(entry, f"models[{i}]")
    return new_config, entries


def split_missing(new_config: dict, entries: dict[str, dict]) -> tuple[dict, dict]:
    """(entries whose gguf exists in models_dir, entries whose gguf is gone)."""
    models_dir = Path(str(new_config["models_dir"]).split("  #")[0]).expanduser()
    if not models_dir.is_dir():
        raise C.Error(f"models_dir '{models_dir}' is not a directory; fix host_model_path in the old config first")
    found = {k: e for k, e in entries.items() if (models_dir / e["file"]).is_file()}
    missing = {k: e for k, e in entries.items() if k not in found}
    return found, missing


def render(new_config: dict, entries: dict[str, dict], missing: dict[str, dict]) -> str:
    out = ["# config.yaml", yaml.safe_dump(new_config, sort_keys=False)]
    for label, e in entries.items():
        out += [f"# models.d/{label}.yaml", yaml.safe_dump(e, sort_keys=False)]
    if missing:
        out.append("# skipped, .gguf not found in models_dir (kept only in config.yaml.bak; use --all to migrate anyway):")
        out += [f"#   {label}: {e['file']}" for label, e in missing.items()]
    return "\n".join(out)


def _validate(new_config: dict, entries: dict[str, dict], where: Path) -> None:
    """Load the converted config from a scratch dir so nothing is written if it is invalid."""
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        tmp_cfg = Path(tmp) / "config.yaml"
        tmp_cfg.write_text(yaml.safe_dump(new_config, sort_keys=False))
        (Path(tmp) / "models.d").mkdir()
        for label, e in entries.items():
            (Path(tmp) / "models.d" / f"{label}.yaml").write_text(yaml.safe_dump(e, sort_keys=False))
        try:
            C.load(tmp_cfg)
        except C.Error as err:
            raise C.Error(f"converted config is invalid, nothing written: {str(err).replace(str(tmp_cfg), str(where))}")


def migrate(config_path: Path, write: bool = False, include_missing: bool = False, force: bool = False) -> str:
    if not config_path.is_file():
        raise C.Error(f"no config at {config_path}")
    with open(config_path) as f:
        raw = yaml.safe_load(f) or {}
    if "defaults" not in raw and not any(isinstance(m, dict) and ("params" in m or "model" in m)
                                        for m in raw.get("models") or []):
        return normalize(config_path, write)
    new_config, entries = convert(raw, config_path)
    missing = {}
    if not include_missing:
        entries, missing = split_missing(new_config, entries)
    text = render(new_config, entries, missing)
    if not write:
        return text

    _validate(new_config, entries, config_path)
    models_d = config_path.parent / "models.d"
    rendered = {label: yaml.safe_dump(e, sort_keys=False) for label, e in entries.items()}
    for label, content in rendered.items():
        target = models_d / f"{label}.yaml"
        if target.exists() and target.read_text() != content and not force:
            raise C.Error(f"{target} exists with different content; use --force to overwrite it (nothing written)")

    backup = config_path.with_suffix(".yaml.bak")
    if backup.exists() and not force:
        raise C.Error(f"{backup} already exists; move it away or use --force (nothing written)")
    config_path.rename(backup)
    try:
        with open(config_path, "w") as f:
            yaml.safe_dump(new_config, f, sort_keys=False)
        models_d.mkdir(exist_ok=True)
        for label, content in rendered.items():
            (models_d / f"{label}.yaml").write_text(content)
        C.load(config_path)
    except Exception:
        backup.replace(config_path)
        raise
    msg = f"backed up old config to {backup}\nwrote {config_path} and {len(entries)} file(s) in {models_d}"
    if missing:
        msg += "\nskipped (gguf not found): " + ", ".join(missing)
    return msg


def reparse_entry(entry: dict) -> dict:
    """Move known flags out of extra_args into structured fields. Explicit fields win."""
    if not entry.get("extra_args"):
        return entry
    parsed = parse_params(shlex.join(entry["extra_args"]))
    rest = {k: v for k, v in entry.items() if k != "extra_args"}
    new = {**parsed, **rest}
    if "extra_args" in parsed:
        new["extra_args"] = parsed["extra_args"]
    # keep the original key order first, then the newly structured ones
    ordered = {k: new[k] for k in entry if k in new}
    ordered.update({k: v for k, v in new.items() if k not in ordered})
    return ordered


def normalize(config_path: Path, write: bool) -> str:
    """v2 config: re-parse extra_args of every models.d file (after new structured fields were added)."""
    cfg = C.load(config_path)
    changes = {}
    for p in sorted(cfg.models_d.glob("*.yaml")) if cfg.models_d.is_dir() else []:
        with open(p) as f:
            entry = yaml.safe_load(f) or {}
        new = reparse_entry(entry)
        if new != entry:
            changes[p] = new
    notes = []
    for label, m in cfg.models.items():
        if m.source == cfg.path.name and m.raw.get("extra_args") and reparse_entry(m.raw) != m.raw:
            notes.append(f"# {cfg.path.name} models: '{label}' has known flags in extra_args; edit by hand or move it to models.d")
    if not changes and not notes:
        return f"{config_path} is up to date; nothing to do"
    if write:
        for p, new in changes.items():
            with open(p, "w") as f:
                yaml.safe_dump(new, f, sort_keys=False)
        C.load(config_path)
        return "\n".join([f"updated {p}" for p in changes] + notes)
    out = []
    for p, new in changes.items():
        out += [f"# {p.relative_to(cfg.dir)}", yaml.safe_dump(new, sort_keys=False)]
    return "\n".join(out + notes)
