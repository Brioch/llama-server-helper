"""Configuration: XDG paths, settings, model entries, llama-server flag mapping."""

import dataclasses
import difflib
import os
import re
import shlex
from dataclasses import dataclass, field
from pathlib import Path

import yaml

APP = "llama-server-helper"
RUNNERS = ("native", "docker", "podman")
PULL_POLICIES = ("missing", "newer", "always", "never")
LABEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
SHARD_RE = re.compile(r"-(\d{5})-of-\d{5}\.gguf$")


class Error(Exception):
    """User-facing error. The CLI prints it and exits 1; the webui returns it as JSON."""


# ---------------------------------------------------------------- paths

def config_dir() -> Path:
    base = os.environ.get("XDG_CONFIG_HOME") or os.path.join(os.path.expanduser("~"), ".config")
    return Path(base) / APP


def state_dir() -> Path:
    base = os.environ.get("XDG_STATE_HOME") or os.path.join(os.path.expanduser("~"), ".local", "state")
    return Path(base) / APP


def config_path(override: str | os.PathLike | None = None) -> Path:
    return Path(override).expanduser() if override else config_dir() / "config.yaml"


# ---------------------------------------------------------------- model fields

# name -> (llama-server flag, kind). Drives YAML validation, argv building,
# the `add` CLI options and the webui form.
FIELDS: dict[str, tuple[str, str]] = {
    "ctx_size": ("--ctx-size", "int"),
    "n_gpu_layers": ("--n-gpu-layers", "int"),
    "fit": ("--fit", "tristate"),
    "n_predict": ("--n-predict", "int"),
    "temperature": ("--temp", "float"),
    "top_p": ("--top-p", "float"),
    "top_k": ("--top-k", "int"),
    "min_p": ("--min-p", "float"),
    "presence_penalty": ("--presence-penalty", "float"),
    "repeat_penalty": ("--repeat-penalty", "float"),
    "parallel": ("--parallel", "int"),
    "batch_size": ("--batch-size", "int"),
    "ubatch_size": ("--ubatch-size", "int"),
    "cache_type_k": ("--cache-type-k", "str"),
    "cache_type_v": ("--cache-type-v", "str"),
    "cache_ram": ("--cache-ram", "int"),
    "flash_attn": ("--flash-attn", "tristate"),
    "jinja": ("--jinja", "bool"),
    "ui_mcp_proxy": ("--ui-mcp-proxy", "bool"),  # enable the UI MCP CORS proxy (Use proxy in the llama-server UI)
    "ui_mcp_proxy_allow_private_urls": ("--ui-mcp-proxy-allow-private-urls", "bool"),
    "mcp_servers_config": ("--mcp-servers-config", "str"),  # JSON config of stdio MCP servers; path relative to models_dir
    "reasoning": ("--reasoning", "tristate"),
    "reasoning_effort": ("--reasoning-effort", "effort"),
    "chat_template": ("--chat-template", "str"),
    "mmproj": ("--mmproj", "str"),
    "image_min_tokens": ("--image-min-tokens", "int"),
    "image_max_tokens": ("--image-max-tokens", "int"),
    "lora": ("--lora", "str"),
    "lora_scale": ("--lora-scaled", "float"),  # emitted with lora as --lora-scaled FILE:SCALE
    "spec_type": ("--spec-type", "spec"),  # one type in the form/CLI; YAML may hold a comma-separated list
    "spec_draft_model": ("--spec-draft-model", "str"),  # -md / --model-draft; path relative to models_dir
    "spec_draft_n_max": ("--spec-draft-n-max", "int"),
    "threads": ("--threads", "int"),
    "kv_unified": ("--kv-unified", "bool"),
    "ctx_checkpoints": ("--ctx-checkpoints", "int"),
    "cache_reuse": ("--cache-reuse", "int"),
    "no_mmap": ("--no-mmap", "bool"),
    "mlock": ("--mlock", "bool"),
    "main_gpu": ("--main-gpu", "int"),
    "tensor_split": ("--tensor-split", "str"),
    "split_mode": ("--split-mode", "str"),
    "seed": ("--seed", "int"),
}
META_FIELDS = {"label": "str", "file": "str", "description": "str", "hf_repo": "str", "port": "int", "tags": "tags",
               "rating": "rating", "comment": "str"}
TRISTATE = ("on", "off", "auto")
REASONING_EFFORTS = ("default", "minimal", "low", "medium", "high", "xhigh", "max")
SPEC_TYPES = ("none", "draft-simple", "draft-eagle3", "draft-mtp", "draft-dflash", "draft-dspark",
              "draft-dflash2", "draft-lilicorr", "ngram-simple", "ngram-map-k", "ngram-map-k4v",
              "ngram-mod", "ngram-cache")


@dataclass
class Model:
    label: str
    file: str
    description: str = ""
    hf_repo: str = ""
    port: int | None = None
    tags: list[str] = field(default_factory=list)
    rating: int | None = None
    comment: str = ""
    ctx_size: int | None = None
    n_gpu_layers: int | None = None
    fit: str | None = None
    n_predict: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    min_p: float | None = None
    presence_penalty: float | None = None
    repeat_penalty: float | None = None
    parallel: int | None = None
    batch_size: int | None = None
    ubatch_size: int | None = None
    cache_type_k: str | None = None
    cache_type_v: str | None = None
    cache_ram: int | None = None
    flash_attn: str | None = None
    jinja: bool | None = None
    ui_mcp_proxy: bool | None = None
    ui_mcp_proxy_allow_private_urls: bool | None = None
    mcp_servers_config: str | None = None
    reasoning: str | None = None
    reasoning_effort: str | None = None
    chat_template: str | None = None
    mmproj: str | None = None
    image_min_tokens: int | None = None
    image_max_tokens: int | None = None
    lora: str | None = None
    lora_scale: float | None = None
    spec_type: str | None = None
    spec_draft_model: str | None = None
    spec_draft_n_max: int | None = None
    threads: int | None = None
    kv_unified: bool | None = None
    ctx_checkpoints: int | None = None
    cache_reuse: int | None = None
    no_mmap: bool | None = None
    mlock: bool | None = None
    main_gpu: int | None = None
    tensor_split: str | None = None
    split_mode: str | None = None
    seed: int | None = None
    extra_args: list[str] = field(default_factory=list)
    source: str = field(default="discovered", compare=False)
    exists: bool = field(default=True, compare=False)
    raw: dict = field(default_factory=dict, compare=False)  # the entry's own keys, without defaults
    favorite: bool = field(default=False, compare=False)

    def params(self) -> dict:
        """Structured params that are set, plus extra_args. Used for display."""
        out = {k: getattr(self, k) for k in FIELDS if getattr(self, k) is not None}
        if self.extra_args:
            out["extra_args"] = shlex.join(self.extra_args)
        return out

    def to_dict(self) -> dict:
        """YAML/JSON shape: only set values, no runtime fields."""
        out = {}
        for k in list(META_FIELDS) + list(FIELDS):
            v = getattr(self, k)
            if v is not None and v != "" and v != []:
                out[k] = v
        if self.extra_args:
            out["extra_args"] = list(self.extra_args)
        return out


def _coerce_value(name: str, kind: str, value, where: str):
    if value is None or value == "":
        return None
    try:
        if kind == "int":
            if isinstance(value, bool):
                raise ValueError
            return int(value)
        if kind == "rating":
            if isinstance(value, bool) or int(value) not in range(1, 6):
                raise ValueError
            return int(value)
        if kind == "float":
            return float(value)
        if kind == "str":
            return str(value)
        if kind == "bool":
            if isinstance(value, bool):
                return value
            s = str(value).lower()
            if s in ("1", "true", "yes", "on"):
                return True
            if s in ("0", "false", "no", "off"):
                return False
            raise ValueError
        if kind == "tags":
            items = value.split(",") if isinstance(value, str) else value if isinstance(value, list) else None
            if items is None:
                raise ValueError
            tags = list(dict.fromkeys(str(t).strip().lower() for t in items if str(t).strip()))
            return tags or None
        if kind == "tristate":
            if isinstance(value, bool):
                return "on" if value else "off"
            s = str(value).lower()
            if s in TRISTATE:
                return s
            raise ValueError
        if kind == "effort":
            s = str(value).lower()
            if s in REASONING_EFFORTS:
                return s
            raise ValueError
        if kind == "spec":
            items = value if isinstance(value, list) else str(value).split(",")
            parts = [str(item).strip().lower() for item in items]
            if parts and all(p in SPEC_TYPES for p in parts):
                return ",".join(parts)
            raise ValueError
    except (TypeError, ValueError):
        pass
    expected = {"tristate": "one of on/off/auto", "tags": "a list or comma-separated string",
                "rating": "an integer from 1 to 5",
                "effort": "one of " + ", ".join(REASONING_EFFORTS),
                "spec": "one of " + ", ".join(SPEC_TYPES)}.get(kind, kind)
    raise Error(f"{where}: {name} must be {expected}, got {value!r}")


def coerce(entry: dict, where: str, allow_meta: bool = True) -> dict:
    """Validate keys and types of a raw model mapping. Drops None/empty values."""
    if not isinstance(entry, dict):
        raise Error(f"{where}: expected a mapping, got {type(entry).__name__}")
    allowed = {k: kind for k, (_, kind) in FIELDS.items()}
    if allow_meta:
        allowed.update(META_FIELDS)
    out = {}
    for key, value in entry.items():
        if key == "extra_args":
            if value is None or value == "":
                continue
            if isinstance(value, str):
                out[key] = shlex.split(value)
            elif isinstance(value, list):
                out[key] = [str(v) for v in value]
            else:
                raise Error(f"{where}: extra_args must be a string or a list")
            continue
        if key not in allowed:
            hint = difflib.get_close_matches(str(key).replace("-", "_"), list(allowed) + ["extra_args"], n=1)
            suffix = f" (did you mean {hint[0]}?)" if hint else ""
            raise Error(f"{where}: unknown key '{key}'{suffix}")
        v = _coerce_value(key, allowed[key], value, where)
        if v is not None:
            out[key] = v
    return out


def model_args(m: Model, map_path) -> list[str]:
    """llama-server flags for a model. map_path turns a models_dir-relative path into the runner's path."""
    args = []
    for name, (flag, kind) in FIELDS.items():
        v = getattr(m, name)
        if v is None:
            continue
        if kind == "bool":
            if v:
                args.append(flag)
        elif name in ("mmproj", "spec_draft_model", "mcp_servers_config"):
            args += [flag, map_path(v)]
        elif name == "lora":
            args += ["--lora-scaled", f"{map_path(v)}:{m.lora_scale}"] if m.lora_scale is not None else [flag, map_path(v)]
        elif name == "lora_scale":
            continue
        else:
            args += [flag, str(v)]
    return args + list(m.extra_args)


def check_label(label: str) -> str:
    if not isinstance(label, str) or not LABEL_RE.match(label):
        raise Error(f"invalid label {label!r}: use letters, digits, '.', '_' or '-' (max 64 chars)")
    return label


def parse_repo_id(s: str) -> str:
    """'org/name', or a huggingface.co / hf.co URL to it (any /tree, /blob, /resolve suffix)."""
    repo = s.strip()
    m = re.match(r"https?://(?:www\.)?(?:huggingface\.co|hf\.co)/([^/?#]+/[^/?#]+)", repo)
    if m:
        repo = m.group(1)
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo):
        raise Error(f"invalid repo id {s!r}")
    return repo


# ---------------------------------------------------------------- settings

@dataclass
class HordeSettings:
    """The `horde:` block: serving models on the AI Horde with KoboldCpp. The API key is not here: see horde.api_key()."""
    worker_name: str = ""
    koboldcpp: str = "koboldcpp"       # binary, looked up in PATH or absolute
    koboldcpp_args: list = field(default_factory=lambda: ["--usecuda"])
    max_length: int = 512              # --hordegenlen: max tokens generated per job
    max_context_length: int = 0        # --hordemaxctx: 0 is the model's context
    url: str = "https://aihorde.net"
    stop_grace: int = 600              # max seconds stop waits for the current job, in maintenance
    models: dict = field(default_factory=dict)  # label -> Horde model name, overriding the reference lookup


@dataclass
class Settings:
    models_dir: Path
    runner: str = "native"
    container_models_dir: str = "/models"
    port: int = 8001
    host: str = "0.0.0.0"
    container_name: str = "llamacpp"
    image: str = "ghcr.io/ggml-org/llama.cpp:server-cuda13"
    pull: str = "newer"
    gpu_args: dict = field(default_factory=lambda: {
        "podman": ["--device", "nvidia.com/gpu=all"],
        "docker": ["--gpus", "all"],
    })
    llama_server: str = "llama-server"
    horde: HordeSettings = field(default_factory=HordeSettings)


@dataclass
class Config:
    path: Path
    settings: Settings
    model_defaults: dict              # merged: config.yaml model_defaults overlaid by model_defaults.yaml
    models: dict[str, Model]
    defaults_from_config: dict = field(default_factory=dict)
    defaults_from_file: dict = field(default_factory=dict)
    favorites: list[str] = field(default_factory=list)

    @property
    def favorites_path(self) -> Path:
        return self.path.parent / "favorites.yaml"

    @property
    def defaults_path(self) -> Path:
        return self.path.parent / "model_defaults.yaml"

    @property
    def dir(self) -> Path:
        return self.path.parent

    @property
    def models_d(self) -> Path:
        return self.dir / "models.d"

    def get(self, label: str) -> Model:
        if label not in self.models:
            known = ", ".join(self.models) or "(none)"
            raise Error(f"unknown model '{label}'; available: {known}")
        return self.models[label]


V1_HINT = (
    "config.yaml uses the old format (defaults:/params:). Run 'llama-helper migrate' to preview the "
    "conversion and 'llama-helper migrate --write' to apply it."
)


def _load_settings(raw: dict, path: Path) -> Settings:
    known = {f.name for f in dataclasses.fields(Settings)}
    ignored = {"model_defaults", "models"}
    for key in raw:
        if key not in known and key not in ignored:
            hint = difflib.get_close_matches(str(key), known, n=1)
            suffix = f" (did you mean {hint[0]}?)" if hint else ""
            raise Error(f"{path}: unknown setting '{key}'{suffix}")
    if not raw.get("models_dir"):
        raise Error(f"{path}: 'models_dir' is required")
    values = {k: raw[k] for k in known if k in raw}
    models_dir = Path(os.path.expanduser(str(values["models_dir"])))
    if not models_dir.is_absolute():
        models_dir = path.parent / models_dir
    values["models_dir"] = models_dir.resolve()
    if "horde" in values:
        values["horde"] = _load_horde(values["horde"] or {}, path)
    s = Settings(**values)
    if s.runner not in RUNNERS:
        raise Error(f"{path}: unknown runner '{s.runner}'; expected one of {', '.join(RUNNERS)}")
    if s.pull not in PULL_POLICIES:
        raise Error(f"{path}: unknown pull policy '{s.pull}'; expected one of {', '.join(PULL_POLICIES)}")
    if not s.models_dir.is_dir():
        raise Error(f"{path}: models_dir '{s.models_dir}' is not a directory")
    try:
        s.port = int(s.port)
    except (TypeError, ValueError):
        raise Error(f"{path}: port must be an int, got {s.port!r}")
    if not isinstance(s.gpu_args, dict) or not all(isinstance(v, list) for v in s.gpu_args.values()):
        raise Error(f"{path}: gpu_args must be a mapping of runner -> list of flags")
    return s


def _load_horde(raw, path: Path) -> HordeSettings:
    if not isinstance(raw, dict):
        raise Error(f"{path}: horde must be a mapping")
    known = {f.name for f in dataclasses.fields(HordeSettings)}
    for key in raw:
        if key not in known:
            hint = difflib.get_close_matches(str(key), known, n=1)
            suffix = f" (did you mean {hint[0]}?)" if hint else ""
            raise Error(f"{path}: unknown horde setting '{key}'{suffix}")
    h = HordeSettings(**raw)
    for key in ("max_length", "max_context_length", "stop_grace"):
        value = getattr(h, key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise Error(f"{path}: horde.{key} must be a non-negative int, got {value!r}")
    if isinstance(h.koboldcpp_args, str):
        h.koboldcpp_args = shlex.split(h.koboldcpp_args)
    if not isinstance(h.koboldcpp_args, list):
        raise Error(f"{path}: horde.koboldcpp_args must be a list of flags or one string")
    h.koboldcpp_args = [str(a) for a in h.koboldcpp_args]
    for a in h.koboldcpp_args:
        if re.match(r"-\S*\s+-", a):  # KoboldCpp would take it as the model path
            raise Error(f"{path}: horde.koboldcpp_args item {a!r} holds several flags; "
                        f"write one flag or value per item, or the whole thing as one string")
    h.koboldcpp = os.path.expanduser(str(h.koboldcpp))
    if not isinstance(h.models, dict) or not all(isinstance(v, str) for v in h.models.values()):
        raise Error(f"{path}: horde.models must be a mapping of label -> Horde model name")
    h.worker_name, h.url = str(h.worker_name or ""), str(h.url).rstrip("/")
    return h


def _label_from_file(name: str) -> str:
    stem = SHARD_RE.sub("", name) if SHARD_RE.search(name) else name.removesuffix(".gguf")
    label = re.sub(r"[^A-Za-z0-9._-]", "_", stem)
    return label if LABEL_RE.match(label) else "m" + label


def discover(models_dir: Path) -> list[str]:
    """Relative .gguf filenames in models_dir, first shard only, no mmproj files."""
    out = []
    for p in sorted(models_dir.glob("*.gguf")):
        if not p.is_file() or p.name.startswith("mmproj"):
            continue
        m = SHARD_RE.search(p.name)
        if m and m.group(1) != "00001":
            continue
        out.append(p.name)
    return out


def load_env(path: Path) -> None:
    """KEY=value lines from a .env file into os.environ. Variables already set win."""
    if not path.is_file():
        return
    for n, line in enumerate(path.read_text().splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        key, sep, value = line.removeprefix("export ").partition("=")
        key, value = key.strip(), value.strip()
        if not sep or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
            raise Error(f"{path}:{n}: expected KEY=value")
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        os.environ.setdefault(key, value)


def load(path: str | os.PathLike | None = None) -> Config:
    cpath = config_path(path)
    if not cpath.is_file():
        raise Error(f"no config at {cpath}; run: llama-helper init --models-dir ~/models")
    load_env(cpath.parent / ".env")
    with open(cpath) as f:
        raw = yaml.safe_load(f) or {}
    if not isinstance(raw, dict):
        raise Error(f"{cpath}: top level must be a mapping")
    raw_models = raw.get("models") or []
    if "defaults" in raw or any(isinstance(m, dict) and ("params" in m or "model" in m) for m in raw_models):
        raise Error(V1_HINT)

    settings = _load_settings(raw, cpath)
    defaults_cfg = coerce(raw.get("model_defaults") or {}, f"{cpath.name} model_defaults", allow_meta=False)
    defaults_file = {}
    dpath = cpath.parent / "model_defaults.yaml"
    if dpath.is_file():
        with open(dpath) as f:
            defaults_file = coerce(yaml.safe_load(f) or {}, dpath.name, allow_meta=False)
    defaults = {**defaults_cfg, **defaults_file}

    entries: list[tuple[dict, str]] = []
    if not isinstance(raw_models, list):
        raise Error(f"{cpath}: 'models' must be a list")
    for i, e in enumerate(raw_models):
        entries.append((coerce(e, f"{cpath.name} models[{i}]"), cpath.name))
    models_d = cpath.parent / "models.d"
    if models_d.is_dir():
        for p in sorted(models_d.glob("*.yaml")):
            with open(p) as f:
                data = yaml.safe_load(f) or {}
            where = f"models.d/{p.name}"
            e = coerce(data, where)
            e.setdefault("label", p.stem)
            entries.append((e, where))

    models: dict[str, Model] = {}
    sources: dict[str, str] = {}
    for e, where in entries:
        if "label" not in e or "file" not in e:
            raise Error(f"{where}: each model needs 'label' and 'file'")
        label = check_label(e["label"])
        if label in models:
            raise Error(f"label '{label}' defined twice: {sources[label]} and {where}")
        merged = {**defaults, **e}
        merged["extra_args"] = defaults.get("extra_args", []) + e.get("extra_args", [])
        m = Model(**merged, source=where, raw=e)
        m.exists = (settings.models_dir / m.file).is_file()
        models[label] = m
        sources[label] = where

    referenced = {m.file for m in models.values()}
    for name in discover(settings.models_dir):
        if name in referenced:
            continue
        label = _label_from_file(name)
        if label in models:
            continue
        inherited = {**defaults, "extra_args": list(defaults.get("extra_args", []))}
        models[label] = Model(label=label, file=name, **inherited, source="discovered")

    favorites = _read_favorites(cpath.parent / "favorites.yaml")
    for label in favorites:
        if label in models:
            models[label].favorite = True
    return Config(path=cpath, settings=settings, model_defaults=defaults, models=models,
                  defaults_from_config=defaults_cfg, defaults_from_file=defaults_file, favorites=favorites)


def _read_favorites(path: Path) -> list[str]:
    """Starred labels. Labels of models that no longer exist are kept, so a re-pulled model stays starred."""
    if not path.is_file():
        return []
    with open(path) as f:
        data = yaml.safe_load(f) or []
    if not isinstance(data, list):
        raise Error(f"{path}: expected a list of labels")
    return [str(x) for x in data]


# ---------------------------------------------------------------- writes

def write_model(cfg: Config, entry: dict, force: bool = False) -> Path:
    """Write models.d/<label>.yaml. The only file this tool ever writes besides config init."""
    entry = coerce(entry, "new model")
    if "label" not in entry or "file" not in entry:
        raise Error("a model needs at least 'label' and 'file'")
    label = check_label(entry["label"])
    if "hf_repo" in entry:
        entry["hf_repo"] = parse_repo_id(entry["hf_repo"])
    existing = cfg.models.get(label)
    if existing is not None and existing.source == cfg.path.name:
        raise Error(f"'{label}' is defined in {cfg.path}; edit that file by hand")
    target = cfg.models_d / f"{label}.yaml"
    if target.exists() and not force:
        raise Error(f"{target} already exists; use --force to overwrite")
    cfg.models_d.mkdir(parents=True, exist_ok=True)
    data = {k: v for k, v in entry.items() if v not in (None, "", [])}
    tmp = target.with_suffix(".yaml.tmp")
    with open(tmp, "w") as f:
        yaml.safe_dump(data, f, sort_keys=False)
    os.replace(tmp, target)
    return target


def set_favorite(cfg: Config, label: str, on: bool) -> bool:
    """Star or unstar a model (favorites.yaml next to config.yaml). Returns the new state."""
    if on:
        cfg.get(label)  # only existing models can be starred
    favorites = [x for x in _read_favorites(cfg.favorites_path) if x != label]
    if on:
        favorites.append(label)
    if favorites:
        tmp = cfg.favorites_path.with_suffix(".yaml.tmp")
        with open(tmp, "w") as f:
            yaml.safe_dump(favorites, f)
        os.replace(tmp, cfg.favorites_path)
    else:
        cfg.favorites_path.unlink(missing_ok=True)
    cfg.favorites = favorites
    if label in cfg.models:
        cfg.models[label].favorite = on
    return on


def set_hf_repo(cfg: Config, label: str, repo: str) -> Path:
    """Record a model's Hugging Face repo, in its models.d file (created for discovered models)."""
    repo = parse_repo_id(repo)
    m = cfg.get(label)
    if m.source == cfg.path.name:
        raise Error(f"'{label}' is defined in {cfg.path}; add 'hf_repo: {repo}' there by hand")
    return _update_entry(cfg, m, {"hf_repo": repo})


def set_review(cfg: Config, label: str, changes: dict) -> Path:
    """Set a model's rating (1-5) and/or comment in its models.d file; None or "" clears one."""
    if not changes or set(changes) - {"rating", "comment"}:
        raise Error("a review sets 'rating' and/or 'comment'")
    m = cfg.get(label)
    if m.source == cfg.path.name:
        raise Error(f"'{label}' is defined in {cfg.path}; rate it there by hand")
    return _update_entry(cfg, m, changes)


def _update_entry(cfg: Config, m: Model, changes: dict) -> Path:
    """Merge changes into a model's models.d file (created for discovered models)."""
    if not m.source.startswith("models.d/"):
        return write_model(cfg, {"label": m.label, "file": m.file, **changes})
    path = cfg.dir / m.source
    with open(path) as f:
        entry = yaml.safe_load(f) or {}
    entry.update(changes)
    data = coerce(entry, m.source)
    tmp = path.with_suffix(".yaml.tmp")
    with open(tmp, "w") as f:
        yaml.safe_dump(data, f, sort_keys=False)
    os.replace(tmp, path)
    return path


def write_defaults(cfg: Config, entry: dict) -> Path | None:
    """Write model_defaults.yaml (overlays config.yaml's model_defaults). Empty entry removes the file."""
    data = coerce(entry, "model_defaults", allow_meta=False)
    if not data:
        cfg.defaults_path.unlink(missing_ok=True)
        return None
    tmp = cfg.defaults_path.with_suffix(".yaml.tmp")
    with open(tmp, "w") as f:
        yaml.safe_dump(data, f, sort_keys=False)
    os.replace(tmp, cfg.defaults_path)
    return cfg.defaults_path


def shard_files(models_dir: Path, file: str) -> list[Path]:
    """The file itself, or every shard of its set. Only files that exist."""
    m = SHARD_RE.search(file)
    if not m:
        return [models_dir / file] if (models_dir / file).is_file() else []
    total = m.group(0).split("-of-")[1]
    base = file[:m.start()]
    return sorted(p for p in (models_dir / file).parent.glob(f"{Path(base).name}-*-of-{total}") if p.is_file())


def remove_model(cfg: Config, label: str, purge: bool = False) -> list[Path]:
    """Delete models.d/<label>.yaml; with purge, also the .gguf (and its shards) if nothing else uses it.
    Returns the paths removed."""
    m = cfg.models.get(label)
    if m is None:
        raise Error(f"unknown model '{label}'")
    if m.source == cfg.path.name:
        raise Error(f"'{label}' is defined in {cfg.path}; remove it by hand")
    if m.source == "discovered" and not purge:
        raise Error(f"'{label}' is discovered, it has no models.d entry; use --purge to delete the file")
    if purge:
        others = [o.label for o in cfg.models.values() if o.file == m.file and o.label != label]
        if others:
            raise Error(f"{m.file} is also used by {', '.join(others)}; nothing removed")
    removed = []
    entry = cfg.models_d / f"{label}.yaml"
    if entry.is_file():
        entry.unlink()
        removed.append(entry)
    if purge:
        for f in shard_files(cfg.settings.models_dir, m.file):
            f.unlink()
            removed.append(f)
    return removed


INIT_TEMPLATE = """\
# llama-server-helper configuration
runner: {runner}                     # native | docker | podman
models_dir: {models_dir}
container_models_dir: /models        # mount point inside the container
port: 8001
host: 0.0.0.0
container_name: llamacpp             # actual container name is <container_name>-<label>
image: ghcr.io/ggml-org/llama.cpp:server-cuda13
pull: newer                          # missing | newer | always | never (docker maps newer -> always)
gpu_args:
  podman: ["--device", "nvidia.com/gpu=all"]
  docker: ["--gpus", "all"]
llama_server: llama-server           # native binary, looked up in PATH or absolute

# Serve models on the AI Horde with KoboldCpp (`llama-helper horde start <label>`). The API key
# goes in AI_HORDE_API_KEY, in the environment or in a .env file next to this one, never here.
# horde:
#   worker_name: my-worker
#   koboldcpp: ~/bin/koboldcpp-linux-x64
#   koboldcpp_args: ["--usecuda"]
#   max_length: 512                  # max tokens per job
#   max_context_length: 0            # 0: the model's context
#   models: {{}}                       # label -> Horde model name, when the reference lookup fails

# Every model inherits these. Any key from `llama-helper add --help` works here.
model_defaults:
  jinja: true
  # ui_mcp_proxy / mcp_servers_config on a non-loopback host (or in a container): llama-server
  # refuses to start without an API key. Put LLAMA_API_KEY in the environment or .env, never here.

# Inline models. Prefer `llama-helper add` or models.d/<label>.yaml next to this file.
# Every .gguf in models_dir is also listed automatically with model_defaults.
models: []
"""


def init_config(path: Path, models_dir: str, runner: str = "native") -> Path:
    if path.exists():
        raise Error(f"{path} already exists")
    if runner not in RUNNERS:
        raise Error(f"unknown runner '{runner}'; expected one of {', '.join(RUNNERS)}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(INIT_TEMPLATE.format(runner=runner, models_dir=models_dir))
    return path
