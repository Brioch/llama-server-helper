"""Build the llama-server command line for the native, docker or podman runner."""

import os
import shutil
import subprocess

from .config import FIELDS, Config, Error, Model, Settings, model_args


def container_name(settings: Settings, label: str) -> str:
    return f"{settings.container_name}-{label}"


def _which(name: str, what: str) -> str:
    path = shutil.which(name)
    if not path:
        raise Error(f"{what} '{name}' not found in PATH")
    return path


def command(cfg: Config, model: Model, runner: str | None = None, port: int | None = None) -> list[str]:
    s = cfg.settings
    runner = runner or s.runner
    port = port or model.port or s.port
    if runner == "native":
        binary = _which(s.llama_server, "llama-server binary")

        def host_path(rel: str) -> str:
            return str(s.models_dir / rel)

        return [binary, "-m", host_path(model.file), "--host", s.host, "--port", str(port),
                "--alias", model.label, *model_args(model, host_path)]

    engine = _which(runner, "container engine")
    pull = "always" if runner == "docker" and s.pull == "newer" else s.pull

    def container_path(rel: str) -> str:
        return f"{s.container_models_dir.rstrip('/')}/{rel}"

    return [
        engine, "run", "--rm",
        "--name", container_name(s, model.label),
        "-p", f"{s.host}:{port}:{port}",
        f"--pull={pull}",
        "-v", f"{s.models_dir}:{s.container_models_dir}",
        *s.gpu_args.get(runner, []),
        *(["-e", "LLAMA_API_KEY"] if os.environ.get("LLAMA_API_KEY") else []),  # value from the env, not argv
        s.image,
        "-m", container_path(model.file),
        "--host", "0.0.0.0", "--port", str(port),
        "--alias", model.label,
        *model_args(model, container_path),
    ]


# Model field -> KoboldCpp flag, for fields whose value passes through as is.
KOBOLDCPP_FLAGS = {"ctx_size": "--contextsize", "n_gpu_layers": "--gpulayers", "batch_size": "--batchsize",
                   "threads": "--threads", "main_gpu": "--maingpu", "cache_type_k": "--quantkv"}
KOBOLDCPP_SWITCHES = {"no_mmap": "--nommap", "mlock": "--usemlock", "jinja": "--jinja"}


def koboldcpp_command(cfg: Config, model: Model, port: int, horde_name: str, key_file: str) -> tuple[list[str], list[str]]:
    """(KoboldCpp argv serving the model on the AI Horde, model settings it has no equivalent for).

    The API key stays in key_file, a .kcpps config: flags on the command line override it, the key does not show.
    """
    s, h = cfg.settings, cfg.settings.horde
    binary = _which(h.koboldcpp, "KoboldCpp binary (horde.koboldcpp)")

    def host_path(rel: str) -> str:
        return str(s.models_dir / rel)

    args = [binary, "--model", host_path(model.file), "--port", str(port), "--skiplauncher",
            "--hordemodelname", horde_name, "--hordeworkername", h.worker_name,
            "--hordegenlen", str(h.max_length), "--hordemaxctx", str(h.max_context_length), "--config", key_file]
    if s.host and s.host != "0.0.0.0":
        args += ["--host", s.host]
    ignored = []
    for name in FIELDS:
        v = getattr(model, name)
        if v is None:
            continue
        if name in KOBOLDCPP_FLAGS:
            args += [KOBOLDCPP_FLAGS[name], str(v)]
        elif name in KOBOLDCPP_SWITCHES:
            if v:
                args.append(KOBOLDCPP_SWITCHES[name])
        elif name == "tensor_split":
            args += ["--tensor_split", *str(v).replace(",", " ").split()]
        elif name in ("mmproj", "lora"):
            args += [f"--{name}", host_path(v)]
        elif name == "fit" and v == "on":
            args.append("--autofit")
        elif name == "flash_attn" and v != "off":
            continue  # KoboldCpp uses flash attention by default
        elif name == "cache_type_v" and v == model.cache_type_k:
            continue  # --quantkv sets both
        elif name != "fit" or v != "auto":
            ignored.append(f"{name}={v}")
    if model.extra_args:
        ignored.append("extra_args (llama-server flags)")
    return args + h.koboldcpp_args, ignored


def _run(args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(args, capture_output=True, text=True)


def container_state(engine: str, name: str) -> str | None:
    """'running', 'exited', 'created', ... or None when no such container."""
    r = _run([engine, "inspect", "-f", "{{.State.Status}}", name])
    return r.stdout.strip() or None if r.returncode == 0 else None


def stop_container(engine: str, name: str, timeout: int = 10) -> None:
    _run([engine, "stop", "-t", str(timeout), name])


def rm_container(engine: str, name: str) -> None:
    _run([engine, "rm", "-f", name])
