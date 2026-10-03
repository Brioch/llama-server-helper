"""Build the llama-server command line for the native, docker or podman runner."""

import shutil
import subprocess

from .config import Config, Error, Model, Settings, model_args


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
        s.image,
        "-m", container_path(model.file),
        "--host", "0.0.0.0", "--port", str(port),
        "--alias", model.label,
        *model_args(model, container_path),
    ]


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
