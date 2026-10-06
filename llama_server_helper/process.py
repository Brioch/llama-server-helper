"""Detached llama-server instances tracked by state files under $XDG_STATE_HOME."""

import json
import os
import shutil
import signal
import socket
import subprocess
import time
import urllib.error
import urllib.request
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

from . import runner as R
from .config import Config, Error, state_dir


class NeedsConfirm(Error):
    """Another model is running: the caller must choose to replace it or (on another port) run alongside."""

    def __init__(self, message: str, running: list["Instance"], alongside_ok: bool):
        super().__init__(message)
        self.running = running
        self.alongside_ok = alongside_ok


OTHERS = ("ask", "replace", "alongside")
HEALTH_PATHS = {"llama-server": "/health", "koboldcpp": "/api/v1/model"}  # KoboldCpp has no /health
IDLE_CONFIRM = 3  # seconds KoboldCpp must stay idle: a job popped just before maintenance may not have started yet


@dataclass
class Instance:
    label: str
    file: str
    runner: str
    pid: int
    proc_start: int | None
    container: str | None
    host: str
    port: int
    log: str
    started_at: str
    command: list[str]
    engine: str = "llama-server"  # or "koboldcpp", serving the AI Horde
    notes: list[str] = field(default_factory=list)  # shown once after starting


@dataclass
class Status:
    instance: Instance
    state: str  # starting | running | dead
    health: str  # ok | loading | down
    exited_at: str = ""
    log_tail: str = ""


def instances_dir() -> Path:
    return state_dir() / "instances"


def log_path(label: str) -> Path:
    return state_dir() / "logs" / f"{label}.log"


def _state_path(label: str) -> Path:
    return instances_dir() / f"{label}.json"


def _exited_path(label: str) -> Path:
    return instances_dir() / f"{label}.exited.json"


def _mark_exited(inst: Instance) -> None:
    """Replace the state file by an 'exited' marker holding the log tail, until dismissed or restarted."""
    _state_path(inst.label).unlink(missing_ok=True)
    data = {"instance": asdict(inst), "exited_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "log_tail": tail_log(inst.label, 30)}
    _exited_path(inst.label).write_text(json.dumps(data))


def list_exited() -> list[Status]:
    if not instances_dir().is_dir():
        return []
    out = []
    for p in sorted(instances_dir().glob("*.exited.json")):
        try:
            d = json.loads(p.read_text())
            out.append(Status(Instance(**d["instance"]), "dead", "down", d["exited_at"], d["log_tail"]))
        except (ValueError, TypeError, KeyError):
            p.unlink(missing_ok=True)
    return out


def dismiss(label: str | None = None) -> list[str]:
    """Forget exited markers; all of them when label is None. Returns the labels cleared."""
    cleared = []
    for st in list_exited():
        if label is None or st.instance.label == label:
            _exited_path(st.instance.label).unlink(missing_ok=True)
            cleared.append(st.instance.label)
    return cleared


def _write(inst: Instance) -> None:
    instances_dir().mkdir(parents=True, exist_ok=True)
    tmp = _state_path(inst.label).with_suffix(".tmp")
    tmp.write_text(json.dumps(asdict(inst)))
    os.replace(tmp, _state_path(inst.label))


def list_instances() -> list[Instance]:
    if not instances_dir().is_dir():
        return []
    out = []
    for p in sorted(instances_dir().glob("*.json")):
        if p.name.endswith(".exited.json"):
            continue
        try:
            out.append(Instance(**json.loads(p.read_text())))
        except (ValueError, TypeError):
            p.unlink(missing_ok=True)
    return out


# ---------------------------------------------------------------- liveness

def _proc_stat(pid: int) -> list[str] | None:
    try:
        text = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return None
    return text.rsplit(")", 1)[1].split()  # fields from `state` (3rd) onward


def proc_start(pid: int) -> int | None:
    fields = _proc_stat(pid)
    return int(fields[19]) if fields else None  # field 22 (starttime), 0-based 19 after `state`


def _pid_alive(pid: int, start: int | None = None) -> bool:
    try:
        os.waitpid(pid, os.WNOHANG)  # reap a zombie child if we are its parent
    except ChildProcessError:
        pass
    fields = _proc_stat(pid)
    if not fields or fields[0] in ("Z", "X"):
        return False
    return start is None or int(fields[19]) == start


def _alive(inst: Instance) -> bool:
    if _pid_alive(inst.pid, inst.proc_start):
        return True
    if inst.container:
        engine = shutil.which(inst.runner)
        return bool(engine) and R.container_state(engine, inst.container) == "running"
    return False


def health(host: str, port: int, path: str = "/health") -> str:
    h = "127.0.0.1" if host in ("", "0.0.0.0") else host
    try:
        with urllib.request.urlopen(f"http://{h}:{port}{path}", timeout=1) as r:
            return "ok" if r.status == 200 else "down"
    except urllib.error.HTTPError as e:
        return "loading" if e.code == 503 else "down"
    except Exception:
        return "down"


def status() -> list[Status]:
    """Live instances, plus exited ones (state 'dead' with log tail) until dismissed or restarted."""
    out = []
    for inst in list_instances():
        if not _alive(inst):
            _mark_exited(inst)
            continue
        h = health(inst.host, inst.port, HEALTH_PATHS[inst.engine])
        out.append(Status(inst, "running" if h == "ok" else "starting", h))
    return out + list_exited()


def tail_log(label: str, n: int = 100) -> str:
    p = log_path(label)
    if not p.is_file():
        return ""
    with open(p, errors="replace") as f:
        return "".join(deque(f, maxlen=n))


# ---------------------------------------------------------------- start / stop

def _check_port_free(host: str, port: int) -> None:
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((host or "0.0.0.0", port))
        except OSError:
            raise Error(f"port {port} is already in use")


def gpu_memory() -> list[dict] | None:
    """[{index, name, used, total}] in bytes from nvidia-smi, or None when unavailable."""
    nvsmi = shutil.which("nvidia-smi")
    if not nvsmi:
        return None
    try:
        r = subprocess.run([nvsmi, "--query-gpu=index,name,memory.used,memory.total", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if r.returncode != 0:
        return None
    gpus = []
    for line in r.stdout.strip().splitlines():
        parts = [x.strip() for x in line.split(",")]
        try:
            gpus.append({"index": int(parts[0]), "name": parts[1],
                         "used": int(parts[2]) << 20, "total": int(parts[3]) << 20})
        except (ValueError, IndexError):
            continue
    return gpus or None


def vram_note(weights: int | None) -> str:
    """One sentence about the new model's weights and the GPUs' free memory, as far as known."""
    from .gguf import human_bytes
    gpus = gpu_memory()
    parts = []
    if weights:
        parts.append(f"its weights alone need about {human_bytes(weights)} of VRAM, plus the KV cache")
    if gpus:
        used, total = sum(g["used"] for g in gpus), sum(g["total"] for g in gpus)
        parts.append(f"GPU memory in use: {human_bytes(used)} of {human_bytes(total)} ({human_bytes(total - used)} free)")
        if weights and weights > total - used:
            parts.append("it will not fit next to what is running")
    return "; ".join(parts)


def _confirm_others(cfg: Config, label: str, port: int, others_live: list[Instance]) -> NeedsConfirm:
    from .gguf import infos
    names = ", ".join(f"'{i.label}' (port {i.port})" for i in others_live)
    verb = "is" if len(others_live) == 1 else "are"
    same_port = any(i.port == port for i in others_live)
    if same_port:
        msg = f"{names} {verb} already running. '{label}' uses the same port {port}, so it can only replace it"
    else:
        msg = f"{names} {verb} already running. Running '{label}' as well may exhaust GPU memory"
    m = cfg.get(label)
    files = [m.file] + ([m.lora] if m.lora else [])
    weights = sum(i.get("disk") or 0 for i in infos(cfg.settings.models_dir, files).values()) or None
    note = vram_note(weights)
    return NeedsConfirm(f"{msg}: {note}." if note else f"{msg}.", others_live, alongside_ok=not same_port)


def _check_files(cfg: Config, model) -> None:
    if not model.exists:
        raise Error(f"model file '{model.file}' not found in {cfg.settings.models_dir}")
    from .gguf import infos
    if infos(cfg.settings.models_dir, [model.file]).get(model.file, {}).get("adapter"):
        raise Error(f"'{model.file}' is a LoRA adapter, not a model; add a model with a base file and lora: {model.file}")
    if model.lora and not (cfg.settings.models_dir / model.lora).is_file():
        raise Error(f"LoRA file '{model.lora}' not found in {cfg.settings.models_dir}")


def prepare(cfg: Config, label: str, runner: str | None = None, port: int | None = None, others: str = "ask",
            horde: bool = False):
    """Validate and build the command. Returns (model, runner, port, cmd, container, ignored).

    others: what to do when another model is running. 'ask' raises NeedsConfirm, 'replace' stops it
    first, 'alongside' starts next to it (refused when they would share a port).
    horde: serve the model on the AI Horde with KoboldCpp instead of llama-server; ignored lists the
    model settings KoboldCpp has no equivalent for.
    """
    if others not in OTHERS:
        raise Error(f"others must be one of {', '.join(OTHERS)}")
    model = cfg.get(label)
    _check_files(cfg, model)
    runner = runner or cfg.settings.runner
    port = port or model.port or cfg.settings.port
    live = [st.instance for st in status() if st.state != "dead"]
    for inst in live:
        if inst.label == label:
            raise Error(f"'{label}' is already running (pid {inst.pid}); run: llama-helper stop {label}")
    others_live = [i for i in live if i.label != label]
    if others_live and others == "ask":
        raise _confirm_others(cfg, label, port, others_live)
    if others == "alongside":
        clash = next((i for i in others_live if i.port == port), None)
        if clash:
            raise Error(f"'{clash.label}' is running on port {port}; replace it or use another port")
    ignored = []
    if horde:  # validate before stopping anything
        from . import horde as H
        if not cfg.settings.horde.worker_name:
            raise Error(f"set horde: worker_name: in {cfg.path}")
        H.api_key(cfg)
        runner = "native"
        cmd, ignored = R.koboldcpp_command(cfg, model, port, H.resolve(cfg, label)[0], str(H.key_file()))
    else:
        cmd = R.command(cfg, model, runner, port)
    if others == "replace":
        for inst in others_live:
            stop(cfg, inst.label)
    container = R.container_name(cfg.settings, label) if runner != "native" else None
    if container:
        state = R.container_state(cmd[0], container)
        if state == "running":
            raise Error(f"container '{container}' is running but not tracked; run: llama-helper stop {label}")
        if state:
            R.rm_container(cmd[0], container)
    _check_port_free(cfg.settings.host, port)
    _exited_path(label).unlink(missing_ok=True)
    return model, runner, port, cmd, container, ignored


def start(cfg: Config, label: str, runner: str | None = None, port: int | None = None,
          others: str = "ask", horde: bool = False) -> Instance:
    model, runner, port, cmd, container, ignored = prepare(cfg, label, runner, port, others, horde)
    notes = [f"KoboldCpp ignores: {', '.join(ignored)}"] if ignored else []
    if horde:
        from . import horde as H
        H.write_key_file(cfg)
        notes.append(H.set_maintenance(cfg, False))
    log = log_path(label)
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "wb") as f:
        f.write("".join(f"# {n}\n" for n in notes).encode())
        f.flush()
        proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT,
                                start_new_session=True)
    inst = Instance(
        label=label, file=model.file, runner=runner, pid=proc.pid, proc_start=proc_start(proc.pid),
        container=container, host=cfg.settings.host, port=port, log=str(log),
        started_at=datetime.now().astimezone().isoformat(timespec="seconds"), command=cmd,
        engine="koboldcpp" if horde else "llama-server", notes=notes,
    )
    _write(inst)
    return inst


def config_changed(cfg: Config, inst: Instance) -> bool:
    """True when the model's current config would start a different command than the running one."""
    m = cfg.models.get(inst.label)
    if m is None or inst.engine != "llama-server":
        return False
    try:
        return R.command(cfg, m, inst.runner) != inst.command
    except Error:
        return False


def restart(cfg: Config, label: str) -> Instance:
    """Stop a running model and start it again with its current config, on the same runner."""
    live = [st.instance for st in status() if st.state != "dead"]
    inst = next((i for i in live if i.label == label), None)
    if inst is None:
        raise Error(f"'{label}' is not running")
    if inst.engine != "llama-server":
        raise Error(f"'{label}' serves the AI Horde; stop it and run: llama-helper horde start {label}")
    model = cfg.get(label)
    _check_files(cfg, model)  # validate before stopping anything
    R.command(cfg, model, inst.runner)
    port = model.port or cfg.settings.port
    clash = next((i for i in live if i.label != label and i.port == port), None)
    if clash:
        raise Error(f"'{clash.label}' is running on port {port}; stop it first")
    stop(cfg, label)
    return start(cfg, label, runner=inst.runner, others="alongside")


def wait_ready(inst: Instance, timeout: float = 180, tick=None) -> None:
    """Block until /health is ok. Raises Error with the log tail if the process dies."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _alive(inst):
            _mark_exited(inst)
            raise Error(f"'{inst.label}' exited during startup. Last log lines:\n{tail_log(inst.label, 20)}")
        if health(inst.host, inst.port, HEALTH_PATHS[inst.engine]) == "ok":
            return
        if tick:
            tick()
        time.sleep(0.5)
    raise Error(f"'{inst.label}' did not become healthy within {int(timeout)}s (still running)")


def _terminate(pid: int, timeout: float) -> None:
    try:
        os.killpg(pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _pid_alive(pid):
            return
        time.sleep(0.1)
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    try:
        os.waitpid(pid, 0)
    except ChildProcessError:
        pass


def _koboldcpp_idle(inst: Instance) -> bool | None:
    """KoboldCpp's own busy flag; None when it doesn't answer."""
    h = "127.0.0.1" if inst.host in ("", "0.0.0.0") else inst.host
    try:
        with urllib.request.urlopen(f"http://{h}:{inst.port}/api/extra/perf", timeout=2) as r:
            return bool(json.loads(r.read()).get("idle"))
    except (OSError, ValueError, AttributeError):
        return None


def _wait_idle(inst: Instance, timeout: float) -> str:
    """Wait until KoboldCpp has finished its current job, up to timeout seconds. Ctrl-C stops waiting."""
    deadline = time.monotonic() + timeout
    idle_since = None
    try:
        while True:
            idle = _koboldcpp_idle(inst)
            if idle is None:
                return "KoboldCpp not answering"
            if not idle:
                idle_since = None
            elif idle_since is None:
                idle_since = time.monotonic()
            if idle_since is not None and time.monotonic() - idle_since >= IDLE_CONFIRM:
                return "current job finished"
            if time.monotonic() >= deadline:
                break
            time.sleep(0.5)
    except KeyboardInterrupt:
        return "stopped waiting (interrupted)"
    if idle:
        return "idle"
    return f"current job still running after {int(timeout)}s; stopped anyway"


def stop(cfg: Config, label: str | None = None, timeout: int = 10) -> str:
    """Stop one instance; with no label, the single running one. Returns the label."""
    live = [st.instance for st in status() if st.state != "dead"]
    if label is None:
        if not live:
            raise Error("nothing is running")
        if len(live) > 1:
            raise Error("several instances are running; pass a label: " + ", ".join(i.label for i in live))
        inst = live[0]
    else:
        inst = next((i for i in live if i.label == label), None)
        if inst is None:
            # Untracked container left over from a crash?
            engine = shutil.which(cfg.settings.runner) if cfg.settings.runner != "native" else None
            name = R.container_name(cfg.settings, label)
            if engine and R.container_state(engine, name):
                R.stop_container(engine, name, timeout)
                R.rm_container(engine, name)
                return label
            raise Error(f"'{label}' is not running")
    maintenance = None
    if inst.engine == "koboldcpp":  # no new jobs, then let the current one finish
        from . import horde as H
        maintenance = H.set_maintenance(cfg, True)
        maintenance += "; " + _wait_idle(inst, cfg.settings.horde.stop_grace)
    if inst.container:
        engine = shutil.which(inst.runner)
        if engine:
            R.stop_container(engine, inst.container, timeout)
            R.rm_container(engine, inst.container)
    _terminate(inst.pid, timeout)
    _state_path(inst.label).unlink(missing_ok=True)
    if maintenance:
        H.key_file().unlink(missing_ok=True)
        with open(inst.log, "a") as f:
            f.write(f"# {maintenance}\n")
    return inst.label
