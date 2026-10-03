import json
import os
import signal
import subprocess
import time

import pytest

from llama_server_helper import config as C
from llama_server_helper import process as P
from llama_server_helper import runner as R


def wait(pred, timeout=5):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if pred():
            return True
        time.sleep(0.05)
    return False


@pytest.fixture(autouse=True)
def cleanup(env):
    yield
    for inst in P.list_instances():
        try:
            os.killpg(inst.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def test_start_status_stop(env):
    cfg = C.load()
    inst = P.start(cfg, "a")
    assert (env.state_dir / "instances" / "a.json").is_file()
    assert wait(lambda: P.health(inst.host, inst.port) == "ok")
    [st] = P.status()
    assert st.state == "running" and st.instance.label == "a"
    argv = json.loads(P.tail_log("a").splitlines()[0])
    assert "--ctx-size" in argv and argv[argv.index("--ctx-size") + 1] == "4096"
    assert "--alias" in argv
    with pytest.raises(C.Error, match="already running"):
        P.start(cfg, "a")
    assert P.stop(cfg) == "a"
    assert not (env.state_dir / "instances" / "a.json").exists()
    assert not P._pid_alive(inst.pid)
    assert P.status() == []
    with pytest.raises(C.Error, match="nothing is running"):
        P.stop(cfg)


def test_loading_then_ready(env, monkeypatch):
    monkeypatch.setenv("FAKE_LLAMA_DELAY", "1.5")
    cfg = C.load()
    inst = P.start(cfg, "a")
    assert wait(lambda: P.health(inst.host, inst.port) == "loading")
    [st] = P.status()
    assert st.state == "starting"
    P.wait_ready(inst, timeout=10)
    assert P.status()[0].state == "running"


def test_second_model_needs_a_choice(env, monkeypatch):
    monkeypatch.setattr(P, "gpu_memory", lambda: None)
    env.models_d.mkdir()
    (env.models_d / "x.yaml").write_text("file: b.gguf\n")
    (env.models_d / "y.yaml").write_text(f"file: b.gguf\nport: {env.port + 1}\n")
    cfg = C.load()
    P.start(cfg, "a")
    # same port: only replacing is possible
    with pytest.raises(P.NeedsConfirm) as e:
        P.start(cfg, "x")
    assert not e.value.alongside_ok and [i.label for i in e.value.running] == ["a"]
    assert "same port" in str(e.value)
    with pytest.raises(C.Error, match="'a' is running on port"):
        P.start(cfg, "x", others="alongside")
    # another port: alongside is allowed after confirming
    with pytest.raises(P.NeedsConfirm) as e:
        P.start(cfg, "y")
    assert e.value.alongside_ok and "may exhaust GPU memory" in str(e.value)
    y = P.start(cfg, "y", others="alongside")
    assert y.port == env.port + 1
    assert wait(lambda: len([s for s in P.status() if s.state == "running"]) == 2)
    with pytest.raises(C.Error, match="several instances"):
        P.stop(cfg)
    # replace stops everything else first
    x = P.start(cfg, "x", others="replace")
    assert [s.instance.label for s in P.status() if s.state != "dead"] == ["x"] and x.port == env.port
    assert not P._pid_alive(y.pid)
    with pytest.raises(C.Error, match="others must be"):
        P.start(cfg, "a", others="sure")
    P.stop(cfg, "x")


def test_replace_does_not_stop_anything_when_the_new_model_is_invalid(env, monkeypatch):
    monkeypatch.setattr(P, "gpu_memory", lambda: None)
    env.models_d.mkdir()
    (env.models_d / "x.yaml").write_text("file: b.gguf\n")
    cfg = C.load()
    P.start(cfg, "a")
    cfg.settings.llama_server = "/nonexistent/llama-server"
    with pytest.raises(C.Error, match="not found"):
        P.start(cfg, "x", others="replace")
    assert [s.instance.label for s in P.status() if s.state != "dead"] == ["a"]


def test_vram_note(env, monkeypatch):
    class Run:
        returncode = 0
        stdout = "0, NVIDIA GeForce RTX 4090, 21800, 24564\n"

    monkeypatch.setattr(P.shutil, "which", lambda n: "/usr/bin/nvidia-smi" if n == "nvidia-smi" else None)
    monkeypatch.setattr(P.subprocess, "run", lambda *a, **k: Run)
    assert P.gpu_memory() == [{"index": 0, "name": "NVIDIA GeForce RTX 4090", "used": 21800 << 20, "total": 24564 << 20}]
    note = P.vram_note(17 * 2**30)
    assert "about 17.0 GiB of VRAM" in note and "21.3 GiB of 24.0 GiB (2.7 GiB free)" in note
    assert "will not fit" in note
    assert "will not fit" not in P.vram_note(1 << 30)
    Run.returncode = 9  # driver not reachable
    assert P.gpu_memory() is None and P.vram_note(None) == ""
    assert P.vram_note(2**30) == "its weights alone need about 1.0 GiB of VRAM, plus the KV cache"


def test_confirm_message_includes_weights(env, monkeypatch):
    monkeypatch.setattr(P, "gpu_memory", lambda: [{"index": 0, "name": "g", "used": 0, "total": 1 << 20}])
    (env.models_dir / "b.gguf").write_bytes(b"w" * (3 << 20))
    (env.models_dir / "style-lora.gguf").write_bytes(b"w" * (2 << 20))
    env.models_d.mkdir()
    (env.models_d / "y.yaml").write_text(f"file: b.gguf\nport: {env.port + 1}\n")
    (env.models_d / "z.yaml").write_text(f"file: b.gguf\nlora: style-lora.gguf\nport: {env.port + 1}\n")
    cfg = C.load()
    P.start(cfg, "a")
    with pytest.raises(P.NeedsConfirm, match="about 3 MiB of VRAM.*will not fit"):
        P.start(cfg, "y")
    with pytest.raises(P.NeedsConfirm, match="about 5 MiB of VRAM"):  # base + LoRA
        P.start(cfg, "z")
    P.stop(cfg, "a")


def test_port_in_use_by_foreign_process(env):
    import socket
    cfg = C.load()
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("0.0.0.0", env.port))
        s.listen()
        with pytest.raises(C.Error, match="already in use"):
            P.start(cfg, "a")


def test_dead_process_is_reaped(env):
    cfg = C.load()
    inst = P.start(cfg, "a")
    os.killpg(inst.pid, signal.SIGKILL)
    assert wait(lambda: not P._pid_alive(inst.pid))
    assert [s.state for s in P.status()] == ["dead"]
    assert P.list_instances() == []
    P.start(cfg, "a")  # port is free again


def test_crash_during_startup_reports_log(env):
    env.models_d.mkdir()
    (env.models_d / "x.yaml").write_text("file: b.gguf\n")
    cfg = C.load()
    (env.models_dir / "b.gguf").unlink()
    cfg.models["x"].exists = True  # bypass the pre-check so the fake exits with 1
    inst = P.start(cfg, "x")
    with pytest.raises(C.Error, match="exited during startup") as e:
        P.wait_ready(inst, timeout=5)
    assert "model file not found" in str(e.value)
    assert P.list_instances() == []
    # the crash stays visible until dismissed or restarted
    for _ in range(2):
        [st] = P.status()
        assert st.state == "dead" and st.exited_at and "model file not found" in st.log_tail
    assert P.dismiss("x") == ["x"] and P.status() == []
    P.start(cfg, "x")
    assert wait(lambda: any(s.state == "dead" for s in P.status()))
    P.start(cfg, "a")  # starting another model does not clear x's marker
    assert [s.instance.label for s in P.status() if s.state == "dead"] == ["x"]
    assert P.dismiss() == ["x"]


def test_stale_pid_is_not_alive(env):
    cfg = C.load()
    inst = P.start(cfg, "a")
    inst.proc_start = (inst.proc_start or 0) + 1
    P._write(inst)
    assert P.status()[0].state == "dead"
    os.killpg(inst.pid, signal.SIGKILL)


def test_missing_model_file(env):
    env.models_d.mkdir()
    (env.models_d / "gone.yaml").write_text("file: gone.gguf\n")
    with pytest.raises(C.Error, match="not found in"):
        P.start(C.load(), "gone")


def test_container_stop_path(env, monkeypatch):
    calls = []
    monkeypatch.setattr(R, "stop_container", lambda e, n, t=10: calls.append(("stop", n)))
    monkeypatch.setattr(R, "rm_container", lambda e, n: calls.append(("rm", n)))
    monkeypatch.setattr(R, "container_state", lambda e, n: None)
    monkeypatch.setattr(P.shutil, "which", lambda n: "/usr/bin/podman")
    proc = subprocess.Popen(["sleep", "30"], start_new_session=True)
    inst = P.Instance(label="c", file="a.gguf", runner="podman", pid=proc.pid, proc_start=P.proc_start(proc.pid),
                      container="llamacpp-c", host="0.0.0.0", port=env.port, log="", started_at="", command=[])
    P._write(inst)
    assert P.stop(C.load(), "c") == "c"
    assert calls == [("stop", "llamacpp-c"), ("rm", "llamacpp-c")]
    assert not P._pid_alive(proc.pid) and P.list_instances() == []
    # untracked leftover container
    monkeypatch.setattr(R, "container_state", lambda e, n: "exited")
    cfg = C.load()
    cfg.settings.runner = "podman"
    assert P.stop(cfg, "zzz") == "zzz"
    assert calls[-2:] == [("stop", "llamacpp-zzz"), ("rm", "llamacpp-zzz")]


def test_lora_checks(env):
    from gguf_builder import lora_like
    lora_like(env.models_dir / "style-lora.gguf")
    env.models_d.mkdir()
    (env.models_d / "nolora.yaml").write_text("file: b.gguf\nlora: gone.gguf\n")
    cfg = C.load()
    with pytest.raises(C.Error, match="is a LoRA adapter, not a model"):
        P.start(cfg, "style-lora")
    with pytest.raises(C.Error, match="LoRA file 'gone.gguf' not found"):
        P.start(cfg, "nolora")


def test_config_changed_and_restart(env):
    env.models_d.mkdir()
    (env.models_d / "x.yaml").write_text("file: b.gguf\nctx_size: 8\n")
    cfg = C.load()
    inst = P.start(cfg, "x")
    assert not P.config_changed(cfg, inst)
    (env.models_d / "x.yaml").write_text("file: b.gguf\nctx_size: 16\nlora: gone.gguf\n")
    cfg = C.load()
    assert P.config_changed(cfg, inst)
    with pytest.raises(C.Error, match="LoRA file 'gone.gguf' not found"):
        P.restart(cfg, "x")
    assert P._pid_alive(inst.pid)  # a bad config does not stop the running model
    (env.models_d / "x.yaml").write_text("file: b.gguf\nctx_size: 16\n")
    cfg = C.load()
    new = P.restart(cfg, "x")
    assert not P._pid_alive(inst.pid) and new.command[new.command.index("--ctx-size") + 1] == "16"
    assert not P.config_changed(cfg, new)
    P.stop(cfg, "x")
    with pytest.raises(C.Error, match="'x' is not running"):
        P.restart(cfg, "x")
