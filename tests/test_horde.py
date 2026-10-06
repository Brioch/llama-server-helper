import json
import os
import signal
import stat
import threading
import time

import pytest

from fake_horde import FakeHorde
from llama_server_helper import cli
from llama_server_helper import config as C
from llama_server_helper import horde as H
from llama_server_helper import meta
from llama_server_helper import process as P
from llama_server_helper import runner as R


def entry(repo, params=7_000_000_000):
    name = repo.split("/")[-1]
    return {"name": repo, "model_name": name, "parameters": params, "baseline": "llama", "display_name": name}


REFERENCE = {
    "org/Model-A": entry("org/Model-A"),
    "aphrodite/org/Model-A": entry("org/Model-A"),
    "koboldcpp/Model-A": entry("org/Model-A"),
    "other/Big-Model-70B": entry("other/Big-Model-70B", 70_000_000_000),
    "koboldcpp/Big-Model-70B": entry("other/Big-Model-70B", 70_000_000_000),
}


def wait(pred, timeout=10):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if pred():
            return True
        time.sleep(0.05)
    return False


@pytest.fixture
def fake():
    f = FakeHorde()
    yield f
    f.close()


@pytest.fixture
def hz(env, fake, monkeypatch):
    """env with a horde: block using the fake KoboldCpp and the fake Horde, a seeded reference and an API key."""
    with open(env.config_path, "a") as f:
        f.write(f"    hf_repo: someone/Model-A-GGUF\nhorde:\n  worker_name: w\n  koboldcpp: {env.kcpp}\n"
                f"  koboldcpp_args: []\n  url: {fake.url}\n  stop_grace: 10\n")
    env.state_dir.mkdir(parents=True, exist_ok=True)
    (env.state_dir / "horde-models.json").write_text(json.dumps(REFERENCE))
    monkeypatch.setenv(H.KEY_ENV, "secret-key")
    monkeypatch.setattr(P, "IDLE_CONFIRM", 0.3)
    yield env
    for inst in P.list_instances():
        try:
            os.killpg(inst.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def set_horde(env, text):
    env.config_path.write_text(env.config_path.read_text().replace("  worker_name: w\n", text))


# ---------------------------------------------------------------- name resolution

def test_resolve_from_hf_repo_without_gguf_suffix(hz):
    name, e = H.resolve(C.load(), "a")
    assert name == "koboldcpp/Model-A" and e["parameters"] == 7_000_000_000


def lineage(monkeypatch, steps):
    real = meta.model_infos
    monkeypatch.setattr(meta, "model_infos", lambda cfg, ms: {
        m.label: {**real(cfg, ms)[m.label], "lineage": [{"repo": r, "relation": rel} for r, rel in steps],
                  "base_model": steps[-1][0]} for m in ms})


def test_resolve_through_quantization_only(hz, monkeypatch):
    hz.config_path.write_text(hz.config_path.read_text().replace("someone/Model-A-GGUF", "quanter/Whatever-GGUF"))
    lineage(monkeypatch, [("Other/big-model-70b", "quantized"), ("base/Base-70B", "finetune")])
    assert H.resolve(C.load(), "a")[0] == "koboldcpp/Big-Model-70B"
    # a fine-tune of a known model is another model: never reported under its base's name
    lineage(monkeypatch, [("Other/big-model-70b", None)])  # GGUF repo, relation not stated
    assert H.resolve(C.load(), "a")[0] == "koboldcpp/Big-Model-70B"
    lineage(monkeypatch, [("tuner/RP-Tune-70B", "quantized"), ("other/Big-Model-70B", None)])
    with pytest.raises(C.Error, match="not in the AI Horde"):  # unstated is only trusted on the GGUF repo's own step
        H.resolve(C.load(), "a")
    lineage(monkeypatch, [("tuner/RP-Tune-70B", "quantized"), ("other/Big-Model-70B", "finetune")])
    with pytest.raises(C.Error, match=r"tried quanter/Whatever, tuner/RP-Tune-70B, Whatever, RP-Tune-70B\)"):
        H.resolve(C.load(), "a")


def test_resolve_override(hz):
    set_horde(hz, "  worker_name: w\n  models: {b: koboldcpp/Custom}\n")
    assert H.resolve(C.load(), "b") == ("koboldcpp/Custom", None)


def test_resolve_unknown_suggests(hz):
    hz.config_path.write_text(hz.config_path.read_text().replace("someone/Model-A-GGUF", "someone/Model-B-GGUF"))
    with pytest.raises(C.Error, match=r"not in the AI Horde text model reference.*Similar names in the reference: org/Model-A"):
        H.resolve(C.load(), "a")
    with pytest.raises(C.Error, match="'b' has no hf_repo"):
        H.resolve(C.load(), "b")


def test_reference_refresh_and_offline(hz, monkeypatch):
    path = hz.state_dir / "horde-models.json"
    old = time.time() - H.REFERENCE_TTL - 10
    os.utime(path, (old, old))
    monkeypatch.setattr(H, "_get_json", lambda *a, **kw: {"x/Y": entry("x/Y")})
    assert list(H.reference()) == ["x/Y"]
    os.utime(path, (old, old))

    def offline(*a, **kw):
        raise OSError("offline")

    monkeypatch.setattr(H, "_get_json", offline)
    assert list(H.reference()) == ["x/Y"]  # stale cache still serves
    path.unlink()
    with pytest.raises(C.Error, match="cannot download"):
        H.reference()


# ---------------------------------------------------------------- command

def test_koboldcpp_command(hz):
    hz.models_d.mkdir()
    (hz.models_d / "c.yaml").write_text(
        "file: b.gguf\nctx_size: 8192\nn_gpu_layers: 99\ntensor_split: '7,3'\ncache_type_k: q8_0\ncache_type_v: q8_0\n"
        "flash_attn: 'on'\nmlock: true\nno_mmap: false\njinja: true\nmmproj: mmproj-a.gguf\ntemperature: 0.7\n"
        "parallel: 2\nextra_args: ['--foo']\n")
    set_horde(hz, "  worker_name: w\n  max_length: 256\n")
    hz.config_path.write_text(hz.config_path.read_text().replace("koboldcpp_args: []", "koboldcpp_args: ['--usecuda']"))
    cfg = C.load()
    argv, ignored = R.koboldcpp_command(cfg, cfg.get("c"), 9000, "koboldcpp/X", "/k.kcpps")
    assert argv[0] == str(hz.kcpp)
    joined = " ".join(argv)
    for part in ["--model " + str(hz.models_dir / "b.gguf"), "--port 9000", "--skiplauncher",
                 "--hordemodelname koboldcpp/X", "--hordeworkername w", "--hordegenlen 256", "--hordemaxctx 0",
                 "--config /k.kcpps", "--contextsize 8192", "--gpulayers 99", "--tensor_split 7 3", "--quantkv q8_0",
                 "--usemlock", "--jinja", "--mmproj " + str(hz.models_dir / "mmproj-a.gguf")]:
        assert part in joined
    assert "--nommap" not in argv and "--host" not in argv and argv[-1] == "--usecuda"
    assert ignored == ["temperature=0.7", "parallel=2", "extra_args (llama-server flags)"]


# ---------------------------------------------------------------- lifecycle

def test_horde_start_stop(hz, fake, monkeypatch):
    monkeypatch.setenv("FAKE_KCPP_DELAY", "0.5")
    cfg = C.load()
    inst = P.start(cfg, "a", horde=True)
    assert inst.engine == "koboldcpp" and inst.runner == "native" and inst.container is None
    assert "AI Horde maintenance off" in inst.notes
    assert fake.maintenance == [False]
    assert "secret-key" not in json.dumps(inst.command)
    assert "secret-key" not in (hz.state_dir / "instances" / "a.json").read_text()
    key = H.key_file()
    assert stat.S_IMODE(key.stat().st_mode) == 0o600 and json.loads(key.read_text()) == {"hordekey": "secret-key"}
    [st] = P.status()
    assert st.state == "starting"
    P.wait_ready(inst, timeout=10)
    assert P.status()[0].state == "running"
    log = P.tail_log("a")
    assert "# AI Horde maintenance off" in log and '{"config_keys": ["hordekey"]}' in log
    assert not P.config_changed(cfg, inst)
    with pytest.raises(C.Error, match="horde start a"):
        P.restart(cfg, "a")
    assert P.stop(cfg, "a") == "a"
    assert fake.maintenance == [False, True]
    assert not key.exists()
    assert P.status() == []
    assert P.tail_log("a").endswith("# AI Horde maintenance on; current job finished\n")


def test_horde_stop_waits_for_the_current_job(hz, fake, monkeypatch):
    busy = hz.tmp / "busy"
    busy.touch()
    monkeypatch.setenv("FAKE_KCPP_BUSY", str(busy))
    cfg = C.load()
    cfg.settings.horde.stop_grace = 30
    inst = P.start(cfg, "a", horde=True)
    P.wait_ready(inst, timeout=10)
    done = threading.Event()
    threading.Thread(target=lambda: (P.stop(cfg, "a"), done.set()), daemon=True).start()
    assert wait(lambda: fake.maintenance == [False, True])  # maintenance first
    assert not done.wait(1) and P._pid_alive(inst.pid)  # still generating: not stopped
    busy.unlink()
    assert done.wait(10) and not P._pid_alive(inst.pid)
    assert "current job finished" in P.tail_log("a")


def test_horde_stop_gives_up_after_stop_grace(hz, fake, monkeypatch):
    busy = hz.tmp / "busy"
    busy.touch()
    monkeypatch.setenv("FAKE_KCPP_BUSY", str(busy))
    cfg = C.load()
    cfg.settings.horde.stop_grace = 1
    P.wait_ready(P.start(cfg, "a", horde=True), timeout=10)
    assert P.stop(cfg, "a") == "a"
    assert "current job still running after 1s; stopped anyway" in P.tail_log("a")


def test_horde_start_errors(hz, monkeypatch):
    cfg = C.load()
    hz.config_path.write_text(hz.config_path.read_text().replace("someone/Model-A-GGUF", "someone/Unknown-GGUF"))
    with pytest.raises(C.Error, match="not in the AI Horde text model reference"):
        P.start(C.load(), "a", horde=True)
    cfg.settings.horde.koboldcpp = str(hz.tmp / "missing")
    with pytest.raises(C.Error, match="KoboldCpp binary"):
        P.start(cfg, "a", horde=True)
    monkeypatch.delenv(H.KEY_ENV)
    with pytest.raises(C.Error, match="no AI Horde API key"):
        P.start(cfg, "a", horde=True)
    cfg.settings.horde.worker_name = ""
    with pytest.raises(C.Error, match="worker_name"):
        P.start(cfg, "a", horde=True)
    assert P.status() == [] and not H.key_file().exists()


def test_horde_replaces_llama_server(hz, fake):
    set_horde(hz, "  worker_name: w\n  models: {b: koboldcpp/Custom}\n")
    cfg = C.load()
    P.wait_ready(P.start(cfg, "a"), timeout=10)
    with pytest.raises(P.NeedsConfirm):
        P.start(cfg, "b", horde=True)
    inst = P.start(cfg, "b", horde=True, others="replace")
    assert [st.instance.label for st in P.status()] == ["b"]
    assert "--hordemodelname koboldcpp/Custom" in " ".join(inst.command)


# ---------------------------------------------------------------- CLI, web, config

def test_cli_horde(hz, fake, capsys):
    assert cli.main(["horde", "name", "a"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("koboldcpp/Model-A\n") and "7B parameters" in out
    assert cli.main(["horde", "start", "a"]) == 0
    out = capsys.readouterr().out
    assert "started 'a' on the AI Horde with KoboldCpp" in out and "waiting for /api/v1/model" in out
    assert cli.main(["status"]) == 0
    assert "koboldcpp" in capsys.readouterr().out
    assert cli.main(["stop", "a"]) == 0


def test_cli_horde_worker_and_demand(hz, fake, capsys):
    assert cli.main(["horde", "worker"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("w: online, maintenance off\n")
    assert "koboldcpp/Model-A" in out and "42 requests, 15.8 tokens per second" in out and "1d 1h" in out
    assert "1234" in out or "1235" in out
    assert cli.main(["horde", "worker", "nobody"]) == 1
    assert "no worker named 'nobody'" in capsys.readouterr().err
    assert cli.main(["horde", "demand", "-n", "1"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0].split() == ["MODEL", "QUEUED", "JOBS", "WORKERS", "ETA"]
    assert out[1].split() == ["koboldcpp/Busy", "7708", "23", "2", "120s"] and len(out) == 2
    assert cli.main(["horde", "name"]) == 1


def test_cli_horde_stats(hz, fake, capsys):
    assert cli.main(["horde", "stats", "-n", "2"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0] == "last day: 400 requests, 2.5M tokens"
    assert out[1].split() == ["MODEL", "REQUESTS", "SHARE", "WORKERS", "PER", "WORKER"]
    assert out[2].split() == ["koboldcpp/Busy", "300", "75.0%", "2", "150"]
    assert out[3].split() == ["koboldcpp/Small", "100", "25.0%", "3", "33"] and len(out) == 4
    assert cli.main(["horde", "stats", "--period", "month"]) == 0
    assert capsys.readouterr().out.startswith("last month: 9000 requests")


def test_cli_horde_rename(hz, fake, capsys):
    assert cli.main(["horde", "rename", "w2"]) == 1
    assert "'w' is online; stop the model serving it" in capsys.readouterr().err
    fake.online = False
    assert cli.main(["horde", "rename", "Other-Worker"]) == 1
    assert "'Other-Worker' already exists" in capsys.readouterr().err
    assert cli.main(["horde", "rename", "w2"]) == 0
    out = capsys.readouterr().out
    assert "renamed worker 'w' to 'w2'" in out and "now set horde: worker_name: w2" in out
    assert fake.updates == [("wid", {"name": "w2"})]
    _, _, _, key = next(c for c in fake.calls if c[0] == "PUT")
    assert key == "secret-key"


def test_cli_horde_delete(hz, fake, capsys, monkeypatch):
    assert cli.main(["horde", "delete"]) == 1
    assert "needs a worker NAME" in capsys.readouterr().err
    assert cli.main(["horde", "delete", "Other-Worker"]) == 1  # not a tty, no --yes
    assert "--yes" in capsys.readouterr().err
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda prompt: "nope")
    assert cli.main(["horde", "delete", "Other-Worker"]) == 1
    assert fake.deleted == []
    monkeypatch.setattr("builtins.input", lambda prompt: "Other-Worker")
    assert cli.main(["horde", "delete", "Other-Worker"]) == 0
    assert fake.deleted == ["oid"]
    assert cli.main(["horde", "delete", "w", "--yes"]) == 1  # online
    assert fake.deleted == ["oid"]


def test_web_horde_start(hz, fake):
    from llama_server_helper.web import create_app
    client = create_app().test_client()
    r = client.post("/api/start", json={"label": "a", "horde": True})
    assert r.status_code == 200 and "AI Horde maintenance off" in r.get_json()["notes"]
    [inst] = client.get("/api/status").get_json()["instances"]
    assert inst["engine"] == "koboldcpp"
    page = client.get("/").data
    assert b'data-horde="1"' in page and b'data-role="open-lite"' in page
    assert client.post("/api/stop", json={"label": "a"}).status_code == 200


def test_config_rejects_bad_horde(hz):
    text = hz.config_path.read_text()
    hz.config_path.write_text(text + "  workername: x\n")
    with pytest.raises(C.Error, match="unknown horde setting 'workername' \\(did you mean worker_name\\?\\)"):
        C.load()
    hz.config_path.write_text(text.replace("koboldcpp_args: []", "koboldcpp_args: {usecuda: 1}"))
    with pytest.raises(C.Error, match="koboldcpp_args must be a list"):
        C.load()
    hz.config_path.write_text(text.replace("koboldcpp_args: []", "koboldcpp_args: ['--usecuda --contextsize 16384']"))
    with pytest.raises(C.Error, match="holds several flags"):
        C.load()
    hz.config_path.write_text(text.replace("koboldcpp_args: []", "koboldcpp_args: --usecuda --chatcompletionsadapter 'a b.json'"))
    assert C.load().settings.horde.koboldcpp_args == ["--usecuda", "--chatcompletionsadapter", "a b.json"]
