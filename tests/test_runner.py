import pytest

from llama_server_helper import config as C
from llama_server_helper import runner as R


@pytest.fixture
def which(monkeypatch):
    monkeypatch.setattr(R.shutil, "which", lambda name: name if name.startswith("/") else f"/usr/bin/{name}" if name in ("docker", "podman") else None)


def test_native_command(env, which):
    cfg = C.load()
    cmd = R.command(cfg, cfg.models["a"])
    assert cmd == [str(env.fake), "-m", str(env.models_dir / "a.gguf"), "--host", "0.0.0.0", "--port", str(env.port),
                   "--alias", "a", "--ctx-size", "4096", "--temp", "0.5"]


def test_docker_and_podman_commands(env, which):
    cfg = C.load()
    m = C.Model(label="x", file="a.gguf", mmproj="mm.gguf", extra_args=["--z"])
    d = R.command(cfg, m, runner="docker", port=9000)
    assert d[:3] == ["/usr/bin/docker", "run", "--rm"]
    assert "--pull=always" in d and ["--gpus", "all"] == d[d.index("--gpus"):d.index("--gpus") + 2]
    assert d[d.index("--name") + 1] == "llamacpp-x"
    assert d[d.index("-p") + 1] == "0.0.0.0:9000:9000"
    assert d[d.index("-v") + 1] == f"{env.models_dir}:/models"
    assert d[d.index("-m") + 1] == "/models/a.gguf"
    assert d[d.index("--mmproj") + 1] == "/models/mm.gguf"
    assert d[-1] == "--z"
    p = R.command(cfg, m, runner="podman")
    assert "--pull=newer" in p and "nvidia.com/gpu=all" in p and p[p.index("--port") + 1] == str(env.port)


def test_empty_gpu_args_and_missing_engine(env, monkeypatch):
    cfg = C.load()
    cfg.settings.gpu_args = {}
    monkeypatch.setattr(R.shutil, "which", lambda name: "/usr/bin/docker" if name == "docker" else None)
    assert "--gpus" not in R.command(cfg, cfg.models["a"], runner="docker")
    with pytest.raises(C.Error, match="container engine 'podman' not found"):
        R.command(cfg, cfg.models["a"], runner="podman")
    cfg.settings.llama_server = "nope"
    with pytest.raises(C.Error, match="llama-server binary 'nope' not found"):
        R.command(cfg, cfg.models["a"])


def test_lora_args(env, which):
    cfg = C.load()
    m = C.Model(label="x", file="a.gguf", lora="style.gguf")
    assert R.command(cfg, m, runner="docker")[-2:] == ["--lora", "/models/style.gguf"]
    m.lora_scale = 0.5
    assert R.command(cfg, m)[-2:] == ["--lora-scaled", f"{env.models_dir / 'style.gguf'}:0.5"]
    m.lora = None  # a scale alone does nothing
    assert "--lora-scaled" not in R.command(cfg, m)
