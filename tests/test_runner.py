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


def test_ui_mcp_proxy_allow_private_urls(env, which):
    cfg = C.load()
    m = C.Model(label="x", file="a.gguf", ui_mcp_proxy=True, ui_mcp_proxy_allow_private_urls=True)
    for runner in (None, "docker", "podman"):
        cmd = R.command(cfg, m, runner=runner)
        assert "--ui-mcp-proxy" in cmd and "--ui-mcp-proxy-allow-private-urls" in cmd
    # unset (the default) or false: not passed, llama-server refuses private URLs itself
    assert "--ui-mcp-proxy" not in R.command(cfg, C.Model(label="x", file="a.gguf"))
    m.ui_mcp_proxy = False
    m.ui_mcp_proxy_allow_private_urls = False
    assert "--ui-mcp-proxy" not in R.command(cfg, m) and "--ui-mcp-proxy-allow-private-urls" not in R.command(cfg, m)


def test_mcp_servers_config(env, which):
    cfg = C.load()
    m = C.Model(label="x", file="a.gguf", mcp_servers_config="mcp.json")
    assert R.command(cfg, m)[R.command(cfg, m).index("--mcp-servers-config") + 1] == str(env.models_dir / "mcp.json")
    d = R.command(cfg, m, runner="docker")
    assert d[d.index("--mcp-servers-config") + 1] == "/models/mcp.json"
    assert "--mcp-servers-config" not in R.command(cfg, C.Model(label="x", file="a.gguf"))


def test_lora_args(env, which):
    cfg = C.load()
    m = C.Model(label="x", file="a.gguf", lora="style.gguf")
    assert R.command(cfg, m, runner="docker")[-2:] == ["--lora", "/models/style.gguf"]
    m.lora_scale = 0.5
    assert R.command(cfg, m)[-2:] == ["--lora-scaled", f"{env.models_dir / 'style.gguf'}:0.5"]
    m.lora = None  # a scale alone does nothing
    assert "--lora-scaled" not in R.command(cfg, m)


def test_llama_api_key_passed_by_name(env, which, monkeypatch):
    cfg = C.load()
    m = cfg.models["a"]
    monkeypatch.delenv("LLAMA_API_KEY", raising=False)
    native = R.command(cfg, m)
    for runner in ("docker", "podman"):
        assert "-e" not in R.command(cfg, m, runner=runner)
    monkeypatch.setenv("LLAMA_API_KEY", "secret")
    for runner in ("docker", "podman"):
        d = R.command(cfg, m, runner=runner)
        assert d[d.index("-e") + 1] == "LLAMA_API_KEY" and d.index("-e") < d.index(cfg.settings.image)
        assert not any("secret" in a for a in d)
    assert R.command(cfg, m) == native
