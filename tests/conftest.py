import shutil
import socket
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest

FAKE = Path(__file__).parent / "fake_llama_server.py"
GGUFS = ["a.gguf", "b.gguf", "mmproj-a.gguf", "big-00001-of-00002.gguf", "big-00002-of-00002.gguf"]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.delenv("FAKE_LLAMA_DELAY", raising=False)
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    for name in GGUFS:
        (models_dir / name).write_bytes(b"")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake = bin_dir / "llama-server"
    shutil.copy(FAKE, fake)
    fake.chmod(0o755)
    port = free_port()
    config_dir = tmp_path / "config" / "llama-server-helper"
    config_dir.mkdir(parents=True)
    config_path = config_dir / "config.yaml"
    config_path.write_text(textwrap.dedent(f"""\
        runner: native
        models_dir: {models_dir}
        port: {port}
        llama_server: {fake}
        model_defaults:
          ctx_size: 4096
        models:
          - label: a
            file: a.gguf
            temperature: 0.5
        """))
    return SimpleNamespace(
        tmp=tmp_path, config_dir=config_dir, config_path=config_path, models_dir=models_dir,
        models_d=config_dir / "models.d", port=port, fake=fake,
        state_dir=tmp_path / "state" / "llama-server-helper",
    )
