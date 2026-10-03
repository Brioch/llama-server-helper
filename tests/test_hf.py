import shutil

import yaml

from llama_server_helper import config as C
from llama_server_helper import hf


def test_pull_registers(env, monkeypatch):
    def fake_download(repo_id, filename, local_dir, **kw):
        dst = f"{local_dir}/{filename}"
        shutil.copy(env.models_dir / "a.gguf", dst)
        return dst

    monkeypatch.setattr(hf, "hf_hub_download", fake_download)
    cfg = C.load()
    p = hf.pull(cfg, "org/repo", "c-Q4.gguf", extra={"ctx_size": 123})
    assert yaml.safe_load(p.read_text()) == {"label": "c-Q4", "file": "c-Q4.gguf", "hf_repo": "org/repo", "ctx_size": 123}
    assert C.load().models["c-Q4"].hf_repo == "org/repo"
