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


class _Entry:
    def __init__(self, path, size):
        self.path, self.size = path, size


def test_list_gguf_collapses_shards(monkeypatch):
    entries = [_Entry("README.md", 1), _Entry("q4/m-Q4.gguf", 10), _Entry("m-Q8-00002-of-00002.gguf", 5),
               _Entry("m-Q8-00001-of-00002.gguf", 7)]
    monkeypatch.setattr(hf.HfApi, "list_repo_tree", lambda self, repo, recursive=True: entries)
    assert hf.list_gguf("org/m") == [{"path": "m-Q8-00001-of-00002.gguf", "size": 12, "shards": 2},
                                     {"path": "q4/m-Q4.gguf", "size": 10, "shards": 1}]


def test_pull_sharded_uses_snapshot(env, monkeypatch):
    calls = {}

    def fake_snapshot(repo_id, allow_patterns, local_dir, **kw):
        calls["patterns"] = allow_patterns
        for i in (1, 2):
            shutil.copy(env.models_dir / "a.gguf", f"{local_dir}/m-0000{i}-of-00002.gguf")
        return local_dir

    monkeypatch.setattr(hf, "snapshot_download", fake_snapshot)
    cfg = C.load()
    p = hf.pull(cfg, "org/m", "m-00002-of-00002.gguf")
    assert calls["patterns"] == ["m-*-of-00002.gguf"]
    assert yaml.safe_load(p.read_text()) == {"label": "m", "file": "m-00001-of-00002.gguf", "hf_repo": "org/m"}
