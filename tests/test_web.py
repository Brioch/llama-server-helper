import os
import shutil
import signal
import time

import pytest

from llama_server_helper import hf
from llama_server_helper import process as P
from llama_server_helper.web import create_app


@pytest.fixture
def client(env):
    app = create_app()
    app.testing = True
    yield app.test_client()
    for inst in P.list_instances():
        try:
            os.killpg(inst.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def test_index_escapes(env, client):
    env.models_d.mkdir()
    (env.models_d / "x.yaml").write_text('file: b.gguf\ndescription: "<b>hi</b>"\nhf_repo: org/m\n')
    html = client.get("/").get_data(as_text=True)
    assert "&lt;b&gt;hi&lt;/b&gt;" in html and "<b>hi</b>" not in html
    assert 'href="https://huggingface.co/org/m"' in html
    assert 'data-label="a"' in html and "ctx_size=4096" in html


def test_index_hides_missing_files(env, client):
    env.models_d.mkdir()
    (env.models_d / "gone.yaml").write_text("file: gone.gguf\n")
    html = client.get("/").get_data(as_text=True)
    assert 'data-label="gone"' not in html
    assert "Hidden, .gguf not in models_dir" in html and "gone.gguf" in html


def test_add_form(env, client):
    r = client.post("/add", data={"file": "b.gguf", "label": "bee", "ctx_size": "8", "jinja": "true",
                                  "flash_attn": "", "extra_args": "-x y"})
    assert r.status_code == 302
    assert (env.models_d / "bee.yaml").read_text() == "file: b.gguf\nlabel: bee\nctx_size: 8\njinja: true\nextra_args:\n- -x\n- y\n"
    r = client.post("/add", data={"file": "b.gguf", "label": "bad label"})
    assert r.status_code == 400 and "invalid label" in r.get_data(as_text=True)
    assert client.get("/add?file=b.gguf").status_code == 200


def test_edit(env, client):
    env.models_d.mkdir()
    (env.models_d / "x.yaml").write_text("file: b.gguf\nctx_size: 8\njinja: true\nextra_args: [-a, b]\n")
    html = client.get("/").get_data(as_text=True)
    assert 'href="/edit/x"' in html and 'href="/edit/b"' not in html  # b.gguf is referenced by x
    assert 'href="/edit/a"' not in html  # defined in config.yaml
    html = client.get("/edit/x").get_data(as_text=True)
    assert 'value="8"' in html and 'value="-a b"' in html and "<h2>Edit x</h2>" in html
    assert 'value="4096"' not in html  # inherited default is not prefilled
    r = client.post("/edit/x", data={"file": "b.gguf", "label": "x", "ctx_size": "16", "jinja": "true"})
    assert r.status_code == 302
    assert (env.models_d / "x.yaml").read_text() == "file: b.gguf\nlabel: x\nctx_size: 16\njinja: true\n"
    # rename moves the file
    assert client.post("/edit/x", data={"file": "b.gguf", "label": "y"}).status_code == 302
    assert not (env.models_d / "x.yaml").exists() and (env.models_d / "y.yaml").is_file()
    # editing a discovered model creates its file
    assert client.get("/edit/big").status_code == 200
    assert client.post("/edit/big", data={"file": "big-00001-of-00002.gguf", "label": "big", "threads": "4"}).status_code == 302
    assert (env.models_d / "big.yaml").is_file()
    assert client.get("/edit/a").status_code == 400
    assert client.get("/edit/nope").status_code == 404


def test_api_start_stop_logs(env, client):
    r = client.post("/api/start", json={"label": "a"})
    assert r.status_code == 200 and r.get_json()["port"] == env.port
    assert client.post("/api/start", json={"label": "a"}).status_code == 409
    deadline = time.time() + 5
    while time.time() < deadline and client.get("/api/status").get_json()["instances"][0]["state"] != "running":
        time.sleep(0.1)
    st = client.get("/api/status").get_json()["instances"][0]
    assert st["label"] == "a" and st["state"] == "running"
    assert "--alias" in client.get("/api/logs/a").get_data(as_text=True)
    assert client.get("/api/logs/..%2Fx").status_code == 404
    assert client.post("/api/stop", json={}).get_json() == {"stopped": "a"}
    assert client.get("/api/status").get_json() == {"instances": []}
    assert client.post("/api/stop", json={}).status_code == 400
    assert client.post("/api/start", json={"label": "nope"}).status_code == 400


def test_pull_job(env, client, monkeypatch):
    def fake_download(repo_id, filename, local_dir, tqdm_class=None, **kw):
        bar = tqdm_class(total=10, unit="B")
        bar.update(10)
        dst = f"{local_dir}/{filename}"
        shutil.copy(env.models_dir / "a.gguf", dst)
        return dst

    monkeypatch.setattr(hf, "hf_hub_download", fake_download)
    r = client.post("/pull", data={"repo_id": "org/m", "filename": "c.gguf"})
    assert r.status_code == 302
    job_id = r.headers["Location"].rsplit("/", 1)[-1]
    assert client.get(f"/pull/{job_id}").status_code == 200
    deadline = time.time() + 5
    while time.time() < deadline and client.get(f"/api/jobs/{job_id}").get_json()["state"] == "running":
        time.sleep(0.05)
    job = client.get(f"/api/jobs/{job_id}").get_json()
    assert job["state"] == "done" and job["done"] == 10 and (env.models_d / "c.yaml").is_file()
    assert client.get("/api/jobs/zzz").status_code == 404
    assert client.post("/pull", data={"repo_id": "", "filename": ""}).status_code == 400
