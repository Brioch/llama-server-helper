import json
import os
import re
import shutil
import signal
import time

import pytest
import yaml

from llama_server_helper import config as C
from llama_server_helper import hf
from llama_server_helper import process as P
from llama_server_helper.web import create_app


@pytest.fixture
def client(env):
    app = create_app()
    app.testing = True
    c = app.test_client()
    c.environ_base["HTTP_X_CSRF_TOKEN"] = app.config["CSRF_TOKEN"]  # as app.js sends it
    yield c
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
    assert 'data-role="links"' in html and 'data-role="crash"' in html


def test_crash_feedback_and_dismiss(env, client):
    env.models_d.mkdir()
    (env.models_d / "x.yaml").write_text("file: b.gguf\n")
    # make the fake exit with an error: remove the file between the pre-check and the spawn
    orig = P.prepare

    def prepare_then_delete(*a, **kw):
        r = orig(*a, **kw)
        (env.models_dir / "b.gguf").unlink()
        return r

    P.prepare = prepare_then_delete
    try:
        assert client.post("/api/start", json={"label": "x"}).status_code == 200
    finally:
        P.prepare = orig
    deadline = time.time() + 5
    while time.time() < deadline and not client.get("/api/status").get_json()["exited"]:
        time.sleep(0.1)
    ex = client.get("/api/status").get_json()["exited"]
    assert ex[0]["label"] == "x" and "model file not found" in ex[0]["log_tail"]
    assert client.post("/api/dismiss", json={"label": "x"}).get_json() == {"cleared": ["x"]}
    assert client.get("/api/status").get_json()["exited"] == []


def test_delete_and_command(env, client):
    env.models_d.mkdir()
    (env.models_d / "x.yaml").write_text("file: b.gguf\ntemperature: 0.1\n")
    assert 'data-action="delete"' not in client.get("/").get_data(as_text=True)  # on the edit page only
    html = client.get("/edit/x").get_data(as_text=True)
    assert 'data-action="delete"' in html and 'data-purge-only="1"' not in html
    assert 'data-purge-only="1"' in client.get("/edit/big").get_data(as_text=True)  # discovered: the file only
    d = client.get("/api/command/x").get_json()
    assert d["inherited"] == {"ctx_size": 4096} and "--temp 0.1" in d["command"] and "--ctx-size" in d["argv"]
    assert client.get("/api/command/a").get_json()["inherited"] == {"ctx_size": 4096}
    assert client.get("/api/command/nope").status_code == 404
    assert client.post("/api/models/a/delete", json={}).status_code == 400
    client.post("/api/start", json={"label": "x"})
    assert client.post("/api/models/x/delete", json={}).status_code == 409
    client.post("/api/stop", json={"label": "x"})
    assert client.post("/api/models/x/delete", json={}).get_json() == {"removed": [str(env.models_d / "x.yaml")]}
    assert not (env.models_d / "x.yaml").exists() and (env.models_dir / "b.gguf").exists()
    assert 'data-purge-only="1"' in client.get("/edit/b").get_data(as_text=True)  # b is discovered again
    r = client.post("/api/models/b/delete", json={"purge": True}).get_json()
    assert r == {"removed": [str(env.models_dir / "b.gguf")]} and not (env.models_dir / "b.gguf").exists()


def test_index_hides_missing_files(env, client):
    env.models_d.mkdir()
    (env.models_d / "gone.yaml").write_text("file: gone.gguf\n")
    html = client.get("/").get_data(as_text=True)
    assert 'data-label="gone"' not in html
    assert "1 model hidden" in html and 'href="/missing"' in html
    html = client.get("/missing").get_data(as_text=True)
    assert "<strong>gone</strong>" in html and 'data-action="delete" data-label="gone"' in html
    assert "Pull again" not in html
    (env.models_d / "gone.yaml").write_text("file: gone.gguf\nhf_repo: org/m\n")
    html = client.get("/missing").get_data(as_text=True)
    assert "/pull?repo_id=org/m&amp;filename=gone.gguf&amp;label=gone" in html
    html = client.get("/pull?repo_id=org/m&filename=gone.gguf&label=gone").get_data(as_text=True)
    assert 'value="org/m"' in html and 'value="gone.gguf"' in html and "gone.gguf" in html


def test_add_form(env, client):
    r = client.post("/add", data={"file": "b.gguf", "label": "bee", "ctx_size": "8", "jinja": "true",
                                  "flash_attn": "", "extra_args": "-x y"})
    assert r.status_code == 302
    assert (env.models_d / "bee.yaml").read_text() == "file: b.gguf\nlabel: bee\nctx_size: 8\njinja: true\nextra_args:\n- -x\n- y\n"
    r = client.post("/add", data={"file": "b.gguf", "label": "bad label"})
    assert r.status_code == 400 and "invalid label" in r.get_data(as_text=True)
    assert client.get("/add?file=b.gguf").status_code == 200
    r = client.post("/add", data={"file": "b.gguf", "label": "hub", "hf_repo": "https://hf.co/org/m/tree/main"})
    assert r.status_code == 302 and yaml.safe_load((env.models_d / "hub.yaml").read_text())["hf_repo"] == "org/m"
    r = client.post("/add", data={"file": "b.gguf", "label": "bee2", "hf_repo": "not a repo"})
    assert r.status_code == 400 and "invalid repo id" in r.get_data(as_text=True)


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


def test_edit_reasoning_effort_and_spec(env, client):
    env.models_d.mkdir()
    (env.models_d / "x.yaml").write_text("file: b.gguf\nreasoning_effort: high\nspec_type: draft-dflash\n")
    html = client.get("/edit/x").get_data(as_text=True)
    assert 'name="reasoning_effort"' in html and "<option selected>high</option>" in html
    assert 'name="spec_type"' in html and "<option selected>draft-dflash</option>" in html
    assert 'name="spec_draft_model"' in html and 'name="spec_draft_n_max"' in html
    assert 'name="image_min_tokens"' in html and 'name="image_max_tokens"' in html
    r = client.post("/edit/x", data={"file": "b.gguf", "label": "x", "reasoning_effort": "xhigh",
                                     "spec_type": "draft-dflash", "spec_draft_model": "dflash/d.gguf",
                                     "spec_draft_n_max": "3", "image_min_tokens": "1024", "image_max_tokens": "4096",
                                     "mcp_servers_config": "mcp.json"})
    assert r.status_code == 302
    data = yaml.safe_load((env.models_d / "x.yaml").read_text())
    assert data["reasoning_effort"] == "xhigh" and data["spec_type"] == "draft-dflash"
    assert data["spec_draft_model"] == "dflash/d.gguf" and data["spec_draft_n_max"] == 3
    assert data["image_min_tokens"] == 1024 and data["image_max_tokens"] == 4096
    assert data["mcp_servers_config"] == "mcp.json" and 'name="mcp_servers_config"' in html
    assert 'name="ui_mcp_proxy"' in html and 'name="ui_mcp_proxy_allow_private_urls"' in html
    r = client.post("/edit/x", data={"file": "b.gguf", "label": "x", "ui_mcp_proxy": "true",
                                     "ui_mcp_proxy_allow_private_urls": "true"})
    assert r.status_code == 302
    data = yaml.safe_load((env.models_d / "x.yaml").read_text())
    assert data["ui_mcp_proxy"] is True and data["ui_mcp_proxy_allow_private_urls"] is True
    r = client.post("/edit/x", data={"file": "b.gguf", "label": "x", "reasoning_effort": "huge"})
    assert r.status_code == 400 and "reasoning_effort must be one of" in r.get_data(as_text=True)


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
    assert client.get("/api/status").get_json() == {"instances": [], "exited": []}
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
    r = client.post("/pull", data={"repo_id": "https://huggingface.co/org/m", "filename": "c.gguf"})
    assert r.status_code == 302
    job_id = r.headers["Location"].rsplit("/", 1)[-1]
    assert client.get(f"/pull/{job_id}").status_code == 200
    deadline = time.time() + 5
    while time.time() < deadline and client.get(f"/api/jobs/{job_id}").get_json()["state"] == "running":
        time.sleep(0.05)
    job = client.get(f"/api/jobs/{job_id}").get_json()
    assert job["state"] == "done" and job["done"] == 10 and (env.models_d / "c.yaml").is_file()
    assert job["repo_id"] == "org/m"
    assert client.get("/api/jobs/zzz").status_code == 404
    assert client.post("/pull", data={"repo_id": "", "filename": ""}).status_code == 400


def test_defaults_page(env, client):
    html = client.get("/defaults").get_data(as_text=True)
    assert 'placeholder="4096"' in html and "Model defaults" in html
    r = client.post("/defaults", data={"ctx_size": "32", "flash_attn": "auto", "jinja": ""})
    assert r.status_code == 302
    assert yaml.safe_load((env.config_dir / "model_defaults.yaml").read_text()) == {"ctx_size": 32, "flash_attn": "auto"}
    html = client.get("/").get_data(as_text=True)
    assert "ctx_size=32" in html and "flash_attn=auto" in html
    html = client.get("/add").get_data(as_text=True)
    assert 'placeholder="32"' in html and "inherit (auto)" in html
    assert client.post("/defaults", data={}).status_code == 302
    assert not (env.config_dir / "model_defaults.yaml").exists()


def test_hf_files_api(env, client, monkeypatch):
    monkeypatch.setattr(hf, "list_gguf", lambda repo: [{"path": "x.gguf", "size": 3, "shards": 1}])
    assert client.get("/api/hf/files?repo=org/m").get_json() == {"repo": "org/m", "files": [{"path": "x.gguf", "size": 3, "shards": 1}]}
    assert client.get("/api/hf/files?repo=https://huggingface.co/org/m/tree/main").get_json()["repo"] == "org/m"
    assert client.get("/api/hf/files?repo=not a repo").status_code == 400
    assert client.get("/api/hf/files").status_code == 400


def test_index_filters_and_badges(env, client):
    from gguf_builder import qwen_like
    qwen_like(env.models_dir / "a.gguf")
    qwen_like(env.models_dir / "b.gguf", basename="Gemma3", size_label="4B", file_type=7, ctx=131072)
    env.models_d.mkdir()
    (env.models_d / "x.yaml").write_text('file: b.gguf\ntags: [vision, "<i>"]\n')
    html = client.get("/").get_data(as_text=True)
    assert 'id="filters"' in html
    assert 'data-family="Qwen3.6"' in html and 'data-family="Gemma3"' in html
    assert 'data-size="&lt;4B"' in html and 'data-quant="Q8_0"' in html  # bucket uses the real tensor count
    assert 'data-tags="vision &lt;i&gt;"' in html and "#vision" in html and "<i>" not in html
    assert "ctx 256k" in html and "ctx 128k" in html
    assert 'data-facet="family"' in html and 'data-facet="tags"' in html
    assert html.count('class="chip toggle"') >= 6
    html = client.get("/edit/x").get_data(as_text=True)
    assert 'value="vision, &lt;i&gt;"' in html
    r = client.post("/edit/x", data={"file": "b.gguf", "label": "x", "tags": "a, b"})
    assert r.status_code == 302 and yaml.safe_load((env.models_d / "x.yaml").read_text())["tags"] == ["a", "b"]


def test_no_filter_bar_for_single_model(env, client):
    for name in ["b.gguf", "big-00001-of-00002.gguf", "big-00002-of-00002.gguf"]:
        (env.models_dir / name).unlink()
    assert 'id="filters"' not in client.get("/").get_data(as_text=True)


def test_api_start_second_model_confirm(env, client, monkeypatch):
    monkeypatch.setattr(P, "gpu_memory", lambda: None)
    env.models_d.mkdir()
    (env.models_d / "y.yaml").write_text(f"file: b.gguf\nport: {env.port + 1}\n")
    assert client.post("/api/start", json={"label": "a"}).status_code == 200
    r = client.post("/api/start", json={"label": "y"})
    assert r.status_code == 409
    assert r.get_json()["confirm"] == {"running": ["a"], "alongside": True}
    assert client.post("/api/start", json={"label": "y", "others": "alongside"}).status_code == 200
    r = client.post("/api/start", json={"label": "big"})
    assert r.get_json()["confirm"] == {"running": ["a", "y"], "alongside": False}
    assert client.post("/api/start", json={"label": "big", "others": "replace"}).status_code == 200
    labels = [i["label"] for i in client.get("/api/status").get_json()["instances"]]
    assert labels == ["big"]
    assert 'data-role="confirm"' in client.get("/").get_data(as_text=True)


def test_favorites_web(env, client):
    html = client.get("/").get_data(as_text=True)
    assert html.index('data-label="a"') < html.index('data-label="big"')
    assert 'data-filter="fav"' in html and html.count('data-action="favorite"') == 3
    assert client.post("/api/models/big/favorite", json={"on": True}).get_json() == {"favorite": True}
    html = client.get("/").get_data(as_text=True)
    assert html.index('data-label="big"') < html.index('data-label="a"')  # favorites first
    assert 'data-label="big" data-favorite="1"' in html and 'class="star on"' in html
    assert client.post("/api/models/nope/favorite", json={"on": True}).status_code == 404
    # renaming a starred models.d model keeps the star
    env.models_d.mkdir()
    (env.models_d / "x.yaml").write_text("file: b.gguf\n")
    client.post("/api/models/x/favorite", json={"on": True})
    assert client.post("/edit/x", data={"file": "b.gguf", "label": "x2"}).status_code == 302
    cfg = C.load()
    assert cfg.models["x2"].favorite and "x" not in cfg.favorites
    assert client.post("/api/models/big/favorite", json={"on": False}).get_json() == {"favorite": False}
    assert C.load().favorites == ["x2"]


def test_copy_config_sources(env, client):
    env.models_d.mkdir()
    (env.models_d / "x.yaml").write_text("file: b.gguf\ndescription: hi\nctx_size: 8\njinja: true\nextra_args: [-a, b]\n")
    html = client.get("/add").get_data(as_text=True)
    assert 'id="copy-from"' in html and "<option>x</option>" in html and "<option>a</option>" in html
    data = json.loads(re.search(r'id="copy-data">(.*?)</script>', html).group(1))
    assert data["x"]["ctx_size"] == 8 and data["x"]["jinja"] == "true" and data["x"]["extra_args"] == "-a b"
    assert data["x"]["temperature"] == "" and set(data["x"]) == set(C.FIELDS) | {"extra_args"}
    html = client.get("/edit/x").get_data(as_text=True)
    assert "<option>x</option>" not in html and "<option>a</option>" in html


def test_lora_adapter_card_and_form(env, client):
    from gguf_builder import lora_like
    lora_like(env.models_dir / "style-lora.gguf")
    html = client.get("/").get_data(as_text=True)
    card = html[html.index('data-label="style-lora"'):]
    card = card[:card.index('data-role="log"')]
    assert "LoRA adapter" in card and 'data-action="start"' not in card
    assert 'href="/add?lora=style-lora.gguf"' in card
    html = client.get("/add?lora=style-lora.gguf").get_data(as_text=True)
    assert 'name="lora" value="style-lora.gguf"' in html and 'list="loras"' in html
    ggufs = html[html.index('<datalist id="ggufs">'):html.index('<datalist id="loras">')]
    assert "style-lora.gguf" not in ggufs and "a.gguf" in ggufs
    r = client.post("/add", data={"file": "b.gguf", "label": "b-style", "lora": "style-lora.gguf", "lora_scale": "0.8"})
    assert r.status_code == 302
    assert (env.models_d / "b-style.yaml").read_text() == "file: b.gguf\nlabel: b-style\nlora: style-lora.gguf\nlora_scale: 0.8\n"


def test_reload_changed_config(env, client):
    env.models_d.mkdir()
    (env.models_d / "x.yaml").write_text("file: b.gguf\n")
    assert 'data-action="reload"' in client.get("/").get_data(as_text=True)
    assert client.post("/api/start", json={"label": "x"}).status_code == 200
    assert client.get("/api/status").get_json()["instances"][0]["config_changed"] is False
    (env.models_d / "x.yaml").write_text("file: b.gguf\ntemperature: 0.3\n")
    assert client.get("/api/status").get_json()["instances"][0]["config_changed"] is True
    assert client.post("/api/restart", json={"label": "x"}).status_code == 200
    assert client.get("/api/status").get_json()["instances"][0]["config_changed"] is False
    assert client.post("/api/stop", json={"label": "x"}).status_code == 200
    assert client.post("/api/restart", json={"label": "x"}).status_code == 400  # not running, like /api/stop


def _data(chunks) -> dict:
    return json.loads(next(c.decode() for c in chunks if c.startswith(b"data: "))[6:])


def test_events_stream(env, client, monkeypatch):
    from llama_server_helper import web
    monkeypatch.setattr(web, "EVENTS_INTERVAL", 30)  # only a web action can wake it in time
    r = client.get("/api/events")
    assert r.mimetype == "text/event-stream"
    chunks = iter(r.response)
    assert _data(chunks) == {"instances": [], "exited": []}
    assert client.post("/api/start", json={"label": "a"}).status_code == 200
    t = time.monotonic()
    assert _data(chunks)["instances"][0]["label"] == "a"
    assert client.post("/api/stop", json={"label": "a"}).status_code == 200
    assert _data(chunks)["instances"] == []
    assert time.monotonic() - t < 5
    r.close()


def test_log_stream(env, client, monkeypatch):
    from llama_server_helper import web
    monkeypatch.setattr(web, "FOLLOW_INTERVAL", 0.05)
    log = P.log_path("x")
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text("".join(f"line {i}\n" for i in range(300)) + "partial")
    r = client.get("/api/logs/x/events")
    chunks = iter(r.response)
    first = _data(chunks)
    assert first["reset"] and first["text"].startswith("line 100\n") and first["text"].endswith("line 299\n")
    with open(log, "a") as f:
        f.write(" done\nnext\n")
    assert _data(chunks) == {"text": "partial done\nnext\n"}
    log.write_text("restarted\n")  # a new start rewrites the log
    assert _data(chunks) == {"reset": True, "text": "restarted\n"}
    r.close()
    assert client.get("/api/logs/..%2Fx/events").status_code == 404


def test_job_stream(env, client, monkeypatch):
    from llama_server_helper import web
    monkeypatch.setattr(web, "FOLLOW_INTERVAL", 0.05)
    web.JOBS["j1"] = job = {"id": "j1", "state": "running", "done": 1, "total": 4}
    try:
        chunks = iter(client.get("/api/jobs/j1/events").response)
        assert _data(chunks)["done"] == 1
        job.update(done=3)
        assert _data(chunks)["done"] == 3
        job.update(state="done", done=4)
        assert _data(chunks)["state"] == "done"
        assert next(chunks, None) is None  # the stream ends with the job
    finally:
        del web.JOBS["j1"]
    assert client.get("/api/jobs/nope/events").status_code == 404


def test_review_web(env, client):
    html = client.get("/").get_data(as_text=True)
    assert 'value="rating-desc"' in html and html.count('data-action="rate"') == 15
    assert client.post("/api/models/big/review", json={"rating": 5, "comment": "great"}).get_json() == {"rating": 5, "comment": "great"}
    assert client.post("/api/models/big/review", json={"comment": ""}).get_json() == {"rating": 5, "comment": ""}
    html = client.get("/").get_data(as_text=True)
    assert 'data-rating="5"' in html and html.count('class="rate-star on"') == 5
    assert client.post("/api/models/big/review", json={"rating": 9}).status_code == 400
    assert client.post("/api/models/a/review", json={"rating": 3}).status_code == 400  # config.yaml
    assert client.post("/api/models/nope/review", json={"rating": 3}).status_code == 404
    # the edit form keeps the review
    assert client.post("/edit/big", data={"file": "big-00001-of-00002.gguf", "label": "big", "threads": "4"}).status_code == 302
    m = C.load().models["big"]
    assert m.rating == 5 and m.threads == 4


def test_csrf_refuses_requests_from_other_sites(env, client):
    app = client.application
    token = app.config["CSRF_TOKEN"]
    bare = app.test_client()  # no token, like a form or fetch from another site
    r = bare.post("/api/dismiss", json={})
    assert r.status_code == 403 and "did not come from a page" in r.get_json()["error"]
    r = bare.post("/defaults", data={"ctx_size": "32"})
    assert r.status_code == 403 and "reload the page" in r.get_data(as_text=True)
    assert not (env.config_dir / "model_defaults.yaml").exists()
    # a valid token sent from another origin is refused too
    for header in ("Origin", "Referer"):
        r = client.post("/api/dismiss", json={}, headers={header: "http://evil.example/page"})
        assert r.status_code == 403
    assert client.post("/api/dismiss", json={}, headers={"Origin": "null"}).status_code == 403
    assert bare.post("/api/dismiss", json={}, headers={"X-CSRF-Token": "wrong"}).status_code == 403
    # same origin with the token: accepted, through the header or the form field
    assert client.post("/api/dismiss", json={}, headers={"Origin": "http://localhost"}).status_code == 200
    r = bare.post("/defaults", data={"ctx_size": "32", "csrf_token": token}, headers={"Referer": "http://localhost/defaults"})
    assert r.status_code == 302 and "ctx_size: 32" in (env.config_dir / "model_defaults.yaml").read_text()
    # GETs need no token, and every page carries it for its forms and fetch()
    html = bare.get("/defaults").get_data(as_text=True)
    assert f'<meta name="csrf-token" content="{token}">' in html
    assert f'name="csrf_token" value="{token}"' in html
