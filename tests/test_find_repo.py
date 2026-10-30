import hashlib
import json
import time
from types import SimpleNamespace

import pytest
import yaml

from gguf_builder import write_gguf
from llama_server_helper import config as C
from llama_server_helper import gguf as G
from llama_server_helper import hf
from llama_server_helper.cli import main

NAME = "Qwen3-8B-UD-Q4_K_XL.gguf"


def entry(path, size, sha=None):
    return SimpleNamespace(path=path, size=size, lfs=SimpleNamespace(sha256=sha) if sha else None)


@pytest.fixture
def local(env):
    p = env.models_dir / NAME
    p.write_bytes(b"x" * 1000)
    return SimpleNamespace(path=p, size=1000, sha=hashlib.sha256(b"x" * 1000).hexdigest())


@pytest.fixture
def hub(monkeypatch):
    """Fake search results and repo trees. Tests fill `repos` = {repo_id: [entries]}."""
    state = SimpleNamespace(repos={}, searches=[], listed=[])

    def list_models(self, search=None, filter=None, sort=None, limit=None, **kw):
        state.searches.append(search)
        return [SimpleNamespace(id=r, downloads=1000 - i) for i, r in enumerate(state.repos)
                if search.lower() in r.lower()]

    def list_repo_tree(self, repo_id, recursive=True, **kw):
        state.listed.append(repo_id)
        if state.repos[repo_id] is None:
            raise RuntimeError("401 gated")
        return iter(state.repos[repo_id])

    monkeypatch.setattr(hf.HfApi, "list_models", list_models)
    monkeypatch.setattr(hf.HfApi, "list_repo_tree", list_repo_tree)
    return state


def test_search_query():
    assert hf.search_query("Qwen3-30B-A3B-Instruct-2507-UD-Q4_K_XL.gguf") == "Qwen3-30B-A3B-Instruct-2507"
    assert hf.search_query("Qwen_Qwen3-8B-Q4_K_M.gguf") == "Qwen_Qwen3-8B"
    assert hf.search_query("Model-7B.i1-Q4_K_M.gguf") == "Model-7B"
    assert hf.search_query("big-Q8_0-00001-of-00003.gguf") == "big"


def test_search_queries_widen():
    assert hf.search_queries("Artemis-31B-v1m-Q4_K_M.gguf") == ["Artemis-31B-v1m", "Artemis-31B", "Artemis"]
    assert hf.search_queries("Artemis-31B-v1m-Q4_K_M.gguf", "google/gemma-4-31B-it") == [
        "Artemis-31B-v1m", "Artemis-31B", "gemma-4-31B-it", "Artemis"]
    assert hf.search_queries("Qwen3-8B-Q4_K_M.gguf") == ["Qwen3-8B", "Qwen3"]
    assert hf.search_queries("Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf")[:2] == [
        "Qwen3-30B-A3B-Instruct-2507", "Qwen3-30B-A3B"]
    assert hf.search_queries("x-Q4_K_M.gguf") == []  # too short to search


def test_file_named_differently_from_repo(env, hub):
    """TheDrummer/Artemis-31B-v1.1-GGUF ships 'Artemis-31B-v1m-*.gguf' files."""
    name = "Artemis-31B-v1m-Q4_K_M.gguf"
    (env.models_dir / name).write_bytes(b"z" * 1800)
    hub.repos = {"bartowski/TheDrummer_Artemis-31B-v1.1-GGUF": [entry("TheDrummer_Artemis-31B-v1.1-Q4_K_M.gguf", 1800)],
                 "TheDrummer/Artemis-31B-v1.1-GGUF": [entry("Artemis-31B-v1m-Q2_K.gguf", 900), entry(name, 1800)]}
    r = hf.find_repo(env.models_dir, name, base_model="google/gemma-4-31B-it")
    assert hub.searches == ["Artemis-31B-v1m", "Artemis-31B"]
    assert r["best"] == "TheDrummer/Artemis-31B-v1.1-GGUF" and r["verified"] == "size"


def test_unique_size_match_needs_no_hash(env, local, hub, monkeypatch):
    hub.repos = {"unsloth/Qwen3-8B-GGUF": [entry("README.md", 5), entry(NAME, 1000, "aa")],
                 "other/Qwen3-8B-GGUF": [entry(NAME, 999, "bb")],
                 "gated/Qwen3-8B-GGUF": None}
    monkeypatch.setattr(hf, "file_sha256", lambda *a, **k: pytest.fail("should not hash"))
    r = hf.find_repo(env.models_dir, NAME)
    assert r["best"] == "unsloth/Qwen3-8B-GGUF" and r["verified"] == "size"
    assert [m["repo"] for m in r["matches"]] == ["unsloth/Qwen3-8B-GGUF", "other/Qwen3-8B-GGUF"]
    assert hub.searches == ["Qwen3-8B"]  # stops at the first query with a size match


def test_hash_breaks_ties(env, local, hub):
    hub.repos = {"mirror/Qwen3-8B-GGUF": [entry(f"sub/{NAME}", 1000, "0" * 64)],
                 "unsloth/Qwen3-8B-GGUF": [entry(NAME, 1000, local.sha)]}
    seen = []
    r = hf.find_repo(env.models_dir, NAME, progress=lambda phase, d, t, x="": seen.append(phase))
    assert r["best"] == "unsloth/Qwen3-8B-GGUF" and r["verified"] == "sha256"
    assert r["matches"][0]["hash_match"] is True and r["matches"][1]["hash_match"] is False
    assert "hashing" in seen
    cache = json.loads((env.state_dir / "hash-cache.json").read_text())
    assert cache[str(local.path)]["sha256"] == local.sha


def test_identical_mirrors_stay_undecided(env, local, hub):
    hub.repos = {"a/Qwen3-8B-GGUF": [entry(NAME, 1000, local.sha)], "b/Qwen3-8B-GGUF": [entry(NAME, 1000, local.sha)]}
    r = hf.find_repo(env.models_dir, NAME)
    assert r["best"] is None and all(m["hash_match"] for m in r["matches"])


def test_fallback_query_from_header_base_model(env, local, hub):
    hub.repos = {"someone/Qwen3-8B-Thinking-GGUF": [entry(NAME, 1000)]}
    r = hf.find_repo(env.models_dir, NAME, base_model="Qwen/Qwen3-8B")
    assert hub.searches == ["Qwen3-8B"]  # matched by the first query
    hub.repos = {"x/Base-Model-GGUF": [entry("renamed.gguf", 1000)]}
    (env.models_dir / "renamed.gguf").write_bytes(b"y" * 1000)
    hub.searches.clear()
    r = hf.find_repo(env.models_dir, "renamed.gguf", base_model="org/Base-Model")
    assert hub.searches == ["renamed", "Base-Model"] and r["best"] == "x/Base-Model-GGUF"


def test_no_match_and_missing_file(env, local, hub):
    hub.repos = {"x/Qwen3-8B-GGUF": [entry("other.gguf", 1000)]}
    r = hf.find_repo(env.models_dir, NAME)
    assert r["matches"] == [] and r["best"] is None
    assert r["queries"] == ["Qwen3-8B", "Qwen3"] and hub.searches == ["Qwen3-8B", "Qwen3"]
    with pytest.raises(C.Error, match="not found"):
        hf.find_repo(env.models_dir, "nope.gguf")


def test_header_base_model_sets_family(env):
    write_gguf(env.models_dir / "b.gguf", {"general.architecture": "qwen3", "general.basename": "Qwen3-Uploader",
                                           "general.base_model.0.repo_url": "https://huggingface.co/Qwen/Qwen3-8B"}, [])
    info = G.infos(env.models_dir, ["b.gguf"])["b.gguf"]
    assert info["base_model"] == "Qwen/Qwen3-8B" and info["family"] == "Qwen3" and info["family_source"] == "gguf"
    write_gguf(env.models_dir / "c.gguf", {"general.source.huggingface.repository": "google/gemma-3-4b-it"}, [])
    assert G.infos(env.models_dir, ["c.gguf"])["c.gguf"]["family"] == "gemma-3"


def test_set_hf_repo(env):
    cfg = C.load()
    assert C.set_hf_repo(cfg, "b", "org/b-GGUF") == env.models_d / "b.yaml"  # discovered -> new file
    assert yaml.safe_load((env.models_d / "b.yaml").read_text()) == {"label": "b", "file": "b.gguf", "hf_repo": "org/b-GGUF"}
    (env.models_d / "custom-name.yaml").write_text("label: z\nfile: big-00001-of-00002.gguf\nctx_size: 8\n")
    cfg = C.load()
    assert C.set_hf_repo(cfg, "z", "org/z") == env.models_d / "custom-name.yaml"  # edits in place, no duplicate
    assert yaml.safe_load((env.models_d / "custom-name.yaml").read_text())["hf_repo"] == "org/z"
    assert C.load().models["z"].ctx_size == 8
    with pytest.raises(C.Error, match="by hand"):
        C.set_hf_repo(cfg, "a", "org/a")


def test_cli_find_repo(env, local, hub, capsys):
    hub.repos = {"unsloth/Qwen3-8B-GGUF": [entry(NAME, 1000)], "other/Qwen3-8B-GGUF": [entry(NAME, 5)]}
    label = C._label_from_file(NAME)
    assert main(["find-repo", label]) == 0
    out = capsys.readouterr().out
    assert "* unsloth/Qwen3-8B-GGUF  (size ok" in out and "other/Qwen3-8B-GGUF  (size differs" in out
    assert "not written" in out and not (env.models_d / f"{label}.yaml").exists()
    assert main(["find-repo", label, "--yes"]) == 0
    assert yaml.safe_load((env.models_d / f"{label}.yaml").read_text())["hf_repo"] == "unsloth/Qwen3-8B-GGUF"
    assert main(["find-repo"]) == 1


def test_cli_find_repo_all(env, local, hub, capsys):
    hub.repos = {"unsloth/Qwen3-8B-GGUF": [entry(NAME, 1000)]}
    assert main(["find-repo", "--all"]) == 0
    out = capsys.readouterr().out
    assert "== b (b.gguf)" in out and "no repo has a file with this name" in out
    label = C._label_from_file(NAME)
    assert C.load().models[label].hf_repo == "unsloth/Qwen3-8B-GGUF"
    assert C.load().models["b"].hf_repo == ""  # no match: nothing written
    assert "== a " not in out  # config.yaml models are skipped


def test_web_find_and_use(env, local, hub):
    from llama_server_helper.web import create_app
    hub.repos = {"unsloth/Qwen3-8B-GGUF": [entry(NAME, 1000)]}
    client = create_app().test_client()
    label = C._label_from_file(NAME)
    assert 'data-action="find-repo"' not in client.get("/").get_data(as_text=True)  # on the edit page only
    assert 'data-action="find-repo"' in client.get(f"/edit/{label}").get_data(as_text=True)
    job = client.post(f"/api/find-repo/{label}", json={}).get_json()["job"]
    deadline = time.time() + 5
    while time.time() < deadline and client.get(f"/api/jobs/{job}").get_json()["state"] == "running":
        time.sleep(0.05)
    j = client.get(f"/api/jobs/{job}").get_json()
    assert j["state"] == "done" and j["result"]["best"] == "unsloth/Qwen3-8B-GGUF"
    assert client.post(f"/api/models/{label}/hf-repo", json={"repo": "bad repo"}).status_code == 400
    assert client.post(f"/api/models/{label}/hf-repo", json={"repo": "https://huggingface.co/unsloth/Qwen3-8B-GGUF"}).status_code == 200
    assert C.load().models[label].hf_repo == "unsloth/Qwen3-8B-GGUF"
    assert 'data-action="find-repo"' not in client.get(f"/edit/{label}").get_data(as_text=True)  # repo known
    assert client.post("/api/find-repo/nope", json={}).status_code == 404


def test_concurrent_hashes_keep_every_cache_entry(env):
    import threading
    paths = []
    for i in range(4):
        p = env.models_dir / f"h{i}.gguf"
        p.write_bytes(bytes([i]) * (3 << 20))
        paths.append(p)
    threads = [threading.Thread(target=hf.file_sha256, args=(p,)) for p in paths]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    cache = json.loads((env.state_dir / "hash-cache.json").read_text())
    assert sorted(cache) == sorted(str(p) for p in paths)
    assert all(cache[str(p)]["sha256"] == hashlib.sha256(p.read_bytes()).hexdigest() for p in paths)


def test_same_file_is_hashed_once(env):
    import threading
    p = env.models_dir / "same.gguf"
    p.write_bytes(b"s" * (24 << 20))
    hashed_by = set()
    results = []

    def run(i):
        results.append(hf.file_sha256(p, progress=lambda *a, i=i: hashed_by.add(i)))

    threads = [threading.Thread(target=run, args=(i,)) for i in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(hashed_by) == 1 and len(set(results)) == 1


def test_web_find_jobs_rejoin_resume_and_dismiss(env, local, monkeypatch):
    import threading
    from llama_server_helper.web import JOBS, create_app
    JOBS.clear()
    release = threading.Event()
    calls = []

    def slow_find(models_dir, file, base_model=None, progress=None, limit=20):
        calls.append(file)
        progress("hashing", 1, 2, file)
        release.wait(5)
        return {"file": file, "size": 1000, "queries": [], "matches": [], "best": None, "verified": None}

    monkeypatch.setattr(hf, "find_repo", slow_find)
    client = create_app().test_client()
    label = C._label_from_file(NAME)
    first = client.post(f"/api/find-repo/{label}", json={}).get_json()["job"]
    again = client.post(f"/api/find-repo/{label}", json={}).get_json()["job"]  # e.g. clicked after a reload
    assert again == first
    other = client.post("/api/find-repo/b", json={}).get_json()["job"]
    jobs = {j["label"]: j for j in client.get("/api/find-jobs").get_json()["jobs"]}
    assert jobs[label]["id"] == first and jobs[label]["state"] == "running" and jobs["b"]["id"] == other
    release.set()
    deadline = time.time() + 5
    while time.time() < deadline and any(j["state"] == "running" for j in client.get("/api/find-jobs").get_json()["jobs"]):
        time.sleep(0.05)
    assert sorted(calls) == sorted([NAME, "b.gguf"])  # one search per model, not two
    # finished results stay available to a reloaded page until closed
    assert {j["state"] for j in client.get("/api/find-jobs").get_json()["jobs"]} == {"done"}
    assert client.post(f"/api/jobs/{other}/dismiss", json={}).status_code == 200
    assert [j["label"] for j in client.get("/api/find-jobs").get_json()["jobs"]] == [label]
    # choosing a repo dismisses that model's search too
    client.post(f"/api/models/{label}/hf-repo", json={"repo": "org/x"})
    assert client.get("/api/find-jobs").get_json()["jobs"] == []
    # a new search after a finished one replaces it
    new = client.post("/api/find-repo/b", json={}).get_json()["job"]
    assert new != other
    assert client.post("/api/jobs/nope/dismiss", json={}).status_code == 404
