import json
from types import SimpleNamespace

import pytest

from gguf_builder import qwen_like
from llama_server_helper import config as C
from llama_server_helper import gguf as G
from llama_server_helper import hf
from llama_server_helper import meta as M
from llama_server_helper.cli import main


class _Card:
    def __init__(self, d):
        self.d = d

    def to_dict(self):
        return self.d


def fake_info(base_model=None, task=None, relation=None, tags=(), license=None):
    card = {"base_model": base_model, "license": license}
    if relation:
        card["base_model_relation"] = relation
    return SimpleNamespace(card_data=_Card(card), pipeline_tag=task, tags=list(tags))


REPOS = {
    "unsloth/gemma-3-12b-it-GGUF": fake_info(
        "google/gemma-3-12b-it", "image-text-to-text", "quantized", license="gemma",
        tags=["gguf", "gemma3", "conversational", "license:gemma", "base_model:google/gemma-3-12b-it", "region:us"]),
    "google/gemma-3-12b-it": fake_info(task="image-text-to-text"),
    # GGUF of a fine-tune: card -> fine-tune -> original model (the ReadyArt/Dark-Scarlett case)
    "ReadyArt/Dark-Scarlett-27B-v2.0-GGUF": fake_info(["ReadyArt/Dark-Scarlett-27B-v2.0"], None, "quantized"),
    "ReadyArt/Dark-Scarlett-27B-v2.0": fake_info(["Qwen/Qwen3.8-27B"], None, "finetune"),
    "Qwen/Qwen3.8-27B": fake_info(task="image-text-to-text"),
    # relation only in HF's derived tags, and an ancestor we cannot read
    "x/Merge-GGUF": fake_info("x/Merge-7B", tags=["base_model:quantized:x/Merge-7B"]),
    "x/Merge-7B": fake_info("gated/Base-7B", tags=["base_model:merge:gated/Base-7B"]),
    # official instruct model declared as a fine-tune of the vendor's base model
    "bartowski/Qwen_Qwen3-8B-GGUF": fake_info("Qwen/Qwen3-8B", relation="quantized"),
    "Qwen/Qwen3-8B": fake_info("Qwen/Qwen3-8B-Base", "text-generation", "finetune"),
    "Qwen/Qwen3-8B-Base": fake_info(),
    # a cycle
    "loop/A": fake_info("loop/B"),
    "loop/B": fake_info("loop/A"),
}


@pytest.fixture
def api(monkeypatch):
    calls = []

    def model_info(self, repo_id):
        calls.append(repo_id)
        if repo_id not in REPOS:
            raise RuntimeError("404 Not Found")
        return REPOS[repo_id]

    monkeypatch.setattr(hf.HfApi, "model_info", model_info)
    return calls


def test_family_from_name():
    assert G.family_from_name("google/gemma-3-12b-it") == "gemma-3"
    assert G.family_from_name("Qwen/Qwen3.6-27B") == "Qwen3.6"
    assert G.family_from_name("unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF") == "Qwen3"
    assert G.family_from_name("mistralai/Mistral-Small-3.2-24B-Instruct-2506") == "Mistral-Small-3.2"
    assert G.family_from_name("org/NoSizeModel-GGUF") == "NoSizeModel"


def test_repo_meta(api):
    m = hf.repo_meta("unsloth/gemma-3-12b-it-GGUF")
    assert m == {"base_model": "google/gemma-3-12b-it", "variant": None,
                 "lineage": [{"repo": "google/gemma-3-12b-it", "relation": "quantized"}],
                 "family": "gemma-3", "pipeline_tag": "image-text-to-text",
                 "tags": ["conversational", "gemma3"], "license": "gemma"}
    with pytest.raises(C.Error, match="cannot fetch org/broken: 404"):
        hf.repo_meta("org/broken")


def test_repo_meta_follows_finetune_to_root(api):
    m = hf.repo_meta("ReadyArt/Dark-Scarlett-27B-v2.0-GGUF")
    assert m["family"] == "Qwen3.8" and m["base_model"] == "Qwen/Qwen3.8-27B"
    assert m["variant"] == "ReadyArt/Dark-Scarlett-27B-v2.0"
    assert m["lineage"] == [{"repo": "ReadyArt/Dark-Scarlett-27B-v2.0", "relation": "quantized"},
                            {"repo": "Qwen/Qwen3.8-27B", "relation": "finetune"}]
    assert m["pipeline_tag"] == "image-text-to-text"  # inherited from the root


def test_vendor_instruct_model_is_not_a_variant(api):
    m = hf.repo_meta("bartowski/Qwen_Qwen3-8B-GGUF")
    assert m["family"] == "Qwen3" and m["variant"] is None and m["base_model"] == "Qwen/Qwen3-8B-Base"


def test_repo_meta_tag_relation_gated_ancestor_and_cycle(api):
    m = hf.repo_meta("x/Merge-GGUF")
    assert m["lineage"][-1] == {"repo": "gated/Base-7B", "relation": "merge"}
    assert m["family"] == "Base" and m["variant"] == "x/Merge-7B"
    m = hf.repo_meta("loop/A")
    assert [x["repo"] for x in m["lineage"]] == ["loop/B"] and m["variant"] is None


def test_hf_overrides_family_and_adds_task(env, api):
    qwen_like(env.models_dir / "b.gguf", basename="Gemma3")
    env.models_d.mkdir()
    (env.models_d / "x.yaml").write_text("file: b.gguf\nhf_repo: unsloth/gemma-3-12b-it-GGUF\n")
    cfg = C.load()
    before = M.model_infos(cfg, [cfg.models["x"]])["x"]
    assert before["family"] == "Gemma3" and before["family_source"] == "gguf" and api == []  # no network on render
    assert M.missing_repos(cfg) == ["unsloth/gemma-3-12b-it-GGUF"]
    assert list(M.refresh(cfg)) == ["unsloth/gemma-3-12b-it-GGUF"]
    after = M.model_infos(cfg, [cfg.models["x"]])["x"]
    assert after["family"] == "gemma-3" and after["family_source"] == "hf"
    assert after["task"] == "image-text-to-text" and after["hf_tags"] == ["conversational", "gemma3"]
    assert after["quant"] is None or after["params"] == before["params"]  # header data untouched
    assert M.missing_repos(cfg) == []
    assert M.refresh(cfg) == {} and len(api) == 2  # repo + its base; cached, not refetched
    assert list(M.refresh(cfg, force=True)) == ["unsloth/gemma-3-12b-it-GGUF"] and len(api) == 4


def test_stale_cache_version_is_refetched(env, api):
    env.models_d.mkdir()
    (env.models_d / "x.yaml").write_text("file: b.gguf\nhf_repo: ReadyArt/Dark-Scarlett-27B-v2.0-GGUF\n")
    (env.state_dir).mkdir(parents=True, exist_ok=True)
    (env.state_dir / "hf-cache.json").write_text(json.dumps(
        {"ReadyArt/Dark-Scarlett-27B-v2.0-GGUF": {"family": "Dark-Scarlett", "base_model": "ReadyArt/Dark-Scarlett-27B-v2.0"}}))
    cfg = C.load()
    assert M.missing_repos(cfg) == ["ReadyArt/Dark-Scarlett-27B-v2.0-GGUF"]
    M.refresh(cfg)
    info = M.model_infos(cfg, [cfg.models["x"]])["x"]
    assert info["family"] == "Qwen3.8" and info["variant"] == "ReadyArt/Dark-Scarlett-27B-v2.0"


def test_refresh_records_errors(env, api):
    env.models_d.mkdir()
    (env.models_d / "x.yaml").write_text("file: b.gguf\nhf_repo: org/broken\n")
    cfg = C.load()
    done = M.refresh(cfg)
    assert "404" in done["org/broken"]["error"]
    info = M.model_infos(cfg, [cfg.models["x"]])["x"]
    assert info["family_source"] != "hf"
    assert M.missing_repos(cfg) == ["org/broken"]
    assert list(M.refresh(cfg)) == ["org/broken"]  # errors are retried without --force


def test_pull_fetches_metadata(env, api, monkeypatch):
    import shutil

    def fake_download(repo_id, filename, local_dir, **kw):
        shutil.copy(env.models_dir / "a.gguf", f"{local_dir}/{filename}")
        return f"{local_dir}/{filename}"

    monkeypatch.setattr(hf, "hf_hub_download", fake_download)
    hf.pull(C.load(), "unsloth/gemma-3-12b-it-GGUF", "g.gguf")
    assert api == ["unsloth/gemma-3-12b-it-GGUF", "google/gemma-3-12b-it"]
    assert M.load_hf_cache()["unsloth/gemma-3-12b-it-GGUF"]["family"] == "gemma-3"


def test_cli_refresh(env, api, capsys):
    env.models_d.mkdir()
    (env.models_d / "x.yaml").write_text("file: b.gguf\nhf_repo: unsloth/gemma-3-12b-it-GGUF\n")
    assert main(["refresh"]) == 0
    assert "unsloth/gemma-3-12b-it-GGUF: gemma-3" in capsys.readouterr().out
    assert main(["refresh"]) == 0 and "nothing to refresh" in capsys.readouterr().out
    assert main(["list", "--json"]) == 0
    x = next(m for m in json.loads(capsys.readouterr().out) if m["label"] == "x")
    assert x["info"]["family"] == "gemma-3" and x["info"]["task"] == "image-text-to-text"


def test_web_hf_facets_and_refresh(env, api):
    from llama_server_helper.web import create_app
    env.models_d.mkdir()
    (env.models_d / "x.yaml").write_text("file: b.gguf\nhf_repo: unsloth/gemma-3-12b-it-GGUF\n")
    client = create_app().test_client()
    html = client.get("/").get_data(as_text=True)
    assert "1 Hugging Face repo without metadata yet" in html and 'id="refresh-meta"' in html
    assert client.post("/api/refresh-meta", json={}).get_json() == {"refreshed": 1, "errors": {}}
    html = client.get("/").get_data(as_text=True)
    assert 'data-task="image-text-to-text"' in html and 'data-hftags="conversational gemma3"' in html
    assert 'data-facet="task"' in html and 'data-facet="hftags"' in html
    assert 'class="badge fam-hf"' in html
    assert "from Hugging Face: unsloth/gemma-3-12b-it-GGUF → google/gemma-3-12b-it" in html


def test_web_shows_finetune_variant(env, api):
    from llama_server_helper.web import create_app
    env.models_d.mkdir()
    (env.models_d / "x.yaml").write_text("file: b.gguf\nhf_repo: ReadyArt/Dark-Scarlett-27B-v2.0-GGUF\n")
    M.refresh(C.load())
    html = create_app().test_client().get("/").get_data(as_text=True)
    assert 'data-family="Qwen3.8"' in html and "finetune: Dark-Scarlett-27B-v2.0" in html
    assert 'title="finetune of Qwen/Qwen3.8-27B"' in html and "dark-scarlett" in html  # searchable
    assert "without metadata yet" not in html
