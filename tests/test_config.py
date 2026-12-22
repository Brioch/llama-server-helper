import dataclasses
import os

import pytest
import yaml

from llama_server_helper import config as C


def test_fields_match_dataclass():
    names = {f.name for f in dataclasses.fields(C.Model)}
    assert set(C.FIELDS) <= names
    assert set(C.META_FIELDS) <= names


def test_load_merges_defaults(env):
    cfg = C.load()
    a = cfg.models["a"]
    assert a.ctx_size == 4096 and a.temperature == 0.5
    assert a.source == "config.yaml" and a.exists


def test_models_d_entry_and_override(env):
    env.models_d.mkdir()
    (env.models_d / "x.yaml").write_text("file: b.gguf\nctx_size: 8\nextra_args: '--foo \"x y\"'\n")
    cfg = C.load()
    x = cfg.models["x"]
    assert x.ctx_size == 8 and x.extra_args == ["--foo", "x y"] and x.source == "models.d/x.yaml"
    assert "b" not in cfg.models  # b.gguf is now referenced


def test_duplicate_label_errors(env):
    env.models_d.mkdir()
    (env.models_d / "a.yaml").write_text("file: b.gguf\n")
    with pytest.raises(C.Error, match="defined twice.*config.yaml.*models.d/a.yaml"):
        C.load()


def test_discovery(env):
    cfg = C.load()
    assert "b" in cfg.models and cfg.models["b"].source == "discovered"
    assert cfg.models["b"].ctx_size == 4096
    assert cfg.models["big"].file == "big-00001-of-00002.gguf"
    assert not any(m.file.startswith("mmproj") for m in cfg.models.values())
    assert sum(1 for m in cfg.models.values() if m.file == "a.gguf") == 1


def test_two_labels_one_file(env):
    env.models_d.mkdir()
    (env.models_d / "a2.yaml").write_text("file: a.gguf\n")
    cfg = C.load()
    assert cfg.models["a"].file == cfg.models["a2"].file == "a.gguf"


def test_missing_file_flagged(env):
    env.models_d.mkdir()
    (env.models_d / "gone.yaml").write_text("file: gone.gguf\n")
    assert C.load().models["gone"].exists is False


def test_model_args():
    m = C.Model(label="m", file="f.gguf", ctx_size=10, jinja=True, flash_attn="auto",
                mmproj="mm.gguf", temperature=0.7, extra_args=["--foo", "x y"])
    args = C.model_args(m, lambda p: f"/models/{p}")
    assert args == ["--ctx-size", "10", "--temp", "0.7", "--flash-attn", "auto", "--jinja",
                    "--mmproj", "/models/mm.gguf", "--foo", "x y"]
    assert C.model_args(C.Model(label="m", file="f", jinja=False), str) == []
    # reasoning_effort and the speculative-decoding fields; the draft model is a models_dir path like mmproj
    m = C.Model(label="m", file="f.gguf", reasoning_effort="high", spec_type="draft-dflash",
                spec_draft_model="dflash/d.gguf", spec_draft_n_max=3)
    assert C.model_args(m, lambda p: f"/models/{p}") == [
        "--reasoning-effort", "high", "--spec-type", "draft-dflash",
        "--spec-draft-model", "/models/dflash/d.gguf", "--spec-draft-n-max", "3"]
    assert C.model_args(C.Model(label="m", file="f", image_min_tokens=1024, image_max_tokens=4096), str) == [
        "--image-min-tokens", "1024", "--image-max-tokens", "4096"]
    # bare bool flag, only when true (unset/false leaves llama-server's default)
    assert C.model_args(C.Model(label="m", file="f", ui_mcp_proxy=True), str) == ["--ui-mcp-proxy"]
    assert C.model_args(C.Model(label="m", file="f", ui_mcp_proxy=False), str) == []
    assert C.model_args(C.Model(label="m", file="f", ui_mcp_proxy_allow_private_urls=True), str) == [
        "--ui-mcp-proxy-allow-private-urls"]
    assert C.model_args(C.Model(label="m", file="f", ui_mcp_proxy_allow_private_urls=False), str) == []
    assert C.model_args(C.Model(label="m", file="f"), str) == []
    assert C.coerce({"ui_mcp_proxy_allow_private_urls": "yes"}, "t") == {"ui_mcp_proxy_allow_private_urls": True}
    # --mcp-servers-config takes a models_dir-relative path, mapped like mmproj
    assert C.model_args(C.Model(label="m", file="f", mcp_servers_config="mcp.json"),
                        lambda p: f"/models/{p}") == ["--mcp-servers-config", "/models/mcp.json"]
    assert C.coerce({"mcp_servers_config": "mcp.json"}, "t") == {"mcp_servers_config": "mcp.json"}


def test_reasoning_effort_and_spec_coerce():
    e = C.coerce({"reasoning_effort": "HIGH", "spec_type": "draft-dflash", "spec_draft_n_max": "3",
                  "spec_draft_model": "dflash/d.gguf"}, "t")
    assert e == {"reasoning_effort": "high", "spec_type": "draft-dflash",
                 "spec_draft_n_max": 3, "spec_draft_model": "dflash/d.gguf"}
    assert C.coerce({"reasoning_effort": ""}, "t") == {}
    with pytest.raises(C.Error, match="reasoning_effort must be one of"):
        C.coerce({"reasoning_effort": "huge"}, "t")
    # spec_type: one type in the form/CLI, but YAML may hold a comma-separated list
    assert C.coerce({"spec_type": "Draft-DFlash, ngram-simple"}, "t") == {"spec_type": "draft-dflash,ngram-simple"}
    assert C.coerce({"spec_type": ["draft-mtp", "ngram-mod"]}, "t") == {"spec_type": "draft-mtp,ngram-mod"}
    with pytest.raises(C.Error, match="spec_type must be one of"):
        C.coerce({"spec_type": "draft-unknown"}, "t")


def test_coerce_types_and_yaml_on():
    e = C.coerce({"fit": True, "reasoning": "off", "ctx_size": "4096", "jinja": "yes", "extra_args": "-a b"}, "t")
    assert e == {"fit": "on", "reasoning": "off", "ctx_size": 4096, "jinja": True, "extra_args": ["-a", "b"]}
    with pytest.raises(C.Error, match="ctx_size must be int"):
        C.coerce({"ctx_size": "lots"}, "t")
    with pytest.raises(C.Error, match="unknown key 'ctx-size' \\(did you mean ctx_size\\?\\)"):
        C.coerce({"ctx-size": 1}, "t")
    assert C.coerce({"ctx_size": ""}, "t") == {}


def test_missing_config_message(env):
    env.config_path.unlink()
    with pytest.raises(C.Error, match="llama-helper init"):
        C.load()


def test_v1_format_detected(env):
    env.config_path.write_text("defaults:\n  runner: native\nmodels: []\n")
    with pytest.raises(C.Error, match="old format"):
        C.load()


def test_bad_settings(env):
    env.config_path.write_text(f"models_dir: {env.models_dir}\nrunner: podmam\n")
    with pytest.raises(C.Error, match="unknown runner 'podmam'"):
        C.load()
    env.config_path.write_text(f"models_dir: {env.models_dir}\nhost_model_path: x\n")
    with pytest.raises(C.Error, match="unknown setting 'host_model_path'"):
        C.load()


def test_relative_models_dir(env):
    (env.config_dir / "m").mkdir()
    env.config_path.write_text("models_dir: m\n")
    assert C.load().settings.models_dir == (env.config_dir / "m").resolve()


def test_write_model(env):
    cfg = C.load()
    before = env.config_path.read_bytes()
    p = C.write_model(cfg, {"label": "x", "file": "b.gguf", "ctx_size": "8", "description": ""})
    assert p == env.models_d / "x.yaml"
    assert yaml.safe_load(p.read_text()) == {"label": "x", "file": "b.gguf", "ctx_size": 8}
    assert env.config_path.read_bytes() == before
    with pytest.raises(C.Error, match="--force"):
        C.write_model(cfg, {"label": "x", "file": "b.gguf"})
    C.write_model(cfg, {"label": "x", "file": "b.gguf", "ctx_size": 9}, force=True)
    assert C.load().models["x"].ctx_size == 9
    with pytest.raises(C.Error, match="edit that file"):
        C.write_model(cfg, {"label": "a", "file": "a.gguf"})
    with pytest.raises(C.Error, match="invalid label"):
        C.write_model(cfg, {"label": "../x", "file": "a.gguf"})


def test_remove_model(env):
    cfg = C.load()
    C.write_model(cfg, {"label": "x", "file": "b.gguf"})
    cfg = C.load()
    assert C.remove_model(cfg, "x") == [env.models_d / "x.yaml"]
    assert not (env.models_d / "x.yaml").exists() and (env.models_dir / "b.gguf").exists()
    with pytest.raises(C.Error, match="remove it by hand"):
        C.remove_model(cfg, "a")
    with pytest.raises(C.Error, match="unknown model"):
        C.remove_model(cfg, "nope")
    with pytest.raises(C.Error, match="use --purge"):
        C.remove_model(C.load(), "b")


def test_remove_model_purge(env):
    cfg = C.load()
    C.write_model(cfg, {"label": "x", "file": "b.gguf"})
    C.write_model(cfg, {"label": "x2", "file": "b.gguf"})
    cfg = C.load()
    with pytest.raises(C.Error, match="also used by x2; nothing removed"):
        C.remove_model(cfg, "x", purge=True)
    assert (env.models_d / "x.yaml").exists()
    C.remove_model(cfg, "x2")
    removed = C.remove_model(C.load(), "x", purge=True)
    assert removed == [env.models_d / "x.yaml", env.models_dir / "b.gguf"]
    assert not (env.models_dir / "b.gguf").exists()
    # discovered sharded model: every shard goes
    removed = C.remove_model(C.load(), "big", purge=True)
    assert [p.name for p in removed] == ["big-00001-of-00002.gguf", "big-00002-of-00002.gguf"]
    assert "big" not in C.load().models
    # purging an entry whose file is already gone just removes the entry
    (env.models_d / "gone.yaml").write_text("file: gone.gguf\n")
    assert C.remove_model(C.load(), "gone", purge=True) == [env.models_d / "gone.yaml"]


def test_init_config(env):
    env.config_path.unlink()
    C.init_config(env.config_path, str(env.models_dir), "podman")
    cfg = C.load()
    assert cfg.settings.runner == "podman" and cfg.models["a"].jinja is True
    with pytest.raises(C.Error, match="already exists"):
        C.init_config(env.config_path, str(env.models_dir))


def test_model_defaults_file_overlay(env):
    (env.config_dir / "model_defaults.yaml").write_text("ctx_size: 8\nthreads: 2\n")
    cfg = C.load()
    assert cfg.model_defaults == {"ctx_size": 8, "threads": 2}
    assert cfg.defaults_from_config == {"ctx_size": 4096} and cfg.defaults_from_file == {"ctx_size": 8, "threads": 2}
    assert cfg.models["b"].ctx_size == 8 and cfg.models["a"].threads == 2
    assert C.write_defaults(cfg, {"ctx_size": "", "jinja": "true"}) == cfg.defaults_path
    assert C.load().model_defaults == {"ctx_size": 4096, "jinja": True}
    assert C.write_defaults(cfg, {}) is None and not cfg.defaults_path.exists()
    with pytest.raises(C.Error, match="unknown key 'port'"):
        C.write_defaults(cfg, {"port": 1})


def test_tags(env):
    assert C.coerce({"tags": "Coding, vision,,coding"}, "t") == {"tags": ["coding", "vision"]}
    assert C.coerce({"tags": ["A", " b "]}, "t") == {"tags": ["a", "b"]}
    assert C.coerce({"tags": ""}, "t") == {}
    with pytest.raises(C.Error, match="tags must be a list"):
        C.coerce({"tags": 3}, "t")
    with pytest.raises(C.Error, match="unknown key 'tags'"):
        C.coerce({"tags": "x"}, "t", allow_meta=False)
    cfg = C.load()
    C.write_model(cfg, {"label": "x", "file": "b.gguf", "tags": "chat"})
    assert C.load().models["x"].tags == ["chat"] and C.load().models["x"].to_dict()["tags"] == ["chat"]
    assert "tags" not in C.load().models["a"].to_dict()


def test_favorites(env):
    cfg = C.load()
    assert cfg.favorites == [] and not cfg.models["a"].favorite
    assert C.set_favorite(cfg, "b", True) is True
    C.set_favorite(cfg, "a", True)
    C.set_favorite(cfg, "a", True)  # idempotent
    cfg = C.load()
    assert cfg.favorites == ["b", "a"] and cfg.models["a"].favorite and cfg.models["b"].favorite
    assert not cfg.models["big"].favorite and "favorite" not in cfg.models["a"].to_dict()
    with pytest.raises(C.Error, match="unknown model"):
        C.set_favorite(cfg, "nope", True)
    # a starred label whose model is gone is kept (it comes back if the model is re-added)
    (env.config_dir / "favorites.yaml").write_text("- gone\n- b\n")
    cfg = C.load()
    assert cfg.favorites == ["gone", "b"] and "gone" not in cfg.models
    C.set_favorite(cfg, "gone", False)  # unstarring an unknown label is allowed
    C.set_favorite(cfg, "b", False)
    assert not (env.config_dir / "favorites.yaml").exists()
    (env.config_dir / "favorites.yaml").write_text("a: 1\n")
    with pytest.raises(C.Error, match="expected a list"):
        C.load()


def test_parse_repo_id():
    for s in ("org/m", " org/m ", "https://huggingface.co/org/m", "https://huggingface.co/org/m/",
              "https://huggingface.co/org/m/tree/main", "https://hf.co/org/m/blob/main/x.gguf",
              "https://www.huggingface.co/org/m?library=gguf"):
        assert C.parse_repo_id(s) == "org/m"
    for s in ("https://huggingface.co/org", "not a repo", "org/m/x"):
        with pytest.raises(C.Error):
            C.parse_repo_id(s)


def test_set_review(env):
    cfg = C.load()
    assert C.set_review(cfg, "b", {"rating": 4, "comment": "fast"}) == env.models_d / "b.yaml"  # discovered -> new file
    assert yaml.safe_load((env.models_d / "b.yaml").read_text()) == {"label": "b", "file": "b.gguf", "rating": 4, "comment": "fast"}
    cfg = C.load()
    C.set_review(cfg, "b", {"rating": None})  # clears the rating, keeps the comment
    m = C.load().models["b"]
    assert m.rating is None and m.comment == "fast"
    for bad in (0, 6, "x", True):
        with pytest.raises(C.Error, match="rating must be an integer from 1 to 5"):
            C.set_review(cfg, "b", {"rating": bad})
    with pytest.raises(C.Error, match="by hand"):
        C.set_review(cfg, "a", {"rating": 3})
    with pytest.raises(C.Error, match="rating"):
        C.set_review(cfg, "b", {"ctx_size": 3})


def test_env_file(env, monkeypatch):
    for key in ("LSH_A", "LSH_B", "LSH_C"):
        monkeypatch.setenv(key, "")  # so monkeypatch removes what load() sets
        monkeypatch.delenv(key)
    monkeypatch.setenv("LSH_SET", "from-env")
    (env.config_dir / ".env").write_text(
        '# secrets\n\nLSH_A=plain\nexport LSH_B="quoted value"\nLSH_C=\'x=y\'\nLSH_SET=from-file\n')
    C.load()
    assert (os.environ["LSH_A"], os.environ["LSH_B"], os.environ["LSH_C"]) == ("plain", "quoted value", "x=y")
    assert os.environ["LSH_SET"] == "from-env"
    (env.config_dir / ".env").write_text("not a pair\n")
    with pytest.raises(C.Error, match=r"\.env:1: expected KEY=value"):
        C.load()
