import textwrap

import pytest
import yaml

from llama_server_helper import config as C
from llama_server_helper.cli import main
from llama_server_helper.migrate import migrate, parse_params

V1_PARAMS = ("--jinja -fit on --ctx-size 150000 -n 8192 --temp 0.7 --top-p 0.8 --top-k 20 --presence-penalty 1.5 "
             "--min-p 0.00 --reasoning on --parallel 1 --cache-type-k q8_0 --cache-type-v q8_0 --cache-ram 4096")


def test_parse_params_dist_string():
    assert parse_params(V1_PARAMS) == {
        "jinja": True, "fit": "on", "ctx_size": 150000, "n_predict": 8192, "temperature": 0.7, "top_p": 0.8,
        "top_k": 20, "presence_penalty": 1.5, "min_p": 0.0, "reasoning": "on", "parallel": 1,
        "cache_type_k": "q8_0", "cache_type_v": "q8_0", "cache_ram": 4096}


def test_parse_params_unknown_and_bare_flags():
    assert parse_params("-fa --foo 1 -ngl 99 --bar -c 4096 --mmproj 'a b.gguf' --flash-attn") == {
        "flash_attn": "on", "n_gpu_layers": 99, "ctx_size": 4096, "mmproj": "a b.gguf",
        "extra_args": ["--foo", "1", "--bar"]}
    assert parse_params("") == {}


@pytest.fixture
def v1(env):
    env.config_path.write_text(textwrap.dedent(f"""\
        defaults:
          runner: podman
          model_dir: /models
          port: 8001
          container_name: llamacpp
          image: ghcr.io/ggml-org/llama.cpp:server-cuda13
          host_model_path: {env.models_dir}
          llama_server_path: ""
        models:
          - label: qwen
            model: a.gguf
            description: "Qwen"
            hf_repo: Qwen/Q
            params: "{V1_PARAMS}"
          - label: plain
            model: b.gguf
          - label: gone
            model: deleted.gguf
        """))
    return env


def test_migrate_dry_run_and_write(v1, capsys):
    with pytest.raises(C.Error, match="llama-helper migrate"):
        C.load()
    assert main(["migrate"]) == 0
    out = capsys.readouterr().out
    assert "# models.d/qwen.yaml" in out and "ctx_size: 150000" in out and "runner: podman" in out
    assert "# models.d/gone.yaml" not in out and "#   gone: deleted.gguf" in out
    assert v1.config_path.read_text().startswith("defaults:")  # untouched

    assert main(["migrate", "--write"]) == 0
    assert (v1.config_dir / "config.yaml.bak").is_file()
    new = yaml.safe_load(v1.config_path.read_text())
    assert new["runner"] == "podman" and new["models_dir"] == str(v1.models_dir)
    assert new["container_models_dir"] == "/models" and new["llama_server"] == "llama-server"
    assert "host_model_path" not in new and new["models"] == []
    q = yaml.safe_load((v1.models_d / "qwen.yaml").read_text())
    assert q["label"] == "qwen" and q["file"] == "a.gguf" and q["hf_repo"] == "Qwen/Q" and q["ctx_size"] == 150000
    assert yaml.safe_load((v1.models_d / "plain.yaml").read_text()) == {"label": "plain", "file": "b.gguf"}
    assert not (v1.models_d / "gone.yaml").exists()
    assert "skipped (gguf not found): gone" in capsys.readouterr().out
    cfg = C.load()
    assert "gone" not in cfg.models
    assert cfg.models["qwen"].reasoning == "on" and cfg.models["qwen"].source == "models.d/qwen.yaml"
    assert main(["migrate"]) == 0  # already v2: nothing to re-parse
    assert "up to date" in capsys.readouterr().out


def test_migrate_refuses_to_clobber_models_d(v1):
    v1.models_d.mkdir()
    (v1.models_d / "qwen.yaml").write_text("file: a.gguf\n")
    with pytest.raises(C.Error, match="different content; use --force"):
        migrate(v1.config_path, write=True)
    assert v1.config_path.read_text().startswith("defaults:")
    migrate(v1.config_path, write=True, force=True)
    assert C.load().models["qwen"].ctx_size == 150000


def test_migrate_resumes_after_restored_backup(v1):
    """models.d already written by an earlier run, config.yaml put back by hand: re-run just works."""
    migrate(v1.config_path, write=True)
    (v1.config_dir / "config.yaml.bak").replace(v1.config_path)
    with pytest.raises(C.Error, match="old format"):
        C.load()
    migrate(v1.config_path, write=True)
    assert C.load().models["qwen"].ctx_size == 150000


def test_migrate_invalid_result_writes_nothing(v1):
    text = v1.config_path.read_text().replace("runner: podman", "runner: podman\n  bogus_key: 1")
    v1.config_path.write_text(text)
    with pytest.raises(C.Error, match="nothing written.*unknown setting 'bogus_key'"):
        migrate(v1.config_path, write=True)
    assert v1.config_path.read_text().startswith("defaults:") and not v1.models_d.exists()
    assert not (v1.config_dir / "config.yaml.bak").exists()


def test_migrate_all_keeps_missing(v1):
    out = migrate(v1.config_path, include_missing=True)
    assert "# models.d/gone.yaml" in out and "skipped" not in out
    migrate(v1.config_path, write=True, include_missing=True)
    assert (v1.models_d / "gone.yaml").is_file() and C.load().models["gone"].exists is False


def test_parse_new_fields():
    assert parse_params("-ctxcp 3") == {"ctx_checkpoints": 3}
    assert parse_params("-kvu --ctx-checkpoints 8 --cache-reuse 256 --no-mmap --mlock -mg 1 -ts 1,1 -sm row -s 42") == {
        "kv_unified": True, "ctx_checkpoints": 8, "cache_reuse": 256, "no_mmap": True, "mlock": True,
        "main_gpu": 1, "tensor_split": "1,1", "split_mode": "row", "seed": 42}


def test_normalize_reparses_extra_args(env, capsys):
    env.models_d.mkdir()
    (env.models_d / "x.yaml").write_text("file: b.gguf\nctx_size: 8\nextra_args:\n- -kvu\n- --ctx-checkpoints\n- '8'\n- --foo\n")
    (env.models_d / "y.yaml").write_text("file: b.gguf\n")
    assert main(["migrate"]) == 0
    out = capsys.readouterr().out
    assert "# models.d/x.yaml" in out and "kv_unified: true" in out and "y.yaml" not in out
    assert (env.models_d / "x.yaml").read_text().startswith("file: b.gguf\nctx_size: 8\nextra_args")
    assert main(["migrate", "--write"]) == 0
    assert yaml.safe_load((env.models_d / "x.yaml").read_text()) == {
        "file": "b.gguf", "ctx_size": 8, "extra_args": ["--foo"], "kv_unified": True, "ctx_checkpoints": 8}
    assert main(["migrate"]) == 0 and "up to date" in capsys.readouterr().out


def test_parse_lora():
    assert parse_params("--lora a.gguf") == {"lora": "a.gguf"}
    assert parse_params("--lora-scaled a.gguf:0.5") == {"extra_args": ["--lora-scaled", "a.gguf:0.5"]}
