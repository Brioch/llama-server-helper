import json
import os
import signal

import pytest
import yaml

from llama_server_helper import process as P
from llama_server_helper.cli import main


@pytest.fixture(autouse=True)
def cleanup(env):
    yield
    for inst in P.list_instances():
        try:
            os.killpg(inst.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def test_no_config_hint(env, capsys):
    env.config_path.unlink()
    assert main(["list"]) == 1
    assert "llama-helper init" in capsys.readouterr().err


def test_init_and_list(env, capsys):
    env.config_path.unlink()
    assert main(["init", "--models-dir", str(env.models_dir), "--runner", "podman"]) == 0
    assert main(["init", "--models-dir", str(env.models_dir)]) == 1
    assert main(["list"]) == 0
    out = capsys.readouterr().out
    assert "discovered" in out and "big-00001-of-00002.gguf" in out


def test_list_json(env, capsys):
    assert main(["list", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert [m["label"] for m in data] == ["a", "b", "big"]
    assert data[0]["source"] == "config.yaml" and data[0]["state"] is None


def test_add_rm(env, capsys):
    assert main(["add", "b.gguf", "--label", "bee", "--ctx-size", "8192", "--jinja", "--flash-attn", "on",
                 "--temperature", "0.3", "--extra-args", "--cache-ram 4096", "--description", "d"]) == 0
    data = yaml.safe_load((env.models_d / "bee.yaml").read_text())
    assert data == {"label": "bee", "file": "b.gguf", "ctx_size": 8192, "flash_attn": "on", "jinja": True,
                    "temperature": 0.3, "extra_args": ["--cache-ram", "4096"], "description": "d"}
    assert main(["add", "b.gguf", "--label", "bee"]) == 1
    assert "--force" in capsys.readouterr().err
    assert main(["add", "nope.gguf"]) == 0
    assert "warning" in capsys.readouterr().err
    assert main(["rm", "nope"]) == 0 and main(["rm", "a"]) == 1
    assert main(["rm", "bee", "--purge"]) == 0
    assert "b.gguf" in capsys.readouterr().out and not (env.models_dir / "b.gguf").exists()


def test_add_reasoning_effort_and_spec(env):
    assert main(["add", "b.gguf", "--label", "bee", "--reasoning-effort", "high",
                 "--spec-type", "draft-dflash", "--spec-draft-model", "dflash/d.gguf",
                 "--spec-draft-n-max", "3"]) == 0
    data = yaml.safe_load((env.models_d / "bee.yaml").read_text())
    assert data["reasoning_effort"] == "high" and data["spec_type"] == "draft-dflash"
    assert data["spec_draft_model"] == "dflash/d.gguf" and data["spec_draft_n_max"] == 3
    with pytest.raises(SystemExit):  # argparse rejects an unknown effort level
        main(["add", "b.gguf", "--label", "bee2", "--reasoning-effort", "huge"])


def test_add_ui_mcp_proxy_allow_private_urls(env):
    assert main(["add", "b.gguf", "--label", "bee", "--ui-mcp-proxy",
                 "--ui-mcp-proxy-allow-private-urls", "--mcp-servers-config", "mcp.json"]) == 0
    data = yaml.safe_load((env.models_d / "bee.yaml").read_text())
    assert data["ui_mcp_proxy"] is True and data["ui_mcp_proxy_allow_private_urls"] is True
    assert data["mcp_servers_config"] == "mcp.json"
    assert main(["add", "b.gguf", "--label", "bee2", "--no-ui-mcp-proxy",
                 "--no-ui-mcp-proxy-allow-private-urls"]) == 0
    data = yaml.safe_load((env.models_d / "bee2.yaml").read_text())
    assert data["ui_mcp_proxy"] is False and data["ui_mcp_proxy_allow_private_urls"] is False


def test_start_status_stop(env, capsys):
    assert main(["start", "a"]) == 0
    assert " ok" in capsys.readouterr().out
    assert main(["status"]) == 0
    assert "running" in capsys.readouterr().out
    assert main(["list"]) == 0
    assert "running" in capsys.readouterr().out
    assert main(["logs", "a", "-n", "1"]) == 0
    assert "--alias" in capsys.readouterr().out
    assert main(["start", "a"]) == 1
    assert main(["stop"]) == 0
    assert main(["status"]) == 0
    assert "nothing running" in capsys.readouterr().out


def test_start_no_wait_and_stop_label(env, capsys):
    assert main(["start", "a", "--no-wait"]) == 0
    assert main(["stop", "a"]) == 0
    assert main(["stop", "a"]) == 1


def test_config_show_and_runner_override(env, capsys):
    assert main(["--runner", "podman", "config", "show"]) == 0
    out = capsys.readouterr().out
    assert "podman (overridden" in out and '"a"' in out
    assert main(["config", "path"]) == 0
    assert capsys.readouterr().out.strip() == str(env.config_path)


def test_bad_runner_choice(env):
    with pytest.raises(SystemExit):
        main(["--runner", "nope", "list"])


def test_defaults_set_show(env, capsys):
    assert main(["defaults", "set", "--ctx-size", "16", "--jinja"]) == 0
    assert main(["defaults", "set", "--threads", "4", "--unset", "jinja"]) == 0
    assert yaml.safe_load((env.config_dir / "model_defaults.yaml").read_text()) == {"ctx_size": 16, "threads": 4}
    capsys.readouterr()
    assert main(["defaults", "show"]) == 0
    assert json.loads(capsys.readouterr().out)["effective"] == {"ctx_size": 16, "threads": 4}
    assert main(["defaults", "set", "--unset", "ctx_size", "--unset", "threads"]) == 0
    assert not (env.config_dir / "model_defaults.yaml").exists()


def test_list_shows_metadata_and_tags(env, capsys):
    from gguf_builder import qwen_like
    qwen_like(env.models_dir / "b.gguf")
    assert main(["add", "b.gguf", "--label", "bee", "--tags", "chat, Reasoning"]) == 0
    assert yaml.safe_load((env.models_d / "bee.yaml").read_text())["tags"] == ["chat", "reasoning"]
    assert main(["add", "b.gguf", "--label", "hub", "--hf-repo", "https://huggingface.co/org/m"]) == 0
    assert yaml.safe_load((env.models_d / "hub.yaml").read_text())["hf_repo"] == "org/m"
    capsys.readouterr()
    assert main(["list"]) == 0
    line = next(l for l in capsys.readouterr().out.splitlines() if l.strip().startswith("bee"))
    assert "Qwen3.6" in line and "27B" in line and "IQ4_NL" in line
    assert main(["list", "--json"]) == 0
    bee = next(m for m in json.loads(capsys.readouterr().out) if m["label"] == "bee")
    assert bee["info"]["family"] == "Qwen3.6" and bee["tags"] == ["chat", "reasoning"]


def test_start_second_model(env, capsys, monkeypatch):
    from llama_server_helper import process as P2
    monkeypatch.setattr(P2, "gpu_memory", lambda: None)
    env.models_d.mkdir()
    (env.models_d / "y.yaml").write_text(f"file: b.gguf\nport: {env.port + 1}\n")
    assert main(["start", "a"]) == 0
    capsys.readouterr()
    assert main(["start", "y"]) == 1  # not a terminal: refuses and says how to proceed
    err = capsys.readouterr().err
    assert "'a' (port" in err and "--replace or --alongside" in err
    assert main(["start", "y", "--alongside"]) == 0
    assert main(["start", "big", "--replace"]) == 0
    assert [s.instance.label for s in P2.status() if s.state != "dead"] == ["big"]
    # interactive answer
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda prompt: "c")
    assert main(["start", "a"]) == 1 and "cancelled" in capsys.readouterr().out
    monkeypatch.setattr("builtins.input", lambda prompt: "r")
    assert main(["start", "a", "--no-wait"]) == 0
    assert [s.instance.label for s in P2.status() if s.state != "dead"] == ["a"]


def test_fav_unfav_and_list(env, capsys):
    assert main(["fav", "b"]) == 0 and "starred 'b'" in capsys.readouterr().out
    assert yaml.safe_load((env.config_dir / "favorites.yaml").read_text()) == ["b"]
    assert main(["list"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert any(l.startswith("★ b ") for l in lines) and any(l.startswith("  a ") for l in lines)
    assert main(["list", "--favorites", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert [m["label"] for m in data] == ["b"] and data[0]["favorite"] is True
    assert main(["fav", "nope"]) == 1 and "unknown model" in capsys.readouterr().err
    assert main(["unfav", "b"]) == 0
    assert not (env.config_dir / "favorites.yaml").exists()


def test_pull_accepts_url(env, monkeypatch):
    import shutil
    from llama_server_helper import hf

    def fake_download(repo_id, filename, local_dir, **kw):
        assert repo_id == "org/m"
        dst = f"{local_dir}/{filename}"
        shutil.copy(env.models_dir / "a.gguf", dst)
        return dst

    monkeypatch.setattr(hf, "hf_hub_download", fake_download)
    assert main(["pull", "https://huggingface.co/org/m/blob/main/c.gguf", "c.gguf"]) == 0
    assert yaml.safe_load((env.models_d / "c.yaml").read_text())["hf_repo"] == "org/m"
    assert main(["pull", "not a repo", "c.gguf"]) == 1


def test_rate(env, capsys):
    assert main(["rate", "b", "4", "--comment", "solid"]) == 0
    assert yaml.safe_load((env.models_d / "b.yaml").read_text())["rating"] == 4
    capsys.readouterr()
    assert main(["list"]) == 0
    assert "4/5" in next(l for l in capsys.readouterr().out.splitlines() if l.strip().startswith("b "))
    assert main(["rate", "b", "0"]) == 0
    assert yaml.safe_load((env.models_d / "b.yaml").read_text()) == {"label": "b", "file": "b.gguf", "comment": "solid"}
    assert main(["rate", "a", "3"]) == 1  # defined in config.yaml
