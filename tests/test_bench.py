import json
import os
import signal

import pytest
import yaml

from llama_server_helper import bench as B
from llama_server_helper import config as C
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


def _add_drafted(env):
    assert main(["add", "b.gguf", "--label", "bee", "--spec-type", "draft-dflash2",
                 "--spec-draft-model", "mmproj-a.gguf", "--spec-draft-n-max", "8"]) == 0
    return (env.models_d / "bee.yaml").read_text()


def test_parse_sweep():
    assert B.parse_sweep("spec_draft_n_max=0,4, 8") == ("spec_draft_n_max", [0, 4, 8])
    assert B.parse_sweep("spec-type=none,draft-dflash2") == ("spec_type", [None, "draft-dflash2"])
    assert B.parse_sweep("flash_attn=on,off") == ("flash_attn", ["on", "off"])
    with pytest.raises(C.Error, match="FIELD=V1,V2"):
        B.parse_sweep("nope=1")
    with pytest.raises(C.Error, match="FIELD=V1,V2"):
        B.parse_sweep("ctx_size")
    with pytest.raises(C.Error, match="ctx_size must be int"):
        B.parse_sweep("ctx_size=big")


def test_runs_is_every_combination():
    assert B.runs([]) == [{}]
    assert B.runs([("a", [1, 2]), ("b", [None, "x"])]) == [
        {"a": 1, "b": None}, {"a": 1, "b": "x"}, {"a": 2, "b": None}, {"a": 2, "b": "x"}]


def test_bench_sweep(env, capsys):
    before = _add_drafted(env)
    capsys.readouterr()
    assert main(["bench", "bee", "--sweep", "spec_type=none,draft-dflash2", "--sweep", "spec_draft_n_max=4",
                 "--prompts", "qa,code", "--temp", "0,1.0", "--max-tokens", "32"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0].split() == ["TEMP", "PROMPT", "TOK/S", "TOKENS", "ACCEPT"]
    assert out[1] == "# spec_type=none spec_draft_n_max=4"
    # no spec_type: the drafter's flags are dropped, so speed is the fake's 10 and nothing is drafted
    assert [l.split() for l in out[2:6]] == [["0.0", "qa", "10.0", "32", "-"], ["0.0", "code", "10.0", "32", "-"],
                                             ["1.0", "qa", "10.0", "32", "-"], ["1.0", "code", "10.0", "32", "-"]]
    assert out[6] == "# spec_type=draft-dflash2 spec_draft_n_max=4"
    assert out[7].split() == ["0.0", "qa", "40.0", "32", "50%"]
    assert len(out) == 11
    assert not P.list_instances()  # stopped after each run
    assert (env.models_d / "bee.yaml").read_text() == before  # overrides never written
    log = (env.state_dir / "logs" / "bee.log").read_text().splitlines()
    argv = json.loads(log[0])
    assert argv[argv.index("--spec-draft-n-max") + 1] == "4"
    assert argv[argv.index("--spec-draft-model") + 1].endswith("mmproj-a.gguf")  # not lost by the no-drafter run
    requests = [json.loads(l)["request"] for l in log[1:] if l.startswith('{"request"')]
    assert requests[0]["max_tokens"] == 16 and "temperature" not in requests[0]  # warm-up
    assert requests[1]["temperature"] == 0.0 and requests[1]["seed"] == 1 and requests[1]["max_tokens"] == 32


def test_bench_as_configured_uses_model_temperature(env, capsys):
    assert main(["bench", "a", "--prompts", "prose"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[1] == "# as configured"
    assert out[2].split() == ["model", "prose", "10.0", "400", "-"]


def test_bench_errors(env, capsys):
    assert main(["bench", "a", "--prompts", "poem"]) == 1
    assert "unknown prompt poem" in capsys.readouterr().err
    assert main(["bench", "a", "--temp", "hot"]) == 1
    assert main(["bench", "a", "--sweep", "nope=1"]) == 1
    assert main(["bench", "zzz"]) == 1
    assert main(["start", "a"]) == 0
    assert main(["bench", "a", "--prompts", "qa"]) == 1  # already running: refused, left running
    assert "already running" in capsys.readouterr().err
    assert [i.label for i in P.list_instances()] == ["a"]


def test_bench_asks_about_other_models(env, capsys):
    _add_drafted(env)
    assert main(["start", "a"]) == 0
    assert main(["bench", "bee", "--prompts", "qa"]) == 1  # not a terminal: refuses
    assert "--replace" in capsys.readouterr().err
    assert main(["bench", "bee", "--prompts", "qa", "--replace"]) == 0
    assert not P.list_instances()
