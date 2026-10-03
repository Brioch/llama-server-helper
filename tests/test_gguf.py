import pytest

from gguf_builder import qwen_like, write_gguf
from llama_server_helper import gguf as G


def test_read_header(tmp_path):
    p = tmp_path / "m.gguf"
    qwen_like(p)
    meta, params = G.read_header(p)
    assert meta == {"general.architecture": "qwen3", "general.basename": "Qwen3.6", "general.size_label": "27B",
                    "general.file_type": 25, "qwen3.context_length": 262144}
    assert params == 4096 * 1000 + 4096 * 4096


def test_read_header_rejects_garbage(tmp_path):
    p = tmp_path / "x.gguf"
    p.write_bytes(b"")
    with pytest.raises(ValueError):
        G.read_header(p)
    p.write_bytes(b"GGUF" + b"\x03\0\0\0" + b"\xff" * 16)
    with pytest.raises(ValueError):
        G.read_header(p)


def test_infos_from_header_and_cache(env, monkeypatch):
    qwen_like(env.models_dir / "Qwen3.6-27B-UD-Q4_K_XL.gguf")
    info = G.infos(env.models_dir, ["Qwen3.6-27B-UD-Q4_K_XL.gguf"])["Qwen3.6-27B-UD-Q4_K_XL.gguf"]
    assert info["family"] == "Qwen3.6" and info["arch"] == "qwen3" and info["size_label"] == "27B"
    assert info["quant"] == "UD-Q4_K_XL"  # filename beats general.file_type
    assert info["ctx_train"] == 262144 and info["params"] == 4096 * 5096 and info["from_header"]
    assert info["disk"] == (env.models_dir / "Qwen3.6-27B-UD-Q4_K_XL.gguf").stat().st_size
    monkeypatch.setattr(G, "read_header", lambda p: (_ for _ in ()).throw(AssertionError("cache missed")))
    assert G.infos(env.models_dir, ["Qwen3.6-27B-UD-Q4_K_XL.gguf"])["Qwen3.6-27B-UD-Q4_K_XL.gguf"] == info


def test_cache_invalidated_on_change(env):
    p = env.models_dir / "m.gguf"
    qwen_like(p, basename="Old")
    assert G.infos(env.models_dir, ["m.gguf"])["m.gguf"]["family"] == "Old"
    qwen_like(p, basename="NewFamily")
    assert G.infos(env.models_dir, ["m.gguf"])["m.gguf"]["family"] == "NewFamily"


def test_file_type_and_param_fallbacks(env):
    write_gguf(env.models_dir / "plain.gguf", {"general.architecture": "llama", "general.file_type": 15},
               [("w", (2_000_000_000,))])
    info = G.infos(env.models_dir, ["plain.gguf"])["plain.gguf"]
    assert info["quant"] == "Q4_K_M" and info["size_label"] == "2.0B" and info["family"] == "plain"


def test_shards_summed(env):
    for i in (1, 2):
        qwen_like(env.models_dir / f"s-0000{i}-of-00002.gguf")
    info = G.infos(env.models_dir, ["s-00001-of-00002.gguf"])["s-00001-of-00002.gguf"]
    assert info["params"] == 2 * 4096 * 5096
    assert info["disk"] == 2 * (env.models_dir / "s-00001-of-00002.gguf").stat().st_size


def test_filename_fallback_for_non_gguf(env):
    (env.models_dir / "Gemma-3-12B-it-Q8_0.gguf").write_bytes(b"not a gguf")
    info = G.infos(env.models_dir, ["Gemma-3-12B-it-Q8_0.gguf"])["Gemma-3-12B-it-Q8_0.gguf"]
    assert info["family"] == "Gemma-3" and info["size_label"] == "12B" and info["quant"] == "Q8_0"
    assert info["params"] == 12_000_000_000 and not info["from_header"]
    assert G.infos(env.models_dir, ["missing.gguf"]) == {}


def test_buckets_and_formatting():
    assert G.size_bucket(None) == "unknown" and G.size_bucket(3e9) == "<4B"
    assert G.size_bucket(27e9) == "14-40B" and G.size_bucket(235e9) == "100B+"
    assert G.format_params(27_300_000_000) == "27B" and G.format_params(1_500_000_000) == "1.5B"
    assert G.human_bytes(16 * 2**30) == "16.0 GiB" and G.human_bytes(500 * 2**20) == "500 MiB"
    assert G._from_name("Qwen3-30B-A3B-IQ4_XS.gguf")["size_label"] == "30B-A3B"


def test_lora_adapter_detected(env):
    from gguf_builder import lora_like
    lora_like(env.models_dir / "style-lora.gguf")
    qwen_like(env.models_dir / "base.gguf")
    out = G.infos(env.models_dir, ["style-lora.gguf", "base.gguf"])
    assert out["style-lora.gguf"]["adapter"] == "lora" and out["base.gguf"]["adapter"] is None
