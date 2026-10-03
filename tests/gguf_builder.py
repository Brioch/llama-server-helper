"""Write minimal but valid GGUF v3 headers for tests."""

import struct


def _s(text: str) -> bytes:
    b = text.encode()
    return struct.pack("<Q", len(b)) + b


def write_gguf(path, kv: dict, tensors: list[tuple[str, tuple[int, ...]]]) -> None:
    out = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv))
    for key, v in kv.items():
        out += _s(key)
        if isinstance(v, bool):
            out += struct.pack("<I?", 7, v)
        elif isinstance(v, str):
            out += struct.pack("<I", 8) + _s(v)
        elif isinstance(v, int):
            out += struct.pack("<IQ", 10, v)
        elif isinstance(v, float):
            out += struct.pack("<If", 6, v)
        elif isinstance(v, list) and all(isinstance(x, str) for x in v):
            out += struct.pack("<IIQ", 9, 8, len(v)) + b"".join(_s(x) for x in v)
        elif isinstance(v, list):
            out += struct.pack("<IIQ", 9, 5, len(v)) + struct.pack(f"<{len(v)}i", *v)
        else:
            raise TypeError(v)
    for name, dims in tensors:
        out += _s(name) + struct.pack("<I", len(dims)) + struct.pack(f"<{len(dims)}Q", *dims) + struct.pack("<IQ", 0, 0)
    path.write_bytes(out + b"\0" * 64)  # stand-in for tensor data


def qwen_like(path, *, basename="Qwen3.6", size_label="27B", file_type=25, ctx=262144):
    write_gguf(path, {
        "general.architecture": "qwen3",
        "general.basename": basename,
        "general.size_label": size_label,
        "general.file_type": file_type,
        "qwen3.context_length": ctx,
        "tokenizer.ggml.tokens": [f"tok{i}" for i in range(2000)],
        "tokenizer.ggml.token_type": [1] * 2000,
        "general.ignored_flag": True,
    }, [("token_embd.weight", (4096, 1000)), ("blk.0.attn_q.weight", (4096, 4096))])


def lora_like(path):
    write_gguf(path, {"general.architecture": "qwen3", "general.type": "adapter", "adapter.type": "lora"},
               [("blk.0.attn_q.weight.lora_a", (4096, 16)), ("blk.0.attn_q.weight.lora_b", (16, 4096))])
