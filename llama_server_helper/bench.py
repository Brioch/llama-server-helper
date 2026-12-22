"""Benchmark a model's generation speed across settings: start it once per combination, send fixed prompts."""

import dataclasses
import itertools
import json
import os
import urllib.error
import urllib.request

from . import process as P
from .config import FIELDS, Config, Error, _coerce_value

PROMPTS = {
    "qa": "In three sentences, explain why the sky is blue.",
    "code": "Write a Python function that parses an ISO 8601 date string and returns a datetime, with tests.",
    "prose": "Write the opening paragraph of a short story about a lighthouse keeper who finds a letter.",
}
DRAFT_FIELDS = ("spec_draft_model", "spec_draft_n_max")


def parse_sweep(spec: str) -> tuple[str, list]:
    """'FIELD=V1,V2' -> (field, values); 'none' leaves the field unset."""
    name, sep, values = spec.partition("=")
    name = name.strip().replace("-", "_")
    if not sep or name not in FIELDS:
        raise Error(f"--sweep {spec!r}: expected FIELD=V1,V2 with a model field such as spec_draft_n_max")
    out = []
    for v in values.split(","):
        v = v.strip()
        out.append(None if v.lower() in ("", "none") else _coerce_value(name, FIELDS[name][1], v, "--sweep"))
    return name, out


def runs(sweeps: list[tuple[str, list]]) -> list[dict]:
    """Every combination of the sweeps' values, as field overrides. No sweep: one run with none."""
    names = [n for n, _ in sweeps]
    return [dict(zip(names, combo)) for combo in itertools.product(*(vals for _, vals in sweeps))]


def describe(overrides: dict) -> str:
    return " ".join(f"{k}={'none' if v is None else v}" for k, v in overrides.items()) or "as configured"


def _apply(cfg: Config, label: str, overrides: dict):
    m = dataclasses.replace(cfg.get(label), **overrides)
    if m.spec_type is None:  # no speculative decoding: drop the drafter too
        m = dataclasses.replace(m, **{f: None for f in DRAFT_FIELDS})
    cfg.models[label] = m


def chat(inst: P.Instance, prompt: str, temperature: float | None, max_tokens: int) -> dict:
    """One chat completion; returns tok/s, generated tokens and draft acceptance (None without a drafter)."""
    h = "127.0.0.1" if inst.host in ("", "0.0.0.0") else inst.host
    body = {"messages": [{"role": "user", "content": prompt}], "seed": 1, "max_tokens": max_tokens}
    if temperature is not None:
        body["temperature"] = temperature
    headers = {"Content-Type": "application/json"}
    if os.environ.get("LLAMA_API_KEY"):
        headers["Authorization"] = f"Bearer {os.environ['LLAMA_API_KEY']}"
    req = urllib.request.Request(f"http://{h}:{inst.port}/v1/chat/completions", json.dumps(body).encode(), headers)
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            t = json.loads(r.read()).get("timings") or {}
    except urllib.error.HTTPError as e:
        raise Error(f"server answered {e.code}: {e.read().decode(errors='replace')[:200]}")
    except (OSError, ValueError) as e:
        raise Error(f"request failed: {e}")
    drafted = t.get("draft_n")
    return {"tps": t.get("predicted_per_second"), "tokens": t.get("predicted_n"),
            "accept": t.get("draft_n_accepted", 0) / drafted if drafted else None}


def run(cfg: Config, label: str, overrides: dict, others: str, prompts: list[str], temps: list,
        max_tokens: int, ready_timeout: float = 600):
    """Start the model with overrides, yield (prompt name, temperature, result) for each request, then stop it."""
    original = cfg.get(label)
    _apply(cfg, label, overrides)
    try:
        inst = P.start(cfg, label, others=others)
    except Error:
        cfg.models[label] = original
        raise
    try:
        P.wait_ready(inst, timeout=ready_timeout)
        chat(inst, "Hi", None, 16)  # warm-up
        for t in temps:
            for name in prompts:
                yield name, t, chat(inst, PROMPTS[name], t, max_tokens)
    finally:
        cfg.models[label] = original  # the next run's overrides start from the model as configured
        try:
            P.stop(cfg, label)
        except Error:  # it already exited (failed startup): keep the original error
            pass
