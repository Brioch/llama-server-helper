"""llama-helper command line."""

import argparse
import contextlib
import dataclasses
import json
import shlex
import subprocess
import sys
import time
from datetime import datetime

from . import config as C
from . import process as P


def _model_options(p: argparse.ArgumentParser, meta: bool = True) -> None:
    """One option per structured field, generated from config.FIELDS."""
    g = p.add_argument_group("model parameters")
    for name, (_, kind) in C.FIELDS.items():
        opt = "--" + name.replace("_", "-")
        if kind == "bool":
            g.add_argument(opt, action=argparse.BooleanOptionalAction, default=None, dest=name)
        elif kind == "tristate":
            g.add_argument(opt, choices=C.TRISTATE, dest=name)
        elif kind == "effort":
            g.add_argument(opt, choices=C.REASONING_EFFORTS, dest=name)
        elif kind == "spec":
            g.add_argument(opt, choices=C.SPEC_TYPES, dest=name)
        else:
            g.add_argument(opt, type={"int": int, "float": float}.get(kind, str), dest=name)
    g.add_argument("--extra-args", metavar="ARGS", help="extra llama-server flags as one quoted string")
    if meta:
        g.add_argument("--description")
        g.add_argument("--hf-repo")
        g.add_argument("--port", type=int, help="per-model port")
        g.add_argument("--tags", help="comma-separated, e.g. 'coding,vision'")


def _entry_from_args(args) -> dict:
    keys = list(C.FIELDS) + ["extra_args", "description", "hf_repo", "port", "tags"]
    return {k: getattr(args, k) for k in keys if getattr(args, k, None) is not None}


def cmd_find_repo(cfg: C.Config, args) -> int:
    from . import hf, meta
    if args.all == bool(args.label):
        raise C.Error("give a LABEL or --all")
    if args.all:
        targets = [m for m in cfg.models.values() if m.exists and not m.hf_repo and m.source != cfg.path.name]
        if not targets:
            print("every model already has an hf_repo (or is defined in config.yaml)")
            return 0
    else:
        targets = [cfg.get(args.label)]
    infos = meta.model_infos(cfg, targets)
    rc = 0
    for m in targets:
        print(f"== {m.label} ({m.file})")
        last = {"pct": -1}

        def progress(phase, done, total, detail=""):
            if phase == "searching":
                print(f"  searching '{detail}'", flush=True)
            elif phase == "hashing" and total:
                pct = done * 100 // total
                if pct // 10 != last["pct"] // 10:
                    print(f"  hashing {detail}: {pct}%", flush=True)
                    last["pct"] = pct

        try:
            r = hf.find_repo(cfg.settings.models_dir, m.file, infos[m.label].get("base_model"), progress)
        except C.Error as e:
            print(f"  error: {e}")
            rc = 1
            continue
        for x in r["matches"]:
            checks = "size ok" if x["size_match"] else "size differs"
            if x["hash_match"] is not None:
                checks += ", sha256 ok" if x["hash_match"] else ", sha256 differs"
            mark = "*" if x["repo"] == r["best"] else " "
            print(f"  {mark} {x['repo']}  ({checks}, {x['downloads'] or 0} downloads)")
        if not r["matches"]:
            print("  no repo has a file with this name")
        if not r["best"]:
            if r["matches"]:
                print("  no unique verified match; pick one and set it in the web UI or with 'hf_repo:' in its models.d file")
            continue
        if m.hf_repo == r["best"]:
            print("  already set")
            continue
        ok = args.all or args.yes
        if not ok and sys.stdin.isatty():
            ok = input(f"  set hf_repo to {r['best']}? [y/N] ").strip().lower() == "y"
        if not ok:
            print("  not written (pass --yes to write)")
            continue
        print(f"  wrote {C.set_hf_repo(cfg, m.label, r['best'])}")
        meta.refresh_repos([r["best"]], force=True)
    return rc


def cmd_refresh(cfg: C.Config, args) -> int:
    from . import meta
    done = meta.refresh(cfg, force=args.force)
    if not done:
        print("nothing to refresh (use --force to refetch everything)")
    for repo, entry in done.items():
        print(f"{repo}: {'error: ' + entry['error'] if entry.get('error') else entry.get('family') or '-'}")
    return 1 if any(e.get("error") for e in done.values()) else 0


def cmd_defaults(cfg: C.Config, args) -> int:
    if args.what == "set":
        entry = {**cfg.defaults_from_file, **_entry_from_args(args)}
        for k in args.unset or []:
            entry.pop(k, None)
        path = C.write_defaults(cfg, entry)
        print(f"wrote {path}" if path else f"removed {cfg.defaults_path} (no overrides left)")
        return 0
    print(json.dumps({"config.yaml": cfg.defaults_from_config, "model_defaults.yaml": cfg.defaults_from_file,
                      "effective": cfg.model_defaults}, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="llama-helper", description="Launch llama.cpp server per model.")
    p.add_argument("--config", metavar="PATH", help="config file (default: $XDG_CONFIG_HOME/llama-server-helper/config.yaml)")
    p.add_argument("--runner", choices=C.RUNNERS, help="override the configured runner")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("init", help="write a starter config.yaml")
    s.add_argument("--models-dir", default="~/models")
    s.add_argument("--runner", dest="init_runner", choices=C.RUNNERS, default="native")

    s = sub.add_parser("list", help="list models (configured and discovered); ★ marks favorites")
    s.add_argument("--json", action="store_true")
    s.add_argument("--favorites", action="store_true", help="only starred models")

    s = sub.add_parser("fav", help="star a model (favorites come first in the web UI)")
    s.add_argument("label")
    s = sub.add_parser("unfav", help="unstar a model")
    s.add_argument("label")
    s = sub.add_parser("rate", help="rate a model from 1 to 5, with an optional comment")
    s.add_argument("label")
    s.add_argument("rating", type=int, choices=range(6), metavar="RATING", help="1-5, or 0 to clear")
    s.add_argument("--comment", help="free text; '' clears it")

    s = sub.add_parser("start", help="start a model")
    s.add_argument("label")
    s.add_argument("--port", type=int)
    s.add_argument("--no-wait", action="store_true", help="return right after spawning")
    s.add_argument("--foreground", action="store_true", help="run attached, no state file")
    g = s.add_mutually_exclusive_group()
    g.add_argument("--replace", action="store_true", help="stop any running model first")
    g.add_argument("--alongside", action="store_true", help="start next to a running model (on another port)")

    s = sub.add_parser("bench", help="measure generation speed, optionally across settings (the YAML is not changed)")
    s.add_argument("label")
    s.add_argument("--sweep", action="append", default=[], metavar="FIELD=V1,V2",
                   help="values to try for a model field; 'none' unsets it (repeatable: every combination runs)")
    s.add_argument("--temp", help="comma-separated temperatures (default: the model's own)")
    s.add_argument("--prompts", default="qa,code,prose", help="comma-separated built-in prompts: qa, code, prose")
    s.add_argument("--max-tokens", type=int, default=400)
    g = s.add_mutually_exclusive_group()
    g.add_argument("--replace", action="store_true", help="stop any running model first")
    g.add_argument("--alongside", action="store_true", help="start next to a running model (on another port)")

    s = sub.add_parser("stop", help="stop a running model")
    s.add_argument("label", nargs="?")
    s.add_argument("--timeout", type=int, default=10)

    s = sub.add_parser("status", help="show running instances")
    s.add_argument("--json", action="store_true")
    s.add_argument("--clear", action="store_true", help="forget exited instances")

    s = sub.add_parser("logs", help="show a model's log")
    s.add_argument("label")
    s.add_argument("-n", type=int, default=100)
    s.add_argument("-f", action="store_true", help="follow")

    s = sub.add_parser("add", help="register a .gguf with its parameters (writes models.d/<label>.yaml)")
    s.add_argument("file", help="filename relative to models_dir")
    s.add_argument("--label", help="default: derived from the filename")
    s.add_argument("--force", action="store_true", help="overwrite an existing models.d entry")
    _model_options(s)

    s = sub.add_parser("rm", help="delete models.d/<label>.yaml")
    s.add_argument("label")
    s.add_argument("--purge", action="store_true", help="also delete the .gguf file (and its shards) if no other model uses it")

    s = sub.add_parser("pull", help="download a .gguf from Hugging Face and register it")
    s.add_argument("repo_id")
    s.add_argument("filename")
    s.add_argument("--label")
    s.add_argument("--force", action="store_true")
    _model_options(s)

    s = sub.add_parser("migrate", help="convert a v1 config.yaml to the new layout; on a v2 config, re-parse extra_args into structured fields")
    s.add_argument("--write", action="store_true", help="apply (backs up config.yaml to config.yaml.bak)")
    s.add_argument("--all", action="store_true", help="also migrate models whose .gguf is no longer in models_dir")
    s.add_argument("--force", action="store_true", help="overwrite differing models.d files and an existing config.yaml.bak")

    s = sub.add_parser("find-repo", help="find the Hugging Face repo a .gguf came from (filename, size, SHA-256)")
    s.add_argument("label", nargs="?")
    s.add_argument("--all", action="store_true", help="every model without hf_repo; only unique verified matches are written")
    s.add_argument("--yes", action="store_true", help="write the match without asking")

    s = sub.add_parser("refresh", help="fetch Hugging Face metadata (family, task, tags) for models with hf_repo")
    s.add_argument("--force", action="store_true", help="refetch repos already cached")

    s = sub.add_parser("defaults", help="show or change model_defaults (writes model_defaults.yaml)")
    s.add_argument("what", choices=["show", "set"])
    s.add_argument("--unset", action="append", metavar="FIELD", help="drop an override (repeatable)")
    _model_options(s, meta=False)

    s = sub.add_parser("horde", help="serve a model on the AI Horde with KoboldCpp; show names, your worker, demand")
    s.add_argument("what", choices=["start", "name", "worker", "demand", "stats", "rename", "delete"])
    s.add_argument("label", nargs="?", help="model label (start, name), worker name (worker: default horde.worker_name; "
                                            "delete), or new worker name (rename)")
    s.add_argument("-n", type=int, default=15, help="models to list (demand, stats)")
    s.add_argument("--period", choices=["day", "month", "total"], default="day", help="stats period (default: day)")
    s.add_argument("--worker", metavar="NAME", help="worker to rename (default: horde.worker_name)")
    s.add_argument("--yes", action="store_true", help="delete without asking")
    s.add_argument("--no-wait", action="store_true", help="return right after spawning")
    g = s.add_mutually_exclusive_group()
    g.add_argument("--replace", action="store_true", help="stop any running model first")
    g.add_argument("--alongside", action="store_true", help="start next to a running model (on another port)")

    s = sub.add_parser("config", help="show config path or resolved config")
    s.add_argument("what", choices=["path", "show"])

    s = sub.add_parser("web", help="run the web UI")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=5000)
    return p


def _table(rows: list[list[str]]) -> str:
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    return "\n".join("  ".join(c.ljust(w) for c, w in zip(r, widths)).rstrip() for r in rows)


def cmd_list(cfg: C.Config, args) -> int:
    from . import gguf, meta
    live = {st.instance.label: st.state for st in P.status() if st.state != "dead"}
    models = [m for m in cfg.models.values() if m.favorite or not args.favorites]
    infos = meta.model_infos(cfg, models)
    if args.json:
        out = [{**m.to_dict(), "source": m.source, "exists": m.exists, "state": live.get(m.label),
                "info": infos[m.label] if m.exists else None, "favorite": m.favorite} for m in models]
        print(json.dumps(out, indent=2))
        return 0
    rows = [["  LABEL", "SOURCE", "FILE", "FAMILY", "PARAMS", "QUANT", "DISK", "CTX", "RATING", "STATE"]]
    for m in models:
        i = infos[m.label] if m.exists else {}
        rows.append([("★ " if m.favorite else "  ") + m.label, m.source, m.file + ("" if m.exists else "  (missing)"), i.get("family") or "-",
                     i.get("size_label") or "-", i.get("quant") or "-", gguf.human_bytes(i.get("disk")) or "-",
                     str(m.ctx_size or "-"), f"{m.rating}/5" if m.rating else "-", live.get(m.label, "-")])
    print(_table(rows))
    return 0


def _ask_others(e: "P.NeedsConfirm") -> str | None:
    """Interactive choice after NeedsConfirm; None means cancel."""
    if not sys.stdin.isatty():
        hint = "--replace" + (" or --alongside" if e.alongside_ok else "")
        raise C.Error(f"{e}\nrerun with {hint}")
    print(e)
    names = ", ".join(i.label for i in e.running)
    prompt = f"[r] stop {names} and start" + ("  [a] start alongside" if e.alongside_ok else "") + "  [c] cancel: "
    answer = input(prompt).strip().lower()
    if answer.startswith("r"):
        return "replace"
    if answer.startswith("a") and e.alongside_ok:
        return "alongside"
    return None


def cmd_start(cfg: C.Config, args) -> int:
    others = "replace" if args.replace else "alongside" if args.alongside else "ask"
    while True:
        try:
            if args.foreground:
                _, _, _, cmd, _, _ = P.prepare(cfg, args.label, args.runner, args.port, others)
            else:
                inst = P.start(cfg, args.label, args.runner, args.port, others, horde=getattr(args, "horde", False))
            break
        except P.NeedsConfirm as e:
            others = _ask_others(e)
            if others is None:
                print("cancelled")
                return 1
    if args.foreground:
        print("🚀 " + shlex.join(cmd), flush=True)
        return subprocess.call(cmd)
    what = "on the AI Horde with KoboldCpp " if inst.engine == "koboldcpp" else ""
    print(f"started '{inst.label}' {what}(pid {inst.pid}) on port {inst.port}; log: {inst.log}")
    for note in inst.notes:
        print(f"  {note}")
    if args.no_wait:
        return 0
    print(f"waiting for {P.HEALTH_PATHS[inst.engine]} ", end="", flush=True)
    try:
        P.wait_ready(inst, tick=lambda: print(".", end="", flush=True))
    except KeyboardInterrupt:
        print("\ninterrupted; the server keeps running")
        return 130
    print(" ok")
    return 0


def cmd_bench(cfg: C.Config, args) -> int:
    from . import bench as B
    cfg.get(args.label)
    sweeps = [B.parse_sweep(s) for s in args.sweep]
    prompts = [p.strip() for p in args.prompts.split(",") if p.strip()]
    unknown = [p for p in prompts if p not in B.PROMPTS]
    if unknown or not prompts:
        raise C.Error(f"unknown prompt {', '.join(unknown)}; choose from {', '.join(B.PROMPTS)}")
    try:
        temps = [float(t) for t in args.temp.split(",")] if args.temp else [None]
    except ValueError:
        raise C.Error(f"--temp must be comma-separated numbers, got {args.temp!r}")
    others = "replace" if args.replace else "alongside" if args.alongside else "ask"
    print(f"{'TEMP':<6} {'PROMPT':<7} {'TOK/S':>7} {'TOKENS':>7} {'ACCEPT':>7}")
    for overrides in B.runs(sweeps):
        print(f"# {B.describe(overrides)}", flush=True)
        while True:
            try:
                with contextlib.closing(B.run(cfg, args.label, overrides, others, prompts, temps,
                                              args.max_tokens)) as results:
                    for name, t, r in results:
                        tps = f"{r['tps']:.1f}" if r["tps"] is not None else "?"
                        acc = f"{r['accept']:.0%}" if r["accept"] is not None else "-"
                        print(f"{'model' if t is None else t:<6} {name:<7} {tps:>7} {r['tokens'] or '?':>7} {acc:>7}",
                              flush=True)
                break
            except P.NeedsConfirm as e:
                others = _ask_others(e)
                if others is None:
                    print("cancelled")
                    return 1
            except KeyboardInterrupt:
                print("\ninterrupted; the model was stopped")
                return 130
    return 0


def _duration(seconds: int) -> str:
    d, rest = divmod(int(seconds or 0), 86400)
    return f"{d}d {rest // 3600}h" if d else f"{rest // 3600}h {rest % 3600 // 60}m"


def cmd_horde(cfg: C.Config, args) -> int:
    from . import horde as H
    if args.what == "worker":
        w = H.worker(cfg, args.label)
        print(f"{w['name']}: {'online' if w.get('online') else 'offline'}, "
              f"maintenance {'on' if w.get('maintenance_mode') else 'off'}" + (", flagged" if w.get("flagged") else ""))
        print(_table([["  models", ", ".join(w.get("models") or []) or "-"],
                      ["  backend", w.get("bridge_agent") or "-"],
                      ["  context", f"{w.get('max_context_length')}, max length {w.get('max_length')}"],
                      ["  served", f"{w.get('requests_fulfilled', 0)} requests, {w.get('performance') or '-'}"],
                      ["  uptime", _duration(w.get("uptime"))],
                      ["  kudos", f"{w.get('kudos_rewards', 0):.0f}"]]))
        return 0
    if args.what == "stats":
        totals, models = H.stats(cfg, args.period)
        workers = {m["name"]: m.get("count", 0) for m in H.demand(cfg)}
        all_requests = sum(n for _, n in models) or 1
        print(f"{ {'day': 'last day', 'month': 'last month', 'total': 'all time'}[args.period]}: "
              f"{totals.get('requests', 0)} requests, {totals.get('tokens', 0) / 1e6:.1f}M tokens")
        rows = [["MODEL", "REQUESTS", "SHARE", "WORKERS", "PER WORKER"]]
        for name, n in models[:args.n]:
            w = workers.get(name, 0)
            rows.append([name, str(n), f"{100 * n / all_requests:.1f}%", str(w), str(n // w) if w else "-"])
        print(_table(rows))
        return 0
    if args.what == "demand":
        rows = [["MODEL", "QUEUED", "JOBS", "WORKERS", "ETA"]]
        for m in H.demand(cfg)[:args.n]:
            rows.append([m["name"], f"{m.get('queued') or 0:.0f}", f"{m.get('jobs') or 0:.0f}", str(m.get("count", 0)),
                         f"{m.get('eta') or 0}s"])
        print(_table(rows))
        return 0
    if not args.label:
        raise C.Error(f"horde {args.what} needs a " + {"rename": "NEW name", "delete": "worker NAME"}.get(args.what, "LABEL"))
    if args.what == "rename":
        old = H.rename(cfg, args.label, args.worker)["name"]
        print(f"renamed worker '{old}' to '{args.label}'")
        if old == cfg.settings.horde.worker_name:
            print(f"now set horde: worker_name: {args.label} in {cfg.path}, or the next start registers '{old}' again")
        return 0
    if args.what == "delete":
        w = H.worker(cfg, args.label)
        if not args.yes:
            if not sys.stdin.isatty():
                raise C.Error("rerun with --yes to delete")
            answer = input(f"delete worker '{w['name']}' and its statistics ({w.get('requests_fulfilled', 0)} requests)? "
                           f"Kudos already earned stay. Type its name to confirm: ")
            if answer.strip() != w["name"]:
                print("cancelled")
                return 1
        H.delete(cfg, args.label)
        print(f"deleted worker '{w['name']}'")
        return 0
    if args.what == "name":
        name, entry = H.resolve(cfg, args.label)
        print(name)
        if entry:
            params = f"{entry['parameters'] / 1e9:g}B" if entry.get("parameters") else "?"
            print(f"  {entry.get('display_name') or entry['name']}: {params} parameters, baseline {entry.get('baseline') or '?'}")
        else:
            print("  (set by horde.models; not in the reference)")
        return 0
    args.horde, args.port, args.foreground = True, None, False
    return cmd_start(cfg, args)


def cmd_status(cfg: C.Config, args) -> int:
    if args.clear:
        print("cleared: " + (", ".join(P.dismiss()) or "nothing"))
        return 0
    sts = P.status()
    if args.json:
        print(json.dumps([{**dataclasses.asdict(st.instance), "state": st.state, "health": st.health,
                           "exited_at": st.exited_at} for st in sts], indent=2))
        return 0
    live = [st for st in sts if st.state != "dead"]
    for st in sts:
        if st.state == "dead":
            print(f"'{st.instance.label}' exited at {st.exited_at}; log: {st.instance.log} (status --clear to forget)")
    if not live:
        print("nothing running")
        return 0
    rows = [["LABEL", "STATE", "ENGINE", "RUNNER", "PORT", "PID", "UPTIME", "LOG"]]
    for st in live:
        i = st.instance
        up = datetime.now().astimezone() - datetime.fromisoformat(i.started_at)
        rows.append([i.label, st.state, i.engine, i.runner + (f" ({i.container})" if i.container else ""),
                     str(i.port), str(i.pid), str(up).split(".")[0], i.log])
    print(_table(rows))
    return 0


def cmd_logs(cfg: C.Config, args) -> int:
    print(P.tail_log(args.label, args.n), end="")
    if not args.f:
        return 0
    path = P.log_path(args.label)
    try:
        with open(path, errors="replace") as f:
            f.seek(0, 2)
            while True:
                chunk = f.read()
                if chunk:
                    print(chunk, end="", flush=True)
                else:
                    time.sleep(0.5)
    except (KeyboardInterrupt, FileNotFoundError):
        return 0


def cmd_add(cfg: C.Config, args) -> int:
    file = args.file
    if not (cfg.settings.models_dir / file).is_file():
        print(f"warning: {file} not found in {cfg.settings.models_dir}", file=sys.stderr)
    entry = {"label": args.label or C._label_from_file(file.rsplit("/", 1)[-1]), "file": file, **_entry_from_args(args)}
    path = C.write_model(cfg, entry, force=args.force)
    print(f"wrote {path}")
    return 0


def cmd_pull(cfg: C.Config, args) -> int:
    from . import hf
    path = hf.pull(cfg, C.parse_repo_id(args.repo_id), args.filename, args.label, _entry_from_args(args), force=args.force)
    print(f"wrote {path}")
    return 0


def cmd_config(cfg: C.Config, args) -> int:
    if args.what == "path":
        print(cfg.path)
        return 0
    s = dataclasses.asdict(cfg.settings)
    s["models_dir"] = str(s["models_dir"])
    if args.runner and args.runner != args.configured_runner:
        s["runner"] = f"{args.runner} (overridden, config says {args.configured_runner})"
    print(f"# {cfg.path}")
    print(json.dumps({"settings": s, "model_defaults": cfg.model_defaults,
                      "model_defaults_sources": {"config.yaml": cfg.defaults_from_config,
                                                 "model_defaults.yaml": cfg.defaults_from_file},
                      "models": {m.label: {"source": m.source, "file": m.file, "exists": m.exists, **m.params()}
                                 for m in cfg.models.values()}}, indent=2))
    return 0


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.cmd == "init":
            path = C.init_config(C.config_path(args.config), args.models_dir, args.init_runner)
            print(f"wrote {path}")
            return 0
        if args.cmd == "migrate":
            from .migrate import migrate
            print(migrate(C.config_path(args.config), args.write, args.all, args.force))
            return 0
        if args.cmd == "web":
            from .web import create_app, serve
            serve(create_app(args.config, args.runner), args.host, args.port)
            return 0
        cfg = C.load(args.config)
        args.configured_runner = cfg.settings.runner
        if args.runner:
            cfg.settings.runner = args.runner
        if args.cmd == "stop":
            print(f"stopped '{P.stop(cfg, args.label, args.timeout)}'")
            return 0
        if args.cmd in ("fav", "unfav"):
            on = C.set_favorite(cfg, args.label, args.cmd == "fav")
            print(f"{'starred' if on else 'unstarred'} '{args.label}'")
            return 0
        if args.cmd == "rate":
            changes = {"rating": args.rating or None}
            if args.comment is not None:
                changes["comment"] = args.comment
            print(f"wrote {C.set_review(cfg, args.label, changes)}")
            return 0
        if args.cmd == "rm":
            if any(st.instance.label == args.label and st.state != "dead" for st in P.status()):
                raise C.Error(f"'{args.label}' is running; stop it first")
            for path in C.remove_model(cfg, args.label, args.purge):
                print(f"removed {path}")
            return 0
        return {"list": cmd_list, "start": cmd_start, "status": cmd_status, "logs": cmd_logs,
                "add": cmd_add, "pull": cmd_pull, "config": cmd_config, "defaults": cmd_defaults,
                "refresh": cmd_refresh, "find-repo": cmd_find_repo, "horde": cmd_horde,
                "bench": cmd_bench}[args.cmd](cfg, args)
    except C.Error as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
