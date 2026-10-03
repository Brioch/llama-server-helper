"""llama-helper command line."""

import argparse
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
        else:
            g.add_argument(opt, type={"int": int, "float": float}.get(kind, str), dest=name)
    g.add_argument("--extra-args", metavar="ARGS", help="extra llama-server flags as one quoted string")
    if meta:
        g.add_argument("--description")
        g.add_argument("--hf-repo")
        g.add_argument("--port", type=int, help="per-model port")


def _entry_from_args(args) -> dict:
    keys = list(C.FIELDS) + ["extra_args", "description", "hf_repo", "port"]
    return {k: getattr(args, k) for k in keys if getattr(args, k, None) is not None}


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

    s = sub.add_parser("list", help="list models (configured and discovered)")
    s.add_argument("--json", action="store_true")

    s = sub.add_parser("start", help="start a model")
    s.add_argument("label")
    s.add_argument("--port", type=int)
    s.add_argument("--no-wait", action="store_true", help="return right after spawning")
    s.add_argument("--foreground", action="store_true", help="run attached, no state file")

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

    s = sub.add_parser("defaults", help="show or change model_defaults (writes model_defaults.yaml)")
    s.add_argument("what", choices=["show", "set"])
    s.add_argument("--unset", action="append", metavar="FIELD", help="drop an override (repeatable)")
    _model_options(s, meta=False)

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
    live = {st.instance.label: st.state for st in P.status() if st.state != "dead"}
    if args.json:
        out = [{**m.to_dict(), "source": m.source, "exists": m.exists, "state": live.get(m.label)}
               for m in cfg.models.values()]
        print(json.dumps(out, indent=2))
        return 0
    rows = [["LABEL", "SOURCE", "FILE", "CTX", "STATE"]]
    for m in cfg.models.values():
        rows.append([m.label, m.source, m.file + ("" if m.exists else "  (missing)"),
                     str(m.ctx_size or "-"), live.get(m.label, "-")])
    print(_table(rows))
    return 0


def cmd_start(cfg: C.Config, args) -> int:
    if args.foreground:
        _, _, _, cmd, _ = P.prepare(cfg, args.label, args.runner, args.port)
        print("🚀 " + shlex.join(cmd), flush=True)
        return subprocess.call(cmd)
    inst = P.start(cfg, args.label, args.runner, args.port)
    print(f"started '{inst.label}' (pid {inst.pid}) on port {inst.port}; log: {inst.log}")
    if args.no_wait:
        return 0
    print("waiting for /health ", end="", flush=True)
    try:
        P.wait_ready(inst, tick=lambda: print(".", end="", flush=True))
    except KeyboardInterrupt:
        print("\ninterrupted; the server keeps running")
        return 130
    print(" ok")
    return 0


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
    rows = [["LABEL", "STATE", "RUNNER", "PORT", "PID", "UPTIME", "LOG"]]
    for st in live:
        i = st.instance
        up = datetime.now().astimezone() - datetime.fromisoformat(i.started_at)
        rows.append([i.label, st.state, i.runner + (f" ({i.container})" if i.container else ""),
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
    path = hf.pull(cfg, args.repo_id, args.filename, args.label, _entry_from_args(args), force=args.force)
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
            from .web import create_app
            create_app(args.config, args.runner).run(host=args.host, port=args.port)
            return 0
        cfg = C.load(args.config)
        args.configured_runner = cfg.settings.runner
        if args.runner:
            cfg.settings.runner = args.runner
        if args.cmd == "stop":
            print(f"stopped '{P.stop(cfg, args.label, args.timeout)}'")
            return 0
        if args.cmd == "rm":
            if any(st.instance.label == args.label and st.state != "dead" for st in P.status()):
                raise C.Error(f"'{args.label}' is running; stop it first")
            for path in C.remove_model(cfg, args.label, args.purge):
                print(f"removed {path}")
            return 0
        return {"list": cmd_list, "start": cmd_start, "status": cmd_status, "logs": cmd_logs,
                "add": cmd_add, "pull": cmd_pull, "config": cmd_config, "defaults": cmd_defaults}[args.cmd](cfg, args)
    except C.Error as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
