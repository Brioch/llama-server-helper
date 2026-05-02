#!/usr/bin/env python3
"""Launch llama.cpp server via podman, docker, or native binary."""

import argparse
import json
import os
import shutil
import subprocess
import sys

import yaml

CONFIG_DIR = os.path.join(os.environ.get("XDG_CONFIG_HOME", "~/.config"), "llama-server-helper")
CONFIG_FILE = os.path.expanduser(os.path.join(CONFIG_DIR, "config.yaml"))

_FALLBACK_DEFAULTS = {
    "model_dir": "/models",
    "port": 8001,
    "container_name": "llamacpp",
    "image": "ghcr.io/ggml-org/llama.cpp:server-cuda13",
    "host_model_path": "",
    "runner": "native",
    "llama_server_path": "",
}


def load_config():
    with open(CONFIG_FILE) as f:
        return yaml.safe_load(f)


def resolve_defaults(config):
    cfg = config.get("defaults", {})
    return {k: cfg.get(k, v) for k, v in _FALLBACK_DEFAULTS.items()}


def list_models(config):
    print("📂 Available Models:")
    print("-" * 40)
    for m in config["models"]:
        print(f'  {m["label"]:<20} → {m["model"]}')
    print()
    print(f"Usage: {os.path.basename(sys.argv[0])} <label>")


def json_models(config):
    models = []
    for m in config.get("models", []):
        models.append({
            "label": m["label"],
            "model": m["model"],
            "description": m.get("description", ""),
            "hf_repo": m.get("hf_repo", ""),
            "params": m.get("params", ""),
        })
    defaults = resolve_defaults(config)
    result = {
        "models": models,
        "defaults": defaults,
    }
    print(json.dumps(result))


def build_podman_cmd(defaults, model_file, port):
    return [
        "podman", "run",
        "--name", defaults["container_name"],
        "-p", f"{port}:{port}",
        "--rm",
        "--pull=newer",
        "-v", f'{defaults["host_model_path"]}:{defaults["model_dir"]}',
        "--device", "nvidia.com/gpu=all",
        defaults["image"],
        "--port", str(port),
        "-m", f'{defaults["model_dir"]}/{model_file}',
        "--host", "0.0.0.0",
    ]


def build_docker_cmd(defaults, model_file, port):
    return [
        "docker", "run",
        "--name", defaults["container_name"],
        "-p", f"{port}:{port}",
        "--rm",
        "--pull=always",
        "-v", f'{defaults["host_model_path"]}:{defaults["model_dir"]}',
        "--gpus", "all",
        defaults["image"],
        "--port", str(port),
        "-m", f'{defaults["model_dir"]}/{model_file}',
        "--host", "0.0.0.0",
    ]


def build_native_cmd(defaults, model_file, port):
    bin_path = shutil.which(defaults["llama_server_path"])
    if not bin_path:
        print(f"Error: llama-server binary '{defaults['llama_server_path']}' not found in PATH.")
        sys.exit(1)
    model_path = os.path.join(defaults["host_model_path"], model_file)
    return [
        bin_path,
        "--port", str(port),
        "-m", model_path,
        "--host", "0.0.0.0",
    ]


def run_llama_server(config, defaults, label):
    runner = defaults["runner"]
    if runner not in ("podman", "docker", "native"):
        print(f"Error: Unknown runner '{runner}'. Must be podman, docker, or native.")
        sys.exit(1)

    models = {m["label"]: m for m in config["models"]}
    if label not in models:
        print(f"Error: Unknown model label '{label}'.")
        print("Available labels:")
        for m in config["models"]:
            print(f"  {m['label']}")
        sys.exit(1)

    entry = models[label]
    model_file = entry["model"]
    params = entry.get("params", "").split()
    port = defaults["port"]

    if runner == "podman":
        cmd = build_podman_cmd(defaults, model_file, port)
    elif runner == "docker":
        cmd = build_docker_cmd(defaults, model_file, port)
    else:
        cmd = build_native_cmd(defaults, model_file, port)

    cmd.extend(params)

    print(f"🚀 Launching [{label}] {model_file} with its optimized parameters...")
    subprocess.run(cmd, check=True)


def main():
    parser = argparse.ArgumentParser(description="Launch llama.cpp server.")
    parser.add_argument("label", nargs="?", help="Model label from config.yaml")
    parser.add_argument("--mode", choices=["podman", "docker", "native"],
                        help="Override runner from config (podman|docker|native)")
    parser.add_argument("--json", action="store_true", dest="json_output",
                        help="Output models list as JSON")
    args = parser.parse_args()

    config = load_config()
    defaults = resolve_defaults(config)

    if args.mode:
        defaults["runner"] = args.mode

    if args.json_output:
        json_models(config)
        sys.exit(0)

    if not args.label:
        list_models(config)
        sys.exit(0)

    run_llama_server(config, defaults, args.label)


if __name__ == "__main__":
    main()
