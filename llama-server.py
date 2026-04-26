#!/usr/bin/env python3
"""Launch llama.cpp server via podman with per-model config from YAML."""

import argparse
import os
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
    "host_model_path": "models",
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


def run_llama_server(config, defaults, label):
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
    cmd = [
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
    ] + params

    print(f"🚀 Launching [{label}] {model_file} with its optimized parameters...")
    subprocess.run(cmd, check=True)


def main():
    parser = argparse.ArgumentParser(description="Launch llama.cpp server via podman.")
    parser.add_argument("label", nargs="?", help="Model label from config.yaml")
    args = parser.parse_args()

    config = load_config()
    defaults = resolve_defaults(config)

    if not args.label:
        list_models(config)
        sys.exit(0)

    run_llama_server(config, defaults, args.label)


if __name__ == "__main__":
    main()
