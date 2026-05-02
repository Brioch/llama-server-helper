# Llama Server Helper

Launch llama.cpp server with per-model configurations via podman, docker, or native binary.

## Usage

```bash
./llama-server.py              # list available models
./llama-server.py <label>      # launch a model
./llama-server.py --mode docker <label>  # override runner
```

## Config

Config file lives at `$XDG_CONFIG_HOME/llama-server-helper/config.yaml` (defaults to `~/.config/`).

Copy `config.yaml.dist` as a starting point:

```bash
mkdir -p ~/.config/llama-server-helper
cp config.yaml.dist ~/.config/llama-server-helper/config.yaml
```

### Global Defaults

```yaml
defaults:
  runner: native              # podman | docker | native
  model_dir: /models          # mount path inside container (podman/docker)
  port: 8001
  container_name: llamacpp
  image: ghcr.io/ggml-org/llama.cpp:server-cuda13
  host_model_path: /path/to/models  # local directory containing .gguf files
  llama_server_path: ""       # binary name for native mode (looked up in PATH)
```

### Model Entries

Each model has a label, the `.gguf` filename, and its params string. Multiple labels can point to the same model file with different parameters.

### Hugging Face Descriptions

Add an `hf_repo` field to fetch model descriptions from Hugging Face. When visiting the web UI, descriptions are fetched once and saved back to `config.yaml` — no need to re-fetch.

```yaml
models:
  - label: qwen-reasoning
    model: Qwen3.6-27B-IQ4_NL.gguf
    hf_repo: Qwen/Qwen3.6-27B
    params: "--jinja -fit on --ctx-size 150000 --reasoning on ..."

  - label: qwen-chat
    model: Qwen3.6-27B-IQ4_NL.gguf
    hf_repo: Qwen/Qwen3.6-27B
    params: "--jinja -fit on --ctx-size 150000 --reasoning off ..."
```

### Runners

| Runner | Command | GPU Flag | Model Path |
|---|---|---|---|
| `podman` | `podman run ...` | `--device nvidia.com/gpu=all` | Inside container (`model_dir/file.gguf`) |
| `docker` | `docker run ...` | `--gpus all` | Inside container (`model_dir/file.gguf`) |
| `native` | `llama-server ...` | N/A | Host path (`host_model_path/file.gguf`) |

Override at runtime with `--mode podman|docker|native`.

## Web UI

A lightweight web interface is included for managing models via browser:

```bash
./webui.py
```

Then open http://localhost:5000. The UI shows all configured models with their descriptions and parameters, with Start/Stop buttons to manage the server.

## Requirements

- Python 3 with PyYAML (`pip install pyyaml`)
- Podman / Docker / llama-server binary (depending on runner)
- Flask (`pip install flask`) for the web UI
