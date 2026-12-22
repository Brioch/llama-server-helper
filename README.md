# Llama Server Helper

Launch llama.cpp server with per-model configurations via podman, docker, or the native binary.
One CLI, one web UI, one shared core. Models are discovered from a directory, described in small
YAML files, downloaded from Hugging Face, and started/stopped with health checks and logs.

## Install

```bash
uv sync                      # or: uv tool install .
uv run llama-helper --help
```

Requires Python 3.13+, and podman, docker or a `llama-server` binary depending on the runner.

## Quick start

```bash
llama-helper init --models-dir ~/models        # writes config.yaml
llama-helper list                              # every .gguf in ~/models shows up already
llama-helper add my-model.gguf --label mym --ctx-size 32768 --temperature 0.7
llama-helper start mym                         # detached; waits for /health
llama-helper status
llama-helper logs mym -f
llama-helper stop
llama-helper web                               # http://localhost:5000
```

## Config

`$XDG_CONFIG_HOME/llama-server-helper/config.yaml` (default `~/.config/...`). See `config.yaml.dist`.

```yaml
runner: native                 # native | docker | podman
models_dir: ~/models           # host dir with .gguf files
container_models_dir: /models  # mount point inside the container
port: 8001
host: 0.0.0.0
container_name: llamacpp       # container is named <container_name>-<label>
image: ghcr.io/ggml-org/llama.cpp:server-cuda13
pull: newer                    # missing | newer | always | never
gpu_args:
  podman: ["--device", "nvidia.com/gpu=all"]
  docker: ["--gpus", "all"]
llama_server: llama-server     # native binary
model_defaults:                # inherited by every model
  jinja: true
models: []                     # optional inline entries
```

Secrets go in a `.env` file next to `config.yaml` (`chmod 600` it): `KEY=value` lines, optionally
quoted or prefixed with `export`, loaded with the config. Variables already set in the environment
take precedence. Useful for `AI_HORDE_API_KEY`, `HF_TOKEN` and `LLAMA_API_KEY`.

`LLAMA_API_KEY` is llama-server's `--api-key`: the native runner inherits it and containers get it
with `-e LLAMA_API_KEY`, so it never shows in a command line. llama-server refuses to start with
`ui_mcp_proxy` or `mcp_servers_config` on a non-loopback host (containers always are) unless it is
set; clients (the llama.cpp web UI settings, scripts) must then send it. `/health` stays open.

The tool never rewrites `config.yaml`. It writes `models.d/<label>.yaml` (one per model) and
`model_defaults.yaml` (overrides for the `model_defaults` block, edited from the UI or with
`llama-helper defaults set`), both next to it.

### Where models come from

1. **Discovered**: every `*.gguf` in `models_dir` (first shard only, `mmproj*` skipped) is listed with
   `model_defaults`. Nothing to configure.
2. **`models.d/<label>.yaml`**: one file per model. Written by `add`, `pull` and the web UI, or by hand.
   `label` defaults to the file name.
3. **`models:` in config.yaml**: same shape, inline.

A label defined twice is an error. A file referenced by an entry is no longer listed as discovered,
and several labels can point at the same file with different parameters.

LoRA adapters (GGUF files whose header says `general.type: adapter`) are listed but can't be started
alone. To use one, add a model whose `file` is the base model and whose `lora` is the adapter. In the
web UI, the adapter's card has a "Use with a base model" button for this.

### Model entry

```yaml
label: qwen-chat
file: Qwen3.6-27B-IQ4_NL.gguf    # relative to models_dir
description: ""
hf_repo: Qwen/Qwen3.6-27B        # shown as a link
tags: [chat, reasoning]          # free-form, used by the web UI filters
port: 8002                       # optional per-model port
ctx_size: 150000                 # --ctx-size
n_gpu_layers: 99                 # --n-gpu-layers
fit: "on"                        # --fit on|off
n_predict: 8192                  # --n-predict
temperature: 0.7                 # --temp
top_p: 0.8                       # --top-p
top_k: 20                        # --top-k
min_p: 0.0                       # --min-p
presence_penalty: 1.5            # --presence-penalty
repeat_penalty: 1.1              # --repeat-penalty
parallel: 1                      # --parallel
batch_size: 2048                 # --batch-size
ubatch_size: 512                 # --ubatch-size
cache_type_k: q8_0               # --cache-type-k
cache_type_v: q8_0               # --cache-type-v
cache_ram: 4096                  # --cache-ram
flash_attn: auto                 # --flash-attn on|off|auto
jinja: true                      # --jinja
ui_mcp_proxy: true                     # --ui-mcp-proxy: enable the UI MCP CORS proxy (Use proxy in the llama-server UI)
ui_mcp_proxy_allow_private_urls: true  # --ui-mcp-proxy-allow-private-urls: let the UI MCP proxy reach local/LAN MCP servers
mcp_servers_config: mcp.json           # --mcp-servers-config, relative to models_dir: JSON file listing stdio MCP servers (mcpServers: command/args); llama-server starts them itself, no browser fetch
reasoning: "on"                  # --reasoning on|off|auto (quote on/off in YAML)
reasoning_effort: "high"         # --reasoning-effort default|minimal|low|medium|high|xhigh|max
chat_template: ""                # --chat-template
mmproj: mmproj-f16.gguf          # --mmproj, relative to models_dir
image_min_tokens: 1024           # --image-min-tokens (vision models with dynamic resolution)
image_max_tokens: 4096           # --image-max-tokens
lora: my-style-lora.gguf         # --lora, relative to models_dir
lora_scale: 0.8                  # with lora: --lora-scaled FILE:0.8
spec_type: draft-dflash          # --spec-type, comma-separated list
spec_draft_model: dflash.gguf    # --spec-draft-model (-md), relative to models_dir
spec_draft_n_max: 3              # --spec-draft-n-max
threads: 16                      # --threads
extra_args: "--cache-ram 4096"   # anything else, string or list
```

Unset fields are not passed, so llama-server's own defaults apply. Each field is also an option of
`llama-helper add` (`--ctx-size`, `--jinja/--no-jinja`, ...) and a field in the web form.

## Commands

```
llama-helper [--config PATH] [--runner native|docker|podman] COMMAND
  init    [--models-dir D] [--runner R]
  list    [--json] [--favorites]
  fav | unfav LABEL                             star a model; favorites come first in the web UI
  start   LABEL [--port N] [--no-wait] [--foreground] [--replace | --alongside]
  stop    [LABEL] [--timeout S]
  bench   LABEL [--sweep FIELD=V1,V2 ...] [--temp T1,T2] [--prompts qa,code,prose] [--max-tokens N] [--replace | --alongside]
  status  [--json] [--clear]
  logs    LABEL [-n N] [-f]
  add     FILE [--label L] [--force] [--<field> V ...] [--extra-args "..."]
  rm      LABEL [--purge]                       --purge also deletes the .gguf (all shards) if unused elsewhere
  pull    REPO_ID FILENAME [--label L] [--<field> V ...]
  refresh [--force]                             fetch Hugging Face metadata for models with hf_repo
  find-repo LABEL [--yes] | --all               find the repo a .gguf came from and set hf_repo
  defaults show | set [--<field> V ...] [--unset FIELD]
  migrate [--write] [--all]
  config  path | show
  horde   start LABEL [--no-wait] [--replace | --alongside]   serve a model on the AI Horde with KoboldCpp
  horde   name LABEL                            the model's AI Horde name and size
  horde   worker [NAME]                         your worker on the AI Horde (default: horde.worker_name)
  horde   demand [-n N]                         text models with the most queued work
  horde   stats [--period day|month|total] [-n N]   text models by requests served, with workers serving them
  horde   rename NEW [--worker OLD]             rename a worker (default: horde.worker_name), keeping its stats
  horde   delete NAME [--yes]                   delete a worker and its stats (earned kudos stay)
  web     [--host H] [--port N]
```

`start` runs the server detached, logs to `$XDG_STATE_HOME/llama-server-helper/logs/<label>.log`
and waits until `/health` answers. State lives in `instances/<label>.json` next to the logs, so the
CLI and the web UI always agree, even after restarting either. Starting a model while another runs
asks first, showing the new model's weight size and the GPU's free memory (from `nvidia-smi` when
available): stop the running model and start this one, or, when the ports differ, start alongside.
In scripts, pass `--replace` or `--alongside`.

A model that exits before becoming healthy stays listed by `status` (and on its card in the web
UI) with its last log lines until it is started again or cleared with `status --clear`.

`bench` measures generation speed. It starts the model, waits for `/health`, sends a warm-up request and
then each built-in prompt (`qa`, `code`, `prose`) at each `--temp` (default: the model's own) with
`seed: 1`, prints tokens per second and draft acceptance, and stops the model. Each `--sweep` lists values
to try for one model field, and every combination of the sweeps is one run. The values apply in memory
only, so the model's YAML is not changed. `none` unsets a field; a run without `spec_type` also drops
`spec_draft_model` and `spec_draft_n_max`. The first line compares no drafter with a drafter at n_max 4; the
second compares three draft lengths on prose:

```bash
llama-helper bench my-model --sweep spec_type=none,draft-dflash2 --sweep spec_draft_n_max=4 --temp 1.0
llama-helper bench my-model --sweep spec_draft_n_max=2,4,8 --prompts prose --temp 0,1.0
```

`pull` downloads with `huggingface_hub` (resume and `HF_TOKEN` supported) into `models_dir` and
registers the file. Naming any shard of a sharded model (`...-00001-of-00003.gguf`) downloads all
shards and registers the first.

## AI Horde

`llama-helper horde start LABEL` (or the Horde button on a card) serves a model on the
[AI Horde](https://aihorde.net) with [KoboldCpp](https://github.com/LostRuins/koboldcpp)'s built-in
Horde worker, instead of llama-server. KoboldCpp is used because the Horde only trusts a short
list of workers; others get a third of the kudos and are skipped by most requests. Plain `start` keeps
using llama-server; the same model entry serves both.

```yaml
horde:
  worker_name: my-worker              # required
  koboldcpp: ~/bin/koboldcpp-linux-x64  # the native binary (default: koboldcpp in PATH)
  koboldcpp_args: ["--usecuda"]       # extra KoboldCpp flags, one per item, or one string: "--usecuda --foo 1"
  max_length: 512                     # --hordegenlen: max tokens per job
  max_context_length: 0               # --hordemaxctx: 0 is the model's context
  stop_grace: 600                     # max seconds stop waits for the current job
  models: {}                          # label -> Horde model name, when the lookup below fails
```

The API key is read from `AI_HORDE_API_KEY`, in the environment or in `.env` (see Config). It is
handed to KoboldCpp in `$XDG_STATE_HOME/llama-server-helper/horde-key.kcpps` (mode 600, removed on
stop), so it never shows in the command line, `ps`, state files or the web UI.

The model is advertised under its name in the
[Horde text model reference](https://github.com/Haidra-Org/AI-Horde-text-model-reference), so the
Horde knows its size. The name is looked up from the model's `hf_repo` (without `-GGUF`) and, when
that repo is a quantization, the repo it quantizes; fine-tunes and merges are never reported under
their base model's name. The match is passed as `--hordemodelname koboldcpp/<model_name>`. A model
that isn't in the reference is refused: add it to the reference, or name it with `horde.models`.
`llama-helper horde name LABEL` shows what would be used. The reference is cached in `horde-models.json` and refreshed daily.

Model settings are translated to KoboldCpp flags: `ctx_size`, `n_gpu_layers`, `fit: on`,
`batch_size`, `threads`, `main_gpu`, `tensor_split`, `cache_type_k` (as `--quantkv`), `no_mmap`,
`mlock`, `jinja`, `mmproj` and `lora`. The others (samplers, which Horde jobs bring themselves,
`parallel`, `extra_args`…) are listed as ignored when it starts.

KoboldCpp runs as a normal instance on the model's port: `status`, `logs`, `stop` and the card's
Stop button work as usual. Starting takes the worker out of maintenance; stopping puts it back,
waits until KoboldCpp reports it is idle (its current job finished; at most `stop_grace` seconds,
Ctrl-C stops waiting), then stops KoboldCpp. In maintenance the Horde hands it no new jobs.

## Runners

| Runner   | Command            | GPU flag (configurable via `gpu_args`) | Model path                     |
|----------|--------------------|----------------------------------------|--------------------------------|
| `native` | `llama-server ...` | none                                   | `models_dir/file.gguf`         |
| `docker` | `docker run ...`   | `--gpus all`                           | `container_models_dir/file.gguf` |
| `podman` | `podman run ...`   | `--device nvidia.com/gpu=all`          | `container_models_dir/file.gguf` |

Override per invocation with `--runner`. `start --foreground` runs attached without a state file.

## Web UI

`llama-helper web` serves a page listing every model with its parameters and Start / Stop / Logs /
Command / Edit buttons; Delete is on the Edit page. A running model shows a link to llama-server's own UI and its
OpenAI-compatible base URL; a crashed one shows its log tail. When a running model's config no longer
matches the command it was started with (edited params, defaults or settings), its card shows a Reload
button that restarts it with the new config. Other pages: Add (with a picker of
discovered files), Pull from Hugging Face (lists the repo's GGUF files, shows progress) and
Defaults (edits `model_defaults.yaml`).

It runs on gunicorn (one process, 32 threads), so it works on Linux and macOS but not Windows.

The web UI has no login: anyone who can reach it can start, stop, edit and delete models. It listens on
`127.0.0.1` by default; only use `--host 0.0.0.0` on a network you trust. Changes must come from its own
pages: every POST needs the token those pages carry (a new one each time the UI starts, so reload open
tabs after a restart), and a request whose `Origin` or `Referer` names another site is refused. This
keeps a web page you visit from driving the UI through your browser.

Parameter count, quantization, training context and disk size are read from each GGUF header
(cached in `$XDG_STATE_HOME/llama-server-helper/gguf-cache.json`), falling back to the filename.
For models with an `hf_repo`, the family comes from the repo's `base_model` instead, so every
uploader's quantization of a model lands in the same family; the repo's task (`pipeline_tag`) and
tags become extra filters. Hugging Face data is fetched on `pull`, by `llama-helper refresh` or the
page's "Refresh HF metadata" button, and cached in `hf-cache.json`; pages never wait on the network.

For a file without `hf_repo`, "Find HF repo" on its Edit page (or `llama-helper find-repo LABEL`) searches
Hugging Face for GGUF repos containing a file with the same name and keeps those with the same size.
If several remain, the local file's SHA-256 (cached in `hash-cache.json`) is compared with each
repo's. A unique match is offered for confirmation and written to the model's `models.d` file.
`find-repo --all` processes every model without `hf_repo` and only writes unique verified matches. The main page can filter by family, size bucket, quantization, tags and maximum disk size,
sort by parameters or disk size, and group cards by family. Filters are kept in the URL.
The star on each card marks a favorite: favorites come first, and "★ only" shows just them. Stars
are kept in `favorites.yaml` next to `config.yaml`. Models whose `.gguf` is missing are listed at the bottom
instead of as cards.

## Upgrading from the v1 config

```bash
llama-helper migrate           # preview the converted files
llama-helper migrate --write   # apply: config.yaml -> config.yaml.bak, new config.yaml + models.d/*.yaml
```

The `defaults:` block is flattened to the top level (`host_model_path` → `models_dir`, `model_dir` →
`container_models_dir`, `llama_server_path` → `llama_server`). Each model becomes a `models.d` file:
`model` → `file`, and the `params` string is parsed into the structured fields above, with anything
unknown kept in `extra_args`. Models whose `.gguf` is no longer in `models_dir` are skipped and
listed (pass `--all` to migrate them too); they remain in `config.yaml.bak`. The loader refuses the
old format and points at this command.

## Development

```bash
uv run pytest
```

Tests use a fake `llama-server` (`tests/fake_llama_server.py`), so no GPU or network is needed.

## License

Copyright (C) 2026 Brioch. Licensed under the [GNU Affero General Public License v3.0 or later](LICENSE).
If you run a modified version for others, including over a network, you must offer them its source
under the same license. For use under other terms, contact the author.
