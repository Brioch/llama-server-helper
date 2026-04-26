#!/bin/bash

CONFIG_FILE="$HOME/.config/llama-server-helper/config.yaml"

# --- Configuration ---
MODEL_DIR="/models"
PORT=8001
CONTAINER_NAME="llamacpp"
IMAGE="ghcr.io/ggml-org/llama.cpp:server-cuda13"
HOST_MODEL_PATH="~/models"

# --- YAML Helpers (uses python3 + PyYAML) ---
_yaml() {
    python3 -c "
import yaml, sys
with open(sys.argv[1]) as f:
    data = yaml.safe_load(f)
models = data.get('models', [])
print('\n'.join(m['label'] for m in models))
" "$CONFIG_FILE"
}

_model_for() {
    local label="$1"
    python3 -c "
import yaml, sys
with open(sys.argv[1]) as f:
    data = yaml.safe_load(f)
for m in data.get('models', []):
    if m['label'] == sys.argv[2]:
        print(m['model'])
        break
" "$CONFIG_FILE" "$label"
}

_params_for() {
    local label="$1"
    python3 -c "
import yaml, sys
with open(sys.argv[1]) as f:
    data = yaml.safe_load(f)
for m in data.get('models', []):
    if m['label'] == sys.argv[2]:
        print(m.get('params', ''))
        break
" "$CONFIG_FILE" "$label"
}

# --- Server Runner Function ---
run_llama_server() {
    local label="$1"

    local model_file="$(_model_for "$label")"
    if [[ -z "$model_file" ]]; then
        echo "Error: Unknown model label '$label'."
        echo "Available labels:"
        _yaml | sed 's/^/  /'
        exit 1
    fi

    local params="$(_params_for "$label")"

    echo "🚀 Launching [$label] $model_file with its optimized parameters..."

    podman run \
        --name "${CONTAINER_NAME}" \
        -p "${PORT}:${PORT}" \
        --rm \
        --pull=newer \
        -v "${HOST_MODEL_PATH}:${MODEL_DIR}" \
        --device nvidia.com/gpu=all \
        "${IMAGE}" \
        --port "${PORT}" \
        -m "${MODEL_DIR}/${model_file}" \
        --host 0.0.0.0 \
        -fit on \
        --jinja \
        ${params}
}

# --- CLI Logic ---
list_models() {
    echo "📂 Available Models:"
    echo "--------------------------------"
    python3 -c "
import yaml, sys
with open(sys.argv[1]) as f:
    data = yaml.safe_load(f)
for m in data.get('models', []):
    print(f'  {m[\"label\"]:20s} → {m[\"model\"]}')
" "$CONFIG_FILE"
    echo ""
    echo "Usage: $0 <label>"
}

# If no argument provided OR --help is passed, show the list and exit
if [[ $# -eq 0 ]] || [[ "$1" == "--help" ]] || [[ "$1" == "-h" ]]; then
    list_models
    exit 0
fi

SELECTED_LABEL="$1"

# Run it
run_llama_server "$SELECTED_LABEL"
