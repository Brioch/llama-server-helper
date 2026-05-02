#!/usr/bin/env python3
"""Web UI to manage llama-server instances."""

import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.request
import urllib.error
import yaml
from pathlib import Path

from flask import Flask, jsonify, render_template_string, request

app = Flask(__name__)

SCRIPT_DIR = Path(__file__).resolve().parent
LLAMA_SCRIPT = SCRIPT_DIR / "llama-server.py"

process = None
process_group = None
running_label = None

hf_cache = {}
HF_CACHE_TTL = 86400


def fetch_hf_description(repo_id):
    if not repo_id:
        return ""
    now = time.time()
    if repo_id in hf_cache and now - hf_cache[repo_id]["ts"] < HF_CACHE_TTL:
        return hf_cache[repo_id]["desc"]
    try:
        url = f"https://huggingface.co/api/models/{repo_id}"
        req = urllib.request.Request(url, headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read())
        # Try the JSON API description first
        desc = data.get("description", "")
        if desc:
            hf_cache[repo_id] = {"desc": desc, "ts": now}
            return desc
        # Fall back to model card README.md
        model_id = data.get("id", repo_id)
        raw_url = f"https://huggingface.co/{model_id}/raw/main/README.md"
        with urllib.request.urlopen(raw_url, timeout=10) as resp:
            md = resp.read().decode("utf-8", errors="ignore")
        # Strip YAML frontmatter
        if md.startswith("---"):
            parts = md.split("---", 2)
            if len(parts) >= 3:
                md = parts[2]
        # Extract first meaningful paragraph, skipping badges/images/headings
        lines = md.strip().split("\n")
        paragraph = []
        for line in lines:
            line = line.strip()
            if not line:
                continue
            if line.startswith("#") or line.startswith("```"):
                continue
            # Skip image badges and markdown links with images
            if "![alt]" in line or "![alt text]" in line:
                continue
            if line.startswith("<img") or line.startswith("<a href") and "img" in line:
                continue
            # Strip markdown images and links, keep text
            cleaned = line
            cleaned = re.sub(r"!\[.*?\]\(.*?\)", "", cleaned)
            cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", cleaned)
            cleaned = re.sub(r"<[^>]+>", "", cleaned)
            cleaned = cleaned.strip()
            if not cleaned:
                continue
            paragraph.append(cleaned)
            if len(cleaned) > 100:
                break
        desc = " ".join(paragraph)[:500]
        hf_cache[repo_id] = {"desc": desc, "ts": now}
        return desc
    except Exception:
        return ""


def save_hf_description(label, description):
    config_path = Path(os.path.expanduser("~/.config/llama-server-helper/config.yaml"))
    if not config_path.exists():
        return
    try:
        with open(config_path) as f:
            config = yaml.safe_load(f) or {}
        for m in config.get("models", []):
            if m.get("label") == label:
                m["description"] = description
                break
        with open(config_path, "w") as f:
            yaml.dump(config, f, default_flow_style=False, sort_keys=False)
    except Exception:
        pass


HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Llama Server Helper</title>
<style>
  :root {
    --bg: #0f1117;
    --surface: #1a1d27;
    --border: #2a2d3a;
    --text: #e4e4e7;
    --text-dim: #9ca3af;
    --accent: #6366f1;
    --accent-hover: #818cf8;
    --danger: #ef4444;
    --danger-hover: #f87171;
    --success: #22c55e;
    --success-bg: #22c55e20;
  }
  * { margin: 0; padding: 0; box-sizing: border-box; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    min-height: 100vh;
  }
  header {
    background: var(--surface);
    border-bottom: 1px solid var(--border);
    padding: 1rem 2rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
  }
  header h1 { font-size: 1.25rem; font-weight: 600; }
  #status-badge {
    padding: 0.3rem 0.75rem;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 500;
    background: var(--surface);
    border: 1px solid var(--border);
    color: var(--text-dim);
  }
 
  main { max-width: 960px; margin: 0 auto; padding: 2rem 1rem; }
  #models { display: flex; flex-direction: column; gap: 1rem; }
  .model-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 1.25rem 1.5rem;
    transition: border-color 0.2s;
  }
  .model-card:hover { border-color: var(--accent); }
  .model-card.active { border-color: var(--success); }
  .model-header {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 1rem;
    margin-bottom: 0.75rem;
  }
  .model-label {
    font-size: 1.1rem;
    font-weight: 600;
  }
  .model-model {
    font-size: 0.85rem;
    color: var(--text-dim);
    font-family: monospace;
    margin-top: 0.2rem;
  }
  .running-badge {
    display: inline-block;
    background: var(--success-bg);
    border: 1px solid var(--success);
    color: var(--success);
    font-size: 0.65rem;
    padding: 0.1rem 0.45rem;
    border-radius: 999px;
    margin-left: 0.5rem;
    vertical-align: middle;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.03em;
  }
  .model-desc {
    color: var(--text-dim);
    font-size: 0.9rem;
    line-height: 1.5;
    margin-bottom: 0.75rem;
  }
  .model-params {
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 0.6rem 0.8rem;
    font-size: 0.78rem;
    font-family: monospace;
    color: var(--text-dim);
    word-break: break-all;
    margin-bottom: 1rem;
  }
  .btn {
    border: none;
    padding: 0.5rem 1.25rem;
    border-radius: 6px;
    font-size: 0.85rem;
    font-weight: 500;
    cursor: pointer;
    transition: background 0.15s;
  }
  .btn:disabled { opacity: 0.4; cursor: not-allowed; }
  .btn-start {
    background: var(--accent);
    color: white;
  }
  .btn-start:hover:not(:disabled) { background: var(--accent-hover); }
  .btn-stop {
    background: var(--danger);
    color: white;
  }
  .btn-stop:hover:not(:disabled) { background: var(--danger-hover); }
  #loading {
    text-align: center;
    padding: 3rem;
    color: var(--text-dim);
  }
  #error-msg {
    text-align: center;
    padding: 1rem;
    color: var(--danger);
  }
</style>
</head>
<body>
<header>
  <h1>llama-server-helper</h1>
  <span id="status-badge">Idle</span>
</header>
<main>
  <div id="loading">Loading models...</div>
  <div id="error-msg"></div>
  <div id="models"></div>
</main>

<script>
let currentLabel = null;

async function fetchModels() {
  try {
    const res = await fetch('/api/models');
    const data = await res.json();
    const container = document.getElementById('models');
    const loading = document.getElementById('loading');
    loading.style.display = 'none';

    if (!data.models || data.models.length === 0) {
      document.getElementById('error-msg').textContent = 'No models configured.';
      return;
    }

    container.innerHTML = data.models.map(m => `
        <div class="model-card" id="card-${m.label}">
          <div class="model-header">
            <div>
              <div class="model-label">${escapeHtml(m.label)}<span class="running-badge" id="badge-${m.label}" style="display:none">Running</span></div>
              <div class="model-model">${escapeHtml(m.model)}</div>
            </div>
            <button class="btn btn-start" id="btn-${m.label}" onclick="startModel('${m.label}')">Start</button>
          </div>
          <div class="model-desc" id="desc-${m.label}">${m.description ? escapeHtml(m.description) : (m.hf_repo ? '<em>Loading description...</em>' : '')}</div>
          ${m.params ? `<div class="model-params">${escapeHtml(m.params)}</div>` : ''}
        </div>`).join('');

  if (data.models) {
    data.models.filter(m => m.hf_repo && !m.description).forEach(m => {
      fetch('/api/hf-desc?repo=' + encodeURIComponent(m.hf_repo) + '&label=' + encodeURIComponent(m.label))
        .then(r => r.json())
        .then(d => {
          const el = document.getElementById('desc-' + m.label);
          if (el && d.description) {
            el.textContent = d.description;
          } else if (el) {
            el.textContent = '';
            el.style.display = 'none';
          }
        })
        .catch(() => {});
    });
  }

  if (data.running && data.running_label) {
    currentLabel = data.running_label;
    setRunningState(true, data.running_label);
  }
  } catch (err) {
    document.getElementById('loading').style.display = 'none';
    document.getElementById('error-msg').textContent = 'Failed to load models: ' + err.message;
  }
}

async function startModel(label) {
  const btn = document.getElementById('btn-' + label);
  btn.disabled = true;
  btn.textContent = 'Starting...';

  try {
    const res = await fetch('/api/start', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ label })
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Failed to start');
    currentLabel = label;
    setRunningState(true, label);
  } catch (err) {
    btn.disabled = false;
    btn.textContent = 'Start';
    alert('Error: ' + err.message);
  }
}

async function stopModel() {
  const label = currentLabel;
  try {
    const res = await fetch('/api/stop', { method: 'POST' });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Failed to stop');
    currentLabel = null;
    setRunningState(false, label);
  } catch (err) {
    alert('Error: ' + err.message);
  }
}

function setRunningState(running, label) {
  const header = document.querySelector('header');
  const badge = document.getElementById('status-badge');
  document.querySelectorAll('.model-card').forEach(card => {
    card.classList.toggle('active', running);
  });

  const runningBadge = document.getElementById('badge-' + label);
  if (runningBadge) runningBadge.style.display = running ? 'inline-block' : 'none';

  if (running) {
    if (badge && badge.tagName === 'BUTTON') {
      badge.remove();
    }
    const stopBtn = document.createElement('button');
    stopBtn.id = 'status-badge';
    stopBtn.className = 'btn btn-stop';
    stopBtn.textContent = 'Stop ' + label;
    stopBtn.onclick = stopModel;
    if (badge) badge.replaceWith(stopBtn);
    else header.appendChild(stopBtn);
  } else {
    if (badge) {
      const idleBadge = document.createElement('span');
      idleBadge.id = 'status-badge';
      idleBadge.textContent = 'Idle';
      badge.replaceWith(idleBadge);
    }
  }

  document.querySelectorAll('.btn-start').forEach(btn => {
    btn.disabled = running;
    btn.textContent = running ? 'Running' : 'Start';
  });
}

function escapeHtml(str) {
  const div = document.createElement('div');
  div.textContent = str;
  return div.innerHTML;
}

fetchModels();
</script>
</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(HTML)


@app.route("/api/status")
def api_status():
    global running_label
    if process is not None and process.poll() is None:
        return jsonify({"running": True, "label": running_label})
    return jsonify({"running": False, "label": ""})


@app.route("/api/models")
def api_models():
    global process, process_group, running_label
    try:
        result = subprocess.run(
            [sys.executable, str(LLAMA_SCRIPT), "--json"],
            capture_output=True, text=True, timeout=10
        )
        if result.returncode != 0:
            return jsonify({"error": result.stderr.strip()}), 500
        data = eval(result.stdout.strip())
        if process is not None and process.poll() is None:
            data["running"] = True
            data["running_label"] = running_label
        else:
            process = None
            process_group = None
            running_label = None
            data["running"] = False
            data["running_label"] = ""
        return jsonify(data)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/start", methods=["POST"])
def api_start():
    global process, process_group, running_label
    if process is not None and process.poll() is None:
        return jsonify({"error": "Server already running"}), 409
    if process is not None:
        process = None
        process_group = None

    data = request.get_json() or {}
    label = data.get("label")
    if not label:
        return jsonify({"error": "Missing label"}), 400

    process = subprocess.Popen(
        [sys.executable, str(LLAMA_SCRIPT), label],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    process_group = os.getpgid(process.pid)
    running_label = label
    return jsonify({"status": "started", "label": label})


@app.route("/api/hf-desc")
def api_hf_desc():
    repo = request.args.get("repo", "")
    label = request.args.get("label", "")
    desc = fetch_hf_description(repo)
    if desc and label:
        save_hf_description(label, desc)
    return jsonify({"description": desc})


@app.route("/api/stop", methods=["POST"])
def api_stop():
    global process, process_group, running_label
    if process is None:
        return jsonify({"error": "Nothing running"}), 400

    if process.poll() is not None:
        process = None
        process_group = None
        running_label = None
        return jsonify({"status": "stopped"})

    try:
        if process_group:
            try:
                os.killpg(process_group, signal.SIGTERM)
            except ProcessLookupError:
                pass
        else:
            process.send_signal(signal.SIGTERM)
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        try:
            if process_group:
                os.killpg(process_group, signal.SIGKILL)
            else:
                process.kill()
        except ProcessLookupError:
            pass
        process.wait()
    finally:
        process = None
        process_group = None
        running_label = None

    return jsonify({"status": "stopped"})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
