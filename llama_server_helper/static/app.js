'use strict';

const msg = document.getElementById('msg');

function showMsg(text) {
  msg.textContent = text;
  msg.hidden = !text;
}

async function api(path, body) {
  const res = await fetch(path, body === undefined ? {} : {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || res.statusText);
  return data;
}

function applyStatus(data) {
  const byLabel = Object.fromEntries(data.instances.map(i => [i.label, i]));
  const exited = Object.fromEntries((data.exited || []).map(e => [e.label, e]));
  const badge = document.getElementById('status-badge');
  const names = data.instances.map(i => `${i.label}:${i.port} ${i.state}`);
  badge.textContent = names.length ? names.join(' · ') : 'Idle';
  badge.classList.toggle('on', names.length > 0);
  document.querySelectorAll('.model-card').forEach(card => {
    const label = card.dataset.label;
    const inst = byLabel[label];
    const state = card.querySelector('[data-role=state]');
    state.hidden = !inst;
    state.textContent = inst ? inst.state : '';
    card.classList.toggle('active', !!inst);
    card.querySelector('[data-action=start]').disabled = !!inst;
    card.querySelector('[data-action=stop]').hidden = !inst;

    const links = card.querySelector('[data-role=links]');
    const running = inst && inst.state === 'running';
    links.hidden = !running;
    if (running) {
      const base = `http://${location.hostname}:${inst.port}`;
      links.querySelector('[data-role=open]').href = base + '/';
      links.querySelector('[data-role=base-url]').textContent = base + '/v1';
    }

    const crash = card.querySelector('[data-role=crash]');
    const ex = exited[label];
    crash.hidden = !ex;
    if (ex) {
      crash.querySelector('[data-role=crash-text]').textContent = `exited at ${ex.exited_at} · log: ${ex.log}`;
      crash.querySelector('[data-role=crash-log]').textContent = ex.log_tail || '(empty log)';
    }
  });
}

async function poll() {
  try { applyStatus(await api('/api/status')); } catch (e) { /* server away; keep last state */ }
}

const logTimers = new Map();

async function refreshLog(card) {
  const label = card.dataset.label;
  const pre = card.querySelector('[data-role=log]');
  const res = await fetch(`/api/logs/${encodeURIComponent(label)}?n=200`);
  pre.textContent = await res.text();
  pre.scrollTop = pre.scrollHeight;
}

function toggleLog(card) {
  const pre = card.querySelector('[data-role=log]');
  const label = card.dataset.label;
  if (logTimers.has(label)) {
    clearInterval(logTimers.get(label));
    logTimers.delete(label);
    pre.hidden = true;
    return;
  }
  pre.hidden = false;
  refreshLog(card);
  logTimers.set(label, setInterval(() => refreshLog(card), 3000));
}

async function toggleCommand(card) {
  const pre = card.querySelector('[data-role=command]');
  if (!pre.hidden) { pre.hidden = true; return; }
  pre.hidden = false;
  pre.textContent = 'loading…';
  try {
    const d = await api(`/api/command/${encodeURIComponent(card.dataset.label)}`);
    const inh = Object.entries(d.inherited).map(([k, v]) => `${k}=${v}`).join(', ') || 'none';
    pre.textContent = `${d.command}\n\ninherited from model_defaults: ${inh}`;
  } catch (err) {
    pre.textContent = `error: ${err.message}`;
  }
}

document.addEventListener('click', async e => {
  const btn = e.target.closest('button[data-action]');
  if (!btn) return;
  const card = btn.closest('.model-card');
  const label = btn.dataset.label || card.dataset.label;
  const action = btn.dataset.action;
  showMsg('');
  try {
    if (action === 'start') {
      btn.disabled = true;
      await api('/api/start', {label});
    } else if (action === 'stop') {
      btn.disabled = true;
      await api('/api/stop', {label});
      btn.disabled = false;
    } else if (action === 'dismiss') {
      await api('/api/dismiss', {label});
    } else if (action === 'delete') {
      let purge;
      if (btn.dataset.purgeOnly) {
        if (!confirm(`Delete the file ${btn.dataset.file} from disk? This cannot be undone.`)) return;
        purge = true;
      } else {
        if (!confirm(`Delete models.d/${label}.yaml?`)) return;
        purge = !!btn.dataset.file && confirm(`Also delete the file ${btn.dataset.file} from disk? This cannot be undone.`);
      }
      await api(`/api/models/${encodeURIComponent(label)}/delete`, {purge});
      location.reload();
      return;
    } else if (action === 'logs') {
      toggleLog(card);
      return;
    } else if (action === 'command') {
      toggleCommand(card);
      return;
    } else if (action === 'copy') {
      const text = card.querySelector('[data-role=base-url]').textContent;
      try { await navigator.clipboard.writeText(text); btn.textContent = 'Copied'; }
      catch (err) { showMsg('copy failed: ' + err.message); }
      setTimeout(() => { btn.textContent = 'Copy'; }, 1500);
      return;
    }
  } catch (err) {
    showMsg(err.message);
    btn.disabled = false;
  }
  poll();
});

if (document.getElementById('models')) {
  poll();
  setInterval(poll, 3000);
}

const job = document.getElementById('job');
if (job) {
  const bar = job.querySelector('[data-role=bar]');
  const text = job.querySelector('[data-role=text]');
  const fmt = b => (b / 1048576).toFixed(0) + ' MiB';
  const tick = async () => {
    try {
      const j = await api(`/api/jobs/${encodeURIComponent(job.dataset.job)}`);
      if (j.total) bar.value = 100 * j.done / j.total;
      if (j.state === 'running') {
        text.textContent = j.total ? `${fmt(j.done)} / ${fmt(j.total)}` : 'downloading…';
        setTimeout(tick, 1000);
      } else if (j.state === 'done') {
        bar.value = 100;
        text.textContent = `done: ${j.path}`;
      } else {
        text.textContent = `error: ${j.error}`;
      }
    } catch (err) {
      text.textContent = err.message;
    }
  };
  tick();
}

const listBtn = document.getElementById('list-files');
if (listBtn) {
  const pick = document.getElementById('file-pick');
  const fmt = b => b >= 1073741824 ? (b / 1073741824).toFixed(1) + ' GiB' : (b / 1048576).toFixed(0) + ' MiB';
  listBtn.addEventListener('click', async () => {
    const repo = document.getElementById('repo-id').value.trim();
    if (!repo) return;
    listBtn.disabled = true;
    listBtn.textContent = 'Listing…';
    showMsg('');
    try {
      const d = await api(`/api/hf/files?repo=${encodeURIComponent(repo)}`);
      pick.replaceChildren();
      const first = document.createElement('option');
      first.value = '';
      first.textContent = d.files.length ? `${d.files.length} .gguf file(s)` : 'no .gguf files in this repo';
      pick.appendChild(first);
      for (const f of d.files) {
        const o = document.createElement('option');
        o.value = f.path;
        o.textContent = `${f.path}  (${fmt(f.size)}${f.shards > 1 ? `, ${f.shards} shards` : ''})`;
        pick.appendChild(o);
      }
      document.getElementById('pick-label').hidden = false;
    } catch (err) {
      showMsg(err.message);
    }
    listBtn.disabled = false;
    listBtn.textContent = 'List files';
  });
  pick.addEventListener('change', () => {
    if (!pick.value) return;
    document.getElementById('filename').value = pick.value;
    const label = document.querySelector('input[name=label]');
    if (label && !label.value) {
      label.value = pick.value.split('/').pop().replace(/-\d{5}-of-\d{5}\.gguf$/, '').replace(/\.gguf$/, '').replace(/[^A-Za-z0-9._-]/g, '_');
    }
  });
}
