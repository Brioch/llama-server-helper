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
  const badge = document.getElementById('status-badge');
  const names = data.instances.map(i => `${i.label}:${i.port} ${i.state}`);
  badge.textContent = names.length ? names.join(' · ') : 'Idle';
  badge.classList.toggle('on', names.length > 0);
  document.querySelectorAll('.model-card').forEach(card => {
    const inst = byLabel[card.dataset.label];
    const state = card.querySelector('[data-role=state]');
    state.hidden = !inst;
    state.textContent = inst ? inst.state : '';
    card.classList.toggle('active', !!inst);
    const start = card.querySelector('[data-action=start]');
    start.disabled = !!inst;
    card.querySelector('[data-action=stop]').hidden = !inst;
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

document.addEventListener('click', async e => {
  const btn = e.target.closest('button[data-action]');
  if (!btn) return;
  const card = btn.closest('.model-card');
  const label = card.dataset.label;
  showMsg('');
  try {
    if (btn.dataset.action === 'start') {
      btn.disabled = true;
      await api('/api/start', {label});
    } else if (btn.dataset.action === 'stop') {
      btn.disabled = true;
      await api('/api/stop', {label});
      btn.disabled = false;
    } else if (btn.dataset.action === 'logs') {
      toggleLog(card);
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
