'use strict';

const msg = document.getElementById('msg');

function showMsg(text) {
  msg.textContent = text;
  msg.hidden = !text;
}

async function api(path, body) {
  const res = await fetch(path, body === undefined ? {} : {
    method: 'POST', body: JSON.stringify(body),
    headers: {'Content-Type': 'application/json', 'X-CSRF-Token': document.querySelector('meta[name="csrf-token"]').content},
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const err = new Error(data.error || res.statusText);
    err.data = data;
    throw err;
  }
  return data;
}

function applyStatus(data) {
  const byLabel = Object.fromEntries(data.instances.map(i => [i.label, i]));
  const exited = Object.fromEntries((data.exited || []).map(e => [e.label, e]));
  const badge = document.getElementById('status-badge');
  badge.replaceChildren(...data.instances.flatMap((i, n) => {
    const base = `http://${location.hostname}:${i.port}`;
    const props = {textContent: `${i.label} · ${i.state}`, title: `API: ${base}/v1`};
    const ui = base + (i.engine === 'koboldcpp' ? '/lcpp/' : '/');  // KoboldCpp serves the llama.cpp UI under /lcpp/
    const item = i.state === 'running'
      ? el('a', {...props, href: ui, target: '_blank', rel: 'noopener', title: `Click to open llama-ui · API: ${base}/v1`})
      : el('span', props);
    return n ? [', ', item] : [item];
  }));
  if (!data.instances.length) badge.textContent = 'Idle';
  badge.classList.toggle('on', data.instances.length > 0);
  document.querySelectorAll('.model-card').forEach(card => {
    const label = card.dataset.label;
    const inst = byLabel[label];
    const state = card.querySelector('[data-role=state]');
    state.hidden = !inst;
    state.textContent = inst ? (inst.engine === 'koboldcpp' ? `horde · ${inst.state}` : inst.state) : '';
    card.classList.toggle('active', !!inst);
    card.querySelectorAll('[data-action=start]').forEach(b => { b.disabled = !!inst; });  // LoRA adapter cards have no Start
    card.querySelector('[data-action=stop]').hidden = !inst;
    card.querySelector('[data-action=reload]').hidden = !(inst && inst.config_changed);

    const links = card.querySelector('[data-role=links]');
    const running = inst && inst.state === 'running';
    links.hidden = !running;
    if (running) {
      const base = `http://${location.hostname}:${inst.port}`;
      const kcpp = inst.engine === 'koboldcpp';
      links.querySelector('[data-role=open]').href = base + (kcpp ? '/lcpp/' : '/');
      const lite = links.querySelector('[data-role=open-lite]');
      lite.hidden = !kcpp;
      lite.href = base + '/';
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

const logStreams = new Map();

// Follows the log over server-sent events: the last lines first, then new lines as they are written.
function toggleLog(card) {
  const pre = card.querySelector('[data-role=log]');
  const label = card.dataset.label;
  if (logStreams.has(label)) {
    logStreams.get(label).close();
    logStreams.delete(label);
    pre.hidden = true;
    return;
  }
  pre.hidden = false;
  pre.textContent = '';
  const events = new EventSource(`/api/logs/${encodeURIComponent(label)}/events`);
  events.onmessage = e => {
    const d = JSON.parse(e.data);
    pre.textContent = (d.reset ? d.text : pre.textContent + d.text).split('\n').slice(-1000).join('\n');
    pre.scrollTop = pre.scrollHeight;
  };
  logStreams.set(label, events);
}

// Resolves with a job's final state; onUpdate gets each progress event before that.
function followJob(jobId, onUpdate) {
  return new Promise((resolve, reject) => {
    const events = new EventSource(`/api/jobs/${encodeURIComponent(jobId)}/events`);
    events.onmessage = e => {
      const j = JSON.parse(e.data);
      if (j.state === 'running') { onUpdate(j); return; }
      events.close();
      resolve(j);
    };
    events.onerror = () => { events.close(); reject(new Error('lost the connection to the server')); };
  });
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

function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
}

const gib = b => (b / 1073741824).toFixed(1) + ' GiB';

function renderFind(panel, r, jobId) {
  let head;
  if (r.best) head = `Match: ${r.best} (verified by ${r.verified === 'sha256' ? 'SHA-256' : 'name and size'})`;
  else if (r.matches.some(m => m.size_match)) head = 'Several repos have this exact file. Pick the one you downloaded from:';
  else if (r.matches.length) head = 'Same filename found, but no size matches your file (different upload or version):';
  else head = `No repo has a file named ${r.file}. Searched: ${r.queries.join(', ')}`;
  const rows = r.matches.map(m => {
    const checks = [m.size_match ? 'size ✓' : `size ✗ (${gib(m.size || 0)})`];
    if (m.hash_match !== null) checks.push(m.hash_match ? 'sha256 ✓' : 'sha256 ✗');
    const link = el('a', {href: `https://huggingface.co/${m.repo}`, target: '_blank', rel: 'noopener', textContent: m.repo});
    const use = el('button', {className: 'btn btn-ghost btn-small', type: 'button', textContent: m.repo === r.best ? 'Use (recommended)' : 'Use'});
    use.dataset.action = 'use-repo';
    use.dataset.repo = m.repo;
    return el('tr', {className: m.repo === r.best ? 'best' : ''},
      el('td', {}, link), el('td', {textContent: checks.join(', ')}),
      el('td', {textContent: `${m.downloads || 0} downloads`}), el('td', {}, use));
  });
  panel.replaceChildren(el('div', {className: 'find-head'}, el('span', {textContent: head}), closeButton(jobId)));
  if (rows.length) panel.append(el('table', {className: 'table find-table'}, el('tbody', {}, ...rows)));
}

function closeButton(jobId) {
  const close = el('button', {className: 'btn btn-ghost btn-small', type: 'button', textContent: 'Close'});
  close.dataset.action = 'close-find';
  close.dataset.job = jobId;
  return close;
}

const cardFor = label => [...document.querySelectorAll('.model-card, .model-tools')].find(c => c.dataset.label === label);
const tracking = new Set();

// Follows one search job until it ends. Survives page reloads: on load, resumeFinds() calls it again.
async function trackFind(card, jobId) {
  if (tracking.has(jobId)) return;
  tracking.add(jobId);
  const panel = card.querySelector('[data-role=find]');
  const btn = card.querySelector('[data-action=find-repo]');
  const status = el('span', {className: 'dim', textContent: 'starting…'});
  panel.replaceChildren(status);
  panel.hidden = false;
  if (btn) btn.disabled = true;
  try {
    const j = await followJob(jobId, j => {
      status.textContent = j.phase === 'hashing' && j.total
        ? `several repos match; hashing ${j.detail}: ${Math.floor(100 * j.done / j.total)}%`
        : j.phase === 'listing' ? `checking ${j.detail} (${j.done}/${j.total})`
        : j.phase === 'searching' ? `searching Hugging Face for "${j.detail}"…` : 'starting…';
    });
    if (j.state === 'done') renderFind(panel, j.result, jobId);
    else panel.replaceChildren(el('div', {className: 'find-head'}, el('span', {textContent: `error: ${j.error}`}), closeButton(jobId)));
  } catch (err) {
    status.textContent = `error: ${err.message}`;
  }
  tracking.delete(jobId);
  if (btn) btn.disabled = false;
}

async function findRepo(card) {
  const {job} = await api(`/api/find-repo/${encodeURIComponent(card.dataset.label)}`, {});
  trackFind(card, job);
}

async function resumeFinds() {
  try {
    const {jobs} = await api('/api/find-jobs');
    for (const j of jobs) {
      const card = cardFor(j.label);
      if (card && card.querySelector('[data-role=find]')) trackFind(card, j.id);
    }
  } catch (e) { /* older server or offline: nothing to resume */ }
}

function showConfirm(card, message, confirm, horde) {
  const panel = card.querySelector('[data-role=confirm]');
  const button = (text, action, cls) => {
    const b = el('button', {className: `btn ${cls}`, type: 'button', textContent: text});
    b.dataset.action = action;
    if (horde) b.dataset.horde = '1';
    return b;
  };
  const buttons = [button(`Stop ${confirm.running.join(', ')} and start`, 'start-replace', 'btn-stop')];
  if (confirm.alongside) buttons.push(button('Start alongside', 'start-alongside', 'btn-ghost'));
  buttons.push(button('Cancel', 'cancel-confirm', 'btn-ghost'));
  panel.replaceChildren(el('p', {textContent: message}), el('div', {className: 'confirm-actions'}, ...buttons));
  panel.hidden = false;
}

document.addEventListener('click', async e => {
  const btn = e.target.closest('button[data-action]');
  if (!btn) return;
  const card = btn.closest('.model-card, .model-tools');
  const label = btn.dataset.label || card.dataset.label;
  const action = btn.dataset.action;
  showMsg('');
  try {
    if (action === 'start' || action === 'start-replace' || action === 'start-alongside') {
      const others = {start: 'ask', 'start-replace': 'replace', 'start-alongside': 'alongside'}[action];
      const horde = !!btn.dataset.horde;
      btn.disabled = true;
      try {
        const d = await api('/api/start', {label, others, horde});
        if (d.notes && d.notes.length) showMsg(d.notes.join(' · '));
      } catch (err) {
        if (err.data && err.data.confirm) {
          showConfirm(card, err.message, err.data.confirm, horde);
          btn.disabled = false;
          return;
        }
        throw err;
      }
      card.querySelector('[data-role=confirm]').hidden = true;
    } else if (action === 'favorite') {
      const on = card.dataset.favorite !== '1';
      setStar(card, on);  // optimistic; reverted below if the server refuses
      try {
        await api(`/api/models/${encodeURIComponent(label)}/favorite`, {on});
      } catch (err) {
        setStar(card, !on);
        throw err;
      }
      applyFilters();
      return;
    } else if (action === 'rate') {
      const n = Number(btn.dataset.value);
      const d = await api(`/api/models/${encodeURIComponent(label)}/review`,
                          {rating: Number(card.dataset.rating) === n ? null : n});  // clicking the current rating clears it
      setRating(card, d.rating);
      applyFilters();
      return;
    } else if (action === 'cancel-confirm') {
      card.querySelector('[data-role=confirm]').hidden = true;
      return;
    } else if (action === 'reload') {
      btn.disabled = true;
      await api('/api/restart', {label});
      btn.disabled = false;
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
      if (card && card.classList.contains('model-tools')) location.href = '/';  // the edit page of a deleted model is gone
      else location.reload();
      return;
    } else if (action === 'logs') {
      toggleLog(card);
      return;
    } else if (action === 'command') {
      toggleCommand(card);
      return;
    } else if (action === 'find-repo') {
      await findRepo(card);
      return;
    } else if (action === 'close-find') {
      card.querySelector('[data-role=find]').hidden = true;
      if (btn.dataset.job) await api(`/api/jobs/${encodeURIComponent(btn.dataset.job)}/dismiss`, {});
      return;
    } else if (action === 'use-repo') {
      btn.disabled = true;
      await api(`/api/models/${encodeURIComponent(label)}/hf-repo`, {repo: btn.dataset.repo});
      location.reload();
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
});

if (document.getElementById('models')) new EventSource('/api/events').onmessage = e => applyStatus(JSON.parse(e.data));
if (document.querySelector('.model-tools')) resumeFinds();

const job = document.getElementById('job');
if (job) {
  const bar = job.querySelector('[data-role=bar]');
  const text = job.querySelector('[data-role=text]');
  const fmt = b => (b / 1048576).toFixed(0) + ' MiB';
  followJob(job.dataset.job, j => {
    if (j.total) bar.value = 100 * j.done / j.total;
    text.textContent = j.total ? `${fmt(j.done)} / ${fmt(j.total)}` : 'downloading…';
  }).then(j => {
    if (j.state === 'done') {
      bar.value = 100;
      text.textContent = `done: ${j.path}`;
    } else {
      text.textContent = `error: ${j.error}`;
    }
  }).catch(err => { text.textContent = err.message; });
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
      document.getElementById('repo-id').value = d.repo;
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

const copyFrom = document.getElementById('copy-from');
if (copyFrom) {
  const sources = JSON.parse(document.getElementById('copy-data').textContent);
  copyFrom.addEventListener('change', () => {
    const src = sources[copyFrom.value];
    if (!src) return;
    for (const [k, v] of Object.entries(src)) copyFrom.form.elements[k].value = v;
  });
}

let applyFilters = () => {};

function setStar(card, on) {
  card.dataset.favorite = on ? '1' : '0';
  const star = card.querySelector('[data-action=favorite]');
  star.textContent = on ? '★' : '☆';
  star.classList.toggle('on', on);
  star.setAttribute('aria-pressed', String(on));
  star.title = on ? 'Remove from favorites' : 'Add to favorites';
}

function setRating(card, rating) {
  card.dataset.rating = rating || 0;
  for (const star of card.querySelectorAll('[data-action=rate]')) {
    star.classList.toggle('on', Number(star.dataset.value) <= (rating || 0));
  }
}

document.addEventListener('change', async e => {
  const input = e.target.closest('.model-card [data-role=comment]');
  if (!input) return;
  showMsg('');
  try {
    const d = await api(`/api/models/${encodeURIComponent(input.closest('.model-card').dataset.label)}/review`,
                        {comment: input.value});
    input.value = d.comment;
  } catch (err) {
    showMsg(err.message);
  }
});

const filterBox = document.getElementById('filters');
if (filterBox) {
  const models = document.getElementById('models');
  const cards = [...models.querySelectorAll('.model-card')];
  const original = cards.slice();
  const facets = ['family', 'size', 'quant', 'tags', 'task', 'hftags'];
  const params = new URLSearchParams(location.search);
  const state = {
    q: params.get('q') || '',
    maxdisk: params.get('maxdisk') || '',
    sort: params.get('sort') || '',
    group: params.get('group') === '1',
    fav: params.get('fav') === '1',
  };
  for (const f of facets) state[f] = new Set((params.get(f) || '').split(',').filter(Boolean));

  const input = name => filterBox.querySelector(`[data-filter=${name}]`);
  input('q').value = state.q;
  input('maxdisk').value = state.maxdisk;
  input('sort').value = state.sort;
  input('group').checked = state.group;
  input('fav').checked = state.fav;

  let collapsed;
  try { collapsed = new Set(JSON.parse(localStorage.getItem('lsh-collapsed') || '[]')); } catch (e) { collapsed = new Set(); }
  const saveCollapsed = () => { try { localStorage.setItem('lsh-collapsed', JSON.stringify([...collapsed])); } catch (e) {} };

  function matches(card) {
    const d = card.dataset;
    if (state.q && !d.search.includes(state.q.toLowerCase())) return false;
    if (state.fav && d.favorite !== '1') return false;
    for (const f of ['family', 'size', 'quant', 'task']) {
      if (state[f].size && !state[f].has(d[f])) return false;
    }
    for (const f of ['tags', 'hftags']) {
      if (state[f].size && !d[f].split(' ').some(t => state[f].has(t))) return false;
    }
    const max = parseFloat(state.maxdisk);
    if (max > 0 && Number(d.disk) > max * 1073741824) return false;
    return true;
  }

  function sorted() {
    const [key, dir] = state.sort.split('-');
    if (!key) return original.slice();
    const list = original.slice();
    if (key === 'name') return list.sort((a, b) => a.dataset.label.localeCompare(b.dataset.label));
    const sign = dir === 'asc' ? 1 : -1;
    // unknown sizes (0) always last
    return list.sort((a, b) => {
      const x = Number(a.dataset[key]), y = Number(b.dataset[key]);
      if (!x || !y) return (y ? 1 : 0) - (x ? 1 : 0);
      return sign * (x - y);
    });
  }

  function syncUrl() {
    const p = new URLSearchParams();
    if (state.q) p.set('q', state.q);
    if (state.maxdisk) p.set('maxdisk', state.maxdisk);
    if (state.sort) p.set('sort', state.sort);
    if (state.group) p.set('group', '1');
    if (state.fav) p.set('fav', '1');
    for (const f of facets) if (state[f].size) p.set(f, [...state[f]].join(','));
    const qs = p.toString();
    history.replaceState(null, '', qs ? `?${qs}` : location.pathname);
  }

  function apply() {
    let shown = 0;
    for (const card of cards) {
      card.hidden = !matches(card);
      if (!card.hidden) shown++;
    }
    models.querySelectorAll('details.group').forEach(g => g.remove());
    const list = sorted();
    if (state.group) {
      const groups = new Map();
      for (const card of list) {
        const fam = card.dataset.family || 'Other';
        if (!groups.has(fam)) groups.set(fam, []);
        groups.get(fam).push(card);
      }
      for (const fam of [...groups.keys()].sort((a, b) => a.localeCompare(b))) {
        const members = groups.get(fam);
        const visible = members.filter(c => !c.hidden).length;
        const det = document.createElement('details');
        det.className = 'group';
        det.open = !collapsed.has(fam);
        det.hidden = visible === 0;
        const sum = document.createElement('summary');
        sum.textContent = fam + ' ';
        const n = document.createElement('span');
        n.className = 'n';
        n.textContent = `(${visible})`;
        sum.appendChild(n);
        const body = document.createElement('div');
        body.className = 'group-body';
        members.forEach(c => body.appendChild(c));
        det.append(sum, body);
        det.addEventListener('toggle', () => {
          if (det.open) collapsed.delete(fam); else collapsed.add(fam);
          saveCollapsed();
        });
        models.appendChild(det);
      }
    } else {
      list.forEach(c => models.appendChild(c));
    }
    filterBox.querySelectorAll('.facet').forEach(el => {
      const set = state[el.dataset.facet];
      el.querySelectorAll('.chip.toggle').forEach(chip => chip.classList.toggle('on', set.has(chip.dataset.value)));
    });
    document.getElementById('filter-count').textContent =
      shown === cards.length ? `${cards.length} models` : `${shown} of ${cards.length} models`;
    syncUrl();
  }

  filterBox.addEventListener('input', e => {
    const name = e.target.dataset.filter;
    if (!name) return;
    state[name] = e.target.type === 'checkbox' ? e.target.checked : e.target.value;
    apply();
  });
  filterBox.addEventListener('click', e => {
    const chip = e.target.closest('.chip.toggle');
    if (chip) {
      const set = state[chip.closest('.facet').dataset.facet];
      if (set.has(chip.dataset.value)) set.delete(chip.dataset.value); else set.add(chip.dataset.value);
      apply();
    } else if (e.target.id === 'clear-filters') {
      state.q = ''; state.maxdisk = ''; state.fav = false;
      input('fav').checked = false;
      for (const f of facets) state[f].clear();
      input('q').value = ''; input('maxdisk').value = '';
      apply();
    }
  });
  applyFilters = apply;
  apply();
}

const refreshBtn = document.getElementById('refresh-meta');
if (refreshBtn) {
  refreshBtn.addEventListener('click', async () => {
    refreshBtn.disabled = true;
    refreshBtn.textContent = 'Refreshing…';
    try {
      const d = await api('/api/refresh-meta', {});
      const errs = Object.entries(d.errors);
      if (errs.length) {
        showMsg(`${d.refreshed} repo(s) refreshed, ${errs.length} failed: ` + errs.map(([r, e]) => `${r}: ${e}`).join(' | '));
        refreshBtn.disabled = false;
        refreshBtn.textContent = 'Refresh HF metadata';
        return;
      }
      location.reload();
    } catch (err) {
      showMsg(err.message);
      refreshBtn.disabled = false;
      refreshBtn.textContent = 'Refresh HF metadata';
    }
  });
}
