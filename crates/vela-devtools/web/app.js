'use strict';

const $ = (id) => document.getElementById(id);
const esc = (v) =>
  String(v).replace(
    /[&<>"']/g,
    (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]),
  );
const num = (n) => n == null ? '—' : Number.isInteger(n) ? n.toLocaleString('en-US') : +n.toFixed(4);
const fmt = (v) =>
  Array.isArray(v)
    ? v.map(fmt).join('  ')
    : typeof v === 'number'
    ? num(v)
    : typeof v === 'object'
    ? JSON.stringify(v)
    : String(v);
const ms = (v) => `${v.toFixed(2)} ms`;
const title = (n) => n?.name || (n ? `node ${n.id}` : '—');
const type = (s) => s.split('::').at(-1);
const swatch = (rgb) =>
  `rgb(${rgb.map((v) => Math.round(255 * Math.pow(Math.max(v, 0), 1 / 2.2))).join(',')})`;
const batchColor = (id) => `hsl(${(id * 137 + 163) % 360} 84% 68%)`;
const row = (key, v) => `<div class="row"><span>${esc(key)}</span><code>${esc(fmt(v))}</code></div>`;
const heading = (text) => `<h3>${esc(text)}</h3>`;
const link = (id, text) => `<button data-select="${esc(id)}">${esc(text)}</button>`;
const visible = (n) => n.mesh?.status === 'drawn';

const phases = [
  ['step_ms', 'Simulation', '#60efc5'],
  ['extract_ms', 'Extraction', '#7fb4ff'],
  ['render_ms', 'Render', '#bc99ff'],
  ['capture_ms', 'Capture', '#ffbc72'],
];
const trends = [
  ['fps', 'FPS', '#60efc5'],
  ['triangles', 'Triangles', '#bc99ff'],
  ['draws', 'Draws', '#ffbc72'],
  ['visible', 'Visible', '#7fb4ff'],
  ['culled', 'Culled', '#ff8190'],
  ['warnings', 'Warnings', '#ffd166'],
];
const PAD = { left: 44, right: 12, top: 10, bottom: 22 };

let current, selected, hit, pinned, target, tab = 'Systems', filter = 'All';
let timeline = { frames: [] };
let nodes = new Map();
let busy = false, loading = false, again = false, revision = 0, noticeTimer;
let hoverGraph = -1, hoverSeries = -1, dragging = null;
let pendingNative = null, nativeKey = '', userSerial = 0;
const collapsed = new Set();
const activeSeries = new Set(['fps', 'triangles', 'draws']);
const samples = () => timeline.frames ?? [];
const latest = () => samples().at(-1)?.capture;
const historical = () => target != null && target !== latest();

function notify(message) {
  $('notice').textContent = message;
  clearTimeout(noticeTimer);
  noticeTimer = setTimeout(() => $('notice').textContent = '', 4500);
}

async function api(name, args = {}) {
  const response = await fetch(`/api/${name}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(args),
  });
  const value = await response.json();
  if (!response.ok) throw Error(value.error || response.statusText);
  return value;
}

async function command(tool, args, capture = null) {
  if (busy) return;
  busy = true;
  ++revision;
  try {
    const result = await api(tool, args);
    target = capture;
    if (tool === 'edit') notify(`Applied · capture #${result.capture}`);
  } catch (error) {
    notify(error.message);
    if (tool === 'edit') drawProperties();
  } finally {
    busy = false;
    refresh();
  }
}

function control(action, capture) {
  return command('control', { action }, capture);
}

function scrub(id) {
  if (id === undefined || busy) return;
  if (!timeline.paused && id != null) return control('pause', id);
  target = id;
  ++revision;
  refresh();
}

function jump(direction) {
  const f = samples(), i = f.findIndex((s) => s.capture === current?.sample.capture);
  scrub(f[i + direction]?.capture);
}

function toggle() {
  control(timeline.paused ? 'resume' : 'pause');
}

function status() {
  const replay = historical();
  $('status').textContent = replay ? 'Replay' : timeline.paused ? 'Paused' : 'Live';
  $('status').classList.toggle('hold', replay || !!timeline.paused);
  $('play').textContent = timeline.paused ? '▶ Resume' : 'Ⅱ Pause';
  $('latest').disabled = !replay;
}

function syncMcp() {
  const enabled = timeline.mcp === true;
  $('record').hidden = !timeline.media;
  $('mp4').disabled = !timeline.video;
  $('mcp').hidden = !enabled;
  $('mcp').disabled = !enabled;
}

function incomingPick(t) {
  const selection = t.selection;
  if (!selection || typeof selection !== 'object') return null;
  const pick = selection.hit;
  if (!pick || typeof pick !== 'object' || typeof pick.id !== 'string') return null;
  const capture = Number(selection.capture);
  if (!Number.isSafeInteger(capture) || capture < 0) return null;
  const key = JSON.stringify([capture, selection.serial, pick]);
  if (key === nativeKey) return null;
  nativeKey = key;
  return { capture, pick, serial: userSerial };
}

function reveal(id) {
  for (let n = nodes.get(id); n?.parent; n = nodes.get(n.parent)) collapsed.delete(n.parent);
}

function applyNative(pending) {
  pendingNative = null;
  if (pending.serial !== userSerial) return;
  if (!nodes.has(pending.pick.id)) {
    notify(`Native pick #${pending.capture} is not in the selected capture`);
    return;
  }
  selected = pending.pick.id;
  hit = { ...pending.pick, capture: pending.capture };
  $('properties').scrollTop = 0;
  reveal(selected);
  notify(`Native pick · ${title(nodes.get(selected))}`);
}

async function refresh() {
  if (busy || document.hidden) return;
  if (loading) {
    again = true;
    return;
  }
  const token = revision;
  loading = true;
  try {
    const t = await api('timeline');
    if (revision !== token) return;
    timeline = { ...t, frames: t.frames ?? [] };
    syncMcp();
    const incoming = incomingPick(timeline);
    if (incoming) {
      if (samples().some((s) => s.capture === incoming.capture)) {
        pendingNative = incoming;
        target = incoming.capture === latest() ? null : incoming.capture;
      } else {
        notify(`Native pick #${incoming.capture} is no longer retained`);
      }
    }
    if (!timeline.paused && !pendingNative) target = null;
    if (target != null && !samples().some((s) => s.capture === target)) {
      notify('Capture evicted · showing newest');
      target = null;
      pendingNative = null;
    }
    status();
    const capture = target ?? latest();
    if (!capture) {
      current = null;
      nodes = new Map();
      drawEmpty();
      return;
    }
    if (current?.sample.capture === capture) {
      if (pendingNative && pendingNative.capture === capture) {
        applyNative(pendingNative);
        render(true);
      } else if (render.replay !== historical()) {
        render();
      } else {
        drawGraph();
        drawSeries();
      }
      return;
    }
    const frame = await api('frame', { capture });
    if (revision !== token) return;
    const first = !current;
    current = frame;
    nodes = new Map(frame.nodes.map((n) => [n.id, n]));
    if (!nodes.has(selected)) {
      selected = (frame.nodes.find((n) =>
        n.parent && visible(n)
      ) || frame.nodes.find(visible) || frame.nodes[0])?.id;
    }
    if (hit?.capture !== capture) hit = null;
    const picked = pendingNative?.capture === capture;
    if (picked) applyNative(pendingNative);
    render(first || picked);
  } catch (error) {
    $('status').textContent = 'Offline';
    $('status').classList.add('hold');
    notify(error.message);
  } finally {
    loading = false;
    if (again) {
      again = false;
      refresh();
    }
  }
}

function drawEmpty() {
  $('stamp').textContent = 'Waiting for captures';
  $('resolution').textContent = '';
  $('stats').innerHTML = '';
  $('detail').innerHTML = '<p class="muted">Connect a Vela host to record captures.</p>';
  $('properties').textContent = 'No selection';
  $('handle').textContent = '';
  $('save').disabled = true;
  $('tree').innerHTML = '';
  $('count').textContent = '';
  $('pin').textContent = 'Pin #—';
  $('range').textContent = '';
  $('readout').textContent = '';
  $('seriesReadout').textContent = '';
  drawGraph();
  drawSeries();
}

function statsFor(list) {
  const walls = list.map((v) => v.wall_ms).filter((v) => v > 0).sort((a, b) => a - b);
  const mean = walls.length ? walls.reduce((a, b) => a + b, 0) / walls.length : 0;
  const p95 = walls.length ? walls[Math.ceil(walls.length * .95) - 1] : 0;
  return { mean, p95, count: walls.length };
}

function kpi(label, value, tone, hint, tip) {
  return `<div class="kpi ${tone}" title="${esc(tip ?? hint)}"><label>${esc(label)}</label><strong>${
    esc(value)
  }</strong><small>${esc(hint)}</small></div>`;
}

function render(reveal = false) {
  render.replay = historical();
  const s = current.sample;
  $('stamp').textContent = `#${s.capture} / frame ${s.frame}`;
  $('resolution').textContent = current.size?.join(' × ') || 'Unknown resolution';
  $('camera').textContent = '◉ ' + title(nodes.get(current.camera));
  $('camera').title = `Inspect view camera · ${current.camera}`;
  $('clock').textContent = `T + ${
    (s.elapsed_ms / 1000).toFixed(3)
  }s   ·   Tick ${s.tick}   ·   ${samples().length}/${timeline.capacity} captures`;
  $('save').disabled = !timeline.media && !current.size;
  const { mean, p95, count } = statsFor(samples());
  $('stats').innerHTML = [
    kpi('FPS', mean ? (1000 / mean).toFixed(1) : '—', 'mint', 'rolling mean', `${count} wall intervals`),
    kpi('P95 wall', p95 ? ms(p95) : '—', 'gold', `${count} intervals`, '95th percentile frame interval'),
    kpi('Simulation', ms(s.step_ms), 'mint', `${s.fixed_steps} fixed steps`, 'CPU simulation time'),
    kpi('Extraction', ms(s.extract_ms), 'blue', `${num(s.transforms)} transforms`, 'CPU extraction time'),
    kpi('Render', ms(s.render_ms), 'violet', `${num(s.draws)} draws`, 'CPU render submission time'),
    kpi('Triangles', num(s.triangles), 'violet', `${num(s.objects)} objects`, 'Submitted triangle count'),
    kpi(
      'Visible',
      num(s.visible),
      'blue',
      `${num(s.culled)} culled · ${num(s.simplified)} LOD`,
      'Visible / culled / LOD counts',
    ),
    kpi(
      'Warnings',
      num(s.warnings),
      s.warnings ? 'red' : 'mint',
      `${num(s.stream_bytes)} stream B`,
      'Device, transform, material and schedule warnings',
    ),
  ].join('');
  $('pin').textContent = pinned ? `Unpin #${pinned.sample.capture}` : `Pin #${s.capture}`;
  $('pin').title = pinned
    ? `Baseline #${pinned.sample.capture} · click to clear`
    : `Pin #${s.capture} as the comparison baseline`;
  const issues = $('tabs').querySelector('[data-tab="Issues"]');
  if (issues) issues.textContent = `Issues (${s.warnings})`;
  drawTree(reveal);
  drawProperties();
  drawDetail();
  drawGraph();
  drawSeries();
  readout(current.sample);
}

function choose(id, pick = null) {
  if (!nodes.has(id)) return;
  ++userSerial;
  selected = id;
  hit = pick;
  $('properties').scrollTop = 0;
  reveal(id);
  drawTree(true);
  drawProperties();
}

function drawTree(reveal = false) {
  if (!current) return;
  const search = $('search').value.toLowerCase(), children = new Map();
  for (const n of nodes.values()) {
    if (!children.has(n.parent)) children.set(n.parent, []);
    children.get(n.parent).push(n);
  }
  const flat = !!search || filter !== 'All';
  const stack = (flat ? [...nodes.values()] : children.get(null) || []).map((n) => [n, 0]).reverse();
  const html = [];
  while (stack.length) {
    const [n, depth] = stack.pop(), group = children.get(n.id), closed = collapsed.has(n.id);
    if (!flat && group && !closed) {
      for (let i = group.length - 1; i >= 0; i--) stack.push([group[i], depth + 1]);
    }
    if (search && ![n.name, n.id, ...n.components].some((x) => x.toLowerCase().includes(search))) continue;
    if (
      (filter === 'Drawn' && !visible(n)) || (filter === 'Culled' && (!n.mesh || visible(n))) ||
      (filter === 'Cameras' && !n.camera)
    ) continue;
    const color = n.mesh
      ? swatch(n.mesh.color.map((v, i) => v + n.mesh.emissive[i]))
      : n.camera
      ? '#84bbff'
      : '#bc99ff';
    const icon = n.camera ? '◉' : n.mesh ? '◆' : '◇';
    html.push(
      `<div class="node ${selected === n.id ? 'active' : ''} ${
        n.inherited ? '' : 'muted'
      }" style="padding-left:${Math.min(depth, 6) * 12}px" data-id="${esc(n.id)}">
      <button class="fold" ${group && !flat ? '' : 'disabled'}>${
        group && !flat ? (closed ? '▸' : '▾') : ''
      }</button>
      <button class="name" title="${esc(title(n))} · ${esc(n.id)}"><i style="color:${color}">${icon}</i>${
        esc(title(n))
      }</button>
      <small>${n.mesh?.simplified ? 'LOD' : esc(n.id.split(':')[1])}</small>
      <button class="eye" title="Toggle local visibility · ${esc(n.mesh?.status || 'node')}" ${
        historical() ? 'disabled' : ''
      }>${n.visible ? (n.inherited ? '●' : '◐') : '○'}</button></div>`,
    );
  }
  $('count').textContent = `${html.length} / ${nodes.size}`;
  const markup = html.join('') || '<p class="muted">No matches</p>';
  if (markup !== drawTree.last) {
    $('tree').innerHTML = markup;
    drawTree.last = markup;
  }
  if (reveal) {
    const el = $('tree').querySelector('.active');
    if (el) $('tree').scrollTop = el.offsetTop - $('tree').offsetTop - $('tree').clientHeight * .3;
  }
}

function field(label, key, value) {
  const values = Array.isArray(value) ? value : [value];
  return `<div class="row"><label>${label}</label><div class="fields" data-key="${key}">${
    values.map((v, i) =>
      `<input type="number" aria-label="${label} ${'XYZW'[i]}" step="${key === 'layers' ? 1 : 0.01}" value="${
        v == null ? '' : +v.toFixed(5)
      }" title="${label} · ${v}" ${historical() ? 'disabled' : ''}>`
    ).join('')
  }</div></div>`;
}

function drawProperties() {
  const n = nodes.get(selected), el = $('properties');
  if (!n) {
    $('handle').textContent = '';
    el.textContent = 'No selection';
    return;
  }
  if (
    document.activeElement.matches('input') && el.contains(document.activeElement) &&
    el.dataset.id === selected && !historical()
  ) return;
  const opened = new Set([...el.querySelectorAll('details[open] summary')].map((x) => x.textContent));
  el.dataset.id = n.id;
  $('handle').textContent = n.id;
  const m = n.mesh, c = n.camera;
  let html = `<h2>${esc(title(n))}</h2>` +
    n.components.map((s) => `<span class="chip" title="${esc(s)}">${esc(type(s))}</span>`).join('');
  if (historical()) html += '<p class="gold">Historical pose · read only</p>';
  if (n.parent) html += `<div class="row">Parent ${link(n.parent, title(nodes.get(n.parent)))}</div>`;
  html += `<div class="row">Visibility <button id="visibility" ${historical() ? 'disabled' : ''}>${
    n.visible ? 'On' : 'Off'
  } · ${n.inherited ? 'visible' : 'hidden'}</button></div>`;
  if (m) html += row('View result', m.status + (m.simplified ? ' · LOD' : ''));
  html += heading('Local transform') + field('Position', 'position', n.position) +
    field('Rotation', 'rotation', n.rotation) + field('Scale', 'scale', n.scale) +
    row('World XYZ', n.world.slice(12, 15));
  const matrix = [0, 1, 2, 3].map((i) =>
    [0, 4, 8, 12].map((j) => (n.world[i + j]?.toFixed(3) ?? '—').padStart(8)).join('')
  ).join('\n');
  html += `<details><summary>World matrix</summary><pre>${matrix}</pre></details>`;
  if (hit) {
    html += heading('Picked triangle') + row('Capture', `#${hit.capture ?? current.sample.capture}`);
    for (
      const [label, key] of [
        ['Index', 'triangle'],
        ['World XYZ', 'position'],
        ['Barycentric', 'barycentric'],
        [
          'Face normal',
          'normal',
        ],
        ['World area', 'area'],
      ]
    ) if (hit[key] != null) html += row(label, hit[key]);
    if (Array.isArray(hit.vertices)) {
      hit.vertices.forEach((v, i) => {
        const index = Array.isArray(hit.indices) ? hit.indices[i] : i;
        html += row(`Vertex ${index}`, v);
      });
    }
  }
  const baseline = pinned?.nodes.find((v) => v.id === selected);
  if (baseline) {
    const delta = n.world.slice(12, 15).map((x, i) => x - baseline.world[i + 12]);
    html += heading(`Since #${pinned.sample.capture}`) + row('Displacement', delta) +
      row('Distance', Math.hypot(...delta));
    for (const key of ['visible', 'inherited', 'scale', 'rotation', 'position']) {
      if (fmt(n[key]) !== fmt(baseline[key])) html += row('Previous ' + key, baseline[key]);
    }
    if (m && baseline.mesh) {
      for (
        const key of ['status', 'color', 'emissive', 'metalness', 'roughness', 'layers', 'batch', 'simplified']
      ) if (fmt(m[key]) !== fmt(baseline.mesh[key])) html += row('Previous ' + key, baseline.mesh[key]);
    }
  }
  if (m) {
    html += heading('Material · linear RGB') +
      `<div class="swatch" style="background:${swatch(m.color)}"></div>` + field('Color', 'color', m.color) +
      field('Emissive', 'emissive', m.emissive) + field('Metalness', 'metalness', m.metalness) +
      field('Roughness', 'roughness', m.roughness);
    html += heading('Mesh & draw') + field('Layers', 'layers', m.layers) +
      row('Batch / instance', `${m.batch ?? '—'} / ${m.instance ?? '—'}`) +
      row('Source vertices', m.vertices) + row('Source triangles', m.triangles);
    if (m.batch != null && current.batches[m.batch]) {
      html += row('Drawn triangles', current.batches[m.batch].triangles);
    }
    m.lods.forEach(([error, tris], i) => html += row(`LOD ${i + 1}`, `${num(tris)} tris · ε ${num(error)}`));
    html += row('AABB center', m.center) + row('Half extent', m.half_size);
  }
  if (c) {
    html += heading('Camera') +
      Object.entries(c).filter(([, v]) => v != null).map(([k, v]) => row(k, v)).join('');
  }
  for (const [k, v] of Object.entries(n.data)) {
    html += heading(type(k)) + `<pre>${esc(JSON.stringify(v, null, 2))}</pre>`;
  }
  el.innerHTML = html;
  for (const d of el.querySelectorAll('details')) d.open = opened.has(d.querySelector('summary').textContent);
}

function table(labels, rows) {
  return `<table><thead><tr>${labels.map((l) => `<th>${l}</th>`).join('')}</tr></thead><tbody>${
    rows.join('')
  }</tbody></table>`;
}

function drawDetail() {
  if (!current) return;
  const s = current.sample, el = $('detail');
  let html = '';
  if (tab === 'Systems') {
    const total = current.systems.reduce((v, x) => v + x.ms, 0);
    html = table(
      ['Stage', 'System', 'Registration site', 'Priority', 'CPU time', 'Share'],
      current.systems.map((v) => {
        const share = 100 * v.ms / Math.max(s.step_ms, .001);
        return `<tr><td>${esc(v.stage)}</td><td>#${v.system}</td><td>${
          esc(v.source)
        }</td><td>${v.priority}</td><td>${v.ms.toFixed(4)} ms</td><td class="meter"><i style="width:${
          Math.min(100, share)
        }%"></i><b>${share.toFixed(1)}%</b></td></tr>`;
      }),
    );
    if (!current.systems.length) html += '<p class="muted">No systems ran in this capture.</p>';
    else html += `<p class="muted">${current.systems.length} spans · ${total.toFixed(4)} ms scheduled</p>`;
  } else if (tab === 'Batches') {
    html = table(
      ['Batch', 'Instances', 'Vertices', 'Tris / mesh', 'Total triangles', 'Geometry'],
      current.batches.map((b, i) =>
        `<tr data-batch="${i}" title="Inspect first instance"><td style="color:${
          batchColor(i)
        }">◆ ${i}</td><td>${b.start}…${b.start + b.count - 1} (×${b.count})</td><td>${
          num(b.vertices)
        }</td><td>${num(b.triangles)}</td><td>${num(b.triangles * b.count)}</td><td>${
          num(b.bytes)
        } B</td></tr>`
      ),
    );
  } else if (tab === 'Frame') {
    html = '<div class="metrics">' +
      [...Object.entries(s), ...Object.entries(current.metrics), ['eye', current.eye]].map(([k, v]) =>
        row(k.replaceAll('_', ' '), v)
      ).join('') + '</div>';
    for (const [name, value] of Object.entries(current.resources)) {
      html += heading(name) + `<pre>${esc(JSON.stringify(value, null, 2))}</pre>`;
    }
  } else if (tab === 'Changes') {
    if (!pinned) {
      html = '<p class="muted">Pin a capture, then step, edit, or scrub to compare object states.</p>';
    } else {
      const old = new Map(pinned.nodes.map((n) => [n.id, n]));
      const changes = [];
      for (const n of nodes.values()) {
        const p = old.get(n.id);
        old.delete(n.id);
        const keys = p
          ? Object.keys(n).filter((k) => JSON.stringify(n[k]) !== JSON.stringify(p[k]))
          : ['added'];
        if (keys.length) {
          changes.push(
            `<div class="row">${link(n.id, title(n) + ' · ' + n.id)}<code>${
              esc(keys.join(', '))
            }</code></div>`,
          );
        }
      }
      for (const n of old.values()) changes.push(row(`${title(n)} · ${n.id}`, 'removed'));
      html =
        `<div class="good">#${pinned.sample.capture} → #${s.capture} · ${changes.length} objects changed · Δ ${
          num(s.triangles - pinned.sample.triangles)
        } tris · Δ ${ms(s.render_ms - pinned.sample.render_ms)} render</div>` + changes.join('');
    }
  } else {
    html = current.warnings.map((v) => `<p class="issue">⚠ ${esc(v)}</p>`).join('') ||
      '<p class="good">✓ No device, transform, material, or schedule warnings in this capture.</p>';
  }
  if (el.innerHTML !== html) el.innerHTML = html;
}

function trendValue(s, key) {
  if (key === 'fps') return s.wall_ms > 0 ? 1000 / s.wall_ms : 0;
  return s[key] ?? 0;
}

function trendText(s, key) {
  const v = trendValue(s, key);
  return key === 'fps' ? v.toFixed(1) : num(v);
}

function readout(s) {
  if (!s) {
    $('readout').textContent = 'No capture selected';
    return;
  }
  $('readout').textContent = `#${s.capture} · frame ${s.frame} · wall ${ms(s.wall_ms)} · ${
    s.wall_ms > 0 ? (1000 / s.wall_ms).toFixed(1) : '—'
  } FPS · ${phases.map(([k, label]) => `${label} ${s[k].toFixed(2)}`).join(' · ')} · ${
    num(s.draws)
  } draws · ${num(s.triangles)} tris · ${num(s.visible)} visible / ${num(s.culled)} culled${
    s.warnings ? ` · ${s.warnings} warnings` : ''
  }`;
}

function seriesReadout(s) {
  if (!s) {
    $('seriesReadout').textContent = 'No capture selected';
    return;
  }
  $('seriesReadout').textContent = `#${s.capture} · ${
    trends.filter(([key]) => activeSeries.has(key)).map(([key, label]) => `${label} ${trendText(s, key)}`)
      .join(' · ') || 'No series selected'
  }`;
}

function prepare(canvas) {
  const dpr = Math.min(globalThis.devicePixelRatio || 1, 2);
  const w = Math.max(80, canvas.clientWidth || 400);
  const h = Math.max(70, canvas.clientHeight || 160);
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  const g = canvas.getContext('2d');
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, w, h);
  return { g, w, h };
}

function niceMax(value) {
  if (!(value > 0)) return 16.67;
  const power = 10 ** Math.floor(Math.log10(value));
  const unit = value / power;
  const step = unit <= 1 ? 1 : unit <= 2 ? 2 : unit <= 5 ? 5 : 10;
  return step * power;
}

function grid(g, w, h, max, label) {
  g.save();
  g.strokeStyle = '#223040';
  g.lineWidth = 1;
  g.font = '9px ui-monospace, monospace';
  g.fillStyle = '#718398';
  g.textAlign = 'right';
  g.textBaseline = 'middle';
  for (let i = 0; i <= 4; i++) {
    const y = PAD.top + (h - PAD.top - PAD.bottom) * i / 4;
    g.beginPath();
    g.moveTo(PAD.left, y + .5);
    g.lineTo(w - PAD.right, y + .5);
    g.stroke();
    const value = max * (4 - i) / 4;
    g.fillText(label === '%' ? `${(100 * (4 - i) / 4).toFixed(0)}%` : value.toFixed(1), PAD.left - 6, y);
  }
  g.restore();
}

function drawGraph() {
  const canvas = $('graph'), data = samples();
  if (!canvas) return;
  const { g, w, h } = prepare(canvas);
  if (!data.length) {
    g.fillStyle = '#718398';
    g.font = '11px ui-monospace, monospace';
    g.textAlign = 'center';
    g.fillText('Waiting for captures…', w / 2, h / 2);
    $('range').textContent = '';
    return;
  }
  const peak = Math.max(
    16.67,
    ...data.map((s) => phases.reduce((v, [key]) => v + s[key], 0)),
    ...data.map((s) => s.wall_ms),
  );
  const max = niceMax(peak * 1.04);
  const cw = w - PAD.left - PAD.right, ch = h - PAD.top - PAD.bottom;
  const scale = ch / max;
  grid(g, w, h, max, 'ms');
  const n = data.length, slot = cw / n;
  const bar = Math.max(1, slot - 1);
  g.save();
  for (let i = 0; i < n; i++) {
    const s = data[i], x = PAD.left + i * slot;
    let y = PAD.top + ch;
    for (const [key, , color] of phases) {
      const height = s[key] * scale;
      g.fillStyle = color;
      g.globalAlpha = i === hoverGraph ? 1 : .9;
      g.fillRect(x, y - height, bar, Math.max(height, .5));
      y -= height;
    }
    if (s.warnings) {
      g.globalAlpha = 1;
      g.fillStyle = '#ff8190';
      g.fillRect(x, PAD.top, bar, 3);
    }
    if (s.capture === current?.sample.capture || s.capture === pinned?.sample.capture) {
      g.globalAlpha = 1;
      g.strokeStyle = s.capture === current?.sample.capture ? '#f4fbff' : '#ffbc72';
      g.lineWidth = 1;
      g.strokeRect(x + .5, PAD.top + .5, Math.max(1, bar - 1), ch - 1);
    }
  }
  g.globalAlpha = .82;
  g.strokeStyle = '#e7f2ff';
  g.lineWidth = 1.25;
  g.beginPath();
  for (let i = 0; i < n; i++) {
    const x = PAD.left + (i + .5) * slot, y = PAD.top + ch - Math.min(data[i].wall_ms, max) * scale;
    i ? g.lineTo(x, y) : g.moveTo(x, y);
  }
  g.stroke();
  g.globalAlpha = 1;
  g.setLineDash([4, 4]);
  g.strokeStyle = '#ffffff44';
  g.beginPath();
  g.moveTo(PAD.left, PAD.top + ch - 16.67 * scale);
  g.lineTo(w - PAD.right, PAD.top + ch - 16.67 * scale);
  g.stroke();
  g.setLineDash([]);
  if (hoverGraph >= 0) {
    const x = PAD.left + (hoverGraph + .5) * slot;
    g.strokeStyle = '#ffffff66';
    g.beginPath();
    g.moveTo(x, PAD.top);
    g.lineTo(x, PAD.top + ch);
    g.stroke();
  }
  g.fillStyle = '#718398';
  g.font = '9px ui-monospace, monospace';
  g.textAlign = 'center';
  g.textBaseline = 'bottom';
  for (
    const i of [...new Set([0, n >> 1, n - 1])]
  ) g.fillText(`#${data[i].capture}`, PAD.left + (i + .5) * slot, h - 3);
  g.restore();
  $('range').textContent = `#${data[0].capture} — #${data.at(-1).capture} · peak ${ms(peak)}`;
}

function drawSeries() {
  const canvas = $('series'), data = samples();
  if (!canvas) return;
  const { g, w, h } = prepare(canvas);
  if (!data.length) {
    g.fillStyle = '#718398';
    g.font = '11px ui-monospace, monospace';
    g.textAlign = 'center';
    g.fillText('Waiting for captures…', w / 2, h / 2);
    return;
  }
  const active = trends.filter(([key]) => activeSeries.has(key));
  for (const [key] of trends) {
    const el = $('v-' + key);
    if (el) el.textContent = current ? trendText(current.sample, key) : '—';
  }
  if (!active.length) {
    g.fillStyle = '#718398';
    g.font = '11px ui-monospace, monospace';
    g.textAlign = 'center';
    g.fillText('Select a series', w / 2, h / 2);
    return;
  }
  const cw = w - PAD.left - PAD.right, ch = h - PAD.top - PAD.bottom;
  grid(g, w, h, 1, '%');
  const n = data.length, slot = cw / n;
  g.save();
  g.lineWidth = 1.7;
  g.lineJoin = 'round';
  for (const [key, , color] of active) {
    const values = data.map((s) => trendValue(s, key));
    const max = Math.max(1, ...values) * 1.06;
    g.strokeStyle = color;
    g.globalAlpha = key === 'warnings' ? .75 : .95;
    g.beginPath();
    for (let i = 0; i < n; i++) {
      const x = PAD.left + (i + .5) * slot, y = PAD.top + ch - values[i] / max * ch;
      i ? g.lineTo(x, y) : g.moveTo(x, y);
    }
    g.stroke();
    g.globalAlpha = 1;
    const ci = data.findIndex((s) => s.capture === current?.sample.capture);
    if (ci >= 0) {
      const x = PAD.left + (ci + .5) * slot, y = PAD.top + ch - values[ci] / max * ch;
      g.fillStyle = color;
      g.beginPath();
      g.arc(x, y, 2.6, 0, Math.PI * 2);
      g.fill();
    }
  }
  if (hoverSeries >= 0) {
    const x = PAD.left + (hoverSeries + .5) * slot;
    g.strokeStyle = '#ffffff66';
    g.lineWidth = 1;
    g.beginPath();
    g.moveTo(x, PAD.top);
    g.lineTo(x, PAD.top + ch);
    g.stroke();
  }
  g.fillStyle = '#718398';
  g.font = '9px ui-monospace, monospace';
  g.textAlign = 'center';
  g.textBaseline = 'bottom';
  for (
    const i of [...new Set([0, n >> 1, n - 1])]
  ) g.fillText(`#${data[i].capture}`, PAD.left + (i + .5) * slot, h - 3);
  g.restore();
}

function buildSeriesLegend() {
  $('seriesLegend').innerHTML = trends.map(([key, label, color]) =>
    `<button type="button" class="series-chip ${
      activeSeries.has(key) ? 'on' : ''
    }" data-series="${key}" style="--c:${color}" title="Toggle ${esc(label)}"><i></i>${
      esc(label)
    }<b id="v-${key}">—</b></button>`
  ).join('');
}

function atIndex(canvas, clientX) {
  const data = samples();
  if (!data.length) return -1;
  const rect = canvas.getBoundingClientRect();
  const span = Math.max(1, rect.width - PAD.left - PAD.right);
  const i = Math.floor((clientX - rect.left - PAD.left) / span * data.length);
  return Math.max(0, Math.min(data.length - 1, i));
}

function wireChart(canvas, kind) {
  const setHover = (i) => {
    if (kind === 'graph') {
      hoverGraph = i;
      readout(i >= 0 ? samples()[i] : current?.sample);
      drawGraph();
    } else {
      hoverSeries = i;
      seriesReadout(i >= 0 ? samples()[i] : current?.sample);
      drawSeries();
    }
  };
  canvas.addEventListener('pointermove', (e) => {
    const i = atIndex(canvas, e.clientX);
    if (dragging === kind && i >= 0) scrub(samples()[i].capture);
    setHover(i);
  });
  canvas.addEventListener('pointerleave', () => {
    if (dragging !== kind) setHover(-1);
  });
  canvas.addEventListener('pointerdown', (e) => {
    if (e.button !== 0 || busy) return;
    e.preventDefault();
    dragging = kind;
    canvas.setPointerCapture?.(e.pointerId);
    const i = atIndex(canvas, e.clientX);
    if (i >= 0) scrub(samples()[i].capture);
  });
}

function tabs(id, change) {
  $(id).onclick = (e) => {
    const b = e.target.closest('button');
    if (!b || b.disabled) return;
    for (const item of $(id).children) item.classList.toggle('on', item === b);
    change(b.dataset.tab ?? b.textContent.split(' (')[0]);
  };
}

tabs('types', (v) => {
  filter = v;
  drawTree();
});
tabs('tabs', (v) => {
  tab = v;
  $('detail').scrollTop = 0;
  drawDetail();
});
$('seriesLegend').onclick = (e) => {
  const button = e.target.closest('[data-series]');
  if (!button) return;
  const key = button.dataset.series;
  if (activeSeries.has(key)) activeSeries.delete(key);
  else activeSeries.add(key);
  button.classList.toggle('on', activeSeries.has(key));
  seriesReadout(current?.sample);
  drawSeries();
};
$('play').onclick = toggle;
$('step').onclick = () => control('step');
$('latest').onclick = () => scrub(null);
$('camera').onclick = () => {
  if (current) choose(current.camera);
};
$('search').oninput = () => drawTree();
$('pin').onclick = () => {
  if (current) {
    pinned = pinned ? null : current;
    render();
  }
};
$('help').onclick = () => $('guide').showModal();
$('close').onclick = () => $('guide').close();
$('mcp').onclick = async () => {
  const url = location.origin + '/mcp';
  try {
    await navigator.clipboard.writeText(url);
    notify(`Copied MCP URL · ${url}`);
  } catch {
    notify(`MCP URL · ${url}`);
  }
};
$('tree').onclick = (e) => {
  const id = e.target.closest('.node')?.dataset.id;
  if (!id) return;
  if (e.target.matches('.fold')) {
    if (collapsed.has(id)) collapsed.delete(id);
    else collapsed.add(id);
    drawTree();
  } else if (e.target.matches('.eye')) command('edit', { id, visible: !nodes.get(id).visible });
  else choose(id);
};
$('properties').onchange = (e) => {
  const group = e.target.closest('.fields');
  if (!group || historical()) return;
  // Keep untouched axes at full precision, even when inputs show rounded values.
  const node = nodes.get(selected), key = group.dataset.key;
  const prior = node[key] ?? node.mesh?.[key];
  const values = [...group.children].map((input, i) => input === e.target ? input.valueAsNumber : prior[i]);
  if (!values.every(Number.isFinite)) {
    notify('Enter finite numbers');
    e.target.value = e.target.defaultValue;
    return;
  }
  command('edit', { id: selected, [key]: values.length === 1 ? values[0] : values });
};
$('properties').onkeydown = (e) => {
  if (e.key === 'Enter') e.target.blur();
};
document.addEventListener('click', (e) => {
  const id = e.target.closest('[data-select]')?.dataset.select;
  const batch = e.target.closest('[data-batch]')?.dataset.batch;
  if (id) choose(id);
  if (batch != null && current) {
    choose(current.nodes.find((n) => n.mesh?.batch === +batch)?.id);
  }
  if (e.target.id === 'visibility' && selected) {
    command('edit', { id: selected, visible: !nodes.get(selected)?.visible });
  }
});

function anchorDownload(url, name) {
  const a = document.createElement('a');
  a.href = url;
  a.download = name;
  a.rel = 'noopener';
  document.body.append(a);
  a.click();
  a.remove();
}
$('save').onclick = () => {
  if (timeline.media) return captureMedia('screenshot', historical() ? { capture: target } : {});
  if (!current?.size) return;
  anchorDownload(`/image/${current.sample.capture}`, `vela-${current.sample.capture}.png`);
};
$('export').onclick = () => {
  if (!current) return;
  const url = URL.createObjectURL(new Blob([JSON.stringify(current, null, 2)], { type: 'application/json' }));
  anchorDownload(url, `vela-${current.sample.capture}.json`);
  setTimeout(() => URL.revokeObjectURL(url), 1000);
};
document.onkeydown = (e) => {
  if (e.ctrlKey || e.metaKey || e.altKey || $('guide').open || $('media').open) return;
  if (e.key === 'Escape') {
    $('search').value = '';
    $('search').blur();
    drawTree();
    return;
  }
  if (e.target.matches('input')) return;
  const actions = {
    ' ': toggle,
    '.': () => control('step'),
    ArrowLeft: () => jump(-1),
    ArrowRight: () => jump(1),
    End: () => scrub(null),
    '/': () => $('search').focus(),
  };
  if (Object.hasOwn(actions, e.key)) {
    e.preventDefault();
    actions[e.key]();
  }
};

buildSeriesLegend();
syncMcp();
wireChart($('graph'), 'graph');
wireChart($('series'), 'series');
globalThis.addEventListener('pointerup', () => dragging = null);
globalThis.addEventListener('pointercancel', () => dragging = null);
if (globalThis.ResizeObserver) {
  const observer = new ResizeObserver(() => {
    drawGraph();
    drawSeries();
  });
  observer.observe($('graph'));
  observer.observe($('series'));
}
globalThis.addEventListener('resize', () => {
  drawGraph();
  drawSeries();
});
refresh();
setInterval(refresh, 110);
