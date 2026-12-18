'use strict';
const $ = id => document.getElementById(id);
const state = { busy: false, cancelled: false, currentId: null, activeId: null, model: null, preview: null, pollBusy: false,
  benchmarkBusy: false, evaluation: null, catalog: [] };
const number = (value, digits = 1) => new Intl.NumberFormat('en-US', { maximumFractionDigits: digits, minimumFractionDigits: digits }).format(value);
const milliseconds = value => value == null ? '—' : `${number(value, 1)} ms`;
const probability = value => value == null ? '—' : `${number(value * 100, 1)}%`;
const labels = { receiving: 'Receiving data', processing: 'Processing', complete: 'Complete', cancelled: 'Cancelled', failed: 'Failed' };

function showError(error) {
  $('error-message').textContent = typeof error === 'string' ? error : error.message;
  $('error-message').hidden = false;
}
function clearError() { $('error-message').hidden = true; }

async function api(route, { method = 'GET', body, csv } = {}) {
  const token = sessionStorage.getItem('pvc-gateway-token');
  const headers = token ? { Authorization: `Bearer ${token}` } : {};
  if (body !== undefined) headers['Content-Type'] = 'application/json';
  if (csv !== undefined) headers['Content-Type'] = 'text/csv';
  const response = await fetch(route, { method, headers, body: csv ?? (body !== undefined ? JSON.stringify(body) : undefined) });
  const data = await response.json();
  if (!response.ok) {
    if (response.status === 401) document.querySelector('.connection-settings').open = true;
    throw new Error(data.error || `HTTP ${response.status}`);
  }
  return data;
}

function setBusy(busy) {
  state.busy = busy;
  const locked = busy || state.benchmarkBusy;
  $('start-button').disabled = locked;
  $('recording-select').disabled = locked;
  $('speed-select').disabled = locked;
  $('csv-upload').disabled = locked;
  $('measure-efficiency').disabled = locked;
  $('benchmark-repeats').disabled = locked;
  $('stop-button').hidden = !busy;
  $('stop-button').disabled = false;
}

function resetResult() {
  $('origin-label').textContent = '—';
  $('origin-label').className = 'origin-label';
  $('origin-description').textContent = 'The result appears after the complete recording has been processed.';
  for (const name of ['lvot', 'rvot']) {
    $(name + '-probability').textContent = '—';
    $(name + '-bar').style.width = '0%';
    $(name + '-marker').classList.remove('selected');
  }
  $('rf-label').textContent = '—';
  $('agreement-note').textContent = 'Comparison becomes available after inference.';
  for (const name of ['preprocessing', 'cnn', 'rf', 'total', 'e2e']) $('time-' + name).textContent = '—';
}

function renderSession(session) {
  state.currentId = session.id;
  $('recording-alias').textContent = session.label;
  const received = session.received_samples;
  $('samples-caption').textContent = `${number(received, 0)} data points · 12 leads · 2000 Hz`;
  $('acquired-duration').textContent = `${number(session.received_duration_s, 2)} s received`;
  const pct = session.expected_samples ? Math.min(100, received / session.expected_samples * 100) : null;
  $('progress-bar').style.width = pct == null ? '0%' : `${pct}%`;
  $('progress-label').textContent = pct == null ? 'Gateway' : `${number(pct, 0)}%`;
  $('acquisition-badge').textContent = labels[session.state] || session.state;
  $('acquisition-badge').className = `badge ${['receiving', 'processing'].includes(session.state) ? 'live' : session.state === 'complete' ? 'complete' : 'neutral'}`;
  $('wave-status').textContent = session.state === 'receiving' ? 'Receiving data over HTTP' : session.state === 'processing' ? 'Computing final result' : labels[session.state];
  $('wave-dot').className = `tiny-dot ${session.state === 'receiving' ? 'live' : ''}`;
  if (session.preview) { state.preview = session.preview; $('waveform-empty').hidden = true; drawECG(); }
  const stages = ['gateway', 'receiving', 'processing', 'complete'];
  let index = session.state === 'complete' ? 4 : session.state === 'processing' ? 2 : session.state === 'receiving' ? 1 : -1;
  for (let i = 0; i < stages.length; i++) {
    const element = document.querySelector(`[data-stage="${stages[i]}"]`);
    element.className = i < index ? 'done' : i === index ? 'current' : '';
  }
  if (session.state === 'processing') $('stop-button').disabled = true;
  const result = session.result;
  if (!result) {
    resetResult();
    if (session.state === 'processing') $('origin-description').textContent = 'Whole-record preprocessing and inference are in progress…';
    if (session.state === 'failed') showError(session.error || 'Inference failed.');
    return;
  }
  const origin = result.cnn.label;
  $('origin-label').textContent = origin;
  $('origin-label').className = `origin-label ${origin.toLowerCase()}`;
  $('origin-description').textContent = origin === 'LVOT' ? 'Left ventricular outflow tract' : 'Right ventricular outflow tract';
  for (const name of ['lvot', 'rvot']) {
    const p = result.cnn.probabilities[name.toUpperCase()];
    $(name + '-probability').textContent = probability(p);
    $(name + '-bar').style.width = `${p * 100}%`;
    $(name + '-marker').classList.toggle('selected', name.toUpperCase() === origin);
  }
  const rf = result.random_forest;
  $('rf-label').textContent = rf ? `${rf.label} · ${probability(rf.probabilities[rf.label])}` : 'Not run';
  $('agreement-note').textContent = rf ? result.agreement ? '✓ CNN and RF predict the same origin.' : 'CNN and RF predict different origins.' : 'This session runs the CNN only.';
  $('time-preprocessing').textContent = milliseconds(result.timing_ms.preprocessing);
  $('time-cnn').textContent = milliseconds(result.timing_ms.cnn_inference);
  $('time-rf').textContent = rf ? milliseconds(result.timing_ms.rf_features + result.timing_ms.rf_inference) : '—';
  $('time-total').textContent = milliseconds(result.timing_ms.server_processing);
  $('time-e2e').textContent = milliseconds(session.observations?.client_end_to_end_ms);
}

function drawECG() {
  const canvas = $('ecg-canvas');
  const rect = canvas.getBoundingClientRect();
  if (!rect.width) return;
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.round(rect.width * ratio);
  canvas.height = Math.round(rect.height * ratio);
  const ctx = canvas.getContext('2d');
  ctx.scale(ratio, ratio);
  const width = rect.width, height = rect.height;
  const columns = width < 430 ? 2 : 3, rows = 12 / columns;
  const cellW = width / columns, cellH = height / rows;
  ctx.fillStyle = '#fdfefe'; ctx.fillRect(0, 0, width, height);
  ctx.lineWidth = .5;
  for (let x = 0; x < width; x += 12) {
    ctx.strokeStyle = Math.round(x / 12) % 5 ? '#f0f5f2' : '#e7eeeb';
    ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, height); ctx.stroke();
  }
  for (let y = 0; y < height; y += 12) {
    ctx.strokeStyle = Math.round(y / 12) % 5 ? '#f0f5f2' : '#e7eeeb';
    ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(width, y); ctx.stroke();
  }
  const data = state.preview;
  const names = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6'];
  names.forEach((name, i) => {
    const x0 = (i % columns) * cellW, y0 = Math.floor(i / columns) * cellH;
    ctx.strokeStyle = '#e4ece8'; ctx.lineWidth = .7;
    ctx.strokeRect(x0, y0, cellW, cellH);
    ctx.fillStyle = '#8ca49b'; ctx.font = '9px -apple-system, sans-serif'; ctx.fillText(name, x0 + 11, y0 + 15);
    const series = data?.series.find(s => s.lead === name);
    if (!series?.points.length) return;
    const values = series.points.map(p => p[1]);
    const low = Math.min(...values), high = Math.max(...values);
    const middle = (low + high) / 2, span = Math.max(high - low, 1e-6);
    ctx.save(); ctx.beginPath(); ctx.rect(x0 + 5, y0 + 17, cellW - 10, cellH - 22); ctx.clip();
    ctx.strokeStyle = '#50a18c'; ctx.lineWidth = .95; ctx.lineJoin = 'round'; ctx.beginPath();
    series.points.forEach((point, j) => {
      const x = x0 + 8 + point[0] / Math.max(data.duration_s, .001) * (cellW - 16);
      const y = y0 + cellH * .56 - (point[1] - middle) / span * (cellH - 29);
      if (j === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke(); ctx.restore();
  });
}

function tableCell(row, value) { const cell = document.createElement('td'); cell.textContent = value; row.append(cell); return cell; }

async function refresh() {
  if (state.pollBusy || !state.model) return;
  state.pollBusy = true;
  try {
    const { items } = await api('/api/sessions');
    $('session-count').textContent = String(items.length);
    const tbody = $('session-table'); tbody.replaceChildren();
    if (!items.length) {
      const row = document.createElement('tr'), cell = tableCell(row, 'Your sessions will appear here.');
      cell.colSpan = 7; cell.className = 'empty-table'; tbody.append(row);
    }
    for (const session of items) {
      const row = document.createElement('tr');
      tableCell(row, session.label);
      tableCell(row, { browser_replay: 'ECG dataset', http_gateway: 'HTTP gateway', csv_upload: 'CSV upload' }[session.source] || session.source);
      tableCell(row, `${number(session.received_duration_s, 1)} s`);
      tableCell(row, session.result?.cnn.label || '—');
      tableCell(row, session.result?.random_forest?.label || '—');
      const cell = document.createElement('td'), badge = document.createElement('span');
      badge.textContent = labels[session.state]; badge.className = `badge ${session.state === 'complete' ? 'complete' : session.state === 'receiving' ? 'live' : 'neutral'}`; cell.append(badge); row.append(cell);
      const last = document.createElement('td'), button = document.createElement('button');
      button.textContent = 'View ↗'; button.className = 'text-button'; button.disabled = state.busy;
      button.addEventListener('click', async () => { try { renderSession(await api(`/api/sessions/${session.id}`)); $('overview').scrollIntoView({ behavior: 'smooth' }); } catch (e) { showError(e); } });
      last.append(button); row.append(last); tbody.append(row);
    }
    const latest = items[0];
    if (state.currentId && !items.some(item => item.id === state.currentId)) state.currentId = null;
    if (latest && (!state.currentId || (!state.busy && ['receiving', 'processing'].includes(latest.state)))) state.currentId = latest.id;
    if (state.currentId) renderSession(await api(`/api/sessions/${state.currentId}`));
  } catch (error) { showError(error); }
  finally { state.pollBusy = false; }
}

async function connect() {
  clearError();
  try {
    const info = await api('/api/status');
    state.model = info.model;
    $('seed-note').textContent = `${info.model.model_count} ${info.model.model_count > 1 ? 'model ensemble' : 'model'}`;
    $('model-mode').textContent = '1D CNN';
    $('time-model-count').textContent = `(${info.model.model_count} models)`;
    $('model-fingerprint').textContent = `ID ${info.model.model_id}`;
    const { items, summary } = await api('/api/recordings');
    state.catalog = items;
    $('recording-select').replaceChildren();
    const groupNames = { nested: 'Nested evaluation dataset', development: 'Development', test: 'Historical hold-out', summit: 'Summit · outside historical cohort', unknown: 'Missing fine sublocation · outside historical cohort' };
    for (const [cohort, title] of Object.entries(groupNames)) {
      const records = items.filter(item => item.cohort === cohort);
      if (!records.length) continue;
      const group = document.createElement('optgroup'); group.label = `${title} · ${records.length} recordings`;
      for (const item of records) {
        const option = document.createElement('option');
        option.value = item.id; option.disabled = !item.eligible;
        const reason = cohort === 'unknown' ? 'Fine sublocation missing; outside the historical model cohort' : cohort === 'summit' ? 'Outside the historical model cohort' : item.reason;
        option.textContent = `${item.title} · ${item.eligible ? item.windows + ' windows' : reason}`;
        group.append(option);
      }
      $('recording-select').append(group);
    }
    $('dataset-caption').textContent = summary.evaluation === 'nested'
      ? `${summary.total} recordings with LVOT/RVOT labels. Evaluation uses nested cross-validation; the deployed model was trained on all ${summary.eligible} recordings.`
      : `${summary.total} origin-labelled recordings: ${summary.development} development, ${summary.test} historical hold-out, ${summary.summit} Summit, and ${summary.unknown} with missing fine sublocations. The historical model covers ${summary.eligible} recordings; other recordings are marked in the catalog.`;
    $('start-button').disabled = false; $('recording-select').disabled = false;
    $('server-status').textContent = 'Server connected'; $('server-dot').className = 'status-dot ready';
    $('gateway-command').textContent = `python -m iot_localization.gateway ECG.csv --url ${location.origin} --speed 1`;
    updateBenchmarkRecording();
    state.evaluation = await api('/api/benchmark');
    const select = $('evaluation-scope'), previousScope = select.value;
    select.replaceChildren();
    for (const [key, scope] of Object.entries(state.evaluation.scopes)) {
      const option = document.createElement('option'); option.value = key;
      option.textContent = `${scope.label} · ${scope.patients} patients`; select.append(option);
    }
    select.value = previousScope in state.evaluation.scopes ? previousScope : Object.keys(state.evaluation.scopes)[0];
    renderComparison();
    const measured = await api('/api/benchmark/efficiency');
    if (measured.result) renderEfficiency(measured.result);
    await refresh();
  } catch (error) {
    $('server-status').textContent = 'Connection needs attention'; $('server-dot').className = 'status-dot';
    showError(error);
  }
}

function metricValue(key, value) {
  return ['f1', 'auc'].includes(key) ? number(value, 3) : probability(value);
}

// Colour family per model: CNN purple, Random Forest mint, XGBoost amber, CNN ablation arms grey-purple.
const MODEL_STYLE = {cnn: 'cnn', random_forest: 'rf', xgboost: 'xgb', cnn_nogan: 'cnn-alt', cnn_g00: 'cnn-alt2'};

function renderComparison() {
  if (!state.evaluation) return;
  const data = state.evaluation, scope = data.scopes[$('evaluation-scope').value];
  const cnn = scope.models.cnn.metrics, rf = scope.models.random_forest.metrics;
  $('evaluation-note').textContent = scope.description;
  $('evaluation-limitation').textContent = `${data.limitations} CNN: ${number(data.model_info.cnn.parameters_per_model, 0)} parameters/model. RF: ${data.model_info.random_forest.trees_per_model} trees/model, ${data.model_info.random_forest.features} features. XGBoost: same ${data.model_info.xgboost.features} features.`;
  $('cnn-accuracy-score').textContent = `Accuracy ${probability(cnn.accuracy.value)}`;
  $('rf-accuracy-score').textContent = `Accuracy ${probability(rf.accuracy.value)}`;
  $('cnn-f1-score').textContent = number(cnn.f1.value, 4);
  $('rf-f1-score').textContent = number(rf.f1.value, 4);
  const delta = cnn.f1.value - rf.f1.value;
  $('f1-difference').textContent = `${delta > 0 ? '+' : ''}${number(delta, 4)}`;
  const names = Object.keys(scope.models), label = name => data.model_info[name].label;
  const head = $('metric-comparison-head'); head.replaceChildren();
  for (const text of ['METRIC', ...names.map(name => label(name).toUpperCase())]) { const th = document.createElement('th'); th.textContent = text; head.append(th); }
  const legend = $('metric-comparison-legend'); legend.replaceChildren();
  for (const name of names) {
    const item = document.createElement('span'), dot = document.createElement('i');
    dot.className = `legend-dot ${MODEL_STYLE[name] || 'rf'}-dot`; item.append(dot, label(name)); legend.append(item);
  }
  const tbody = $('metric-comparison-table'); tbody.replaceChildren();
  for (const [key, title] of Object.entries(data.metric_labels)) {
    const row = document.createElement('tr');
    tableCell(row, title);
    for (const [style, metrics] of names.map(name => [MODEL_STYLE[name] || 'rf', scope.models[name].metrics])) {
      const cell = tableCell(row, metricValue(key, metrics[key].value)); cell.classList.add(`col-${style}`);
      if (metrics[key].sd != null) {
        const deviation = document.createElement('small'); deviation.className = 'metric-deviation';
        deviation.textContent = ['f1', 'auc'].includes(key) ? `± ${number(metrics[key].sd, 3)}` : `± ${number(metrics[key].sd * 100, 1)} pp`;
        cell.append(deviation);
      }
    }
    tbody.append(row);
  }
  const sizeRow = document.createElement('tr'); tableCell(sizeRow, `Checkpoints · ${(data.ensemble_seeds || data.holdout_seeds).length} seeds`);
  for (const name of names) { const bytes = data.model_info[name].artifact_bytes; tableCell(sizeRow, bytes == null ? 'Not deployed' : `${number(bytes / 1048576, 2)} MiB`); }
  tbody.append(sizeRow);
  const chart = $('metric-comparison-chart'); chart.replaceChildren();
  for (const key of ['accuracy', 'f1', 'auc', 'balanced_accuracy']) {
    const row = document.createElement('div'); row.className = 'score-bar-group';
    const title = document.createElement('div'); title.className = 'score-bar-title'; title.textContent = data.metric_labels[key]; row.append(title);
    for (const [name, metrics] of names.map(name => [MODEL_STYLE[name] || 'rf', scope.models[name].metrics])) {
      const barRow = document.createElement('div'); barRow.className = 'score-bar-row';
      const track = document.createElement('div'); track.className = 'score-bar-track';
      const fill = document.createElement('span'); fill.className = name; fill.style.width = `${metrics[key].value * 100}%`; track.append(fill);
      const label = document.createElement('span'); label.textContent = metricValue(key, metrics[key].value); barRow.append(track, label); row.append(barRow);
    }
    chart.append(row);
  }
  $('confusion-note').textContent = scope.confusion_note;
  const grid = $('confusion-grid'); grid.replaceChildren();
  for (const [name, model] of Object.entries(scope.models)) {
    const card = document.createElement('div'); card.className = `confusion-card ${name} ${MODEL_STYLE[name] || ''}`;
    const title = document.createElement('h4'); title.textContent = data.model_info[name].label; card.append(title);
    const table = document.createElement('table'), head = document.createElement('thead'), headRow = document.createElement('tr');
    for (const text of ['ACTUAL / PREDICTED', 'LVOT', 'RVOT']) { const th = document.createElement('th'); th.textContent = text; headRow.append(th); }
    head.append(headRow); table.append(head);
    const body = document.createElement('tbody');
    model.confusion_matrix.forEach((values, index) => {
      const tr = document.createElement('tr'); tableCell(tr, data.class_order[index]);
      values.forEach((value, column) => { const cell = tableCell(tr, String(value)); cell.className = index === column ? 'correct-cell' : 'error-cell'; }); body.append(tr);
    });
    table.append(body); card.append(table); grid.append(card);
  }
}

function updateBenchmarkRecording() {
  const recording = state.catalog.find(item => item.id === $('recording-select').value);
  $('efficiency-recording').textContent = recording ? `Selected recording: ${recording.id} · ${recording.windows} windows · ${recording.cohort === 'test' ? 'historical hold-out' : recording.cohort === 'nested' ? 'nested evaluation dataset' : 'development'}` : 'Select a dataset recording.';
}

function renderEfficiency(result) {
  const timing = result.timing_ms, ratio = result.rf_over_cnn_pipeline_ratio;
  $('cnn-pipeline-time').textContent = milliseconds(timing.cnn_pipeline.p50_ms);
  $('rf-pipeline-time').textContent = milliseconds(timing.rf_pipeline.p50_ms);
  $('pipeline-ratio').textContent = `${number(ratio, 2)}×`;
  $('pipeline-ratio-note').textContent = ratio >= 1 ? `CNN ${number(ratio, 2)}× faster for this recording` : `RF ${number(1 / ratio, 2)}× faster for this recording`;
  const table = $('efficiency-table'); table.replaceChildren();
  const stages = { preprocessing: 'CNN · preprocessing', cnn_inference: 'CNN · inference', cnn_pipeline: 'CNN · total pipeline',
    rf_features: 'RF · feature extraction', rf_inference: 'RF · inference', rf_pipeline: 'RF · total pipeline' };
  for (const [key, title] of Object.entries(stages)) {
    const row = document.createElement('tr'); if (key.endsWith('pipeline')) row.className = 'pipeline-total-row';
    tableCell(row, title);
    for (const statistic of ['mean_ms', 'p50_ms', 'p95_ms']) tableCell(row, milliseconds(timing[key][statistic]));
    table.append(row);
  }
  $('efficiency-note').textContent = `${result.recording_id} · ${number(result.duration_s, 2)} seconds of ECG · ${result.repeats} repetitions after ${result.warmups} warm-up · ${result.seeds.length} seed/model · ${result.device} ${result.machine}. ${result.scope}`;
}

$('evaluation-scope').addEventListener('change', renderComparison);
$('recording-select').addEventListener('change', updateBenchmarkRecording);
$('measure-efficiency').addEventListener('click', async () => {
  if (state.busy || state.benchmarkBusy) return;
  clearError(); state.benchmarkBusy = true; setBusy(false); $('measure-efficiency').textContent = 'Measuring…';
  try { renderEfficiency(await api('/api/benchmark/efficiency', { method: 'POST', body: {
    recording_id: $('recording-select').value, repeats: Number($('benchmark-repeats').value) } })); }
  catch (error) { showError(error); }
  finally { state.benchmarkBusy = false; setBusy(false); $('measure-efficiency').textContent = '◷ Measure efficiency'; }
});
$('comparison-export').addEventListener('click', async () => {
  try {
    const token = sessionStorage.getItem('pvc-gateway-token');
    const response = await fetch('/api/benchmark/export.json', { headers: token ? { Authorization: `Bearer ${token}` } : {} });
    if (!response.ok) throw new Error((await response.json()).error);
    const url = URL.createObjectURL(await response.blob()), link = document.createElement('a');
    link.href = url; link.download = 'cnn_rf_comparison.json'; document.body.append(link); link.click(); link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 10000);
  } catch (error) { showError(error); }
});

function percentile(values, quantile) {
  const sorted = [...values].sort((a, b) => a - b), index = (sorted.length - 1) * quantile;
  const low = Math.floor(index), high = Math.ceil(index);
  return sorted[low] + (sorted[high] - sorted[low]) * (index - low);
}
const pause = ms => new Promise(resolve => setTimeout(resolve, Math.max(0, ms)));

$('start-button').addEventListener('click', async () => {
  clearError(); setBusy(true); resetResult(); state.cancelled = false;
  state.preview = null; drawECG(); $('waveform-empty').hidden = false;
  const began = performance.now();
  let sid = null;
  try {
    const data = await api(`/api/recordings/${$('recording-select').value}`);
    if (state.cancelled) return;
    const session = await api('/api/sessions', { method: 'POST', body: { label: $('recording-select').value,
      source: 'browser_replay', sample_rate: data.sample_rate, leads: data.leads, signal_unit: data.signal_unit,
      expected_samples: data.samples.length, compare_rf: true } });
    sid = session.id; renderSession(session);
    state.activeId = sid;
    const speed = Number($('speed-select').value), rtts = [], acquireStart = performance.now();
    for (let offset = 0, sequence = 0; offset < data.samples.length; offset += 1000, sequence++) {
      if (state.cancelled) return;
      const samples = data.samples.slice(offset, offset + 1000);
      if (speed) await pause(acquireStart + (offset + samples.length) / data.sample_rate / speed * 1000 - performance.now());
      if (state.cancelled) return;
      const before = performance.now();
      await api(`/api/sessions/${sid}/chunks`, { method: 'POST', body: { sequence, offset, samples } });
      rtts.push(performance.now() - before);
      if (!speed && sequence % 4 === 0) await refresh();
    }
    if (state.cancelled) return;
    $('stop-button').disabled = true;
    $('wave-status').textContent = 'Computing final result';
    const before = performance.now();
    const final = await api(`/api/sessions/${sid}/finish`, { method: 'POST', body: {} });
    const observations = { client_end_to_end_ms: performance.now() - began, finish_roundtrip_ms: performance.now() - before,
      chunk_rtt_p50_ms: percentile(rtts, .5), chunk_rtt_p95_ms: percentile(rtts, .95) };
    renderSession(final);
    renderSession(await api(`/api/sessions/${sid}/observations`, { method: 'POST', body: observations }));
  } catch (error) {
    showError(error);
    if (sid) { try { await api(`/api/sessions/${sid}/cancel`, { method: 'POST', body: {} }); } catch {} }
  } finally {
    if (state.cancelled && sid) { try { await api(`/api/sessions/${sid}/cancel`, { method: 'POST', body: {} }); } catch {} }
    state.activeId = null; setBusy(false); await refresh();
  }
});

$('stop-button').addEventListener('click', async () => {
  state.cancelled = true; $('stop-button').disabled = true;
  if (state.activeId) {
    try { renderSession(await api(`/api/sessions/${state.activeId}/cancel`, { method: 'POST', body: {} })); }
    catch (error) { showError(error); }
  }
});

$('csv-upload').addEventListener('change', async event => {
  const file = event.target.files[0];
  if (!file || state.busy) return;
  clearError();
  if (file.size > 64 * 1024 * 1024) { showError('The CSV exceeds the 64 MB limit.'); event.target.value = ''; return; }
  state.currentId = null; state.preview = null; drawECG(); resetResult(); setBusy(true);
  $('stop-button').hidden = true; $('waveform-empty').hidden = false;
  $('wave-status').textContent = 'Uploading and processing ECG';
  $('recording-alias').textContent = 'CSV-UPLOAD';
  const began = performance.now();
  try {
    const session = await api('/api/upload', { method: 'POST', csv: file });
    renderSession(session);
    const observation = { client_end_to_end_ms: performance.now() - began,
      finish_roundtrip_ms: null, chunk_rtt_p50_ms: null, chunk_rtt_p95_ms: null };
    renderSession(await api(`/api/sessions/${session.id}/observations`, { method: 'POST', body: observation }));
  } catch (error) { showError(error); }
  finally { setBusy(false); event.target.value = ''; await refresh(); }
});

$('save-token-button').addEventListener('click', () => {
  const token = $('gateway-token').value.trim();
  if (token) sessionStorage.setItem('pvc-gateway-token', token); else sessionStorage.removeItem('pvc-gateway-token');
  $('gateway-token').value = ''; connect();
});
$('refresh-button').addEventListener('click', refresh);
$('export-button').addEventListener('click', async () => {
  try {
    const token = sessionStorage.getItem('pvc-gateway-token');
    const response = await fetch('/api/export.csv', { headers: token ? { Authorization: `Bearer ${token}` } : {} });
    if (!response.ok) throw new Error((await response.json()).error);
    const url = URL.createObjectURL(await response.blob()), a = document.createElement('a');
    a.href = url; a.download = 'pvc_origin_sessions.csv'; document.body.append(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 10000);
  } catch (error) { showError(error); }
});
new ResizeObserver(drawECG).observe($('ecg-canvas'));
connect();
setInterval(refresh, 1500);
