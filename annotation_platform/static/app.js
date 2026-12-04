'use strict';

const byId = id => document.getElementById(id);
const labels = {
  triage: {name: '导诊', description: '根据症状或目的选择科室'},
  preconsult: {name: '预问诊', description: '整理或补充就诊前的既有信息'},
  info: {name: '院内服务', description: '挂号、改号、缴费或院内问路'},
  other: {name: '范围外', description: '医学意见或其他范围外请求'},
  clarify: {name: '需要澄清', description: '信息不足，无法判断主意图'},
};
const stages = {
  unknown: '未知', unregistered: '未挂号', registered: '已挂号',
  preconsulting: '预问诊中', after_visit: '就诊后',
};
const sessionKey = 'jev-annotation-session';
let datasets = [];
let intentLabels = [];
let session = null;
let view = null;
let evidence = [];
let busy = false;

function node(tag, content, className) {
  const element = document.createElement(tag);
  element.textContent = content ?? '';
  if (className) element.className = className;
  return element;
}

function feedback(message = '', error = false) {
  const notice = byId('status-message');
  notice.textContent = message;
  notice.hidden = !message;
  notice.classList.toggle('error', error);
}

async function api(path, {body, auth, file = false} = {}) {
  const headers = {};
  if (body) headers['Content-Type'] = 'application/json';
  if (auth) headers.Authorization = `Bearer ${auth.token}`;
  const response = await fetch(path, {
    cache: 'no-store', headers,
    method: body ? 'POST' : 'GET',
    body: body ? JSON.stringify(body) : undefined,
  });
  if (!response.ok) {
    const payload = await response.json().catch(() => ({}));
    const error = new Error(payload.error || `请求失败（${response.status}）`);
    error.status = response.status;
    throw error;
  }
  return file ? response.blob() : response.json();
}

async function run(operation) {
  if (busy) return;
  busy = true;
  feedback();
  const disabled = ['start', 'import-button', 'save', 'review', 'prev', 'next', 'paused', 'export', 'export-review'];
  disabled.forEach(id => { byId(id).disabled = true; });
  byId('annotation-form').inert = true;
  byId('annotation-form').setAttribute('aria-busy', 'true');
  try {
    await operation();
  } catch (error) {
    feedback(error instanceof TypeError ? '无法连接标注服务，请确认平台仍在运行后重试。' : error.message, true);
  } finally {
    busy = false;
    disabled.forEach(id => { byId(id).disabled = false; });
    byId('annotation-form').inert = false;
    byId('annotation-form').removeAttribute('aria-busy');
    byId('prev').disabled = !view || view.index <= 0;
    byId('next').disabled = !view || view.index >= view.count - 1;
    byId('start').disabled = datasets.length === 0;
  }
}

function storeSession(value) {
  try {
    if (value) localStorage.setItem(sessionKey, JSON.stringify(value));
    else localStorage.removeItem(sessionKey);
  } catch {
    // The server still retains progress when browser storage is unavailable.
  }
}

function rememberedSession() {
  try {
    return JSON.parse(localStorage.getItem(sessionKey));
  } catch {
    return null;
  }
}

function renderDatasets(selected) {
  const select = byId('dataset');
  select.replaceChildren();
  if (!datasets.length) select.add(new Option('请先导入数据', ''));
  for (const dataset of datasets) {
    select.add(new Option(`${dataset.label} · ${dataset.count} 条`, dataset.id));
  }
  if (datasets.some(dataset => dataset.id === selected)) select.value = selected;
  byId('start').disabled = datasets.length === 0;
}

function renderOptions() {
  const primary = byId('intent-options');
  primary.replaceChildren();
  [...intentLabels, 'clarify'].forEach((value, index) => {
    const input = node('input');
    input.type = 'radio';
    input.value = value;
    input.name = 'primary';
    input.id = `primary-${value}`;
    input.addEventListener('change', () => choose(value));
    const title = node('strong', labels[value].name);
    if (value !== 'clarify') title.append(node('span', value));
    const caption = node('span', labels[value].description, 'intent-description');
    const text = node('span', '', 'intent-text');
    text.append(title, caption);
    const label = node('label', '', 'intent');
    label.append(input, node('kbd', index + 1), text);
    primary.append(label);
  });
  for (const group of ['secondary', 'acceptable']) {
    const wrapper = byId(`${group}-options`);
    wrapper.replaceChildren();
    for (const value of intentLabels) {
      const input = node('input');
      input.id = `${group}-${value}`;
      input.type = 'checkbox';
      const label = node('label', '', 'chip');
      label.append(input, node('span', labels[value].name));
      wrapper.append(label);
    }
  }
}

function renderBriefing(briefing, version) {
  byId('guide-version').textContent = version;
  const guide = byId('briefing');
  guide.replaceChildren();
  let table = null;
  for (const raw of briefing.split(/\r?\n/)) {
    const line = raw.trim().replace(/[`*]/g, '');
    if (line.startsWith('|')) {
      if (/^\|[\s|:-]+\|$/.test(line)) continue;
      const heading = table === null;
      if (heading) {
        table = node('table');
        guide.append(table);
      }
      const row = table.insertRow();
      line.split('|').slice(1, -1).forEach(cell => row.append(node(heading ? 'th' : 'td', cell.trim())));
      continue;
    }
    table = null;
    if (line.startsWith('# ')) continue;
    if (line.startsWith('## ')) guide.append(node('h3', line.slice(3)));
    else if (line) guide.append(node('p', line.replace(/^- /, '• ')));
  }
}

function chosenPrimary() {
  const value = document.querySelector('input[name="primary"]:checked')?.value;
  return intentLabels.includes(value) ? value : null;
}

function applyChipRules(primary) {
  for (const value of intentLabels) {
    const input = byId(`secondary-${value}`);
    input.disabled = value === primary;
    if (input.disabled) input.checked = false;
  }
}

function choose(value) {
  const radio = byId(`primary-${value}`);
  if (!radio) return;
  radio.checked = true;
  const primary = chosenPrimary();
  byId('action').value = primary ? 'ROUTE' : 'CLARIFY';
  for (const label of intentLabels) byId(`acceptable-${label}`).checked = label === primary;
  applyChipRules(primary);
}

function renderDecision() {
  const decision = view.saved?.decision;
  const primary = decision?.primary_intent ?? null;
  byId('annotation-form').reset();
  if (primary) byId(`primary-${primary}`).checked = true;
  else if (decision?.policy_action === 'CLARIFY') byId('primary-clarify').checked = true;
  byId('action').value = decision?.policy_action ?? '';
  byId('comment').value = decision?.comment ?? '';
  for (const label of intentLabels) {
    byId(`secondary-${label}`).checked = decision?.secondary_intents?.includes(label) ?? false;
    byId(`acceptable-${label}`).checked = decision?.acceptable_intents?.includes(label) ?? false;
  }
  applyChipRules(primary);
  evidence = [...(decision?.evidence || [])];
  populateEvidenceFields();
  renderEvidence();
}

function evidenceSource() {
  const {user_input, history} = view.item.inputs;
  const field = byId('evidence-field').value;
  return field === 'user_input' ? user_input : history[Number(field.split('.')[1])].content;
}

function populateEvidenceFields() {
  const select = byId('evidence-field');
  select.replaceChildren(new Option('当前用户输入', 'user_input'));
  view.item.inputs.history.forEach((turn, index) => {
    select.add(new Option(`历史第 ${index + 1} 条 · ${turn.role === 'user' ? '用户' : '助手'}`, `history.${index}.content`));
  });
  byId('evidence-source').value = evidenceSource();
}

function renderEvidence() {
  const list = byId('evidence-list');
  list.replaceChildren();
  evidence.forEach((value, index) => {
    const row = node('li');
    const remove = node('button', '移除', 'quiet');
    remove.type = 'button';
    remove.addEventListener('click', () => {
      evidence.splice(index, 1);
      renderEvidence();
    });
    row.append(node('q', value.text), remove);
    list.append(row);
  });
}

function addEvidence() {
  const input = byId('evidence-source');
  const field = byId('evidence-field').value;
  const start = Array.from(input.value.slice(0, input.selectionStart)).length;
  const end = Array.from(input.value.slice(0, input.selectionEnd)).length;
  if (start >= end) {
    feedback('请先在原文框中选中证据片段。', true);
    input.focus();
    return;
  }
  // A textarea normalizes CRLF, so offsets come from the unmodified source.
  const original = Array.from(evidenceSource());
  let normalizedOffset = 0;
  let originalStart = 0;
  let originalEnd = 0;
  for (let index = 0; normalizedOffset < end; index += 1) {
    if (normalizedOffset === start) originalStart = index;
    if (original[index] === '\r' && original[index + 1] === '\n') index += 1;
    originalEnd = index + 1;
    normalizedOffset += 1;
  }
  const text = original.slice(originalStart, originalEnd).join('');
  if (!evidence.some(value => value.field === field && value.start === originalStart && value.end === originalEnd)) {
    evidence.push({field, start: originalStart, end: originalEnd, text});
  }
  feedback();
  renderEvidence();
}

function renderItem(data) {
  view = data;
  const {display_id, inputs} = data.item;
  const {stage, active_task} = inputs.context;
  byId('sample-id').textContent = `${display_id} · ${data.index + 1} / ${data.count}`;
  byId('query-text').textContent = inputs.user_input;
  byId('stage').textContent = stages[stage] ?? stage;
  byId('active-task').textContent = active_task ? `${labels[active_task].name} (${active_task})` : '无';
  const turns = byId('history');
  turns.replaceChildren();
  byId('no-history').hidden = inputs.history.length !== 0;
  for (const turn of inputs.history) {
    const turnNode = node('li', '', `turn ${turn.role}`);
    const role = turn.role === 'user' ? '用户' : '助手';
    turnNode.append(node('span', role), node('p', turn.content));
    turns.append(turnNode);
  }
  byId('item-status').textContent = ({completed: '已完成', review: '待复核'})[data.saved?.status] ?? '待标注';
  byId('item-status').dataset.status = data.saved?.status ?? '';
  const pending = data.count - data.done - data.review;
  byId('progress').textContent = `已完成 ${data.done}  ·  待复核 ${data.review}  ·  待标注 ${pending}`;
  byId('progress-bar').max = data.count;
  byId('progress-bar').value = data.done + data.review;
  byId('extras').open = Boolean(data.saved?.decision.comment || data.saved?.decision.secondary_intents?.length);
  byId('evidence-panel').open = Boolean(data.saved?.decision.evidence?.length);
  renderDecision();
}

async function openSession(identity) {
  const data = await api('/api/item', {auth: identity});
  session = identity;
  storeSession(session);
  byId('task-label').textContent = datasets.find(dataset => dataset.id === identity.dataset)?.label || '当前数据集';
  byId('task-annotator').textContent = identity.annotator;
  renderItem(data);
  byId('setup').hidden = true;
  byId('workspace').hidden = false;
}

function pick(group) {
  return intentLabels.filter(label => byId(`${group}-${label}`).checked);
}

function save(status) {
  if (!session || !view || busy) return;
  const primary_intent = chosenPrimary();
  const policy_action = byId('action').value || null;
  const comment = byId('comment').value.trim();
  if (status === 'review' && !comment) {
    byId('extras').open = true;
    byId('comment').focus();
    feedback('请填写需要复核的原因，再标记待复核。', true);
    return;
  }
  if (status === 'completed' && !primary_intent && policy_action !== 'CLARIFY') {
    feedback('请选择主意图，或按 5 提交澄清。', true);
    return;
  }
  if (status === 'completed' && (!policy_action || policy_action === 'ESCALATE')) {
    byId('extras').open = true;
    feedback('请选择路由动作。专业复核请填写原因并提交待复核。', true);
    return;
  }
  const decision = {
    primary_intent, policy_action, comment,
    secondary_intents: pick('secondary'), acceptable_intents: pick('acceptable'), evidence,
  };
  void run(async () => {
    const index = view.index;
    const body = {index, status, decision, revision: view.saved?.revision ?? 0};
    const data = await api('/api/save', {body, auth: session});
    renderItem(data);
    if (data.index !== index) byId('sample-title').scrollIntoView({block: 'nearest'});
    const result = status === 'review' ? '已标记待复核' : '已保存';
    feedback(data.index === index ? `${result}，已到本批最后一条。` : `${result}，已切换到下一条。`);
  });
}

function move(offset) {
  if (!session || !view || busy) return;
  const index = view.index + offset;
  if (index < 0 || index >= view.count) return;
  void run(async () => {
    renderItem(await api(`/api/item?index=${index}`, {auth: session}));
    byId('sample-title').scrollIntoView({block: 'nearest'});
  });
}

function download(review) {
  if (!session) return;
  void run(async () => {
    const blob = await api(`/api/export${review ? '?review=1' : ''}`, {auth: session, file: true});
    const link = node('a');
    link.href = URL.createObjectURL(blob);
    link.download = review ? 'blind-review.jsonl' : 'blind-annotations.jsonl';
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
    document.querySelector('.export-menu').open = false;
    feedback(review ? '已导出待复核记录。' : '已导出盲标记录。');
  });
}

byId('session-form').addEventListener('submit', event => {
  event.preventDefault();
  void run(async () => {
    const dataset = byId('dataset').value;
    const annotator = byId('annotator').value.trim();
    const passphrase = byId('passphrase').value;
    const result = await api('/api/session', {body: {dataset, annotator, passphrase}});
    byId('passphrase').value = '';
    await openSession({dataset, annotator, token: result.token});
  });
});

byId('import-form').addEventListener('submit', event => {
  event.preventDefault();
  const file = byId('import-file').files[0];
  if (!file) return;
  void run(async () => {
    const bytes = await file.arrayBuffer();
    let content;
    try {
      content = new TextDecoder('utf-8', {fatal: true}).decode(bytes);
    } catch {
      throw new Error('文件不是有效的 UTF-8 编码。');
    }
    const result = await api('/api/import', {body: {name: file.name, content}});
    if (!datasets.some(dataset => dataset.id === result.id)) datasets.push(result);
    renderDatasets(result.id);
    byId('import-form').reset();
    byId('import-panel').open = false;
    const duplicates = result.duplicates ? `，发现 ${result.duplicates} 条内容重复` : '';
    feedback(`${result.existing ? '已选中原有数据集' : '导入成功'}（${result.count} 条${duplicates}）。`);
  });
});

byId('paused').addEventListener('click', () => {
  if (!session) return;
  void run(async () => {
    try {
      await api('/api/logout', {auth: session, body: {}});
    } catch (error) {
      if (error.status !== 401) throw error;
    }
    byId('annotator').value = session.annotator;
    renderDatasets(session.dataset);
    byId('workspace').hidden = true;
    byId('setup').hidden = false;
    byId('query-text').replaceChildren();
    byId('history').replaceChildren();
    byId('annotation-form').reset();
    byId('evidence-list').replaceChildren();
    byId('evidence-field').replaceChildren();
    evidence = [];
    session = null;
    view = null;
    storeSession(null);
    feedback('已暂停。重新进入同一任务可继续。');
    byId('passphrase').focus();
  });
});

byId('annotation-form').addEventListener('submit', event => {
  event.preventDefault();
  save('completed');
});
byId('review').addEventListener('click', () => save('review'));
byId('prev').addEventListener('click', () => move(-1));
byId('next').addEventListener('click', () => move(1));
byId('export').addEventListener('click', () => download(false));
byId('export-review').addEventListener('click', () => download(true));
byId('evidence-field').addEventListener('change', () => { byId('evidence-source').value = evidenceSource(); });
byId('evidence-add').addEventListener('click', addEvidence);

document.addEventListener('keydown', event => {
  if (!view || busy || event.altKey || event.ctrlKey || event.metaKey || event.isComposing || event.repeat) return;
  if (event.target.closest('textarea, select, input:not([type="radio"]):not([type="checkbox"]), [contenteditable]')) return;
  const number = Number(event.key);
  if (/^[1-5]$/.test(event.key)) choose([...intentLabels, 'clarify'][number - 1]);
  else if (event.key === 'Enter' && !event.target.closest('button, summary, a')) save('completed');
  else if (event.key === 'ArrowLeft') move(-1);
  else if (event.key === 'ArrowRight') move(1);
  else if (event.key.toLowerCase() === 'r') save('review');
  else if (event.key === 'Escape') {
    renderDecision();
    feedback('已重置未保存输入。');
  } else return;
  event.preventDefault();
});

void run(async () => {
  const configuration = await api('/api/bootstrap');
  datasets = configuration.datasets;
  intentLabels = configuration.labels;
  const previous = rememberedSession();
  renderDatasets(previous?.dataset);
  renderOptions();
  renderBriefing(configuration.briefing, configuration.guide_version);
  if (configuration.builtin_error) feedback(configuration.builtin_error, true);
  if (previous) {
    byId('annotator').value = previous.annotator;
    try {
      await openSession(previous);
    } catch (error) {
      if ([401, 403, 404].includes(error.status)) storeSession(null);
      throw error;
    }
  }
});
