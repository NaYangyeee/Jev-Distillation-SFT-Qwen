import assert from 'node:assert/strict';
import { spawn, spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync } from 'node:fs';
import { mkdir, mkdtemp, readFile, readdir, realpath, rm, writeFile } from 'node:fs/promises';
import { createServer } from 'node:net';
import { tmpdir } from 'node:os';
import { basename, delimiter, dirname, join, resolve } from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';
import { fileURLToPath } from 'node:url';

const repo = fileURLToPath(new URL('../', import.meta.url));
const python = process.env.ANNOTATION_TEST_PYTHON || 'python';
const chrome = [
  process.env.ANNOTATION_TEST_CHROME,
  'C:/Program Files/Google/Chrome/Application/chrome.exe',
  'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
  '/usr/bin/google-chrome', '/usr/bin/chromium',
].find(path => path && existsSync(path));
assert(chrome, 'Set ANNOTATION_TEST_CHROME to a Chromium browser executable.');
assert.equal(typeof WebSocket, 'function', 'Use Node.js 22 or newer.');

const teacherSentinel = 'FIXTURE_ANSWER_MUST_NOT_LEAK';
const fileSentinel = 'FIXTURE_LABEL_IN_ORIGINAL_FILENAME';
const commentSentinel = '标注者甲的模拟备注';
const fixtures = [
  ['所以我现在应该挂什么科？', 'registered', 'triage', [
    { role: 'user', content: '这个是模拟会话。' },
    { role: 'assistant', content: '你想先处理哪件事？' },
  ]],
  ['医生已经预约了，请帮我整理病史。', 'registered', 'preconsult', []],
  ['📍先告诉我医院地址，再帮我整理主诉。', 'unknown', null, []],
  ['陪我玩一局猜词。', 'unknown', null, []],
  ['没有。', 'unknown', null, []],
  ['模拟样本中出现急危提示，需单独复核。', 'unknown', null, []],
  ['我想查一个报告，但上次的编号找不到了。', 'after_visit', 'info', []],
];

function pythonJson(value) {
  if (Array.isArray(value)) return `[${value.map(pythonJson).join(', ')}]`;
  if (value && typeof value === 'object') {
    return `{${Object.keys(value).sort().map(key => `${JSON.stringify(key)}: ${pythonJson(value[key])}`).join(', ')}}`;
  }
  return JSON.stringify(value);
}

function fixtureRow(index) {
  // The final pair has distinct IDs but the same observable inputs.
  const [user_input, stage, active_task, history] = fixtures[index] || [
    `模拟数据容量测试 ${Math.min(index, 998)}`, 'unknown', null, [],
  ];
  const id = `browser-fixture-${String(index).padStart(4, '0')}`;
  const inputs = { user_input, history, context: { stage, active_task } };
  const inputHash = createHash('sha256').update(pythonJson(inputs)).digest('hex');
  return {
    record_id: id,
    policy_version: 'care-prep-v1',
    partition: 'unassigned',
    grouping: { family_id: id, session_group_id: null, patient_group_id: null, site_id: null,
      occurred_at: null, generator_seed_group_id: null, semantic_cluster_id: null },
    source: { kind: 'manual_roleplay', rights_status: 'synthetic_no_patient_source', external_transfer_authorized: false },
    inputs,
    annotation: { primary_intent: null, secondary_intents: [], acceptable_intents: [],
      needs_clarification: null, policy_action: null, risk_trigger: null,
      risk_review_status: 'not_assessed', review_status: 'pending', annotators: [], evidence: [] },
    teacher_outputs: [{ teacher_id: teacherSentinel, model_version: 'synthetic',
      teacher_policy_version: 'care-prep-v1', prediction: 'other', probabilities: null,
      probability_semantics: 'hard_label_only', calibration_status: 'not_calibrated',
      eligible_for_soft_kd: false, input_hash: inputHash }],
    provenance: { source_tags: [teacherSentinel] },
  };
}

async function until(check, message, timeout = 10000) {
  const end = Date.now() + timeout;
  let lastError;
  do {
    try {
      const value = await check();
      if (value) return value;
    } catch (error) {
      lastError = error;
    }
    await delay(30);
  } while (Date.now() < end);
  throw new Error(message, { cause: lastError });
}

async function freePort() {
  const listener = createServer();
  await new Promise((resolve, reject) => listener.once('error', reject).listen(0, '127.0.0.1', resolve));
  const { port } = listener.address();
  await new Promise(resolve => listener.close(resolve));
  return port;
}

function startChild(program, args, env) {
  const child = spawn(program, args, { cwd: repo, env, windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'] });
  let log = '';
  for (const stream of [child.stdout, child.stderr]) {
    stream.on('data', data => { log = (log + data.toString()).slice(-12000); });
  }
  child.on('error', error => { log += error.message; });
  return { child, log: () => log };
}

async function stopChild(processInfo) {
  if (!processInfo || processInfo.child.exitCode !== null || processInfo.child.signalCode !== null) return;
  processInfo.child.kill();
  await until(() => processInfo.child.exitCode !== null || processInfo.child.signalCode !== null,
    'Child process did not stop', 5000);
}

async function connect(url) {
  const socket = new WebSocket(url);
  await new Promise((resolve, reject) => {
    socket.addEventListener('open', resolve, { once: true });
    socket.addEventListener('error', reject, { once: true });
  });
  let request = 0;
  const pending = new Map();
  socket.addEventListener('message', event => {
    const { id, result, error } = JSON.parse(event.data);
    if (!pending.has(id)) return;
    const { resolve, reject, timer } = pending.get(id);
    pending.delete(id);
    clearTimeout(timer);
    if (error) reject(new Error(error.message));
    else resolve(result);
  });
  socket.addEventListener('close', () => {
    for (const { reject, timer } of pending.values()) {
      clearTimeout(timer);
      reject(new Error('Browser connection closed'));
    }
    pending.clear();
  });
  return {
    close: () => socket.close(),
    command(method, params = {}) {
      const id = ++request;
      return new Promise((resolve, reject) => {
        const timer = setTimeout(() => {
          pending.delete(id);
          reject(new Error(`Timed out running browser command ${method}`));
        }, 15000);
        pending.set(id, { resolve, reject, timer });
        socket.send(JSON.stringify({ id, method, params }));
      });
    },
  };
}

async function startBrowser(profile) {
  const portFile = join(profile, 'DevToolsActivePort');
  await rm(portFile, { force: true });
  const browser = startChild(chrome, [
    '--headless=new', '--remote-debugging-port=0', `--user-data-dir=${profile}`,
    '--no-first-run', '--disable-background-networking', '--disable-default-apps',
    '--disable-sync', '--window-size=1440,1050', 'about:blank',
  ]);
  try {
    const port = (await until(() => readFile(portFile, 'utf8'), 'Chrome DevTools did not start')).split(/\r?\n/)[0];
    const targets = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
    return { browser, page: await connect(targets.find(target => target.type === 'page').webSocketDebuggerUrl) };
  } catch (error) {
    await stopChild(browser);
    throw new Error(`Could not start the test browser. ${browser.log()}`, { cause: error });
  }
}

async function closeBrowser(browser, page) {
  if (!browser) return;
  if (page) await page.command('Browser.close').catch(() => {});
  await until(() => browser.child.exitCode !== null || browser.child.signalCode !== null,
    'Chrome did not close', 5000).catch(() => stopChild(browser));
  page?.close();
}

const tempRoot = await realpath(tmpdir());
const tempPrefix = 'jev-annotation-browser-';
const temp = await realpath(await mkdtemp(join(tempRoot, tempPrefix)));
assert(dirname(temp) === tempRoot && basename(temp).startsWith(tempPrefix));
const screenshot = process.argv[2] ? resolve(process.argv[2]) : null;
const downloads = join(temp, 'downloads');
const fixturePath = join(temp, `${fileSentinel}.jsonl`);
const database = join(temp, 'annotation.sqlite3');
const profile = join(temp, 'chrome-profile');
const port = await freePort();
const appUrl = `http://127.0.0.1:${port}`;
const env = { ...process.env, PYTHONPATH: [join(repo, '.venv', 'prep-deps'), process.env.PYTHONPATH].filter(Boolean).join(delimiter) };
let server, browser, page;
let screenshotBytes;

async function startServer() {
  server = startChild(python, ['-B', 'annotation_platform/server.py', '--port', String(port),
    '--db', database, '--no-builtin', '--no-browser'], env);
  await until(async () => (await fetch(`${appUrl}/api/bootstrap`)).ok, 'Annotation server did not start');
}

async function evaluate(expression) {
  const result = await page.command('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true });
  if (result.exceptionDetails) {
    throw new Error(result.exceptionDetails.exception?.description || result.exceptionDetails.text);
  }
  return result.result.value;
}

const get = selector => `document.querySelector(${JSON.stringify(selector)})`;
const read = selector => evaluate(`${get(selector)}?.textContent.trim()`);
const visible = selector => evaluate(`Boolean(${get(selector)}?.getClientRects().length)`);
const click = selector => evaluate(`${get(selector)}.click()`);
const setValue = (selector, value) => evaluate(`(() => {
  const control = ${get(selector)};
  control.value = ${JSON.stringify(value)};
  control.dispatchEvent(new Event('input', {bubbles:true}));
  control.dispatchEvent(new Event('change', {bubbles:true}));
})()`);
const browserFetch = (path, options) => evaluate(`(async () => {
  const response = await fetch(${JSON.stringify(path)}, ${JSON.stringify(options)});
  return {status: response.status, body: await response.text()};
})()`);
const requestJson = (path, body, token) => browserFetch(path, {
  method: 'POST', headers: { 'Content-Type': 'application/json', ...(token ? { Authorization: `Bearer ${token}` } : {}) },
  body: JSON.stringify(body),
});

async function expectedQuery(index) {
  await until(async () => await read('#query-text') === fixtures[index][0], `Sample ${index + 1} did not appear`);
}

async function openApp() {
  ({ browser, page } = await startBrowser(profile));
  await page.command('Browser.setDownloadBehavior', { behavior: 'allow', downloadPath: downloads });
  await page.command('Page.navigate', { url: appUrl });
  await until(() => visible('#start, #workspace'), 'The app did not render');
  await until(() => evaluate('document.querySelector("link[rel=stylesheet]")?.sheet?.cssRules.length > 0'),
    'The app stylesheet did not load');
}

async function importFixture(path) {
  await evaluate(`${get('#import-panel')}.open = true`);
  const { root } = await page.command('DOM.getDocument');
  const { nodeId } = await page.command('DOM.querySelector', { nodeId: root.nodeId, selector: '#import-file' });
  await page.command('DOM.setFileInputFiles', { nodeId, files: [path] });
  await click('#import-button');
}

async function signIn(name, passphrase) {
  await setValue('#annotator', name);
  await setValue('#passphrase', passphrase);
  await click('#start');
}

const keys = {
  Enter: ['Enter', 13], ArrowLeft: ['ArrowLeft', 37], ArrowRight: ['ArrowRight', 39],
  r: ['KeyR', 82],
};

async function press(key) {
  const [code, windowsVirtualKeyCode] = keys[key] || [`Digit${key}`, key.charCodeAt(0)];
  const parameters = { key, code, windowsVirtualKeyCode };
  await page.command('Input.dispatchKeyEvent', { type: 'keyDown', ...parameters, ...(key.length === 1 ? { text: key } : {}) });
  await page.command('Input.dispatchKeyEvent', { type: 'keyUp', ...parameters });
}

async function saveAndNext(key, index) {
  await evaluate('document.activeElement.blur()');
  await press(key);
  const start = performance.now();
  await press('Enter');
  await expectedQuery(index);
  return performance.now() - start;
}

function assertBlind(value) {
  for (const hidden of [teacherSentinel, fileSentinel, 'teacher_outputs', 'source_tags']) {
    assert(!value.includes(hidden), `Blind response leaked ${hidden}`);
  }
}

async function download(selector) {
  const existing = new Set(await readdir(downloads));
  await click(selector);
  const filename = await until(async () => (await readdir(downloads))
    .find(file => !existing.has(file) && file.endsWith('.jsonl')), 'JSONL download did not finish');
  const path = join(downloads, filename);
  const records = (await readFile(path, 'utf8')).trim().split(/\r?\n/).map(line => JSON.parse(line));
  return { path, records };
}

function validatePackets(path, annotator) {
  const program = `import sys
sys.path.insert(0, '实验准备')
from care_contract import hash_inputs, read_jsonl
from merge_annotations import packet_issue
source = {row['record_id']: row for row in read_jsonl(sys.argv[1])}
for packet in read_jsonl(sys.argv[2]):
    row = source[packet['record_id']]
    issue = packet_issue(packet, row, hash_inputs(row['inputs']), sys.argv[3], 'agent')
    assert issue is None, issue
`;
  const checked = spawnSync(python, ['-B', '-c', program, fixturePath, path, annotator], {
    cwd: repo, env: { ...env, PYTHONUTF8: '1' }, encoding: 'utf8', windowsHide: true,
  });
  assert.equal(checked.status, 0, checked.stderr || checked.error?.message);
}

try {
  await mkdir(downloads);
  const rows = Array.from({ length: 1000 }, (_, index) => fixtureRow(index));
  const fixture = rows.map(row => JSON.stringify(row)).join('\n') + '\n';
  await writeFile(fixturePath, fixture);
  await startServer();
  await openApp();

  assert.equal((await browserFetch('/api/item')).status, 401);
  assert.equal((await browserFetch('/api/export')).status, 401);

  const invalid = { ...rows[0], inputs: { ...rows[0].inputs, context: { stage: 'invalid', active_task: null } } };
  assert.equal((await requestJson('/api/import', { name: 'invalid.json', content: JSON.stringify([invalid]) })).status, 400);
  assert.equal((await requestJson('/api/import', { name: 'duplicate.jsonl', content: [rows[0], rows[0]].map(x => JSON.stringify(x)).join('\n') })).status, 400);
  await importFixture(fixturePath);
  await until(() => evaluate('Boolean(document.querySelector("#dataset")?.value)'), '1000-record file import failed', 15000);
  const dataset = await evaluate(`${get('#dataset')}.value`);
  const bootstrap = await browserFetch('/api/bootstrap');
  assertBlind(bootstrap.body);
  assert.deepEqual(JSON.parse(bootstrap.body).datasets.map(({ id, count, duplicates }) => ({ id, count, duplicates })),
    [{ id: dataset, count: 1000, duplicates: 1 }]);

  const annotator = 'Fixture_Browser_A';
  const passphrase = 'fixture-a-standalone';
  await signIn(annotator, passphrase);
  await expectedQuery(0);
  assert.equal(await evaluate('document.querySelector("[name=primary]:checked")?.value ?? null'), null);
  const context = await read('#history');
  const userTurn = context.indexOf(fixtures[0][3][0].content);
  const assistantTurn = context.indexOf(fixtures[0][3][1].content);
  assert(userTurn >= 0 && userTurn < assistantTurn);
  assert.match(await read('#stage'), /已挂号|registered/i);
  assert.match(await read('#active-task'), /导诊|triage|分诊/i);
  assertBlind(await evaluate('document.body.innerText'));

  const manualSession = await requestJson('/api/session', { dataset, annotator, passphrase });
  assert.equal(manualSession.status, 200);
  const token = JSON.parse(manualSession.body).token;
  assert(token);
  const blindItem = await browserFetch('/api/item?index=0', { headers: { Authorization: `Bearer ${token}` } });
  assert.equal(blindItem.status, 200);
  assertBlind(blindItem.body);

  if (screenshot) {
    const capture = await page.command('Page.captureScreenshot', { format: 'png', captureBeyondViewport: true });
    screenshotBytes = Buffer.from(capture.data, 'base64');
  }

  await evaluate(`${get('#extras')}.open = true`);
  await evaluate(`${get('#comment')}.focus()`);
  await press('1');
  assert.equal(await evaluate('document.querySelector("[name=primary]:checked")?.value ?? null'), null);
  await setValue('#comment', commentSentinel);
  const timings = [await saveAndNext('1', 1), await saveAndNext('2', 2)];
  await press('ArrowLeft');
  await expectedQuery(1);
  assert.equal(await evaluate('document.querySelector("[name=primary]:checked")?.value ?? null'), 'preconsult');
  await press('ArrowRight');
  await expectedQuery(2);
  await click('[name=primary][value=info]');
  await evaluate(`${get('#extras')}.open = true`);
  await click('#secondary-preconsult');
  await evaluate(`${get('#evidence-panel')}.open = true`);
  await evaluate(`(() => {
    const source = ${get('#evidence-source')};
    const offset = source.value.indexOf('医院地址');
    source.setSelectionRange(offset, offset + '医院地址'.length);
  })()`);
  await click('#evidence-add');
  const started = performance.now();
  await click('#save');
  await expectedQuery(3);
  timings.push(performance.now() - started);
  timings.push(await saveAndNext('4', 4));
  timings.push(await saveAndNext('5', 5));

  await click('[name=primary][value=triage]');
  await evaluate(`${get('#extras')}.open = true`);
  await setValue('#action', 'ESCALATE');
  await setValue('#comment', '模拟急危描述，交独立复核。');
  await evaluate('document.activeElement.blur()');
  await press('r');
  await expectedQuery(6);
  await click('[name=primary][value=info]');
  await evaluate(`${get('#extras')}.open = true`);
  await setValue('#action', 'CLARIFY');
  await click('#save');
  await until(async () => (await read('#query-text'))?.includes('容量测试'), 'Review item did not advance');
  assert.match(await read('#progress'), /已完成\s*6/);
  assert.match(await read('#progress'), /待复核\s*1/);

  await closeBrowser(browser, page);
  browser = page = undefined;
  await stopChild(server);
  await startServer();
  await openApp();
  await until(async () => (await read('#query-text'))?.includes('容量测试'), 'Progress did not resume after restarting both processes');

  const exported = await download('#export');
  assert.equal(exported.records.length, 6, 'Completed export must contain each completed row exactly once');
  assert.deepEqual(exported.records.map(row => row.annotation.primary_intent), ['triage', 'preconsult', 'info', 'other', null, 'info']);
  assert.equal(exported.records[0].comment, commentSentinel);
  assert.deepEqual(exported.records[2].annotation.secondary_intents, ['preconsult']);
  assert.equal(exported.records[2].annotation.evidence[0].text, '医院地址');
  assert.equal(exported.records[4].annotation.policy_action, 'CLARIFY');
  assert.equal(exported.records[5].annotation.policy_action, 'CLARIFY');
  assert.equal(exported.records[5].annotation.needs_clarification, true);
  assert(exported.records.every(row => row.annotation.review_status === 'pending' && row.annotation.risk_trigger === null));
  assertBlind(JSON.stringify(exported.records));
  validatePackets(exported.path, annotator);

  const reimport = await requestJson('/api/import', { name: `${fileSentinel}.json`, content: JSON.stringify(rows.toReversed()) });
  assert.equal(reimport.status, 200);
  assertBlind(reimport.body);
  assert.equal(JSON.parse(reimport.body).id, dataset);
  assert.equal(JSON.parse(reimport.body).existing, true);
  assert.equal(JSON.parse(reimport.body).duplicates, 1);
  const wrongPassphrase = await requestJson('/api/session', { dataset, annotator, passphrase: 'wrong-passphrase' });
  assert([401, 403].includes(wrongPassphrase.status));
  assert(!wrongPassphrase.body.includes(commentSentinel));
  const newSession = await requestJson('/api/session', { dataset, annotator, passphrase });
  const restartedToken = JSON.parse(newSession.body).token;
  const reviewExport = await download('#export-review');
  assert.equal(reviewExport.records.length, 1);
  const [reviewPacket] = reviewExport.records;
  assert.equal(reviewPacket.record_id, rows[5].record_id);
  assert.equal(reviewPacket.annotation.primary_intent, null);
  assert.equal(reviewPacket.annotation.policy_action, null);
  assert.equal(reviewPacket.annotation_platform.proposed_annotation.policy_action, 'ESCALATE');
  assertBlind(JSON.stringify(reviewPacket));
  validatePackets(reviewExport.path, annotator);

  const decision = { primary_intent: 'triage', secondary_intents: [], acceptable_intents: [],
    policy_action: 'ROUTE', evidence: [], comment: commentSentinel };
  decision.acceptable_intents = exported.records[0].annotation.acceptable_intents;
  const repeated = await requestJson('/api/save', { index: 0, revision: 0, status: 'completed', decision }, restartedToken);
  assert.equal(repeated.status, 200, 'An identical repeated save must be idempotent');
  const staleEdit = await requestJson('/api/save', { index: 0, revision: 0, status: 'completed',
    decision: { ...decision, primary_intent: 'other' } }, restartedToken);
  assert.equal(staleEdit.status, 409);
  const invalidEvidence = await requestJson('/api/save', { index: 0, revision: 1, status: 'completed',
    decision: { ...decision, evidence: [{ field: 'user_input', start: 0,
      end: fixtures[0][0].length + 100, text: fixtures[0][0] }] } }, restartedToken);
  assert.equal(invalidEvidence.status, 400);
  const repeatExport = await browserFetch('/api/export', { headers: { Authorization: `Bearer ${restartedToken}` } });
  assert.equal(repeatExport.body.trim().split(/\r?\n/).length, 6);
  assert.equal(JSON.parse(repeatExport.body.split(/\r?\n/)[0]).annotation_platform.revision, 1);

  const second = await requestJson('/api/session', { dataset, annotator: 'Fixture_Browser_B', passphrase: 'fixture-b-standalone' });
  assert.equal(second.status, 200);
  const otherToken = JSON.parse(second.body).token;
  const secondItem = await browserFetch('/api/item?index=0', { headers: { Authorization: `Bearer ${otherToken}` } });
  assert.equal(secondItem.status, 200);
  assertBlind(secondItem.body);
  assert(!secondItem.body.includes(commentSentinel));
  assert.equal(JSON.parse(secondItem.body).saved, null);
  const different = await requestJson('/api/save', { index: 0, revision: 0, status: 'completed',
    decision: { ...decision, primary_intent: 'info', comment: '模拟分歧' } }, otherToken);
  assert.equal(different.status, 200);
  const secondExport = await browserFetch('/api/export', { headers: { Authorization: `Bearer ${otherToken}` } });
  assert.equal(secondExport.status, 200);
  assert.equal(JSON.parse(secondExport.body.trim()).annotation.primary_intent, 'info');
  assert(!secondExport.body.includes(commentSentinel));
  assert.equal(await readFile(fixturePath, 'utf8'), fixture);

  await click('#paused');
  await until(() => visible('#start'), 'Pausing did not return to sign-in');
  await signIn(annotator, passphrase);
  await expectedQuery(1);
  await click('#prev');
  await expectedQuery(0);
  const concurrent = await requestJson('/api/save', { index: 0, revision: 1, status: 'completed',
    decision: { ...decision, comment: '模拟另一页先保存。' } }, restartedToken);
  assert.equal(concurrent.status, 200);
  const retainedComment = '模拟保存冲突时的未提交备注。';
  await setValue('#comment', retainedComment);
  await click('#save');
  await until(async () => (await read('#status-message'))?.includes('其他页面更新'), 'The stale browser edit did not show a conflict');
  assert.equal(await evaluate(`${get('#comment')}.value`), retainedComment);
  assert.equal(await read('#query-text'), fixtures[0][0]);

  if (screenshotBytes) await writeFile(screenshot, screenshotBytes);
  console.log(JSON.stringify({ recordsImported: 1000, completed: 6, review: 1, browsersAfterRestart: 1,
    saveAndNextMs: timings.map(value => Math.round(value)), maxMs: Math.round(Math.max(...timings)), screenshot }, null, 2));
} catch (error) {
  console.error('Server log:', server?.log());
  console.error('Browser log:', browser?.log());
  if (page) console.error('Browser text:', await evaluate('document.body.innerText').catch(() => ''));
  throw error;
} finally {
  await closeBrowser(browser, page);
  await stopChild(server);
  await rm(temp, { recursive: true, force: true, maxRetries: 6, retryDelay: 100 });
}
