import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';

const source = readFileSync(new URL('../../static/js/ui.js', import.meta.url), 'utf8');
function setup() {
  const events = new Map();
  const boxes = ['a', 'b', 'c', 'd', 'e'].map((value) => ({
    value, checked: false, disabled: false, ancestorDisabled: false, visible: true,
    closest() { return this; },
    matches(selector) { return selector === ':disabled' && (this.disabled || this.ancestorDisabled); },
    getClientRects() { return this.visible ? [{}] : []; },
  }));
  const count = { textContent: '' };
  const panel = { hidden: true, querySelector: () => count };
  const root = { querySelectorAll: () => boxes, contains: (box) => boxes.includes(box),
    addEventListener: (name, listener) => events.set(name, listener) };
  const indicator = { textContent: '' };
  const window = {};
  const document = { getElementById: (id) => id === 'connection-status' ? indicator : null };
  let response;
  new Function('window', 'document', 'fetch', source)(window, document, (...args) => response(...args));
  return { ...window.OperatorUI, boxes, count, panel, root, indicator,
    respond: (fn) => { response = fn; },
    click(box, shiftKey = false) {
      box.checked = !box.checked;
      events.get('click')({ target: box, shiftKey });
      events.get('change')({ target: box });
    },
  };
}

test('shift range follows visible order without changing disabled or filtered rows', () => {
  const f = setup();
  const [a, b, c, d, e] = f.boxes;
  b.disabled = true;
  c.visible = false;
  const selection = f.selection(f.root, { panel: f.panel });
  f.click(e);
  f.click(a, true);
  assert.deepEqual(selection.values(), ['a', 'd', 'e']);
  f.click(e, true);
  assert.deepEqual(selection.values(), []);
});

test('shift select and deselect leave fieldset-disabled rows unchanged', () => {
  const f = setup();
  const [a, b, c, , e] = f.boxes;
  b.ancestorDisabled = c.ancestorDisabled = true;
  c.checked = true;
  const selection = f.selection(f.root, { panel: f.panel });
  f.click(a);
  f.click(e, true);
  assert.deepEqual(selection.values(), ['a', 'c', 'd', 'e']);
  f.click(a, true);
  assert.deepEqual(selection.values(), ['c']);
});

test('bulk controls count the current selection and hide after clearing it', () => {
  const f = setup();
  const selection = f.selection(f.root, { panel: f.panel });
  assert.equal(f.panel.hidden, true);
  f.click(f.boxes[1]);
  assert.equal(f.panel.hidden, false);
  assert.equal(f.count.textContent, 'Выбрано: 1');
  selection.clear();
  assert.deepEqual(selection.values(), []);
  assert.equal(f.panel.hidden, true);
  f.boxes[2].checked = true;
  selection.refresh();
  assert.equal(f.panel.hidden, false);
  assert.equal(f.count.textContent, 'Выбрано: 1');
});

test('transport failure is persistent until an HTTP response; domain errors stay local', async () => {
  const f = setup();
  f.respond(async () => { throw new TypeError('Failed to fetch'); });
  await assert.rejects(f.api('/api/cameras'), /связ/i);
  assert.match(f.indicator.textContent, /сервер/i);
  f.respond(async () => new Response(JSON.stringify({ detail: 'Нет кадров' }), { status: 503 }));
  await assert.rejects(f.api('/api/cameras'), { message: 'Нет кадров', status: 503 });
  assert.equal(f.indicator.textContent, '');
  f.respond(async () => { throw new DOMException('Aborted', 'AbortError'); });
  await assert.rejects(f.api('/api/cameras'), { name: 'AbortError' });
  assert.equal(f.indicator.textContent, '');
});

test('a broken response body after 200 is a connection failure', async () => {
  const f = setup();
  const body = new ReadableStream({
    start(controller) {
      controller.enqueue(new TextEncoder().encode('{'));
      controller.error(new TypeError('Connection terminated'));
    },
  });
  f.respond(async () => new Response(body, { status: 200 }));
  await assert.rejects(f.api('/api/cameras'), { connection: true });
  assert.match(f.indicator.textContent, /сервер/i);
});

test('invalid JSON is not a transport failure and an aborted body is silent', async () => {
  const f = setup();
  f.respond(async () => { throw new TypeError('Failed to fetch'); });
  await assert.rejects(f.api('/api/cameras'));
  const prior = f.indicator.textContent;
  const body = new ReadableStream({
    start(controller) { controller.error(new DOMException('Aborted', 'AbortError')); },
  });
  f.respond(async () => new Response(body, { status: 200 }));
  await assert.rejects(f.api('/api/cameras'), { name: 'AbortError' });
  assert.equal(f.indicator.textContent, prior);
  f.respond(async () => new Response('{', { status: 200 }));
  await assert.rejects(f.api('/api/cameras'), (error) => error.status === 200 && !error.connection);
  assert.equal(f.indicator.textContent, '');
});

for (const status of [502, 503, 504]) {
  test(`gateway ${status} without app detail is a connection failure`, async () => {
    const f = setup();
    f.respond(async () => Response.json({ error: 'Gateway unavailable' }, { status }));
    await assert.rejects(f.api('/api/cameras'), { status, connection: true });
    assert.match(f.indicator.textContent, /сервер/i);
    const detail = { code: 'CAMERA_OFFLINE' };
    f.respond(async () => Response.json({ detail }, { status: 503 }));
    await assert.rejects(f.api('/api/cameras'), (error) => error.status === 503
      && error.detail.code === 'CAMERA_OFFLINE' && !error.connection);
    assert.equal(f.indicator.textContent, '');
  });
}
