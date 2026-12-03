import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';

const source = readFileSync(new URL('../../static/js/ui.js', import.meta.url), 'utf8');
function setup() {
  const events = new Map();
  const boxes = ['a', 'b', 'c', 'd', 'e'].map((value) => ({
    value, checked: false, disabled: false, visible: true, closest() { return this; },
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
