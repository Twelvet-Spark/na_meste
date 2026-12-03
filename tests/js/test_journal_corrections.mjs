// Time-correction controller state contracts, without a model, network, or production data.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';

class Node {
  constructor(id) { this.id = id; this.value = ''; this.hidden = false; this.disabled = false; this.checked = false; this.children = []; this.dataset = { visitId: 'visit' }; }
  setAttribute() {}
  removeAttribute() {}
  toggleAttribute() {}
  addEventListener() {}
  dispatchEvent() {}
  querySelectorAll() { return []; }
  replaceChildren(...children) { this.children = children; }
  append(child) { this.children.push(child); }
  getAttribute() { return null; }
  focus() {}
  reportValidity() { return Boolean(this.value); }
}
const nodes = new Map();
const get = (id) => { if (!nodes.has(id)) nodes.set(id, new Node(id)); return nodes.get(id); };
const applied = [];
let rejectApply = true, sequence = 0;
const context = {
  console, Event: class {}, CustomEvent: class {},
  Option: class { constructor(text, value) { this.textContent = text; this.value = value; } },
  document: { getElementById: get, createElement: (name) => new Node(name) },
  window: { addEventListener() {}, OperatorUI: {
    newRequestId: () => `request-${++sequence}`,
    message: (node, text) => { node.textContent = text; },
    api: async (url, options) => {
      if (url === '/api/employees') return [];
      if (url.endsWith('/time/preview')) {
        const selection = JSON.parse(options.body);
        return { selection, preview_sha256: 'f'.repeat(64), rows: [{ employee_name: 'Employee', date: '2026-03-10', method: 'FINAL', before_ms: 0, after_ms: 1000, delta_ms: 1000 }] };
      }
      if (url.endsWith('/time/apply')) {
        applied.push(options.body);
        if (rejectApply) throw Object.assign(new Error('Unavailable'), { status: 503 });
        return { operation_id: 'operation' };
      }
      return { items: [] };
    },
  } },
};
vm.runInNewContext(fs.readFileSync(new URL('../../static/js/journal_corrections.js', import.meta.url), 'utf8'), context);
const controller = context.window.JournalCorrections;
const visit = { employee_id: 7, employee_name: 'Employee', time_bounds: {
  started_at: '2026-03-10T09:00:00.123000+05:00', ended_at: '2026-03-10T09:00:01.123000+05:00',
} };
controller.update(visit);
await new Promise(setImmediate);
assert.equal(get('time-start').value, '2026-03-10T09:00:00.123', 'Native datetime-local defaults must not contain six fractional digits');
assert.equal(get('time-end').value, '2026-03-10T09:00:01.123');
assert.match(get('time-owner').textContent, /Employee/);
controller.setLoading(true);
assert.equal(get('time-fields').disabled, true, 'Refresh must not race a time mutation');
controller.setLoading(false);
assert.equal(get('time-fields').disabled, false);

get('time-actor').value = 'Operator'; get('time-reason').value = 'Verified interval';
await get('time-form').onsubmit({ preventDefault() {} });
assert.equal(get('time-result').hidden, false);
controller.update(visit, { evidenceOnly: true });
assert.equal(get('time-result').hidden, false, 'Image expiry must not discard an independent time preview');
controller.update(visit);
assert.equal(get('time-result').hidden, true, 'Explicit metadata refresh must invalidate the preview');

await get('time-form').onsubmit({ preventDefault() {} });
get('time-confirm').checked = true;
get('time-apply').onclick();
await new Promise(setImmediate);
assert.equal(get('time-fields').disabled, true, 'Uncertain mutation freezes its inputs');
assert.equal(controller.locked(), true, 'Refresh must not discard an uncertain mutation');
get('time-reason').value = 'Different reason must not affect retry';
rejectApply = false;
get('time-apply').onclick();
await new Promise(setImmediate);
assert.equal(applied.length, 2);
assert.equal(applied[0], applied[1], 'Retry must retain the complete original payload and request ID');
assert.equal(JSON.parse(applied[1]).employee_id, 7);
assert.equal(controller.locked(), false);
console.log('Time correction millisecond inputs, refresh ownership, independent expiry, and frozen retry checks passed.');
