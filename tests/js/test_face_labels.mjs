import assert from 'node:assert/strict';
import { test } from 'node:test';
import { cameraChoices, createLabelAttempt, createSessionAttempt, createSessionReads, groupQuery, labelChangeCount, labelShortcut } from '../../static/js/face_label_state.mjs';
import {
  canPromoteSample, createPromotionAttempt, createCameraRemovalAttempt, submitCameraMutation,
  applyCameraRemovalReceipt, updateCameraPublication,
} from '../../static/js/camera_reference_state.mjs';

const snapshot = (incarnation, revision) => ({ id: 7, name: 'Вход', enabled: true, incarnation,
  attendance: { source_revision: revision }, profile: { ai_enabled: true } });

test('refreshing a replaced camera forces explicit reselection, never copies the new identity into a start request', () => {
  const original = cameraChoices([snapshot('original', 2)])[0];
  const replacement = cameraChoices([snapshot('replacement', 3)])[0];
  const draft = { role: 'REFERENCE', duration_minutes: 30, cameras: [original.source] };
  const attempt = createSessionAttempt(draft, null, () => 'request-a');
  assert.deepEqual(attempt.payload.cameras, [{ camera_id: 7, incarnation: 'original', source_revision: 2 }]);
  assert.notEqual(original.key, replacement.key);
  assert.notEqual(original.key, cameraChoices([snapshot('original', 3)])[0].key);
  assert.equal(createSessionAttempt(draft, attempt, () => 'request-b'), attempt);
  assert.equal(createSessionAttempt({ ...draft, cameras: [replacement.source] }, attempt, () => 'request-b').payload.request_id, 'request-b');
});

test('a pending sessions read cannot restore an active session after an immediate stop', async () => {
  const requests = createSessionReads();
  let session = { state: 'ACTIVE' };
  let finishOldRead;
  const oldRead = requests.run(() => new Promise((resolve) => { finishOldRead = resolve; }), (data) => {
    session = data;
  });
  requests.cancel();
  session = { state: 'STOPPED' };
  finishOldRead({ state: 'ACTIVE' });
  await oldRead;
  assert.equal(session.state, 'STOPPED');
  await requests.run(() => Promise.resolve({ state: 'EXPIRED' }), (data) => { session = data; });
  assert.equal(session.state, 'EXPIRED');
});

test('a mixed track submits only explicitly selected, available samples and their viewed revisions', () => {
  const samples = [
    { id: 'sample-a', label_revision: 2, candidate_name: 'Подсказка', promoted: false },
    { id: 'sample-b', label_revision: 1, promoted: false },
    { id: 'sample-c', label_revision: 9, promoted: false },
    { id: 'sample-d', label_revision: 3, promoted: true },
  ];
  const selection = { groupId: 'track', samples, selected: ['sample-a', 'sample-c', 'sample-d', 'different-track'],
    available: new Set(['sample-a', 'sample-b', 'sample-d']), decision: 'EMPLOYEE', activeEmployees: new Map([['19', { id: '19', created_at: '2026-12-01T00:00:00Z' }]]) };
  assert.equal(createLabelAttempt({ ...selection, employeeId: '' }, () => 'request'), null);
  assert.equal(createLabelAttempt({ ...selection, employeeId: '1' }, () => 'request'), null);
  assert.deepEqual(createLabelAttempt({ ...selection, employeeId: '19' }, () => 'request'), {
    request_id: 'request', group_id: 'track', samples: [{ id: 'sample-a', label_revision: 2 }], decision: 'EMPLOYEE',
    employee_id: '19', employee_created_at: '2026-12-01T00:00:00Z',
  });
  assert.deepEqual(createLabelAttempt({ ...selection, decision: 'SKIPPED', employeeId: '19' }, () => 'request'), {
    request_id: 'request', group_id: 'track', samples: [{ id: 'sample-a', label_revision: 2 }], decision: 'SKIPPED',
  });
  assert.equal(createLabelAttempt({ ...selection, selected: ['sample-c'], decision: 'NON_EMPLOYEE' }, () => 'request'), null);
});

test('confirming an employee label counts the corrections, not already matching or unselected samples', () => {
  const samples = [
    { id: 'already', decision: 'EMPLOYEE', labeled_employee_id: '19' },
    { id: 'other-person', decision: 'EMPLOYEE', labeled_employee_id: '27' },
    { id: 'unselected', decision: 'SKIPPED', labeled_employee_id: null },
  ];
  assert.equal(labelChangeCount(samples, {
    decision: 'EMPLOYEE', employee_id: '19', samples: [{ id: 'already' }, { id: 'other-person' }],
  }), 1);
});

test('an ambiguous label result can resend the exact frozen body, not a fresh revision or request id', () => {
  const row = { id: 'sample-a', label_revision: 4 };
  const selected = ['sample-a'];
  const payload = createLabelAttempt({ groupId: 'track', samples: [row], selected, available: new Set(selected), decision: 'NON_EMPLOYEE' }, () => 'same-id');
  row.label_revision = 5;
  selected.length = 0;
  assert.deepEqual(JSON.parse(JSON.stringify(payload)), {
    request_id: 'same-id', group_id: 'track', samples: [{ id: 'sample-a', label_revision: 4 }], decision: 'NON_EMPLOYEE',
  });
});

test('pagination preserves server filters and drops the opaque cursor on filter change', () => {
  const filters = { camera_id: '9', session_id: '', status: 'SKIPPED', candidate_id: 'none' };
  const cursor = 'opaque+id=2&limit=999';
  const page = groupQuery(filters, cursor);
  assert.deepEqual(Object.fromEntries(new URLSearchParams(page)), { camera_id: '9', status: 'SKIPPED', candidate_id: 'none', cursor, limit: '20' });
  assert.deepEqual(Object.fromEntries(new URLSearchParams(groupQuery({ ...filters, status: '' }))), {
    camera_id: '9', candidate_id: 'none', limit: '20',
  });
});

test('reopening a later-page group queries only that group under the current filters', () => {
  const filters = { camera_id: '9', session_id: 'session', status: 'EMPLOYEE', candidate_id: 'candidate' };
  const query = groupQuery(filters, 'old-cursor', 'group-21');
  assert.deepEqual(Object.fromEntries(query), {
    camera_id: '9', session_id: 'session', status: 'EMPLOYEE', candidate_id: 'candidate', group_id: 'group-21', limit: '1',
  });
});

test('a historical candidate key is sent exactly as issued, without merging same numeric IDs across pilots', () => {
  const candidate = 'fb26ca40-d10b-4f37-97ac-2a24bd0ced10:19';
  assert.equal(groupQuery({ candidate_id: candidate }).get('candidate_id'), candidate);
});

test('hotkeys only choose a decision while the group workspace owns focus, not in fields or a dialog', () => {
  const shortcut = (patch = {}, dialogOpen = false) => labelShortcut({ key: '2', target: { closest: () => null }, ...patch }, dialogOpen);
  assert.equal(shortcut(), 'NON_EMPLOYEE');
  assert.equal(shortcut({ key: '1' }), 'EMPLOYEE');
  assert.equal(shortcut({ key: '3' }), 'SKIPPED');
  assert.equal(shortcut({ target: { closest: () => ({}) } }), null);
  assert.equal(shortcut({}, true), null);
  assert.equal(shortcut({ ctrlKey: true }), null);
  assert.equal(shortcut({ repeat: true }), null);
  assert.equal(shortcut({ key: 'Enter' }), null);
});

test('promotion is offered only for an unpromoted employee label from a reference session', () => {
  const sample = { id: 'face-a', decision: 'EMPLOYEE', labeled_employee_id: '32', promoted: false };
  assert.equal(canPromoteSample('REFERENCE', sample), true);
  assert.equal(canPromoteSample('EVALUATION', sample), false);
  assert.equal(canPromoteSample('REFERENCE', { ...sample, promoted: true }), false);
  assert.equal(canPromoteSample('REFERENCE', { ...sample, decision: 'UNLABELED', labeled_employee_id: null }), false);
});

test('promotion retries freeze both viewed revisions without sending the labeled identity', async () => {
  const sample = { id: 'f-96', label_revision: 4, labeled_employee_id: '32' };
  const employee = { id: 32, revision: 9 };
  const attempt = createPromotionAttempt(sample, employee, 'promote-request');
  const sends = [];
  async function api(url, options) {
    sends.push([url, options.method, JSON.parse(options.body)]);
    if (sends.length === 1) throw new Error('Response lost after commit');
    return { committed: true, published: true };
  }
  assert.equal((await submitCameraMutation(api, attempt)).retry, true);
  sample.label_revision++;
  employee.revision++;
  assert.equal((await submitCameraMutation(api, attempt)).retry, false);
  const expected = ['/api/face-collection/samples/f-96/promote', 'POST', {
    request_id: 'promote-request', expected_label_revision: 4, expected_employee_revision: 9,
  }];
  assert.deepEqual(sends, [expected, expected]);
});

test('an imported reference can be removed by its owner token; publication retry differs from a revision conflict', async () => {
  const attempt = createCameraRemovalAttempt({ id: 32, revision: 14 }, { id: 5, owner_token: 'origin-5' }, 'remove-request');
  const sends = [];
  async function api(url, options) {
    sends.push([url, options.method, JSON.parse(options.body)]);
    if (sends.length === 1) return { committed: true, published: false };
    return { committed: true, published: true };
  }
  assert.equal((await submitCameraMutation(api, attempt)).retry, true);
  assert.equal((await submitCameraMutation(api, attempt)).retry, false);
  const expected = ['/api/employees/32/camera-faces/5', 'DELETE', {
    request_id: 'remove-request', expected_employee_revision: 14, owner_token: 'origin-5',
  }];
  assert.deepEqual(sends, [expected, expected]);
  const conflict = Object.assign(new Error('Changed'), { status: 409, detail: { code: 'EMPLOYEE_REVISION_CONFLICT' } });
  const rejection = await submitCameraMutation(async () => { throw conflict; }, attempt);
  assert.deepEqual(rejection, { retry: false, error: conflict });
});

test('durable revocation advances only its camera gallery and supplies the next delete revision', () => {
  const faces = [{ id: 1 }];
  const remaining = { id: 6, owner_token: 'other' };
  const employee = {
    id: 32, active: false, revision: 14, gallery_revision: 20, faces, camera_faces_count: 2,
    camera_faces: [{ id: 5, owner_token: 'origin-5' }, remaining],
  };
  const result = {
    committed: true, published: false, employee_id: 32, face_id: 5, owner_token: 'origin-5',
    employee_revision: 15, gallery_revision: 23,
  };
  const updated = applyCameraRemovalReceipt(employee, result);
  assert.deepEqual(updated.camera_faces, [remaining]);
  assert.equal(updated.camera_faces_count, 1);
  assert.equal(updated.faces, faces);
  assert.equal(updated.active, false);
  assert.equal(JSON.parse(createCameraRemovalAttempt(updated, remaining, 'next').body).expected_employee_revision, 15);
  assert.equal(applyCameraRemovalReceipt(updated, result), updated);
  const changedElsewhere = { ...employee, revision: 16 };
  assert.equal(applyCameraRemovalReceipt(changedElsewhere, result), changedElsewhere);
  const transferredOwner = { ...employee, camera_faces: [{ id: 5, owner_token: 'new-origin' }, remaining] };
  assert.equal(applyCameraRemovalReceipt(transferredOwner, result), transferredOwner);
});

test('another revocation can supersede a pending publication without resubmitting the old mutation', () => {
  const first = createCameraRemovalAttempt({ id: 32, revision: 14 }, { id: 5, owner_token: 'origin-5' }, 'first');
  const next = createCameraRemovalAttempt({ id: 32, revision: 15 }, { id: 6, owner_token: 'origin-6' }, 'next');
  let pending = updateCameraPublication(null, first, { published: false, gallery_revision: 23 });
  pending = updateCameraPublication(pending, next, { published: false, gallery_revision: 24 });
  assert.equal(JSON.parse(pending.attempt.body).request_id, 'next');
  assert.equal(updateCameraPublication(pending, first, { published: true, gallery_revision: 23 }), pending);
  assert.equal(updateCameraPublication(pending, next, { published: true, gallery_revision: 24 }), null);
});
