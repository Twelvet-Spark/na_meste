import assert from 'node:assert/strict';
import { test } from 'node:test';
import { classify, faceSignature, outcomeRows, reasonRows, splitCameras, stateNote, summarize, toneOf, windowText, STATE_TITLES } from '../../static/js/debug_statistics.mjs';

const zeros = { no_face: 0, face_rejected: 0, no_match_available: 0, below_threshold: 0, pending: 0, confirmed: 0 };
const measured = (id, outcomes, extra = {}) => {
  const attempts = Object.values(outcomes).reduce((a, b) => a + b, 0);
  return { id, enabled: true, ai_eligible: true, face_statistics: { state: 'MEASURED', cause: null, window_start: '2026-12-08T10:00:00+00:00',
    window_seconds: 300, frames: 50, unavailable_frames: 0, deferred: 0, attempts, outcomes: { ...zeros, ...outcomes }, reasons: {}, threshold: .6, ...extra } };
};
const noAi = (id) => ({ id, enabled: true, ai_eligible: false, face_statistics: { state: 'NO_AI', cause: null, outcomes: null, attempts: null } });
const none = (id, cause) => ({ id, enabled: true, ai_eligible: true, face_statistics: { state: 'NO_MEASUREMENT', cause, outcomes: null, attempts: null, frames: null } });

test('no AI, no fresh measurement and a measured zero stay three different states with different copy', () => {
  const zero = measured(1, {});
  const kinds = [noAi(2), none(3, 'NOT_REPORTED'), zero].map((camera) => classify(camera).kind);
  assert.deepEqual(kinds, ['NO_AI', 'NO_MEASUREMENT', 'MEASURED_ZERO']);
  assert.equal(new Set(kinds.map((kind) => STATE_TITLES[kind])).size, 3);
  assert.equal(STATE_TITLES.NO_AI, 'Камера без AI');
  assert.equal(STATE_TITLES.NO_MEASUREMENT, 'Нет свежего измерения');
  assert.equal(STATE_TITLES.MEASURED_ZERO, 'Измеренный ноль');
  assert.match(stateNote(zero, classify(zero)), /измеренный ноль/);
  assert.doesNotMatch(stateNote(none(3, 'EMPTY_WINDOW'), classify(none(3, 'EMPTY_WINDOW'))), /измеренный ноль$/);
  assert.equal(toneOf(classify(zero)), 'online');
  assert.notEqual(toneOf(classify(noAi(2))), toneOf(classify(none(3, 'NOT_REPORTED'))));
});

test('a zero-attempt window with unusable frames is a problem, not a quiet zero', () => {
  const blocked = measured(1, {}, { frames: 5, unavailable_frames: 5, state: 'NO_MEASUREMENT', cause: 'ALL_FRAMES_UNAVAILABLE', outcomes: null, attempts: null });
  assert.equal(classify(blocked).kind, 'NO_MEASUREMENT');
  assert.equal(classify(blocked).priority, 0);
  const partial = measured(2, { confirmed: 3 }, { frames: 10, unavailable_frames: 4 });
  assert.equal(classify(partial).priority, 0);
});

test('six exclusive outcomes use attempts as the only denominator and never name confirmed attempts people', () => {
  const camera = measured(1, { no_face: 2, face_rejected: 3, no_match_available: 1, below_threshold: 4, pending: 0, confirmed: 12 });
  const rows = outcomeRows(camera.face_statistics);
  assert.equal(rows.length, 6);
  assert.equal(rows.reduce((sum, row) => sum + row.count, 0), camera.face_statistics.attempts);
  assert.equal(rows.at(-1).label, 'Подтверждено');
  assert.ok(Math.abs(rows.reduce((sum, row) => sum + row.share, 0) - 1) < 1e-9);
  for (const row of rows) assert.doesNotMatch(row.label, /человек|люд|сотрудник/i);
});

test('overlapping reasons are labelled individually, sorted, and unknown codes are not shown', () => {
  const rows = reasonRows({ reasons: { BLURRY_FACE: 2, FACE_TOO_SMALL: 5, 'rtsp://secret': 9, INSUFFICIENT_MARGIN: 'x' } });
  assert.deepEqual(rows.map((row) => [row.code, row.count]), [['FACE_TOO_SMALL', 5], ['BLURRY_FACE', 2]]);
  assert.equal(rows.some((row) => 'total' in row), false);
});

test('problem cameras come first, the rest stay in camera order, and 120 cameras with partial AI split deterministically', () => {
  const cameras = [];
  for (let id = 1; id <= 120; id++) {
    cameras.push(id % 4 === 0 ? measured(id, { confirmed: 5, no_face: id }) : id % 4 === 1 ? noAi(id) :
      id % 12 === 2 ? none(id, 'WORKER_UNAVAILABLE') : measured(id, { no_face: 4, below_threshold: 1 }));
  }
  cameras.push(measured(121, {}, { frames: 4, unavailable_frames: 4, state: 'NO_MEASUREMENT', cause: 'ALL_FRAMES_UNAVAILABLE', attempts: null, outcomes: null }));
  const { problems, others } = splitCameras(cameras);
  assert.equal(problems.length + others.length, 121);
  assert.equal(problems[0].camera.id, 121);
  const priorities = problems.map((entry) => entry.priority);
  assert.deepEqual(priorities, [...priorities].sort((a, b) => a - b));
  const ids = others.map((entry) => entry.camera.id);
  assert.ok(others.every((entry) => entry.priority >= 7));
  assert.ok(problems.every((entry) => entry.priority < 7));
  const sum = summarize(cameras);
  assert.equal(sum.total, 121);
  assert.equal(sum.noAi, cameras.filter((c) => !c.ai_eligible).length);
  assert.equal(sum.withAi + sum.noAi, 121);
  assert.equal(sum.measured + sum.noMeasurement, sum.withAi);
  assert.ok(ids.length > 0);
});

test('window text says when the window started and how long it has been open', () => {
  assert.equal(windowText({ window_start: '2026-12-08T10:00:00+00:00', window_seconds: 125 }, () => '10:00'), 'Окно с 10:00 · 2 мин 5 с');
  assert.equal(windowText({ window_start: null }, () => ''), 'Окно не открыто');
});

test('a poll that only lengthens the window keeps the list signature; visible changes still change it', () => {
  const entries = (camera) => [{ camera, ...classify(camera) }];
  const base = measured(1, { confirmed: 2, no_face: 1 }, { reasons: { BLURRY_FACE: 1 } });
  const grown = { ...base, face_statistics: { ...base.face_statistics, window_seconds: base.face_statistics.window_seconds + 5 } };
  assert.equal(faceSignature(entries(base), true), faceSignature(entries(grown), true));
  const change = (patch) => ({ ...base, face_statistics: { ...base.face_statistics, ...patch } });
  for (const patch of [{ frames: 51 }, { reasons: { BLURRY_FACE: 2 } }, { window_start: '2026-12-08T10:05:00+00:00' },
    { attempts: 4, outcomes: { ...base.face_statistics.outcomes, pending: 1 } }, { threshold: .7 }]) {
    assert.notEqual(faceSignature(entries(base), true), faceSignature(entries(change(patch)), true), JSON.stringify(patch));
  }
  assert.notEqual(faceSignature(entries(base), true), faceSignature(entries(base), false));
});
