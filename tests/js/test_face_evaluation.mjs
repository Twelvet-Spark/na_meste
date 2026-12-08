import assert from 'node:assert/strict';
import { test } from 'node:test';
import { createReportRequests, exclusionSummary, reportCameraOptions, reportPilots, thresholdRows } from '../../static/js/face_evaluation.js';

test('a lost create reply reuses the same body without tying a different pilot to that request', async () => {
  const bodies = [];
  let lost = true, next = 0;
  const requests = createReportRequests(async (url, options) => {
    assert.equal(url, '/api/face-collection/reports');
    assert.equal(options.method, 'POST');
    bodies.push(JSON.parse(options.body));
    if (lost) {
      lost = false;
      throw Object.assign(new Error('Ответ оборвался'), { status: 201 });
    }
    return { id: options.body };
  }, () => `request-${++next}`);

  assert.equal((await requests.submit('pilot-a')).retry, true);
  assert.equal(requests.pending('pilot-a'), true);
  await requests.submit('pilot-b');
  assert.equal(requests.pending('pilot-a'), true);
  await requests.submit('pilot-a');
  assert.equal(requests.pending('pilot-a'), false);
  await requests.submit('pilot-a');
  assert.deepEqual(bodies, [
    { pilot_id: 'pilot-a', request_id: 'request-1' },
    { pilot_id: 'pilot-b', request_id: 'request-2' },
    { pilot_id: 'pilot-a', request_id: 'request-1' },
    { pilot_id: 'pilot-a', request_id: 'request-3' },
  ]);
});

test('a definite refusal no longer presents the request as an unconfirmed creation', async () => {
  const create = createReportRequests(async () => {
    throw Object.assign(new Error('Проверка не завершена'), { status: 409 });
  }, () => 'request-1');
  const result = await create.submit('pilot-a');
  assert.equal(result.retry, false);
  assert.equal(create.pending('pilot-a'), false);
});

test('saved reports keep a pilot selectable after the collection sessions disappear', () => {
  const saved = [
    { id: 'report-a', pilot_id: 'past-pilot', created_at: '2026-12-04T14:00:00Z' },
    { id: 'report-b', pilot_id: 'past-pilot', created_at: '2026-12-03T09:00:00Z' },
  ];
  const pilots = reportPilots([{ pilot_id: 'new-pilot', start_utc: '2026-12-04T09:00:00Z' }], saved);
  assert.deepEqual(pilots.map(({ id, date, fromReport }) => [id, new Date(date).toISOString(), fromReport]), [
    ['past-pilot', '2026-12-04T14:00:00.000Z', true], ['new-pilot', '2026-12-04T09:00:00.000Z', false],
  ]);
});

test('threshold rows keep employee and outsider denominators separate and compare the same attempts', () => {
  const scope = {
    employee_attempts: 5, outsider_attempts: 2, distinct_tracks: 4, distinct_employees: 3,
    thresholds: [{ threshold: 0.5,
      g0: { employee_correct: 2, employee_wrong: 1, employee_no_decision: 2, outsider_false_accept: 0, outsider_rejected: 2, distinct_employees_correct: 1 },
      g1: { employee_correct: 4, employee_wrong: 1, employee_no_decision: 0, outsider_false_accept: 1, outsider_rejected: 1, distinct_employees_correct: 3 },
    }],
  };
  const rows = thresholdRows(scope, '');
  assert.deepEqual(rows, [
    ['0,50', 'G0', '2 / 5', '1 / 5', '2 / 5', '0 / 2', '2 / 2', '1 / 3'],
    ['0,50', 'G1', '4 / 5', '1 / 5', '0 / 5', '1 / 2', '1 / 2', '3 / 3'],
  ]);
  assert.deepEqual(thresholdRows(scope, 'g1'), [
    ['0,50', 'G1', '4 / 5', '1 / 5', '0 / 5', '1 / 2', '1 / 2', '3 / 3'],
  ]);
});

test('an empty class is not presented as having a zero rate', () => {
  const empty = { employee_correct: 0, employee_wrong: 0, employee_no_decision: 0,
    outsider_false_accept: 0, outsider_rejected: 0, distinct_employees_correct: 0 };
  const scope = { employee_attempts: 0, outsider_attempts: 0, distinct_tracks: 0, distinct_employees: 0,
    thresholds: [{ threshold: 0.65, g0: empty, g1: empty }] };
  assert.deepEqual(thresholdRows(scope, 'g0'), [
    ['0,65', 'G0', 'нет данных', 'нет данных', 'нет данных', 'нет данных', 'нет данных', 'нет данных'],
  ]);
});

test('same-named historical camera instances remain separately selectable', () => {
  const older = '05000000000000000000000000000001', newer = '12345678000000000000000000000002';
  assert.deepEqual(reportCameraOptions({ [older]: 'Вход', [newer]: 'Вход' }), [
    [older, 'Вход · 05000000'], [newer, 'Вход · 12345678'],
  ]);
});

test('conflicting labels are included in the exclusion total and identified separately from duplicates', () => {
  const result = exclusionSummary({
    unlabeled_or_skipped: 0, reference_overlap: 0, duplicate_evaluation: 1, conflicting_labels: 2,
    damaged_or_incompatible: 0, employee_outside: 0,
  });
  assert.match(result, /Исключено до расчёта: 3\./);
  assert.match(result, /повтор в выборке проверки: 1/);
  assert.match(result, /разные метки у одинаковых снимков: 2/);
});
