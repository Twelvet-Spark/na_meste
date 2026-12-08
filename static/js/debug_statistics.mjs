// Presentation rules for the per-camera recognition-attempt window on the diagnostics page.
// Pure functions: the server already projected the numbers; nothing here invents or sums them.

export const OUTCOMES = [
  { key: 'no_face', label: 'Нет лица' },
  { key: 'face_rejected', label: 'Отклонено качеством или привязкой' },
  { key: 'no_match_available', label: 'Нет кандидата' },
  { key: 'below_threshold', label: 'Ниже порога' },
  { key: 'pending', label: 'Ждёт подтверждения' },
  { key: 'confirmed', label: 'Подтверждено' },
];

export const REASON_LABELS = {
  NO_FACE: 'нет лица', FACE_TOO_SMALL: 'мелкое лицо', BLURRY_FACE: 'размытое лицо',
  LOW_FACE_DETECTION: 'низкая уверенность детектора', BAD_ALIGNMENT: 'лицо не выровнено',
  AMBIGUOUS_FACE: 'неоднозначная привязка лица', ASSOCIATION_UNCERTAIN: 'неуверенная привязка к человеку',
  BAD_EMBEDDING: 'непригодный вектор лица', LOW_FACE_SCORE: 'низкий балл сходства',
  INSUFFICIENT_MARGIN: 'малый отрыв от второго кандидата', WEAK_MATCH: 'слабое совпадение',
  EMPTY_GALLERY: 'галерея пуста', GALLERY_CHANGED: 'галерея сменилась во время попытки',
  FACE_MODEL_MISMATCH: 'модель лиц не совпала с галереей', FACE_MODEL_UNAVAILABLE: 'модель лиц недоступна',
  GALLERY_UNAVAILABLE: 'галерея недоступна',
};

export const STATE_TITLES = {
  NO_AI: 'Камера без AI',
  NO_MEASUREMENT: 'Нет свежего измерения',
  MEASURED_ZERO: 'Измеренный ноль',
  MEASURED: 'Измерено',
};

const NO_MEASUREMENT_CAUSES = {
  WORKER_UNAVAILABLE: 'Воркер AI не запущен, окно не ведётся.',
  NOT_REPORTED: 'Воркер пока не передал окно этой камеры.',
  SOURCE_CHANGED: 'Камера или её источник заменены: прежнее окно не показывается под новой камерой.',
  ALL_FRAMES_UNAVAILABLE: 'Все кадры окна прошли без распознавания: модель лиц или галерея недоступны либо пакет пропущен. Попытки не считались, это не ноль.',
  EMPTY_WINDOW: 'Окно открыто, но обработанных кадров в нём ещё нет. Это не ноль попыток.',
  INVALID_SNAPSHOT: 'Данные окна не прошли проверку и скрыты.',
};

const count = (value) => Number.isInteger(value) && value >= 0;

export function hasMeasurement(statistics) {
  const outcomes = statistics?.outcomes;
  return statistics?.state === 'MEASURED' && count(statistics.attempts) && count(statistics.frames)
    && outcomes != null && OUTCOMES.every(({ key }) => count(outcomes[key]));
}

export function classify(camera) {
  const statistics = camera?.face_statistics;
  if (statistics?.state === 'NO_AI') return { kind: 'NO_AI', priority: 9, issue: '' };
  if (statistics?.cause === 'ALL_FRAMES_UNAVAILABLE' && count(statistics.frames)) {
    return { kind: 'NO_MEASUREMENT', priority: 0, issue: `Распознавание недоступно во всех кадрах окна: ${statistics.frames}` };
  }
  if (!hasMeasurement(statistics)) {
    return { kind: 'NO_MEASUREMENT', priority: 1, issue: 'Нет свежего измерения' };
  }
  if (statistics.unavailable_frames > 0) {
    return { kind: 'MEASURED', priority: 0, issue: `Модель или галерея недоступны в кадрах: ${statistics.unavailable_frames} из ${statistics.frames}` };
  }
  if (statistics.attempts === 0) return { kind: 'MEASURED_ZERO', priority: 8, issue: '' };
  if (statistics.outcomes.confirmed === 0) {
    return { kind: 'MEASURED', priority: 2, issue: `Нет подтверждённых попыток из ${statistics.attempts}` };
  }
  return { kind: 'MEASURED', priority: 7, issue: '' };
}

const attempts = (camera) => (hasMeasurement(camera.face_statistics) ? camera.face_statistics.attempts : 0);

// Problem cameras first; the rest keep the camera-number order the diagnostics page already uses.
export function splitCameras(cameras) {
  const problems = [], others = [];
  for (const camera of cameras) {
    const verdict = classify(camera);
    (verdict.priority < 7 ? problems : others).push({ camera, ...verdict });
  }
  problems.sort((a, b) => a.priority - b.priority || attempts(b.camera) - attempts(a.camera) || a.camera.id - b.camera.id);
  others.sort((a, b) => a.priority - b.priority || a.camera.id - b.camera.id);
  return { problems, others };
}

export function summarize(cameras) {
  const result = { total: cameras.length, withAi: 0, measured: 0, measuredZero: 0, noMeasurement: 0, noAi: 0 };
  for (const camera of cameras) {
    const { kind } = classify(camera);
    if (kind === 'NO_AI') { result.noAi++; continue; }
    result.withAi++;
    if (kind === 'NO_MEASUREMENT') result.noMeasurement++;
    else if (kind === 'MEASURED_ZERO') { result.measured++; result.measuredZero++; }
    else result.measured++;
  }
  return result;
}

// Six mutually exclusive outcomes over one denominator. Width is only a share of attempts.
export function outcomeRows(statistics) {
  const total = statistics.attempts;
  return OUTCOMES.map(({ key, label }) => {
    const value = statistics.outcomes[key];
    return { key, label, count: value, share: total ? value / total : 0 };
  });
}

// Overlapping details: sorted for reading, deliberately without any total.
export function reasonRows(statistics) {
  return Object.entries(statistics.reasons || {})
    .filter(([code, value]) => REASON_LABELS[code] && count(value))
    .map(([code, value]) => ({ code, label: REASON_LABELS[code], count: value }))
    .sort((a, b) => b.count - a.count || a.label.localeCompare(b.label, 'ru'));
}

export function duration(seconds) {
  if (!Number.isFinite(seconds) || seconds < 0) return 'нет данных';
  const whole = Math.round(seconds);
  if (whole < 60) return `${whole} с`;
  const minutes = Math.floor(whole / 60), rest = whole % 60;
  return rest ? `${minutes} мин ${rest} с` : `${minutes} мин`;
}

export function windowText(statistics, formatTime) {
  if (!statistics?.window_start) return 'Окно не открыто';
  return `Окно с ${formatTime(statistics.window_start)} · ${duration(statistics.window_seconds)}`;
}

export function stateNote(camera, verdict, { aiEnabled = true } = {}) {
  const statistics = camera.face_statistics;
  if (verdict.kind === 'NO_AI') {
    return !aiEnabled ? 'AI выключен в настройках: попытки не считаются.' :
      !camera.enabled ? 'Камера выключена: попытки не считаются.' : 'AI для этой камеры выключен: попытки не считаются.';
  }
  if (verdict.kind === 'NO_MEASUREMENT') {
    return NO_MEASUREMENT_CAUSES[statistics?.cause] || NO_MEASUREMENT_CAUSES.NOT_REPORTED;
  }
  if (verdict.kind === 'MEASURED_ZERO') {
    return `AI обработал кадры (${statistics.frames}), но попыток распознавания не было: лица не попадали в обработку. Это измеренный ноль.`;
  }
  return '';
}

export function toneOf(verdict) {
  return verdict.kind === 'NO_AI' ? 'offline' : verdict.kind === 'NO_MEASUREMENT' ? 'connecting' :
    verdict.priority < 7 ? 'error' : 'online';
}

// Skip-rebuild key: everything that changes visible text except the open window's growing length,
// which the page refreshes in place so a poll never rebuilds the list or drops keyboard focus.
export function faceSignature(entries, aiEnabled) {
  return JSON.stringify([aiEnabled, entries.map(({ camera, kind, priority, issue }) => {
    const { window_seconds: _length, ...visible } = camera.face_statistics || {};
    return [camera.id, camera.enabled, visible, kind, priority, issue];
  })]);
}
