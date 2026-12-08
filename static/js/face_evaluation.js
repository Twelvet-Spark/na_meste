const apiRoot = '/api/face-collection';
const reportsUrl = `${apiRoot}/reports`;
const dates = new Intl.DateTimeFormat('ru-RU', { dateStyle: 'short', timeStyle: 'medium' });
const numbers = new Intl.NumberFormat('ru-RU');
const decimals = new Intl.NumberFormat('ru-RU', { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const dateLabel = (value) => dates.format(new Date(value));
const count = (value) => numbers.format(value);
const parameter = (value) => String(value).replace('.', ',');

export function createReportRequests(api, newRequestId) {
  const pending = new Map();
  return {
    pending: (pilotId) => pending.has(pilotId),
    async submit(pilotId) {
      const body = pending.get(pilotId) ?? JSON.stringify({ request_id: newRequestId(), pilot_id: pilotId });
      pending.set(pilotId, body);
      try {
        const report = await api(reportsUrl, { method: 'POST', body, headers: { 'Content-Type': 'application/json' } });
        pending.delete(pilotId);
        return { report };
      } catch (error) {
        // A lost body or a server/proxy error can hide a committed report.
        const retry = !error.status || error.status < 300 || error.status >= 500;
        if (!retry) pending.delete(pilotId);
        return { error, retry };
      }
    },
  };
}

export function reportPilots(sessions, reports) {
  const pilots = new Map();
  for (const { pilot_id: id, start_utc } of sessions) {
    const date = Date.parse(start_utc);
    if (!pilots.has(id) || date < pilots.get(id).date) pilots.set(id, { id, date, fromReport: false });
  }
  // The history is newest first; keep the latest saved date if sessions are gone.
  for (const { pilot_id: id, created_at } of reports) {
    if (!pilots.has(id)) pilots.set(id, { id, date: Date.parse(created_at), fromReport: true });
  }
  return Array.from(pilots.values()).sort((a, b) => b.date - a.date);
}

export function reportCameraOptions(cameraNames) {
  const labelCounts = new Map();
  for (const name of Object.values(cameraNames)) labelCounts.set(name, (labelCounts.get(name) ?? 0) + 1);
  return Object.entries(cameraNames).map(([key, name]) => [
    key, labelCounts.get(name) > 1 ? `${name} · ${key.slice(0, 8)}` : name,
  ]);
}

const part = (numerator, denominator) => denominator ? `${count(numerator)} / ${count(denominator)}` : 'нет данных';
export function thresholdRows(scope, gallery) {
  const { employee_attempts: employees, outsider_attempts: outsiders, distinct_employees: distinct } = scope;
  const galleries = gallery ? [gallery] : ['g0', 'g1'];
  const rows = [];
  for (const entry of scope.thresholds) {
    const threshold = decimals.format(entry.threshold);
    for (const key of galleries) {
      const result = entry[key];
      rows.push([threshold, key.toUpperCase(), part(result.employee_correct, employees),
        part(result.employee_wrong, employees), part(result.employee_no_decision, employees),
        part(result.outsider_false_accept, outsiders), part(result.outsider_rejected, outsiders),
        part(result.distinct_employees_correct, distinct)]);
    }
  }
  return rows;
}

const exclusionNames = {
  unlabeled_or_skipped: 'без метки или пропущено',
  reference_overlap: 'эталонный трек или копия эталона',
  duplicate_evaluation: 'повтор в выборке проверки',
  conflicting_labels: 'разные метки у одинаковых снимков',
  damaged_or_incompatible: 'повреждено или несовместимо',
  employee_outside: 'сотрудник вне сравниваемого состава',
};

export function exclusionSummary(exclusions) {
  const total = Object.values(exclusions).reduce((sum, value) => sum + value, 0);
  const breakdown = Object.entries(exclusionNames).map(([key, label]) => `${label}: ${count(exclusions[key])}`);
  return `Исключено до расчёта: ${count(total)}. ${breakdown.join('; ')}.`;
}

const roleNames = { REFERENCE: 'Для эталонов', EVALUATION: 'Для проверки' };
const policyNames = {
  version: 'Версия правил отбора', min_face_size: 'Мин. размер лица, px', min_det_score: 'Мин. оценка детектора',
  min_blur: 'Мин. резкость', weak_threshold: 'Граница слабого сходства', live_threshold: 'Рабочий порог при сборе',
  top_n: 'Образцов на трек, не более', min_confirmations: 'Подтверждений при сборе, не менее',
  retry_interval: 'Интервал повторной попытки', face_window: 'Окно подтверждения', recheck_interval: 'Интервал перепроверки',
};

function init(root, ui) {
  const doc = root.ownerDocument;
  const $ = (name) => doc.getElementById(`face-report-${name}`);
  const form = $('form'), status = $('status'), refreshButton = $('refresh'), createButton = $('create');
  const pilot = $('pilot'), history = $('history'), camera = $('camera'), gallery = $('gallery');
  const result = $('result'), freshness = $('freshness'), reproducible = $('reproducible');
  const requests = createReportRequests(ui.api, ui.newRequestId);
  let reports = [], current, loaded = false, busy = false, queuedRefresh;

  function node(tag, text) {
    const el = doc.createElement(tag);
    if (text != null) el.textContent = text;
    return el;
  }

  function options(select, placeholder, entries) {
    const selected = select.value;
    select.replaceChildren(new Option(placeholder, ''), ...entries.map(([id, text]) => new Option(text, id)));
    if (entries.some(([id]) => id === selected)) select.value = selected;
  }

  function syncControls() {
    const pending = requests.pending(pilot.value);
    pilot.disabled = busy || pilot.options.length <= 1;
    history.disabled = busy || history.options.length <= 1;
    createButton.disabled = busy || !pilot.value;
    createButton.textContent = pending ? 'Повторить запрос' : 'Рассчитать отчёт';
    $('retry').hidden = !pending;
    refreshButton.disabled = busy;
    refreshButton.textContent = loaded ? 'Обновить список и статус' : 'Загрузить пилоты и историю';
  }

  function renderHistory() {
    const entries = [];
    for (const report of reports) if (report.pilot_id === pilot.value) {
      entries.push([report.id, `${dateLabel(report.created_at)} · ${report.id.slice(0, 8)}`]);
    }
    options(history, pilot.value && !entries.length ? 'Нет сохранённых отчётов' : 'Выберите отчёт', entries);
  }

  function renderScope() {
    const { aggregate } = current;
    const scope = camera.value ? aggregate.cameras[camera.value] : aggregate.site;
    const { employee_attempts: employees, outsider_attempts: outsiders, distinct_tracks: tracks,
      distinct_employees: distinct, exclusions } = scope;
    $('sample').textContent = `Лиц в расчёте: ${count(employees + outsiders)} (сотрудники: ${count(employees)}, посторонние: ${count(outsiders)}). Разных треков: ${count(tracks)}; разных сотрудников: ${count(distinct)}.`;
    $('thresholds').replaceChildren(...thresholdRows(scope, gallery.value).map((values) => {
      const row = node('tr');
      const title = node('th', values[0]);
      title.scope = 'row';
      row.append(title, ...values.slice(1).map((value) => node('td', value)));
      return row;
    }));
    $('excluded').textContent = exclusionSummary(exclusions);
  }

  function setStatus(el, text, tone) {
    el.textContent = text;
    el.className = `status ${tone}`;
  }

  function showUnchecked(checking) {
    if (!current) return;
    const tone = checking ? 'connecting' : 'error';
    setStatus(freshness, checking ? 'Проверяем актуальность…' : 'Актуальность не проверена', tone);
    setStatus(reproducible, checking ? 'Проверяем доступность материалов…' : 'Доступность материалов не проверена', tone);
  }

  function showReport(report) {
    current = report;
    result.hidden = !report;
    if (!report) return;
    options(camera, 'Все камеры', reportCameraOptions(report.camera_names));
    setStatus(freshness, report.is_current ? 'Актуален на момент проверки' : 'Неактуален · сохранённые числа не изменены', report.is_current ? 'online' : 'connecting');
    setStatus(reproducible, report.reproducible ? 'Воспроизводим по исходным данным' : 'Воспроизведение по исходным данным недоступно', report.reproducible ? 'online' : 'connecting');
    const metadata = [
      ['Отчёт', `${dateLabel(report.created_at)} · ${report.id}`],
      ['Модель', report.model_id], ['Выравнивание', report.alignment_id],
      ['Мин. отрыв от второго сотрудника', parameter(report.min_margin)],
      ['Ревизия базовой галереи G0', String(report.g0_revision)],
      ['Ревизия рабочей галереи при расчёте', String(report.gallery_revision)],
      ['Хеш входных данных (SHA-256)', report.input_sha256],
    ];
    for (const [key, value] of Object.entries(report.capture_policy)) {
      if (Object.hasOwn(policyNames, key)) metadata.push([policyNames[key], parameter(value)]);
    }
    $('metadata').replaceChildren(...metadata.flatMap(([label, value]) => [node('dt', label), node('dd', value)]));
    $('periods').replaceChildren(...report.periods.map((period) =>
      node('li', `${roleNames[period.role]}: ${dateLabel(period.start_utc)} — ${dateLabel(period.end_utc)}`)));
    renderScope();
  }

  async function work(message, run) {
    busy = true;
    syncControls();
    ui.message(status, message);
    try {
      await run();
    } finally {
      busy = false;
      syncControls();
      if (queuedRefresh) {
        const mode = queuedRefresh;
        queuedRefresh = undefined;
        void refresh(mode);
      }
    }
  }

  function showError(prefix, error) {
    ui.message(status, `${prefix} ${error.detail?.message || error.message}`, 'error');
  }

  async function fetchReport() {
    if (!history.value) {
      showReport(null);
      ui.message(status, pilot.options.length <= 1 ? 'Нет пилотов и сохранённых отчётов.'
        : pilot.value ? 'Можно открыть сохранённый отчёт или рассчитать новый.' : 'Выберите пилот.');
      return;
    }
    try {
      const report = await ui.api(`${reportsUrl}/${encodeURIComponent(history.value)}`);
      showReport(report);
      ui.message(status, `Отчёт от ${dateLabel(report.created_at)}.`);
    } catch (error) {
      showUnchecked(false);
      showError('Не удалось открыть отчёт или проверить его статус. Обновите список и статус.', error);
    }
  }

  async function refresh(mode = 'catalog') {
    if (busy) {
      if (queuedRefresh !== 'catalog') queuedRefresh = mode;
      showUnchecked(true);
      return;
    }
    if (mode === 'report' && !history.value) return;
    showUnchecked(true);
    if (mode === 'report') {
      await work('Проверяем статус отчёта…', fetchReport);
      return;
    }
    await work('Обновляем пилоты и историю…', async () => {
      try {
        const [sessions, saved] = await Promise.all([ui.api(`${apiRoot}/sessions`), ui.api(reportsUrl)]);
        reports = saved;
        loaded = true;
        options(pilot, 'Выберите пилот', reportPilots(sessions, reports).map(({ id, date, fromReport }) =>
          [id, `Пилот · ${fromReport ? 'отчёт' : 'сбор'} от ${dateLabel(date)} · ${id.slice(0, 8)}`]));
        renderHistory();
        await fetchReport();
      } catch (error) {
        showUnchecked(false);
        showError('Не удалось обновить пилоты и историю.', error);
      }
    });
  }

  refreshButton.addEventListener('click', () => refresh());
  pilot.addEventListener('change', () => {
    showReport(null);
    renderHistory();
    syncControls();
    ui.message(status, pilot.value ? 'Можно открыть сохранённый отчёт или рассчитать новый.' : 'Выберите пилот.');
  });
  history.addEventListener('change', () => {
    showReport(null);
    if (!busy) void work('Открываем отчёт…', fetchReport);
  });
  form.addEventListener('submit', (event) => {
    event.preventDefault();
    if (busy || !pilot.value) return;
    void work(requests.pending(pilot.value) ? 'Повторяем тот же запрос…' : 'Рассчитываем отчёт…', async () => {
      const { report, error, retry } = await requests.submit(pilot.value);
      if (error) {
        showError(retry ? 'Создание не подтверждено.' : 'Отчёт не создан.', error);
        return;
      }
      if (!reports.some(({ id }) => id === report.id)) {
        reports.unshift({ id: report.id, pilot_id: report.pilot_id, created_at: report.created_at });
        reports.sort((a, b) => new Date(b.created_at) - new Date(a.created_at));
      }
      renderHistory();
      history.value = report.id;
      showReport(report);
      ui.message(status, `Отчёт от ${dateLabel(report.created_at)} сохранён.`, 'ok');
    });
  });
  camera.addEventListener('change', renderScope);
  gallery.addEventListener('change', renderScope);
  doc.addEventListener('face-collection-changed', (event) => {
    if (loaded || busy) void refresh(event.detail);
  });
}

if (typeof document !== 'undefined') {
  const panel = document.getElementById('face-evaluation');
  if (panel) init(panel, window.OperatorUI);
}
