import { STATE_TITLES, faceSignature, hasMeasurement, outcomeRows, reasonRows, splitCameras, stateNote, summarize, toneOf, windowText } from './debug_statistics.mjs';

(() => {
  'use strict';
  const { api, message } = window.OperatorUI;
  const $ = (id) => document.getElementById(id);
  const reasons = {
    AI_UNAVAILABLE: 'Модели AI не готовы. Проверьте загруженные провайдеры и настройки развёртывания.',
    AI_EXCLUDED: 'AI-анализ камеры выключен. Проверьте настройки камеры на вкладке «Обзор».',
    CAMERA_OFFLINE: 'Камера недоступна. Проверьте питание, сеть и подключение.',
    FRAME_GAP: 'Недостаточно свежих кадров. Проверьте поток камеры.',
    PERFORMANCE_WARMUP: 'Измеряется производительность. Дождитесь устойчивой обработки кадров.',
    PERFORMANCE_DEGRADED: 'Производительность ниже требований. Проверьте загрузку и провайдеры AI.',
    CAPACITY_DEGRADED: 'Обработка камер ниже 90% цели или задержка p95 выше 1 с в течение 10 с.',
    DECODE_HARDWARE_INIT_FAILED: 'Аппаратный декодер не запустился. Проверьте поддержку кодека и драйвер или выберите программный режим.',
    DECODE_SOFTWARE_FALLBACK: 'Аппаратный запуск не удался; этот поток декодируется программно.',
    FACE_MODEL_UNAVAILABLE: 'Модель лиц недоступна; анонимные наблюдения продолжаются.',
    GALLERY_UNAVAILABLE: 'Галерея лиц недоступна; анонимные наблюдения продолжаются.',
    JOURNAL_DEGRADED: 'Есть разрыв сохранения наблюдений. Проверьте доступ к базе и свободное место.',
    JOURNAL_GAP: 'Потеря непрерывности журнала; восстановление создаёт новое поколение треков.',
    JOURNAL_WRITE_FAILED: 'Запись журнала недоступна. Принятые команды ожидают восстановления базы.',
    JOURNAL_CAPACITY_EXCEEDED: 'Достигнута граница журнала; новые наблюдения не считаются сохранёнными.',
    PERSISTENCE_ERROR: 'Есть ошибка сохранения учёта. Проверьте доступ к базе и свободное место.',
    DIAGNOSTICS_UNAVAILABLE: 'Состояние модуля временно недоступно. Остальные данные показаны независимо.',
    FFMPEG_UNAVAILABLE: 'FFmpeg / ffprobe недоступны. Администратору нужно проверить установку и путь.',
    LIBX264_UNAVAILABLE: 'В FFmpeg отсутствует libx264. Нужна сборка с этим видеокодером.',
    MEDIA_PROCESS_CONTAINMENT_UNAVAILABLE: 'Защита времени жизни медиапроцессов недоступна. Запуск видео заблокирован; проверьте Windows Job Object и один рабочий процесс сервера.',
    MEDIA_ROOT_UNAVAILABLE: 'Каталог видео недоступен или занят другим процессом. Проверьте единственный экземпляр приложения и права доступа.',
    MEDIA_STORAGE_UNAVAILABLE: 'Хранилище видео недоступно. Проверьте права доступа и свободное место.',
    PLAYBACK_STORAGE_UNAVAILABLE: 'Хранилище просмотра недоступно. Проверьте каталог видео.',
    STORAGE_FULL: 'Недостаточно места или исчерпана квота. Остановите ненужный просмотр и проверьте диск; используемые файлы не удаляются.',
    MEDIA_STOP_PENDING: 'Ожидается завершение медиапроцесса. Не запускайте второй экземпляр приложения.',
    MEDIA_PROCESS_FAILED: 'Медиапроцесс завершился с ошибкой. Проверьте инструменты, поток и место на диске.',
    STREAM_UNAVAILABLE: 'Поток недоступен. Откройте камеру и проверьте подключение.',
    SOURCE_CHANGED: 'Источник изменён. Старый запрос отменён; повторите действие с актуальными настройками.',
    CAMERA_DISABLED: 'Камера выключена. Историческое локальное видео остаётся доступным.',
    OPERATOR_SETTINGS_SAVED: 'Настройки сохранены и применены.',
    UNEXPECTED_ERROR: 'Произошла ошибка. Подробности исключены из отчёта для защиты секретов; проверьте состояние модуля.',
    RUNTIME_WARNING: 'Предупреждение текущего запуска. Проверьте состояние соответствующего модуля.',
    OPERATOR_EVENT: 'Событие текущего запуска.',
  };
  const stateNames = { ONLINE: 'В сети', OFFLINE: 'Не в сети', CONNECTING: 'Подключение', RECONNECTING: 'Переподключение', ERROR: 'Ошибка',
    STARTING: 'Запускается', RECORDING: 'Записывается', STOPPING: 'Останавливается', STOPPED: 'Остановлено', COMPLETED: 'Завершено', FAILED: 'Ошибка', INTERRUPTED: 'Прервано',
    PREPARING: 'Подготовка', READY: 'Готово', ENDED: 'Завершено', CANCELLED: 'Отменено', EXPIRED: 'Истекло' };
  const providerNames = { person_detection: 'Детектор людей', live_face_detection: 'Детектор лиц в потоке', live_face_recognition: 'Распознавание лиц в потоке',
    enroll_face_detection: 'Детектор лиц при добавлении фото', enroll_face_recognition: 'Распознавание при добавлении фото' };
  let loading = false, sequence = 0, lastUpdate = null, currentView = null, otherCameras = [], otherFaces = [], faceAi = true;
  const faceSignatures = new Map(), openReasons = new Set();
  const events = [];
  const text = (value) => value === null || value === undefined ? 'Нет данных' : String(value);
  const measure = (value, digits = 3) => value === null || value === undefined ? 'Нет данных' : value.toLocaleString('ru-RU', { maximumFractionDigits: digits });
  const time = (value) => value ? new Date(value).toLocaleString('ru-RU') : 'Нет данных';
  const gb = (value) => value === null || value === undefined ? 'Нет данных' : `${(value / 1e9).toLocaleString('ru-RU', { maximumFractionDigits: 3 })} ГБ`;
  const why = (code) => reasons[code] || `Код ${code}. Проверьте состояние модуля и передайте отчёт администратору.`;

  function facts(target, entries) {
    target.replaceChildren();
    for (const [label, value] of entries) {
      const dt = document.createElement('dt'), dd = document.createElement('dd');
      dt.textContent = label; dd.textContent = text(value); target.append(dt, dd);
    }
  }
  function row(target, heading, description) {
    const article = document.createElement('article'), title = document.createElement('h3'), p = document.createElement('p');
    title.textContent = heading; p.textContent = description; article.append(title, p);
    target.append(article);
  }
  function indicator(key, [tone, title]) {
    const el = $(`debug-system-${key}`);
    el.className = `status ${tone}`;
    el.textContent = title;
  }
  const missing = ['offline', 'Нет данных'];
  const unavailable = ['error', 'Недоступно'];
  const on = title => ['online', title];
  const warn = title => ['connecting', title];
  const off = title => ['offline', title];
  const error = title => ['error', title];
  const rate = value => value == null ? 'Нет измерений' : `${measure(value)} к/с`;

  function streamIssue(camera, stall) {
    if (!camera.enabled) return '';
    if (camera.error === 'DIAGNOSTICS_UNAVAILABLE') return 'Нет данных о потоке';
    if (camera.status !== 'ONLINE') return stateNames[camera.status] || 'Состояние неизвестно';
    if (camera.seconds_since_last_frame == null) return 'Нет данных о кадрах';
    if (stall != null && camera.seconds_since_last_frame >= stall) return 'Кадры не поступают';
    return camera.error ? why(camera.error) : '';
  }
  function aiIssue(camera) {
    if (!camera.ai_eligible) return '';
    const codes = camera.inference?.reason_codes || [];
    return codes.includes('CAPACITY_DEGRADED') ? 'AI отстаёт' : codes.length ? 'Ошибка обработки AI' : '';
  }
  function cameraTable(body, rows) {
    const active = document.activeElement;
    const href = body.contains(active) ? active.getAttribute('href') : null;
    const fragment = document.createDocumentFragment();
    for (const [camera, issue] of rows) {
      const tr = document.createElement('tr'), head = document.createElement('th'), link = document.createElement('a');
      head.scope = 'row';
      link.href = `/cameras/${camera.id}`; link.textContent = `№${camera.id}`;
      head.append(link); tr.append(head);
      const ai = camera.inference;
      const values = [issue || (camera.enabled ? stateNames[camera.status] : 'Выключена'), measure(camera.current_fps),
        !camera.ai_eligible ? 'Отключён' : ai?.processed_fps_10s != null ? `${measure(ai.processed_fps_10s)} / ${measure(ai.target_fps)}` : 'Нет измерений'];
      for (const value of values) { const cell = document.createElement('td'); cell.textContent = value; tr.append(cell); }
      fragment.append(tr);
    }
    body.replaceChildren(fragment);
    if (href) body.querySelector(`a[href="${href}"]`)?.focus({ preventScroll: true });
  }
  function node(tag, className, content) {
    const el = document.createElement(tag);
    if (className) el.className = className;
    if (content != null) el.textContent = content;
    return el;
  }
  const clock = (value) => new Date(value).toLocaleTimeString('ru-RU', { hour: '2-digit', minute: '2-digit' });
  const percent = (part, whole) => whole ? `${(100 * part / whole).toLocaleString('ru-RU', { maximumFractionDigits: 1 })}% попыток` : '';
  function faceItem(entry) {
    const { camera } = entry, statistics = camera.face_statistics;
    const item = node('li', 'face-stat');
    item.dataset.state = entry.kind;
    item.dataset.camera = String(camera.id);
    const head = node('div', 'face-stat-head'), link = node('a', null, `№${camera.id}`);
    link.href = `/cameras/${camera.id}`;
    head.append(link, node('span', `status ${toneOf(entry)}`, STATE_TITLES[entry.kind]));
    if (statistics?.window_start) head.append(node('span', 'muted small face-stat-window', windowText(statistics, clock)));
    item.append(head);
    if (entry.issue) item.append(node('p', 'face-stat-issue', entry.issue));
    const note = stateNote(camera, entry, { aiEnabled: faceAi });
    if (note) item.append(node('p', 'muted small face-stat-note', note));
    if (hasMeasurement(statistics) && statistics.attempts > 0) {
      const bar = node('div', 'face-stat-bar'), counts = node('dl', 'face-stat-outcomes');
      bar.setAttribute('aria-hidden', 'true');
      const total = node('div', 'face-stat-total');
      total.append(node('dt', null, 'Попыток'), node('dd', null, String(statistics.attempts)));
      counts.append(total);
      for (const outcome of outcomeRows(statistics)) {
        if (outcome.count) { const part = node('span', `face-bar-${outcome.key}`); part.style.flexGrow = String(outcome.count); bar.append(part); }
        const cell = node('div', `face-stat-outcome face-outcome-${outcome.key}`);
        const value = node('dd', null, String(outcome.count));
        if (outcome.count) value.title = percent(outcome.count, statistics.attempts);
        cell.append(node('dt', null, outcome.label), value);
        counts.append(cell);
      }
      item.append(bar, counts);
    }
    if (statistics?.window_start && statistics.frames != null) {
      const parts = [`Кадров: ${statistics.frames}`, `без распознавания (модель или галерея): ${statistics.unavailable_frames}`, `отложено: ${statistics.deferred}`];
      if (statistics.threshold != null) parts.push(`порог окна: ${measure(statistics.threshold, 2)}`);
      item.append(node('p', 'muted small face-stat-frames', parts.join(' · ')));
    }
    const reasonList = statistics?.window_start ? reasonRows(statistics) : [];
    if (reasonList.length) {
      const details = node('details', 'face-stat-reasons'), list = node('ul');
      details.dataset.camera = String(camera.id);
      details.open = openReasons.has(camera.id);
      details.append(node('summary', null, 'Причины (пересекаются)'));
      for (const reason of reasonList) list.append(node('li', null, `${reason.label}: ${reason.count}`));
      details.append(node('p', 'muted small', 'Одна попытка может иметь несколько причин, поэтому числа не складываются и не равны числу лиц.'), list);
      item.append(details);
    }
    return item;
  }
  function faceList(target, entries) {
    const signature = faceSignature(entries, faceAi);
    if (faceSignatures.get(target.id) === signature) {
      // Only the open window's length ticks between polls: refresh that text without touching focus or scroll.
      for (const { camera } of entries) {
        const label = target.querySelector(`li[data-camera="${camera.id}"] .face-stat-window`);
        if (label && camera.face_statistics?.window_start) label.textContent = windowText(camera.face_statistics, clock);
      }
      return;
    }
    faceSignatures.set(target.id, signature);
    const active = document.activeElement;
    const inside = target.contains(active);
    const href = inside ? active.getAttribute('href') : null;
    const reasonCamera = inside && active.matches('.face-stat-reasons > summary') ? active.parentElement.dataset.camera : null;
    const fragment = document.createDocumentFragment();
    for (const entry of entries) fragment.append(faceItem(entry));
    target.replaceChildren(fragment);
    if (href) target.querySelector(`a[href="${href}"]`)?.focus({ preventScroll: true });
    else if (reasonCamera) target.querySelector(`.face-stat-reasons[data-camera="${reasonCamera}"] > summary`)?.focus({ preventScroll: true });
  }
  function renderFaces(view) {
    faceAi = !!view.ai?.enabled;
    const { problems, others } = splitCameras(view.cameras);
    const sum = summarize(view.cameras), summary = $('debug-faces-summary');
    otherFaces = others;
    summary.hidden = !sum.total;
    summary.replaceChildren(...[
      ['offline', `Камер с AI: ${sum.withAi} из ${sum.total}`],
      ['online', `С измерением: ${sum.measured}${sum.measuredZero ? ` (измеренный ноль: ${sum.measuredZero})` : ''}`],
      ['connecting', `Нет свежего измерения: ${sum.noMeasurement}`],
      ['offline', `Камера без AI: ${sum.noAi}`],
    ].map(([tone, label]) => node('li', `status ${tone}`, label)));
    message($('debug-faces-message'), view.camera_error ? why(view.camera_error) : !sum.total ? 'Камеры не добавлены.' :
      !sum.withAi ? 'Нет камер с AI: попытки не считаются.' :
      problems.length ? `Требуют внимания: ${problems.length} из ${sum.withAi} камер с AI` : 'Потерь попыток не обнаружено.', view.camera_error ? 'error' : '');
    $('debug-faces-problems').hidden = !problems.length;
    faceList($('debug-faces-problem-list'), problems);
    const other = $('debug-faces-other');
    $('debug-faces-other-count').textContent = `Остальные камеры: ${others.length}`;
    other.hidden = !others.length;
    if (other.open) faceList($('debug-faces-other-list'), others);
  }
  function recordingIndicator(recordings, tools, processes) {
    if (tools.error_code || processes.error_code || recordings.error_code === 'DIAGNOSTICS_UNAVAILABLE') return missing;
    if (recordings.error_code || !processes.containment_available || !tools.ffmpeg_available || !tools.ffprobe_available) return unavailable;
    const states = new Set();
    let writing = 0;
    for (const session of recordings.sessions) {
      if (session.reason_code === 'MEDIA_STOP_PENDING') return warn('Остановка задерживается');
      if (session.status === 'RECORDING') writing++;
      else states.add(session.status);
    }
    const active = writing ? ` · пишется: ${writing}` : '';
    if (states.has('FAILED') || states.has('INTERRUPTED')) return warn('Есть сбои' + active);
    if (states.has('RECONNECTING')) return warn('Переподключение' + active);
    if (states.has('STOPPING')) return warn('Останавливается' + active);
    if (states.has('STARTING')) return warn('Запускается' + active);
    return writing ? on(`Пишется: ${writing}`) : off('Нет активных');
  }
  function render(view) {
    currentView = view;
    const { ai, cameras, camera_error: cameraError, tools, models, journal, recordings, processes, telegram } = view;
    const issues = [];
    otherCameras = [];
    let enabled = 0, badStreams = 0, unknownStreams = 0, badAI = 0;
    for (const camera of cameras) {
      if (camera.enabled) enabled++;
      const stream = streamIssue(camera, tools.frame_stall_seconds), inference = aiIssue(camera);
      if (stream) {
        if (camera.error === 'DIAGNOSTICS_UNAVAILABLE' || (camera.status === 'ONLINE' && camera.seconds_since_last_frame == null)) unknownStreams++;
        else badStreams++;
      }
      if (inference) badAI++;
      const issue = [stream, inference].filter(Boolean).join(' · ');
      (issue ? issues : otherCameras).push([camera, issue]);
    }
    const storage = recordings.storage;
    indicator('cameras', cameraError ? unavailable : !cameras.length ? off('Не добавлены') : !enabled ? off('Выключены') :
      badStreams ? error(`Сбои: ${badStreams} из ${enabled}`) : unknownStreams ? warn(`Нет данных: ${unknownStreams} из ${enabled}`) : on(`В сети: ${enabled}`));
    indicator('ai', !ai.enabled ? off('Отключён') : ai.error_code || ai.worker_available === false ? unavailable :
      ai.worker_available == null ? missing : !ai.eligible_cameras ? off('Нет камер') : badAI ? warn(`Сбои: ${badAI}`) :
      ai.processed_fps_10s == null ? missing : ai.measured_cameras < ai.eligible_cameras ? warn('Замер частичный') :
      ai.processed_fps_10s < .9 * ai.target_fps ? warn('Ниже цели') : on('Работает'));
    indicator('face', models.error_code === 'DIAGNOSTICS_UNAVAILABLE' ? missing : !ai.enabled ? off('AI отключён') :
      ai.worker_available === false || models.component_status.face_detection !== 'READY' || models.component_status.face_recognition !== 'READY' ? unavailable :
      !models.gallery_current ? warn('Галерея не готова') :
      ai.face_inference_unavailable === true ? warn('Сбой обработки') :
      ai.face_inference_unavailable === false && ai.providers.live_face_recognition?.length ? on('Готово') : missing);
    indicator('journal', journal.state === 'OK' && journal.writer_alive && journal.accepting ? on('Сохраняет') :
      journal.state === 'JOURNAL_DEGRADED' ? warn('С разрывами') : unavailable);
    indicator('recording', recordingIndicator(recordings, tools, processes));
    const diskMeasured = [storage?.free_bytes, storage?.min_free_bytes, storage?.bytes_used, storage?.reserve_bytes, storage?.max_bytes].every(Number.isFinite);
    indicator('disk', !storage ? unavailable :
      storage.reason_code && storage.reason_code !== 'STORAGE_FULL' ? error('Хранилище недоступно') :
      storage.full || storage.reason_code === 'STORAGE_FULL' ? error('Нет места') :
      !diskMeasured ? missing : storage.quota_shortened_retention ? warn('Срок сокращён') : on(`Свободно ${gb(storage.free_bytes)}`));
    indicator('telegram', ({ DISABLED: off('Отключён'), TOKEN_REQUIRED: warn('Нет токена'), CHAT_REQUIRED: warn('Нет чата'),
      CONFIGURED: off('Доставка не проверена'), UNAVAILABLE: unavailable })[telegram?.state] || missing);
    $('debug-systems').setAttribute('aria-busy', 'false');
    message($('debug-cameras-message'), cameraError ? why(cameraError) : !cameras.length ? 'Камеры не добавлены.' :
      issues.length ? `Требуют внимания: ${issues.length} из ${cameras.length}` : 'Нет обнаруженных проблем.', cameraError ? 'error' : '');
    $('debug-problem-table').hidden = !issues.length;
    cameraTable($('debug-cameras'), issues);
    const other = $('debug-other-cameras');
    $('debug-other-camera-count').textContent = `Остальные камеры: ${otherCameras.length}`;
    other.hidden = !otherCameras.length;
    if (other.open) cameraTable($('debug-other-camera-rows'), otherCameras);
    renderFaces(view);
    $('debug-ai-message').textContent = !ai.enabled ? 'AI выключен.' : ai.worker_available === false ? 'Воркер не запущен.' :
      ai.measured_cameras != null ? `Метрики за 10 с: ${ai.measured_cameras} из ${ai.eligible_cameras} камер.` : 'Метрики недоступны.';
    facts($('debug-ai-load'), [
      ['Камеры в обработке / с AI', ai.processing_cameras != null ? `${ai.processing_cameras} / ${ai.eligible_cameras}` :
        `Нет измерений / ${text(ai.eligible_cameras)}`],
      ['Фактическая частота', rate(ai.processed_fps_10s)],
      ['Целевая частота', ai.target_fps != null ? `${measure(ai.target_fps)} к/с` : 'Нет данных'],
      ['Ждут обработки', ai.pending_cameras == null ? 'Нет измерений' : `Камер с кадром: ${ai.pending_cameras}`],
      ['Самое долгое ожидание', ai.oldest_pending_seconds != null ? `${measure(ai.oldest_pending_seconds)} с` :
        ai.pending_cameras === 0 ? (ai.measured_cameras < ai.eligible_cameras ? 'Нет ожидания в замере' : 'Очередь пуста') : 'Нет измерений'],
    ]);
    if ($('debug-technical').open) renderTechnical(view);
  }
  function renderTechnical(view) {
    const tracking = view.time_tracking, recorder = tracking.recorder || {};
    facts($('debug-attendance'), [['Камер с учётом времени', tracking.error_code ? null : tracking.time_tracking_cameras],
      ['Из них онлайн', tracking.error_code ? null : tracking.time_tracking_online],
      ['Узнавание по лицу', tracking.error_code ? 'Нет данных' : tracking.face_available ? 'Доступно' : 'Недоступно'],
      ['Открытых сегментов', recorder.open_segments],
      ['Последняя запись учёта', time(recorder.last_flush_at)], ['Ошибка учёта', tracking.error_code ? why(tracking.error_code) : recorder.last_error ? why(recorder.last_error) : 'Не зарегистрирована']]);
    facts($('debug-tools'), [['FFmpeg', view.tools.error_code ? 'Нет данных' : view.tools.ffmpeg_available ? 'Найден' : 'Не найден'], ['ffprobe', view.tools.error_code ? 'Нет данных' : view.tools.ffprobe_available ? 'Найден' : 'Не найден'],
      ['AI в настройках текущего запуска', view.ai.enabled ? 'Включён' : 'Отключён'],
      ['Ошибка запуска AI', view.ai.error_code ? why(view.ai.error_code) : 'Не зарегистрирована'],
      ['Защита медиапроцессов', view.processes.error_code ? 'Нет данных' : view.processes.containment_available ? 'Доступна' : 'Недоступна']]);
    facts($('debug-providers'), Object.entries(view.ai.providers || {}).map(([key, names]) => [
      providerNames[key] || key, names.length ? names.join(', ') : 'Не загружен',
    ]));
    const models = view.models || {}, migration = models.gallery_migration || {};
    facts($('debug-models'), [['Модель набора', models.bundle_id], ['Модель лиц', models.face_model_id],
      ['Состояние файлов моделей', Object.entries(models.component_status || {}).map(([key, state]) => `${key}: ${state}`).join('; ') || 'Нет данных'],
      ['Галерея текущего запуска', models.gallery_current ? 'Актуальна' : 'Недоступна / устарела'],
      ['Версия галереи: база / память', `${text(models.gallery_revision)} / ${text(models.loaded_gallery_revision)}`],
      ['Пригодных / сохранённых образцов', `${text(migration.usable_faces_count)} / ${text(migration.stored_faces_count)}`],
      ['Пересчитано / нужны новые фото', `${text(migration.faces_reencoded)} / ${text(migration.faces_need_reenrollment)}`]]);
    const journal = view.journal || {};
    facts($('debug-journal'), [['Журнал людей', journal.state === 'OK' ? 'Сохранение работает' : journal.error_code ? why(journal.error_code) : 'Нет данных'],
      ['Ожидают команды / обновления / закрытия', `${text(journal.pending_commands)} / ${text(journal.pending_updates)} / ${text(journal.pending_barriers)}`],
      ['Заблокированные поколения', journal.blocked_generations], ['Активные визиты', journal.active_visits],
      ['Поток записи', journal.writer_alive ? 'Работает' : 'Недоступен']]);
    const media = view.recordings, storage = media.storage;
    $('debug-media-message').textContent = media.error_code ? why(media.error_code) : '';
    facts($('debug-storage'), storage ? [['Использовано', gb(storage.bytes_used)], ['Лимит', gb(storage.max_bytes)], ['Свободно на диске', gb(storage.free_bytes)],
      ['Резерв свободного места', gb(storage.min_free_bytes)], ['Резерв завершения записей', gb(storage.reserve_bytes)], ['Политика хранения', `${storage.retention_days} дней`],
      ['Самое старое доступное видео', time(storage.oldest_available)], ['Срок сокращён квотой', storage.quota_shortened_retention ? 'Да' : 'Нет']] : [['Хранилище', 'Нет данных']]);
    const sessions = $('debug-sessions'); sessions.replaceChildren();
    for (const session of media.sessions || []) row(sessions, `Камера №${session.camera_id} — ${stateNames[session.status] || session.status}`,
      `Начало: ${time(session.started_at)}. Срок завершения: ${time(session.deadline_at)}. Объём: ${gb(session.bytes_recorded)}. ${session.reason_code ? why(session.reason_code) : ''}`);
    if (!media.sessions?.length) row(sessions, 'Активные записи', media.error_code === 'DIAGNOSTICS_UNAVAILABLE' ? 'Нет данных' : 'Нет активных сессий записи.');
    const processes = $('debug-processes'); processes.replaceChildren();
    if (view.processes.error_code) row(processes, 'Процессы', why(view.processes.error_code));
    for (const process of view.processes.recorders || []) row(processes, `Процесс записи PID ${text(process.pid)}`, process.running ? 'Работает' : 'Завершён');
    for (const process of view.processes.playbacks || []) row(processes, `Просмотр камеры №${process.camera_id} — ${stateNames[process.state] || process.state}`,
      `PID ${text(process.pid)}. ${process.running ? 'Процесс работает.' : 'Процесс не работает.'} ${process.error_code ? why(process.error_code) : ''}`);
  }
  function showEvents(target, rows) {
    const fragment = document.createDocumentFragment();
    for (const event of rows) {
      const item = document.createElement('li'), stamp = document.createElement('time'), summary = document.createElement('span');
      stamp.dateTime = event.at; stamp.textContent = time(event.at);
      summary.textContent = (event.camera_id ? `Камера №${event.camera_id} · ` : '') + why(event.code);
      summary.title = `${event.level} · ${event.source} · ${event.code}`;
      item.append(stamp, summary); fragment.append(item);
    }
    target.replaceChildren(fragment);
  }
  async function refreshEvents() {
    let result = await api(`/api/debug/events?after=${sequence}&limit=100`);
    if (result.latest_sequence < sequence) {
      sequence = 0; events.length = 0;
      result = await api('/api/debug/events?limit=100');
    }
    const skipped = sequence && result.oldest_sequence > sequence + 1;
    const latest = result.latest_sequence;
    for (;;) {
      for (const event of result.events) if (event.sequence > sequence) {
        events.push(event); sequence = event.sequence;
      }
      if (!result.events.length || sequence >= latest) break;
      result = await api(`/api/debug/events?after=${sequence}&limit=100`);
    }
    if (events.length > 200) events.splice(0, events.length - 200);
    const newest = events.slice(-6).reverse();
    showEvents($('debug-events'), newest);
    $('debug-older-events').hidden = events.length <= newest.length;
    $('debug-older-count').textContent = `Более ранние события: ${events.length - newest.length}`;
    if ($('debug-older-events').open) showEvents($('debug-older-list'), events.slice(0, -6).reverse());
    message($('debug-events-status'), skipped ? 'Часть событий уже вышла из буфера.' : events.length ? '' : 'Событий текущего запуска пока нет.');
  }
  async function refresh() {
    if (loading) return;
    const button = $('debug-refresh');
    const focused = document.activeElement === button;
    loading = true; button.disabled = true;
    await Promise.all([
      (async () => {
        try {
          const view = await api('/api/debug/status');
          render(view); lastUpdate = new Date();
          $('debug-updated').textContent = `Обновлено ${lastUpdate.toLocaleTimeString('ru-RU')}`;
          $('debug-systems').classList.remove('is-stale');
          message($('debug-error'), '');
        } catch (e) {
          $('debug-systems').setAttribute('aria-busy', 'false');
          $('debug-systems').classList.toggle('is-stale', !!lastUpdate);
          if (!lastUpdate) for (const key of ['cameras', 'ai', 'face', 'journal', 'recording', 'disk', 'telegram']) indicator(key, missing);
          $('debug-updated').textContent = lastUpdate ? `Последние данные на ${lastUpdate.toLocaleTimeString('ru-RU')}` : 'Состояние не получено';
          if (!lastUpdate) {
            message($('debug-cameras-message'), 'Состояние камер не получено.');
            $('debug-ai-message').textContent = 'Состояние AI не получено.';
          }
          message($('debug-error'), lastUpdate ? 'Не удалось обновить диагностику. Показаны предыдущие данные.' :
            'Не удалось загрузить диагностику. Нажмите «Обновить», чтобы повторить.', 'error');
        }
      })(),
      refreshEvents().catch(() => message($('debug-events-status'), 'Не удалось обновить ленту событий.', 'error')),
    ]);
    loading = false; button.disabled = false;
    if (focused && document.activeElement === document.body) button.focus({ preventScroll: true });
  }
  $('debug-technical').addEventListener('toggle', event => { if (event.target.open && currentView) renderTechnical(currentView); });
  $('debug-faces-other').addEventListener('toggle', event => { if (event.target.open) faceList($('debug-faces-other-list'), otherFaces); });
  // `toggle` does not bubble; capture keeps each camera's expanded reasons across the 5 s refresh.
  $('debug-faces-problems').closest('section').addEventListener('toggle', event => {
    const camera = Number(event.target.dataset?.camera);
    if (event.target.matches?.('.face-stat-reasons') && Number.isInteger(camera)) openReasons[event.target.open ? 'add' : 'delete'](camera);
  }, true);
  $('debug-other-cameras').addEventListener('toggle', event => {
    if (event.target.open) cameraTable($('debug-other-camera-rows'), otherCameras);
  });
  $('debug-older-events').addEventListener('toggle', event => {
    if (event.target.open) showEvents($('debug-older-list'), events.slice(0, -6).reverse());
  });
  $('debug-refresh').addEventListener('click', refresh);
  document.addEventListener('visibilitychange', () => { if (!document.hidden) refresh(); });
  setInterval(() => { if (!document.hidden) refresh(); }, 5000);
  refresh();
})();
