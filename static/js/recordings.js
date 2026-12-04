// Archive metadata and verified local playback have independent lifecycles.
(() => {
  'use strict';
  const $ = (id) => document.getElementById(id);
  const ui = window.OperatorUI;
  const video = $('recordings-video');
  const player = $('recordings-player'), playCamera = $('recordings-play-camera');
  const query = new URLSearchParams(location.search);
  const recording = window.RecordingControls;
  const offset = Number(document.querySelector('.recordings-workspace').dataset.utcOffset);
  const dayMs = 86400000;
  const localStamp = (value) => new Date(value + offset * 60000);
  const localInput = (value) => localStamp(value).toISOString().slice(0, 23);
  const siteDate = (value) => localInput(value).slice(0, 10);
  const dayStart = (day) => Date.parse(`${day}T00:00:00Z`) - offset * 60000;
  const localInstant = (input) => Date.parse(`${input.value}Z`) - offset * 60000;
  const formatter = new Intl.DateTimeFormat('ru-RU', {timeZone: 'UTC', year: 'numeric', month: '2-digit',
    day: '2-digit', hour: '2-digit', minute: '2-digit', second: '2-digit'});
  const format = (value) => formatter.format(localStamp(value));
  const codeOf = (error) => typeof error.detail === 'string' ? error.detail : error.detail?.code;
  let generation = 0, transition = Promise.resolve();
  let session = null, hls = null, attached = null, nativeOrigin = null;
  let position = null, pausedAt = null, nextAt = null;
  let polling = false, tearingDown = false, leaving = false, resuming = false, userInputAt = 0;
  let playbackCamera = null, opener = null;
  const terminal = new Set(['ENDED', 'CANCELLED', 'FAILED', 'EXPIRED']);
  const states = { PREPARING: 'Подготовка первых фрагментов…', READY: 'Фрагмент подготовлен. Открываем видео…',
    ENDED: 'Фрагмент подготовлен. Открываем видео…', CANCELLED: 'Просмотр завершён.',
    FAILED: 'Не удалось подготовить видео.', EXPIRED: 'Кэш просмотра истёк.' };
  const errors = {
    PLAYBACK_BUSY: 'Другой просмотр уже использует преобразование видео. Завершите его и повторите запрос.',
    NO_RECORDING_AT_TIME: 'В выбранное время нет доступной записи. Автоматического перехода через разрыв не будет.',
    STORAGE_FULL: 'Недостаточно места для просмотра. Освободите место или завершите другие операции с видео.',
    LIBX264_UNAVAILABLE: 'В установленном FFmpeg отсутствует libx264. Установите сборку с этим кодировщиком и перезапустите приложение.',
    FFMPEG_UNAVAILABLE: 'FFmpeg или ffprobe недоступен. Проверьте установку на сервере.',
    MEDIA_PROCESS_CONTAINMENT_UNAVAILABLE: 'Windows не разрешила безопасный запуск медиа. Проверьте запуск приложения и перезапустите сервер.',
    PLAYBACK_PARTIAL: 'Запись закончилась раньше заявленного времени. Доступная часть сохранена, оставшаяся часть не подтверждена.',
    PLAYBACK_NO_PROGRESS: 'Подготовка видео остановилась. Повторите запрос с сохранённого времени.',
    PLAYBACK_DEADLINE: 'Просмотр достиг предельного времени подготовки. Запустите новый запрос.',
    PLAYBACK_INVALID_SEGMENT: 'Фрагмент не декодируется. Выберите другую запись.',
    PLAYBACK_OUTPUT_GAP: 'Обнаружен разрыв выходного видео. Начните новый просмотр с выбранного времени.',
    PLAYBACK_NO_VIDEO: 'Не удалось подготовить видео из этой записи. Выберите другой фрагмент.',
    PLAYBACK_EXPIRED: 'Кэш истёк. Продолжите новым запросом с сохранённого времени.',
    PLAYBACK_CACHE_EXPIRED: 'Фрагменты кэша уже удалены. Продолжите с сохранённого времени.',
    PLAYBACK_UNAVAILABLE: 'Сервис просмотра недоступен. Проверьте FFmpeg и хранилище на сервере.',
    RECORDING_UNAVAILABLE: 'Файл больше недоступен. Обновите архив и выберите другой фрагмент.',
    PLAYBACK_STORAGE_UNAVAILABLE: 'Хранилище просмотра недоступно.',
  };
  function message(text, error = false) { ui.message($('recordings-player-status'), text, error ? 'error' : ''); }
  function errorText(error) {
    const code = codeOf(error);
    if (error.connection) return 'Нет связи с сервером. Повторите попытку.';
    return (Object.hasOwn(errors, code) ? errors[code] : null) ||
      (error.status === 410 ? errors.PLAYBACK_EXPIRED : 'Не удалось открыть видео. Повторите попытку или выберите другой фрагмент.');
  }
  function offerNext(value) {
    nextAt = value ? new Date(value).getTime() : null;
    $('recordings-next').hidden = nextAt === null;
    $('recordings-next').textContent = nextAt === null ? 'Следующая доступная запись' : `Следующая доступная запись: ${format(nextAt)}`;
  }
  function absoluteTime() {
    const date = hls?.playingDate;
    if (date && Number.isFinite(date.getTime())) return date.getTime();
    if (nativeOrigin !== null && Number.isFinite(video.currentTime)) return nativeOrigin + video.currentTime * 1000;
    return position;
  }
  function displayPosition(value) {
    if (!Number.isFinite(value)) return;
    position = value;
    $('recordings-position').textContent = format(value);
    $('recordings-position').dateTime = new Date(value).toISOString();
  }
  function detach() {
    if (!attached) return;
    tearingDown = true;
    video.pause();
    hls?.destroy(); hls = null;
    video.removeAttribute('src'); video.load();
    attached = null; nativeOrigin = null;
    video.hidden = true;
    $('recordings-back').hidden = $('recordings-forward').hidden = true;
    tearingDown = false;
  }
  async function cancelServer(id, keepalive = false) {
    if (!id) return;
    try { await ui.api(`/api/recordings/playbacks/${id}`, { method: 'DELETE', keepalive }); }
    catch (error) { if (![404, 410].includes(error.status)) throw error; }
  }
  function closePlayer({ clear = true } = {}) {
    const token = ++generation;
    detach();
    const old = session; session = null;
    if (clear) {
      position = pausedAt = playbackCamera = null; offerNext(null); $('recordings-resume').hidden = true;
      player.hidden = true;
    }
    transition = transition.catch(() => {}).then(() => cancelServer(old?.id))
      .catch((error) => { if (token === generation && !player.hidden) message(errorText(error), true); });
    return transition;
  }
  function requestAt(cameraId, value, trigger) {
    if (!Number.isSafeInteger(cameraId) || !Number.isFinite(value)) return;
    const token = ++generation;
    const opening = player.hidden;
    if (trigger && !player.contains(trigger)) opener = trigger;
    playbackCamera = cameraId; pausedAt = null; resuming = false;
    $('recordings-player-heading').textContent = camerasById.get(cameraId)?.name || 'Просмотр видео';
    player.hidden = false;
    if (opening || (trigger && !player.contains(trigger))) $('recordings-player-heading').focus();
    displayPosition(value);
    playCamera.value = String(cameraId);
    $('recordings-at').value = localInput(value);
    $('recordings-resume').hidden = true; offerNext(null);
    detach();
    const previous = session; session = null;
    message('Подготовка первых фрагментов…');
    transition = transition.catch(() => {}).then(async () => {
      await cancelServer(previous?.id);
      if (token !== generation || leaving) return;
      const result = await ui.api('/api/recordings/playbacks', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ camera_id: cameraId, at: new Date(value).toISOString(), request_id: ui.newRequestId() }),
      });
      if (token !== generation || leaving) { await cancelServer(result.id, leaving); return; }
      await updateSession(result, token);
    }).catch((error) => {
      if (token !== generation) return;
      message(errorText(error), true);
      if (codeOf(error) === 'NO_RECORDING_AT_TIME') offerNext(error.detail?.next_at);
      else $('recordings-resume').hidden = false;
    });
  }
  function skip(seconds) {
    const current = absoluteTime();
    if (current === null) return;
    const mediaTime = video.currentTime + seconds;
    const target = current + seconds * 1000;
    for (let index = 0; index < video.buffered.length; index++) {
      if (mediaTime >= video.buffered.start(index) && mediaTime < video.buffered.end(index)) {
        video.currentTime = mediaTime; displayPosition(target); if (video.paused) pausedAt = target; return;
      }
    }
    requestAt(playbackCamera, target);
  }
  function playerFailure(text) {
    displayPosition(absoluteTime());
    closePlayer({ clear: false });
    message(text, true);
    $('recordings-resume').hidden = false;
  }
  // A paused long playback keeps running on the server; its rolling HLS window may no longer hold the point.
  async function resumeFromPause() {
    if (tearingDown || resuming || !attached || pausedAt === null) return;
    const saved = pausedAt, token = generation, id = session?.id, cameraId = playbackCamera;
    resuming = true;
    video.pause();
    let fresh = null;
    try { if (id) fresh = await ui.api(`/api/recordings/playbacks/${id}`, { cache: 'no-store' }); }
    catch (error) {
      if (token !== generation) return;
      resuming = false;
      if (![404, 410].includes(error.status)) { message(errorText(error), true); return; }
    }
    if (token !== generation) { resuming = false; return; }
    const inside = fresh?.available_from && saved >= Date.parse(fresh.available_from) && saved < Date.parse(fresh.available_to);
    resuming = false;
    if (!inside) { requestAt(cameraId, saved); return; }
    session = fresh; pausedAt = null;
    video.play().catch(() => message('Видео готово. Нажмите воспроизведение в плеере.'));
  }
  async function attach(result, token) {
    if (attached === result.id) return;
    attached = result.id;
    video.hidden = false;
    video.playbackRate = 1;
    const play = () => {
      if (token !== generation) return;
      video.play().catch(() => { if (token === generation) message('Видео готово. Нажмите воспроизведение в плеере.'); });
    };
    if (window.Hls?.isSupported()) {
      // hls.js 1.7.4 requires the default sync count explicitly with a max count.
      hls = new Hls({ startPosition: 0, liveSyncDurationCount: 3, liveMaxLatencyDurationCount: Infinity, maxLiveSyncPlaybackRate: 1 });
      hls.on(Hls.Events.MANIFEST_PARSED, play);
      hls.on(Hls.Events.ERROR, (_event, data) => {
        if (token !== generation || !data.fatal) return;
        playerFailure('Видео недоступно или кэш истёк. Продолжите новым запросом с сохранённого времени.');
      });
      hls.loadSource(result.manifest_url); hls.attachMedia(video);
    } else if (video.canPlayType('application/vnd.apple.mpegurl')) {
      const response = await fetch(result.manifest_url, { cache: 'no-store' });
      if (!response.ok) throw { status: response.status, detail: 'PLAYBACK_CACHE_EXPIRED' };
      const text = await response.text();
      if (token !== generation) return;
      const date = /^#EXT-X-PROGRAM-DATE-TIME:(.+)$/m.exec(text)?.[1];
      const firstDate = date ? new Date(date).getTime() : NaN;
      if (!Number.isFinite(firstDate)) throw new Error('В записи отсутствует привязка ко времени.');
      video.addEventListener('loadedmetadata', () => {
        if (token !== generation) return;
        const start = video.seekable.length ? video.seekable.start(0) : 0;
        nativeOrigin = firstDate - start * 1000;
        video.currentTime = start; play();
      }, { once: true });
      video.src = result.manifest_url; video.load();
    } else {
      playerFailure('Этот браузер не поддерживает HLS. Откройте страницу в актуальном Chrome, Edge, Firefox или Safari.');
    }
  }
  async function updateSession(result, token) {
    if (token !== generation) return;
    session = result;
    if (result.next_at) offerNext(result.next_at);
    if (!attached || result.error_code) {
      message(result.error_code ? errorText({detail: result.error_code}) : states[result.state] || 'Проверяем состояние просмотра…', Boolean(result.error_code));
    }
    if (result.manifest_url && !attached) {
      try { await attach(result, token); }
      catch (error) { if (token === generation) playerFailure(errorText(error)); }
    }
    if (['FAILED', 'CANCELLED', 'EXPIRED'].includes(result.state)) {
      if (result.state === 'CANCELLED' && !result.error_code) closePlayer();
      else playerFailure(result.error_code ? errorText({detail: result.error_code}) : states[result.state]);
    }
  }
  async function poll() {
    if (!session || terminal.has(session.state) || polling || leaving) return;
    const token = generation, id = session.id;
    polling = true;
    try {
      const result = await ui.api(`/api/recordings/playbacks/${id}`, { cache: 'no-store' });
      if (token === generation && session?.id === id) await updateSession(result, token);
    } catch (error) {
      if (token !== generation) return;
      if ([404, 410].includes(error.status)) playerFailure(errorText(error));
      else message(errorText(error), true);
    } finally { polling = false; }
  }
  const dayInput = $('recordings-day');
  const today = siteDate(Date.now());
  const explicitAt = query.get('at') && Date.parse(query.get('at'));
  const initialDay = Number.isFinite(explicitAt) ? siteDate(explicitAt) : today;
  const camerasById = new Map();
  let groups = [], selectedCamera = null, ready = false, controlsRequested = false, catalogVersion = 0;
  let bounds, filter, calendarAbort, rangeAbort, timelineAbort, day = initialDay, month = day.slice(0, 7);
  let availableDays = null, timeline, sessions;
  const laneNodes = new Map();
  const fileStates = { READY: 'По индексу есть видео', MISSING: 'Файл отсутствует',
    CORRUPT: 'Файл повреждён', EXPIRED: 'Удалено по политике хранения', DELETING: 'Файл удаляется',
    UNINDEXED: 'Время файла не подтверждено' };
  const archiveError = (error) => error.connection ? 'Нет связи с сервером.' : 'Данные архива недоступны.';
  const msg = (id, text, error = false) => ui.message($(id), text, error ? 'error' : '');
  function node(tag, text, className) {
    const element = document.createElement(tag);
    if (text) element.textContent = text;
    if (className) element.className = className;
    return element;
  }
  function button(text, action, className = 'btn') {
    const item = node('button', text, className);
    item.type = 'button'; item.onclick = action;
    return item;
  }
  function cameraName(camera) {
    return `${camera.name}${camera.profile.hidden ? ' · скрыта' : ''}${camera.enabled ? '' : ' · отключена'}`;
  }
  function fillCameraSelect(select, ids, placeholder) {
    const last = select.value;
    select.replaceChildren(new Option(placeholder, ''));
    for (const id of ids) select.add(new Option(cameraName(camerasById.get(id)), id));
    if (ids.length === 1 && select === playCamera) select.value = String(ids[0]);
    else if (last) select.value = ids.includes(Number(last)) ? last : '';
  }
  function matchingIds() {
    const group = $('recordings-group').value, hidden = $('recordings-hidden').value;
    return Array.from(camerasById.values()).filter((camera) =>
      (!group || (group === 'none' ? camera.profile.group_id === null : String(camera.profile.group_id) === group)) &&
      (!hidden || (hidden === 'hidden') === camera.profile.hidden)).map((camera) => camera.id);
  }
  // The server applies camera/group/hidden scope before paging, so any number of cameras is one ordered stream.
  function params(from, to, limit, offset, scope = filter) {
    const result = new URLSearchParams({from: new Date(from).toISOString(), to: new Date(to).toISOString(), limit, offset});
    if (scope.camera !== null) result.set('camera_id', scope.camera);
    else {
      if (scope.group) result.set('group_id', scope.group);
      if (scope.hidden) result.set('hidden', scope.hidden === 'hidden');
    }
    return result;
  }
  const api = (name, query, signal) => ui.api(`/api/recordings/${name}?${query}`, {cache: 'no-store', signal});
  async function collect(name, from, to, signal, add, scope = filter) {
    let next = 0;
    do {
      const page = await api(name, params(from, to, 5000, next, scope), signal);
      if (signal.aborted) return;
      page.cameras.forEach(add);
      next = page.next_offset;
    } while (next !== null);
  }
  function markSelectedCamera() {
    $('recordings-all-cameras').setAttribute('aria-pressed', String(selectedCamera === null));
    for (const item of $('recordings-cameras').querySelectorAll('button[data-camera]')) {
      item.setAttribute('aria-pressed', String(Number(item.dataset.camera) === selectedCamera));
    }
  }
  function renderCameras(ids) {
    const root = $('recordings-cameras');
    const open = new Map(Array.from(root.children, (item) => [item.dataset.group, item.open]));
    root.replaceChildren();
    $('recordings-camera-summary').textContent = `Список камер · ${ids.length}`;
    const byGroup = new Map();
    for (const id of ids) {
      const camera = camerasById.get(id), key = camera.profile.group_id;
      if (!byGroup.has(key)) byGroup.set(key, []);
      byGroup.get(key).push(camera);
    }
    for (const group of [...groups, {id: null, name: 'Без группы'}]) {
      const members = byGroup.get(group.id);
      if (!members) continue;
      const section = node('details', '', 'recordings-camera-group');
      const key = String(group.id);
      section.dataset.group = key;
      section.open = open.get(key) ?? (groups.length === 1 || $('recordings-group').value !== '' ||
        members.some((camera) => camera.id === selectedCamera));
      const heading = node('summary', `${group.name} · ${members.length}`);
      const list = node('ul');
      for (const camera of members) {
        const row = node('li');
        const control = button(cameraName(camera), () => selectCamera(camera.id), 'btn recordings-camera-button');
        control.dataset.camera = camera.id;
        const availability = node('small', 'Проверяем архив…', 'recordings-availability');
        control.append(availability);
        row.append(control);
        list.append(row);
      }
      section.append(heading, list); root.append(section);
    }
    markSelectedCamera();
  }
  async function loadAvailability(signal) {
    const found = new Set();
    try {
      await collect('cameras', bounds.from, bounds.to, signal, (item) => found.add(item.camera_id), {...filter, camera: null});
      if (signal.aborted) return;
      for (const item of $('recordings-cameras').querySelectorAll('button[data-camera]')) {
        item.lastElementChild.textContent = found.has(Number(item.dataset.camera)) ? 'Есть записи' : 'Нет видео по индексу';
      }
      for (const group of $('recordings-cameras').children) {
        if (!group.open && Array.from(group.querySelectorAll('[data-camera]')).some((item) => found.has(Number(item.dataset.camera)))) group.open = true;
      }
      msg('recordings-camera-status', filter.ids.length ? `С видео за период: ${found.size}` : 'Нет камер по фильтру.');
    } catch (error) {
      if (signal.aborted) return;
      for (const label of $('recordings-cameras').querySelectorAll('.recordings-availability')) label.textContent = 'Наличие не проверено';
      msg('recordings-camera-status', `${archiveError(error)} Обновите архив.`, true);
    }
  }

  const monthName = new Intl.DateTimeFormat('ru-RU', {month: 'long', year: 'numeric', timeZone: 'UTC'});
  const dayName = new Intl.DateTimeFormat('ru-RU', {dateStyle: 'full', timeZone: 'UTC'});
  function monthStep(key, delta) {
    const date = new Date(`${key}-01T00:00:00Z`);
    date.setUTCMonth(date.getUTCMonth() + delta);
    return date.toISOString().slice(0, 7);
  }
  function markDay() {
    for (const item of $('recordings-days').querySelectorAll('button')) item.setAttribute('aria-pressed', String(item.dataset.day === day));
  }
  function renderCalendar() {
    const first = new Date(`${month}-01T00:00:00Z`), root = $('recordings-days');
    const selected = document.activeElement?.dataset.day;
    const last = Date.parse(`${monthStep(month, 1)}-01T00:00:00Z`);
    $('recordings-month').textContent = monthName.format(first);
    root.replaceChildren();
    for (let index = 0; index < (first.getUTCDay() + 6) % 7; index++) root.append(node('span'));
    for (let value = first.getTime(); value < last; value += dayMs) {
      const key = new Date(value).toISOString().slice(0, 10), count = availableDays?.get(key);
      const item = button(key.slice(-2), () => pickDay(key), count ? 'btn has-recordings' : 'btn');
      item.dataset.day = key;
      item.setAttribute('aria-label', `${dayName.format(value)}${count ? ` · с видео камер: ${count}` : ''}`);
      if (key === today) item.setAttribute('aria-current', 'date');
      root.append(item);
      if (key === selected) item.focus({preventScroll: true});
    }
    markDay();
  }
  async function loadCalendar() {
    calendarAbort?.abort();
    const signal = (calendarAbort = new AbortController()).signal;
    const from = dayStart(`${month}-01`), to = dayStart(`${monthStep(month, 1)}-01`);
    availableDays = null; renderCalendar();
    $('recordings-calendar-retry').hidden = true;
    $('recordings-days').setAttribute('aria-busy', 'true');
    msg('recordings-calendar-status', 'Проверяем наличие видео…');
    const found = new Map();
    try {
      await collect('days', from, to, signal, (item) => {
        for (const key of item.days) found.set(key, (found.get(key) || 0) + 1);
      });
      if (signal.aborted) return;
      availableDays = found; renderCalendar();
      msg('recordings-calendar-status', found.size ? '' : 'За этот месяц видео по индексу нет.');
    } catch (error) {
      if (signal.aborted) return;
      msg('recordings-calendar-status', archiveError(error), true);
      $('recordings-calendar-retry').hidden = false;
    } finally { if (!signal.aborted) $('recordings-days').setAttribute('aria-busy', 'false'); }
  }
  function pickDay(key) {
    const start = dayStart(key);
    if (!key || !Number.isFinite(start)) return;
    day = key; dayInput.value = day;
    if (start < bounds.from || start >= bounds.to) {
      $('recordings-from').value = $('recordings-to').value = key;
      search(); return;
    }
    if (month !== day.slice(0, 7)) { month = day.slice(0, 7); loadCalendar(); }
    else markDay();
    closePlayer();
    resetTimeline();
  }

  function makeLane(camera, from, to) {
    const lane = node('div', '', 'recordings-lane');
    const label = node('span', camerasById.has(camera.camera_id) ? cameraName(camerasById.get(camera.camera_id)) : camera.camera_name);
    const control = button('', (event) => {
      if (event.detail === 0) {
        playCamera.value = String(camera.camera_id);
        const first = laneNodes.get(camera.camera_id).first;
        if (first !== null) $('recordings-at').value = localInput(first);
        $('recordings-at').focus();
        return;
      }
      const rect = control.getBoundingClientRect();
      const part = Math.max(0, Math.min(1, (event.clientX - rect.left - control.clientLeft) / control.clientWidth));
      let at = Math.min(to - 1, Math.floor(from + part * (to - from)));
      // Hit-testing can round a narrow mark into a neighboring mark. Use the
      // closest indexed clip within one pixel, without rounding wider clips.
      if (event.target === control || event.target.dataset.from) {
        const pixel = (to - from) / control.clientWidth;
        let closest = pixel, snapped = at;
        for (const {dataset} of control.querySelectorAll('[data-from]')) {
          const start = Number(dataset.from), end = Number(dataset.to);
          if (start <= at && at < end) { snapped = at; break; }
          if (end - start >= pixel) continue;
          const distance = Math.min(Math.abs(at - start), Math.abs(at - end));
          if (distance < closest) { closest = distance; snapped = start; }
        }
        at = snapped;
      }
      requestAt(camera.camera_id, at, control);
    }, 'recordings-track');
    control.setAttribute('aria-label', `Выбрать время: ${camera.camera_name}`);
    lane.append(label, control);
    $('recordings-lanes').append(lane);
    return { control, first: null };
  }
  function addLane(camera, from, to) {
    if (!camera.intervals.length && !camera.gaps.length) return 0;
    let lane = laneNodes.get(camera.camera_id);
    if (!lane) { lane = makeLane(camera, from, to); laneNodes.set(camera.camera_id, lane); }
    const entries = [...camera.intervals, ...camera.gaps].sort((a, b) => Date.parse(a.from) - Date.parse(b.from));
    for (const entry of entries) {
      const start = Date.parse(entry.from), end = Date.parse(entry.to), gap = Object.hasOwn(entry, 'reason');
      if (end <= start) continue; // Sub-millisecond clipped boundary cannot be selected by the browser.
      const state = gap ? `Разрыв. ${recording.reason(entry.reason)}` :
        Object.hasOwn(fileStates, entry.state) ? fileStates[entry.state] : 'Состояние файла не определено';
      const bar = node('span', '', gap ? 'recordings-gap' : entry.state === 'READY' ? '' : 'recordings-unavailable');
      bar.style.left = `${(start - from) * 100 / (to - from)}%`;
      bar.style.width = `${(end - start) * 100 / (to - from)}%`;
      bar.setAttribute('aria-hidden', 'true');
      if (!gap && entry.state === 'READY') { bar.dataset.from = start; bar.dataset.to = end; }
      lane.control.append(bar);
      const row = node('li');
      const title = node('strong', camera.camera_name);
      row.append(title, node('span', `${format(start)} — ${format(end)}`), node('small', state));
      if (!gap && entry.state === 'READY') {
        lane.first ??= start;
        row.append(button('Открыть с начала фрагмента', (event) => requestAt(camera.camera_id, start, event.currentTarget)));
      }
      $('recordings-intervals').append(row);
    }
    return entries.length;
  }
  function resetTimeline() {
    timelineAbort?.abort();
    const signal = (timelineAbort = new AbortController()).signal;
    const from = Math.max(bounds.from, dayStart(day)), to = Math.min(bounds.to, dayStart(day) + dayMs);
    timeline = {from, to, offset: 0, count: 0, signal, scope: filter, done: false, busy: false};
    for (const id of ['recordings-lanes', 'recordings-intervals', 'recordings-scale']) $(id).replaceChildren();
    laneNodes.clear();
    $('recordings-fragments').hidden = $('recordings-scale').hidden = $('recordings-more-timeline').hidden = true;
    $('recordings-seek').hidden = !filter.ids.length;
    $('recordings-at').value = localInput(from);
    $('recordings-prev-day').disabled = from <= bounds.from;
    $('recordings-next-day').disabled = to >= bounds.to;
    dayInput.min = siteDate(bounds.from); dayInput.max = siteDate(bounds.to - 1);
    dayInput.value = day;
    moreTimeline();
  }
  async function moreTimeline() {
    const page = timeline, more = $('recordings-more-timeline');
    if (page.busy) return;
    const {from, to, signal} = page;
    page.busy = true; more.disabled = true;
    msg('recordings-timeline-status', 'Загрузка шкалы…');
    try {
      if (!page.done) {
        const query = params(from, to, 80, page.offset, page.scope);
        query.set('grouped', 'true');
        const data = await api('timeline', query, signal);
        if (signal.aborted) return;
        for (const camera of data.cameras) page.count += addLane(camera, from, to);
        if (data.next_offset === null) page.done = true;
        else page.offset = data.next_offset;
      }
      const pending = !page.done;
      if (page.count && $('recordings-scale').hidden) {
        const clock = (at) => localInput(at).slice(11, 16);
        $('recordings-scale').append(node('span', clock(from)), node('span', clock((from + to) / 2)),
          node('span', to === dayStart(day) + dayMs ? '24:00' : clock(to)));
        $('recordings-scale').hidden = $('recordings-fragments').hidden = false;
      }
      more.textContent = 'Показать ещё на шкале'; more.hidden = !pending;
      msg('recordings-timeline-status', page.count ? `Дорожек: ${laneNodes.size} · Фрагментов и разрывов: ${page.count}` :
        pending ? 'На этой странице шкалы нет данных.' : 'За этот день фрагментов и разрывов нет.');
      if (!pending && document.activeElement === more) $('recordings-timeline-heading').focus();
    } catch (error) {
      if (signal.aborted) return;
      msg('recordings-timeline-status', archiveError(error), true);
      more.textContent = 'Повторить загрузку шкалы'; more.hidden = false;
    } finally { if (!signal.aborted) { page.busy = false; more.disabled = false; } }
  }

  function addSession(item, from) {
    const row = node('tr'), start = Date.parse(item.started_at || item.requested_at);
    const camera = camerasById.get(item.camera_id);
    const state = `${item.automatic ? 'Авто' : 'Вручную'} · ${recording.status(item.status)}`;
    const timing = node('td', format(start));
    if (item.ended_at) timing.append(node('small', `До ${format(Date.parse(item.ended_at))}`));
    const recorder = node('td', state);
    if (item.reason_code) recorder.append(node('small', recording.reason(item.reason_code)));
    const action = button('К шкале', () => {
      const target = Math.max(from, start);
      pickDay(siteDate(target));
      playCamera.value = String(item.camera_id);
      $('recordings-at').value = localInput(target);
      $('recordings-timeline-heading').focus();
    });
    timing.append(action);
    row.append(node('td', camera ? cameraName(camera) : item.camera_name), timing, recorder);
    $('recordings-sessions').tBodies[0].append(row);
  }
  async function moreSessions() {
    const page = sessions, more = $('recordings-more-sessions');
    if (page.busy) return;
    page.busy = true; more.disabled = true;
    const {from, to, signal} = page;
    const limit = 20;
    msg('recordings-sessions-status', 'Загрузка сеансов…');
    try {
      if (!page.done) {
        const list = await api('sessions', params(from, to, limit + 1, page.offset, page.scope), signal);
        if (signal.aborted) return;
        const items = list.slice(0, limit);
        for (const item of items) addSession(item, from);
        page.count += items.length;
        if (list.length <= limit) page.done = true;
        else page.offset += limit;
      }
      $('recordings-table-wrap').hidden = !page.count;
      const pending = !page.done;
      more.textContent = 'Показать ещё сеансы'; more.hidden = !pending;
      msg('recordings-sessions-status', page.count ? `Показано сеансов: ${page.count}` :
        pending ? 'На этой странице нет сеансов.' : 'За выбранный период сеансов записи нет.');
      if (!pending && document.activeElement === more) $('recordings-table-wrap').focus();
    } catch (error) {
      if (signal.aborted) return;
      msg('recordings-sessions-status', archiveError(error), true);
      more.textContent = 'Повторить загрузку сеансов'; more.hidden = false;
    } finally { if (!signal.aborted) { page.busy = false; more.disabled = false; } }
  }

  function search() {
    if (!ready) { initializeCatalog(); return; }
    const from = dayStart($('recordings-from').value), to = dayStart($('recordings-to').value) + dayMs;
    if (!Number.isFinite(from) || !Number.isFinite(to) || !(from < to) || to - from > 366 * dayMs) {
      msg('recordings-search-status', 'Укажите период от 1 до 366 дней. Показан предыдущий результат.', true);
      return;
    }
    msg('recordings-search-status', '');
    const previous = filter;
    bounds = {from, to};
    const ids = matchingIds();
    if (!ids.includes(selectedCamera)) selectedCamera = null;
    const matches = selectedCamera === null ? ids : [selectedCamera];
    const group = $('recordings-group').value, hidden = $('recordings-hidden').value;
    const key = `${group}/${hidden}/${catalogVersion}`;
    filter = {ids: matches, key, camera: selectedCamera, group, hidden};
    if (previous?.key !== key) renderCameras(ids);
    else markSelectedCamera();
    fillCameraSelect(playCamera, matches, 'Выберите камеру');
    if (dayStart(day) < from || dayStart(day) >= to) day = siteDate(to - 1);
    month = day.slice(0, 7);
    rangeAbort?.abort();
    const signal = (rangeAbort = new AbortController()).signal;
    sessions = {from, to, offset: 0, count: 0, signal, scope: filter, done: false, busy: false};
    $('recordings-sessions').tBodies[0].replaceChildren();
    $('recordings-table-wrap').hidden = $('recordings-more-sessions').hidden = true;
    closePlayer();
    resetTimeline();
    moreSessions();
    loadCalendar();
    loadAvailability(signal);
  }
  const controlsWidget = () => recording.controller($('recordings-controls').querySelector('[data-recording-controls]'));
  // Management follows the selected camera; an unsaved draft is never replaced silently.
  function retargetControls() {
    const widget = controlsWidget();
    $('recordings-controls').open = true;
    if (!widget) return;
    if (selectedCamera !== null && widget.cameraId !== selectedCamera) widget.select(selectedCamera);
    if ($('recording-switch').hidden) $('recording-camera-choice').focus();
  }
  function selectCamera(id) {
    selectedCamera = id;
    search();
    if (id !== null && $('recordings-controls').open) retargetControls();
  }

  $('recordings-search').onsubmit = (event) => { event.preventDefault(); explicitRefresh(); };
  $('recordings-group').onchange = $('recordings-hidden').onchange = search;
  $('recordings-all-cameras').onclick = () => selectCamera(null);
  dayInput.onchange = () => pickDay(dayInput.value);
  $('recordings-prev-day').onclick = () => pickDay(siteDate(dayStart(day) - dayMs));
  $('recordings-next-day').onclick = () => pickDay(siteDate(dayStart(day) + dayMs));
  $('recordings-prev-month').onclick = () => { month = monthStep(month, -1); loadCalendar(); };
  $('recordings-next-month').onclick = () => { month = monthStep(month, 1); loadCalendar(); };
  $('recordings-calendar-retry').onclick = loadCalendar;
  $('recordings-more-sessions').onclick = moreSessions;
  $('recordings-more-timeline').onclick = moreTimeline;
  $('recordings-seek').onsubmit = (event) => {
    event.preventDefault();
    requestAt(Number(playCamera.value), localInstant($('recordings-at')), event.submitter);
  };
  $('recordings-open-controls').onclick = () => {
    $('recordings-controls').open = true;
    if (!ready) { controlsRequested = true; return; }
    retargetControls();
  };
  $('recordings-next').onclick = () => { if (nextAt !== null) requestAt(playbackCamera, nextAt); };
  $('recordings-back').onclick = () => skip(-10);
  $('recordings-forward').onclick = () => skip(10);
  $('recordings-resume').onclick = () => { const target = pausedAt ?? position; if (target !== null) requestAt(playbackCamera, target); };
  $('recordings-stop').onclick = () => {
    closePlayer();
    if (opener?.isConnected) opener.focus();
    else $('recordings-timeline-heading').focus();
    opener = null;
  };
  video.addEventListener('timeupdate', () => { if (!tearingDown && attached && !resuming && pausedAt === null) displayPosition(absoluteTime()); });
  video.addEventListener('pause', () => { if (!tearingDown && attached && !resuming && !video.ended) pausedAt = absoluteTime(); });
  for (const type of ['pointerdown', 'keydown', 'touchstart']) {
    video.addEventListener(type, () => { userInputAt = performance.now(); }, true);
  }
  // Scrubbing a paused player moves the saved point only when the operator did it.
  video.addEventListener('seeked', () => {
    if (video.paused && pausedAt !== null && !tearingDown && !resuming && performance.now() - userInputAt < 3000) {
      pausedAt = absoluteTime(); displayPosition(pausedAt);
    }
  });
  video.addEventListener('play', resumeFromPause);
  video.addEventListener('loadedmetadata', () => {
    if (attached) $('recordings-back').hidden = $('recordings-forward').hidden = false;
  });
  video.addEventListener('playing', () => { if (!tearingDown && attached) message('Воспроизведение 1×.'); });
  video.addEventListener('ratechange', () => { if (video.playbackRate !== 1) video.playbackRate = 1; });
  video.addEventListener('ended', () => {
    if (!session || tearingDown) return;
    const end = Date.parse(session.to);
    displayPosition(Math.min(absoluteTime() ?? end, end));
    // The server caps a prepared job at one hour; continue only at its exact
    // contiguous boundary, never across an indexed gap.
    if (!session.error_code && nextAt === end && end - Date.parse(session.from) >= 3599000) {
      requestAt(playbackCamera, nextAt); return;
    }
    message(session.error_code ? errorText({detail: session.error_code}) : 'Фрагмент закончился. Выберите следующую запись.', Boolean(session.error_code));
    offerNext(session.next_at);
  });
  video.addEventListener('error', () => {
    if (attached && !tearingDown && !hls) playerFailure('Не удалось прочитать видео. Повторите просмотр с сохранённого времени.');
  });
  let pollTimer = setInterval(poll, 1000);
  window.addEventListener('pagehide', () => {
    leaving = true; ++generation;
    calendarAbort?.abort(); rangeAbort?.abort(); timelineAbort?.abort();
    clearInterval(pollTimer);
    const id = session?.id; detach(); session = null;
    position = pausedAt = playbackCamera = null;
    cancelServer(id, true).catch(() => {});
  });
  window.addEventListener('pageshow', (event) => {
    if (!event.persisted) return;
    leaving = false; polling = false;
    pollTimer = setInterval(poll, 1000);
    explicitRefresh();
  });

  let loadingCatalog = false;
  async function loadCatalog() {
    const [cameras, catalog] = await Promise.all([ui.api('/api/cameras?include_hidden=true'), ui.api('/api/camera-groups')]);
    if (leaving) return false;
    groups = catalog;
    camerasById.clear();
    for (const camera of cameras) camerasById.set(camera.id, camera);
    const group = $('recordings-group'), chosen = group.value;
    group.replaceChildren(new Option('Все группы', ''), ...groups.map((item) => new Option(item.name, item.id)),
      new Option('Без группы', 'none'));
    group.value = Array.from(group.options).some((item) => item.value === chosen) ? chosen : '';
    fillCameraSelect($('recording-camera-choice'), [...camerasById.keys()], 'Выберите камеру');
    const widget = controlsWidget();
    if (widget?.cameraId && !camerasById.has(widget.cameraId)) widget.select(null, {discard: true});
    catalogVersion++;
    return true;
  }
  async function initializeCatalog() {
    if (loadingCatalog) return;
    loadingCatalog = true;
    msg('recordings-search-status', 'Загрузка каталога камер…');
    try {
      if (!await loadCatalog()) return;
      for (const id of ['recordings-group', 'recordings-hidden', 'recordings-day', 'recordings-prev-month', 'recordings-next-month']) $(id).disabled = false;
      selectedCamera = Number(query.get('camera_id')) || null;
      ready = true;
      search();
      if (selectedCamera && Number.isFinite(explicitAt)) requestAt(selectedCamera, explicitAt);
      if (controlsRequested) { controlsRequested = false; retargetControls(); }
    } catch (error) {
      msg('recordings-search-status', `${archiveError(error)} Нажмите «Обновить архив», чтобы повторить.`, true);
    } finally { loadingCatalog = false; }
  }
  // An explicit refresh also re-reads group membership, hidden flags and camera options.
  async function explicitRefresh() {
    if (!ready) { initializeCatalog(); return; }
    if (loadingCatalog) return;
    loadingCatalog = true;
    let failure = null;
    try { await loadCatalog(); } catch (error) { failure = error; } finally { loadingCatalog = false; }
    search();
    if (failure) msg('recordings-search-status', `${archiveError(failure)} Список камер не обновлён: показан прежний состав.`, true);
  }
  $('recordings-from').value = siteDate(dayStart(initialDay) - 6 * dayMs);
  $('recordings-to').value = initialDay;
  $('recordings-zone').textContent = `Даты и часы — время объекта (${recording.zone(offset)}). Можно выбрать до 366 дней.`;
  document.querySelector('.recordings-camera-list').open = matchMedia('(min-width: 1000px)').matches;
  initializeCatalog();
})();
