// The camera card and archive mount the same recording controls.
(() => {
  'use strict';
  const ui = window.OperatorUI;
  const labels = {
    STARTING: 'Запуск записи', RECORDING: 'Идёт запись', RECONNECTING: 'Переподключение',
    STOPPING: 'Запись завершается', STOPPED: 'Запись остановлена', COMPLETED: 'Сеанс завершён',
    FAILED: 'Запись не выполнена', INTERRUPTED: 'Запись прервана',
  };
  const reasons = {
    STORAGE_FULL: 'Недостаточно свободного места.',
    MEDIA_ROOT_UNAVAILABLE: 'Хранилище занято или недоступно.',
    MEDIA_STORAGE_UNAVAILABLE: 'Хранилище недоступно. Проверьте диск и права сервера.',
    MEDIA_PROCESS_CONTAINMENT_UNAVAILABLE: 'Безопасный запуск медиа недоступен. Перезапустите приложение.',
    FFMPEG_UNAVAILABLE: 'FFmpeg или ffprobe недоступен на сервере.',
    MEDIA_LAUNCH_FAILED: 'Не удалось запустить процесс записи.',
    SOURCE_CHANGED: 'Подключение камеры изменилось.',
    CAMERA_DISABLED: 'Камера отключена.',
    CAMERA_RESTART_REQUIRED: 'Чтобы начать запись импортированной камеры, перезапустите приложение.',
    RECORDING_ALREADY_ACTIVE: 'Для камеры уже выполняется запись.',
    AUTOMATIC_RECORDING_CONTROLLED_BY_PROFILE: 'Автоматическая запись останавливается через режим записи.',
    RECORDING_OUTSIDE_SCHEDULE: 'Окно расписания закончилось или автоматическая запись выключена.',
    CLOCK_DISCONTINUITY: 'Часы сервера изменились.',
    APPLICATION_RESTART: 'Сервер был перезапущен.',
    APPLICATION_SHUTDOWN: 'Сервер завершил работу.',
    CONNECTION_LOST: 'Связь с камерой потеряна.',
    MEDIA_PROCESS_FAILED: 'Процесс записи завершился с ошибкой.',
    MEDIA_FINALIZATION_FAILED: 'Последний фрагмент не удалось завершить.',
    MEDIA_STOP_PENDING: 'Завершение процесса записи ещё выполняется.',
  };
  const has = (dictionary, key) => Object.hasOwn(dictionary, key);
  const reason = (code) => has(reasons, code) ? reasons[code] : 'Причина не уточнена.';
  const status = (state) => has(labels, state) ? labels[state] : 'Состояние не определено';
  const activeStates = new Set(['STARTING', 'RECORDING', 'RECONNECTING', 'STOPPING']);
  const modeOf = (profile) => profile.continuous_recording ? 'continuous' : profile.recording_intervals.length ? 'weekly' : 'manual';
  const pad = (number) => String(number).padStart(2, '0');
  const hhmm = (minutes) => `${pad(Math.floor(minutes / 60))}:${pad(minutes % 60)}`;
  const minutesOf = (time) => Number(time.slice(0, 2)) * 60 + Number(time.slice(3, 5));
  const zone = (offset) => `UTC${offset < 0 ? '−' : '+'}${hhmm(Math.abs(offset))}`;
  const describe = (error, fallback) => {
    if (error.connection) return 'Нет связи с сервером. Повторите попытку.';
    const code = typeof error.detail === 'string' ? error.detail : error.detail?.code;
    return has(reasons, code) ? reason(code) : fallback;
  };
  // One controller per mounted widget lets the archive retarget it without owning its draft.
  const controllers = new WeakMap();
  window.RecordingControls = { status, reason, zone, controller: (root) => controllers.get(root) };
  const weekdays = ['Понедельник', 'Вторник', 'Среда', 'Четверг', 'Пятница', 'Суббота', 'Воскресенье'];
  const json = (method, body) => ({ method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });

  function mount(root) {
    const $ = (name) => root.querySelector(`#recording-${name}`);
    const picker = $('camera-choice');
    const container = $('camera-controls');
    const modeForm = $('mode-form'), manualForm = $('form'), windows = $('windows'), duration = $('duration');
    const live = $('state'), operation = $('message'), savedConflict = $('conflict'), retry = $('retry');
    const selectMode = (mode) => { modeForm.elements['recording-mode'].value = mode; };
    const draftMode = () => modeForm.elements['recording-mode'].value;
    const offset = Number(root.dataset.utcOffset);
    const format = (stamp) => stamp ? new Date(Date.parse(stamp) + offset * 60000).toLocaleString('ru-RU', { timeZone: 'UTC' }) : '—';
    const gb = (bytes) => Number.isFinite(bytes) ? `${(bytes / 1e9).toLocaleString('ru-RU', {maximumFractionDigits: 1})} ГБ` : '—';
    let cameraId = Number(root.dataset.cameraId) || null;
    let camera, profile, session, current = false, editing = false, conflicted = false, busy = false;
    let epoch = 0, reading = false, incarnation = null;
    const switchBox = $('switch');
    const pendingStarts = new Map();
    const updateText = (node, text) => { if (node.textContent !== text) node.textContent = text; };
    const setMessage = (text, isError = false) => ui.message(operation, text, isError ? 'error' : '');
    $('zone-help').textContent = `Время объекта (${zone(offset)}). Если конец раньше начала, окно захватывает следующий день. 24:00 — конец суток.`;

    function windowRow({weekday, start_minute, end_minute}) {
      const row = document.createElement('div');
      row.className = 'recording-window';
      // The row is only static markup; window values are assigned via DOM properties.
      row.innerHTML = '<label class="field">День<select name="weekday"></select></label>' +
        '<label class="field">С <input name="start" type="time" step="60" required></label>' +
        '<label class="field">До <input name="end" type="time" step="60" required></label>' +
        '<label class="checkbox-field"><input name="midnight" type="checkbox">До 24:00</label>' +
        '<button type="button" class="btn" aria-label="Удалить окно">Удалить</button>';
      const [day, start, end, midnight] = row.querySelectorAll('select, input');
      for (let index = 0; index < weekdays.length; index++) day.add(new Option(weekdays[index], index));
      day.value = weekday;
      start.value = hhmm(start_minute);
      end.value = hhmm(end_minute % 1440);
      midnight.checked = end.disabled = end_minute === 1440;
      midnight.addEventListener('change', () => { end.disabled = midnight.checked; });
      row.querySelector('button').onclick = () => {
        const focus = row.nextElementSibling?.querySelector('button') || $('add-window');
        row.remove(); editing = true; render(); focus.focus();
      };
      windows.append(row);
      return day;
    }

    function showProfile(source) {
      profile = source.profile;
      incarnation = source.incarnation ?? null;
      editing = conflicted = false;
      savedConflict.hidden = true;
      selectMode(modeOf(profile));
      windows.replaceChildren();
      profile.recording_intervals.forEach(windowRow);
    }

    function render() {
      container.hidden = !cameraId;
      $('mode-fields').disabled = busy || !current;
      $('manual-fields').disabled = busy || !current;
      if (picker) picker.disabled = busy;
      if (!cameraId) return;
      const active = session && activeStates.has(session.status);
      $('start').disabled = !camera?.enabled || !!active;
      $('stop').disabled = !active || session.automatic || session.status === 'STOPPING';
      const automatic = camera?.automatic_recording;
      const basis = automatic?.mode === 'continuous' ? '24/7' : automatic?.mode === 'weekly' ? 'По неделе' : 'Только вручную';
      let state = 'Загрузка состояния записи…';
      if (camera) {
        const recorder = active ? `${session.automatic ? 'Авто: ' : 'Ручная запись: '}${status(session.status)}` :
          session ? status(session.status) : 'Запись не ведётся';
        const code = active && !session.automatic ? session.reason_code : automatic?.reason_code || session?.reason_code;
        state = `${basis} · ${recorder}${camera.enabled ? '' : ' · Камера отключена'}`;
        if (camera.enabled && automatic?.mode === 'weekly') state += automatic.scheduled_now ? ' · Окно открыто' : ' · Вне окна';
        if (code) state += ` · ${reason(code)}`;
        if (!current) state += ' · Состояние не обновлено';
      } else if (!retry.hidden) state = 'Состояние записи недоступно';
      updateText(live, state);
      updateText($('activity'), session?.started_at ? `Начало: ${format(session.started_at)}${session.deadline_at && active && !session.automatic ? ` · До ${format(session.deadline_at)}` : ''}` : '');
      const mode = draftMode();
      $('weekly').hidden = mode !== 'weekly';
      // Hidden weekly controls must not block saving manual or 24/7.
      for (const row of windows.children) {
        const [day, start, end, midnight] = row.querySelectorAll('select, input');
        day.disabled = start.disabled = midnight.disabled = mode !== 'weekly';
        end.disabled = mode !== 'weekly' || midnight.checked;
      }
      $('mode-help').textContent = mode === 'manual'
        ? (profile?.recording_intervals.length ? 'Сохранение отключит авто и удалит недельные окна.' : 'Автоматическая запись выключена.')
        : mode === 'continuous' ? 'Автоматическая запись каждый день. Сохранённые недельные окна останутся в профиле.'
        : 'Автоматическая запись только в указанных окнах. Окна не должны пересекаться.';
      $('save-mode').disabled = !editing || conflicted;
    }

    function renderStorage(storage) {
      const bytes = storage.bytes_used;
      const used = bytes > 0 && bytes < 1e8
        ? (bytes < 1e5 ? 'менее 0,1 МБ' : `${(bytes / 1e6).toLocaleString('ru-RU', {maximumFractionDigits: 1})} МБ`)
        : gb(bytes);
      const text = `Диск: свободно ${gb(storage.free_bytes)} · Записи: ${used} из ${gb(storage.max_bytes)} · Хранение до ${storage.retention_days} дн.` +
        (storage.quota_shortened_retention ? ' Лимит сокращает срок хранения.' : '') +
        (storage.reason_code ? ` ${reason(storage.reason_code)}` : '');
      updateText($('policy'), text);
    }

    // Background measurements update the live status, never an in-progress profile draft.
    async function refresh({ discard = false, force = false, snapshot } = {}) {
      if (busy || (reading && !force)) return false;
      const ticket = ++epoch, id = cameraId;
      reading = true;
      const [result, disk] = await Promise.allSettled([
        snapshot || (id ? ui.api(`/api/cameras/${id}`, {cache: 'no-store'}) : null),
        ui.api('/api/recordings/status', {cache: 'no-store'}),
      ]);
      if (ticket !== epoch) return false;
      reading = false;
      current = result.status === 'fulfilled' && Boolean(id);
      retry.hidden = result.status === 'fulfilled' && disk.status === 'fulfilled';
      if (current) {
        const next = result.value;
        // A delayed answer to a request made before our newest confirmed save is not newer state.
        const older = !discard && profile && (next.incarnation ?? null) === incarnation && next.profile.revision < profile.revision;
        if (!older) {
          camera = next;
          session = camera.recording;
          if ((!editing && profile?.revision !== camera.profile.revision) || discard || !profile) showProfile(camera);
        }
      }
      if (disk.status === 'fulfilled') renderStorage(disk.value.storage);
      else updateText($('policy'), describe(disk.reason, 'Состояние диска недоступно.'));
      render();
      return current;
    }

    function selectedWindows() {
      return Array.from(windows.children, (row) => {
        const [day, start, end, midnight] = row.querySelectorAll('select, input');
        return {weekday: Number(day.value), start_minute: minutesOf(start.value), end_minute: midnight.checked ? 1440 : minutesOf(end.value)};
      });
    }
    function overlaps(intervals) {
      const week = 7 * 1440, spans = [];
      for (const {weekday, start_minute: from, end_minute: to} of intervals) {
        if (from === to) return true;
        const left = weekday * 1440 + from, right = weekday * 1440 + to + (to < from ? 1440 : 0);
        spans.push([left, Math.min(week, right)]);
        if (right > week) spans.push([0, right - week]);
      }
      spans.sort((left, right) => left[0] - right[0]);
      return spans.some(([start], index) => index && start < spans[index - 1][1]);
    }
    async function mutate(form, action, onError) {
      if (busy || !current) return;
      busy = true; ++epoch; reading = false;
      ui.setBusy(form, true); render();
      try { await action(); }
      catch (error) { onError(error); }
      finally { busy = false; ui.setBusy(form, false); render(); refresh(); }
    }

    modeForm.addEventListener('input', () => { editing = true; render(); });
    $('add-window').onclick = () => {
      const day = windowRow({weekday: 0, start_minute: 540, end_minute: 1020});
      editing = true; render(); day.focus();
    };
    modeForm.addEventListener('submit', (event) => {
      event.preventDefault();
      if (!profile || !editing || conflicted) return;
      const mode = draftMode(), intervals = mode === 'weekly' ? selectedWindows() : [];
      if (mode === 'weekly' && (!intervals.length || overlaps(intervals))) {
        setMessage(intervals.length ? 'Уберите пересечения и окна нулевой длительности.' : 'Добавьте хотя бы одно окно.', true);
        return;
      }
      const body = {expected_revision: profile.revision, continuous_recording: mode === 'continuous'};
      if (mode !== 'continuous') body.recording_intervals = intervals;
      mutate(modeForm, async () => {
        camera = await ui.api(`/api/cameras/${cameraId}/profile`, json('PUT', body));
        session = camera.recording;
        showProfile(camera);
        setMessage('Режим сохранён.');
      }, (error) => {
        if (error.status === 409) {
          conflicted = true; conflict.show(error); $('reload-mode').focus();
        }
        setMessage(describe(error, error.status === 409 ? 'Изменение не применено.' : error.status === 422
          ? 'Проверьте дни, время и пересечения окон.' : 'Не удалось сохранить режим.'), true);
      });
    });
    const conflict = ui.conflict(savedConflict, $('reload-mode'), async () => {
      if (busy || !await refresh({discard: true, force: true})) {
        setMessage('Не удалось загрузить режим. Повторите попытку.', true);
        return false;
      }
      setMessage('Загружен сохранённый режим.');
      modeForm.querySelector('input:checked')?.focus();
      return true;
    });

    manualForm.addEventListener('submit', (event) => {
      event.preventDefault();
      if ($('start').disabled) return;
      const seconds = Number(duration.value) * 60, id = cameraId;
      const pending = pendingStarts.get(id);
      const body = pending?.duration_seconds === seconds ? pending :
        { camera_id: id, request_id: ui.newRequestId(), duration_seconds: seconds };
      mutate(manualForm, async () => {
        pendingStarts.set(id, body);
        session = await ui.api('/api/recordings/sessions', json('POST', body));
        pendingStarts.delete(id);
        setMessage(activeStates.has(session.status) ? 'Запрос на ручную запись принят.' : 'Этот сеанс уже завершён.');
      }, (error) => {
        // A lost, damaged or unclassified response may hide a created session: keep the UUID for the retry.
        const code = typeof error.detail === 'string' ? error.detail : error.detail?.code;
        const unknown = error.connection || (error.status >= 200 && error.status < 300) ||
          (error.status >= 500 && !has(reasons, code)) || error.name === 'AbortError' || error.status === undefined;
        if (!unknown) pendingStarts.delete(id);
        setMessage(unknown ? 'Не удалось подтвердить запуск: ответ сервера не получен или повреждён. Состояние обновлено; повтор использует тот же запрос и не создаст вторую запись.'
          : describe(error, 'Запуск ручной записи отклонён.'), true);
      });
    });
    $('stop').onclick = () => mutate(manualForm, async () => {
      session = await ui.api(`/api/recordings/sessions/${session.id}/stop`, {method: 'POST'});
      setMessage(session.status === 'STOPPING' ? 'Запись завершается.' : 'Ручная запись остановлена.');
    }, (error) => { setMessage(describe(error, 'Не удалось остановить запись.'), true); });

    const cameraLabel = (id) => Array.from(picker.options).find((item) => item.value === String(id))?.textContent || 'камера';
    function applyCamera(id) {
      cameraId = id;
      camera = profile = session = null;
      incarnation = null;
      current = editing = conflicted = false;
      savedConflict.hidden = switchBox.hidden = true; windows.replaceChildren();
      selectMode('manual'); manualForm.reset(); setMessage('');
      picker.value = id ? String(id) : '';
      render(); refresh({force: true});
    }
    // Never lose an unsaved mode draft to a camera change; the operator confirms the switch.
    function selectCamera(value, { discard = false } = {}) {
      const id = Number(value) || null;
      picker.value = cameraId ? String(cameraId) : '';
      if (id === cameraId) { switchBox.hidden = true; return true; }
      if (busy) { setMessage('Дождитесь завершения текущей операции с записью.', true); return false; }
      if (editing && id && !discard) {
        $('switch-text').textContent = `Для камеры «${cameraLabel(cameraId)}» есть несохранённые изменения режима. Перейти к камере «${cameraLabel(id)}» и отбросить их?`;
        $('switch-confirm').dataset.camera = id;
        switchBox.hidden = false;
        $('switch-cancel').focus();
        return false;
      }
      applyCamera(id);
      return true;
    }
    if (picker) {
      picker.addEventListener('change', () => selectCamera(picker.value));
      $('switch-confirm').onclick = () => selectCamera($('switch-confirm').dataset.camera, { discard: true });
      $('switch-cancel').onclick = () => { switchBox.hidden = true; picker.focus(); };
      controllers.set(root, { get cameraId() { return cameraId; }, get dirty() { return editing; }, select: selectCamera });
    }
    retry.onclick = () => refresh({force: true});
    root.closest('details')?.addEventListener('toggle', () => { if (root.getClientRects().length) refresh(); });
    if (!picker) {
      window.addEventListener('camera-state', (event) => {
        if (root.getClientRects().length) refresh({snapshot: event.detail});
      });
      const panel = root.closest('[role=tabpanel]');
      if (panel) new MutationObserver(() => { if (!panel.hidden) refresh(); })
        .observe(panel, {attributeFilter: ['hidden']});
    }
    const visibleRefresh = () => { if (!document.hidden && root.getClientRects().length) refresh(); };
    let poll = setInterval(visibleRefresh, 5000);
    document.addEventListener('visibilitychange', visibleRefresh);
    window.addEventListener('pagehide', () => { ++epoch; reading = false; clearInterval(poll); });
    window.addEventListener('pageshow', (event) => {
      if (event.persisted) { poll = setInterval(visibleRefresh, 5000); visibleRefresh(); }
    });
    render(); visibleRefresh();
  }
  document.querySelectorAll('[data-recording-controls]').forEach(mount);
})();
