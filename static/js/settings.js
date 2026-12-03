(() => {
  'use strict';
  const { api, setBusy, message, dialog } = window.OperatorUI;
  const $ = (id) => document.getElementById(id);
  const form = $('settings-form');
  const labels = {
    min_recognition_confidence: 'Порог сходства лица',
    live_face_min_size: 'Минимальный размер лица, пикселей',
    ai_device: 'Вычислительное устройство AI',
    ai_fps: 'Частота AI по умолчанию, кадров/с',
    attendance_live_gap_minutes: 'Перерыв внутри дня, мин',
    attendance_day_gap_minutes: 'Перерыв для итога дня, мин',
    recording_retention_days: 'Срок хранения локального видео, дней',
    recording_max_bytes: 'Общий лимит видео и кеша, ГБ',
    journal_image_keep_days: 'Срок хранения снимков журнала, дней',
    telegram_enabled: 'Включить Telegram',
    telegram_bot_token: 'Новый токен бота Telegram',
    telegram_chat_id: 'Идентификатор чата Telegram',
    telegram_notify_presence: 'Уведомлять о первом появлении сотрудника за день',
  };
  const sources = { environment: 'Окружение — изменение только администратором', operator: 'Операторский файл', dotenv: 'Настройка развёртывания (.env)', default: 'По умолчанию', file_secret: 'Секрет развёртывания' };
  const errors = {
    OPERATOR_SETTINGS_CONFLICT: 'Версия настроек изменилась. Сверьте черновик с сервером.',
    OPERATOR_SETTINGS_EXTERNAL_CHANGE: 'Файл настроек изменён вне интерфейса. Сверьте версию или обратитесь к администратору.',
    OPERATOR_SETTINGS_ENVIRONMENT_LOCKED: 'Поле задано окружением и недоступно для изменения.',
    OPERATOR_SETTINGS_INVALID_VALUES: 'Проверьте типы и допустимые границы значений.',
    OPERATOR_SETTINGS_INVALID_EFFECTIVE_CONFIG: 'Проверьте настройки: итоговый перерыв не должен быть короче перерыва внутри дня; все числа должны быть конечными.',
    OPERATOR_SETTINGS_WRITE_FAILED: 'Не удалось записать настройки. Предыдущий файл сохранён. Проверьте доступ к диску и повторите.',
    OPERATOR_SETTINGS_READ_FAILED: 'Файл настроек недоступен или повреждён. Обратитесь к администратору; черновик остаётся в этой вкладке.',
    OPERATOR_SETTINGS_AI_BUSY: 'AI занят. Настройки не изменены; попробуйте ещё раз.',
    OPERATOR_SETTINGS_AI_UNAVAILABLE: 'Не удалось загрузить модели AI. Предыдущие настройки сохранены.',
    OPERATOR_SETTINGS_GALLERY_UNAVAILABLE: 'Не удалось загрузить совместимую галерею лиц. Предыдущие настройки сохранены.',
    OPERATOR_SETTINGS_CUDA_UNAVAILABLE: 'CUDA недоступна. Выберите CPU или автоматический режим.',
    OPERATOR_SETTINGS_TELEGRAM_UNAVAILABLE: 'Не удалось запустить уведомления. Предыдущие настройки сохранены.',
    OPERATOR_SETTINGS_TELEGRAM_CHAT_INVALID: 'Введите числовой ID чата или имя канала с @.',
    TELEGRAM_DISABLED: 'Включите и сохраните настройки Telegram, затем повторите тест.',
    TELEGRAM_TOKEN_REQUIRED: 'Сначала сохраните токен бота.',
    TELEGRAM_CHAT_REQUIRED: 'Укажите чат и сохраните его или отправьте боту /start в нужной группе.',
    TELEGRAM_CHAT_INVALID: 'Сохранённый идентификатор чата неверен. Введите числовой ID или имя канала с @.',
    TELEGRAM_CONFIGURATION_CHANGED: 'Настройки Telegram изменились. Повторите тест.',
    TELEGRAM_REQUEST_FAILED: 'Не удалось связаться с Telegram. Проверьте токен и соединение.',
    TELEGRAM_API_ERROR: 'Telegram не подтвердил отправку.',
  };
  let baseline = null, latest = null, reviewed = null, busy = false, loading = false;
  let testingTelegram = false;
  let generation = 0, clearToken = false, lastUpdated = null;
  const touched = new Set(), resets = new Set(), controls = new Map();
  const dirty = () => touched.size > 0 || resets.size > 0 || clearToken;
  const errorText = (error) => errors[error.detail] || error.message || 'Не удалось получить данные. Повторите запрос.';
  const display = (key, value) => key === 'telegram_bot_token' ? 'Секрет изменён (значение скрыто)' :
    typeof value === 'boolean' ? (value ? 'Включено' : 'Выключено') :
    key === 'recording_max_bytes' ? `${Number(value) / 1e9} ГБ` : String(value === '' ? 'Не задано' : value);

  function buildFields(view) {
    for (const [key, labelText] of Object.entries(labels)) {
      const info = view.fields[key], c = info.constraints;
      const wrap = document.createElement('div'); wrap.className = 'settings-field';
      const label = document.createElement('label');
      const input = document.createElement(c.enum ? 'select' : 'input');
      input.id = `setting-${key}`; input.name = key;
      label.htmlFor = input.id;
      if (c.type === 'boolean') {
        label.className = 'setup-check'; input.type = 'checkbox';
        const text = document.createElement('span'); text.textContent = labelText;
        label.append(input, text);
      } else {
        label.className = 'field'; label.append(document.createTextNode(labelText));
        if (c.enum) {
          for (const value of c.enum) {
            const option = document.createElement('option'); option.value = value;
            option.textContent = { auto: 'Автоматически', cpu: 'CPU', cuda: 'CUDA' }[value] || value;
            input.append(option);
          }
        } else if (key === 'telegram_bot_token') {
          input.type = 'password'; input.autocomplete = 'new-password';
          input.placeholder = 'Оставить текущий токен';
        } else if (c.type === 'number' || c.type === 'integer') {
          input.type = 'number'; input.required = true;
          input.step = c.type === 'integer' ? '1' : 'any';
          const scale = key === 'recording_max_bytes' ? 1e9 : 1;
          if (key === 'recording_max_bytes') input.step = 'any';
          if (c.minimum !== undefined) input.min = String(c.minimum / scale);
          if (c.maximum !== undefined) input.max = String(c.maximum / scale);
          if (c.exclusiveMinimum !== undefined) input.min = String(c.exclusiveMinimum / scale);
        } else { input.type = 'text'; }
        label.append(input);
      }
      const note = document.createElement('p'); note.className = 'muted small'; note.id = `${input.id}-source`;
      input.setAttribute('aria-describedby', note.id);
      const resetLabel = document.createElement('label'); resetLabel.className = 'setup-check settings-reset';
      const reset = document.createElement('input'); reset.type = 'checkbox';
      const resetText = document.createElement('span'); resetText.textContent = 'Сбросить переопределение';
      resetLabel.append(reset, resetText);
      wrap.append(label, note, resetLabel); $(`settings-${info.category}`).append(wrap);
      controls.set(key, { input, note, reset });
      input.addEventListener('input', () => {
        if (key === 'telegram_bot_token') {
          clearToken = false;
          if (input.value) touched.add(key); else touched.delete(key);
        } else touched.add(key);
        message($('settings-message'), 'Черновик ещё не сохранён. Текущие настройки не изменены.');
      });
      reset.addEventListener('change', () => {
        if (reset.checked) resets.add(key); else resets.delete(key);
        syncDisabled();
        message($('settings-message'), 'Сброс добавлен в черновик. Нажмите «Сохранить», чтобы применить его.');
      });
    }
  }
  function syncDisabled() {
    if (!baseline) return;
    $('settings-controls').disabled = busy;
    for (const [key, row] of controls) {
      const info = baseline.fields[key];
      row.input.disabled = busy || info.locked || resets.has(key);
      row.reset.disabled = busy || info.locked || (!info.overridden && info.source !== 'operator' && !resets.has(key));
    }
    $('settings-clear-token').disabled = busy || baseline.fields.telegram_bot_token.locked || resets.has('telegram_bot_token');
    $('settings-test-telegram').disabled = busy || testingTelegram;
    $('settings-save').disabled = busy;
  }
  function fill(view, preserve = false) {
    if (!controls.size) buildFields(view);
    for (const [key, row] of controls) {
      if (!preserve || (!touched.has(key) && !resets.has(key) && !(key === 'telegram_bot_token' && clearToken))) {
        if (key === 'telegram_bot_token') row.input.value = '';
        else if (row.input.type === 'checkbox') row.input.checked = view.values[key];
        else row.input.value = key === 'recording_max_bytes' ? view.values[key] / 1e9 : view.values[key];
      }
      row.note.textContent = sources[view.fields[key].source] || 'Источник недоступен';
      row.reset.checked = resets.has(key);
    }
    if (baseline && baseline.version !== view.version) message($('settings-telegram-message'), '');
    baseline = view; latest = view; syncDisabled();
    $('settings-token-state').textContent = view.values.has_telegram_bot_token ? 'Токен задан.' : 'Токен не задан.';
    const chat = view.telegram_delivery_chat_id;
    $('settings-telegram-help').textContent = chat
      ? `Тест отправит сообщение в чат ${chat}. Черновик не используется.`
      : 'Тест использует применённые настройки, не черновик.';
    const offset = view.values.attendance_utc_offset_minutes;
    const minutes = Math.abs(offset);
    const hhmm = `${String(Math.floor(minutes / 60)).padStart(2, '0')}:${String(minutes % 60).padStart(2, '0')}`;
    $('settings-offset').textContent = `Часовой пояс отчётов: UTC${offset >= 0 ? '+' : '−'}${hhmm} (только чтение).`;
  }
  function connectivity(offline = false) {
    $('settings-connection').textContent = offline ? `Нет связи с сервером. ${lastUpdated ? `Последнее обновление: ${lastUpdated.toLocaleTimeString('ru-RU')}. Данные устарели.` : 'Настройки ещё не загружены.'}` :
      `Обновлено ${lastUpdated.toLocaleTimeString('ru-RU')}. ${latest.disk_drift
        ? 'Внешние изменения не применены. Показаны действующие настройки.'
        : 'Черновик не заменяется при обновлении.'}`;
  }
  async function refresh() {
    if (busy || loading) return;
    loading = true; const request = ++generation;
    try {
      const view = await api('/api/settings');
      if (request !== generation) return;
      latest = view; lastUpdated = new Date(); connectivity();
      if (!baseline || (!dirty() && !form.contains(document.activeElement))) fill(view);
      else if (baseline.version !== view.version) $('settings-conflict').hidden = false;
      $('settings-retry').hidden = true;
    } catch (error) {
      if (request !== generation) return;
      connectivity(true); $('settings-retry').hidden = false;
      message($('settings-message'), errorText(error), 'error');
    } finally { loading = false; }
  }
  function values() {
    const result = {};
    for (const key of touched) {
      if (resets.has(key)) continue;
      const input = controls.get(key).input;
      if (key === 'telegram_bot_token' && !input.value) continue;
      result[key] = input.type === 'checkbox' ? input.checked : input.type === 'number' ? Number(input.value) : input.value;
      if (key === 'recording_max_bytes') result[key] = Math.round(result[key] * 1e9);
    }
    if (clearToken && !resets.has('telegram_bot_token')) result.telegram_bot_token = '';
    return result;
  }
  form.addEventListener('submit', async (event) => {
    event.preventDefault(); if (busy || !baseline) return;
    if (!dirty()) { message($('settings-message'), 'Нет изменений для сохранения.'); return; }
    busy = true; ++generation; setBusy(form, true); syncDisabled();
    try {
      const view = await api('/api/settings', { method: 'PUT', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ expected_version: baseline.version, values: values(), reset_keys: [...resets] }) });
      touched.clear(); resets.clear(); clearToken = false; reviewed = null;
      fill(view); $('settings-conflict').hidden = true; $('settings-review-panel').hidden = true;
      lastUpdated = new Date(); connectivity();
      message($('settings-message'), 'Настройки сохранены и применены.');
      if (view.applied_keys.includes('ai_device') || view.applied_keys.includes('ai_fps')) refreshRuntime();
    } catch (error) {
      if (error.status === 409) $('settings-conflict').hidden = false;
      message($('settings-message'), errorText(error), 'error');
    } finally { busy = false; setBusy(form, false); syncDisabled(); }
  });
  $('settings-review').addEventListener('click', async () => {
    if (busy || !baseline) return;
    const original = baseline;
    try {
      const view = await api('/api/settings');
      if (busy || baseline !== original) return;
      reviewed = view; latest = reviewed;
      const list = $('settings-review-list'); list.replaceChildren();
      const keys = new Set([...Object.keys(labels).filter((key) => key !== 'telegram_bot_token' && baseline.values[key] !== reviewed.values[key]), ...touched, ...resets]);
      if (baseline.version !== reviewed.version && (baseline.values.has_telegram_bot_token || reviewed.values.has_telegram_bot_token)) keys.add('telegram_bot_token');
      const draft = values();
      for (const key of keys) {
        const li = document.createElement('li');
        li.textContent = key === 'telegram_bot_token' ? `${labels[key]}: значение скрыто; ${resets.has(key) ? 'вы выбрали сброс переопределения' : Object.hasOwn(draft, key) ? 'ваш секретный черновик сохранён' : 'токен не будет перезаписан вашим черновиком'}.` :
          `${labels[key]}: на сервере ${display(key, reviewed.values[key])}; ${resets.has(key) ? 'вы выбрали сброс переопределения' : Object.hasOwn(draft, key) ? `ваш черновик ${display(key, draft[key])}` : 'принять серверное значение'}.`;
        list.append(li);
      }
      if (!keys.size) { const li = document.createElement('li'); li.textContent = 'Значения совпадают; изменилась версия файла.'; list.append(li); }
      $('settings-review-panel').hidden = false;
    } catch (error) { message($('settings-message'), errorText(error), 'error'); }
  });
  $('settings-rebase').addEventListener('click', () => {
    if (!reviewed || busy) return;
    fill(reviewed, true); reviewed = null;
    $('settings-conflict').hidden = true; $('settings-review-panel').hidden = true;
    message($('settings-message'), 'Черновик перенесён на просмотренную версию. Проверьте поля и сохраните; ничего ещё не записано.');
  });
  $('settings-cancel').addEventListener('click', () => {
    if (busy || !latest) return;
    touched.clear(); resets.clear(); clearToken = false; reviewed = null;
    fill(latest); $('settings-conflict').hidden = true; $('settings-review-panel').hidden = true;
    message($('settings-message'), 'Черновик отменён. Показаны сохранённые настройки.');
  });
  const clearDialog = dialog($('token-clear-dialog'), $('settings-clear-token'));
  $('settings-clear-token').addEventListener('click', () => clearDialog.open());
  $('token-clear-confirm').addEventListener('click', () => {
    clearToken = true; touched.delete('telegram_bot_token'); controls.get('telegram_bot_token').input.value = '';
    clearDialog.close(); message($('settings-message'), 'Очистка токена добавлена в черновик. Нажмите «Сохранить».');
  });
  $('settings-retry').addEventListener('click', refresh);
  $('settings-test-telegram').addEventListener('click', async () => {
    if (!baseline || busy || testingTelegram) return;
    const status = $('settings-telegram-message');
    const version = baseline.version;
    testingTelegram = true; syncDisabled();
    message(status, 'Отправляем тестовое сообщение…');
    try {
      const result = await api('/api/settings/telegram/test', { method: 'POST' });
      if (baseline.version !== version) return;
      if (result.ok) message(status, 'Тестовое сообщение отправлено.');
      else message(status, errors[result.code] || 'Telegram не принял сообщение. Проверьте токен и чат.', 'error');
    } catch (error) {
      if (baseline.version === version) message(status, errorText(error), 'error');
    } finally { testingTelegram = false; syncDisabled(); }
  });

  let workplaceId = null, workplaceBusy = false;
  const workplaceDialog = dialog($('workplace-dialog'), $('workplace-add'), { isBusy: () => workplaceBusy });
  function editWorkplace(row, trigger) {
    workplaceId = row?.id || null; $('workplace-name').value = row?.name || '';
    $('workplace-active').checked = row?.active ?? true;
    $('workplace-active').disabled = !row;
    $('workplace-dialog-heading').textContent = row ? 'Изменить рабочее место' : 'Добавить рабочее место';
    message($('workplace-dialog-status'), ''); workplaceDialog.open(trigger);
  }
  async function workplaces() {
    try {
      const rows = await api('/api/workplaces');
      const list = $('settings-workplaces'); list.replaceChildren();
      for (const row of rows) {
        const li = document.createElement('li'), text = document.createElement('span'), button = document.createElement('button');
        text.textContent = `${row.name} — ${row.active ? 'Активное' : 'В архиве'}`;
        button.type = 'button'; button.className = 'btn'; button.textContent = 'Переименовать / архивировать';
        button.addEventListener('click', () => editWorkplace(row, button)); li.append(text, button); list.append(li);
      }
      message($('workplace-status'), rows.length ? `${rows.length} рабочих мест` : 'Рабочих мест пока нет. Добавьте магазин или офис при необходимости.');
      $('workplace-retry').hidden = true;
    } catch (error) { message($('workplace-status'), errorText(error), 'error'); $('workplace-retry').hidden = false; }
  }
  $('workplace-add').addEventListener('click', (event) => editWorkplace(null, event.currentTarget));
  $('workplace-retry').addEventListener('click', workplaces);
  $('workplace-form').addEventListener('submit', async (event) => {
    event.preventDefault(); if (workplaceBusy) return;
    workplaceBusy = true; setBusy($('workplace-form'), true);
    try {
      const payload = { name: $('workplace-name').value };
      if (workplaceId) payload.active = $('workplace-active').checked;
      await api(`/api/workplaces${workplaceId ? `/${workplaceId}` : ''}`, { method: workplaceId ? 'PUT' : 'POST',
        headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) });
      workplaceBusy = false; workplaceDialog.close(); await workplaces();
    } catch (error) { message($('workplace-dialog-status'), errorText(error), 'error'); }
    finally { workplaceBusy = false; setBusy($('workplace-form'), false); }
  });
  let runtimeBusy = false;
  async function refreshRuntime() {
    if (runtimeBusy) return;
    runtimeBusy = true; $('runtime-refresh').disabled = true;
    try {
      const view = await api('/api/debug/status');
      const model = view.models || {}, migration = model.gallery_migration || {}, journal = view.journal || {};
      const show = (value) => value == null ? 'нет данных' : String(value);
      const facts = [
        ['Файлы моделей', Object.entries(model.component_status || {}).map(([key, state]) => `${key}: ${state}`).join('; ') || 'нет данных'],
        ['Галерея лиц', model.gallery_current ? 'Актуальна' : 'Недоступна / устарела — лица не сопоставляются'],
        ['Миграция образцов', `Пересчитано: ${show(migration.faces_reencoded)}; нужны новые фото: ${show(migration.faces_need_reenrollment)}`],
        ['Журнал людей', journal.state === 'OK' ? 'Сохранение работает' : journal.state === 'JOURNAL_DEGRADED' ? 'Есть разрыв сохранения — полнота не гарантирована' : 'Состояние недоступно'],
      ];
      $('runtime-facts').replaceChildren();
      for (const [label, value] of facts) {
        const dt = document.createElement('dt'), dd = document.createElement('dd');
        dt.textContent = label; dd.textContent = value; $('runtime-facts').append(dt, dd);
      }
      $('runtime-cameras').replaceChildren();
      for (const camera of view.cameras || []) {
        const li = document.createElement('li'), metric = camera.inference;
        li.textContent = `№${camera.id}: соединение ${camera.status}; ` + (metric
          ? `обработка ${metric.processed_fps_10s?.toFixed(1) ?? '—'} / ${metric.target_fps} кадров/с, p95 ${metric.completion_age_p95_seconds?.toFixed(3) ?? '—'} с. ${metric.reason_codes.join(', ')}`
          : 'анализ не выполняется / нет данных.');
        $('runtime-cameras').append(li);
      }
      $('runtime-status').textContent = `Состояние на ${new Date(view.updated_at).toLocaleString('ru-RU')}. Обновляется кнопкой, не меняет черновик.`;
    } catch (_) {
      $('runtime-status').textContent = 'Состояние AI не обновлено. Показанные ранее данные устарели; настройки доступны независимо.';
    } finally { runtimeBusy = false; $('runtime-refresh').disabled = false; }
  }
  $('runtime-refresh').addEventListener('click', refreshRuntime);
  refreshRuntime();
  document.addEventListener('visibilitychange', () => { if (!document.hidden) refresh(); });
  setInterval(() => { if (!document.hidden) refresh(); }, 5000);
  refresh(); workplaces();
})();
