// The time correction owns one frozen request. An uncertain response never changes its target or bytes.
(() => {
  'use strict';
  const $ = (id) => document.getElementById(id), UI = window.OperatorUI;
  const root = $('visit-detail');
  if (!root) return;
  const endpoint = `/api/global-persons/visits/${encodeURIComponent(root.dataset.visitId)}`;
  const errors = {
    VISIT_TIME_PREVIEW_CHANGED: 'Расчёт устарел. Рассчитайте изменение заново и проверьте новые итоги.',
    VISIT_TIME_IDENTITY_CHANGED: 'Сотрудник наблюдения изменился. Обновите наблюдение и рассчитайте изменение заново.',
    VISIT_TIME_OUTSIDE_OBSERVATION: 'Интервал должен находиться внутри первого и последнего наблюдения.',
    VISIT_TIME_FUTURE: 'Нельзя засчитать время в будущем.',
    PRESENCE_FLUSH_FAILED: 'Учёт времени не смог сохранить наблюдения. Проверьте диагностику и повторите запрос.',
    PRESENCE_UNAVAILABLE: 'Учёт времени недоступен.',
    VISIT_TIME_CORRECTION_CHANGED: 'Связанные исправления изменены. Обновите историю; посторонние записи не отменены.',
  };
  const state = { busy: false, pending: null };
  let visit = null, preview = null, previewBusy = false, previewVersion = 0, offset = null;
  let historyVersion = 0, refreshBusy = false;
  const locked = () => refreshBusy || state.busy || Boolean(state.pending) || previewBusy;
  const blocked = () => refreshBusy || state.busy || Boolean(state.pending);
  const message = (text, error = false) => UI.message($('time-status'), text, error ? 'err' : '');
  const stamp = (value) => value ? value.replace('T', ' ') : '—';
  const errorText = (error) => errors[error.detail?.code] || error.message;
  function audit() {
    const actor = $('time-actor'), reason = $('time-reason');
    for (const input of [actor, reason]) {
      if (!input.value.trim()) { input.focus(); input.reportValidity(); message('Укажите оператора и причину.', true); return null; }
    }
    return { actor: actor.value.trim(), reason: reason.value.trim(), request_id: UI.newRequestId() };
  }
  function invalidatePreview() {
    previewVersion++;
    if (state.pending) return;
    preview = null; $('time-result').hidden = true; $('time-confirm').checked = false;
  }
  function sync() {
    $('time-form').setAttribute('aria-busy', String(state.busy));
    for (const button of $('time-history').querySelectorAll('button')) button.disabled = blocked() || !visit;
    $('time-enabled').disabled = blocked() || previewBusy;
    $('time-fields').disabled = blocked() || previewBusy || !visit;
    $('time-preview').disabled = blocked() || previewBusy || !visit?.employee_id;
    $('time-confirm').disabled = blocked();
    $('time-apply').disabled = refreshBusy || state.busy || previewBusy || (!state.pending && (!preview || !$('time-confirm').checked));
    $('time-apply').textContent = state.pending ? 'Повторить тот же запрос' : 'Применить изменение часов';
    $('time-owner').textContent = visit?.employee_id ? `Сотрудник: ${visit.employee_name}.` : 'У этого наблюдения нет сотрудника, узнанного по лицу.';
    $('time-retry').hidden = !state.pending;
    $('time-retry').disabled = state.busy;
    root.dispatchEvent(new Event('journal-lock'));
  }
  async function mutate(request) {
    if (state.busy || refreshBusy) return;
    if (!state.pending && request) state.pending = Object.freeze({ ...request, options: Object.freeze({ ...request.options }) });
    const frozen = state.pending;
    if (!frozen) return;
    state.busy = true; sync(); message('Сохраняем… Не закрывайте страницу до подтверждения.');
    try {
      await UI.api(frozen.url, { method: 'POST', ...frozen.options });
    } catch (error) {
      const uncertain = !error.status || error.status < 400 || error.status === 408 || error.status >= 500;
      if (uncertain) message(errorText(error) + ' Результат не подтверждён. Повторите тот же запрос: данные и номер запроса зафиксированы. Не обновляйте страницу.', true);
      else {
        state.pending = null;
        invalidatePreview();
        message(errorText(error) + ' Эта операция не выполнена.', true);
      }
      state.busy = false;
      sync(); return;
    }
    state.pending = null; state.busy = false;
    invalidatePreview(); message(frozen.url.endsWith('/undo') ? 'Связанные исправления часов отменены. Другие записи сохранены.' : 'Показанное исправление часов применено. Проверьте итоговый отчёт.');
    sync(); loadHistory();
  }
  function jsonRequest(path, payload) {
    return { url: endpoint + path, options: { headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) } };
  }
  async function loadEmployees() {
    try {
      const employees = await UI.api('/api/employees', { cache: 'no-store' });
      const chosen = $('time-exclude').value;
      $('time-exclude').replaceChildren(new Option('Не исключать', ''));
      for (const row of employees) $('time-exclude').append(new Option(row.name + (row.active ? '' : ' (неактивен)'), row.id));
      $('time-exclude').value = chosen;
    } catch (error) { message('Список сотрудников не загружен. ' + errorText(error), true); }
    sync();
  }
  function historyRow(target, text, action, handler) {
    const row = document.createElement('li'), description = document.createElement('p'); description.textContent = text; row.append(description);
    if (handler) { const button = document.createElement('button'); button.type = 'button'; button.className = 'btn'; button.textContent = action; button.onclick = handler; row.append(button); }
    target.append(row);
  }
  async function loadHistory() {
    const ticket = ++historyVersion;
    const target = $('time-history');
    try {
      const result = await UI.api(endpoint + '/time/history', { cache: 'no-store' });
      if (ticket !== historyVersion) return;
      target.replaceChildren();
      for (const row of result.items) {
        const auditText = `${stamp(row.created_at)} · ${row.actor || 'Оператор не указан'} · ${row.reason || 'Причина не указана'}`;
        const revoked = row.created.every((item) => item.revoked_at), unavailable = row.created.some((item) => item.unavailable);
        historyRow(target, `${stamp(row.selection.started_at)} — ${stamp(row.selection.ended_at)} · ${revoked ? 'Отменено' : unavailable ? 'Записи изменены' : 'Применено'} · ${auditText}`, 'Отменить эти исправления часов', !revoked && !unavailable ? () => {
          if (blocked()) return;
          // Reveal audit fields without enabling a new time application.
          $('time-enabled').checked = true; $('time-form').hidden = false;
          const human = audit(); if (human) mutate(jsonRequest('/time/undo', { ...human, operation_id: row.operation_id }));
        } : null);
      }
      if (!result.items.length) target.textContent = 'Операций пока нет.';
    } catch (error) { if (ticket === historyVersion) { target.replaceChildren(); historyRow(target, 'История не загружена. ' + errorText(error), 'Повторить загрузку истории', loadHistory); } }
    sync();
  }
  function hours(ms) {
    const seconds = Math.floor(Math.abs(ms) / 1000);
    const fraction = Math.abs(ms) % 1000 ? '.' + String(Math.abs(ms) % 1000).padStart(3, '0') : '';
    return `${ms < 0 ? '−' : ''}${Math.floor(seconds / 3600)}:${String(Math.floor(seconds / 60) % 60).padStart(2, '0')}:${String(seconds % 60).padStart(2, '0')}${fraction}`;
  }
  $('time-form').onsubmit = async (event) => {
    event.preventDefault(); if (blocked() || previewBusy || !visit?.employee_id) return;
    const human = audit(); if (!human) return;
    invalidatePreview(); const ticket = previewVersion;
    const payload = { ...human, employee_id: visit.employee_id,
      started_at: $('time-start').value + offset, ended_at: $('time-end').value + offset,
      exclude_employee_id: $('time-exclude').value ? Number($('time-exclude').value) : null };
    previewBusy = true; sync(); message('Рассчитываем реальные дневные итоги…');
    try {
      const result = await UI.api(endpoint + '/time/preview', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) });
      if (ticket !== previewVersion) return;
      preview = { ...payload, ...result.selection, preview_sha256: result.preview_sha256 };
      $('time-rows').replaceChildren();
      for (const row of result.rows) {
        const tr = document.createElement('tr');
        for (const value of [`${row.employee_name} · ${row.date}`, row.method, hours(row.before_ms), hours(row.after_ms), hours(row.delta_ms)]) {
          const td = document.createElement('td'); td.textContent = value; tr.append(td);
        }
        $('time-rows').append(tr);
      }
      $('time-result').hidden = false; message('Проверьте итоги. Часы ещё не изменены.');
    } catch (error) { if (ticket === previewVersion) message(errorText(error), true); }
    finally { previewBusy = false; sync(); }
  };
  $('time-apply').onclick = () => {
    if (state.pending) return mutate();
    if (preview && $('time-confirm').checked) mutate(jsonRequest('/time/apply', preview));
  };
  $('time-fields').addEventListener('input', () => { invalidatePreview(); sync(); });
  $('time-confirm').onchange = sync;
  $('time-enabled').onchange = () => { $('time-form').hidden = !$('time-enabled').checked; invalidatePreview(); sync(); };
  $('time-retry').onclick = () => mutate();
  window.JournalCorrections = {
    locked,
    setLoading(value) { refreshBusy = value; sync(); },
    update(value, { evidenceOnly = false } = {}) {
      visit = value;
      if (!offset && visit.time_bounds) {
        offset = visit.time_bounds.started_at.match(/(Z|[+-]\d{2}:\d{2})$/)[0];
        // HTML datetime-local accepts milliseconds, not Python's six fractional digits.
        $('time-start').value = visit.time_bounds.started_at.slice(0, -offset.length).replace(/(\.\d{3})\d+$/, '$1');
        $('time-end').value = visit.time_bounds.ended_at.slice(0, -offset.length).replace(/(\.\d{3})\d+$/, '$1');
        $('time-zone').textContent = `Время организации: UTC${offset === 'Z' ? '+00:00' : offset}, не часовой пояс браузера. Интервал не расширяется автоматически.`;
      }
      if (!evidenceOnly) invalidatePreview();
      sync(); loadHistory();
    },
  };
  window.addEventListener('beforeunload', (event) => { if (locked()) { event.preventDefault(); event.returnValue = ''; } });
  sync(); loadEmployees();
})();
