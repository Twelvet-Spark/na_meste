import { cameraChoices, createLabelAttempt, createSessionAttempt, createSessionReads, groupQuery, labelChangeCount, labelShortcut } from './face_label_state.mjs';
import { canPromoteSample, createPromotionAttempt, submitCameraMutation } from './camera_reference_state.mjs';

const ui = window.OperatorUI;
const $ = (id) => document.getElementById(`face-${id}`);
const apiRoot = '/api/face-collection';
const pathId = encodeURIComponent;
const roleName = { REFERENCE: 'Для эталонов', EVALUATION: 'Для проверки' };
const decisionName = { UNLABELED: 'Без метки', EMPLOYEE: 'Сотрудник', NON_EMPLOYEE: 'Не сотрудник', SKIPPED: 'Пропустить' };
const sessionName = { ACTIVE: 'Идёт сбор', PAUSED: 'Пауза', STOPPED: 'Остановлен', EXPIRED: 'Срок истёк', INTERRUPTED: 'Прерван' };
const sessionTone = { ACTIVE: 'online', PAUSED: 'connecting' };
const reasonName = {
  AI_DISABLED: 'AI-обработка выключена', CAMERA_AI_DISABLED: 'AI камеры выключен',
  CAMERA_OFFLINE: 'Нет связи с камерой', CAMERA_DISABLED: 'Камера выключена',
  SOURCE_CHANGED: 'Источник камеры изменился', GALLERY_CHANGED: 'Галерея изменилась', POLICY_CHANGED: 'Условия сбора изменились',
  BASELINE_CHANGED: 'Условия пилота изменились', COLLECTION_UNAVAILABLE: 'Сбор недоступен',
  MATERIAL_FULL: 'Не хватает места для образцов', MATERIAL_UNAVAILABLE: 'Хранилище материала недоступно',
  STOP_PENDING: 'Приём прекращён, остановка сохраняется', RESTART: 'Сервер перезапущен',
};
const timeFormat = new Intl.DateTimeFormat('ru-RU', { dateStyle: 'short', timeStyle: 'medium' });
const qualityFormat = new Intl.NumberFormat('ru-RU', { maximumFractionDigits: 3 });
const dateLabel = (value) => timeFormat.format(new Date(value));
const cameraList = $('camera-choices');
const sessionForm = $('session-form');
const sessionList = $('session-list');
const sessionFilter = $('filter-session');
const cameraFilter = $('filter-camera');
const candidateFilter = $('filter-candidate');
const groupList = $('groups');
const detail = $('group-detail');
const samplesList = $('samples');
const employeeSelect = $('employee');
const decision = $('decision');
const confirm = $('label-confirm');
const confirmApply = $('label-confirm-apply');
const promoteConfirm = $('promote-confirm');
const promoteApply = $('promote-confirm-apply');
const promoteResume = $('promote-resume');
const deleteDialog = $('session-delete');
const deleteApply = $('session-delete-apply');
const deleteReportLoss = $('session-delete-report-loss');
const deleteReportAck = $('session-delete-report-ack');

let sessions = [], cameras = [], completedExpanded = false, cameraBusy = false, sessionsRefreshQueued = false;
let startAttempt, deleting, deleteBusy = false;
let groups = new Map(), nextCursor, groupRead, queueFailedAt, reopenOnRetry, sampleRead, candidateRead;
let currentGroup, samples = [], available = new Set(), imageFailed = new Set();
let activeEmployees = new Map(), employeeBusy = false, employeesReady = false;
let pendingLabel, saveBusy = false, retryingLabel = false;
let promotion, promoteBusy = false;
const sessionReads = createSessionReads();
const stopping = new Set();
const cameraSelection = ui.selection(cameraList);
const sampleSelection = ui.selection(samplesList);
const labelDialog = ui.dialog(confirm, $('label-save'), { isBusy: () => saveBusy });
const promoteDialog = ui.dialog(promoteConfirm, null, { isBusy: () => promoteBusy });
const removalDialog = ui.dialog(deleteDialog, null, { isBusy: () => deleteBusy });

function node(tag, text, className) {
  const el = document.createElement(tag);
  if (text != null) el.textContent = text;
  if (className) el.className = className;
  return el;
}
function button(text, action, className = 'btn') {
  const el = node('button', text, className);
  el.type = 'button';
  el.addEventListener('click', action);
  return el;
}
function checkbox(value, text) {
  const label = node('label', null, 'checkbox-field');
  const input = node('input');
  input.type = 'checkbox';
  input.value = value;
  input.dataset.selectItem = '';
  label.append(input, node('span', text));
  return { label, input };
}
function replaceOptions(select, options) {
  if (select.options.length === options.length && options.every(([value, text], index) =>
    select.options[index].value === value && select.options[index].text === text)) return;
  const current = select.value;
  select.replaceChildren(...options.map(([value, name]) => new Option(name, value)));
  select.value = options.some(([value]) => value === current) ? current : options[0][0];
}
function errorMessage(error) { return error.detail?.message || error.message; }
function showError(target, prefix, error) { ui.message(target, `${prefix} ${errorMessage(error)}`, 'error'); }
const reportInputsChanged = (detail = 'report') => document.dispatchEvent(new CustomEvent('face-collection-changed', { detail }));
function post(route, data) {
  return ui.api(`${apiRoot}${route}`, { method: 'POST', ...(data && {
    headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(data),
  }) });
}
const isRunning = (session) => ['ACTIVE', 'PAUSED'].includes(session.state);
const sessionLabel = (session) => `${dateLabel(session.start_utc)} · ${roleName[session.role]}`;
function initialCameraFilters() {
  const historical = new Map();
  for (const session of sessions) {
    for (const camera of session.cameras) {
      const id = String(camera.camera_id);
      if (!historical.has(id)) historical.set(id, camera.camera_name);
    }
  }
  for (const { source, name } of cameras) historical.set(String(source.camera_id), name);
  replaceOptions(cameraFilter, [['', 'Все камеры'], ...historical]);
}
function replaceSessionFilters() {
  replaceOptions(sessionFilter, [['', 'Все сеансы'], ...sessions.map((s) => [s.session_id, sessionLabel(s)])]);
  const pilots = new Map();
  for (const session of sessions) if (!pilots.has(session.pilot_id)) {
    pilots.set(session.pilot_id, `${sessionLabel(session)} · ${session.cameras.map((c) => c.camera_name).join(', ')}`);
  }
  replaceOptions($('session-pilot'), [['', 'Новый пилот'], ...pilots]);
  initialCameraFilters();
}
function renderSessions() {
  const active = sessions.filter(isRunning);
  const complete = sessions.filter((s) => !isRunning(s));
  const visible = completedExpanded ? active.concat(complete) : active;
  const more = $('sessions-more');
  const retainedFocus = document.activeElement?.dataset.sessionAction;
  sessionList.replaceChildren(...visible.map((session) => {
    const item = node('li');
    item.dataset.sessionId = session.session_id;
    const summary = node('div', null, 'face-summary');
    const title = node('div', null, 'face-session-heading');
    title.append(node('strong', sessionLabel(session)), node('span', sessionName[session.state], `status ${sessionTone[session.state] || ''}`));
    const camerasText = session.cameras.map((camera) => {
      const reason = reasonName[camera.reason];
      return reason && isRunning(session) ? `${camera.camera_name} (${reason})` : camera.camera_name;
    }).join(' · ');
    summary.append(title, node('p', camerasText, 'small'));
    const reason = reasonName[session.reason];
    if (isRunning(session)) {
      const remaining = session.remaining_seconds ? `Осталось ${Math.ceil(session.remaining_seconds / 60)} мин` : 'Срок завершился';
      summary.append(node('p', `${remaining} · до ${dateLabel(session.end_utc)}${reason ? ` · ${reason}` : ''}`, 'small muted'));
    } else if (session.stopped_at) {
      summary.append(node('p', `${dateLabel(session.stopped_at)}${reason ? ` · ${reason}` : ''}`, 'small muted'));
    }
    const action = isRunning(session)
      ? button('Остановить сбор', () => stopSession(session, action), 'btn danger')
      : button('Удалить сеанс', () => openSessionRemoval(session, action), 'btn ghost');
    action.dataset.sessionAction = session.session_id;
    if (stopping.has(session.session_id)) {
      action.textContent = 'Останавливаем сбор…';
      action.setAttribute('aria-disabled', 'true');
    }
    item.append(summary, action);
    return item;
  }));
  more.hidden = complete.length === 0;
  more.textContent = completedExpanded ? 'Скрыть завершённые' : `Показать завершённые (${complete.length})`;
  more.setAttribute('aria-expanded', String(completedExpanded));
  if (retainedFocus) {
    const replacement = Array.from(sessionList.querySelectorAll('button')).find((action) => action.dataset.sessionAction === retainedFocus);
    (replacement || (more.hidden ? $('sessions-refresh') : more)).focus({ preventScroll: true });
  }
  ui.message($('sessions-status'), active.length ? '' : 'Нет действующих сеансов.');
}
async function loadSessions({ quiet = false } = {}) {
  if (stopping.size || deleteBusy) {
    if (!quiet) sessionsRefreshQueued = true;
    return;
  }
  if (quiet && sessionReads.pending()) return;
  $('sessions-refresh').disabled = true;
  if (!quiet) ui.message($('sessions-status'), 'Загрузка сеансов…');
  try {
    await sessionReads.run((signal) => ui.api(`${apiRoot}/sessions`, { signal }), (data) => {
      const camera = cameraFilter.value, session = sessionFilter.value;
      sessions = data;
      replaceSessionFilters();
      renderSessions();
      if (camera !== cameraFilter.value || session !== sessionFilter.value) filtersChanged(true);
    });
  } catch (error) {
    showError($('sessions-status'), 'Сеансы не обновлены.', error);
  } finally {
    $('sessions-refresh').disabled = sessionReads.pending();
  }
}
function interruptSessionRead() {
  if (sessionReads.pending()) sessionsRefreshQueued = true;
  sessionReads.cancel();
}
function flushSessionRefresh() {
  if (!stopping.size && !deleteBusy && sessionsRefreshQueued) {
    sessionsRefreshQueued = false;
    void loadSessions();
  }
}
function updateCameraChoices() {
  const search = $('camera-search').value.trim().toLocaleLowerCase('ru');
  let visible = 0;
  for (const item of cameraList.children) {
    item.hidden = !item.textContent.toLocaleLowerCase('ru').includes(search);
    if (!item.hidden) visible++;
  }
  const count = cameraSelection.values().length;
  $('session-start').disabled = cameraBusy || !count;
  ui.message($('camera-message'), `Выбрано камер: ${count}.${cameraBusy ? ' Обновление списка…' : !cameras.length ? ' В каталоге нет камер.' : !visible ? ' По поиску ничего не найдено.' : ''}`);
}
async function loadCameras() {
  if (cameraBusy) return;
  cameraBusy = true;
  $('cameras-refresh').disabled = true;
  updateCameraChoices();
  try {
    const result = await ui.api('/api/cameras?include_hidden=true');
    const selected = new Set(cameraSelection.values());
    cameras = cameraChoices(result);
    cameraList.replaceChildren(...cameras.map(({ key, name, reason }) => {
      const { label, input } = checkbox(key, reason ? `${name} — ${reason}` : name);
      input.disabled = Boolean(reason);
      input.checked = !reason && selected.delete(key);
      return label;
    }));
    $('camera-fieldset').disabled = false;
    const previousFilter = cameraFilter.value;
    initialCameraFilters();
    if (previousFilter !== cameraFilter.value) filtersChanged(true);
    cameraBusy = false;
    updateCameraChoices();
    if (selected.size) ui.message($('session-message'), 'Некоторые выбранные камеры изменились или недоступны. Проверьте список и выберите их заново.', 'error');
  } catch (error) {
    cameraBusy = false;
    updateCameraChoices();
    showError($('camera-message'), 'Список камер не обновлён. Используйте «Обновить список камер».', error);
  } finally {
    $('cameras-refresh').disabled = false;
  }
}
async function startSession(event) {
  event.preventDefault();
  if ($('session-start').disabled) return;
  const selected = new Set(cameraSelection.values());
  const pilot = $('session-pilot').value;
  const draft = {
    cameras: cameras.filter(({ key, reason }) => !reason && selected.has(key)).map(({ source }) => source),
    role: $('session-role').value, duration_minutes: $('session-duration').valueAsNumber,
    ...(pilot && { pilot_id: pilot }),
  };
  if (!draft.cameras.length) return;
  startAttempt = createSessionAttempt(draft, startAttempt, ui.newRequestId);
  ui.setBusy(sessionForm, true);
  ui.message($('session-message'), 'Запускаем сеанс…');
  let refreshCameras = false;
  try {
    await post('/sessions', startAttempt.payload);
    startAttempt = null;
    cameraSelection.clear();
    ui.message($('session-message'), 'Сеанс начат.', 'ok');
    reportInputsChanged('catalog');
    await loadSessions();
  } catch (error) {
    refreshCameras = ['SOURCE_CHANGED', 'CAMERA_DISABLED', 'CAMERA_AI_DISABLED'].includes(error.detail?.code);
    if (refreshCameras) cameraSelection.clear();
    showError($('session-message'), 'Запуск не подтверждён.', error);
  } finally {
    ui.setBusy(sessionForm, false);
    updateCameraChoices();
  }
  if (refreshCameras) await loadCameras();
}
async function stopSession(session, action) {
  const id = session.session_id;
  if (stopping.has(id)) return;
  stopping.add(id);
  interruptSessionRead();
  action.textContent = 'Останавливаем сбор…';
  action.setAttribute('aria-disabled', 'true');
  ui.message($('sessions-status'), 'Останавливаем сбор…');
  try {
    const stopped = await post(`/sessions/${pathId(id)}/stop`);
    sessions = sessions.map((item) => item.session_id === id ? stopped : item);
    stopping.delete(id);
    renderSessions();
    ui.message($('sessions-status'), 'Сбор остановлен.', 'ok');
    reportInputsChanged();
  } catch (error) {
    const button = sessionList.querySelector(`[data-session-action="${CSS.escape(id)}"]`);
    if (button) {
      button.removeAttribute('aria-disabled');
      button.textContent = 'Остановить сбор';
    }
    showError($('sessions-status'), 'Не удалось подтвердить остановку. Обновите сеансы или повторите остановку.', error);
  } finally {
    stopping.delete(id);
    flushSessionRefresh();
  }
}
function updateSessionRemoval() {
  deleteApply.disabled = !deleteReportLoss.hidden && !deleteReportAck.checked;
}
function resetSessionRemoval() {
  deleteReportLoss.hidden = true;
  deleteReportAck.checked = false;
  deleteApply.textContent = 'Удалить сеанс';
  updateSessionRemoval();
}
function openSessionRemoval(session, opener) {
  deleting = session;
  resetSessionRemoval();
  $('session-delete-text').textContent = `${sessionLabel(session)}. Собранные образцы и их метки будут удалены. Это действие нельзя отменить.`;
  ui.message($('session-delete-status'), '');
  removalDialog.open(opener);
}
async function removeSession() {
  if (deleteBusy || !deleting || deleteApply.disabled) return;
  const { session_id: id } = deleting;
  const acknowledged = !deleteReportLoss.hidden && deleteReportAck.checked;
  const query = acknowledged ? '?acknowledge_report_loss=true' : '';
  deleteBusy = true;
  interruptSessionRead();
  ui.setBusy(deleteDialog, true);
  let needsAcknowledgement = false;
  try {
    await ui.api(`${apiRoot}/sessions/${pathId(id)}${query}`, { method: 'DELETE' });
    deleteBusy = false;
    removalDialog.close();
    sessions = sessions.filter((session) => session.session_id !== id);
    replaceSessionFilters();
    renderSessions();
    filtersChanged(true);
    $('sessions-refresh').focus();
    reportInputsChanged('catalog');
    ui.message($('sessions-status'), 'Сеанс удалён.', 'ok');
  } catch (error) {
    if (error.status === 409 && error.detail?.code === 'REPORT_DEPENDENCY') {
      needsAcknowledgement = true;
      deleteReportLoss.hidden = false;
      deleteReportAck.checked = false;
      deleteApply.textContent = 'Подтвердить удаление';
      ui.message($('session-delete-status'), 'Сеанс не удалён. Требуется повторное подтверждение.');
    } else {
      showError($('session-delete-status'), 'Удаление не подтверждено. Закройте окно и обновите сеансы, чтобы проверить результат.', error);
    }
  } finally {
    deleteBusy = false;
    ui.setBusy(deleteDialog, false);
    updateSessionRemoval();
    if (needsAcknowledgement) deleteReportAck.focus();
    flushSessionRefresh();
  }
}

function queueFilters() {
  return { camera_id: cameraFilter.value, session_id: sessionFilter.value,
    status: $('filter-status').value, candidate_id: candidateFilter.value };
}
async function loadCandidates() {
  candidateRead?.abort();
  const read = candidateRead = new AbortController();
  const { camera_id, session_id } = queueFilters();
  const blind = sessions.some((session) => session.session_id === session_id && session.role === 'EVALUATION');
  candidateFilter.disabled = true;
  $('candidate-retry').hidden = true;
  ui.message($('candidate-status'), '');
  if (blind) {
    replaceOptions(candidateFilter, [['', 'Недоступно для проверки']]);
    return;
  }
  const query = new URLSearchParams();
  if (camera_id) query.set('camera_id', camera_id);
  if (session_id) query.set('session_id', session_id);
  try {
    const { candidates } = await ui.api(`${apiRoot}/candidates?${query}`, { signal: read.signal });
    if (read.signal.aborted) return;
    const previous = candidateFilter.value;
    const occurrences = new Map();
    for (const { name } of candidates) occurrences.set(name, (occurrences.get(name) || 0) + 1);
    const choices = candidates.map(({ id, name, pilot_started_at, employee_id }) =>
      [id, occurrences.get(name) === 1 ? name : `${name} · №${employee_id} · пилот от ${dateLabel(pilot_started_at)}`]);
    replaceOptions(candidateFilter, [['', 'Все группы'], ['none', 'Без кандидата'], ...choices]);
    candidateFilter.disabled = false;
    if (previous !== candidateFilter.value) void refreshGroups();
  } catch (error) {
    if (read.signal.aborted) return;
    showError($('candidate-status'), 'Кандидаты не загружены.', error);
    $('candidate-retry').hidden = false;
  }
}
function filtersChanged(scopeChanged) {
  if (scopeChanged) {
    candidateFilter.value = '';
    void loadCandidates();
  }
  void refreshGroups();
}
function groupTitle(group) { return `${group.camera_name} · трек ${group.track_id}`; }
function groupItem(group) {
  const item = node('li');
  const heading = node('div', null, 'face-summary');
  const title = node('strong', groupTitle(group));
  title.id = `face-group-${group.id}`;
  const session = sessions.find((item) => item.session_id === group.session_id);
  const info = session ? sessionLabel(session) : roleName[group.role];
  heading.append(title, node('p', `${info} · Образцов: ${group.count}`, 'small muted'));
  if (group.role === 'REFERENCE' && group.candidate_name) heading.append(node('p', `Подсказка: ${group.candidate_name}`, 'small'));
  const action = button('Открыть группу', () => openGroup(group));
  action.dataset.groupId = group.id;
  action.setAttribute('aria-expanded', 'false');
  action.setAttribute('aria-controls', 'face-group-detail');
  action.setAttribute('aria-describedby', title.id);
  item.append(heading, action);
  return item;
}
function expandedGroup(groupId) {
  for (const action of groupList.querySelectorAll('[data-group-id]')) action.setAttribute('aria-expanded', String(action.dataset.groupId === groupId));
}
function closeGroup() {
  sampleRead?.abort();
  currentGroup = null;
  detail.hidden = true;
  samplesList.replaceChildren();
  samples = [];
  available.clear();
  imageFailed.clear();
  sampleSelection.clear();
  pendingLabel = null;
  retryingLabel = false;
  labelDialog.close();
  expandedGroup(null);
}
async function refreshGroups({ reopen, focus = false } = {}) {
  closeGroup();
  groups.clear();
  groupList.replaceChildren();
  nextCursor = null;
  $('groups-more').hidden = true;
  const loading = loadGroupPage(null);
  const read = groupRead;
  const loaded = await loading;
  if (read.signal.aborted) return;
  if (reopen && !loaded) {
    reopenOnRetry = reopen;
  } else if (reopen && !currentGroup) {
    let group = groups.get(reopen);
    if (!group) {
      try {
        const result = await ui.api(`${apiRoot}/groups?${groupQuery(queueFilters(), null, reopen)}`, { signal: read.signal });
        group = result.groups[0];
      } catch (error) {
        if (read.signal.aborted) return;
        reopenOnRetry = reopen;
        $('groups-retry').hidden = false;
        showError($('groups-status'), 'Не удалось обновить открытую группу.', error);
      }
    }
    if (read.signal.aborted) return;
    if (group && !currentGroup) {
      await openGroup(group, { focus });
      return;
    }
  }
  if (focus && document.activeElement === document.body) {
    ($('groups-retry').hidden ? $('groups-refresh') : $('groups-retry')).focus();
  }
}
async function loadGroupPage(cursor, focus = false) {
  groupRead?.abort();
  const read = groupRead = new AbortController();
  reopenOnRetry = null;
  $('groups-retry').hidden = true;
  $('groups-more').disabled = true;
  ui.message($('groups-status'), 'Загрузка групп…');
  try {
    const response = await ui.api(`${apiRoot}/groups?${groupQuery(queueFilters(), cursor)}`, { signal: read.signal });
    if (read.signal.aborted) return;
    const items = [];
    for (const group of response.groups) if (!groups.has(group.id)) {
      groups.set(group.id, group);
      items.push(groupItem(group));
    }
    groupList.append(...items);
    nextCursor = response.next_cursor;
    $('groups-more').hidden = !nextCursor;
    const empty = Object.values(queueFilters()).some(Boolean) ? 'Нет групп по этим фильтрам.' : 'Очередь пуста. Группы появятся после сбора образцов.';
    ui.message($('groups-status'), groups.size ? `Загружено групп: ${groups.size}` : empty);
    if (focus) (items[0]?.querySelector('button') || $('groups-refresh')).focus();
    return true;
  } catch (error) {
    if (read.signal.aborted) return;
    queueFailedAt = error.detail?.code === 'INVALID_CURSOR' ? null : cursor;
    $('groups-more').hidden = true;
    $('groups-retry').hidden = false;
    showError($('groups-status'), 'Очередь не загружена.', error);
    if (focus) $('groups-retry').focus();
  } finally {
    if (!read.signal.aborted) $('groups-more').disabled = false;
  }
}
async function openGroup(group, { focus = true } = {}) {
  closeGroup();
  const read = sampleRead = new AbortController();
  currentGroup = group;
  expandedGroup(group.id);
  detail.hidden = false;
  $('group-heading').textContent = groupTitle(group);
  $('group-note').textContent = group.role === 'EVALUATION'
    ? 'Проверочный сеанс: подсказки модели не показываются.'
    : 'Подсказка модели не является меткой. Выберите только те лица, к которым относится решение. Эталон можно подтвердить отдельно после сохранения метки сотрудника.';
  $('label-form').hidden = true;
  decision.value = '';
  employeeSelect.value = '';
  employeesReady = false;
  $('employee-retry').hidden = true;
  ui.message($('employee-status'), '');
  $('samples-retry').hidden = true;
  ui.message($('label-status'), '');
  ui.message($('samples-status'), 'Загрузка образцов…');
  if (focus) $('group-heading').focus();
  try {
    const response = await ui.api(`${apiRoot}/groups/${pathId(group.id)}/samples`, { signal: read.signal });
    if (read.signal.aborted) return;
    samples = response.samples;
    samplesList.append(...samples.map((sample, index) => sampleItem(sample, index + 1, read.signal)));
    $('label-form').hidden = samples.length === 0;
    ui.message($('samples-status'), samples.length ? '' : 'Доступных образцов больше нет.');
    updateDecision();
  } catch (error) {
    if (read.signal.aborted) return;
    showError($('samples-status'), 'Образцы не загружены.', error);
    $('samples-retry').hidden = false;
  }
}
function sampleItem(sample, number, signal) {
  const item = node('li', null, 'face-sample');
  item.dataset.sampleId = sample.id;
  const imageBox = node('div', null, 'face-sample-image');
  const image = node('img');
  const imageStatus = node('span', 'Загрузка изображения…', 'muted small');
  imageStatus.setAttribute('role', 'status');
  image.width = image.height = 112;
  image.alt = `Лицо, образец ${number}`;
  const { label, input } = checkbox(sample.id, `Выбрать образец ${number}`);
  const source = `${apiRoot}/samples/${pathId(sample.id)}/image`;
  image.hidden = true;
  input.disabled = true;
  const retry = button('Повторить загрузку фото', () => {
    if (retry.getAttribute('aria-disabled') === 'true') return;
    retry.setAttribute('aria-disabled', 'true');
    imageStatus.textContent = 'Загрузка изображения…';
    image.removeAttribute('src');
    image.src = source;
  });
  retry.hidden = true;
  let promote;
  if (canPromoteSample(currentGroup.role, sample)) {
    promote = button('Подтвердить эталон', () => reviewPromotion(sample, number, promote));
    promote.dataset.promoteSample = sample.id;
    promote.setAttribute('aria-label', `Подтвердить эталон: образец ${number}`);
    promote.hidden = true;
    promote.disabled = Boolean(promotion?.retryable);
  }
  image.addEventListener('load', () => {
    if (signal.aborted) return;
    imageFailed.delete(sample.id);
    image.hidden = false;
    imageStatus.hidden = true;
    if (!sample.promoted) {
      available.add(sample.id);
      input.disabled = false;
    }
    if (promote) promote.hidden = false;
    if (document.activeElement === retry) (input.disabled ? $('group-heading') : input).focus();
    retry.hidden = true;
    retry.removeAttribute('aria-disabled');
    updateSelection();
  });
  image.addEventListener('error', () => {
    if (signal.aborted) return;
    imageFailed.add(sample.id);
    available.delete(sample.id);
    image.hidden = true;
    imageStatus.hidden = false;
    imageStatus.textContent = 'Фото недоступно: срок хранения мог истечь.';
    input.checked = false;
    retry.hidden = false;
    retry.removeAttribute('aria-disabled');
    if (document.activeElement === input || document.activeElement === promote) retry.focus();
    input.disabled = true;
    if (promote) promote.hidden = true;
    updateSelection();
  });
  const facts = node('dl', null, 'small');
  const fact = (name, value) => facts.append(node('dt', name), node('dd', value));
  fact('Размер', `${sample.native_width} × ${sample.native_height} px`);
  fact('Время', dateLabel(sample.captured_at));
  fact('Резкость', qualityFormat.format(sample.sharpness));
  fact('Детектор', qualityFormat.format(sample.det_score));
  const saved = sample.decision === 'EMPLOYEE'
    ? `${sample.labeled_employee_name || 'Сотрудник'} · №${sample.labeled_employee_id}`
    : sample.decision === 'SKIPPED' ? 'Пропущено' : decisionName[sample.decision];
  fact('Метка', saved);
  if (currentGroup.role === 'REFERENCE' && sample.candidate_name) fact('Подсказка', sample.candidate_name);
  imageBox.append(image, imageStatus);
  item.append(imageBox, retry, label, facts);
  if (sample.promoted) item.append(node('p', 'Эталон добавлен. Метка защищена от изменения.', 'small muted'));
  if (promote) item.append(promote);
  image.src = source;
  return item;
}
function updateSelection() {
  const count = sampleSelection.values().length;
  const selectedMessage = `Выбрано: ${count}`;
  if ($('label-count').textContent !== selectedMessage) $('label-count').textContent = selectedMessage;
  $('select-all').disabled = !available.size || count === available.size;
  $('select-clear').disabled = !count;
  $('label-save').disabled = !count || !decision.value || (decision.value === 'EMPLOYEE' && !activeEmployees.has(employeeSelect.value));
  if (imageFailed.size && imageFailed.size === samples.length) {
    ui.message($('samples-status'), 'Ни одно фото не доступно для разметки. Повторите загрузку фото или обновите очередь.', 'error');
  } else if ($('samples-status').dataset.tone === 'error') {
    ui.message($('samples-status'), '');
  }
}
async function loadEmployees() {
  if (employeeBusy) return;
  employeeBusy = true;
  $('employee-retry').hidden = true;
  ui.message($('employee-status'), 'Загрузка сотрудников…');
  try {
    const { employees } = await ui.api(`${apiRoot}/employees`);
    activeEmployees = new Map(employees.map((person) => [person.id, person]));
    employeesReady = true;
    const names = new Map();
    for (const person of employees) names.set(person.name, (names.get(person.name) || 0) + 1);
    replaceOptions(employeeSelect, [['', 'Выберите сотрудника'], ...employees.map((person) => [person.id,
      names.get(person.name) > 1 ? `${person.name} · №${person.id}` : person.name])]);
    ui.message($('employee-status'), employees.length ? '' : 'Нет активных сотрудников.');
  } catch (error) {
    showError($('employee-status'), 'Сотрудники не загружены.', error);
    $('employee-retry').hidden = false;
  } finally {
    employeeBusy = false;
    updateDecision(false);
  }
}
function updateDecision(fetchEmployees = true) {
  const pickEmployee = decision.value === 'EMPLOYEE';
  $('employee-field').hidden = !pickEmployee;
  employeeSelect.disabled = !pickEmployee || !employeesReady;
  if (!pickEmployee) employeeSelect.value = '';
  else if (!employeesReady && fetchEmployees) void loadEmployees();
  updateSelection();
}
function reviewLabel(event) {
  event.preventDefault();
  const payload = createLabelAttempt({ groupId: currentGroup?.id, samples, available, selected: sampleSelection.values(),
    decision: decision.value, employeeId: employeeSelect.value, activeEmployees }, ui.newRequestId);
  if (!payload) return;
  pendingLabel = payload;
  retryingLabel = false;
  confirmApply.textContent = 'Подтвердить';
  const chosen = payload.decision === 'EMPLOYEE' ? `Сотрудник: ${employeeSelect.selectedOptions[0].textContent}`
    : decisionName[payload.decision];
  const changes = labelChangeCount(samples, payload);
  $('label-confirm-text').textContent = `Решение: ${chosen}. Выбрано образцов: ${payload.samples.length}. Будет изменено: ${changes}. Сохраняются только метки.`;
  ui.message($('label-confirm-status'), '');
  labelDialog.open();
}
async function applyLabel() {
  if (saveBusy || !pendingLabel) return;
  const payload = pendingLabel;
  saveBusy = true;
  ui.setBusy(confirm, true);
  ui.message($('label-confirm-status'), 'Сохраняем метку…');
  let reload, feedback;
  try {
    const { changed } = await post('/labels', payload);
    if (changed) reportInputsChanged();
    reload = true;
    feedback = [changed ? `Сохранено. Изменено образцов: ${changed}.` : 'У всех выбранных образцов уже была эта метка.', 'ok'];
  } catch (error) {
    if (error.status === 409 || error.status === 404 || error.status === 410) {
      reload = true;
      if (error.detail?.code === 'EMPLOYEE_UNAVAILABLE') {
        activeEmployees.clear();
        employeesReady = false;
        employeeSelect.value = '';
      }
      feedback = [`Метки не изменены. ${errorMessage(error)} Проверьте обновлённую группу и выберите образцы заново.`, 'error'];
    } else {
      retryingLabel = true;
      confirmApply.textContent = 'Повторить сохранение';
      showError($('label-confirm-status'), 'Сохранение не подтверждено. Повторите тот же запрос.', error);
    }
  } finally {
    saveBusy = false;
    ui.setBusy(confirm, false);
  }
  if (reload) {
    pendingLabel = null;
    retryingLabel = false;
    labelDialog.close();
    ui.toast(feedback[0], { tone: feedback[1] });
    await refreshGroups({ reopen: payload.group_id, focus: true });
    if (currentGroup?.id === payload.group_id) ui.message($('label-status'), ...feedback);
  }
}

function syncPromotionActions() {
  promoteResume.hidden = !promotion?.retryable;
  for (const action of samplesList.querySelectorAll('[data-promote-sample]')) action.disabled = Boolean(promotion?.retryable);
}

function reviewPromotion(sample, number, opener) {
  if (promotion?.retryable) return;
  promotion = { sample, number, groupId: currentGroup.id };
  $('promote-employee-link').hidden = true;
  ui.message($('promote-feedback'), '');
  promoteDialog.open(opener);
  void loadPromotionEmployee(promotion);
}

async function loadPromotionEmployee(review) {
  const read = review.read = new AbortController();
  promoteApply.disabled = true;
  promoteApply.textContent = 'Добавить эталон';
  $('promote-confirm-text').textContent = `Образец ${review.number}. Для добавления используется уже сохранённая метка.`;
  ui.message($('promote-confirm-status'), 'Проверяем карточку сотрудника…');
  try {
    const employee = await ui.api(`/api/employees/${pathId(review.sample.labeled_employee_id)}`, { signal: read.signal });
    if (read.signal.aborted || promotion !== review || !promoteConfirm.open) return;
    if (!employee.active) {
      await finishPromotion(review, 'Сотрудник больше не участвует в распознавании. Эталон не добавлен.', 'error');
      return;
    }
    review.employee = employee;
    $('promote-confirm-text').textContent = `Образец ${review.number} · ${employee.name}. Добавить это фото для будущего распознавания? Метка уже сохранена.`;
    ui.message($('promote-confirm-status'), '');
    promoteApply.disabled = false;
  } catch (error) {
    if (read.signal.aborted || promotion !== review || !promoteConfirm.open) return;
    if (error.status === 404) {
      await finishPromotion(review, 'Сотрудник больше недоступен. Эталон не добавлен.', 'error');
    } else {
      showError($('promote-confirm-status'), 'Карточка сотрудника не загружена.', error);
      promoteApply.textContent = 'Повторить загрузку';
      promoteApply.disabled = false;
    }
  }
}

async function finishPromotion(review, text, tone, { reload = true, link = false } = {}) {
  promotion = null;
  syncPromotionActions();
  promoteDialog.close();
  ui.message($('promote-feedback'), text, tone);
  if (link) {
    const employeeLink = $('promote-employee-link');
    employeeLink.href = `/employees/${pathId(review.sample.labeled_employee_id)}#camera-references`;
    employeeLink.hidden = false;
  }
  if (reload) await refreshGroups({ reopen: review.groupId, focus: true });
}

async function applyPromotion() {
  const review = promotion;
  if (!review || promoteBusy) return;
  if (!review.employee) return loadPromotionEmployee(review);
  review.attempt ||= createPromotionAttempt(review.sample, review.employee, ui.newRequestId());
  promoteBusy = true;
  ui.setBusy(promoteConfirm, true);
  ui.message($('promote-confirm-status'), review.retryable ? 'Повторяем тот же запрос…' : 'Добавляем эталон…');
  let outcome;
  try {
    outcome = await submitCameraMutation(ui.api, review.attempt);
    if (outcome.retry) {
      review.retryable = true;
      const text = outcome.result || review.committed
        ? 'Эталон сохранён, но обновление распознавания не подтверждено. Повторите тот же запрос.'
        : `Добавление не подтверждено. Повторите тот же запрос. ${errorMessage(outcome.error)}`;
      ui.message($('promote-confirm-status'), text, 'error');
      ui.message($('promote-feedback'), text, 'error');
      promoteApply.textContent = 'Повторить запрос';
      syncPromotionActions();
      if (outcome.result && !review.committed) {
        review.committed = true;
        reportInputsChanged();
        await refreshGroups({ reopen: review.groupId });
      }
    }
  } finally {
    promoteBusy = false;
    ui.setBusy(promoteConfirm, false);
  }
  if (outcome.retry) return;
  if (outcome.error) {
    const error = outcome.error;
    const reload = [404, 409, 410].includes(error.status);
    const link = error.detail?.code === 'CAMERA_REFERENCE_LIMIT';
    await finishPromotion(review, `Эталон не добавлен этим запросом; разметка не менялась. ${errorMessage(error)}`, 'error', { reload, link });
  } else {
    if (!review.committed) reportInputsChanged();
    await finishPromotion(review, 'Эталон добавлен. Обычные фотографии и сохранённые часы не изменены.', 'ok');
  }
}

$('sessions-refresh').addEventListener('click', () => loadSessions());
$('sessions-more').addEventListener('click', () => { completedExpanded = !completedExpanded; renderSessions(); });
$('cameras-refresh').addEventListener('click', loadCameras);
$('camera-search').addEventListener('input', updateCameraChoices);
$('camera-search').addEventListener('keydown', (event) => { if (event.key === 'Enter') event.preventDefault(); });
cameraList.addEventListener('change', updateCameraChoices);
sessionForm.addEventListener('submit', startSession);
deleteApply.addEventListener('click', removeSession);
deleteReportAck.addEventListener('change', updateSessionRemoval);
deleteDialog.addEventListener('close', () => {
  if (deleteDialog.open) return;
  deleting = null;
  resetSessionRemoval();
});
$('filters').addEventListener('submit', (event) => event.preventDefault());
$('filters').addEventListener('change', (event) => filtersChanged(event.target === cameraFilter || event.target === sessionFilter));
$('candidate-retry').addEventListener('click', loadCandidates);
$('groups-refresh').addEventListener('click', () => { void loadCandidates(); void refreshGroups(); });
$('groups-more').addEventListener('click', () => loadGroupPage(nextCursor, true));
$('groups-retry').addEventListener('click', () => queueFailedAt && !reopenOnRetry
  ? loadGroupPage(queueFailedAt, true) : refreshGroups({ reopen: reopenOnRetry, focus: true }));
$('samples-retry').addEventListener('click', () => openGroup(currentGroup));
$('group-close').addEventListener('click', () => {
  const opener = groupList.querySelector(`[data-group-id="${CSS.escape(currentGroup.id)}"]`);
  closeGroup();
  (opener || $('groups-refresh')).focus();
});
$('select-all').addEventListener('click', () => {
  for (const input of samplesList.querySelectorAll('input[data-select-item]')) input.checked = available.has(input.value);
  updateSelection();
});
$('select-clear').addEventListener('click', () => { sampleSelection.clear(); updateSelection(); });
samplesList.addEventListener('change', updateSelection);
decision.addEventListener('change', () => updateDecision());
employeeSelect.addEventListener('change', updateSelection);
$('employee-retry').addEventListener('click', loadEmployees);
$('label-form').addEventListener('submit', reviewLabel);
confirmApply.addEventListener('click', applyLabel);
promoteApply.addEventListener('click', applyPromotion);
promoteResume.addEventListener('click', () => promoteDialog.open(promoteResume));
promoteConfirm.addEventListener('close', () => {
  if (promoteConfirm.open) return;
  if (promotion?.retryable) promoteResume.focus();
  else {
    promotion?.read?.abort();
    promotion = null;
  }
});
confirm.addEventListener('close', () => {
  if (pendingLabel && retryingLabel) {
    const groupId = pendingLabel.group_id;
    pendingLabel = null;
    retryingLabel = false;
    ui.toast('Проверьте метки: предыдущий запрос мог выполниться.', { tone: 'error' });
    void refreshGroups({ reopen: groupId, focus: true });
  } else {
    pendingLabel = null;
  }
});
detail.addEventListener('keydown', (event) => {
  const shortcut = labelShortcut(event, confirm.open || deleteDialog.open || promoteConfirm.open);
  if (!shortcut || $('label-form').hidden) return;
  event.preventDefault();
  decision.value = shortcut;
  updateDecision();
});

void loadSessions();
void loadCameras();
filtersChanged(true);
setInterval(() => {
  if (!document.hidden && sessions.some(isRunning)
      && !document.activeElement?.closest('#face-session-list, #face-sessions-refresh, #face-session-form, #face-filters')
      && !confirm.open && !deleteDialog.open && !promoteConfirm.open) void loadSessions({ quiet: true });
}, 15000);
