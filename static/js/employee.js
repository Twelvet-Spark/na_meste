import {
  applyCameraRemovalReceipt, createCameraRemovalAttempt, submitCameraMutation, updateCameraPublication,
} from './camera_reference_state.mjs';

// Atomic employee profile. Shared helpers own drafts; history stays independent.
const employeeId = window.EMPLOYEE_ID;
const $ = (id) => document.getElementById(id);
const UI = window.OperatorUI;
const api = UI.api;
const { shiftDay, duration, clock, shortDate } = window.WorkTime;
const form = $('emp-form');
let current = null;
let busy = false;
let placesReady = false;
let loadSequence = 0;
let cameraRemoval, cameraPublication;
const cameraGrid = $('camera-references-grid');
const cameraConfirm = $('camera-remove-confirm');
const cameraApply = $('camera-remove-apply');
const cameraResume = $('camera-remove-resume');
const publicationRetry = $('camera-publication-retry');
const publicationStatus = $('camera-publication-status');
const cameraDialog = UI.dialog(cameraConfirm, null, { isBusy: () => busy });
const photos = new EmployeeForm.PhotoDraft({
  input: $('file-input'), grid: $('faces-grid'), count: $('faces-count'),
  drop: $('photo-drop'), status: $('photo-status'),
});
const picker = new EmployeeForm.WorkplacePicker({
  fields: $('workplace-fields'), trigger: $('btn-workplace'),
  dialog: $('workplace-dialog'), form: $('workplace-form'), error: $('workplace-error'),
  onChange: ({ created } = {}) => {
    if (created) {
      placesReady = true; picker.fields.disabled = false;
      UI.message($('places-status'), 'Новое рабочее место выбрано. Сохраните данные, чтобы назначить его сотруднику.');
    }
  },
});
const revisionConflict = UI.conflict($('revision-conflict'), $('reload-conflict'), () => loadEmployee(true));
photos.setBusy(true);

function status(message, error = null, photo = false) {
  UI.message($(photo ? 'photo-status' : 'employee-status'), message, error ? 'error' : '');
  revisionConflict.show(error);
}
function setBusy(value) {
  busy = value;
  UI.setBusy($('profile-editor'), value);
  photos.setBusy(value || !current);
  syncCameraRemovalActions();
  if (!value) {
    $('metadata-fields').disabled = !current;
    $('photo-fields').disabled = !current;
    picker.fields.disabled = !placesReady;
  }
}
function updateSummary() {
  document.title = current.name; $('emp-title').textContent = current.name;
  const activity = $('employee-activity');
  activity.className = `status ${current.active ? 'online' : 'offline'}`;
  activity.textContent = current.active ? 'Активен' : 'Неактивен';
  const thumb = $('employee-photo');
  if (current.thumbnail_url) {
    const image = document.createElement('img'); image.alt = '';
    image.addEventListener('error', () => { if (image.isConnected) thumb.textContent = 'Нет фото'; }, { once: true });
    image.src = current.thumbnail_url; thumb.replaceChildren(image);
  } else thumb.textContent = 'Нет фото';
  $('employee-identity').hidden = false;
  $('employee-remediation').textContent = [
    current.needs_name_completion ? 'Уточните имя и фамилию.' : '',
    !current.face_runtime_available ? 'Распознавание недоступно.' : '',
    current.needs_photo_remediation ? `Пригодных фото: ${current.usable_faces_count} из ${current.faces_count}.` : '',
  ].filter(Boolean).join(' ');
  renderCameraReferences();
}
async function loadPlaces() {
  try {
    await picker.load(null, current.workplaces);
    placesReady = true; UI.message($('places-status'), ''); $('places-retry').hidden = true;
  } catch (error) {
    placesReady = false;
    UI.message($('places-status'), 'Рабочие места не загружены. При сохранении их назначения не изменятся: ' + error.message, 'error');
    $('places-retry').hidden = false;
  }
}
async function loadEmployee(preserveDraft = false) {
  if (busy) return false;
  const sequence = ++loadSequence;
  setBusy(true);
  if (!current) $('profile-loading').hidden = false;
  try {
    const employee = await api(`/api/employees/${employeeId}?faces=true`);
    if (sequence !== loadSequence) return false;
    const workplaces = employee.workplaces.map((place) => place.id);
    const draftWorkplaces = picker.selected;
    const previousWorkplaces = current?.workplaces || [];
    const changedWorkplaces = draftWorkplaces.length !== previousWorkplaces.length
      || previousWorkplaces.some(({ id }) => !draftWorkplaces.includes(id));
    const selected = preserveDraft && changedWorkplaces ? draftWorkplaces : workplaces;
    for (const name of ['first_name', 'last_name', 'external_id']) {
      const field = form.elements[name];
      if (!preserveDraft || field.value === (current[name] || '')) field.value = employee[name] || '';
    }
    const active = form.elements.active;
    if (!preserveDraft || active.checked === current.active) active.checked = employee.active;
    current = employee;
    photos.setAccepted(employee.faces, preserveDraft);
    // Keep existing archived tags visible even when the workplace request fails.
    picker.existing = new Set(employee.workplaces.map((place) => place.id));
    picker.places = Array.from(new Map([...picker.places, ...employee.workplaces].map((place) => [place.id, place])).values());
    picker.render(selected);
    await loadPlaces();
    if (sequence !== loadSequence) return false;
    updateSummary(); revisionConflict.clear(); $('profile-load-error').hidden = true;
    if (preserveDraft) {
      status('Текущая версия загружена. Ваш черновик сохранён. Проверьте данные и повторите сохранение.');
      status('Новые файлы и ваши удаления сохранены в черновике. Проверьте итоговый набор перед повторным сохранением.', null, true);
    } else status('');
    return true;
  } catch (error) {
    $('profile-load-error').hidden = false;
    $('profile-load-message').textContent = 'Не удалось загрузить карточку: ' + error.message + (current ? ' Черновик оставлен без изменений.' : '');
    status('Не удалось загрузить карточку.', error);
    return false;
  } finally { $('profile-loading').hidden = true; setBusy(false); }
}
form.addEventListener('submit', async (event) => {
  event.preventDefault(); if (busy || !current) return;
  const first = form.elements.first_name.value.trim(), last = form.elements.last_name.value.trim();
  if ((!first || !last) && !(current.needs_name_completion && !first && !last)) {
    status('Укажите непустые имя и фамилию вместе.', new Error()); return;
  }
  const payload = {
    expected_revision: current.revision, external_id: form.elements.external_id.value.trim() || null,
    active: form.elements.active.checked,
  };
  if (placesReady) payload.workplace_ids = picker.selected;
  if (first && last) Object.assign(payload, { first_name: first, last_name: last });
  setBusy(true); status('Сохраняем данные…');
  try {
    current = await api(`/api/employees/${employeeId}`, { method: 'PUT',
      headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) });
    // A metadata save must not discard a separately staged photo edit.
    photos.setAccepted(current.faces, true);
    picker.existing = new Set(current.workplaces.map((place) => place.id));
    picker.render(picker.selected);
    updateSummary(); status('Данные сохранены.'); revisionConflict.clear();
  } catch (error) { status(error.message + ' Черновик оставлен без изменений.', error); }
  finally { setBusy(false); }
});
$('save-photos').addEventListener('click', async () => {
  if (busy || !current) return;
  if (photos.total < 1 || photos.total > 15) {
    status('В итоговом наборе должно быть 1–15 фотографий.', new Error(), true); return;
  }
  const body = new FormData();
  body.append('metadata', JSON.stringify({ expected_revision: current.revision, keep_face_ids: [...photos.kept] }));
  photos.files.forEach((file) => body.append('files', file));
  setBusy(true); status('Проверяем весь набор фотографий…', null, true);
  try {
    current = await api(`/api/employees/${employeeId}/faces`, { method: 'PUT', body });
    photos.setAccepted(current.faces);
    updateSummary(); status('Фотографии сохранены одним набором.', null, true); revisionConflict.clear();
  } catch (error) {
    photos.setErrors(error.detail);
    status(error.message + ' Прежние фотографии и черновик не изменены.', error, true);
  } finally { setBusy(false); }
});
$('cancel-photos').addEventListener('click', () => {
  if (!current || busy) return;
  photos.reset(); status('Изменения фотографий отменены.', null, true); $('file-input').focus();
});
$('profile-retry').addEventListener('click', () => loadEmployee(Boolean(current)));
$('places-retry').addEventListener('click', async () => {
  if (busy || !current) return;
  setBusy(true);
  try { await loadPlaces(); }
  finally { setBusy(false); }
});

function syncCameraRemovalActions() {
  cameraResume.hidden = !cameraRemoval?.retryable;
  publicationRetry.hidden = !cameraPublication;
  const blockRemoval = busy || Boolean(cameraRemoval?.retryable) || !$('revision-conflict').hidden;
  for (const action of cameraGrid.querySelectorAll('[data-camera-remove]')) action.disabled = blockRemoval;
}

function renderCameraReferences() {
  const { camera_faces: faces, camera_faces_count: count, camera_faces_limit: limit } = current;
  const section = $('camera-references');
  const followLink = section.hidden && location.hash === '#camera-references';
  section.hidden = false;
  $('camera-references-count').textContent = count ? `Эталонов: ${count} из ${limit}` : `Эталонов с камер пока нет. Лимит: ${limit}.`;
  cameraGrid.replaceChildren(...faces.map((face) => {
    const figure = document.createElement('figure');
    figure.className = 'face-cell';
    figure.dataset.cameraFaceId = face.id;
    const caption = document.createElement('figcaption');
    caption.textContent = `Эталон №${face.id}`;
    const image = document.createElement('img');
    image.alt = `Фото: ${caption.textContent}`;
    image.loading = 'lazy';
    const missing = document.createElement('p');
    missing.className = 'muted small';
    missing.textContent = 'Миниатюра недоступна';
    missing.hidden = true;
    image.addEventListener('error', () => { image.hidden = true; missing.hidden = false; }, { once: true });
    image.src = face.thumbnail_url;
    const actions = document.createElement('div');
    actions.className = 'photo-actions';
    const remove = document.createElement('button');
    remove.type = 'button';
    remove.className = 'btn ghost';
    remove.textContent = 'Удалить эталон';
    remove.dataset.cameraRemove = face.id;
    remove.setAttribute('aria-label', `Удалить эталон №${face.id}`);
    remove.addEventListener('click', () => reviewCameraRemoval(face, remove));
    actions.append(remove);
    figure.append(image, missing, caption, actions);
    return figure;
  }));
  syncCameraRemovalActions();
  if (followLink) section.scrollIntoView();
}

function reviewCameraRemoval(face, opener) {
  if (busy || cameraRemoval?.retryable || !$('revision-conflict').hidden) return;
  cameraRemoval = { face, employee: current };
  $('camera-remove-text').textContent = `Эталон №${face.id} сотрудника ${current.name} перестанет использоваться при распознавании. Обычные фотографии останутся.`;
  cameraApply.textContent = 'Удалить эталон';
  UI.message($('camera-remove-status'), '');
  UI.message($('camera-references-status'), '');
  cameraDialog.open(opener);
}

async function applyCameraRemoval() {
  const review = cameraRemoval;
  if (busy || !review) return;
  review.attempt ||= createCameraRemovalAttempt(review.employee, review.face, UI.newRequestId());
  setBusy(true);
  UI.setBusy(cameraConfirm, true);
  UI.message($('camera-remove-status'), review.retryable ? 'Повторяем тот же запрос…' : 'Удаляем эталон…');
  let outcome;
  try {
    outcome = await submitCameraMutation(api, review.attempt);
    if (outcome.retry && !outcome.result) {
      review.retryable = true;
      const text = 'Удаление не подтверждено. Повторите тот же запрос. ' + (outcome.error.detail?.message || outcome.error.message);
      UI.message($('camera-remove-status'), text, 'error');
      UI.message($('camera-references-status'), text, 'error');
      cameraApply.textContent = 'Повторить запрос';
    }
  } finally {
    setBusy(false);
    UI.setBusy(cameraConfirm, false);
  }
  if (outcome.retry && !outcome.result) return;
  cameraRemoval = null;
  syncCameraRemovalActions();
  cameraDialog.close();
  if (outcome.error) {
    const { error } = outcome;
    UI.message($('camera-references-status'), `Эталон не удалён этим запросом. ${error.detail?.message || error.message}`, 'error');
    if (error.status === 409) {
      revisionConflict.show(error);
      syncCameraRemovalActions();
      $('reload-conflict').focus();
    }
    return;
  }
  const { result } = outcome;
  current = applyCameraRemovalReceipt(current, result);
  renderCameraReferences();
  updatePublicationStatus(review.attempt, result);
  UI.message($('camera-references-status'), 'Эталон удалён. Обычные фотографии не изменены.', 'ok');
  if (document.activeElement === document.body) $('camera-references-title').focus();
}

function updatePublicationStatus(attempt, result) {
  const wasPending = Boolean(cameraPublication);
  cameraPublication = updateCameraPublication(cameraPublication, attempt, result);
  UI.message(publicationStatus, cameraPublication
    ? 'Изменения сохранены, но обновление распознавания не подтверждено. Его можно повторить отдельно.'
    : wasPending ? 'Распознавание обновлено.' : '', cameraPublication ? 'error' : '');
  syncCameraRemovalActions();
}

async function retryCameraPublication() {
  if (busy || !cameraPublication) return;
  const { attempt } = cameraPublication;
  setBusy(true);
  UI.message(publicationStatus, 'Обновляем распознавание…');
  try {
    const { result, error } = await submitCameraMutation(api, attempt);
    if (result) updatePublicationStatus(attempt, result);
    else UI.message(publicationStatus, 'Обновление распознавания не подтверждено. ' + (error.detail?.message || error.message), 'error');
  } finally {
    setBusy(false);
  }
  if (!cameraPublication && document.activeElement === document.body) $('camera-references-title').focus();
}

cameraApply.addEventListener('click', applyCameraRemoval);
cameraResume.addEventListener('click', () => { if (!busy) cameraDialog.open(cameraResume); });
publicationRetry.addEventListener('click', retryCameraPublication);
cameraConfirm.addEventListener('close', () => {
  if (cameraConfirm.open) return;
  if (cameraRemoval?.retryable) cameraResume.focus();
  else cameraRemoval = null;
});

// Calendar dates come from the server; the local offset belongs to the workplace.
async function loadHistory() {
  const region = $('work-region'), errorPanel = $('work-error');
  $('work').setAttribute('aria-busy', 'true');
  $('work-loading').hidden = false;
  UI.message(errorPanel, '');
  try {
    const asOf = (await api('/api/attendance/calendar')).as_of;
    const today = asOf.slice(0, 10), from = shiftDay(today, -29);
    const params = new URLSearchParams({ employee_id: employeeId, from_date: from, to_date: today });
    const report = await api(`/api/attendance/report?${params}&group=day`);
    const rows = new Map(report.rows.map((item) => [item.date, item]));
    const target = $('work-table').tBodies[0];
    const days = document.createDocumentFragment();
    for (let date = today; date >= from; date = shiftDay(date, -1)) {
      const item = rows.get(date);
      const observation = item ? `${clock(item.first_seen_at)}–${clock(item.last_seen_at)}${date === today ? ' · день идёт' : ''}` : '—';
      const tr = days.appendChild(document.createElement('tr'));
      const heading = tr.appendChild(document.createElement('th'));
      heading.scope = 'row'; heading.textContent = shortDate(date);
      tr.appendChild(document.createElement('td')).textContent = duration(item?.worked_ms ?? 0);
      tr.appendChild(document.createElement('td')).textContent = observation;
    }
    target.replaceChildren(days);
    $('work-total').textContent = duration(report.totals[0]?.worked_ms ?? 0);
    $('work-period').textContent = `${shortDate(from)} — ${shortDate(today)} · UTC${asOf.slice(-6)}`;
    $('employee-report').href = `/presence?${params}#report`;
    $('work-empty').hidden = rows.size > 0;
    region.hidden = rows.size === 0;
  } catch (error) {
    UI.message(errorPanel, error.connection ? 'Часы недоступны.' : `Не удалось загрузить часы: ${error.message}`, 'error');
    const retry = document.createElement('button');
    retry.type = 'button'; retry.className = 'btn'; retry.textContent = 'Повторить';
    retry.onclick = () => loadHistory();
    errorPanel.append(' ', retry);
  } finally {
    $('work-loading').hidden = true;
    $('work').setAttribute('aria-busy', 'false');
  }
}
// Keep the employee scope even if the work-time read fails.
$('employee-report').href = `/presence?employee_id=${employeeId}#report`;
loadEmployee();
// Employee forms are never replaced by polling; only explicit conflict reloads rebase drafts.
loadHistory();
