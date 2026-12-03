// Camera overview: live stream, stable status polling and explicit operator controls.
const cameraId = window.CAMERA_ID;
const $ = id => document.getElementById(id);
const boxesEl = $('boxes');
const controls = $('camera-controls');
let refreshSequence = 0, camera = null, workplaces = [], profileDirty = false, profileRevision = null, controlsBusy = false;

function normalizeCameraHash() {
  const legacy = {'#camera-live': 'overview', '#camera-recording': 'recording'};
  const name = legacy[location.hash];
  if (name) history.replaceState(history.state, '', `#${name}`);
}
normalizeCameraHash();
window.addEventListener('hashchange', normalizeCameraHash);
const stream = $('stream'), overlay = $('video-overlay');
const streamUrl = stream.dataset.streamUrl;
const editButton = $('camera-edit');
let detectionRequest, boxesExpiry;
const cameraTabs = window.OperatorUI.tabs($('camera-tabs'), {onChange: syncLive});

function clearBoxes() {
  detectionRequest?.abort();
  clearTimeout(boxesExpiry);
  boxesEl.replaceChildren();
}
function stopLive() {
  if (stream.hasAttribute('src')) stream.removeAttribute('src');
  stream.hidden = true;
  clearBoxes();
}
function syncLive(name = cameraTabs.current()) {
  if (name !== 'overview' || document.hidden || !camera?.enabled || camera.status !== 'ONLINE') {
    stopLive();
    if (camera) overlay.textContent = camera.enabled ? 'Живое видео недоступно' : 'Камера отключена';
    overlay.hidden = false;
    return;
  }
  if (!stream.hasAttribute('src')) {
    stream.src = streamUrl;
    stream.hidden = false;
    overlay.hidden = true;
  }
}

function renderControls() {
  if (!camera?.profile || controlsBusy) return;
  const profile = camera.profile;
  $('camera-enabled').checked = camera.enabled;
  $('camera-enabled').disabled = false;
  $('camera-reconnect').disabled = !camera.enabled;
  controls.querySelectorAll('[name="camera-stream"]').forEach(input => {
    input.checked = input.value === camera.stream_type; input.disabled = false;
  });
  if (!profileDirty) {
    const choices = workplaces.filter(place => place.active || place.id === profile.workplace_id);
    const options = [new Option('Без рабочего места', '')];
    for (const place of choices) options.push(new Option(`${place.name}${place.active ? '' : ' (архив)'}`, String(place.id)));
    if (profile.workplace_id && !choices.some(place => place.id === profile.workplace_id)) {
      options.push(new Option(`${profile.workplace_name || 'Рабочее место'}${profile.workplace_active === false ? ' (архив)' : ''}`, String(profile.workplace_id)));
    }
    $('camera-workplace').replaceChildren(...options);
    $('camera-workplace').value = profile.workplace_id ?? '';
    $('camera-ai-enabled').checked = profile.ai_enabled;
    $('camera-time-tracking').checked = profile.time_tracking;
    $('camera-ai-fps').value = profile.ai_fps ?? '';
    profileRevision = profile.revision;
  }
  $('camera-workplace').disabled = false;
  $('camera-ai-enabled').disabled = false;
  $('camera-time-tracking').disabled = false;
  $('camera-ai-fps').disabled = false;
  $('camera-profile-save').disabled = false;
}
function showCamera(cam) {
  if (camera && camera.attendance.source_revision !== cam.attendance.source_revision) stopLive();
  else if (camera?.profile.ai_enabled && !cam.profile.ai_enabled) clearBoxes();
  camera = cam;
  document.title = cam.name;
  $('camera-title').textContent = cam.name;
  $('camera-connection').textContent = `${cam.nvr_host} · канал ${cam.channel} · ${cam.stream_type === 'sub' ? 'дополнительный' : 'основной'} поток`;
  editButton.disabled = false;
  const status = cam.status || 'OFFLINE', badge = $('status-badge');
  const labels = { ONLINE: 'Онлайн', OFFLINE: 'Офлайн', CONNECTING: 'Подключение', RECONNECTING: 'Переподключение', ERROR: 'Ошибка' };
  const statusLabel = cam.enabled ? labels[status] || 'Неизвестно' : 'Камера отключена';
  badge.textContent = statusLabel;
  badge.className = `status ${cam.enabled && Object.hasOwn(labels, status) ? status.toLowerCase() : 'offline'}`;
  const format = value => value == null ? '—' : Number(value).toLocaleString('ru-RU', {maximumFractionDigits: 2});
  $('st-people').textContent = format(cam.ai?.people_count);
  $('st-ai-fps').textContent = `${format(cam.ai?.processed_fps_10s)} / ${format(cam.ai?.target_fps)}`;
  $('st-fps').textContent = format(cam.current_fps);
  $('st-res').textContent = cam.resolution || '—';
  $('st-codec').textContent = cam.codec ? cam.codec.toUpperCase() : '—';
  $('st-reconnects').textContent = cam.reconnect_count ?? '—';
  $('st-lastframe').textContent = cam.seconds_since_last_frame != null ? `${cam.seconds_since_last_frame} сек назад` : '—';
  $('camera-stream-error').hidden = !cam.error;
  $('st-error').textContent = cam.error || '';
  syncLive();
  renderControls();
  window.dispatchEvent(new CustomEvent('camera-state', {detail: cam}));
}
async function refresh() {
  const ticket = ++refreshSequence;
  try {
    const cam = await window.OperatorUI.api(`/api/cameras/${cameraId}`);
    if (ticket !== refreshSequence) return;
    window.OperatorUI.message($('camera-detail-error'), '');
    showCamera(cam);
  } catch (error) {
    if (ticket !== refreshSequence) return;
    const text = camera ? 'Не удалось обновить данные камеры. Показаны последние данные.'
      : error.status === 404 ? 'Камера не найдена.' : 'Не удалось загрузить камеру.';
    window.OperatorUI.message($('camera-detail-error'), text, 'error');
    if (!camera) {
      $('camera-connection').textContent = '';
      overlay.textContent = 'Живое видео недоступно';
    }
  }
}
async function loadWorkplaces() {
  try { workplaces = await window.OperatorUI.api('/api/workplaces'); renderControls(); }
  catch (e) { window.OperatorUI.message($('camera-controls-message'), `Рабочие места не загружены. ${e.message}`, 'error'); }
}
async function controlAction(path, method, payload, success) {
  if (controlsBusy) return;
  controlsBusy = true; ++refreshSequence;
  window.OperatorUI.setBusy(controls, true);
  window.OperatorUI.message($('camera-controls-message'), 'Сохранение…');
  try {
    const result = await window.OperatorUI.api(path, {
      method, ...(payload === undefined ? {} : {headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload)}),
    });
    ++refreshSequence;
    if (result.profile) showCamera(result);
    window.OperatorUI.message($('camera-controls-message'), success, 'ok');
    return result;
  } catch (e) {
    window.OperatorUI.message($('camera-controls-message'), e.message, 'error');
    return null;
  } finally {
    controlsBusy = false; window.OperatorUI.setBusy(controls, false); renderControls();
  }
}
$('camera-enabled').addEventListener('change', async () => {
  const result = await controlAction(`/api/cameras/${cameraId}`, 'PUT', {enabled: $('camera-enabled').checked}, 'Состояние камеры сохранено.');
  if (result) refresh();
});
$('camera-reconnect').addEventListener('click', async () => {
  if (await controlAction(`/api/cameras/${cameraId}/reconnect`, 'POST', undefined, 'Переподключение запрошено.')) refresh();
});
controls.querySelectorAll('[name="camera-stream"]').forEach(input => input.addEventListener('change', async () => {
  if (!input.checked || input.value === camera?.stream_type) return;
  if (await controlAction(`/api/cameras/${cameraId}`, 'PUT', {stream_type: input.value}, 'Поток изменён.')) {
    window.dispatchEvent(new CustomEvent('cameras-changed'));
    syncLive();
  }
}));
$('camera-profile-form').addEventListener('input', () => { profileDirty = true; });
$('camera-time-tracking').addEventListener('change', () => { if ($('camera-time-tracking').checked) $('camera-ai-enabled').checked = true; });
$('camera-ai-enabled').addEventListener('change', () => { if (!$('camera-ai-enabled').checked) $('camera-time-tracking').checked = false; });
$('camera-profile-form').addEventListener('submit', async event => {
  event.preventDefault();
  if (!camera || controlsBusy || !$('camera-profile-form').reportValidity()) return;
  const payload = {
    expected_revision: profileRevision,
    workplace_id: $('camera-workplace').value ? Number($('camera-workplace').value) : null,
    ai_enabled: $('camera-ai-enabled').checked,
    time_tracking: $('camera-time-tracking').checked,
    ai_fps: $('camera-ai-fps').value === '' ? null : Number($('camera-ai-fps').value),
  };
  const result = await controlAction(`/api/cameras/${cameraId}/profile`, 'PUT', payload, 'Настройки камеры сохранены.');
  if (result) { profileDirty = false; renderControls(); }
});

async function refreshBoxes() {
  if (document.hidden || cameraTabs.current() !== 'overview' || !stream.hasAttribute('src') || !camera?.profile.ai_enabled) return;
  if (detectionRequest) return;
  const controller = new AbortController();
  detectionRequest = controller;
  try {
    const data = await window.CameraOverlay.fetchDetections(cameraId, controller.signal);
    if (controller.signal.aborted) return;
    boxesEl.replaceChildren();
    clearTimeout(boxesExpiry);
    if (window.CameraOverlay.isFresh(data) && data.source_revision === camera.attendance.source_revision) {
      window.CameraOverlay.render(boxesEl, data.tracks, { image: stream, links: true });
      boxesExpiry = setTimeout(() => boxesEl.replaceChildren(), window.CameraOverlay.remainingMs(data));
    }
  } catch (_) { if (!controller.signal.aborted) clearBoxes(); }
  finally { detectionRequest = null; }
}
stream.addEventListener('error', () => {
  if (!stream.hasAttribute('src')) return;
  stopLive();
  overlay.textContent = 'Живое видео недоступно';
  overlay.hidden = false;
});
editButton.addEventListener('click', () => window.CameraSetup.openEdit(cameraId, editButton));
window.addEventListener('cameras-changed', () => { refresh(); loadWorkplaces(); });
refresh(); loadWorkplaces();
setInterval(() => { if (!document.hidden) refresh(); }, 2000);
setInterval(refreshBoxes, 500);
function alignBoxes() {
  const rect = window.CameraOverlay.fitRect(stream.clientWidth, stream.clientHeight, stream.naturalWidth, stream.naturalHeight, getComputedStyle(stream).objectFit);
  if (rect) Object.assign(boxesEl.style, { inset: 'auto', left: `${stream.offsetLeft + rect.left}px`, top: `${stream.offsetTop + rect.top}px`, width: `${rect.width}px`, height: `${rect.height}px` });
}
new ResizeObserver(alignBoxes).observe(stream);
stream.addEventListener('load', alignBoxes);
document.addEventListener('visibilitychange', () => { syncLive(); if (!document.hidden) refresh(); });
window.addEventListener('pagehide', stopLive);
window.addEventListener('pageshow', () => syncLive());
