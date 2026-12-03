// Read-only evidence of one camera visit: facts, saved images and events.
(() => {
  'use strict';
  const $ = (id) => document.getElementById(id);
  const UI = window.OperatorUI;
  const root = $('visit-detail');
  if (!root) return;
  const endpoint = `/api/global-persons/visits/${encodeURIComponent(root.dataset.visitId)}`;
  const labels = {
    PROVISIONAL: 'Предварительное', ACTIVE: 'Активное', CLOSED: 'Завершено',
    UNKNOWN: 'Неизвестный человек', FACE_CONFIRMED: 'Подтверждено лицом', CONFLICT: 'Конфликт личности',
    AVAILABLE: 'Сохранено', MISSING: 'Изображение не было сохранено',
    EXPIRED: 'Срок хранения истёк. Данные наблюдения сохранены.',
    PURGED: 'Изображение удалено по сроку хранения. Данные наблюдения сохранены.',
    FIRST_SEEN: 'Первое наблюдение', IDENTIFIED: 'Личность подтверждена лицом',
    IDENTITY_CONFLICT: 'Конфликт личности', LOST: 'Трек потерян', RECOVERED: 'Трек восстановлен',
    LINKED: 'Сохранённая связь наблюдений', TRACK_LOST: 'Трек потерян',
    STREAM_CHANGED: 'Поток изменился', SOURCE_CHANGED: 'Источник изменился', SHUTDOWN: 'Обработка остановлена',
  };
  let visit = null;
  let faceDigest = null;
  let expiryTimer = null;
  let version = 0;
  const urls = new Map();
  let loading = false;
  const imageKinds = ['photo', 'face'];
  const expiryAt = () => Date.parse(visit.image_expires_at);

  function time(value) { return value ? value.replace('T', ' ').replace(/(?:\.\d+)?Z$/, ' UTC') : '—'; }
  function duration(value) {
    const seconds = Math.floor(Math.max(0, value));
    return `${Math.floor(seconds / 60)} мин ${seconds % 60} с`;
  }
  function facts(target, values) {
    target.replaceChildren();
    for (const [name, value] of values) {
      const term = document.createElement('dt'); term.textContent = name;
      const description = document.createElement('dd');
      if (value instanceof Node) description.append(value);
      else description.textContent = value ?? '—';
      target.append(term, description);
    }
  }
  function link(href, text) {
    const element = document.createElement('a'); element.href = href; element.textContent = text; return element;
  }
  function controls() {
    $('visit-refresh').disabled = loading;
    root.setAttribute('aria-busy', String(loading));
  }
  function renderVisit() {
    $('visit-state').textContent = labels[visit.status] || visit.status;
    $('visit-state').className = 'status ' + (visit.status === 'ACTIVE' ? 'online' : visit.status === 'PROVISIONAL' ? 'connecting' : 'offline');
    const identity = visit.employee_id
      ? link(`/employees/${visit.employee_id}`, visit.employee_name || `Сотрудник #${visit.employee_id}`)
      : labels[visit.identity_state] || visit.identity_state;
    facts($('visit-facts'), [
      ['Личность', identity],
      ['Камера', link(`/cameras/${visit.camera_id}`, visit.camera_name || `Камера №${visit.camera_id}`)],
      ['Первое наблюдение', time(visit.started_at)], ['Последнее наблюдение', time(visit.last_seen_at)],
      ['Длительность', duration(visit.duration_seconds)], ['Завершено', time(visit.ended_at)],
      ['Причина завершения', labels[visit.end_reason] || visit.end_reason || '—'],
    ]);
    facts($('visit-technical-facts'), [
      ['ID наблюдения', visit.id],
      ['Поколение трекера / трек', `${visit.tracking_generation} / ${visit.track_id}`],
      ['Версия источника / поток', `${visit.source_revision} / ${visit.stream_id}`],
    ]);
    const quality = visit.face_quality || {};
    facts($('visit-image-facts'), [
      ['Изображения доступны до', time(visit.image_expires_at)], ['Удалены по сроку', time(visit.images_purged_at)],
      ['SHA256 показанного лица', faceDigest || 'Подходящее лицо не загружено'],
      ['Исходный размер лица', quality.min_size != null ? `${quality.min_size} px` : '—'],
      ['Оценка детектора / резкость', `${quality.det_score ?? '—'} / ${quality.blur ?? '—'}`],
      ['Связь лица с человеком', quality.unambiguous === true ? 'Однозначная' : 'Не подтверждена'],
    ]);
  }
  function clearImage(kind) {
    const image = $(`visit-${kind}`); image.hidden = true; image.removeAttribute('src');
    if (urls.has(kind)) { URL.revokeObjectURL(urls.get(kind)); urls.delete(kind); }
  }
  async function loadImage(kind, ticket) {
    clearImage(kind);
    const state = visit[`${kind}_status`];
    const status = $(`visit-${kind}-status`);
    UI.message(status, labels[state] || state);
    if (state !== 'AVAILABLE') return;
    const expired = () => expiryAt() <= Date.now();
    const current = () => ticket === version && !expired();
    if (expired()) { UI.message(status, labels.EXPIRED); return; }
    try {
      const response = await fetch(`${endpoint}/${kind}`, { cache: 'no-store' });
      if (!current()) return;
      if (response.status === 404 || response.status === 410) {
        UI.message(status, response.status === 410 ? labels.EXPIRED : labels.MISSING);
        return;
      }
      if (!response.ok) throw new Error('Не удалось загрузить изображение. Обновите наблюдение.');
      const digest = response.headers.get('ETag')?.replace(/^"|"$/g, '');
      if (digest !== visit[`${kind}_sha256`]) {
        throw new Error('Изображение изменилось после загрузки данных. Обновите наблюдение и проверьте новый снимок.');
      }
      const blob = await response.blob();
      if (!current()) return;
      const url = URL.createObjectURL(blob); urls.set(kind, url);
      const image = $(`visit-${kind}`); image.src = url;
      await image.decode();
      if (!current()) return;
      image.hidden = false;
      if (kind === 'face') faceDigest = digest;
      UI.message(status, 'Хранится до ' + time(visit.image_expires_at));
    } catch (error) {
      if (!current()) return;
      clearImage(kind);
      if (kind === 'face') faceDigest = null;
      UI.message(status, error.message, 'error');
    }
  }
  async function loadEvents(ticket) {
    UI.message($('visit-events-status'), 'Загружаем события…');
    try {
      const events = await UI.api(`${endpoint}/events?limit=1000`);
      if (ticket !== version) return;
      $('visit-events').replaceChildren();
      for (const event of events) {
        const row = document.createElement('li');
        const payload = event.payload || {};
        const stamp = document.createElement('time');
        stamp.dateTime = event.occurred_at; stamp.textContent = time(event.occurred_at);
        const description = document.createElement('span');
        description.textContent = [labels[event.type] || event.type, labels[payload.reason] || payload.reason,
          payload.employee_id ? `Сотрудник №${payload.employee_id}` : ''].filter(Boolean).join(' · ');
        row.append(stamp, description);
        $('visit-events').append(row);
      }
      UI.message($('visit-events-status'), events.length ? (events.length === 1000 ? 'Показаны последние 1000 событий.' : '') : 'Событий пока нет.');
    } catch {
      if (ticket === version) UI.message($('visit-events-status'), 'Не удалось загрузить события. Нажмите «Обновить», чтобы повторить.', 'error');
    }
  }
  function scheduleExpiry() {
    clearTimeout(expiryTimer);
    if (!imageKinds.some(kind => visit[`${kind}_status`] === 'AVAILABLE')) return;
    const remaining = expiryAt() - Date.now();
    if (remaining > 0) {
      expiryTimer = setTimeout(scheduleExpiry, Math.min(remaining, 2147483647));
      return;
    }
    faceDigest = null;
    for (const kind of imageKinds) if (visit[`${kind}_status`] === 'AVAILABLE') {
      clearImage(kind); UI.message($(`visit-${kind}-status`), labels.EXPIRED);
    }
    renderVisit();
  }

  async function loadVisit() {
    if (loading) return;
    const ticket = ++version;
    loading = true; controls();
    UI.message($('visit-status'), 'Загружаем наблюдение…');
    try {
      const result = await UI.api(endpoint, { cache: 'no-store' });
      if (ticket !== version) return;
      visit = result;
      faceDigest = null;
      renderVisit();
      $('visit-loading').hidden = true;
      $('visit-content').hidden = false;
      scheduleExpiry();
      await Promise.all([...imageKinds.map(kind => loadImage(kind, ticket)), loadEvents(ticket)]);
      if (ticket !== version) return;
      renderVisit();
      UI.message($('visit-status'), '');
    } catch (error) {
      if (ticket === version) UI.message($('visit-status'), error.status === 404
        ? 'Наблюдение не найдено. Вернитесь к журналу.' : 'Не удалось загрузить наблюдение. Нажмите «Обновить», чтобы повторить.', 'error');
    } finally {
      if (ticket === version) {
        loading = false;
        $('visit-loading').hidden = true;
        controls();
      }
    }
  }
  $('visit-refresh').addEventListener('click', loadVisit);
  document.addEventListener('visibilitychange', () => { if (!document.hidden && visit) scheduleExpiry(); });
  window.addEventListener('pagehide', (event) => {
    if (!event.persisted) {
      clearTimeout(expiryTimer);
      for (const url of urls.values()) URL.revokeObjectURL(url);
    }
  });
  loadVisit();
})();
