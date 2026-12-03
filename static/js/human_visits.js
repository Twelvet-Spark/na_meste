// Camera-local journal. Explicit refresh never replaces a filter draft.
(() => {
  'use strict';
  const $ = (id) => document.getElementById(id);
  const UI = window.OperatorUI;
  const form = $('visits-filters');
  const results = $('panel-visits'), grid = $('visits-grid'), moreButton = $('visits-more');
  const listFormatter = new Intl.DateTimeFormat('ru-RU', { dateStyle: 'short', timeStyle: 'medium', timeZone: 'UTC' });
  const labels = { PROVISIONAL: 'Предварительное', ACTIVE: 'Активное', CLOSED: 'Завершено',
    UNKNOWN: 'Неизвестный человек', FACE_CONFIRMED: 'Подтверждено лицом', CONFLICT: 'Конфликт личности',
  };
  let sequence = 0;
  let loading = false;
  let cursor = null;
  let filters = new URLSearchParams({ limit: '50' });
  const shown = new Set();
  const media = new Map(), queued = new Set();
  const maxMediaRequests = 4;
  const expired = 'Срок хранения истёк', missing = 'Снимок не сохранён';
  let inFlight = 0, generation = 0, observer = null, deadlineTimer = null, listRequest = null;

  function releaseImage(entry) {
    if (entry.url) URL.revokeObjectURL(entry.url);
    entry.url = null;
    entry.frame.replaceChildren();
  }

  function expireImage(entry) {
    queued.delete(entry);
    observer?.unobserve(entry.cell);
    entry.controller?.abort();
    entry.state = 'expired';
    releaseImage(entry);
    entry.caption.textContent = expired;
  }

  function checkDeadlines() {
    clearTimeout(deadlineTimer);
    deadlineTimer = null;
    const now = Date.now();
    let next = Infinity;
    for (const entry of media.values()) {
      if (entry.state === 'expired') continue;
      if (entry.deadline <= now) expireImage(entry);
      else next = Math.min(next, entry.deadline);
    }
    if (next !== Infinity) deadlineTimer = setTimeout(checkDeadlines, Math.min(next - now, 2147483647));
  }

  function disposeRows() {
    ++generation;
    observer?.disconnect();
    observer = null;
    clearTimeout(deadlineTimer);
    deadlineTimer = null;
    queued.clear();
    for (const entry of media.values()) {
      entry.controller?.abort();
      releaseImage(entry);
    }
    media.clear();
  }

  function requestButton(entry, message) {
    entry.caption.textContent = message;
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'btn visit-thumbnail-retry';
    button.textContent = message ? 'Повторить загрузку' : 'Загрузить снимок';
    button.addEventListener('click', () => {
      if (entry.generation !== generation || !['idle', 'failed'].includes(entry.state)) return;
      queued.add(entry);
      pumpMedia();
    });
    entry.caption.append(button);
  }

  async function fetchMedia(entry) {
    const controller = new AbortController();
    entry.controller = controller;
    entry.state = 'loading';
    entry.caption.textContent = `${entry.label} · загрузка…`;
    ++inFlight;
    const current = () => entry.generation === generation && !controller.signal.aborted;
    try {
      const response = await fetch(`/api/global-persons/visits/${encodeURIComponent(entry.id)}/${entry.kind}`,
        { cache: 'no-store', signal: controller.signal });
      if (!current()) return;
      if (entry.deadline <= Date.now() || response.status === 410) { expireImage(entry); return; }
      if (response.status === 404) {
        entry.state = 'missing';
        entry.caption.textContent = missing;
        observer?.unobserve(entry.cell);
        return;
      }
      if (!response.ok) throw new Error('THUMBNAIL_REQUEST_FAILED');
      const blob = await response.blob();
      if (!current()) return;
      if (entry.deadline <= Date.now()) { expireImage(entry); return; }
      if (blob.type !== 'image/jpeg') throw new Error('THUMBNAIL_FORMAT_INVALID');
      const image = document.createElement('img');
      image.alt = `${entry.label} в наблюдении ${entry.id.slice(0, 8)}`;
      const url = URL.createObjectURL(blob);
      entry.url = url;
      entry.state = 'shown';
      entry.caption.textContent = entry.label;
      observer?.unobserve(entry.cell);
      image.addEventListener('error', () => {
        if (!current() || entry.url !== url) return;
        releaseImage(entry);
        entry.state = 'failed';
        requestButton(entry, 'Не удалось загрузить снимок. ');
      });
      image.src = url;
      entry.frame.replaceChildren(image);
    } catch {
      if (!current()) return;
      if (entry.deadline <= Date.now()) expireImage(entry);
      else {
        entry.state = 'failed';
        requestButton(entry, 'Не удалось загрузить снимок. ');
      }
    } finally {
      entry.controller = null;
      --inFlight;
      pumpMedia();
    }
  }

  function pumpMedia() {
    for (const entry of queued) {
      if (inFlight >= maxMediaRequests) break;
      queued.delete(entry);
      if (entry.generation !== generation || !['idle', 'failed'].includes(entry.state)) continue;
      if (entry.deadline <= Date.now()) expireImage(entry);
      else void fetchMedia(entry);
    }
  }

  function thumbnail(visit) {
    const node = document.createElement('div');
    node.className = 'visit-thumbnail';
    const frame = document.createElement('div'), caption = document.createElement('div');
    frame.className = 'visit-thumbnail-frame';
    caption.className = 'visit-thumbnail-status muted';
    node.append(frame, caption);
    const kind = visit.photo_status === 'AVAILABLE' ? 'photo' : visit.face_status === 'AVAILABLE' ? 'face' : null;
    const stamp = Date.parse(visit.image_expires_at);
    const entry = { id: visit.id, kind, label: kind === 'face' ? 'Лицо' : 'Снимок человека',
      deadline: Number.isFinite(stamp) ? stamp : Infinity, generation, state: 'idle',
      cell: node, frame, caption, url: null, controller: null };
    media.set(node, entry);
    if (entry.deadline <= Date.now() || [visit.photo_status, visit.face_status].every(
      status => status === 'EXPIRED' || status === 'PURGED')) expireImage(entry);
    else if (!kind) { entry.state = 'missing'; caption.textContent = missing; }
    else if (typeof IntersectionObserver !== 'function') requestButton(entry, '');
    else {
      caption.textContent = `${entry.label} · ожидает загрузки`;
      if (!observer) {
        const observedGeneration = generation;
        observer = new IntersectionObserver(changes => {
          if (observedGeneration !== generation) return;
          for (const { target, isIntersecting } of changes) {
            const item = media.get(target);
            if (item?.state !== 'idle') continue;
            if (isIntersecting) queued.add(item);
            else queued.delete(item);
          }
          pumpMedia();
        });
      }
      observer.observe(node);
    }
    return node;
  }

  function element(tag, text, className) {
    const node = document.createElement(tag);
    node.textContent = text;
    if (className) node.className = className;
    return node;
  }
  function render(items) {
    let firstLink;
    for (const visit of items) {
      if (shown.has(visit.id)) continue;
      shown.add(visit.id);
      const card = element('article', '', 'card visit-card');
      const main = element('div', '', 'visit-card-info');
      const heading = document.createElement('h3');
      const identity = visit.employee_name || (visit.employee_id ? `Сотрудник №${visit.employee_id}` : labels[visit.identity_state]);
      const link = element('a', identity || 'Наблюдение');
      link.href = `/global/visits/${encodeURIComponent(visit.id)}`;
      firstLink ??= link;
      heading.append(link);
      const stamp = element('time', visit.last_seen_at ? `${listFormatter.format(new Date(visit.last_seen_at))} UTC` : 'Время неизвестно', 'muted');
      if (visit.last_seen_at) stamp.dateTime = visit.last_seen_at;
      const state = visit.status === 'ACTIVE' ? 'online' : visit.status === 'PROVISIONAL' ? 'connecting' : 'offline';
      main.append(heading, element('p', visit.camera_name || `Камера №${visit.camera_id}`), stamp,
        element('span', labels[visit.status] || visit.status, `status ${state}`));
      card.append(main, thumbnail(visit));
      grid.append(card);
    }
    checkDeadlines();
    return firstLink;
  }
  async function load(more = false) {
    if (loading || (more && !cursor)) return;
    const ticket = ++sequence;
    const params = new URLSearchParams(filters);
    if (more) params.set('cursor', cursor);
    const controller = new AbortController();
    listRequest = controller;
    loading = true;
    const advanceFocus = more && document.activeElement === moreButton;
    UI.setBusy(results, true);
    $('visits-empty').hidden = true;
    $('visits-loading').hidden = shown.size > 0;
    UI.message($('visits-status'), 'Загружаем наблюдения…');
    try {
      const page = await UI.api(`/api/global-persons/visits?${params}`, { signal: controller.signal });
      if (ticket !== sequence) return;
      if (!more) { disposeRows(); shown.clear(); grid.replaceChildren(); }
      const added = render(page.items);
      cursor = page.next_cursor;
      $('visits-empty').hidden = shown.size > 0;
      moreButton.hidden = !cursor;
      if (advanceFocus && added) added.focus();
      $('visits-count').textContent = `Показано: ${shown.size}`;
      UI.message($('visits-status'), '');
    } catch (error) {
      if (ticket !== sequence) return;
      UI.message($('visits-status'), more ? 'Не удалось показать больше наблюдений. Повторите запрос.' :
        'Не удалось загрузить наблюдения. Нажмите «Обновить», чтобы повторить.', 'error');
    } finally {
      if (ticket === sequence) {
        loading = false; listRequest = null; $('visits-loading').hidden = true;
        UI.setBusy(results, false);
      }
    }
  }
  function cancelList() {
    ++sequence;
    listRequest?.abort();
    listRequest = null;
    loading = false;
    disposeRows();
  }
  function dateRangeError(text = '') {
    for (const name of ['from', 'to']) {
      if (text) form.elements[name].setAttribute('aria-invalid', 'true');
      else form.elements[name].removeAttribute('aria-invalid');
    }
    UI.message($('visits-range-error'), text, 'error');
  }
  function applyFilters() {
    const { from, to, unknown_only: unknown } = form.elements;
    if (from.value && to.value && Date.parse(`${from.value}Z`) > Date.parse(`${to.value}Z`)) {
      dateRangeError('Начало периода должно быть не позже конца.');
      return;
    }
    dateRangeError();
    filters = new URLSearchParams({ limit: '50' });
    for (const name of ['group_id', 'camera_id', 'employee_id']) {
      if (name === 'employee_id' && unknown.checked) continue;
      if (form.elements[name].value) filters.set(name, form.elements[name].value);
    }
    for (const name of ['from', 'to']) {
      if (form.elements[name].value) filters.set(name, `${form.elements[name].value}Z`);
    }
    if (unknown.checked) filters.set('unknown_only', 'true');
    cancelList();
    shown.clear();
    grid.replaceChildren();
    $('visits-count').textContent = '';
    cursor = null;
    $('visits-more').hidden = true;
    load();
  }
  form.addEventListener('submit', (event) => { event.preventDefault(); applyFilters(); });
  function syncUnknown() { form.elements.employee_id.disabled = form.elements.unknown_only.checked; }
  form.addEventListener('change', syncUnknown);
  // The native reset applies defaults after the event dispatch, not during it.
  form.addEventListener('reset', () => { setTimeout(() => { syncUnknown(); applyFilters(); }, 0); });
  $('visits-refresh').addEventListener('click', () => load());
  $('visits-more').addEventListener('click', () => load(true));
  document.addEventListener('visibilitychange', () => { if (!document.hidden) checkDeadlines(); });
  window.addEventListener('pagehide', cancelList);
  window.addEventListener('pageshow', (event) => { if (event.persisted) load(); });

  const catalogs = [
    ['/api/camera-groups', 'visits-group', 'группы'],
    ['/api/cameras?include_hidden=true', 'visits-camera', 'камеры'],
    ['/api/employees', 'visits-employee', 'сотрудники'],
  ];
  let failedCatalogs = catalogs;
  async function loadChoices() {
    $('visits-retry-filters').hidden = true;
    const results = await Promise.allSettled(failedCatalogs.map(async ([path, target]) => {
      const rows = await UI.api(path);
      for (const row of rows) {
        const option = document.createElement('option');
        option.value = row.id;
        const tags = target === 'visits-camera' ? [row.enabled === false && 'выключена', row.profile?.hidden && 'скрыта'].filter(Boolean) : [];
        option.textContent = (row.name || `№${row.id}`) + (tags.length ? ` (${tags.join(', ')})` : '');
        $(target).append(option);
      }
    }));
    failedCatalogs = failedCatalogs.filter((_, index) => results[index].status === 'rejected');
    UI.message($('visits-filter-status'), failedCatalogs.length ?
      `Не загружены варианты фильтра: ${failedCatalogs.map(([, , name]) => name).join(', ')}.` : '', 'error');
    $('visits-retry-filters').hidden = !failedCatalogs.length;
  }
  $('visits-retry-filters').addEventListener('click', loadChoices);
  loadChoices();
  load();
})();
