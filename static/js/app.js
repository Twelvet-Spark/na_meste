// Camera catalog: live images, AI telemetry and explicit operator actions.
(() => {
  'use strict';
  const ui = window.OperatorUI;
  const $ = id => document.getElementById(id);
  const roots = { ai: $('camera-ai-groups'), live: $('camera-live-grid'), manage: $('camera-manage-groups') };
  const filters = $('camera-filters'), search = $('camera-search'), groupFilter = $('camera-group');
  const liveGroupFilter = $('camera-live-group-filter'), liveGroupSummary = $('camera-live-group-summary');
  const liveGroupList = $('camera-live-group-list'), liveGroups = new Set();
  const visibility = $('camera-visibility'), layout = $('camera-layout');
  const bulk = $('camera-bulk'), bulkForm = $('camera-bulk-form'), bulkAction = $('camera-bulk-action');
  const result = $('camera-bulk-result'), failures = $('camera-bulk-failures');
  const groupList = $('camera-group-list'), groupForm = $('camera-group-form');
  const groupMessage = $('camera-group-message'), groupStatus = $('camera-group-list-status');
  const selected = new Map(), previews = new Set(), displayed = new Map();
  const collapsed = { ai: new Set(), manage: new Set() };
  const fpsFormat = new Intl.NumberFormat('ru-RU', { maximumFractionDigits: 2 });
  const streamStatus = { ONLINE: ['Онлайн', 'online'], OFFLINE: ['Офлайн', 'offline'],
    CONNECTING: ['Подключение', 'connecting'], RECONNECTING: ['Переподключение', 'reconnecting'],
    ERROR: ['Ошибка потока', 'error'] };
  const aiStatus = { DISABLED: ['Камера отключена', 'offline'], OFF: ['AI выключен', 'offline'],
    UNAVAILABLE: ['AI: нет данных', 'offline'], WAITING: ['Ожидание кадров AI', 'connecting'],
    PROCESSING: ['AI работает', 'ai'], DEGRADED: ['AI: снижена частота', 'connecting'], ERROR: ['Ошибка AI', 'error'] };
  const batchSize = 200, previewLimit = 4;
  let cameras = [], groups = [], mode, page = 0, pageSize = 0, pageCount = 0, renderKey;
  let orderedCameras = [], selectionAnchor = null;
  let ready = false, loading = false, filterRevision = 0, groupRevision = 0, catalogRequest, searchDelay;
  let bulkBusy = false, selecting = false, groupBusy = false, groupSubmitting = false, editGroup = null;
  let previewRequests = 0, groupsLoaded = false, workplacesLoaded = false, workplacesLoading = false;
  let groupsById = new Map(), liveVisited = false;

  const groupDialog = ui.dialog($('camera-group-dialog'), null, { isBusy: () => groupSubmitting });
  const write = (url, method, data) => ui.api(url, {
    method, ...(data === undefined ? {} : { headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(data) }),
  });
  const groupKey = camera => String(camera.profile.group_id ?? 'none');
  const activeStatus = camera => camera.enabled
    ? streamStatus[camera.status] || ['Нет данных о потоке', 'offline'] : ['Отключена', 'offline'];
  const measured = value => value == null ? '—' : fpsFormat.format(value);
  const address = camera => `${camera.nvr_host} · канал ${camera.channel}`;
  const setText = (el, text) => { if (el.textContent !== text) el.textContent = text; };
  const cameraErrorText = detail => ({
    'Camera not found': 'Камера не найдена',
    'Camera profile unavailable': 'Профиль камеры недоступен',
    'Database unavailable; camera settings were not saved': 'База данных недоступна; настройки не сохранены',
  }[detail] ?? detail);
  function node(tag, className = '', text = '') {
    const el = document.createElement(tag);
    if (className) el.className = className;
    if (text) el.textContent = text;
    return el;
  }
  function button(text, modifier = '') {
    const el = node('button', `btn${modifier ? ` ${modifier}` : ''}`, text);
    el.type = 'button';
    return el;
  }
  function setStatus(el, [text, tone]) {
    setText(el, text);
    el.className = `status ${tone}`;
  }
  function options(select, items) {
    // Keep the same option nodes on polling, especially while a native menu is open.
    const signature = JSON.stringify(items);
    if (select.dataset.options === signature) return;
    const current = select.value;
    select.replaceChildren(...items.map(([id, name]) => new Option(name, id)));
    select.value = items.some(([id]) => String(id) === current) ? current : '';
    select.dataset.options = signature;
  }
  function catalogUrl() {
    const params = new URLSearchParams();
    if (search.value.trim()) params.set('q', search.value.trim());
    const group = mode === 'live' ? liveGroups.size === 1 && liveGroups.values().next().value : groupFilter.value;
    if (group) params.set('group_id', group);
    if (mode === 'ai') params.set('ai', 'true');
    if (mode !== 'live') {
      if (visibility.value === 'all') params.set('include_hidden', 'true');
      if (visibility.value === 'hidden') params.set('hidden', 'true');
    }
    return `/api/cameras?${params}`;
  }
  function cameraLink(camera) {
    const link = node('a', 'cam-name', camera.name);
    link.href = `/cameras/${camera.id}`;
    return link;
  }
  function metric(list, label) {
    const value = node('dd', '', '—');
    const field = node('div');
    field.append(node('dt', '', label), value);
    list.append(field);
    return value;
  }
  function cameraTile(camera) {
    const ai = mode === 'ai';
    const el = node('article', 'card camera-tile'), link = cameraLink(camera);
    const preview = node('div', 'camera-preview'), image = node('img'), placeholder = node('span');
    const head = node('div', 'camera-tile-head'), status = node('span', 'status');
    const boxes = ai ? node('div', 'boxes-overlay') : null;
    const stats = ai ? node('dl', 'camera-ai-metrics') : null;
    const evidence = stats && [metric(stats, 'Факт, к/с'), metric(stats, 'Цель, к/с'), metric(stats, 'Людей')];
    const scope = ai ? node('p', 'camera-tile-scope muted small') : null;
    image.alt = ''; // The adjacent link names this camera; the image adds no text alternative.
    image.hidden = true;
    preview.append(image, placeholder);
    if (boxes) { boxes.setAttribute('aria-hidden', 'true'); preview.append(boxes); }
    head.append(link, status);
    el.append(preview, head);
    if (stats) el.append(stats, scope);
    const tile = { el, image, placeholder, boxes, camera, lastRequest: 0, imageUrl: null, controller: null };
    previews.add(tile);
    return { el, update(cam) {
      const previous = tile.camera;
      if (cam.attendance.source_revision !== previous.attendance.source_revision) clearPreview(tile);
      tile.camera = cam;
      setText(link, cam.name);
      if (ai) {
        setStatus(status, aiStatus[cam.ai?.status] || aiStatus.UNAVAILABLE);
        [cam.ai?.processed_fps_10s, cam.ai?.target_fps, cam.ai?.people_count]
          .forEach((value, index) => setText(evidence[index], measured(value)));
        setText(scope, [cam.profile.time_tracking ? 'Учёт времени' : '', cam.profile.hidden ? 'Скрыта из просмотра' : ''].filter(Boolean).join(' · '));
      } else setStatus(status, activeStatus(cam));
      if (!previewEnabled(tile)) clearPreview(tile);
      if (image.hidden && !tile.controller) setText(placeholder, previewLabel(cam));
    } };
  }

  function managementRow(camera) {
    const el = node('tr'), link = cameraLink(camera), box = node('input');
    box.type = 'checkbox'; box.value = String(camera.id); box.dataset.selectItem = '';
    const source = node('div', 'muted'), status = node('span', 'status');
    const workplace = node('td', 'camera-workplace'), badges = node('td', 'camera-profile-badges');
    const ai = node('span', 'status'), tracking = node('span', 'status ai', 'Учёт времени');
    const hidden = node('span', 'status offline', 'Скрыта');
    badges.append(ai, tracking, hidden);
    const actions = node('div', 'camera-row-actions');
    const edit = button('Изменить', 'ghost'), reconnect = button('Переподключить', 'ghost'), remove = button('Удалить', 'danger');
    actions.append(edit, reconnect, remove);
    for (const content of [box, [link, source], status, badges, workplace, actions]) {
      if (content.tagName === 'TD') { el.append(content); continue; }
      const cell = node('td');
      cell.append(...(Array.isArray(content) ? content : [content]));
      el.append(cell);
    }
    let current = camera, busy = false;
    edit.addEventListener('click', () => window.CameraSetup.openEdit(camera.id, edit));
    async function mutate(path, method, success) {
      if (busy || bulkBusy) return;
      busy = true;
      ui.setBusy(actions, true);
      try {
        await write(path, method);
        if (method === 'DELETE') {
          selected.delete(camera.id);
          search.focus({ preventScroll: true });
        }
        ui.toast(success, { tone: 'success' });
        await loadCameras({ replace: true });
        loadGroups();
      } catch (error) { ui.toast(cameraErrorText(error.message), { tone: 'error' }); }
      finally {
        busy = false;
        ui.setBusy(actions, false);
        reconnect.disabled = !current.enabled;
      }
    }
    reconnect.addEventListener('click', () => mutate(`/api/cameras/${camera.id}/reconnect`, 'POST', 'Переподключение запрошено.'));
    remove.addEventListener('click', () => {
      if (busy || bulkBusy || !window.confirm(`Удалить камеру «${current.name}»? Камеру с историей можно только отключить.`)) return;
      mutate(`/api/cameras/${camera.id}`, 'DELETE', 'Камера удалена.');
    });
    return { el, box, update(cam) {
      current = cam;
      box.setAttribute('aria-label', `Выбрать ${cam.name}`);
      setText(link, cam.name); setText(source, address(cam)); setStatus(status, activeStatus(cam));
      setStatus(ai, cam.profile.ai_enabled ? ['AI включён', 'ai'] : ['AI выключен', 'offline']);
      tracking.hidden = !cam.profile.time_tracking; hidden.hidden = !cam.profile.hidden;
      setText(workplace, cam.profile.workplace_name
        ? `${cam.profile.workplace_name}${cam.profile.workplace_active ? '' : ' (архив)'}` : '—');
      reconnect.disabled = busy || !cam.enabled;
    } };
  }
  function managementTable(name) {
    const wrap = node('div', 'table-wrap camera-table');
    wrap.tabIndex = 0; wrap.setAttribute('role', 'region'); wrap.setAttribute('aria-label', `Список камер: ${name}`);
    const table = node('table', 'table'), thead = table.createTHead(), header = thead.insertRow();
    for (const label of ['Выбор', 'Камера', 'Поток', 'Профиль', 'Рабочее место', 'Действия']) {
      const th = node('th', '', label); th.scope = 'col'; header.append(th);
    }
    wrap.append(table);
    return { wrap, body: table.createTBody() };
  }
  function groupSection(key, name, matching, total) {
    const group = node('details', 'panel camera-group'), heading = node('summary', 'camera-group-heading');
    group.open = !collapsed[mode].has(key);
    heading.append(node('span', '', name), node('span', 'muted small', String(matching)));
    group.append(heading);
    const remembered = collapsed[mode];
    group.addEventListener('toggle', () => {
      if (!group.isConnected) return;
      if (group.open) remembered.delete(key); else remembered.add(key);
      pumpPreviews();
    });
    if (mode === 'ai') {
      const body = node('div', 'card-grid camera-ai-grid');
      group.append(body);
      return { group, body };
    }
    const select = button(total == null ? 'Выбрать всю группу' : `Выбрать всю группу (${total})`);
    select.title = 'Включая скрытые камеры и камеры вне текущего фильтра';
    select.dataset.selectGroup = key;
    select.addEventListener('click', () => selectGroup(key));
    const { wrap, body } = managementTable(name);
    group.append(select, wrap);
    return { group, body };
  }

  function sortedGroups() {
    const buckets = new Map();
    for (const cam of cameras) {
      const key = groupKey(cam);
      let members = buckets.get(key);
      if (!members) { members = []; buckets.set(key, members); }
      members.push(cam);
    }
    const ordered = new Map();
    for (const group of groups) {
      const id = String(group.id), members = buckets.get(id);
      if (members) { ordered.set(id, members); buckets.delete(id); }
    }
    for (const entry of buckets) ordered.set(...entry);
    return ordered;
  }
  function renderCatalog() {
    if (!ready) return;
    const grouped = mode !== 'live';
    const buckets = sortedGroups();
    if (mode === 'manage') orderedCameras = [...buckets.values()].flat();
    pageSize = grouped ? (mode === 'manage' ? 50 : 24) : Number(layout.value);
    pageCount = Math.ceil(cameras.length / pageSize);
    page = Math.min(page, Math.max(0, pageCount - 1));
    const start = page * pageSize, end = start + pageSize;
    const entries = [];
    let offset = 0;
    for (const [key, members] of buckets) {
      const next = offset + members.length;
      if (next > start && offset < end) {
        const group = groupsById.get(key);
        entries.push({ key, name: members[0].profile.group_name ?? 'Без группы', count: members.length,
          total: group?.camera_count, members: members.slice(Math.max(0, start - offset), end - offset) });
      }
      offset = next;
    }
    const key = JSON.stringify([mode, pageSize, entries.map(e => [e.key, e.name, e.count, e.total,
      e.members.map(cam => [cam.id, cam.incarnation])])]);
    if (key !== renderKey) {
      for (const tile of previews) clearPreview(tile);
      previews.clear(); displayed.clear();
      const root = roots[mode];
      const activeId = document.activeElement.closest('[data-camera-id]')?.dataset.cameraId;
      root.replaceChildren();
      for (const entry of entries) {
        let body = root;
        if (grouped) {
          const part = groupSection(entry.key, entry.name, entry.count, entry.total);
          root.append(part.group); body = part.body;
        }
        for (const cam of entry.members) {
          const item = mode === 'manage' ? managementRow(cam) : cameraTile(cam);
          item.el.dataset.cameraId = cam.id;
          displayed.set(cam.id, item);
          body.append(item.el);
        }
      }
      if (activeId && document.activeElement === document.body) {
        const item = displayed.get(Number(activeId));
        (item?.box ?? search).focus({ preventScroll: true });
      }
      renderKey = key;
    }
    for (const entry of entries) for (const cam of entry.members) {
      const item = displayed.get(cam.id);
      item.camera = cam;
      item.update(cam);
    }
    roots.live.dataset.layout = layout.value;
    const count = cameras.length, online = cameras.reduce((n, cam) => n + (cam.enabled && cam.status === 'ONLINE'), 0);
    setText($('camera-count'), `Камер: ${count} · онлайн: ${online}`);
    const hasFilter = !!(search.value.trim() || (mode === 'live' ? liveGroups.size : groupFilter.value)
      || (mode === 'manage' ? visibility.value !== 'all' : mode === 'ai' && visibility.value === 'hidden'));
    $('camera-empty').hidden = count > 0;
    setText($('camera-empty-title'), hasFilter ? 'Нет камер по фильтру'
      : mode === 'ai' ? 'Нет камер с AI-обработкой' : mode === 'live' ? 'Нет видимых камер' : 'Нет подключённых камер');
    $('camera-filters-reset').hidden = !hasFilter;
    $('camera-selection-toolbar').hidden = mode !== 'manage' || count === 0;
    $('camera-pagination').hidden = pageCount < 2;
    $('camera-prev').disabled = page === 0;
    $('camera-next').disabled = page >= pageCount - 1;
    setText($('camera-page-count'), `${start + 1}–${Math.min(end, count)} из ${count}`);
    renderSelection();
    pumpPreviews();
  }

  function renderSelection() {
    const blocked = bulkBusy || selecting || !ready;
    for (const [id, item] of displayed) if (item.box) {
      item.box.checked = selected.has(id);
      item.box.disabled = blocked || !item.camera.incarnation;
    }
    $('camera-select-all').disabled = blocked || cameras.length === 0;
    for (const select of roots.manage.querySelectorAll('[data-select-group]')) select.disabled = blocked;
    const visible = mode === 'manage';
    ui.updateBulk(bulk, visible ? selected.size : 0);
    bulk.hidden = !visible || (!selected.size && !result.textContent);
    const current = cameras.reduce((n, cam) => n + selected.has(cam.id), 0);
    setText($('camera-selection-outside'), selected.size > current ? `Вне фильтра: ${selected.size - current}` : '');
    $('camera-selection-clear').hidden = !selected.size;
    $('camera-selection-clear').disabled = blocked;
    bulkForm.hidden = !selected.size;
    bulkAction.disabled = blocked;
    $('camera-bulk-group-field').hidden = bulkAction.value !== 'SET_GROUP';
    $('camera-bulk-workplace-field').hidden = bulkAction.value !== 'ASSIGN_WORKPLACE';
    $('camera-workplace-load').hidden = bulkAction.value !== 'ASSIGN_WORKPLACE' || workplacesLoaded;
    $('camera-bulk-group').disabled = blocked || !groupsLoaded;
    $('camera-bulk-workplace').disabled = blocked || !workplacesLoaded;
    $('camera-workplace-retry').disabled = workplacesLoading;
    $('camera-workplace-retry').hidden = workplacesLoading;
    $('camera-bulk-apply').disabled = blocked || !bulkAction.value
      || (bulkAction.value === 'SET_GROUP' && (!groupsLoaded || !$('camera-bulk-group').value))
      || (bulkAction.value === 'ASSIGN_WORKPLACE' && (!workplacesLoaded || !$('camera-bulk-workplace').value));
  }
  function resetResult() {
    ui.message(result, ''); failures.hidden = true; failures.replaceChildren();
    $('camera-result-dismiss').hidden = true;
  }
  function clearSelection() {
    selected.clear(); selectionAnchor = null; renderSelection();
  }
  function selectCameras(items) {
    for (const cam of items) if (cam.incarnation) selected.set(cam.id, { name: cam.name, incarnation: cam.incarnation });
    renderSelection();
  }
  async function selectGroup(id) {
    if (selecting || bulkBusy || !ready) return;
    const revision = filterRevision, feedback = $('camera-selection-feedback');
    selecting = true; renderSelection();
    ui.message(feedback, 'Загрузка всей группы, включая скрытые камеры…');
    try {
      const items = await ui.api(`/api/cameras?include_hidden=true&group_id=${id}`);
      if (revision !== filterRevision) return;
      selectCameras(items);
      ui.message(feedback, items.length ? '' : 'В группе нет камер.');
    } catch (error) {
      if (revision === filterRevision) ui.message(feedback, `Не удалось выбрать группу. ${error.message}`, 'error');
    } finally { selecting = false; renderSelection(); }
  }
  async function applyBulk(event) {
    event.preventDefault();
    if (bulkBusy || selecting || !ready || !selected.size || $('camera-bulk-apply').disabled) return;
    const payload = { action: bulkAction.value };
    if (payload.action === 'SET_GROUP') payload.group_id = Number($('camera-bulk-group').value) || null;
    if (payload.action === 'ASSIGN_WORKPLACE') payload.workplace_id = Number($('camera-bulk-workplace').value) || null;
    const targets = [...selected];
    const count = targets.length;
    const revision = filterRevision;
    const opener = document.activeElement;
    resetResult();
    bulkBusy = true; renderSelection();
    ui.message(result, `Применение к ${count} камерам…`);
    let applied = 0, unconfirmed = 0;
    function addFailure(name, detail) {
      failures.append(node('li', '', `${name}: ${cameraErrorText(detail)}`));
    }
    for (let i = 0; i < count; i += batchSize) {
      const batch = targets.slice(i, i + batchSize);
      const camera_ids = batch.map(([id]) => id);
      const camera_incarnations = batch.map(([, camera]) => camera.incarnation);
      try {
        const response = await write('/api/cameras/bulk', 'POST', { ...payload, camera_ids, camera_incarnations });
        response.results.forEach((item, index) => {
          const [id, camera] = batch[index];
          if (item.ok) applied++;
          else addFailure(camera.name, item.detail);
          if (revision === filterRevision && (item.ok || ['CAMERA_NOT_FOUND', 'CAMERA_REPLACED'].includes(item.code))) {
            selected.delete(id);
            if (selectionAnchor?.id === id) selectionAnchor = null;
          }
        });
      } catch (error) {
        unconfirmed += batch.length;
        for (const [, camera] of batch) addFailure(camera.name, `Результат не подтверждён. ${error.message}`);
      }
    }
    const denied = count - applied - unconfirmed;
    ui.message(result, `Успешно: ${applied} из ${count}${denied ? ` · не выполнено: ${denied}` : ''}${unconfirmed ? ` · не подтверждено: ${unconfirmed}` : ''}`,
      denied || unconfirmed ? 'error' : '');
    failures.hidden = failures.childElementCount === 0;
    $('camera-result-dismiss').hidden = false;
    bulkBusy = false;
    renderSelection();
    if (mode === 'manage' && document.activeElement === document.body && opener === $('camera-bulk-apply')) {
      (selected.size ? opener : $('camera-result-dismiss')).focus({ preventScroll: true });
    }
    await loadCameras({ replace: true });
    if (payload.action === 'SET_GROUP') loadGroups();
  }

  function openGroup(group, opener) {
    if (groupBusy) return;
    editGroup = group;
    setText($('camera-group-dialog-title'), group ? 'Переименовать группу' : 'Создать группу');
    $('camera-group-name').value = group?.name ?? '';
    ui.message(groupMessage, '');
    groupDialog.open(opener);
  }
  function renderLiveGroupChoices(items) {
    const entries = [...items.map(([id, name]) => [String(id), name]), ['none', 'Без группы']];
    const signature = JSON.stringify(entries);
    if (liveGroupList.dataset.options === signature) return false;
    liveGroupList.dataset.options = signature;
    const wasSelected = liveGroups.size;
    for (const id of liveGroups) if (id !== 'none' && !groupsById.has(id)) liveGroups.delete(id);
    liveGroupList.replaceChildren(...entries.map(([id, name]) => {
      const label = node('label', 'checkbox-field'), checkbox = node('input');
      checkbox.type = 'checkbox'; checkbox.value = id;
      label.append(checkbox, node('span', '', name));
      return label;
    }));
    updateLiveGroups();
    return wasSelected !== liveGroups.size;
  }
  function updateLiveGroups() {
    for (const checkbox of liveGroupList.querySelectorAll('input')) checkbox.checked = liveGroups.has(checkbox.value);
    const single = liveGroups.size === 1 ? liveGroups.values().next().value : null;
    setText(liveGroupSummary, single ? groupsById.get(single)?.name || 'Без группы'
      : liveGroups.size ? `Выбрано групп: ${liveGroups.size}` : 'Все группы');
  }
  function renderGroups() {
    const items = groups.map(({ id, name }) => [id, name]);
    const current = groupFilter.value;
    options(groupFilter, [['', 'Все группы'], ...items, ['none', 'Без группы']]);
    const liveChanged = renderLiveGroupChoices(items);
    if (mode === 'live' ? liveChanged : current !== groupFilter.value) filtersChanged();
    options($('camera-bulk-group'), [['', 'Выберите группу'], ['none', 'Без группы'], ...items]);
    const signature = JSON.stringify(groups);
    if (groupList.dataset.groups !== signature) {
      const focused = document.activeElement.closest('#camera-group-list [data-group-control]');
      groupList.dataset.groups = signature;
      groupList.replaceChildren();
      groups.forEach((group, index) => {
        const el = node('li'), label = node('div', 'camera-group-label');
        label.append(node('strong', '', group.name), node('span', 'muted small', `Камер: ${group.camera_count}`));
        const controls = node('div', 'camera-row-actions');
        for (const [type, name, move] of [['up', 'Выше', -1], ['down', 'Ниже', 1]]) {
          const control = button(name);
          control.dataset.groupControl = `${group.id}-${type}`;
          control.setAttribute('aria-label', `Переместить группу «${group.name}» ${name.toLowerCase()}`);
          control.disabled = index + move < 0 || index + move >= groups.length;
          control.addEventListener('click', () => {
            const order = groups.map(item => item.id);
            [order[index], order[index + move]] = [order[index + move], order[index]];
            mutateGroups(() => write('/api/camera-groups/order', 'PUT', { ids: order }), 'Порядок сохранён.', control);
          });
          controls.append(control);
        }
        const rename = button('Переименовать'), remove = button('Удалить', 'danger');
        rename.dataset.groupControl = `${group.id}-rename`;
        remove.dataset.groupControl = `${group.id}-delete`;
        rename.addEventListener('click', () => openGroup(group, rename));
        remove.addEventListener('click', () => {
          if (!window.confirm(`Удалить группу «${group.name}»? Камеры останутся без группы; видео и история сохранятся.`)) return;
          mutateGroups(() => write(`/api/camera-groups/${group.id}`, 'DELETE'), 'Группа удалена.', remove);
        });
        controls.append(rename, remove); el.append(label, controls); groupList.append(el);
      });
      if (focused) restoreGroupFocus(focused);
    }
    if (ready) renderCatalog(); else renderSelection();
  }
  function restoreGroupFocus(opener) {
    const key = opener?.dataset.groupControl;
    const target = key && groupList.querySelector(`[data-group-control="${key}"]:not(:disabled)`);
    (target || $('camera-group-create')).focus({ preventScroll: true });
  }
  async function loadGroups() {
    const sequence = ++groupRevision;
    try {
      const next = await ui.api('/api/camera-groups');
      if (sequence !== groupRevision) return;
      groups = next; groupsLoaded = true;
      groupsById = new Map(groups.map(group => [String(group.id), group]));
      renderGroups();
    } catch (error) {
      if (sequence !== groupRevision) return;
      ui.message(groupStatus, `Не удалось обновить группы. ${error.message}`, 'error');
    }
  }
  async function mutateGroups(operation, success, opener) {
    if (groupBusy) return;
    groupBusy = true;
    ui.message(groupStatus, 'Сохранение…');
    try {
      await operation();
      ui.message(groupStatus, success);
      await loadGroups();
      await loadCameras({ replace: true });
    } catch (error) {
      ui.message(groupStatus, error.message, 'error');
      await loadGroups();
    } finally {
      groupBusy = false;
      if (document.activeElement === document.body) restoreGroupFocus(opener);
    }
  }
  groupForm.addEventListener('submit', async event => {
    event.preventDefault();
    if (groupBusy || groupSubmitting) return;
    const name = $('camera-group-name').value.trim();
    if (!name) { ui.message(groupMessage, 'Введите название группы.', 'error'); return; }
    groupSubmitting = true; groupBusy = true;
    ui.setBusy(groupForm, true);
    try {
      if (editGroup) await write(`/api/camera-groups/${editGroup.id}`, 'PUT', { name, expected_revision: editGroup.revision });
      else await write('/api/camera-groups', 'POST', { name });
      groupSubmitting = false;
      groupDialog.close();
      ui.message(groupStatus, editGroup ? 'Название сохранено.' : 'Группа создана.');
      await loadGroups();
      await loadCameras({ replace: true });
    } catch (error) {
      const text = error.status === 409 && editGroup ? `${error.message} Закройте окно и откройте группу заново.` : error.message;
      ui.message(groupMessage, text, 'error');
      if (error.status === 409) await loadGroups();
    } finally {
      groupSubmitting = false; groupBusy = false;
      ui.setBusy(groupForm, false);
    }
  });
  async function loadWorkplaces() {
    if (workplacesLoading) return;
    workplacesLoading = true;
    const retry = $('camera-workplace-retry'), restoreFocus = document.activeElement === retry;
    const message = $('camera-workplace-message');
    ui.message(message, 'Загрузка рабочих мест…');
    renderSelection();
    try {
      const places = await ui.api('/api/workplaces');
      options($('camera-bulk-workplace'), [['', 'Выберите рабочее место'], ['none', 'Без рабочего места'], ...places.filter(p => p.active).map(p => [p.id, p.name])]);
      workplacesLoaded = true;
      ui.message(message, '');
    } catch (error) {
      ui.message(message, `Рабочие места не загружены. ${error.message}`, 'error');
    } finally {
      workplacesLoading = false;
      renderSelection();
      if (restoreFocus && document.activeElement === document.body && !bulk.hidden) {
        (workplacesLoaded ? $('camera-bulk-workplace') : retry).focus({ preventScroll: true });
      }
    }
  }

  function previewEnabled(tile) {
    return tile.camera.enabled && !tile.camera.profile.hidden && tile.camera.status === 'ONLINE';
  }
  function previewVisible(tile) {
    if (document.hidden || !previewEnabled(tile) || !tile.el.isConnected) return false;
    const rect = tile.image.parentElement.getBoundingClientRect();
    return rect.height > 0 && rect.bottom > 0 && rect.top < window.innerHeight && rect.right > 0 && rect.left < window.innerWidth;
  }
  function previewLabel(camera) {
    if (camera.profile.hidden) return 'Камера скрыта';
    if (!camera.enabled) return 'Камера отключена';
    if (camera.status === 'ONLINE') return 'Ожидание кадра…';
    return 'Нет живого видео';
  }
  function clearPreview(tile) {
    tile.controller?.abort();
    releaseImage(tile);
  }
  function releaseImage(tile) {
    if (tile.imageUrl) {
      URL.revokeObjectURL(tile.imageUrl); tile.imageUrl = null;
    }
    if (tile.image.hasAttribute('src')) tile.image.removeAttribute('src');
    tile.image.hidden = true; tile.placeholder.hidden = false;
    if (tile.boxes) {
      clearTimeout(tile.boxesExpiry);
      if (tile.boxes.hasChildNodes()) tile.boxes.replaceChildren();
    }
  }
  async function refreshPreview(tile, now) {
    const controller = new AbortController(), signal = controller.signal;
    tile.controller = controller; tile.lastRequest = now; previewRequests++;
    let expired = false, nextUrl, frameReady = false;
    const limit = setTimeout(() => { expired = true; controller.abort(); }, 2500);
    try {
      const size = mode === 'live' && layout.value === '1' ? 'preview' : 'thumbnail';
      const response = await fetch(`/api/cameras/${tile.camera.id}/snapshot?size=${size}`, { signal });
      if (!response.ok) throw new Error('Snapshot unavailable');
      const blob = await response.blob();
      if (signal.aborted || !previewVisible(tile)) return;
      nextUrl = URL.createObjectURL(blob);
      tile.image.src = nextUrl;
      await tile.image.decode();
      if (signal.aborted || !previewVisible(tile)) return;
      if (tile.imageUrl) URL.revokeObjectURL(tile.imageUrl);
      tile.imageUrl = nextUrl; nextUrl = null;
      tile.image.hidden = false; tile.placeholder.hidden = true;
      frameReady = true;
      if (tile.boxes && tile.camera.profile.ai_enabled) {
        tile.boxes.replaceChildren();
        clearTimeout(tile.boxesExpiry);
        const detection = await window.CameraOverlay.fetchDetections(tile.camera.id, signal);
        if (!signal.aborted && previewVisible(tile) && window.CameraOverlay.isFresh(detection)
            && detection.source_revision === tile.camera.attendance.source_revision) {
          window.CameraOverlay.render(tile.boxes, detection.tracks, { image: tile.image, compact: true });
          tile.boxesExpiry = setTimeout(() => tile.boxes.replaceChildren(), window.CameraOverlay.remainingMs(detection));
        }
      }
    } catch (_) {
      if (!frameReady && (!signal.aborted || expired) && previewVisible(tile)) {
        releaseImage(tile); setText(tile.placeholder, 'Нет свежего видео');
      }
    } finally {
      clearTimeout(limit);
      if (nextUrl) {
        if (tile.image.src === nextUrl) releaseImage(tile);
        URL.revokeObjectURL(nextUrl);
      }
      tile.controller = null; previewRequests--;
    }
  }
  function pumpPreviews() {
    for (const tile of previews) {
      if ((tile.controller || tile.imageUrl) && !previewVisible(tile)) clearPreview(tile);
    }
    if (previewRequests >= previewLimit || document.hidden || !ready || mode === 'manage') return;
    const now = performance.now(), interval = mode === 'ai' ? 1000 : 500;
    const visible = [];
    for (const tile of previews) {
      if (!tile.controller && (!tile.lastRequest || now - tile.lastRequest >= interval) && previewVisible(tile)) visible.push(tile);
    }
    visible.sort((a, b) => a.lastRequest - b.lastRequest);
    for (const tile of visible) {
      if (previewRequests >= previewLimit) break;
      refreshPreview(tile, now);
    }
  }

  async function loadCameras({ replace = false } = {}) {
    if (catalogRequest && !replace) return;
    catalogRequest?.abort();
    const controller = new AbortController();
    catalogRequest = controller;
    try {
      const next = await ui.api(catalogUrl(), { signal: controller.signal });
      if (controller.signal.aborted) return;
      cameras = mode === 'live' && liveGroups.size > 1 ? next.filter(cam => liveGroups.has(groupKey(cam))) : next;
      if (mode === 'manage' && !bulkBusy && selected.size) reconcileSelection();
      ready = true;
      ui.message($('camera-error'), ''); $('camera-retry').hidden = true;
      renderCatalog();
    } catch (error) {
      if (controller.signal.aborted) return;
      if (!ready) setText($('camera-count'), '');
      const message = ready ? 'Каталог не обновлён. Показаны последние данные.' : 'Не удалось загрузить камеры.';
      ui.message($('camera-error'), `${message}${error.connection ? '' : ` ${error.message}`}`, 'error');
      $('camera-retry').hidden = false;
    } finally {
      if (catalogRequest === controller) {
        catalogRequest = null; loading = false; $('camera-loading').hidden = true;
      }
    }
  }
  function reconcileSelection() {
    const complete = !search.value.trim() && !groupFilter.value && visibility.value === 'all';
    const seen = new Map(cameras.map(camera => [camera.id, camera.incarnation]));
    for (const [id, camera] of selected) {
      if (seen.has(id) ? seen.get(id) !== camera.incarnation : complete) selected.delete(id);
    }
    if (selectionAnchor && (seen.has(selectionAnchor.id)
        ? seen.get(selectionAnchor.id) !== selectionAnchor.incarnation : complete)) selectionAnchor = null;
  }
  function filtersChanged(delay = 0) {
    filterRevision++; catalogRequest?.abort(); catalogRequest = null;
    clearTimeout(searchDelay);
    ready = false; loading = true; page = 0; cameras = []; renderKey = null;
    for (const tile of previews) clearPreview(tile);
    previews.clear(); displayed.clear();
    roots[mode].replaceChildren();
    clearSelection();
    if (!bulkBusy) resetResult();
    renderSelection();
    ui.message($('camera-error'), ''); ui.message($('camera-selection-feedback'), '');
    for (const id of ['camera-empty', 'camera-pagination', 'camera-retry', 'camera-selection-toolbar']) $(id).hidden = true;
    $('camera-loading').hidden = false;
    setText($('camera-count'), 'Загрузка камер…');
    if (delay) searchDelay = setTimeout(loadCameras, delay);
    else loadCameras();
  }
  ui.tabs($('camera-modes'), { onChange(name) {
    if (mode) roots[mode].replaceChildren();
    mode = name;
    const live = name === 'live';
    $('camera-visibility-field').hidden = live; $('camera-layout-field').hidden = !live;
    $('camera-group-field').hidden = live; $('camera-live-groups-field').hidden = !live;
    liveGroupFilter.open = false;
    if (live && !liveVisited) {
      liveVisited = true;
      if (groupFilter.value) liveGroups.add(groupFilter.value);
      updateLiveGroups();
    }
    visibility.value = name === 'manage' ? 'all' : 'visible';
    filtersChanged();
  } });
  filters.addEventListener('submit', event => { event.preventDefault(); filtersChanged(); });
  search.addEventListener('input', () => filtersChanged(220));
  groupFilter.addEventListener('change', () => filtersChanged());
  liveGroupList.addEventListener('change', event => {
    const { checked, value } = event.target;
    if (checked) liveGroups.add(value); else liveGroups.delete(value);
    updateLiveGroups(); filtersChanged();
  });
  $('camera-live-groups-reset').addEventListener('click', () => {
    liveGroups.clear(); updateLiveGroups(); filtersChanged();
    liveGroupFilter.open = false; liveGroupSummary.focus();
  });
  liveGroupFilter.addEventListener('keydown', event => {
    if (event.key !== 'Escape' || !liveGroupFilter.open) return;
    liveGroupFilter.open = false; liveGroupSummary.focus();
  });
  visibility.addEventListener('change', () => filtersChanged());
  layout.addEventListener('change', () => { page = 0; renderCatalog(); });
  $('camera-filters-reset').addEventListener('click', () => {
    search.value = ''; groupFilter.value = ''; visibility.value = mode === 'manage' ? 'all' : 'visible';
    if (mode === 'live') { liveGroups.clear(); updateLiveGroups(); }
    filtersChanged(); search.focus();
  });
  $('camera-retry').addEventListener('click', () => { loadCameras({ replace: true }); loadGroups(); });
  $('camera-workplace-retry').addEventListener('click', loadWorkplaces);
  $('camera-prev').addEventListener('click', () => goPage(-1));
  $('camera-next').addEventListener('click', () => goPage(1));
  function goPage(step) {
    page += step; renderCatalog();
    const root = roots[mode];
    root.tabIndex = -1; root.focus({ preventScroll: true });
    root.scrollIntoView({ block: 'start' });
  }
  roots.manage.addEventListener('click', event => {
    const box = event.target.closest('[data-select-item]');
    if (!box || box.disabled || bulkBusy || selecting) return;
    const camera = displayed.get(Number(box.value)).camera;
    let range = [camera];
    if (event.shiftKey && selectionAnchor) {
      const start = orderedCameras.findIndex(cam => cam.id === selectionAnchor.id && cam.incarnation === selectionAnchor.incarnation);
      const end = orderedCameras.indexOf(camera);
      if (start !== -1 && end !== -1) {
        range = orderedCameras.slice(Math.min(start, end), Math.max(start, end) + 1)
          .filter(cam => !collapsed.manage.has(groupKey(cam)));
      }
    }
    selectionAnchor = { id: camera.id, incarnation: camera.incarnation };
    if (box.checked) selectCameras(range);
    else {
      for (const cam of range) selected.delete(cam.id);
      renderSelection();
    }
  });
  $('camera-select-all').addEventListener('click', () => selectCameras(cameras));
  $('camera-selection-clear').addEventListener('click', () => {
    clearSelection(); (cameras.length ? $('camera-select-all') : search).focus({ preventScroll: true });
  });
  $('camera-result-dismiss').addEventListener('click', () => {
    resetResult(); renderSelection(); (selected.size ? bulkAction : search).focus({ preventScroll: true });
  });
  bulkForm.addEventListener('submit', applyBulk);
  for (const select of [bulkAction, $('camera-bulk-group'), $('camera-bulk-workplace')]) select.addEventListener('change', renderSelection);
  $('camera-group-create').addEventListener('click', event => openGroup(null, event.currentTarget));
  $('btn-add').addEventListener('click', event => window.CameraSetup.openAdd(event.currentTarget));
  window.addEventListener('cameras-changed', () => { loadCameras({ replace: true }); loadGroups(); });
  document.addEventListener('visibilitychange', () => { if (!document.hidden && !loading) loadCameras(); pumpPreviews(); });
  window.addEventListener('pagehide', () => { for (const tile of previews) clearPreview(tile); });
  loadGroups(); loadWorkplaces();
  setInterval(() => {
    if (document.hidden || loading) return;
    loadCameras();
    if (mode === 'manage' && !groupBusy && !bulkBusy) loadGroups();
  }, 5000);
  setInterval(pumpPreviews, 200);
})();
