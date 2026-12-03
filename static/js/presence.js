(() => {
  'use strict';
  const UI = window.OperatorUI;
  const { shiftDay, monthEnd, period, duration, clock, shortDate, monthLabel } = window.WorkTime;
  const $ = (id) => document.getElementById(id);
  const form = $('report-filter');
  const fields = form.elements;
  const controls = $('report-controls');
  const submit = form.querySelector('[type="submit"]');
  const filterNames = ['from_date', 'to_date', 'employee_id', 'workplace_id', 'employee_status'];
  const cards = $('active-cards');
  const results = $('report-results');
  let tab, activePending = false, activeSignature, calendar, preparing = false, reportRequest;
  let presetRequest, appliedPreset;

  function el(tag, text, className) {
    const node = document.createElement(tag);
    if (text != null) node.textContent = text;
    if (className) node.className = className;
    return node;
  }
  function message(node, text, tone = '') {
    if (node.textContent !== text || node.dataset.tone !== tone) UI.message(node, text, tone);
  }
  function retry(action) {
    const node = el('button', 'Повторить', 'btn');
    node.type = 'button'; node.addEventListener('click', action);
    return node;
  }
  function empty(text) {
    const node = el('div', null, 'empty');
    node.append(el('strong', text, 'empty-title'));
    return node;
  }

  function activeCard(person, today) {
    const card = el('article', null, 'card presence-card');
    const avatar = el('span', 'Нет фото', 'presence-photo');
    if (person.thumbnail_url) {
      const image = el('img');
      image.alt = ''; image.loading = 'lazy'; image.src = person.thumbnail_url;
      image.addEventListener('error', () => { avatar.textContent = 'Нет фото'; }, { once: true });
      avatar.replaceChildren(image);
    }
    const link = el('a', person.employee_name);
    link.href = `/employees/${person.employee_id}`;
    const title = el('h4'); title.append(link);
    const header = el('div', null, 'presence-person'); header.append(avatar, title);
    const details = el('dl');
    const seenAt = (iso) => iso.startsWith(today) ? clock(iso) : `${shortDate(iso)} · ${clock(iso)}`;
    for (const [label, value] of [
      ['На месте с', seenAt(person.since)], ['Последний раз', seenAt(person.last_seen_at)],
      ['Камера', person.last_camera_name ?? '—'], ['Сегодня', duration(person.today_ms)],
    ]) details.append(el('dt', label), el('dd', value));
    card.append(header, details);
    return card;
  }

  function renderActive(items, today) {
    const signature = JSON.stringify([today, items]);
    if (signature === activeSignature) return;
    activeSignature = signature;
    const focused = cards.contains(document.activeElement) ? document.activeElement : null;
    const focusedGroup = focused?.closest('[data-workplace]')?.dataset.workplace;
    const href = focused?.getAttribute('href');
    const groups = new Map();
    for (const person of items) {
      const places = person.workplaces.length ? person.workplaces : [{ id: '', name: 'Без рабочего места', active: true }];
      for (const place of places) {
        if (!groups.has(place.id)) groups.set(place.id, { ...place, people: [] });
        groups.get(place.id).people.push(person);
      }
    }
    const sorted = Array.from(groups.values()).sort((a, b) => Number(!a.id) - Number(!b.id) || a.name.localeCompare(b.name, 'ru'));
    let nextFocus, alternateFocus;
    cards.replaceChildren(...sorted.map((group) => {
      const section = el('section', null, 'presence-group'); section.dataset.workplace = group.id;
      const title = el('h3', group.name + (group.active ? '' : ' (архив)'));
      const grid = el('div', null, 'card-grid');
      for (const person of group.people) {
        const card = activeCard(person, today);
        if (href === `/employees/${person.employee_id}`) {
          const link = card.querySelector('a');
          alternateFocus ||= link;
          if (String(group.id) === focusedGroup) nextFocus = link;
        }
        grid.append(card);
      }
      section.append(title, grid);
      return section;
    }));
    if (focused) (nextFocus || alternateFocus || $('tab-now')).focus({ preventScroll: true });
  }

  async function loadActive() {
    if (activePending) return;
    activePending = true;
    try {
      const data = await UI.api('/api/attendance/active');
      const warning = data.recorder_error ? 'Не удалось записать наблюдения.'
        : !data.has_tracking_cameras ? 'Нет включённых камер с учётом времени.'
        : !data.worker_alive ? 'Распознавание не запущено.' : '';
      message($('active-status'), warning, warning ? 'error' : '');
      $('active-count').textContent = `На месте ${data.items.length} из ${data.employee_count}`;
      $('active-as-of').textContent = `На ${clock(data.as_of)} · UTC${data.as_of.slice(-6)}`;
      renderActive(data.items, data.as_of.slice(0, 10));
      $('active-empty').hidden = !!data.items.length || !!warning;
    } catch (error) {
      message($('active-status'), error.connection ? 'Данные о присутствии недоступны.' : `Присутствие недоступно: ${error.message}`, 'error');
      $('active-count').textContent = 'Кто на месте';
      $('active-as-of').textContent = '';
      $('active-empty').hidden = true;
      renderActive([]);
    } finally {
      activePending = false;
      $('active-loading').hidden = true;
      cards.setAttribute('aria-busy', 'false');
    }
  }

  function setPeriod(name) {
    if (name !== 'custom') {
      [fields.from_date.value, fields.to_date.value] = period(calendar.as_of.slice(0, 10), name);
    }
    appliedPreset = name;
  }
  function cancelPreset() {
    if (!presetRequest) return;
    presetRequest.abort();
    presetRequest = null;
    submit.disabled = false;
  }
  async function refreshPreset(name) {
    if (controls.disabled) return;
    cancelPreset();
    invalidate();
    const controller = presetRequest = new AbortController();
    const { signal } = controller;
    submit.disabled = true;
    $('report-summary').textContent = 'Уточняем даты периода…';
    try {
      const local = await UI.api('/api/attendance/calendar', { signal });
      if (signal.aborted) return;
      calendar = local;
      reportZone();
      setPeriod(name);
    } catch (error) {
      if (signal.aborted) return;
      fields.period.value = appliedPreset = 'custom';
      message($('report-error'), 'Не удалось уточнить даты. Выберите период ещё раз или задайте даты вручную.', 'error');
    } finally {
      if (!signal.aborted) {
        presetRequest = null;
        submit.disabled = false;
        $('report-summary').textContent = '';
      }
    }
  }
  function invalidate() {
    reportRequest?.abort(); reportRequest = null;
    results.replaceChildren();
    $('report-csv').hidden = $('report-xlsx').hidden = true;
    $('report-loading').hidden = true;
    $('report-output').setAttribute('aria-busy', 'false');
    $('report-summary').textContent = '';
    message($('report-error'), '');
  }
  function reportParams() {
    const params = new URLSearchParams();
    for (const key of filterNames) if (fields[key].value) params.set(key, fields[key].value);
    return params;
  }
  function reportZone() { $('report-zone').textContent = `Время предприятия · UTC${calendar.as_of.slice(-6)}`; }
  async function prepareReport() {
    if (preparing || !controls.disabled) return;
    preparing = true;
    form.setAttribute('aria-busy', 'true');
    $('report-loading').hidden = false;
    $('report-summary').textContent = 'Загрузка фильтров…';
    const notice = $('report-error');
    const restoreFocus = notice.contains(document.activeElement);
    message(notice, '');
    try {
      const [local, people, places] = await Promise.all([
        UI.api('/api/attendance/calendar'), UI.api('/api/employees?compact=true'), UI.api('/api/workplaces'),
      ]);
      calendar = local;
      reportZone();
      fields.employee_id.append(...people.map((person) => new Option(person.name + (person.active ? '' : ' (неактивен)'), person.id)));
      fields.workplace_id.append(...places.map((place) => new Option(place.name + (place.active ? '' : ' (архив)'), place.id)));
      const params = new URLSearchParams(location.search);
      setPeriod(fields.period.value);
      if (params.has('from_date') || params.has('to_date')) fields.period.value = appliedPreset = 'custom';
      for (const key of filterNames) {
        if (!params.has(key)) continue;
        const control = fields[key];
        const value = params.get(key);
        if (control.tagName === 'SELECT' && !Array.from(control.options).some((option) => option.value === value)) {
          control.add(new Option(`Нет в списке (№ ${value})`, value));
        }
        control.value = value;
      }
      controls.disabled = false;
      if (restoreFocus) submit.focus();
      if (form.checkValidity()) loadReport();
      else invalidate();
    } catch (error) {
      $('report-summary').textContent = '';
      $('report-loading').hidden = true;
      message(notice, error.connection ? 'Фильтры отчёта недоступны.' : `Не удалось загрузить фильтры: ${error.message}`, 'error');
      const again = retry(prepareReport);
      notice.append(' ', again);
      if (restoreFocus) again.focus();
    } finally {
      preparing = false;
      form.setAttribute('aria-busy', 'false');
    }
  }

  async function loadReport() {
    if (presetRequest) return;
    if (controls.disabled) { prepareReport(); return; }
    invalidate();
    const controller = reportRequest = new AbortController();
    const { signal } = controller;
    const params = reportParams();
    $('report-output').setAttribute('aria-busy', 'true');
    $('report-loading').hidden = false;
    $('report-summary').textContent = 'Формируем отчёт…';
    try {
      const data = await UI.api(`/api/attendance/report?${params}&group=total`, { signal });
      if (signal.aborted) return;
      calendar = data;
      reportZone();
      renderTotals(data, params, signal);
      history.replaceState(history.state, '', `${location.pathname}?${params}${location.hash}`);
      for (const type of ['csv', 'xlsx']) {
        const link = $(`report-${type}`);
        link.href = `/api/attendance/report.${type}?${params}`;
        link.hidden = false;
      }
    } catch (error) {
      if (signal.aborted) return;
      $('report-summary').textContent = '';
      message($('report-error'), error.detail?.message || (error.connection ? 'Отчёт недоступен.' : error.message), 'error');
    } finally {
      if (!signal.aborted) {
        $('report-output').setAttribute('aria-busy', 'false');
        $('report-loading').hidden = true;
      }
    }
  }

  function entry(level, key, label, worked, note, fetchChildren) {
    const row = el('span', null, 'report-row');
    row.append(el('strong', label, 'report-label'), el('span', note, 'report-note'), el('span', worked == null ? '—' : duration(worked), 'report-hours'));
    if (!fetchChildren) {
      const line = el('div', null, 'report-future'); line.append(row);
      return line;
    }
    const node = el('details'); node.dataset.level = level; node.dataset.period = key;
    const summary = el('summary'); summary.append(row);
    const contents = el('div', null, 'report-children');
    let loaded = false, pending = false;
    async function populate() {
      if (!node.open || loaded || pending) return;
      if (contents.contains(document.activeElement)) summary.focus();
      pending = true;
      contents.setAttribute('aria-busy', 'true');
      const loading = el('div', null, 'attendance-loading');
      loading.append(el('span', 'Загрузка…', 'sr-only'), el('span', null, 'skeleton'));
      contents.replaceChildren(loading);
      try {
        const children = await fetchChildren();
        if (!contents.isConnected) return;
        contents.replaceChildren(...children); loaded = true;
      } catch (error) {
        if (error.name === 'AbortError' || !contents.isConnected) return;
        const notice = el('p', error.connection ? 'Детализация недоступна.' : `Не удалось загрузить: ${error.message}`, 'form-status');
        notice.setAttribute('role', 'status'); notice.dataset.tone = 'error';
        contents.replaceChildren(notice, retry(populate));
      } finally { pending = false; contents.setAttribute('aria-busy', 'false'); }
    }
    node.addEventListener('toggle', populate);
    node.append(summary, contents);
    return node;
  }
  function drill(params, group, owner, from, to, signal) {
    const filter = new URLSearchParams(params);
    filter.set('group', group); filter.set('employee_id', owner);
    filter.set('from_date', from); filter.set('to_date', to);
    return UI.api(`/api/attendance/report?${filter}`, { signal });
  }
  function renderTotals(data, params, signal) {
    const today = data.as_of.slice(0, 10);
    const from = data.from_date, to = data.to_date;
    const head = `${shortDate(from)} — ${shortDate(to)} · Сотрудников: ${data.employees.length}`;
    $('report-summary').textContent = head + (!data.rows.length && data.employees.length
      ? (from > today ? ' · Период ещё не начался' : ' · Нет наблюдений за период') : '');
    if (!data.employees.length) { results.append(empty('Нет сотрудников по этим фильтрам')); return; }
    const totals = new Map(data.rows.map((row) => [row.employee_id, row]));
    results.append(...data.employees.map((person) => {
      const row = totals.get(person.id);
      return entry('employee', person.id, person.name, from > today ? null : row?.worked_ms ?? 0,
        person.active ? '' : 'Неактивен', () => renderMonths(params, person.id, from, to, signal));
    }));
  }
  async function renderMonths(params, owner, from, to, signal) {
    const data = await drill(params, 'month', owner, from, to, signal);
    if (!data.employees.length) return [empty('Сотрудник больше не соответствует фильтрам')];
    const today = data.as_of.slice(0, 10);
    const rows = new Map(data.rows.map((row) => [row.month, row]));
    const months = [], futureMonths = [];
    for (let month = from.slice(0, 7); ;) {
      const first = `${month}-01`, last = monthEnd(month);
      const start = first > from ? first : from;
      const end = last < to ? last : to;
      const future = start > today;
      (future ? futureMonths : months).push(entry('month', month, monthLabel(month), future ? null : rows.get(month)?.worked_ms ?? 0,
        future ? 'Будущий месяц' : '', future ? null : () => renderDays(params, owner, start, end, signal)));
      if (month === to.slice(0, 7)) break;
      month = shiftDay(last, 1).slice(0, 7);
    }
    return months.reverse().concat(futureMonths);
  }
  async function renderDays(params, owner, from, to, signal) {
    const data = await drill(params, 'day', owner, from, to, signal);
    if (!data.employees.length) return [empty('Сотрудник больше не соответствует фильтрам')];
    const today = data.as_of.slice(0, 10);
    const rows = new Map(data.rows.map((row) => [row.date, row]));
    const days = [], futureDays = [];
    for (let day = from; ; day = shiftDay(day, 1)) {
      const row = rows.get(day), future = day > today;
      const note = future ? 'Будущий день' : !row ? 'Нет наблюдений' : row.method === 'LIVE' ? 'День идёт' : '';
      (future ? futureDays : days).push(entry('day', day, shortDate(day), future ? null : row?.worked_ms ?? 0, note,
        future ? null : () => renderTimeline(owner, day, signal)));
      if (day === to) break;
    }
    return days.reverse().concat(futureDays);
  }

  function dayClock(iso, day) {
    const date = iso.slice(0, 10);
    return date < day ? '00:00' : date > day ? '24:00' : clock(iso);
  }
  function minuteInDay(iso, day) {
    const time = dayClock(iso, day);
    return Number(time.slice(0, 2)) * 60 + Number(time.slice(3)) + (iso.startsWith(day) ? Number(iso.slice(17, 19)) / 60 : 0);
  }
  async function renderTimeline(owner, day, signal) {
    const data = await UI.api(`/api/attendance/timeline?${new URLSearchParams({ employee_id: owner, date: day })}`, { signal });
    if (!data.sessions.length) return [empty('Нет подтверждённых наблюдений в этот день')];
    const section = el('section', null, 'report-timeline');
    section.append(el('h3', 'Рабочие сессии'));
    const bar = el('div', null, 'timeline-bar'); bar.setAttribute('aria-hidden', 'true');
    const ticks = el('div', null, 'timeline-ticks'); ticks.setAttribute('aria-hidden', 'true');
    for (const label of ['00:00', '06:00', '12:00', '18:00', '24:00']) ticks.append(el('span', label));
    const sessions = el('ul', null, 'timeline-sessions');
    for (const { started_at: start, ended_at: end } of data.sessions) {
      const left = minuteInDay(start, day), right = minuteInDay(end, day);
      const mark = el('span');
      mark.style.insetInlineStart = `${left / 14.4}%`;
      mark.style.inlineSize = `${(right - left) / 14.4}%`;
      bar.append(mark);
      sessions.append(el('li', `${dayClock(start, day)}–${dayClock(end, day)} · ${duration(Date.parse(end) - Date.parse(start))}`));
    }
    const details = el('details', null, 'timeline-observations');
    details.append(el('summary', `Наблюдения · ${data.segments.length}`));
    const observations = el('ul');
    for (const segment of data.segments) {
      observations.append(el('li', `${dayClock(segment.started_at, day)}–${dayClock(segment.last_seen_at, day)} · ${segment.camera_name ?? 'Камера недоступна'}`));
    }
    details.append(observations);
    section.append(bar, ticks, sessions, details);
    return [section];
  }

  form.addEventListener('submit', (event) => { event.preventDefault(); loadReport(); });
  form.addEventListener('input', (event) => {
    if (controls.disabled) return;
    const name = event.target.name;
    if (name === 'period' && fields.period.value !== 'custom') {
      refreshPreset(fields.period.value);
      return;
    }
    if (name === 'period' || name === 'from_date' || name === 'to_date') {
      cancelPreset();
      fields.period.value = appliedPreset = 'custom';
    }
    if (name === 'period' || filterNames.includes(name)) invalidate();
  });
  function repeatPreset(event) {
    // Clicking or pressing Space on a selected radio does not change its value.
    if (event.type === 'keydown' && (event.key !== ' ' || event.repeat)) return;
    const control = event.target;
    if (control.name !== 'period' || control.value === 'custom' || control.value !== appliedPreset ||
        !control.checked || presetRequest) return;
    event.preventDefault();
    refreshPreset(control.value);
  }
  form.addEventListener('click', repeatPreset);
  form.addEventListener('keydown', repeatPreset);
  UI.tabs(document.querySelector('[role="tablist"]'), { onChange(name) {
    tab = name;
    if (name === 'now') loadActive();
    else if (controls.disabled) prepareReport();
  } });
  setInterval(() => {
    if (tab === 'now' && document.visibilityState === 'visible') loadActive();
  }, 10000);
})();
