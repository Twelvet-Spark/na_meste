// Shared vanilla-JS operator controls. No draft or credential persistence.
(() => {
  'use strict';
  function errorText(detail) {
    if (typeof detail === 'string') return detail;
    if (detail?.code === 'ENROLLMENT_BUSY') return 'Обработка фотографий уже выполняется. Черновик сохранён — подождите и повторите сохранение.';
    if (detail?.code === 'ENROLLMENT_UNAVAILABLE') return 'Обработка фотографий недоступна. Черновик сохранён. Проверьте диагностику и повторите сохранение.';
    if (detail?.code === 'FACE_MODEL_UNAVAILABLE') return 'Модель лиц недоступна. Черновик сохранён. Проверьте диагностику и повторите сохранение.';
    if (detail?.code === 'PHOTO_VALIDATION_FAILED') {
      return 'Ничего не сохранено. ' + (detail.files || []).map((file) => `${file.filename}: ${file.error}`).join('; ');
    }
    if (Array.isArray(detail)) return detail.map((error) => `${error.loc?.join('.') || ''}: ${error.msg}`).join('; ');
    return 'Не удалось выполнить запрос. Повторите попытку.';
  }
  const connectionStatus = document.getElementById('connection-status');
  const connectionError = 'Нет связи с сервером. Проверьте подключение и повторите запрос.';
  function reportConnection(failed) {
    const text = failed ? connectionError : '';
    if (connectionStatus && connectionStatus.textContent !== text) connectionStatus.textContent = text;
  }
  async function api(url, options = {}) {
    const headers = new Headers(options.headers);
    if (options.method && !['GET', 'HEAD'].includes(options.method.toUpperCase())) headers.set('X-Operator-Request', '1');
    let response, text;
    try {
      response = await fetch(url, { ...options, headers });
      if (response.status !== 204) text = await response.text();
    } catch (error) {
      if (options.signal?.aborted || error?.name === 'AbortError') throw error;
      reportConnection(true);
      const unavailable = new Error(connectionError, { cause: error });
      unavailable.connection = true;
      throw unavailable;
    }
    let data = null;
    if (text !== undefined) {
      // Reading the body can fail after headers arrived. Only parsing belongs here.
      try { data = JSON.parse(text); }
      catch { /* An HTTP error from a reverse proxy need not be JSON. */ }
    }
    const detail = data?.detail;
    const gatewayFailure = detail == null && [502, 503, 504].includes(response.status);
    reportConnection(gatewayFailure);
    if (!response.ok || (response.status !== 204 && data === null)) {
      const error = new Error(gatewayFailure ? connectionError : errorText(detail));
      error.status = response.status; error.detail = detail;
      if (gatewayFailure) error.connection = true;
      throw error;
    }
    return data;
  }
  function newRequestId() {
    // Trusted-LAN HTTP does not always expose crypto.randomUUID().
    const bytes = crypto.getRandomValues(new Uint8Array(16));
    bytes[6] = (bytes[6] & 15) | 64; bytes[8] = (bytes[8] & 63) | 128;
    const hex = Array.from(bytes, (byte) => byte.toString(16).padStart(2, '0')).join('');
    return `${hex.slice(0, 8)}-${hex.slice(8, 12)}-${hex.slice(12, 16)}-${hex.slice(16, 20)}-${hex.slice(20)}`;
  }
  const disabledStates = new WeakMap();
  const busyFocus = new WeakMap();
  function setBusy(root, busy) {
    root.setAttribute('aria-busy', String(busy));
    if (busy && root.contains(document.activeElement) && !busyFocus.has(root)) busyFocus.set(root, document.activeElement);
    for (const control of root.querySelectorAll('button, input, select, textarea, fieldset')) {
      if (busy && !disabledStates.has(control)) {
        disabledStates.set(control, control.disabled); control.disabled = true;
      } else if (!busy && disabledStates.has(control)) {
        control.disabled = disabledStates.get(control); disabledStates.delete(control);
      }
    }
    if (!busy) {
      const focus = busyFocus.get(root); busyFocus.delete(root);
      if (focus?.isConnected && document.activeElement === document.body) focus.focus({ preventScroll: true });
    }
  }
  function message(target, text, tone = '') {
    target.textContent = text;
    target.dataset.tone = tone;
  }
  function dialog(element, trigger, { isBusy = () => false } = {}) {
    let returnTo = trigger;
    const close = () => { if (!isBusy()) element.close(); };
    element.querySelector('[data-dialog-cancel]')?.addEventListener('click', close);
    element.addEventListener('cancel', (event) => { if (isBusy()) event.preventDefault(); });
    element.addEventListener('close', () => {
      if (returnTo?.isConnected) returnTo.focus();
    });
    return {
      open(opener = trigger) {
        returnTo = opener || document.activeElement;
        element.showModal();
        element.querySelector('[autofocus], input, button')?.focus();
      },
      close,
    };
  }
  function conflict(panel, reload, rebase) {
    let busy = false;
    reload.addEventListener('click', async () => {
      if (busy) return;
      busy = true; setBusy(panel, true);
      try { if (await rebase()) panel.hidden = true; }
      finally { busy = false; setBusy(panel, false); }
    });
    return {
      show(error) { if (error?.status === 409) panel.hidden = false; },
      clear() { panel.hidden = true; },
    };
  }
  function tabs(tablist, { hash = true, onChange = () => {} } = {}) {
    const owner = tablist.ownerDocument;
    let buttons = [], panels = [], selected = null;
    function hashName() {
      try { return decodeURIComponent(location.hash.slice(1)); }
      catch { return ''; }
    }
    function select(name, { focus = false } = {}) {
      const available = buttons.filter((button) => !button.disabled && !button.hidden);
      const button = available.find((item) => item.dataset.tab === name) || available[0];
      const next = button?.dataset.tab ?? null;
      const changed = next !== selected;
      selected = next;
      for (const item of buttons) {
        const active = item === button;
        item.setAttribute('aria-selected', String(active));
        item.tabIndex = active ? 0 : -1;
      }
      const panelId = button?.getAttribute('aria-controls');
      for (const panel of panels) {
        panel.hidden = panel.id !== panelId;
        if (!panel.hidden && button.id) panel.setAttribute('aria-labelledby', button.id);
      }
      if (hash && next !== null) {
        const target = `#${encodeURIComponent(next)}`;
        if (location.hash !== target) history.replaceState(history.state, '', target);
      }
      if (focus) button?.focus();
      if (changed) onChange(next);
    }
    function refresh() {
      for (const panel of panels) panel.hidden = true;
      buttons = [...tablist.querySelectorAll('[role="tab"][data-tab]')];
      panels = [...new Set(buttons.map((button) => owner.getElementById(button.getAttribute('aria-controls'))).filter(Boolean))];
      select(hash ? hashName() : selected ?? buttons.find((button) => button.getAttribute('aria-selected') === 'true')?.dataset.tab);
    }
    tablist.addEventListener('click', (event) => {
      const button = event.target.closest('[role="tab"][data-tab]');
      if (buttons.includes(button) && !button.disabled && !button.hidden) select(button.dataset.tab);
    });
    tablist.addEventListener('keydown', (event) => {
      const button = event.target.closest('[role="tab"][data-tab]');
      const available = buttons.filter((item) => !item.disabled && !item.hidden);
      let index = available.indexOf(button);
      if (index < 0 || event.altKey || event.ctrlKey || event.metaKey) return;
      if (event.key === 'ArrowRight' || event.key === 'ArrowDown') index = (index + 1) % available.length;
      else if (event.key === 'ArrowLeft' || event.key === 'ArrowUp') index = (index + available.length - 1) % available.length;
      else if (event.key === 'Home') index = 0;
      else if (event.key === 'End') index = available.length - 1;
      else return;
      event.preventDefault();
      select(available[index].dataset.tab, { focus: true });
    });
    if (hash) window.addEventListener('hashchange', () => select(hashName()));
    refresh();
    return { select, current: () => selected, refresh };
  }

  function updateBulk(panel, count) {
    panel.hidden = count === 0;
    const label = panel.querySelector('[data-bulk-count]');
    const text = `Выбрано: ${count}`;
    if (label.textContent !== text) label.textContent = text;
  }

  function selection(root, { panel } = {}) {
    const selector = 'input[type="checkbox"][data-select-item]';
    const boxes = () => root.querySelectorAll(selector);
    const usable = (box) => !box.matches(':disabled') && box.getClientRects().length > 0;
    let anchor;
    function refresh() {
      if (!panel) return;
      let count = 0;
      for (const box of boxes()) if (box.checked) count++;
      updateBulk(panel, count);
    }
    root.addEventListener('click', (event) => {
      const target = event.target.closest(selector);
      if (!target || target.matches(':disabled')) return;
      if (event.shiftKey && anchor && root.contains(anchor) && usable(anchor)) {
        const visible = Array.from(boxes()).filter(usable);
        const start = visible.indexOf(anchor);
        const end = visible.indexOf(target);
        if (start !== -1 && end !== -1) {
          for (let i = Math.min(start, end); i <= Math.max(start, end); i++) visible[i].checked = target.checked;
        }
      }
      anchor = target;
    });
    root.addEventListener('change', (event) => { if (event.target.closest(selector)) refresh(); });
    refresh();
    return {
      values: () => Array.from(boxes()).filter((box) => box.checked).map((box) => box.value),
      refresh,
      clear() {
        for (const box of boxes()) box.checked = false;
        anchor = undefined;
        refresh();
      },
    };
  }

  function toast(text, { tone = 'info' } = {}) {
    const stack = document.getElementById('toast-stack');
    const item = document.createElement('div');
    item.className = 'toast';
    item.dataset.tone = tone;
    const message = document.createElement('span');
    message.setAttribute('role', tone === 'error' ? 'alert' : 'status');
    const dismiss = document.createElement('button');
    dismiss.type = 'button';
    dismiss.className = 'btn icon';
    dismiss.setAttribute('aria-label', 'Закрыть уведомление');
    dismiss.innerHTML = '<svg viewBox="0 0 16 16" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true"><path d="m4 4 8 8m0-8-8 8"/></svg>';
    const opener = document.activeElement;
    dismiss.addEventListener('click', () => {
      if (document.activeElement === dismiss) {
        (opener?.isConnected && !stack.contains(opener) ? opener : document.getElementById('main-content')).focus();
      }
      item.remove();
    });
    item.append(message, dismiss);
    stack.append(item);
    message.textContent = text;
  }
  window.OperatorUI = { api, newRequestId, setBusy, message, dialog, conflict, tabs, selection, updateBulk, toast };

  const toggle = document.getElementById('nav-toggle');
  const nav = document.getElementById('app-nav');
  if (!toggle || !nav) return;
  toggle.hidden = false;
  function closeNav(restoreFocus = false) {
    toggle.setAttribute('aria-expanded', 'false');
    if (restoreFocus) toggle.focus();
  }
  toggle.addEventListener('click', () => {
    toggle.setAttribute('aria-expanded', String(toggle.getAttribute('aria-expanded') !== 'true'));
  });
  document.addEventListener('keydown', (event) => {
    if (event.defaultPrevented || event.key !== 'Escape') return;
    const hint = event.target.closest('.hint:not(.is-dismissed)') || document.querySelector('.hint:hover:not(.is-dismissed)');
    if (hint) hint.classList.add('is-dismissed');
    else if (toggle.getAttribute('aria-expanded') === 'true') closeNav(true);
  });
  document.addEventListener('focusout', (event) => {
    event.target.closest('.hint')?.classList.remove('is-dismissed');
  });
  document.addEventListener('pointerover', (event) => {
    const hint = event.target.closest('.hint');
    if (hint && !hint.contains(event.relatedTarget)) hint.classList.remove('is-dismissed');
  });
  document.addEventListener('click', (event) => {
    if (toggle.getAttribute('aria-expanded') === 'true' && !nav.contains(event.target) && !toggle.contains(event.target)) {
      closeNav(nav.contains(document.activeElement));
    }
  });
  matchMedia('(min-width: 961px)').addEventListener('change', ({ matches }) => {
    if (!matches && nav.contains(document.activeElement)) {
      toggle.setAttribute('aria-expanded', 'true');
    } else {
      closeNav();
      if (matches && document.activeElement === toggle) nav.querySelector('[aria-current]')?.focus();
    }
  });
})();
