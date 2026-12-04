const decisions = { '1': 'EMPLOYEE', '2': 'NON_EMPLOYEE', '3': 'SKIPPED' };

export function cameraChoices(cameras) {
  return cameras.map((camera) => {
    const source = { camera_id: camera.id, incarnation: camera.incarnation, source_revision: camera.attendance?.source_revision };
    const reason = !camera.enabled ? 'Камера выключена' : !camera.profile?.ai_enabled ? 'AI выключен'
      : !Number.isSafeInteger(source.camera_id) || !source.incarnation || !Number.isSafeInteger(source.source_revision)
        ? 'Источник недоступен' : '';
    return { source, reason, name: camera.name, key: JSON.stringify(Object.values(source)) };
  });
}

export function createSessionAttempt(draft, previous, newId) {
  const fingerprint = JSON.stringify(draft);
  return previous?.fingerprint === fingerprint ? previous : { fingerprint, payload: { ...draft, request_id: newId() } };
}

export function createSessionReads() {
  let current;
  const cancel = () => {
    current?.abort();
    current = null;
  };
  return {
    cancel,
    pending: () => Boolean(current),
    async run(fetch, apply) {
      cancel();
      const read = current = new AbortController();
      try {
        const result = await fetch(read.signal);
        if (!read.signal.aborted) apply(result);
      } catch (error) {
        if (!read.signal.aborted) throw error;
      } finally {
        if (current === read) current = null;
      }
    },
  };
}

export function groupQuery(filters, cursor, groupId) {
  const query = new URLSearchParams();
  for (const [key, value] of Object.entries(filters)) if (value) query.set(key, value);
  if (groupId) query.set('group_id', groupId);
  else if (cursor) query.set('cursor', cursor);
  query.set('limit', groupId ? '1' : '20');
  return query;
}

export function createLabelAttempt({ groupId, samples, selected, available, decision, employeeId, activeEmployees }, newId) {
  if (!groupId || !Object.values(decisions).includes(decision)) return null;
  const employee = decision === 'EMPLOYEE' ? activeEmployees.get(employeeId) : null;
  if (decision === 'EMPLOYEE' && !employee) return null;
  const rows = [];
  for (const { id, label_revision, promoted } of samples) {
    if (!promoted && available.has(id) && selected.includes(id)) rows.push({ id, label_revision });
  }
  if (!rows.length) return null;
  return {
    request_id: newId(), group_id: groupId, samples: rows, decision,
    ...(employee && { employee_id: employee.id, employee_created_at: employee.created_at }),
  };
}

export function labelShortcut(event, dialogOpen) {
  if (dialogOpen || event.altKey || event.ctrlKey || event.metaKey || event.shiftKey || event.repeat || event.isComposing
      || event.target.closest('input, select, textarea, [contenteditable], dialog')) return null;
  return Object.hasOwn(decisions, event.key) ? decisions[event.key] : null;
}

export function labelChangeCount(samples, payload) {
  let changed = 0;
  const employee = payload.employee_id ?? null;
  for (const sample of samples) {
    if ((sample.decision !== payload.decision || sample.labeled_employee_id !== employee)
        && payload.samples.some(({ id }) => id === sample.id)) changed++;
  }
  return changed;
}
