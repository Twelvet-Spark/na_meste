// Parse and group civil dates in UTC only as an arithmetic device, not as instants.
(() => {
  'use strict';
  const parseDay = (date) => new Date(`${date}T00:00:00Z`);
  const isoDay = (date) => date.toISOString().slice(0, 10);
  function shiftDay(date, days) {
    const shifted = parseDay(date);
    shifted.setUTCDate(shifted.getUTCDate() + days);
    return isoDay(shifted);
  }
  function monthEnd(month, length = 1) {
    const date = parseDay(`${month}-01`);
    date.setUTCMonth(date.getUTCMonth() + length, 0);
    return isoDay(date);
  }
  function period(today, name) {
    if (name === 'week') {
      const start = shiftDay(today, -((parseDay(today).getUTCDay() + 6) % 7));
      return [start, shiftDay(start, 6)];
    }
    const year = today.slice(0, 4);
    const month = Number(today.slice(5, 7));
    const first = name === 'year' ? 1 : name === 'quarter' ? Math.floor((month - 1) / 3) * 3 + 1 : month;
    const start = `${year}-${String(first).padStart(2, '0')}`;
    return [`${start}-01`, monthEnd(start, name === 'year' ? 12 : name === 'quarter' ? 3 : 1)];
  }
  function duration(ms) {
    const minutes = Math.floor(ms / 60000);
    return `${Math.floor(minutes / 60)}:${String(minutes % 60).padStart(2, '0')}`;
  }
  const clock = (iso) => iso ? iso.slice(11, 16) : '—';
  const shortDate = (date) => date.slice(0, 10).split('-').reverse().join('.');
  const monthFormat = new Intl.DateTimeFormat('ru-RU', { month: 'long', year: 'numeric', timeZone: 'UTC' });
  const monthLabel = (month) => monthFormat.format(parseDay(`${month}-01`));
  window.WorkTime = { shiftDay, monthEnd, period, duration, clock, shortDate, monthLabel };
})();
