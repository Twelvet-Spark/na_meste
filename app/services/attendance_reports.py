"""Work-time views built from one caller-owned SQLite read snapshot.

Only face-confirmed segments are loaded and fed to the pure `compute_day`.
"""
import csv
import io
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from itertools import islice
from typing import Literal

from fastapi import HTTPException
from openpyxl import Workbook
from openpyxl.cell import WriteOnlyCell
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
from openpyxl.styles import Font
from openpyxl.utils import get_column_letter
from sqlalchemy import func, literal, select
from sqlalchemy.orm import Session

from app.config import attendance_gaps, settings
from app.database.models import Camera, Employee, EmployeeWorkplace, PresenceSegment, Workplace
from app.services.employee_directory import employee_badges
from app.services.work_time import Mark, compute_day
from app.time_utils import attendance_iso, day_bounds, local_date

ReportGroup = Literal["day", "month", "total"]
MAX_REPORT_DAYS = 7_305
EXCEL_MAX_ROWS = 1_048_576
_EXCEL_DAY_COLUMNS = 62
_DAY = timedelta(days=1)
_MILLISECOND = timedelta(milliseconds=1)


def _face_overlap(lower: datetime, upper: datetime):
    segment = PresenceSegment
    return segment.face_seen.is_(True), segment.started_at < upper, segment.last_seen_at >= lower


def _inputs(db: Session, lower: datetime, upper: datetime, employee_id: int | None = None) -> dict[int, list[Mark]]:
    """Face-confirmed presence segments overlapping [lower, upper), by employee."""
    result: dict[int, list[Mark]] = defaultdict(list)
    segment = PresenceSegment
    query = db.query(segment.employee_id, segment.camera_id, segment.started_at, segment.last_seen_at).filter(
        *_face_overlap(lower, upper))
    if employee_id is not None:
        query = query.filter(segment.employee_id == employee_id)
    for owner, camera_id, start, end in query:
        result[owner].append(Mark(start, end, camera_id))
    return result


def _ms(value: timedelta) -> int:
    return value // _MILLISECOND


def _earlier_presence(db: Session, windows):
    """Segments of each owner ending in [floor, ceiling), newest end first, from one indexed range per owner.

    `windows` maps owner -> (floor, ceiling). The start time is deliberately not filtered in SQL: a long
    overlapping segment ends inside the window, and a predicate on `started_at` would pick a wider index.
    """
    segment = PresenceSegment
    owners = iter(windows.items())
    # Four bound values per owner stay below SQLite's older 999-variable limit.
    while batch := list(islice(owners, 200)):
        probes = [select(literal(owner).label("owner"), literal(floor).label("floor"), literal(ceiling).label("ceiling"))
                  for owner, (floor, ceiling) in batch]
        bounds = probes[0].union_all(*probes[1:]).cte() if len(probes) > 1 else probes[0].cte()
        query = select(segment.employee_id, segment.started_at, segment.last_seen_at).join(
            bounds, segment.employee_id == bounds.c.owner).where(
                segment.face_seen.is_(True), segment.last_seen_at >= bounds.c.floor,
                segment.last_seen_at < bounds.c.ceiling)
        found = defaultdict(list)
        for owner, start, end in db.execute(query):
            found[owner].append((end, start))
        for owner, rows in found.items():
            rows.sort(reverse=True)
            for end, start in rows:
                yield owner, start, end


def _extend_live_starts(db: Session, starts, ceiling: datetime, bridge: timedelta) -> None:
    """Walk back only connected windows; `ceiling` is the first end time already examined for every owner."""
    windows = {owner: (start - _DAY - bridge, ceiling) for owner, start in starts.items()}
    while windows:
        previous = {owner: starts[owner] for owner in windows}
        # Newest end first: once an owner's chain breaks, no older row can reconnect it.
        for owner, start, end in _earlier_presence(db, windows):
            if end >= starts[owner] - bridge and start < starts[owner]:
                starts[owner] = start
        windows = {owner: (starts[owner] - _DAY - bridge, floor) for owner, (floor, _) in windows.items()
                   if starts[owner] < previous[owner] - _DAY}


def active_view(db: Session, as_of: datetime) -> dict:
    """Live, face-confirmed observations for employees who still participate in recognition."""
    lower, upper = day_bounds(local_date(as_of))
    live_gap, _ = attendance_gaps()
    bridge = timedelta(minutes=live_gap)
    threshold = as_of - bridge
    segment = PresenceSegment
    inputs = defaultdict(list)
    # No predicate on started_at: with it SQLite picks the global start index and reads all history. An IN
    # list of active owners lets it walk each owner's (employee_id, last_seen_at) range instead. A row that
    # began after `as_of` (written between taking the clock and the snapshot) is dropped below.
    active_ids = select(Employee.id).where(Employee.active.is_(True))
    query = select(segment.employee_id, segment.camera_id, segment.started_at, segment.last_seen_at).where(
        segment.face_seen.is_(True), segment.last_seen_at >= lower - bridge, segment.employee_id.in_(active_ids))
    for owner, camera_id, start, end in db.execute(query):
        if start <= as_of:
            inputs[owner].append(Mark(start, min(end, as_of), camera_id))
    live = {}
    starts_before_boundary = {}
    camera_ids = set()
    for owner, segments in inputs.items():
        if not any(mark.end >= threshold for mark in segments):
            continue
        # Presence bridges midnight; the timesheet still clips work independently to today.
        earliest = min(mark.start for mark in segments)
        result = compute_day(segments=segments, lower=min(lower, earliest), upper=upper, as_of=as_of,
                             gap_minutes=live_gap)
        session = result.sessions[-1]
        camera_id = result.last_mark.camera_id
        today = (compute_day(segments=segments, lower=lower, upper=upper, as_of=as_of, gap_minutes=live_gap)
                 if earliest < lower else result)
        camera_ids.add(camera_id)
        if session.start < lower:
            starts_before_boundary[owner] = session.start
        live[owner] = {
            "since": attendance_iso(session.start), "last_seen_at": attendance_iso(session.end),
            "last_camera_id": camera_id, "today_ms": _ms(today.worked), "source": "FACE",
        }
    _extend_live_starts(db, starts_before_boundary, lower - bridge, bridge)
    for owner, start in starts_before_boundary.items():
        live[owner]["since"] = attendance_iso(start)
    items = []
    if live:
        cameras = dict(db.execute(select(Camera.id, Camera.name).where(Camera.id.in_(camera_ids))).tuples().all())
        for person in employee_badges(db, select(Employee.id, Employee.name).where(Employee.id.in_(live))):
            owner = person["id"]
            view = live[owner]
            items.append({"employee_id": owner, "employee_name": person["name"], **view,
                          "last_camera_name": cameras.get(view["last_camera_id"]),
                          "workplaces": person["workplaces"], "thumbnail_url": person["thumbnail_url"]})
    return {"as_of": attendance_iso(as_of), "items": items,
            "employee_count": db.scalar(select(func.count()).select_from(Employee).where(Employee.active.is_(True)))}


def _segment_days(db: Session, lower: datetime, days: int, selected_ids, employee_id: int | None):
    """Yield occupied local days in order, retaining only groups not yet counted."""
    segment = PresenceSegment
    query = select(segment.employee_id, segment.started_at, segment.last_seen_at).where(
        *_face_overlap(lower, lower + days * _DAY))
    if employee_id is not None:
        query = query.where(segment.employee_id == employee_id)
    elif selected_ids is not None:
        query = query.where(segment.employee_id.in_(selected_ids))
    query = query.order_by(segment.started_at).execution_options(yield_per=4096)

    pending = defaultdict(lambda: defaultdict(list))
    cursor = 0
    for owner, start, end in db.execute(query):
        first = max(0, (start - lower).days)
        if first > cursor:
            # No later start can touch a day before `first`. Finish it and release its marks.
            for offset in range(cursor, first):
                if (group := pending.pop(offset, None)) is not None:
                    yield offset, group
            cursor = first
        # Last observation is inclusive, even when it is exactly the next midnight.
        last = min(days - 1, (end - lower).days)
        mark = Mark(start, end, None)
        for offset in range(first, last + 1):
            pending[offset][owner].append(mark)
    yield from sorted(pending.items())


@dataclass(slots=True)
class _Total:
    first: datetime
    last: datetime
    worked_ms: int = 0
    days: int = 0

    def as_row(self, employee_id: int, name: str, *, sightings: bool) -> dict:
        row = {"employee_id": employee_id, "employee_name": name, "worked_ms": self.worked_ms, "days": self.days}
        if sightings:
            row.update(first_seen_at=attendance_iso(self.first), last_seen_at=attendance_iso(self.last))
        return row


def _add_total(totals, key, worked_ms: int, first: datetime, last: datetime) -> None:
    # Day groups arrive in chronological order; first/last are already clipped to the day.
    if (total := totals.get(key)) is None:
        total = totals[key] = _Total(first, last)
    total.last = last
    total.worked_ms += worked_ms
    total.days += 1


def build_report(db: Session, from_date: date, to_date: date, employee_id: int | None, as_of: datetime, *,
                 workplace_id: int | None = None, employee_status: str = "ALL", group: ReportGroup = "day") -> dict:
    days = (to_date - from_date).days + 1
    if not 1 <= days <= MAX_REPORT_DAYS:
        raise HTTPException(422, {
            "code": "REPORT_RANGE_INVALID", "message": f"Укажите период от 1 до {MAX_REPORT_DAYS} дней",
        })
    live_gap, day_gap = attendance_gaps()
    if employee_id is not None and db.scalar(select(Employee.id).where(Employee.id == employee_id)) is None:
        raise HTTPException(404, "Сотрудник не найден")
    if employee_status not in ("ALL", "ACTIVE", "INACTIVE"):
        raise HTTPException(422, "Недопустимый статус сотрудников")
    workplace = db.get(Workplace, workplace_id) if workplace_id is not None else None
    if workplace_id is not None and workplace is None:
        raise HTTPException(404, "Рабочее место не найдено")

    selected = select(Employee.id, Employee.name, Employee.first_name, Employee.last_name, Employee.active)
    if employee_id is not None:
        selected = selected.where(Employee.id == employee_id)
    if employee_status != "ALL":
        selected = selected.where(Employee.active.is_(employee_status == "ACTIVE"))
    if workplace_id is not None:
        selected = selected.where(Employee.id.in_(select(EmployeeWorkplace.employee_id).where(
            EmployeeWorkplace.workplace_id == workplace_id)))
    ids = selected.with_only_columns(Employee.id)
    people = db.execute(selected.order_by(Employee.last_name, Employee.first_name, Employee.name, Employee.id)).all()
    places = defaultdict(list)
    if people:
        for owner, place_id, name in db.query(EmployeeWorkplace.employee_id, Workplace.id, Workplace.name).join(
                Workplace, Workplace.id == EmployeeWorkplace.workplace_id).filter(
                    EmployeeWorkplace.employee_id.in_(ids)).order_by(Workplace.name, Workplace.id):
            places[owner].append({"id": place_id, "name": name})
    employees = [{"id": employee.id, "name": employee.name, "first_name": employee.first_name,
                  "last_name": employee.last_name, "active": employee.active,
                  "workplaces": places[employee.id]} for employee in people]
    names = {employee.id: employee.name for employee in people}
    ranks = {owner: rank for rank, owner in enumerate(sorted(names, key=lambda owner: (names[owner], owner)))}
    rows, totals, monthly = [], {}, {}
    lower = day_bounds(from_date)[0]
    elapsed = min(days, (as_of - lower).days + 1)
    if people and elapsed > 0:
        selected_ids = ids if employee_status != "ALL" or workplace_id is not None else None
        for offset, bucket in _segment_days(db, lower, elapsed, selected_ids, employee_id):
            day_lower = lower + offset * _DAY
            day_upper = day_lower + _DAY
            gap = day_gap if as_of >= day_upper else live_gap
            label = (from_date + timedelta(days=offset)).isoformat() if group != "total" else ""
            if group == "month":
                label = label[:7]
            owners = sorted(bucket, key=ranks.__getitem__) if group == "day" else bucket
            for owner in owners:
                result = compute_day(segments=bucket[owner], lower=day_lower, upper=day_upper, as_of=as_of,
                                     gap_minutes=gap)
                if result.first is None:
                    continue
                worked_ms = _ms(result.worked)
                _add_total(totals, owner, worked_ms, result.first, result.last)
                if group == "day":
                    rows.append({
                        "date": label, "employee_id": owner, "employee_name": names[owner],
                        "worked_ms": worked_ms, "first_seen_at": attendance_iso(result.first),
                        "last_seen_at": attendance_iso(result.last), "sessions": len(result.sessions),
                        "method": result.method, "face_seen": True,
                    })
                elif group == "month":
                    _add_total(monthly, (label, owner), worked_ms, result.first, result.last)
    summary = [totals[owner].as_row(owner, names[owner], sightings=group != "day")
               for owner in sorted(totals, key=ranks.__getitem__)]
    if group == "total":
        rows = summary
    elif group == "month":
        rows = [{"month": month, **monthly[month, owner].as_row(owner, names[owner], sightings=True)}
                for month, owner in sorted(monthly, key=lambda key: (key[0], ranks[key[1]]))]
    return {"from_date": from_date.isoformat(), "to_date": to_date.isoformat(),
            "utc_offset_minutes": settings.attendance_utc_offset_minutes, "as_of": attendance_iso(as_of),
            "live_gap_minutes": live_gap, "day_gap_minutes": day_gap,
            "employees": employees,
            "filters": {"employee_id": employee_id, "workplace_id": workplace_id,
                        "workplace_name": workplace.name if workplace is not None else None,
                        "employee_status": employee_status},
            "rows": rows, "totals": summary}


def _hours_minutes(milliseconds_: int) -> tuple[str, int]:
    minutes = max(0, milliseconds_) // 60000
    return f"{minutes // 60}:{minutes % 60:02d}", minutes


def _csv_text(value: str) -> str:
    # Keep leading formula operators and spreadsheet control characters literal.
    return "'" + value if value.startswith(("=", "+", "-", "@", "\t", "\r", "\n")) else value


def report_csv(report: dict) -> bytes:
    """Serialize the same materialized report; never recalculate export totals."""
    output = io.StringIO(newline="")
    writer = csv.writer(output, delimiter=";", quoting=csv.QUOTE_ALL)
    writer.writerow(("Дата", "Сотрудник", "Отработано (ч:мм)", "Минут", "Первое появление",
                     "Последнее появление", "Сессий", "Расчёт", "Примечания"))
    for row in report["rows"]:
        hours, minutes = _hours_minutes(row["worked_ms"])
        writer.writerow((row["date"], _csv_text(row["employee_name"]), hours, minutes,
                         row["first_seen_at"][11:16], row["last_seen_at"][11:16], row["sessions"],
                         "Итог дня" if row["method"] == "FINAL" else "День идёт", ""))
    return output.getvalue().encode("utf-8-sig")


def _month_labels(lower: date, upper: date):
    for month in range(lower.year * 12 + lower.month - 1, upper.year * 12 + upper.month):
        year, index = divmod(month, 12)
        yield f"{year:04d}-{index + 1:02d}"


def _daily_excel_rows(dates, employees, observations, today: str):
    employees = sorted(employees, key=lambda employee: (employee["name"], employee["id"]))
    observations = iter(observations)
    observed = next(observations, None)
    zero = timedelta(0)
    for day in dates:
        label = day.isoformat()
        empty = None if label > today else zero
        for employee in employees:
            owner = employee["id"]
            duration = empty
            if observed is not None and observed["date"] == label and observed["employee_id"] == owner:
                duration = timedelta(milliseconds=observed["worked_ms"]) if observed["worked_ms"] else zero
                observed = next(observations, None)
            yield day, employee["name"], owner, duration


def report_xlsx(report: dict) -> bytes:
    """Stream a short daily matrix or a monthly matrix with daily detail; count nothing again."""
    book = Workbook(write_only=True)
    lower, upper = date.fromisoformat(report["from_date"]), date.fromisoformat(report["to_date"])
    days = (upper - lower).days + 1
    today = report["as_of"][:10]
    bold = Font(bold=True)

    def cell(target, value, *, header=False):
        if value is None:
            return None
        if isinstance(value, date) and value.year < 1900:
            # Excel's date system cannot represent these dates reliably.
            value = value.isoformat()
        if isinstance(value, str):
            value = ILLEGAL_CHARACTERS_RE.sub("", value).replace("\ufffe", "").replace("\uffff", "")
        result = WriteOnlyCell(target, value=value)
        if isinstance(value, str):
            # Do not turn employee/workplace names into formulas or Excel error cells.
            result.data_type = "s"
        elif isinstance(value, timedelta):
            result.number_format = "[h]:mm"
        elif isinstance(value, date):
            result.number_format = "dd.mm.yyyy"
        if header:
            result.font = bold
        return result

    def table(title, headers, rows, freeze, widths):
        def start_sheet(name):
            sheet = book.create_sheet(name)
            sheet.freeze_panes = freeze
            for index in range(1, len(headers) + 1):
                sheet.column_dimensions[get_column_letter(index)].width = widths[index - 1] if index <= len(widths) else 13
            sheet.print_options.horizontalCentered = True
            sheet.sheet_properties.pageSetUpPr.fitToPage = True
            sheet.page_setup.orientation = "landscape"
            sheet.page_setup.fitToWidth, sheet.page_setup.fitToHeight = 1, 0
            sheet.print_title_rows = "1:1"
            sheet.append([cell(sheet, value, header=True) for value in headers])
            return sheet

        last_column = get_column_letter(len(headers))
        sheet = start_sheet(title)
        page = row_count = 1
        for values in rows:
            if row_count == EXCEL_MAX_ROWS:
                sheet.auto_filter.ref = f"A1:{last_column}{row_count}"
                sheet.close()
                page += 1
                sheet = start_sheet(f"{title} {page}")
                row_count = 1
            sheet.append([cell(sheet, value) for value in values])
            row_count += 1
        sheet.auto_filter.ref = f"A1:{last_column}{row_count}"
        sheet.close()

    long_range = days > _EXCEL_DAY_COLUMNS
    if long_range:
        columns = list(_month_labels(lower, upper))
        first_selected = report["from_date"]
        visible_labels = [label if max(first_selected, f"{label}-01") <= today else None for label in columns]
        counted = defaultdict(int)
        for row in report["rows"]:
            counted[row["employee_id"], row["date"][:7]] += row["worked_ms"]
    else:
        columns = [lower + timedelta(days=offset) for offset in range(days)]
        visible_labels = [label if label <= today else None for label in map(date.isoformat, columns)]
        counted = {(row["employee_id"], row["date"]): row["worked_ms"] for row in report["rows"]}
    totals = {row["employee_id"]: row["worked_ms"] for row in report["totals"]}
    zero = timedelta(0)

    def matrix_rows():
        for employee in report["employees"]:
            owner = employee["id"]
            values = [employee["last_name"] or "", employee["first_name"] or "", employee["name"],
                      ", ".join(place["name"] for place in employee["workplaces"])]
            values.extend((timedelta(milliseconds=ms) if (ms := counted.get((owner, label))) else zero)
                          if label is not None else None for label in visible_labels)
            values.append(timedelta(milliseconds=totals.get(owner, 0)))
            yield values

    headers = ["Фамилия", "Имя", "Сотрудник", "Рабочие места", *columns, "Итого"]
    table("По месяцам" if long_range else "Рабочее время", headers, matrix_rows(), "E2", (26, 26, 26, 26))
    if long_range:
        dates = (lower + timedelta(days=offset) for offset in range(days))
        table("По дням", ["Дата", "Сотрудник", "Сотрудник ID", "Отработано"],
              _daily_excel_rows(dates, report["employees"], report["rows"], today), "C2", (13, 26, 16))

    metadata = book.create_sheet("Параметры")
    metadata.column_dimensions["A"].width = 32
    metadata.column_dimensions["B"].width = 100
    info = [
        ("Период с", report["from_date"]), ("Период по", report["to_date"]), ("На момент", report["as_of"]),
        ("Смещение UTC, мин", report["utc_offset_minutes"]),
        ("Текущий перерыв, мин", report["live_gap_minutes"]), ("Итоговый перерыв, мин", report["day_gap_minutes"]),
        ("Рабочее место", report["filters"]["workplace_name"] or "Все"),
        ("Статус сотрудников", report["filters"]["employee_status"]),
        ("Сотрудник ID", report["filters"]["employee_id"] or "Все"),
        ("Правило отбора", "Рабочее место отбирает сотрудников; учитываются все их посчитанные часы."),
        ("Текущий день", "Предварительный расчёт «День идёт»; будущие даты пустые, отсутствие появлений — 0."),
        ("Суммы", "Числа — интервалы Excel [h]:mm; итог может превышать 24 часа."),
    ]
    for key, value in info:
        metadata.append([cell(metadata, key), cell(metadata, value)])
    output = io.BytesIO()
    book.save(output)
    return output.getvalue()


def timeline(db: Session, employee_id: int, day: date, as_of: datetime) -> dict:
    employee = db.get(Employee, employee_id)
    if employee is None:
        raise HTTPException(404, "Сотрудник не найден")
    lower, upper = day_bounds(day)
    cameras = {row.id: row.name for row in db.query(Camera.id, Camera.name)}
    segments = _inputs(db, lower, upper, employee_id).get(employee_id, [])
    result = compute_day(segments=segments, lower=lower, upper=upper, as_of=as_of)
    return {"date": day.isoformat(), "method": result.method, "worked_ms": _ms(result.worked),
            "sessions": [{"started_at": attendance_iso(s.start), "ended_at": attendance_iso(s.end)}
                         for s in result.sessions],
            "segments": [{"camera_id": m.camera_id, "camera_name": cameras.get(m.camera_id),
                          "started_at": attendance_iso(m.start), "last_seen_at": attendance_iso(m.end),
                          "face_seen": True}
                         for m in sorted(segments, key=lambda m: (m.start, m.end))]}


