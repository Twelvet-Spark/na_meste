"""Filtered timesheet/export behavior over real SQLite and native Excel round trips."""
import csv
import io
import sys
import traceback
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from openpyxl import load_workbook
from sqlalchemy.orm import Session
from app.database.models import Employee, EmployeeWorkplace, Workplace
from app.services import attendance_reports
from test_attendance_api import api, get, seed, local, DAY_URL

TESTS = []


def test(fn):
    TESTS.append(fn)
    return fn


def people(engine):
    with Session(engine) as db:
        anna = db.get(Employee, 1)
        anna.first_name, anna.last_name = 'Анна', 'Смирнова'
        db.get(Employee, 2).active = False
        db.add(Employee(id=3, name='=HYPERLINK("https://example.invalid")', active=True,
                        first_name='=USER()', last_name='=NAME()'))
        db.add_all([Workplace(id=1, name='Цех', name_key='цех', active=True),
                    Workplace(id=2, name='=WORKPLACE()', name_key='=workplace()', active=True)])
        db.flush()
        db.add_all([EmployeeWorkplace(employee_id=1, workplace_id=1),
                    EmployeeWorkplace(employee_id=1, workplace_id=2),
                    EmployeeWorkplace(employee_id=2, workplace_id=2),
                    EmployeeWorkplace(employee_id=3, workplace_id=1)])
        db.commit()


def six_hours(engine, days_ago=0):
    start = local(9) - timedelta(days=days_ago)
    seed(engine, 1, 1, start, start + timedelta(hours=3))
    seed(engine, 1, 2, start + timedelta(hours=6), start + timedelta(hours=9))


def excel(client, query):
    code, headers, body = client.request('GET', '/api/attendance/report.xlsx?' + query)
    assert code == 200, (code, body)
    assert headers[b'content-type'].startswith(b'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')
    assert b'.xlsx' in headers[b'content-disposition']
    return load_workbook(io.BytesIO(body), data_only=False)


@test
def workplace_selects_employees_without_losing_their_other_camera_hours_or_duplicating_memberships():
    with api() as (client, engine):
        people(engine)
        six_hours(engine)
        seed(engine, 2, 1, local(9), local(10))
        report = get(client, f'/api/attendance/report?{DAY_URL}&workplace_id=1')
        assert {e['id'] for e in report['employees']} == {1, 3}
        assert [(row['employee_id'], row['worked_ms']) for row in report['rows']] == [(1, 21600000)]
        assert report['totals'][0]['worked_ms'] == 21600000
        second = get(client, f'/api/attendance/report?{DAY_URL}&workplace_id=2&employee_status=ACTIVE')
        assert [e['id'] for e in second['employees']] == [1]
        assert second['totals'][0]['worked_ms'] == 21600000
        empty = get(client, f'/api/attendance/report?{DAY_URL}&workplace_id=1&employee_id=2')
        assert not empty['employees'] and not empty['rows']


@test
def employee_status_and_workplace_filters_apply_to_csv_and_reject_bad_values():
    with api() as (client, engine):
        people(engine)
        six_hours(engine)
        seed(engine, 2, 1, local(9), local(10))
        report = get(client, f'/api/attendance/report?{DAY_URL}&employee_status=INACTIVE')
        assert [e['id'] for e in report['employees']] == [2]
        assert [row['employee_id'] for row in report['rows']] == [2]
        code, _h, body = client.request('GET', f'/api/attendance/report.csv?{DAY_URL}&employee_status=INACTIVE')
        assert code == 200
        text = body.decode('utf-8-sig')
        assert 'Борис' in text and 'Анна' not in text
        get(client, f'/api/attendance/report?{DAY_URL}&employee_status=invalid', 422)
        get(client, f'/api/attendance/report?{DAY_URL}&workplace_id=999', 404)


@test
def workbook_has_numeric_daily_hours_thirty_hour_total_and_zero_hour_selected_employee():
    with api() as (client, engine):
        people(engine)
        for days_ago in range(5):
            six_hours(engine, days_ago)
        book = excel(client, 'from_date=2026-03-06&to_date=2026-03-12&workplace_id=1')
        sheet = book['Рабочее время']
        headers = [cell.value for cell in sheet[1]]
        assert headers[:4] == ['Фамилия', 'Имя', 'Сотрудник', 'Рабочие места']
        assert len(headers) == 12 and headers[-1] == 'Итого'
        anna = next(row for row in sheet.iter_rows(min_row=2) if row[0].value == 'Смирнова')
        zero = next(row for row in sheet.iter_rows(min_row=2) if row[0].value == '=NAME()')
        assert anna[1].value == 'Анна'
        assert anna[4].value == timedelta(hours=6)
        assert anna[-1].value == timedelta(hours=30) and anna[-1].number_format == '[h]:mm'
        assert zero[-1].value == timedelta(0)
        assert anna[-2].value is None  # March 12 is in the future, not a worked zero
        assert anna[-3].value == timedelta(0)  # March 11 is today with no sightings
        assert all(cell.data_type == 's' for cell in zero[:3])
        assert anna[3].data_type == 's' and '=WORKPLACE()' in anna[3].value
        assert all(cell.data_type != 'f' for row in sheet for cell in row)
        assert 'Параметры' in book.sheetnames
        book.close()


@test
def appearance_only_export_has_zero_hours_and_keeps_the_legacy_full_name():
    with api() as (client, engine):
        people(engine)
        seed(engine, 2, 1, local(9), local(10), face=False)
        book = excel(client, DAY_URL + '&employee_id=2')
        sheet = book['Рабочее время']
        assert sheet['C2'].value == 'Борис'
        assert sheet['A2'].value is None and sheet['B2'].value is None
        assert sheet['E2'].value == timedelta(0)
        assert sheet['F2'].value == timedelta(0)
        book.close()
        book = excel(client, DAY_URL + '&workplace_id=1&employee_id=2')
        assert book['Рабочее время'].max_row == 1
        book.close()


@test
def long_exports_keep_early_and_late_rows_monthly_totals_and_formula_like_names():
    with api() as (client, engine):
        people(engine)
        earliest = local(9) - timedelta(days=1096)
        seed(engine, 3, 1, earliest, earliest + timedelta(hours=1))
        six_hours(engine, days_ago=10)
        six_hours(engine)
        query = 'from_date=2023-03-10&to_date=2026-04-01'
        book = excel(client, query)
        try:
            assert book.sheetnames == ['По месяцам', 'По дням', 'Параметры']
            sheet = book['По месяцам']
            headers = [cell.value for cell in sheet[1]]
            assert headers[4] == '2023-03' and headers[-2:] == ['2026-04', 'Итого']
            anna = next(row for row in sheet.iter_rows(min_row=2) if row[2].value == 'Анна')
            formula = next(row for row in sheet.iter_rows(min_row=2) if row[0].value == '=NAME()')
            assert anna[headers.index('2026-02')].value == anna[headers.index('2026-03')].value == timedelta(hours=6)
            assert anna[-2].value is None and anna[-1].value == timedelta(hours=12)
            assert anna[3].data_type == 's' and '=WORKPLACE()' in anna[3].value
            assert all(cell.data_type == 's' for cell in formula[:3])
            assert formula[4].value == formula[-1].value == timedelta(hours=1)
            assert formula[-1].number_format == '[h]:mm'

            daily = book['По дням']
            worked = []
            for day, employee, _id, hours in daily.iter_rows(min_row=2):
                assert employee.data_type == 's'
                if hours.value:
                    assert hours.number_format == '[h]:mm'
                    worked.append((day.value.strftime('%Y-%m-%d'), employee.value, hours.value))
                if day.value == datetime(2026, 4, 1):
                    assert hours.value is None
            assert worked == [('2023-03-10', formula[2].value, timedelta(hours=1)),
                              ('2026-02-28', 'Анна', timedelta(hours=6)),
                              ('2026-03-10', 'Анна', timedelta(hours=6))]
            assert daily.max_row == 1 + ((datetime(2026, 4, 1) - datetime(2023, 3, 10)).days + 1) * 3
        finally:
            book.close()

        code, _headers, body = client.request('GET', '/api/attendance/report.csv?' + query)
        assert code == 200
        _, *rows = csv.reader(io.StringIO(body.decode('utf-8-sig')), delimiter=';')
        assert [r[:4] for r in rows] == [
            ['2023-03-10', "'" + formula[2].value, '1:00', '60'],
            ['2026-02-28', 'Анна', '6:00', '360'],
            ['2026-03-10', 'Анна', '6:00', '360'],
        ]


@test
def excel_continues_daily_rows_on_another_sheet_instead_of_dropping_them():
    with api() as (client, engine):
        seed(engine, start=local(9), end=local(10))
        with patch.object(attendance_reports, 'EXCEL_MAX_ROWS', 40, create=True):
            book = excel(client, 'from_date=2026-01-01&to_date=2026-03-10&employee_id=1')
        try:
            assert book.sheetnames == ['По месяцам', 'По дням', 'По дням 2', 'Параметры']
            first, second = book['По дням'], book['По дням 2']
            assert first.max_row == 40 and second.max_row == 31
            assert [cell.value for cell in first[1]] == [cell.value for cell in second[1]]
            assert first['A40'].value == datetime(2026, 2, 8)
            assert second['A2'].value == datetime(2026, 2, 9)
            assert second['A31'].value == datetime(2026, 3, 10) and second['D31'].value == timedelta(hours=1)
        finally:
            book.close()


@test
def longest_allowed_excel_range_uses_month_columns_well_below_excel_limit():
    with api() as (client, _engine):
        book = excel(client, 'from_date=2006-03-11&to_date=2026-03-10&employee_status=INACTIVE')
        try:
            sheet = book['По месяцам']
            assert sheet.max_column == 246 < 16_384
            assert sheet['E1'].value == '2006-03'
            assert sheet.cell(1, sheet.max_column - 1).value == '2026-03'
            assert sheet.cell(1, sheet.max_column).value == 'Итого'
            assert book['По дням'].max_column == 4
        finally:
            book.close()


@test
def monthly_excel_does_not_show_zero_for_a_partially_selected_month_wholly_in_the_future():
    with api(datetime(2026, 3, 10, 12)) as (client, _engine):
        for start, expected in (('2026-03-10', timedelta(0)), ('2026-03-11', None)):
            book = excel(client, f'from_date={start}&to_date=2026-06-30&employee_id=1')
            try:
                sheet = book['По месяцам']
                assert [cell.value for cell in sheet[1][4:]] == ['2026-03', '2026-04', '2026-05', '2026-06', 'Итого']
                assert [cell.value for cell in sheet[2][4:]] == [expected, None, None, None, timedelta(0)]
                assert book['По дням']['D2'].value == expected
            finally:
                book.close()


@test
def excel_preserves_distinct_dates_before_1900_and_native_dates_from_1900():
    with api() as (client, engine):
        start = datetime(1899, 12, 30, 4)
        seed(engine, start=start, end=start + timedelta(hours=1))
        start += timedelta(days=1)
        seed(engine, start=start, end=start + timedelta(hours=2))
        for end in ('1900-01-01', '1900-03-02'):
            book = excel(client, f'from_date=1899-12-30&to_date={end}&employee_id=1')
            try:
                if end == '1900-01-01':
                    sheet = book['Рабочее время']
                    dates, durations = sheet[1][4:7], sheet[2][4:7]
                else:
                    sheet = book['По дням']
                    dates = [sheet[f'A{row}'] for row in (2, 3, 4)]
                    durations = [sheet[f'D{row}'] for row in (2, 3, 4)]
                assert [cell.value for cell in dates] == ['1899-12-30', '1899-12-31', datetime(1900, 1, 1)]
                assert [cell.data_type for cell in dates] == ['s', 's', 'd']
                assert [cell.value for cell in durations] == [timedelta(hours=1), timedelta(hours=2), timedelta(0)]
            finally:
                book.close()


if __name__ == '__main__':
    failures = 0
    for case in TESTS:
        try:
            case()
            print(f'PASS {case.__name__}')
        except Exception:
            failures += 1
            print(f'FAIL {case.__name__}')
            traceback.print_exc()
    print(f'{len(TESTS)-failures}/{len(TESTS)} passed')
    raise SystemExit(bool(failures))
