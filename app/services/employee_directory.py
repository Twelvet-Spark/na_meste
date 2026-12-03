"""People, workplace labels and one real thumbnail URL, without loading face data."""
from collections import defaultdict

from sqlalchemy import func, select

from app.database.models import Employee, EmployeeFace, EmployeeWorkplace, Workplace


def employee_badges(db, people):
    ids = people.with_only_columns(Employee.id)
    thumbnails = (select(EmployeeFace.employee_id, func.min(EmployeeFace.id).label("face_id"))
                  .where(EmployeeFace.employee_id.in_(ids), func.length(EmployeeFace.thumbnail) > 0)
                  .group_by(EmployeeFace.employee_id).subquery())
    rows = db.execute(people.add_columns(thumbnails.c.face_id).outerjoin(
        thumbnails, thumbnails.c.employee_id == Employee.id).order_by(Employee.name, Employee.id)).all()
    places = defaultdict(list)
    if rows:
        for owner, place_id, name, active in db.execute(
            select(EmployeeWorkplace.employee_id, Workplace.id, Workplace.name, Workplace.active)
            .join(Workplace, Workplace.id == EmployeeWorkplace.workplace_id)
            .where(EmployeeWorkplace.employee_id.in_(ids)).order_by(Workplace.name, Workplace.id)
        ):
            places[owner].append({"id": place_id, "name": name, "active": active})
    result = []
    for row in rows:
        person = dict(row._mapping)
        face_id = person.pop("face_id")
        person["workplaces"] = places[person["id"]]
        person["thumbnail_url"] = (f'/api/employees/{person["id"]}/faces/{face_id}/thumbnail'
                                   if face_id is not None else None)
        result.append(person)
    return result
