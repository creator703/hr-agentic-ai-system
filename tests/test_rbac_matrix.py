"""Role x operation permission matrix. These tests are the 'no data leak' guarantee."""
import pytest

from database import db
from services import operations as ops
from tests.conftest import employee_id

STAFF_ONLY_CALLS = {
    "create_project": lambda u: ops.create_project_with_assignments(
        u, "X", [{"employee_id": employee_id("Asha Nair"), "full_name": "Asha Nair"}], dry_run=True),
    "update_project": lambda u: ops.update_project(u, 1, "In Progress", 10),
    "create_task": lambda u: ops.create_task(u, 1, "T"),
    "create_client": lambda u: ops.create_client(u, "Acme"),
    "assign_employee": lambda u: ops.assign_employee_to_project(u, 1, employee_id("Dev Patel")),
    "update_feedback": lambda u: ops.update_feedback_status(u, 1, "Resolved"),
    "briefing": lambda u: ops.manager_briefing_data(u),
}


@pytest.mark.parametrize("name", STAFF_ONLY_CALLS)
def test_staff_only_operations_denied_for_employees(name, employee):
    with pytest.raises(PermissionError):
        STAFF_ONLY_CALLS[name](employee)


@pytest.mark.parametrize("name", ["create_project", "create_client", "briefing", "update_feedback"])
def test_staff_only_operations_allowed_for_staff(name, manager, admin):
    STAFF_ONLY_CALLS[name](manager)
    STAFF_ONLY_CALLS[name](admin)


@pytest.mark.parametrize("call", [
    lambda u: ops.add_employee(u, "New Person", "n@x.com", "Ops", "Exec", "2026-01-01"),
    lambda u: ops.revoke_employee_access(u, 1),
    lambda u: ops.reset_employee_password(u, 1),
    lambda u: ops.add_holiday(u, "2026-12-25", "Christmas"),
])
def test_admin_only_operations(call, manager, employee):
    with pytest.raises(PermissionError):
        call(manager)
    with pytest.raises(PermissionError):
        call(employee)


def test_employee_cannot_read_other_employees(employee):
    other = employee_id("Dev Patel")
    with pytest.raises(PermissionError):
        ops.get_employee_details(employee, other)
    with pytest.raises(PermissionError):
        ops.get_leave_balance(employee, other)
    with pytest.raises(PermissionError):
        ops.attendance_records(employee, other)
    assert [e["full_name"] for e in ops.list_employees(employee)] == ["Asha Nair"]


def test_employee_sees_only_own_data(employee):
    for row in ops.list_leave_requests(employee) + ops.list_feedback(employee):
        assert row["employee_id"] == employee["employee_id"]
    for project in ops.list_projects(employee):
        assert "Asha Nair" in project["assignees"]
    assert {c["name"] for c in ops.list_clients(employee)} == {"Northstar Labs"}


def test_employee_task_visibility_and_update_scope(employee, manager):
    visible = {t["title"] for t in ops.list_tasks(employee)}
    assert "Fix data-sync bug" not in visible  # belongs to a project Asha is not on
    own_task = next(t for t in ops.list_tasks(employee) if t["assigned_employee_id"] == employee["employee_id"])
    assert ops.update_task_status(employee, own_task["id"], "In Progress")["status"] == "In Progress"
    other = next(t for t in ops.list_tasks(manager) if t["title"] == "Fix data-sync bug")
    with pytest.raises(PermissionError):
        ops.update_task_status(employee, other["id"], "Done")


def test_unlinked_employee_account_fails_closed(orphan):
    """Regression: previously an Employee with no profile could read everyone's data."""
    other = employee_id("Rahul Menon")
    calls = [
        lambda: ops.attendance_records(orphan), lambda: ops.attendance_records(orphan, other),
        lambda: ops.get_employee_details(orphan, other), lambda: ops.get_leave_balance(orphan, other),
        lambda: ops.list_projects(orphan), lambda: ops.list_tasks(orphan), lambda: ops.list_clients(orphan),
        lambda: ops.list_feedback(orphan), lambda: ops.list_leave_requests(orphan),
        lambda: ops.list_employees(orphan), lambda: ops.dashboard_stats(orphan),
        lambda: ops.attendance_today(orphan),
    ]
    for call in calls:
        with pytest.raises(PermissionError):
            call()


def test_email_drafts_are_private_even_from_admins(manager, admin, employee):
    ops.save_email_draft(employee, "team", "Private", "Body")
    assert ops.list_email_drafts(manager) == [] and ops.list_email_drafts(admin) == []
    assert len(ops.list_email_drafts(employee)) == 1


def test_public_user_dict_has_no_password_hash(employee, manager, admin):
    for user in (employee, manager, admin):
        assert "password_hash" not in user


def test_system_profile_excluded_from_headcount_and_assignment_lists(admin, manager):
    names = [e["full_name"] for e in ops.list_employees(manager)]
    assert "Admin" not in names
    assert ops.dashboard_stats(manager)["employees"] == 5
    assert "Admin" in [e["full_name"] for e in ops.list_employees(admin, include_system=True)]
    with db.get_conn() as c:
        admin_profile = c.execute("SELECT id FROM employees WHERE is_system_profile=1").fetchone()["id"]
    with pytest.raises(ValueError, match="not found"):
        ops.create_project_with_assignments(
            manager, "P", [{"employee_id": admin_profile, "full_name": "Admin"}], dry_run=True)
