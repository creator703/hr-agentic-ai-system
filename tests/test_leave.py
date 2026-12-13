from datetime import date

import pytest

from database import db
from services import operations as ops
from tests.conftest import employee_id

# Frozen "today" is Tuesday 2026-11-17. Monday 2026-11-23 is the next Monday.
MON, WED = "2026-11-23", "2026-11-25"


def test_working_days_exclude_weekends_and_holidays():
    assert ops.working_days_between(date(2026, 11, 20), date(2026, 11, 23)) == 2  # Fri..Mon
    assert ops.working_days_between(date(2026, 11, 20), date(2026, 11, 23), {"2026-11-23"}) == 1
    assert ops.working_days_between(date(2026, 11, 21), date(2026, 11, 22)) == 0  # weekend only


def test_request_balance_and_reservation(employee):
    result = ops.create_leave_request(employee, MON, WED, "Family event")
    assert result["working_days"] == 3
    balance = ops.get_leave_balance(employee)
    assert balance["approved_days_used"] == 0 and balance["pending_days"] == 3
    assert balance["available_days"] == 9 and balance["remaining_days"] == 12


def test_weekend_only_request_rejected(employee):
    with pytest.raises(ValueError, match="no working days"):
        ops.create_leave_request(employee, "2026-11-21", "2026-11-22", "Weekend")


def test_request_cannot_exceed_balance(employee):
    with pytest.raises(ValueError, match="Insufficient leave balance"):
        ops.create_leave_request(employee, MON, "2026-12-14", "Long trip")  # 16 working days


def test_overlap_and_past_dates_rejected(employee):
    ops.create_leave_request(employee, MON, WED, "One")
    with pytest.raises(ValueError, match="overlapping"):
        ops.create_leave_request(employee, WED, "2026-11-26", "Two")
    with pytest.raises(ValueError, match="past"):
        ops.create_leave_request(employee, "2026-11-10", "2026-11-11", "Old")


def test_managers_and_admins_can_submit_leave(manager, admin):
    assert ops.create_leave_request(manager, MON, MON, "Dentist")["status"] == "Pending"
    assert ops.create_leave_request(admin, MON, MON, "Personal")["status"] == "Pending"


def test_cross_year_balance_is_per_year(employee):
    ops.create_leave_request(employee, "2026-12-28", "2027-01-01", "Year end")  # 4 days + 1 day
    assert ops.get_leave_balance(employee, year=2026)["pending_days"] == 4
    assert ops.get_leave_balance(employee, year=2027)["pending_days"] == 1


def test_holiday_is_not_deducted(employee, admin):
    ops.add_holiday(admin, MON, "Local holiday")
    assert ops.create_leave_request(employee, MON, WED, "Trip")["working_days"] == 2


def _pending_id(employee_name):
    emp = employee_id(employee_name)
    with db.get_conn() as c:
        return c.execute("SELECT id FROM leave_requests WHERE employee_id=? AND status='Pending'",
                         (emp,)).fetchone()["id"]


def test_manager_decides_and_decider_is_recorded_for_both_outcomes(manager, employee):
    first = ops.create_leave_request(employee, MON, MON, "A")["request_id"]
    second = ops.create_leave_request(employee, WED, WED, "B")["request_id"]
    ops.decide_leave(manager, first, "Approved", "Enjoy")
    ops.decide_leave(manager, second, "Rejected", "Busy week")
    rows = {r["id"]: r for r in ops.list_leave_requests(manager)}
    assert rows[first]["status"] == "Approved" and rows[first]["approved_by"] == "Rahul Menon"
    assert rows[second]["status"] == "Rejected" and rows[second]["decided_by"] == "Rahul Menon"
    assert rows[second]["approved_by"] is None
    assert ops.get_leave_balance(employee)["approved_days_used"] == 1


def test_employee_cannot_decide(employee):
    with pytest.raises(PermissionError):
        ops.decide_leave(employee, 1, "Approved")


def test_manager_cannot_decide_own_request(manager):
    own = ops.create_leave_request(manager, MON, MON, "Mine")["request_id"]
    with pytest.raises(PermissionError, match="your own"):
        ops.decide_leave(manager, own, "Approved")


def test_admin_decides_only_manager_requests(admin, manager, employee):
    manager_req = ops.create_leave_request(manager, MON, MON, "Mine")["request_id"]
    employee_req = ops.create_leave_request(employee, MON, MON, "Hers")["request_id"]
    assert ops.decide_leave(admin, manager_req, "Approved")["status"] == "Approved"
    with pytest.raises(PermissionError, match="managers"):
        ops.decide_leave(admin, employee_req, "Approved")


def test_cannot_decide_twice(manager, employee):
    rid = ops.create_leave_request(employee, MON, MON, "A")["request_id"]
    ops.decide_leave(manager, rid, "Approved")
    with pytest.raises(ValueError, match="no longer pending"):
        ops.decide_leave(manager, rid, "Rejected")


def test_approval_blocked_when_allowance_shrunk(manager, employee):
    rid = ops.create_leave_request(employee, MON, WED, "Trip")["request_id"]
    with db.get_conn() as c:
        c.execute("UPDATE employees SET annual_leave_days=2 WHERE id=?", (employee["employee_id"],))
    with pytest.raises(ValueError, match="exceed"):
        ops.decide_leave(manager, rid, "Approved")


def test_dry_run_does_not_change_anything(manager, employee):
    rid = ops.create_leave_request(employee, MON, MON, "A")["request_id"]
    info = ops.decide_leave(manager, rid, "Approved", dry_run=True)
    assert info["employee"] == "Asha Nair"
    assert ops.list_leave_requests(manager, "Pending")[0]["id"] == rid


def test_leave_conflict_risk_rises_after_teammate_approved(manager):
    dev, sara = _pending_id("Dev Patel"), _pending_id("Sara Thomas")
    before = ops.leave_conflicts(manager, dev)
    assert before["department_size"] == 3 and before["risk"] == "Low"
    assert [o["full_name"] for o in before["overlapping"]] == ["Sara Thomas"]
    ops.decide_leave(manager, sara, "Approved")
    after = ops.leave_conflicts(manager, dev)
    assert after["risk"] == "High" and after["people_off_if_approved"] == 2


def test_leave_conflicts_are_staff_only(employee):
    with pytest.raises(PermissionError):
        ops.leave_conflicts(employee, 1)
