import pytest

from database import db
from services import operations as ops
from tests.conftest import employee_id


def _assignee(name):
    return {"employee_id": employee_id(name), "full_name": name}


def test_create_project_is_atomic_and_validated(manager):
    created = ops.create_project_with_assignments(
        manager, "Website", [_assignee("Asha Nair"), _assignee("Dev Patel")], "Revamp", "2026-12-31")
    assert [e["full_name"] for e in created["assigned_employees"]] == ["Asha Nair", "Dev Patel"]
    with pytest.raises(ValueError, match="belongs to"):
        ops.create_project_with_assignments(
            manager, "Bad", [{"employee_id": employee_id("Asha Nair"), "full_name": "Dev Patel"}])
    with pytest.raises(ValueError, match="not found"):
        ops.create_project_with_assignments(manager, "Bad", [{"employee_id": 999, "full_name": "Nobody"}])
    with pytest.raises(ValueError, match="more than once"):
        ops.create_project_with_assignments(manager, "Bad", [_assignee("Asha Nair")] * 2)
    with pytest.raises(ValueError, match="past"):
        ops.create_project_with_assignments(manager, "Bad", [_assignee("Asha Nair")], deadline="2020-01-01")
    with pytest.raises(ValueError, match="YYYY-MM-DD"):
        ops.create_project_with_assignments(manager, "Bad", [_assignee("Asha Nair")], deadline="tomorrow")
    with db.get_conn() as c:  # failed attempts left nothing behind
        assert c.execute("SELECT COUNT(*) FROM projects WHERE name='Bad'").fetchone()[0] == 0


def test_dry_run_creates_nothing(manager):
    ops.create_project_with_assignments(manager, "Ghost", [_assignee("Asha Nair")], dry_run=True)
    assert all(p["name"] != "Ghost" for p in ops.list_projects(manager))


def test_ui_project_without_assignees_and_with_client(manager):
    with db.get_conn() as c:
        client = c.execute("SELECT id FROM clients ORDER BY id").fetchone()["id"]
    created = ops.add_project(manager, "Solo", client, "desc", "2026-12-31")
    assert created["project_id"]
    with pytest.raises(ValueError, match="Client not found"):
        ops.add_project(manager, "Solo2", 999, "desc", "2026-12-31")


def test_assign_employee_and_task_rules(manager):
    pid = ops.add_project(manager, "Tasks", None, "", "2026-12-31")["project_id"]
    dev = employee_id("Dev Patel")
    with pytest.raises(ValueError, match="Assign the employee"):
        ops.create_task(manager, pid, "Do thing", dev)
    ops.assign_employee_to_project(manager, pid, dev)
    with pytest.raises(ValueError, match="already assigned"):
        ops.assign_employee_to_project(manager, pid, dev)
    task = ops.create_task(manager, pid, "Do thing", dev, "2026-12-01")
    assert ops.update_task_status(manager, task["task_id"], "Done")["status"] == "Done"
    with pytest.raises(ValueError, match="Invalid task status"):
        ops.update_task_status(manager, task["task_id"], "Finished")


def test_overdue_filters(manager):
    overdue_projects = {p["name"] for p in ops.list_projects(manager, overdue_only=True)}
    assert overdue_projects == {"Retail Analytics Dashboard"}
    overdue_tasks = {t["title"] for t in ops.list_tasks(manager, overdue_only=True)}
    assert overdue_tasks == {"Create dashboard wireframe", "Fix data-sync bug"}
    with pytest.raises(ValueError, match="Invalid task status"):
        ops.list_tasks(manager, status="Completed")


def test_project_update_validation(manager):
    pid = ops.list_projects(manager)[0]["id"]
    assert ops.update_project(manager, pid, "Completed", 20)["progress"] == 100
    with pytest.raises(ValueError):
        ops.update_project(manager, pid, "Nope", 10)
    with pytest.raises(ValueError):
        ops.update_project(manager, pid, "In Progress", 101)


def test_attendance_flow_and_today_list(employee, manager):
    ops.attendance_action(employee, "check_in")
    with pytest.raises(ValueError, match="already checked in"):
        ops.attendance_action(employee, "check_in")
    assert [r["full_name"] for r in ops.attendance_today(manager)] == ["Asha Nair"]
    ops.attendance_action(employee, "check_out")
    with pytest.raises(ValueError, match="already checked out"):
        ops.attendance_action(employee, "check_out")
    assert ops.attendance_records(employee)[0]["check_out"].startswith("2026-11-17T12:00")  # frozen clock


def test_feedback_validation_and_status(employee, manager):
    with pytest.raises(ValueError, match="category"):
        ops.save_feedback(employee, "Rant", "text")
    fid = ops.save_feedback(employee, "Suggestion", "More coffee")["feedback_id"]
    assert ops.update_feedback_status(manager, fid, "Resolved")["status"] == "Resolved"


def test_dashboard_and_briefing(manager):
    stats = ops.dashboard_stats(manager)
    assert stats["overdue_projects"] == 1 and stats["pending_leaves"] == 2
    briefing = ops.manager_briefing_data(manager)
    assert briefing["working_day"] is True
    assert {r["full_name"] for r in briefing["pending_leaves"]} == {"Dev Patel", "Sara Thomas"}
    assert "Asha Nair" in briefing["not_checked_in_today"]


def test_migration_from_v1_database(tmp_path, frozen_time):
    """A database created by the original version upgrades in place without data loss."""
    import sqlite3
    from unittest.mock import patch
    path = tmp_path / "old.db"
    old = sqlite3.connect(path)
    old.executescript("""
        CREATE TABLE users (id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL, role TEXT NOT NULL, employee_id INTEGER,
            active INTEGER NOT NULL DEFAULT 1, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
        CREATE TABLE employees (id INTEGER PRIMARY KEY AUTOINCREMENT, full_name TEXT NOT NULL, email TEXT,
            department TEXT, designation TEXT, joining_date TEXT, annual_leave_days INTEGER NOT NULL DEFAULT 12,
            active INTEGER NOT NULL DEFAULT 1);
        CREATE TABLE leave_requests (id INTEGER PRIMARY KEY AUTOINCREMENT, employee_id INTEGER NOT NULL,
            start_date TEXT NOT NULL, end_date TEXT NOT NULL, reason TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'Pending', manager_comment TEXT,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, approved_by INTEGER);
        CREATE TABLE activity_logs (id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER, action TEXT NOT NULL,
            details TEXT, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
        INSERT INTO employees(full_name) VALUES('Old Employee');
        INSERT INTO employees(full_name) VALUES('Admin');
        INSERT INTO users(username,password_hash,role,employee_id) VALUES('old','h','Employee',1);
        INSERT INTO users(username,password_hash,role,employee_id) VALUES('admin','h','Admin',2);
        INSERT INTO leave_requests(employee_id,start_date,end_date,reason,status,approved_by)
            VALUES(1,'2026-11-04','2026-11-04','x','Approved',2);
        INSERT INTO leave_requests(employee_id,start_date,end_date,reason,status)
            VALUES(1,'2026-11-06','2026-11-06','y','Rejected');
        INSERT INTO activity_logs(user_id,action,details) VALUES(2,'leave_rejected','Leave request #2');
    """)
    old.commit(); old.close()
    with patch.object(db, "DB_PATH", str(path)):
        db.init_db()
        db.init_db()  # idempotent
        with db.get_conn() as c:
            assert c.execute("SELECT is_system_profile FROM employees WHERE id=2").fetchone()[0] == 1
            assert c.execute("SELECT is_system_profile FROM employees WHERE id=1").fetchone()[0] == 0
            rows = {r["id"]: r["decided_by"] for r in c.execute("SELECT id,decided_by FROM leave_requests")}
            assert rows == {1: 2, 2: 2}
            assert c.execute("SELECT COUNT(*) FROM employees").fetchone()[0] == 2
