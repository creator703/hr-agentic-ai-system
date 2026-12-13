from datetime import datetime
from unittest.mock import patch

import pytest

from database import db
from services import auth, timeutil
from services import operations as ops
from tests.conftest import employee_id


@pytest.fixture
def real_auth_world(empty_db):
    with db.get_conn() as c:
        c.execute("INSERT INTO employees(full_name,email) VALUES('Pat Doe','pat@x.com')")
        c.execute("INSERT INTO users(username,password_hash,role,employee_id) VALUES('pat',?, 'Employee',1)",
                  (auth.hash_password("CorrectHorse123"),))
        c.execute("INSERT INTO users(username,password_hash,role) VALUES('boss',?, 'Admin')",
                  (auth.hash_password("AdminPass12345"),))


def test_authenticate_success_and_no_hash_leak(real_auth_world):
    user = auth.authenticate("PAT", "CorrectHorse123")  # case-insensitive username
    assert user["username"] == "pat" and "password_hash" not in user


def test_wrong_password_and_unknown_user(real_auth_world):
    assert auth.authenticate("pat", "nope") is None
    assert auth.authenticate("ghost", "nope") is None
    assert auth.authenticate("", "") is None


def test_lockout_after_repeated_failures_then_expires(real_auth_world):
    for _ in range(auth.MAX_FAILED_LOGINS):
        assert auth.authenticate("pat", "bad") is None
    with pytest.raises(auth.LoginLocked):
        auth.authenticate("pat", "CorrectHorse123")  # even the right password is refused while locked
    later = datetime(2026, 11, 17, 12, 0, 0).replace(minute=0) .replace(hour=12)
    from datetime import timedelta
    with patch.object(timeutil, "now", return_value=datetime(2026, 11, 17, 12, 0, 0) + timedelta(minutes=auth.LOCKOUT_MINUTES + 1)):
        assert auth.authenticate("pat", "CorrectHorse123")["username"] == "pat"


def test_success_resets_failure_counter(real_auth_world):
    for _ in range(auth.MAX_FAILED_LOGINS - 1):
        auth.authenticate("pat", "bad")
    assert auth.authenticate("pat", "CorrectHorse123") is not None
    for _ in range(auth.MAX_FAILED_LOGINS - 1):
        assert auth.authenticate("pat", "bad") is None  # not locked yet


def test_change_password_rules(real_auth_world):
    uid = auth.authenticate("pat", "CorrectHorse123")["id"]
    with pytest.raises(ValueError, match="at least"):
        auth.change_password(uid, "CorrectHorse123", "short")
    with pytest.raises(ValueError, match="incorrect"):
        auth.change_password(uid, "wrong-current", "BrandNewPass123")
    with pytest.raises(ValueError, match="different"):
        auth.change_password(uid, "CorrectHorse123", "CorrectHorse123")
    auth.change_password(uid, "CorrectHorse123", "BrandNewPass123")
    assert auth.authenticate("pat", "BrandNewPass123") is not None


def test_new_employee_must_change_temporary_password(real_auth_world):
    admin = auth.authenticate("boss", "AdminPass12345")
    created = ops.add_employee(admin, "Lee Wong", "lee@company.com", "Ops", "Exec", "2026-11-01")
    user = auth.authenticate(created["username"], created["temporary_password"])
    assert user["must_change_password"] == 1
    auth.change_password(user["id"], created["temporary_password"], "MyOwnPassword99")
    assert auth.load_user(user["id"])["must_change_password"] == 0


def test_add_employee_validation(real_auth_world):
    admin = auth.authenticate("boss", "AdminPass12345")
    for bad in ("abdul@5261", "email@everything", "", "no-at-sign.com"):
        with pytest.raises(ValueError, match="valid employee email"):
            ops.add_employee(admin, "Bad Mail", bad, "Ops", "Exec", "2026-11-01")
    ops.add_employee(admin, "Good Mail", "good@company.com", "Ops", "Exec", "2026-11-01")
    with pytest.raises(ValueError, match="already exists"):
        ops.add_employee(admin, "Other Person", "GOOD@company.com", "Ops", "Exec", "2026-11-01")
    with pytest.raises(ValueError, match="YYYY-MM-DD"):
        ops.add_employee(admin, "Bad Date", "bd@company.com", "Ops", "Exec", "01/11/2026")


def test_usernames_are_unique_for_same_name(real_auth_world):
    admin = auth.authenticate("boss", "AdminPass12345")
    first = ops.add_employee(admin, "Sam Lee", "sam1@company.com", "Ops", "Exec", "2026-11-01")
    second = ops.add_employee(admin, "Sam Lee", "sam2@company.com", "Ops", "Exec", "2026-11-01")
    assert first["username"] != second["username"]


def test_reset_and_revoke(real_auth_world):
    admin = auth.authenticate("boss", "AdminPass12345")
    for _ in range(auth.MAX_FAILED_LOGINS):
        auth.authenticate("pat", "bad")
    reset = ops.reset_employee_password(admin, 1)  # also clears the lockout
    pat = auth.authenticate("pat", reset["temporary_password"])
    assert pat["must_change_password"] == 1
    ops.revoke_employee_access(admin, 1)
    assert auth.authenticate("pat", reset["temporary_password"]) is None
    assert auth.load_user(pat["id"]) is None


def test_audit_log_is_written_in_same_transaction(real_auth_world):
    admin = auth.authenticate("boss", "AdminPass12345")
    with patch("services.operations._log", side_effect=RuntimeError("log failed")):
        with pytest.raises(RuntimeError):
            ops.add_employee(admin, "Rollback Test", "rb@company.com", "Ops", "Exec", "2026-11-01")
    with db.get_conn() as c:
        assert c.execute("SELECT COUNT(*) FROM employees WHERE full_name='Rollback Test'").fetchone()[0] == 0


def test_admin_can_fix_invalid_email_and_validates(real_auth_world):
    admin = auth.authenticate("boss", "AdminPass12345")
    with db.get_conn() as c:
        c.execute("UPDATE employees SET email='abdul@5261' WHERE id=1")
    with pytest.raises(ValueError, match="valid employee email"):
        ops.update_employee(admin, 1, "still@bad", "Ops", "Exec")
    assert ops.update_employee(admin, 1, "pat@company.com", "Ops", "Lead", 15)["message"] == "Employee updated."
    assert ops.get_employee_details(admin, 1)["annual_leave_days"] == 15
    with pytest.raises(PermissionError):
        ops.update_employee(auth.authenticate("pat", "CorrectHorse123"), 1, "x@y.com", "", "")
