"""Headless UI smoke tests: sign in as each role and open every page without errors."""
from pathlib import Path
from unittest.mock import patch

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from database import db
from services import actions, auth, chat_store
from services import operations as ops

APP = str(Path(__file__).resolve().parents[1] / "app.py")


@pytest.fixture
def ui(tmp_path, frozen_time, monkeypatch):
    monkeypatch.setenv("HR_KNOWLEDGE_PDF", str(tmp_path / "missing.pdf"))
    st.cache_resource.clear()
    with patch.object(db, "DB_PATH", str(tmp_path / "ui.db")):
        yield


def sign_in(username, password):
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception
    at.text_input[0].set_value(username)
    at.text_input[1].set_value(password)
    at.button[0].click().run()
    return at


def open_page(at, label):
    at.sidebar.radio[0].set_value(label).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def test_login_screen_and_bad_password(ui):
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert "\\n" not in " ".join(m.value for m in at.markdown)  # regression: literal \n on login page
    at.text_input[0].set_value("admin")
    at.text_input[1].set_value("wrong")
    at.button[0].click().run()
    assert any("Invalid username or password" in e.value for e in at.error)


@pytest.mark.parametrize("username,password", [
    ("admin", "Admin123!"), ("manager", "Manager123!"), ("employee", "Employee123!")])
def test_every_page_renders_for_each_role(ui, username, password):
    at = sign_in(username, password)
    assert not at.exception
    labels = [o for o in at.sidebar.radio[0].options]
    assert labels  # role-specific navigation exists
    for label in labels:
        open_page(at, label)
    if username == "employee":
        assert not any("Observability" in l or "Briefing" in l or "Employees" in l for l in labels)
    else:
        assert any("Observability" in l for l in labels)


def test_employee_can_submit_leave_and_manager_sees_coverage_review(ui):
    at = sign_in("employee", "Employee123!")
    open_page(at, "🌴 Leave")
    at.text_area(key="leave_reason").set_value("Family event")
    at.button[0].click().run()  # Submit leave request
    assert not at.exception and not at.error, [e.value for e in at.error]
    manager = sign_in("manager", "Manager123!")
    open_page(manager, "🌴 Leave")
    text = " ".join(m.value for m in manager.markdown)
    assert "Coverage risk" in text or any("Coverage risk" in m.value for m in manager.markdown)


def test_pending_actions_panel_and_confirm_button(ui):
    at = sign_in("manager", "Manager123!")
    with db.get_conn() as c:
        manager = auth.load_user(c.execute("SELECT id FROM users WHERE username='manager'").fetchone()["id"])
        request_id = c.execute("SELECT id FROM leave_requests WHERE status='Pending' ORDER BY id").fetchone()["id"]
    action = actions.propose(manager, "decide_leave", {"request_id": request_id, "decision": "Approved"})
    open_page(at, "🤖 AI Assistant")
    assert any("Waiting for your confirmation" in s.value for s in at.subheader)
    at.button(key=f"confirm_{action['action_id']}").click().run()
    assert not at.exception
    with db.get_conn() as c:
        assert c.execute("SELECT status FROM leave_requests WHERE id=?", (request_id,)).fetchone()[0] == "Approved"


def test_revoked_user_is_signed_out_on_next_interaction(ui):
    at = sign_in("employee", "Employee123!")
    with db.get_conn() as c:
        c.execute("UPDATE users SET active=0 WHERE username='employee'")
    at.sidebar.radio[0].set_value("📊 Dashboard").run()
    assert any("revoked" in e.value for e in at.error)


def test_forced_password_change_gate(ui):
    at = sign_in("admin", "Admin123!")
    with db.get_conn() as c:
        admin = auth.load_user(c.execute("SELECT id FROM users WHERE username='admin'").fetchone()["id"])
    created = ops.add_employee(admin, "New Hire", "hire@company.com", "Ops", "Exec", "2026-11-01")
    hire = sign_in(created["username"], created["temporary_password"])
    assert any("temporary password" in w.value.lower() for w in hire.warning)
    assert not hire.sidebar.radio  # no navigation until the password is changed
