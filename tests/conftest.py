import sys
from datetime import date, datetime
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from database import db  # noqa: E402
from services import auth, timeutil  # noqa: E402

FROZEN_DAY = date(2026, 11, 17)  # a Tuesday


@pytest.fixture
def frozen_time():
    with patch.object(timeutil, "now", return_value=datetime(2026, 11, 17, 12, 0, 0)), \
         patch.object(timeutil, "today", return_value=FROZEN_DAY):
        yield


@pytest.fixture
def empty_db(tmp_path, frozen_time):
    with patch.object(db, "DB_PATH", str(tmp_path / "test.db")):
        db.init_db()
        yield


@pytest.fixture
def world(empty_db):
    """Seeded demo database (fast fake password hashing)."""
    db.seed_demo_data(lambda p: "fast$" + p)
    yield


def _user(username):
    with db.get_conn() as c:
        row = c.execute("SELECT id FROM users WHERE username=?", (username,)).fetchone()
    return auth.load_user(row["id"])


@pytest.fixture
def admin(world):
    return _user("admin")


@pytest.fixture
def manager(world):
    return _user("manager")


@pytest.fixture
def employee(world):
    return _user("employee")


@pytest.fixture
def orphan(world):
    """An Employee-role account that is not linked to any employee profile."""
    with db.get_conn() as c:
        c.execute("INSERT INTO users(username,password_hash,role,employee_id) VALUES('orphan','x','Employee',NULL)")
    return _user("orphan")


def employee_id(name):
    with db.get_conn() as c:
        return c.execute("SELECT id FROM employees WHERE full_name=?", (name,)).fetchone()["id"]
