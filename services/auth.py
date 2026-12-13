import hashlib
import hmac
import secrets
from datetime import timedelta

from database.db import get_conn, log_activity
from services import timeutil

MAX_FAILED_LOGINS = 5
LOCKOUT_MINUTES = 15
MIN_PASSWORD_LENGTH = 10
_ITERATIONS = 180_000


class LoginLocked(Exception):
    """Raised when too many failed sign-in attempts were made for a username."""


def hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), _ITERATIONS).hex()
    return f"{salt}${digest}"


def verify_password(password: str, stored: str) -> bool:
    try:
        salt, expected = stored.split("$", 1)
        actual = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), _ITERATIONS).hex()
        return hmac.compare_digest(actual, expected)
    except Exception:
        return False


def generate_temp_password() -> str:
    return secrets.token_urlsafe(12)


_DUMMY_HASH = hash_password("not-a-real-password")


def _public(row):
    """Convert a users row to a dict that never carries the password hash."""
    data = dict(row)
    data.pop("password_hash", None)
    return data


def load_user(user_id):
    """Return the active user with this id (without password hash) or None."""
    with get_conn() as c:
        row = c.execute("SELECT * FROM users WHERE id=? AND active=1", (int(user_id),)).fetchone()
    return _public(row) if row else None


def _recent_failures(conn, key):
    since = (timeutil.now() - timedelta(minutes=LOCKOUT_MINUTES)).isoformat(timespec="seconds")
    last_ok = conn.execute(
        "SELECT MAX(attempted_at) FROM login_attempts WHERE username=? AND success=1", (key,)
    ).fetchone()[0]
    floor = max(since, last_ok) if last_ok else since
    return conn.execute(
        "SELECT COUNT(*) FROM login_attempts WHERE username=? AND success=0 AND attempted_at>?",
        (key, floor),
    ).fetchone()[0]


def authenticate(username, password):
    """Return the user dict on success, None on bad credentials.

    Raises LoginLocked after MAX_FAILED_LOGINS failures within LOCKOUT_MINUTES.
    """
    key = (username or "").strip().lower()
    if not key:
        return None
    with get_conn() as c:
        if _recent_failures(c, key) >= MAX_FAILED_LOGINS:
            raise LoginLocked(
                f"Too many failed sign-in attempts. Try again in {LOCKOUT_MINUTES} minutes "
                "or ask an administrator to reset your password."
            )
        row = c.execute(
            "SELECT * FROM users WHERE lower(username)=? AND active=1", (key,)
        ).fetchone()
        ok = verify_password(password or "", row["password_hash"] if row else _DUMMY_HASH)
        ok = bool(row) and ok
        c.execute(
            "INSERT INTO login_attempts(username,success,attempted_at) VALUES(?,?,?)",
            (key, 1 if ok else 0, timeutil.now_iso()),
        )
        old = (timeutil.now() - timedelta(days=2)).isoformat(timespec="seconds")
        c.execute("DELETE FROM login_attempts WHERE attempted_at<?", (old,))
    return _public(row) if ok else None


def change_password(user_id, current_password, new_password):
    if len(new_password or "") < MIN_PASSWORD_LENGTH:
        raise ValueError(f"Your new password must be at least {MIN_PASSWORD_LENGTH} characters long.")
    with get_conn() as c:
        row = c.execute(
            "SELECT username,password_hash FROM users WHERE id=? AND active=1", (int(user_id),)
        ).fetchone()
        if not row or not verify_password(current_password, row["password_hash"]):
            raise ValueError("The current password is incorrect.")
        if verify_password(new_password, row["password_hash"]):
            raise ValueError("Choose a new password different from your current password.")
        if new_password.lower() == row["username"].lower():
            raise ValueError("Your password must not be the same as your username.")
        c.execute(
            "UPDATE users SET password_hash=?, must_change_password=0 WHERE id=?",
            (hash_password(new_password), int(user_id)),
        )
        log_activity(int(user_id), "password_changed", "", conn=c)
    return {"message": "Password changed successfully."}
