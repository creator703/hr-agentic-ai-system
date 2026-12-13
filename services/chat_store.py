"""Per-user persistent chat history so conversations survive page reloads and restarts."""
from database.db import get_conn
from services import timeutil

MAX_STORED = 200


def save_message(user_id, role, content, run_id=None):
    with get_conn() as c:
        c.execute("INSERT INTO chat_messages(user_id,role,content,run_id,created_at) VALUES(?,?,?,?,?)",
                  (user_id, role, content, run_id, timeutil.now_iso()))
        c.execute(
            """DELETE FROM chat_messages WHERE user_id=? AND id NOT IN
               (SELECT id FROM chat_messages WHERE user_id=? ORDER BY id DESC LIMIT ?)""",
            (user_id, user_id, MAX_STORED))


def load_messages(user_id, limit=20):
    with get_conn() as c:
        rows = c.execute(
            "SELECT role,content,run_id FROM chat_messages WHERE user_id=? ORDER BY id DESC LIMIT ?",
            (user_id, limit)).fetchall()
    return [dict(r) for r in reversed(rows)]


def clear_messages(user_id):
    with get_conn() as c:
        c.execute("DELETE FROM chat_messages WHERE user_id=?", (user_id,))
