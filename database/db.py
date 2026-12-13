import os
import sqlite3
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path

from dotenv import load_dotenv

from services import timeutil

load_dotenv()

DB_PATH = os.getenv(
    "EMPLOYEE_DB_PATH", str(Path(__file__).resolve().parent / "employee_system.db")
)


@contextmanager
def get_conn():
    conn = sqlite3.connect(DB_PATH, timeout=15, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL CHECK(role IN ('Employee','Manager','Admin')),
    employee_id INTEGER,
    active INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS employees (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    full_name TEXT NOT NULL,
    email TEXT,
    department TEXT,
    designation TEXT,
    joining_date TEXT,
    annual_leave_days INTEGER NOT NULL DEFAULT 12,
    active INTEGER NOT NULL DEFAULT 1
);
CREATE TABLE IF NOT EXISTS clients (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    contact_name TEXT,
    email TEXT,
    notes TEXT,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS projects (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    client_id INTEGER,
    description TEXT,
    start_date TEXT,
    deadline TEXT,
    status TEXT NOT NULL DEFAULT 'Not Started',
    progress INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY(client_id) REFERENCES clients(id) ON DELETE SET NULL
);
CREATE TABLE IF NOT EXISTS project_assignments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER NOT NULL,
    employee_id INTEGER NOT NULL,
    UNIQUE(project_id, employee_id),
    FOREIGN KEY(project_id) REFERENCES projects(id) ON DELETE CASCADE,
    FOREIGN KEY(employee_id) REFERENCES employees(id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS tasks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER,
    title TEXT NOT NULL,
    assigned_employee_id INTEGER,
    deadline TEXT,
    status TEXT NOT NULL DEFAULT 'Pending',
    FOREIGN KEY(project_id) REFERENCES projects(id) ON DELETE SET NULL,
    FOREIGN KEY(assigned_employee_id) REFERENCES employees(id) ON DELETE SET NULL
);
CREATE TABLE IF NOT EXISTS leave_requests (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    employee_id INTEGER NOT NULL,
    start_date TEXT NOT NULL,
    end_date TEXT NOT NULL,
    reason TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'Pending',
    manager_comment TEXT,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    approved_by INTEGER,
    FOREIGN KEY(employee_id) REFERENCES employees(id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS attendance (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    employee_id INTEGER NOT NULL,
    attendance_date TEXT NOT NULL,
    check_in TEXT,
    check_out TEXT,
    notes TEXT,
    UNIQUE(employee_id, attendance_date),
    FOREIGN KEY(employee_id) REFERENCES employees(id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    employee_id INTEGER,
    category TEXT NOT NULL DEFAULT 'General',
    message TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'Open',
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY(employee_id) REFERENCES employees(id) ON DELETE SET NULL
);
CREATE TABLE IF NOT EXISTS email_drafts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_by INTEGER,
    recipient TEXT,
    subject TEXT NOT NULL,
    body TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY(created_by) REFERENCES users(id) ON DELETE SET NULL
);
CREATE TABLE IF NOT EXISTS activity_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER,
    action TEXT NOT NULL,
    details TEXT,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE SET NULL
);
CREATE TABLE IF NOT EXISTS holidays (
    holiday_date TEXT PRIMARY KEY,
    name TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS login_attempts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT NOT NULL,
    success INTEGER NOT NULL,
    attempted_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_login_attempts_user ON login_attempts(username, attempted_at);
CREATE TABLE IF NOT EXISTS pending_actions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    kind TEXT NOT NULL,
    payload TEXT NOT NULL,
    summary TEXT NOT NULL,
    warnings TEXT,
    status TEXT NOT NULL DEFAULT 'Pending',
    result TEXT,
    created_at TEXT NOT NULL,
    resolved_at TEXT,
    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS agent_traces (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    user_id INTEGER,
    agent TEXT NOT NULL,
    event TEXT NOT NULL,
    name TEXT,
    detail TEXT,
    latency_ms INTEGER NOT NULL DEFAULT 0,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    ok INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_agent_traces_run ON agent_traces(run_id);
CREATE TABLE IF NOT EXISTS chat_messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    run_id TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
);
"""


def _columns(conn, table):
    return {row["name"] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}


def _add_column(conn, table, column, ddl):
    if column not in _columns(conn, table):
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {ddl}")


def init_db():
    """Create tables and migrate databases created by earlier versions."""
    with get_conn() as c:
        c.executescript(SCHEMA)
        # --- migrations (safe to run repeatedly) ---
        _add_column(c, "users", "must_change_password", "INTEGER NOT NULL DEFAULT 0")
        _add_column(c, "employees", "is_system_profile", "INTEGER NOT NULL DEFAULT 0")
        _add_column(c, "leave_requests", "approved_by", "INTEGER")
        _add_column(c, "leave_requests", "decided_by", "INTEGER")
        _add_column(c, "leave_requests", "decided_at", "TEXT")
        # Old versions recorded the approver only through the activity log.
        c.execute("""
            UPDATE leave_requests
            SET approved_by = (
                SELECT user_id FROM activity_logs
                WHERE action='leave_approved'
                  AND details='Leave request #' || leave_requests.id
                ORDER BY id DESC LIMIT 1
            )
            WHERE status='Approved' AND approved_by IS NULL
        """)
        c.execute("""
            UPDATE leave_requests
            SET decided_by = COALESCE(approved_by, (
                SELECT user_id FROM activity_logs
                WHERE action IN ('leave_approved','leave_rejected')
                  AND details='Leave request #' || leave_requests.id
                ORDER BY id DESC LIMIT 1
            ))
            WHERE status IN ('Approved','Rejected') AND decided_by IS NULL
        """)
        # Profiles auto-created for admin accounts are not real staff.
        c.execute("""
            UPDATE employees SET is_system_profile=1
            WHERE is_system_profile=0 AND department IS NULL AND email IS NULL
              AND id IN (SELECT employee_id FROM users WHERE role='Admin' AND employee_id IS NOT NULL)
        """)


def log_activity(user_id, action, details="", conn=None):
    """Write an audit record. Pass `conn` to make it part of the caller's transaction."""
    sql = "INSERT INTO activity_logs(user_id, action, details, created_at) VALUES(?,?,?,?)"
    args = (user_id, action, details, timeutil.now_iso())
    if conn is not None:
        conn.execute(sql, args)
        return
    with get_conn() as c:
        c.execute(sql, args)


def _next_weekday(start, weekday):
    return start + timedelta(days=(weekday - start.weekday()) % 7)


def seed_demo_data(hash_password):
    """Create demo data and demo accounts once, only if no users exist."""
    with get_conn() as c:
        if c.execute("SELECT COUNT(*) FROM users").fetchone()[0] > 0:
            _ensure_staff_employee_profiles(c)
            return
        employees = [
            ("Asha Nair", "asha@example.com", "Engineering", "Software Engineer", "2024-06-10"),
            ("Rahul Menon", "rahul@example.com", "Operations", "Operations Manager", "2023-11-01"),
            ("Maya Joseph", "maya@example.com", "Design", "Product Designer", "2025-01-15"),
            ("Dev Patel", "dev@example.com", "Engineering", "Backend Engineer", "2024-09-02"),
            ("Sara Thomas", "sara@example.com", "Engineering", "QA Engineer", "2025-03-17"),
        ]
        for e in employees:
            c.execute(
                """INSERT INTO employees(full_name,email,department,designation,joining_date)
                   VALUES(?,?,?,?,?)""", e)
        ids = [r[0] for r in c.execute("SELECT id FROM employees ORDER BY id").fetchall()]
        asha, rahul, maya, dev, sara = ids
        c.executemany(
            "INSERT INTO users(username,password_hash,role,employee_id) VALUES(?,?,?,?)",
            [
                ("admin", hash_password("Admin123!"), "Admin", None),
                ("manager", hash_password("Manager123!"), "Manager", rahul),
                ("employee", hash_password("Employee123!"), "Employee", asha),
            ],
        )
        _ensure_staff_employee_profiles(c)

        today = timeutil.today()
        c.execute("INSERT INTO clients(name,contact_name,email,notes) VALUES(?,?,?,?)",
                  ("Northstar Labs", "Priya", "priya@northstar.example", "Demo client"))
        c.execute("INSERT INTO clients(name,contact_name,email,notes) VALUES(?,?,?,?)",
                  ("Bluewave Retail", "Karan", "karan@bluewave.example", "Retail analytics client"))
        northstar, bluewave = [r[0] for r in c.execute("SELECT id FROM clients ORDER BY id").fetchall()]

        def project(name, client, desc, start, deadline, status, progress, members):
            cur = c.execute(
                """INSERT INTO projects(name,client_id,description,start_date,deadline,status,progress)
                   VALUES(?,?,?,?,?,?,?)""",
                (name, client, desc, start.isoformat(), deadline.isoformat(), status, progress))
            for member in members:
                c.execute("INSERT INTO project_assignments(project_id,employee_id) VALUES(?,?)",
                          (cur.lastrowid, member))
            return cur.lastrowid

        portal = project("Employee Portal", northstar, "Internal employee portal prototype",
                         today, today + timedelta(days=10), "In Progress", 45, [asha, maya])
        analytics = project("Retail Analytics Dashboard", bluewave, "Sales analytics for Bluewave",
                            today - timedelta(days=40), today - timedelta(days=3), "Blocked", 60,
                            [dev, sara])
        project("Mobile App Refresh", None, "Redesign of the mobile experience",
                today, today + timedelta(days=45), "Not Started", 0, [maya, asha])

        tasks = [
            (portal, "Create dashboard wireframe", maya, today - timedelta(days=1), "In Progress"),
            (portal, "Implement login page", asha, today + timedelta(days=4), "Pending"),
            (analytics, "Fix data-sync bug", dev, today - timedelta(days=5), "Blocked"),
            (analytics, "Write regression tests", sara, today + timedelta(days=2), "Pending"),
        ]
        c.executemany(
            "INSERT INTO tasks(project_id,title,assigned_employee_id,deadline,status) VALUES(?,?,?,?,?)",
            [(p, t, e, d.isoformat(), s) for p, t, e, d, s in tasks])
        c.execute("INSERT INTO feedback(employee_id,category,message) VALUES(?,?,?)",
                  (asha, "Suggestion", "A single place to view project deadlines would be helpful."))
        c.execute("INSERT INTO feedback(employee_id,category,message) VALUES(?,?,?)",
                  (dev, "Workload", "Sprint scope is too large for the current team size."))

        # Two engineers asking for the same days: demonstrates leave-conflict detection.
        start = _next_weekday(today + timedelta(days=7), 0)
        end = start + timedelta(days=2)
        c.execute("""INSERT INTO leave_requests(employee_id,start_date,end_date,reason,status,created_at)
                     VALUES(?,?,?,?,?,?)""",
                  (sara, start.isoformat(), end.isoformat(), "Family function", "Pending",
                   timeutil.now_iso()))
        c.execute("""INSERT INTO leave_requests(employee_id,start_date,end_date,reason,status,created_at)
                     VALUES(?,?,?,?,?,?)""",
                  (dev, start.isoformat(), end.isoformat(), "Short trip", "Pending",
                   timeutil.now_iso()))


def _ensure_staff_employee_profiles(conn):
    """Link manager/admin accounts to an employee profile for self-service features."""
    staff = conn.execute("""
        SELECT id,username,role FROM users
        WHERE role IN ('Manager','Admin') AND employee_id IS NULL
    """).fetchall()
    for user in staff:
        full_name = user["username"].replace("_", " ").replace(".", " ").title()
        cursor = conn.execute(
            """INSERT INTO employees(full_name,designation,joining_date,is_system_profile)
               VALUES(?,?,?,1)""",
            (full_name, user["role"], timeutil.today().isoformat()),
        )
        conn.execute("UPDATE users SET employee_id=? WHERE id=?", (cursor.lastrowid, user["id"]))
