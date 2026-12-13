"""Business logic. Every function here enforces role/record permissions itself,
so neither the UI nor an LLM tool call can bypass them."""
import os
import re
import unicodedata
from datetime import date, timedelta

from database.db import get_conn, log_activity
from services import timeutil
from services.auth import generate_temp_password, hash_password

EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\.[A-Za-z]{2,}$")
PROJECT_STATUSES = ("Not Started", "In Progress", "Blocked", "Completed")
TASK_STATUSES = ("Pending", "In Progress", "Blocked", "Done")
LEAVE_STATUSES = ("Pending", "Approved", "Rejected")
FEEDBACK_STATUSES = ("Open", "In Review", "Resolved")
FEEDBACK_CATEGORIES = ("General", "Suggestion", "Workload", "Communication", "Project", "Positive")
MAX_LEAVE_RANGE_DAYS = 366
RESULT_LIMIT = 200


def _weekend_days():
    raw = os.getenv("WEEKEND_DAYS", "5,6")
    try:
        return {int(x) for x in raw.split(",") if x.strip() != ""}
    except ValueError:
        return {5, 6}


# ----------------------------------------------------------------- helpers
def _log(conn, user, action, details=""):
    log_activity(user["id"], action, details, conn=conn)


def _int(value, label):
    if isinstance(value, bool):
        raise ValueError(f"{label} must be an integer.")
    try:
        return int(value)
    except (TypeError, ValueError):
        raise ValueError(f"{label} must be an integer.")


def _parse_date(value, label):
    if isinstance(value, date):
        return value
    try:
        parsed = date.fromisoformat(str(value).strip())
    except ValueError:
        raise ValueError(f"{label} must use YYYY-MM-DD format.")
    return parsed


def _is_staff(user):
    return user["role"] in ("Manager", "Admin")


def _require_staff(user, what):
    if not _is_staff(user):
        raise PermissionError(f"Only a manager or admin can {what}.")


def _own_employee_id(user):
    """The employee profile an Employee-role account is limited to. Fails closed."""
    employee_id = user.get("employee_id")
    if not employee_id:
        raise PermissionError("Your account is not linked to an employee profile.")
    return int(employee_id)


def _resolve_target_employee(user, employee_id):
    """Employees may only target themselves; staff may target anyone."""
    if user["role"] == "Employee":
        own = _own_employee_id(user)
        if employee_id is not None and _int(employee_id, "employee_id") != own:
            raise PermissionError("You can only view your own record.")
        return own
    if employee_id is None:
        own = user.get("employee_id")
        if own:
            return int(own)
        raise ValueError("Please specify an employee ID.")
    return _int(employee_id, "employee_id")


# ------------------------------------------------------------ working days
def _holiday_set(conn):
    return {r[0] for r in conn.execute("SELECT holiday_date FROM holidays").fetchall()}


def working_days_between(start, end, holidays=frozenset(), year=None):
    """Count weekdays (excluding configured weekends and holidays) in [start, end]."""
    lo, hi = start, end
    if year is not None:
        lo, hi = max(start, date(year, 1, 1)), min(end, date(year, 12, 31))
    weekend = _weekend_days()
    count, day = 0, lo
    while day <= hi:
        if day.weekday() not in weekend and day.isoformat() not in holidays:
            count += 1
        day += timedelta(days=1)
    return count


def _safe_range(row):
    try:
        return date.fromisoformat(row["start_date"]), date.fromisoformat(row["end_date"])
    except (ValueError, TypeError):
        return None


def _booked_days(conn, employee_id, year, statuses, holidays, exclude_id=None):
    marks = ",".join("?" for _ in statuses)
    rows = conn.execute(
        f"""SELECT id,start_date,end_date FROM leave_requests
            WHERE employee_id=? AND status IN ({marks})
              AND end_date>=? AND start_date<=?""",
        (employee_id, *statuses, f"{year}-01-01", f"{year}-12-31"),
    ).fetchall()
    total = 0
    for row in rows:
        if exclude_id is not None and row["id"] == exclude_id:
            continue
        rng = _safe_range(row)
        if rng:
            total += working_days_between(rng[0], rng[1], holidays, year)
    return total


def is_working_day(day, conn=None):
    def check(c):
        return day.weekday() not in _weekend_days() and day.isoformat() not in _holiday_set(c)
    if conn is not None:
        return check(conn)
    with get_conn() as c:
        return check(c)


# ---------------------------------------------------------------- employees
def get_employee_details(user, employee_id=None):
    target = _resolve_target_employee(user, employee_id)
    with get_conn() as c:
        row = c.execute(
            """SELECT id,full_name,email,department,designation,joining_date,
                      annual_leave_days,active FROM employees WHERE id=?""", (target,)).fetchone()
    return dict(row) if row else {"error": "Employee not found."}


def list_employees(user, include_system=False):
    with get_conn() as c:
        if user["role"] == "Employee":
            rows = c.execute(
                """SELECT id,full_name,email,department,designation,joining_date
                   FROM employees WHERE id=?""", (_own_employee_id(user),)).fetchall()
        else:
            where = "e.active=1" + ("" if include_system else " AND e.is_system_profile=0")
            rows = c.execute(f"""
                SELECT e.id,e.full_name,e.email,e.department,e.designation,e.joining_date,
                       u.id AS account_user_id,u.username,
                       CASE WHEN u.id IS NULL THEN 'No account'
                            WHEN u.active=1 THEN 'Active' ELSE 'Revoked' END AS account_status,
                       u.role AS account_role
                FROM employees e LEFT JOIN users u ON u.employee_id=e.id
                WHERE {where} ORDER BY e.full_name LIMIT {RESULT_LIMIT}
            """).fetchall()
    return [dict(r) for r in rows]


def add_employee(user, full_name, email, department, designation, joining_date,
                 annual_leave_days=12):
    if user["role"] != "Admin":
        raise PermissionError("Only an admin can add employees.")
    full_name = (full_name or "").strip()
    if not full_name:
        raise ValueError("Employee name is required.")
    email = (email or "").strip()
    if not EMAIL_RE.fullmatch(email):
        raise ValueError("Enter a valid employee email address (for example name@company.com).")
    joining = _parse_date(joining_date, "Joining date")
    allowance = _int(annual_leave_days, "Annual leave days")
    if not 0 <= allowance <= 60:
        raise ValueError("Annual leave days must be between 0 and 60.")
    normalized = unicodedata.normalize("NFKD", full_name)
    username_base = re.sub(
        r"[^a-z0-9]+", ".", normalized.encode("ascii", "ignore").decode("ascii").lower()
    ).strip(".") or "employee"
    password = generate_temp_password()
    with get_conn() as c:
        if c.execute("SELECT 1 FROM employees WHERE active=1 AND lower(email)=lower(?)",
                     (email,)).fetchone():
            raise ValueError("An active employee with this email address already exists.")
        cur = c.execute(
            """INSERT INTO employees(full_name,email,department,designation,joining_date,annual_leave_days)
               VALUES(?,?,?,?,?,?)""",
            (full_name, email, (department or "").strip(), (designation or "").strip(),
             joining.isoformat(), allowance))
        emp_id = cur.lastrowid
        username, suffix = username_base, 1
        while c.execute("SELECT 1 FROM users WHERE lower(username)=?", (username,)).fetchone():
            username = f"{username_base}{suffix}"
            suffix += 1
        c.execute(
            """INSERT INTO users(username,password_hash,role,employee_id,must_change_password)
               VALUES(?,?,'Employee',?,1)""", (username, hash_password(password), emp_id))
        _log(c, user, "employee_created", f"Employee #{emp_id}")
    return {"employee_id": emp_id, "username": username, "temporary_password": password,
            "message": "Employee and login account created. They must change the password at first sign-in."}


def update_employee(user, employee_id, email, department, designation, annual_leave_days=None):
    """Admin: correct an employee's contact/department details (validated like add_employee)."""
    if user["role"] != "Admin":
        raise PermissionError("Only an admin can edit employees.")
    employee_id = _int(employee_id, "employee_id")
    email = (email or "").strip()
    if not EMAIL_RE.fullmatch(email):
        raise ValueError("Enter a valid employee email address (for example name@company.com).")
    with get_conn() as c:
        row = c.execute("SELECT annual_leave_days FROM employees WHERE id=? AND active=1", (employee_id,)).fetchone()
        if not row:
            raise ValueError("Employee not found.")
        allowance = row["annual_leave_days"] if annual_leave_days is None else _int(annual_leave_days, "Annual leave days")
        if not 0 <= allowance <= 60:
            raise ValueError("Annual leave days must be between 0 and 60.")
        if c.execute("SELECT 1 FROM employees WHERE active=1 AND id<>? AND lower(email)=lower(?)",
                     (employee_id, email)).fetchone():
            raise ValueError("Another active employee already uses this email address.")
        c.execute("UPDATE employees SET email=?,department=?,designation=?,annual_leave_days=? WHERE id=?",
                  (email, (department or "").strip(), (designation or "").strip(), allowance, employee_id))
        _log(c, user, "employee_updated", f"Employee #{employee_id}")
    return {"employee_id": employee_id, "message": "Employee updated."}


def reset_employee_password(user, employee_id):
    if user["role"] != "Admin":
        raise PermissionError("Only an admin can reset passwords.")
    employee_id = _int(employee_id, "employee_id")
    password = generate_temp_password()
    with get_conn() as c:
        row = c.execute(
            "SELECT id,username FROM users WHERE employee_id=? AND role='Employee' AND active=1",
            (employee_id,)).fetchone()
        if not row:
            raise ValueError("No active employee login exists for that profile.")
        c.execute("UPDATE users SET password_hash=?, must_change_password=1 WHERE id=?",
                  (hash_password(password), row["id"]))
        c.execute("DELETE FROM login_attempts WHERE username=?", (row["username"].lower(),))
        _log(c, user, "employee_password_reset", f"Employee #{employee_id}")
    return {"employee_id": employee_id, "username": row["username"],
            "temporary_password": password, "message": "Temporary password generated."}


def revoke_employee_access(user, employee_id):
    if user["role"] != "Admin":
        raise PermissionError("Only an admin can revoke employee access.")
    employee_id = _int(employee_id, "employee_id")
    with get_conn() as c:
        cur = c.execute(
            "UPDATE users SET active=0 WHERE employee_id=? AND role='Employee' AND active=1",
            (employee_id,))
        if cur.rowcount == 0:
            raise ValueError("No active employee login exists for that profile.")
        _log(c, user, "employee_access_revoked", f"Employee #{employee_id}")
    return {"employee_id": employee_id, "message": "Employee login access revoked."}


# ------------------------------------------------------------------- leave
def get_leave_balance(user, employee_id=None, year=None):
    target = _resolve_target_employee(user, employee_id)
    year = _int(year, "year") if year is not None else timeutil.today().year
    with get_conn() as c:
        emp = c.execute("SELECT annual_leave_days FROM employees WHERE id=?", (target,)).fetchone()
        if not emp:
            return {"error": "Employee not found."}
        holidays = _holiday_set(c)
        used = _booked_days(c, target, year, ("Approved",), holidays)
        pending = _booked_days(c, target, year, ("Pending",), holidays)
    allowance = emp["annual_leave_days"]
    return {
        "employee_id": target, "year": year, "annual_leave_days": allowance,
        "approved_days_used": used, "pending_days": pending,
        "remaining_days": max(0, allowance - used),
        "available_days": max(0, allowance - used - pending),
        "note": "Working days only (weekends and company holidays excluded); "
                "available_days also reserves pending requests.",
    }


def create_leave_request(user, start_date, end_date, reason, dry_run=False):
    own = user.get("employee_id")
    if not own:
        raise ValueError("Only a user linked to an employee profile can submit their own leave request.")
    start, end = _parse_date(start_date, "Start date"), _parse_date(end_date, "End date")
    if end < start or start < timeutil.today():
        raise ValueError("The end date must be on or after the start date, and the start date cannot be in the past.")
    if (end - start).days > MAX_LEAVE_RANGE_DAYS:
        raise ValueError("A single leave request cannot span more than a year.")
    reason = (reason or "").strip()
    if not reason:
        raise ValueError("Please provide a reason.")
    if len(reason) > 500:
        raise ValueError("The reason must be 500 characters or fewer.")
    with get_conn() as c:
        holidays = _holiday_set(c)
        days = working_days_between(start, end, holidays)
        if days == 0:
            raise ValueError("The selected dates contain no working days (weekends/holidays only).")
        overlap = c.execute(
            """SELECT COUNT(*) FROM leave_requests WHERE employee_id=?
               AND status IN ('Pending','Approved') AND NOT(end_date < ? OR start_date > ?)""",
            (own, start.isoformat(), end.isoformat())).fetchone()[0]
        if overlap:
            raise ValueError("You already have a pending or approved leave request overlapping those dates.")
        allowance = c.execute("SELECT annual_leave_days FROM employees WHERE id=?", (own,)).fetchone()[0]
        for year in range(start.year, end.year + 1):
            needed = working_days_between(start, end, holidays, year)
            booked = _booked_days(c, own, year, ("Approved", "Pending"), holidays)
            if booked + needed > allowance:
                raise ValueError(
                    f"Insufficient leave balance for {year}: {max(0, allowance - booked)} working "
                    f"day(s) available, {needed} requested.")
        if dry_run:
            return {
                "employee_id": own, "start_date": start.isoformat(), "end_date": end.isoformat(),
                "reason": reason, "working_days": days,
            }
        cur = c.execute(
            """INSERT INTO leave_requests(employee_id,start_date,end_date,reason,created_at)
               VALUES(?,?,?,?,?)""",
            (own, start.isoformat(), end.isoformat(), reason, timeutil.now_iso()))
        request_id = cur.lastrowid
        _log(c, user, "leave_request_created", f"Leave request #{request_id}")
    return {"request_id": request_id, "status": "Pending", "working_days": days,
            "message": f"Leave request for {days} working day(s) submitted for manager approval."}


def list_leave_requests(user, status=None):
    if status is not None and status not in LEAVE_STATUSES:
        raise ValueError("Invalid leave status.")
    sql = """SELECT lr.id,lr.employee_id,e.full_name,lr.start_date,lr.end_date,lr.reason,
                    lr.status,lr.manager_comment,lr.created_at,lr.decided_at,
                    COALESCE(de.full_name,d.username) AS decided_by
             FROM leave_requests lr
             JOIN employees e ON e.id=lr.employee_id
             LEFT JOIN users d ON d.id=lr.decided_by
             LEFT JOIN employees de ON de.id=d.employee_id"""
    conditions, args = [], []
    if user["role"] == "Employee":
        conditions.append("lr.employee_id=?")
        args.append(_own_employee_id(user))
    if status:
        conditions.append("lr.status=?")
        args.append(status)
    if conditions:
        sql += " WHERE " + " AND ".join(conditions)
    sql += f" ORDER BY lr.created_at DESC, lr.id DESC LIMIT {RESULT_LIMIT}"
    with get_conn() as c:
        holidays = _holiday_set(c)
        rows = [dict(r) for r in c.execute(sql, args).fetchall()]
    for row in rows:
        rng = _safe_range(row)
        row["working_days"] = working_days_between(rng[0], rng[1], holidays) if rng else None
        row["approved_by"] = row["decided_by"] if row["status"] == "Approved" else None
    return rows


def decide_leave(user, request_id, decision, comment="", dry_run=False):
    """Approve/reject a pending request. With dry_run=True only validates and describes it."""
    if user["role"] not in ("Manager", "Admin"):
        raise PermissionError("Only a manager can approve/reject leave.")
    if decision not in ("Approved", "Rejected"):
        raise ValueError("Decision must be Approved or Rejected.")
    request_id = _int(request_id, "request_id")
    with get_conn() as c:
        row = c.execute(
            """SELECT lr.*,e.full_name,
                      (SELECT role FROM users WHERE employee_id=lr.employee_id
                       ORDER BY active DESC,id LIMIT 1) AS requester_role
               FROM leave_requests lr JOIN employees e ON e.id=lr.employee_id
               WHERE lr.id=?""", (request_id,)).fetchone()
        if not row or row["status"] != "Pending":
            raise ValueError("Request not found or it is no longer pending.")
        if user.get("employee_id") and row["employee_id"] == user["employee_id"]:
            raise PermissionError("You cannot decide your own leave request.")
        if user["role"] == "Admin" and row["requester_role"] != "Manager":
            raise PermissionError(
                "Admins can only decide leave submitted by managers; other requests need a manager.")
        holidays = _holiday_set(c)
        start, end = date.fromisoformat(row["start_date"]), date.fromisoformat(row["end_date"])
        days = working_days_between(start, end, holidays)
        if decision == "Approved":
            allowance = c.execute("SELECT annual_leave_days FROM employees WHERE id=?",
                                  (row["employee_id"],)).fetchone()[0]
            for year in range(start.year, end.year + 1):
                needed = working_days_between(start, end, holidays, year)
                used = _booked_days(c, row["employee_id"], year, ("Approved",), holidays)
                if used + needed > allowance:
                    raise ValueError(f"Approving would exceed {row['full_name']}'s {year} leave allowance.")
        info = {"request_id": request_id, "employee": row["full_name"], "start_date": row["start_date"],
                "end_date": row["end_date"], "working_days": days, "decision": decision}
        if dry_run:
            return info
        cur = c.execute(
            """UPDATE leave_requests SET status=?,manager_comment=?,approved_by=?,decided_by=?,decided_at=?
               WHERE id=? AND status='Pending'""",
            (decision, (comment or "").strip(), user["id"] if decision == "Approved" else None,
             user["id"], timeutil.now_iso(), request_id))
        if cur.rowcount == 0:
            raise ValueError("Request not found or it is no longer pending.")
        _log(c, user, f"leave_{decision.lower()}", f"Leave request #{request_id}")
    return {"request_id": request_id, "status": decision, "employee": row["full_name"]}


def leave_conflicts(user, request_id):
    """Team-coverage check: who else in the same department is off on those dates?"""
    _require_staff(user, "check leave conflicts")
    request_id = _int(request_id, "request_id")
    with get_conn() as c:
        req = c.execute(
            """SELECT lr.id,lr.employee_id,lr.start_date,lr.end_date,lr.status,e.full_name,e.department
               FROM leave_requests lr JOIN employees e ON e.id=lr.employee_id WHERE lr.id=?""",
            (request_id,)).fetchone()
        if not req:
            raise ValueError("Leave request not found.")
        department = (req["department"] or "").strip()
        result = {"request_id": request_id, "employee": req["full_name"], "department": department or None,
                  "start_date": req["start_date"], "end_date": req["end_date"]}
        if not department:
            return {**result, "department_size": None, "overlapping": [], "risk": "Unknown",
                    "note": "The employee has no department recorded, so coverage cannot be assessed."}
        size = c.execute(
            """SELECT COUNT(*) FROM employees WHERE active=1 AND is_system_profile=0
               AND lower(department)=lower(?)""", (department,)).fetchone()[0]
        rows = c.execute(
            """SELECT lr.id,e.full_name,lr.start_date,lr.end_date,lr.status
               FROM leave_requests lr JOIN employees e ON e.id=lr.employee_id
               WHERE lower(e.department)=lower(?) AND lr.employee_id<>? AND e.active=1
                 AND lr.status IN ('Approved','Pending') AND lr.end_date>=? AND lr.start_date<=?
               ORDER BY lr.start_date""",
            (department, req["employee_id"], req["start_date"], req["end_date"])).fetchall()
    overlapping = [dict(r) for r in rows]
    approved_names = {r["full_name"] for r in overlapping if r["status"] == "Approved"}
    off_if_approved = len(approved_names) + 1
    ratio = off_if_approved / size if size else 1
    risk = "High" if ratio >= 0.5 else "Medium" if ratio >= 0.34 else "Low"
    if size <= 1:
        risk = "High"
    return {**result, "department_size": size, "overlapping": overlapping,
            "people_off_if_approved": off_if_approved, "risk": risk,
            "note": f"If approved, {off_if_approved} of {size} {department} staff would be off."}


# ---------------------------------------------------------------- holidays
def list_holidays(user=None):
    with get_conn() as c:
        return [dict(r) for r in c.execute(
            "SELECT holiday_date,name FROM holidays ORDER BY holiday_date").fetchall()]


def add_holiday(user, holiday_date, name):
    if user["role"] != "Admin":
        raise PermissionError("Only an admin can manage holidays.")
    day = _parse_date(holiday_date, "Holiday date")
    name = (name or "").strip()
    if not name:
        raise ValueError("Holiday name is required.")
    with get_conn() as c:
        c.execute("INSERT OR REPLACE INTO holidays(holiday_date,name) VALUES(?,?)",
                  (day.isoformat(), name))
        _log(c, user, "holiday_saved", day.isoformat())
    return {"holiday_date": day.isoformat(), "name": name}


# ---------------------------------------------------------------- projects
def list_projects(user, overdue_only=False, status=None):
    if status is not None and status not in PROJECT_STATUSES:
        raise ValueError("Invalid project status.")
    sql = """SELECT p.id,p.name,p.description,p.start_date,p.deadline,p.status,p.progress,
                    cl.name AS client_name,
                    (SELECT GROUP_CONCAT(e2.full_name, ', ') FROM project_assignments pa2
                     JOIN employees e2 ON e2.id=pa2.employee_id WHERE pa2.project_id=p.id) AS assignees
             FROM projects p LEFT JOIN clients cl ON cl.id=p.client_id"""
    conditions, args = [], []
    if user["role"] == "Employee":
        sql += " JOIN project_assignments pa ON pa.project_id=p.id"
        conditions.append("pa.employee_id=?")
        args.append(_own_employee_id(user))
    if overdue_only:
        conditions.append("p.deadline < ? AND p.status != 'Completed'")
        args.append(timeutil.today().isoformat())
    if status:
        conditions.append("p.status=?")
        args.append(status)
    if conditions:
        sql += " WHERE " + " AND ".join(conditions)
    sql += f" ORDER BY p.deadline LIMIT {RESULT_LIMIT}"
    with get_conn() as c:
        return [dict(r) for r in c.execute(sql, args).fetchall()]


def _normalize_assignees(assignees):
    normalized = []
    for assignee in assignees:
        if not isinstance(assignee, dict):
            raise ValueError("Each assignee must include an employee ID and name.")
        employee_id = _int(assignee.get("employee_id"), "Employee ID")
        full_name = assignee.get("full_name")
        if not isinstance(full_name, str) or not full_name.strip():
            raise ValueError("Each assignee must include an employee ID and name.")
        normalized.append({"employee_id": employee_id, "full_name": full_name.strip()})
    ids = [a["employee_id"] for a in normalized]
    if any(i < 1 for i in ids):
        raise ValueError("Employee IDs must be positive integers.")
    if len(set(ids)) != len(ids):
        raise ValueError("An employee cannot be assigned more than once.")
    return normalized


def create_project_with_assignments(user, name, assignees, description="", deadline=None,
                                    client_id=None, dry_run=False, require_assignees=True):
    _require_staff(user, "create and assign projects")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Project name is required.")
    if len(name.strip()) > 120:
        raise ValueError("Project name must be 120 characters or fewer.")
    if description is None:
        description = ""
    if not isinstance(description, str):
        raise ValueError("Project description must be text.")
    assignees = assignees or []
    if not isinstance(assignees, (list, tuple)):
        raise ValueError("Assignees must be a list.")
    if require_assignees and not assignees:
        raise ValueError("Select at least one employee to assign.")
    normalized = _normalize_assignees(assignees)
    employee_ids = [a["employee_id"] for a in normalized]

    if deadline is not None:
        if not isinstance(deadline, (str, date)):
            raise ValueError("Deadline must use YYYY-MM-DD format.")
        deadline = deadline.isoformat() if isinstance(deadline, date) else deadline.strip()
        if deadline:
            parsed = _parse_date(deadline, "Deadline")
            if parsed.isoformat() != deadline:
                raise ValueError("Deadline must use YYYY-MM-DD format.")
            if parsed < timeutil.today():
                raise ValueError("The deadline cannot be in the past.")
        else:
            deadline = None

    with get_conn() as c:
        if client_id is not None:
            client_id = _int(client_id, "client_id")
            if not c.execute("SELECT 1 FROM clients WHERE id=?", (client_id,)).fetchone():
                raise ValueError("Client not found.")
        by_id = {}
        if employee_ids:
            marks = ",".join("?" for _ in employee_ids)
            by_id = {r["id"]: r["full_name"] for r in c.execute(
                f"SELECT id,full_name FROM employees WHERE active=1 AND is_system_profile=0 AND id IN ({marks})", employee_ids)}
        missing = [i for i in employee_ids if i not in by_id]
        if missing:
            raise ValueError("Employee ID(s) not found or inactive: " + ", ".join(map(str, missing)))
        for a in normalized:
            actual = by_id[a["employee_id"]]
            if actual.casefold() != a["full_name"].casefold():
                raise ValueError(f"Employee ID {a['employee_id']} belongs to {actual}, not {a['full_name']}.")
        assigned = [{"id": i, "full_name": by_id[i]} for i in employee_ids]
        info = {"name": name.strip(), "assigned_employees": assigned, "deadline": deadline,
                "client_id": client_id}
        if dry_run:
            return info
        cur = c.execute(
            """INSERT INTO projects(name,client_id,description,start_date,deadline,status,progress)
               VALUES(?,?,?,?,?,'Not Started',0)""",
            (name.strip(), client_id, description.strip(), timeutil.today().isoformat(), deadline))
        project_id = cur.lastrowid
        c.executemany("INSERT INTO project_assignments(project_id,employee_id) VALUES(?,?)",
                      [(project_id, i) for i in employee_ids])
        _log(c, user, "project_created",
             f"Project #{project_id}; assigned employee IDs: " + ", ".join(map(str, employee_ids)))
    return {"project_id": project_id, **info,
            "message": "Project created" + (" and employees assigned." if employee_ids else ".")}


def add_project(user, name, client_id, description, deadline, assignees=None):
    return create_project_with_assignments(
        user, name, assignees or [], description=description, deadline=deadline,
        client_id=client_id, require_assignees=False)


def update_project(user, project_id, status, progress):
    _require_staff(user, "update projects")
    if status not in PROJECT_STATUSES:
        raise ValueError("Invalid project status.")
    progress = _int(progress, "Progress")
    if not 0 <= progress <= 100:
        raise ValueError("Progress must be between 0 and 100.")
    if status == "Completed":
        progress = 100
    project_id = _int(project_id, "project_id")
    with get_conn() as c:
        cur = c.execute("UPDATE projects SET status=?,progress=? WHERE id=?", (status, progress, project_id))
        if cur.rowcount == 0:
            raise ValueError("Project not found.")
        _log(c, user, "project_updated", f"Project #{project_id}: {status}, {progress}%")
    return {"project_id": project_id, "status": status, "progress": progress}


def assign_employee_to_project(user, project_id, employee_id):
    _require_staff(user, "assign employees to projects")
    project_id, employee_id = _int(project_id, "project_id"), _int(employee_id, "employee_id")
    with get_conn() as c:
        if not c.execute("SELECT 1 FROM projects WHERE id=?", (project_id,)).fetchone():
            raise ValueError("Project not found.")
        if not c.execute("SELECT 1 FROM employees WHERE id=? AND active=1 AND is_system_profile=0", (employee_id,)).fetchone():
            raise ValueError("Employee not found or inactive.")
        if c.execute("SELECT 1 FROM project_assignments WHERE project_id=? AND employee_id=?",
                     (project_id, employee_id)).fetchone():
            raise ValueError("That employee is already assigned to the project.")
        c.execute("INSERT INTO project_assignments(project_id,employee_id) VALUES(?,?)",
                  (project_id, employee_id))
        _log(c, user, "project_assignment_added", f"Project #{project_id}, employee #{employee_id}")
    return {"project_id": project_id, "employee_id": employee_id, "message": "Employee assigned."}


# ------------------------------------------------------------------- tasks
def list_tasks(user, status=None, overdue_only=False):
    if status is not None and status not in TASK_STATUSES:
        raise ValueError(f"Invalid task status. Use one of: {', '.join(TASK_STATUSES)}.")
    sql = """SELECT t.id,t.title,t.deadline,t.status,t.project_id,p.name AS project_name,
                    t.assigned_employee_id,e.full_name AS assigned_employee
             FROM tasks t
             LEFT JOIN projects p ON p.id=t.project_id
             LEFT JOIN employees e ON e.id=t.assigned_employee_id"""
    conditions, args = [], []
    if user["role"] == "Employee":
        own = _own_employee_id(user)
        conditions.append("(t.assigned_employee_id=? OR t.project_id IN "
                          "(SELECT project_id FROM project_assignments WHERE employee_id=?))")
        args.extend((own, own))
    if status:
        conditions.append("t.status=?")
        args.append(status)
    if overdue_only:
        conditions.append("t.deadline < ? AND t.status != 'Done'")
        args.append(timeutil.today().isoformat())
    if conditions:
        sql += " WHERE " + " AND ".join(conditions)
    sql += f" ORDER BY t.deadline LIMIT {RESULT_LIMIT}"
    with get_conn() as c:
        return [dict(r) for r in c.execute(sql, args).fetchall()]


def create_task(user, project_id, title, assigned_employee_id=None, deadline=None):
    _require_staff(user, "create tasks")
    title = (title or "").strip()
    if not title:
        raise ValueError("Task title is required.")
    project_id = _int(project_id, "project_id")
    deadline_text = _parse_date(deadline, "Deadline").isoformat() if deadline else None
    with get_conn() as c:
        if not c.execute("SELECT 1 FROM projects WHERE id=?", (project_id,)).fetchone():
            raise ValueError("Project not found.")
        if assigned_employee_id is not None:
            assigned_employee_id = _int(assigned_employee_id, "assigned_employee_id")
            if not c.execute("SELECT 1 FROM employees WHERE id=? AND active=1 AND is_system_profile=0",
                             (assigned_employee_id,)).fetchone():
                raise ValueError("Assigned employee not found or inactive.")
            if not c.execute("SELECT 1 FROM project_assignments WHERE project_id=? AND employee_id=?",
                             (project_id, assigned_employee_id)).fetchone():
                raise ValueError("Assign the employee to the project before giving them a task in it.")
        cur = c.execute(
            "INSERT INTO tasks(project_id,title,assigned_employee_id,deadline) VALUES(?,?,?,?)",
            (project_id, title, assigned_employee_id, deadline_text))
        _log(c, user, "task_created", f"Task #{cur.lastrowid} in project #{project_id}")
    return {"task_id": cur.lastrowid, "message": "Task created."}


def update_task_status(user, task_id, status):
    if status not in TASK_STATUSES:
        raise ValueError(f"Invalid task status. Use one of: {', '.join(TASK_STATUSES)}.")
    task_id = _int(task_id, "task_id")
    with get_conn() as c:
        row = c.execute("SELECT assigned_employee_id FROM tasks WHERE id=?", (task_id,)).fetchone()
        if not row:
            raise ValueError("Task not found.")
        if user["role"] == "Employee" and row["assigned_employee_id"] != _own_employee_id(user):
            raise PermissionError("You can only update tasks assigned to you.")
        c.execute("UPDATE tasks SET status=? WHERE id=?", (status, task_id))
        _log(c, user, "task_status_updated", f"Task #{task_id}: {status}")
    return {"task_id": task_id, "status": status}


# ----------------------------------------------------------------- clients
def list_clients(user):
    sql = "SELECT DISTINCT c.id,c.name,c.contact_name,c.email,c.notes FROM clients c"
    args = []
    if user["role"] == "Employee":
        sql += """ JOIN projects p ON p.client_id=c.id
                   JOIN project_assignments pa ON pa.project_id=p.id
                   WHERE pa.employee_id=?"""
        args.append(_own_employee_id(user))
    sql += f" ORDER BY c.name LIMIT {RESULT_LIMIT}"
    with get_conn() as c:
        return [dict(r) for r in c.execute(sql, args).fetchall()]


def create_client(user, name, contact_name="", email="", notes=""):
    _require_staff(user, "add clients")
    name = (name or "").strip()
    if not name:
        raise ValueError("Client name is required.")
    email = (email or "").strip()
    if email and not EMAIL_RE.fullmatch(email):
        raise ValueError("Enter a valid client email address or leave it blank.")
    with get_conn() as c:
        cur = c.execute("INSERT INTO clients(name,contact_name,email,notes) VALUES(?,?,?,?)",
                        (name, (contact_name or "").strip(), email, (notes or "").strip()))
        _log(c, user, "client_created", f"Client #{cur.lastrowid}")
    return {"client_id": cur.lastrowid, "message": "Client added."}


# -------------------------------------------------------------- attendance
def attendance_action(user, action):
    own = user.get("employee_id")
    if not own:
        raise ValueError("Your account is not linked to an employee profile.")
    if action not in ("check_in", "check_out"):
        raise ValueError("Unknown attendance action.")
    today, now = timeutil.today().isoformat(), timeutil.now_iso()
    with get_conn() as c:
        row = c.execute("SELECT * FROM attendance WHERE employee_id=? AND attendance_date=?",
                        (own, today)).fetchone()
        if action == "check_in":
            if row and row["check_in"]:
                raise ValueError("You have already checked in today.")
            if row:
                c.execute("UPDATE attendance SET check_in=? WHERE id=?", (now, row["id"]))
            else:
                c.execute("INSERT INTO attendance(employee_id,attendance_date,check_in) VALUES(?,?,?)",
                          (own, today, now))
        else:
            if not row or not row["check_in"]:
                raise ValueError("Check in before checking out.")
            if row["check_out"]:
                raise ValueError("You have already checked out today.")
            c.execute("UPDATE attendance SET check_out=? WHERE id=?", (now, row["id"]))
        _log(c, user, action, now)
    return {"action": action, "time": now}


def attendance_records(user, employee_id=None):
    if user["role"] == "Employee":
        own = _own_employee_id(user)
        if employee_id is not None and _int(employee_id, "employee_id") != own:
            raise PermissionError("You can only view your own attendance.")
        target = own
    else:
        target = _int(employee_id, "employee_id") if employee_id is not None else None
    sql = "SELECT a.*,e.full_name FROM attendance a JOIN employees e ON e.id=a.employee_id"
    args = []
    if target is not None:
        sql += " WHERE a.employee_id=?"
        args.append(target)
    sql += f" ORDER BY a.attendance_date DESC, a.id DESC LIMIT {RESULT_LIMIT}"
    with get_conn() as c:
        return [dict(r) for r in c.execute(sql, args).fetchall()]


def attendance_today(user):
    sql = """SELECT e.id AS employee_id,e.full_name,a.attendance_date,a.check_in,a.check_out
             FROM attendance a JOIN employees e ON e.id=a.employee_id
             WHERE a.attendance_date=? AND a.check_in IS NOT NULL"""
    args = [timeutil.today().isoformat()]
    if user["role"] == "Employee":
        sql += " AND a.employee_id=?"
        args.append(_own_employee_id(user))
    sql += " ORDER BY a.check_in"
    with get_conn() as c:
        return [dict(r) for r in c.execute(sql, args).fetchall()]


# ---------------------------------------------------------------- feedback
def save_feedback(user, category, message):
    if category not in FEEDBACK_CATEGORIES:
        raise ValueError("Invalid feedback category.")
    message = (message or "").strip()
    if not message:
        raise ValueError("Feedback cannot be empty.")
    if len(message) > 2000:
        raise ValueError("Feedback must be 2000 characters or fewer.")
    with get_conn() as c:
        cur = c.execute("INSERT INTO feedback(employee_id,category,message,created_at) VALUES(?,?,?,?)",
                        (user.get("employee_id"), category, message, timeutil.now_iso()))
        _log(c, user, "feedback_submitted", f"Feedback #{cur.lastrowid}")
    return {"feedback_id": cur.lastrowid, "status": "Open"}


def list_feedback(user):
    sql = "SELECT f.*,e.full_name FROM feedback f LEFT JOIN employees e ON e.id=f.employee_id"
    args = []
    if user["role"] == "Employee":
        sql += " WHERE f.employee_id=?"
        args.append(_own_employee_id(user))
    sql += f" ORDER BY f.created_at DESC, f.id DESC LIMIT {RESULT_LIMIT}"
    with get_conn() as c:
        return [dict(r) for r in c.execute(sql, args).fetchall()]


def update_feedback_status(user, feedback_id, status):
    _require_staff(user, "update feedback status")
    if status not in FEEDBACK_STATUSES:
        raise ValueError("Invalid feedback status.")
    feedback_id = _int(feedback_id, "feedback_id")
    with get_conn() as c:
        cur = c.execute("UPDATE feedback SET status=? WHERE id=?", (status, feedback_id))
        if cur.rowcount == 0:
            raise ValueError("Feedback not found.")
        _log(c, user, "feedback_status_updated", f"Feedback #{feedback_id}: {status}")
    return {"feedback_id": feedback_id, "status": status}


# ------------------------------------------------------------ email drafts
def save_email_draft(user, recipient, subject, body):
    if not (subject or "").strip() or not (body or "").strip():
        raise ValueError("Subject and body are required.")
    with get_conn() as c:
        cur = c.execute(
            "INSERT INTO email_drafts(created_by,recipient,subject,body,created_at) VALUES(?,?,?,?,?)",
            (user["id"], (recipient or "").strip(), subject.strip(), body.strip(), timeutil.now_iso()))
        _log(c, user, "email_draft_saved", f"Email draft #{cur.lastrowid}")
    return {"draft_id": cur.lastrowid, "message": "Draft saved."}


def list_email_drafts(user):
    """Drafts are private: every role (including admins) sees only their own."""
    with get_conn() as c:
        rows = c.execute(
            "SELECT * FROM email_drafts WHERE created_by=? ORDER BY created_at DESC, id DESC",
            (user["id"],)).fetchall()
    return [dict(r) for r in rows]


def resolve_employee_cc(user, instructions):
    if not instructions:
        return []
    clauses = re.split(
        r"[;.!?\n]|\bbut\b|\band\s+(?=(?:do not|don't|never|not)\b)", instructions, flags=re.IGNORECASE)
    positive = [
        clause for clause in clauses
        if not re.search(r"\b(?:do not|don't|never|not)\s+(?:cc|copy|add)\b", clause, re.IGNORECASE)
        and re.search(r"\bcc\b|\bc\.c\.\s*|\bcopy\b|\badd\b.{0,40}\bto\s+cc\b", clause, re.IGNORECASE)
    ]
    if not positive:
        return []
    visible = list_employees(user)
    requested = [
        e for e in visible
        if e.get("full_name") and re.search(
            rf"(?<!\w){re.escape(e['full_name'])}(?!\w)", " ".join(positive), re.IGNORECASE)
    ]
    if not requested:
        raise ValueError("CC instructions must explicitly name an employee visible to your account.")
    names = {e["full_name"].casefold() for e in requested}
    if any(sum((e.get("full_name") or "").casefold() == n for e in visible) > 1 for n in names):
        raise ValueError("A CC employee name matches multiple records; use a unique full name.")
    emails = []
    for employee in requested:
        email = (employee.get("email") or "").strip()
        if not email:
            raise ValueError(f"No email address is recorded for {employee['full_name']}.")
        if email not in emails:
            emails.append(email)
    return emails


# ------------------------------------------------- dashboard & briefing
def dashboard_stats(user):
    projects = list_projects(user)
    leaves = list_leave_requests(user, "Pending")
    with get_conn() as c:
        today = timeutil.today().isoformat()
        if user["role"] == "Employee":
            own = _own_employee_id(user)
            emp_count = 1
            att = c.execute("""SELECT COUNT(*) FROM attendance WHERE employee_id=? AND attendance_date=?
                               AND check_in IS NOT NULL""", (own, today)).fetchone()[0]
            fb = c.execute("SELECT COUNT(*) FROM feedback WHERE employee_id=? AND status='Open'",
                           (own,)).fetchone()[0]
        else:
            emp_count = c.execute(
                "SELECT COUNT(*) FROM employees WHERE active=1 AND is_system_profile=0").fetchone()[0]
            att = c.execute("""SELECT COUNT(*) FROM attendance WHERE attendance_date=?
                               AND check_in IS NOT NULL""", (today,)).fetchone()[0]
            fb = c.execute("SELECT COUNT(*) FROM feedback WHERE status='Open'").fetchone()[0]
    return {"employees": emp_count, "projects": len(projects), "pending_leaves": len(leaves),
            "checked_in_today": att, "open_feedback": fb,
            "overdue_projects": len(list_projects(user, overdue_only=True))}


def manager_briefing_data(user):
    """Deterministic facts for the manager briefing (the LLM only narrates these)."""
    _require_staff(user, "view the manager briefing")
    today = timeutil.today()
    pending = list_leave_requests(user, "Pending")
    for row in pending:
        try:
            conflict = leave_conflicts(user, row["id"])
            row["coverage_risk"], row["coverage_note"] = conflict["risk"], conflict["note"]
        except (ValueError, PermissionError):
            row["coverage_risk"], row["coverage_note"] = "Unknown", ""
    with get_conn() as c:
        working_today = is_working_day(today, c)
        not_in = []
        if working_today:
            not_in = [r["full_name"] for r in c.execute(
                """SELECT e.full_name FROM employees e
                   WHERE e.active=1 AND e.is_system_profile=0
                     AND e.id NOT IN (SELECT employee_id FROM attendance
                                      WHERE attendance_date=? AND check_in IS NOT NULL)
                     AND e.id NOT IN (SELECT employee_id FROM leave_requests
                                      WHERE status='Approved' AND start_date<=? AND end_date>=?)
                   ORDER BY e.full_name""", (today.isoformat(),) * 3).fetchall()]
        open_feedback = c.execute("SELECT COUNT(*) FROM feedback WHERE status='Open'").fetchone()[0]
    return {
        "date": today.isoformat(), "working_day": working_today,
        "overdue_projects": list_projects(user, overdue_only=True),
        "blocked_projects": list_projects(user, status="Blocked"),
        "overdue_tasks": list_tasks(user, overdue_only=True),
        "pending_leaves": pending,
        "not_checked_in_today": not_in,
        "open_feedback": open_feedback,
    }
