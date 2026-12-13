"""Human-in-the-loop approvals for write actions requested through chat.

An agent can only *propose* a write (submit or decide leave, create a project, send an email).
The proposal is stored as a pending action; nothing happens until the signed-in user
clicks Confirm in the interface. This replaces keyword checks on the user's message,
and makes prompt-injected writes harmless: a model can propose, never execute.
"""
import json
from datetime import timedelta

from database.db import get_conn, log_activity
from services import gmail, timeutil, tracing
from services import operations as ops

KINDS = ("create_leave_request", "decide_leave", "create_project", "send_email")
TTL_MINUTES = 15
MAX_PENDING_PER_USER = 10


def _expire_old(conn):
    cutoff = (timeutil.now() - timedelta(minutes=TTL_MINUTES)).isoformat(timespec="seconds")
    conn.execute(
        "UPDATE pending_actions SET status='Expired', resolved_at=? WHERE status='Pending' AND created_at<?",
        (timeutil.now_iso(), cutoff))


def _known_addresses(conn):
    emails = {r[0].lower() for r in conn.execute(
        "SELECT email FROM employees WHERE active=1 AND email IS NOT NULL AND email<>''")}
    emails |= {r[0].lower() for r in conn.execute(
        "SELECT email FROM clients WHERE email IS NOT NULL AND email<>''")}
    return emails


def _describe(user, kind, payload):
    """Validate the payload (dry run) and return (normalised_payload, summary, warnings)."""
    warnings = []
    if kind == "create_leave_request":
        info = ops.create_leave_request(
            user, payload.get("start_date"), payload.get("end_date"), payload.get("reason"),
            dry_run=True)
        summary = (f"Submit leave request ({info['start_date']} to {info['end_date']}, "
                   f"{info['working_days']} working day(s)); reason: {info['reason']}")
        normalized = {
            "start_date": info["start_date"], "end_date": info["end_date"], "reason": info["reason"]}
        return normalized, summary, warnings

    if kind == "decide_leave":
        info = ops.decide_leave(user, payload.get("request_id"), payload.get("decision"),
                                payload.get("comment", ""), dry_run=True)
        verb = "Approve" if info["decision"] == "Approved" else "Reject"
        summary = (f"{verb} leave request #{info['request_id']} for {info['employee']} "
                   f"({info['start_date']} to {info['end_date']}, {info['working_days']} working day(s))")
        comment = (payload.get("comment") or "").strip()
        if comment:
            summary += f" with comment: “{comment}”"
        normalized = {"request_id": info["request_id"], "decision": info["decision"], "comment": comment}
        return normalized, summary, warnings

    if kind == "create_project":
        info = ops.create_project_with_assignments(
            user, payload.get("name"), payload.get("assignees"), payload.get("description", ""),
            payload.get("deadline"), dry_run=True)
        names = ", ".join(a["full_name"] for a in info["assigned_employees"])
        summary = f"Create project “{info['name']}”"
        if info["deadline"]:
            summary += f" (deadline {info['deadline']})"
        summary += f" and assign: {names}"
        normalized = {"name": info["name"], "assignees": [
            {"employee_id": a["id"], "full_name": a["full_name"]} for a in info["assigned_employees"]],
            "description": payload.get("description") or "", "deadline": info["deadline"]}
        return normalized, summary, warnings

    if kind == "send_email":
        checked = gmail.validate_outgoing_message(
            payload.get("recipient"), payload.get("subject"), payload.get("body"), payload.get("cc", ""))
        question = tracing.current_question().lower()
        with get_conn() as c:
            known = _known_addresses(c)
        for address in checked["to"] + checked["cc"]:
            if address.lower() not in known and address.lower() not in question:
                warnings.append(
                    f"{address} is not in your employee/client records and was not typed in your request. "
                    "Check it carefully before confirming.")
        summary = f"Send email to {', '.join(checked['to'])}"
        if checked["cc"]:
            summary += f" (cc {', '.join(checked['cc'])})"
        summary += f" — subject: “{checked['subject']}”"
        normalized = {"recipient": ", ".join(checked["to"]), "cc": ", ".join(checked["cc"]),
                      "subject": checked["subject"], "body": checked["body"]}
        return normalized, summary, warnings

    raise ValueError("Unknown action type.")


def propose(user, kind, payload):
    """Validate and store a pending action. Never executes it."""
    if kind not in KINDS:
        raise ValueError("Unknown action type.")
    normalized, summary, warnings = _describe(user, kind, payload)
    payload_json = json.dumps(normalized, sort_keys=True)
    with get_conn() as c:
        _expire_old(c)
        existing = c.execute(
            "SELECT id,summary FROM pending_actions WHERE user_id=? AND kind=? AND payload=? AND status='Pending'",
            (user["id"], kind, payload_json)).fetchone()
        if existing:
            action_id, summary = existing["id"], existing["summary"]
        else:
            pending = c.execute("SELECT COUNT(*) FROM pending_actions WHERE user_id=? AND status='Pending'",
                                (user["id"],)).fetchone()[0]
            if pending >= MAX_PENDING_PER_USER:
                raise ValueError("Too many actions are waiting for confirmation. Confirm or cancel some first.")
            cur = c.execute(
                """INSERT INTO pending_actions(user_id,kind,payload,summary,warnings,created_at)
                   VALUES(?,?,?,?,?,?)""",
                (user["id"], kind, payload_json, summary, json.dumps(warnings), timeutil.now_iso()))
            action_id = cur.lastrowid
            log_activity(user["id"], "action_proposed", f"{kind} #{action_id}", conn=c)
    return {
        "status": "awaiting_user_confirmation", "action_id": action_id, "summary": summary,
        "warnings": warnings,
        "message": "NOTHING HAS BEEN DONE YET. Tell the user the action is prepared and that they must "
                   "click Confirm in the confirmation panel below the chat to carry it out.",
    }


def list_pending(user):
    with get_conn() as c:
        _expire_old(c)
        rows = c.execute(
            "SELECT * FROM pending_actions WHERE user_id=? AND status='Pending' ORDER BY id",
            (user["id"],)).fetchall()
    result = []
    for row in rows:
        item = dict(row)
        item["payload"] = json.loads(item["payload"])
        item["warnings"] = json.loads(item["warnings"] or "[]")
        result.append(item)
    return result


def cancel(user, action_id):
    with get_conn() as c:
        cur = c.execute(
            "UPDATE pending_actions SET status='Cancelled', resolved_at=? WHERE id=? AND user_id=? AND status='Pending'",
            (timeutil.now_iso(), int(action_id), user["id"]))
        if cur.rowcount == 0:
            raise ValueError("This action is no longer pending.")
        log_activity(user["id"], "action_cancelled", f"#{action_id}", conn=c)
    return {"action_id": int(action_id), "status": "Cancelled"}


def _execute(user, kind, payload, gmail_credentials):
    if kind == "create_leave_request":
        return ops.create_leave_request(
            user, payload["start_date"], payload["end_date"], payload["reason"])
    if kind == "decide_leave":
        return ops.decide_leave(user, payload["request_id"], payload["decision"], payload.get("comment", ""))
    if kind == "create_project":
        return ops.create_project_with_assignments(
            user, payload["name"], payload["assignees"], payload.get("description", ""), payload.get("deadline"))
    if kind == "send_email":
        return gmail.send_gmail_message(gmail_credentials, payload["recipient"], payload["subject"],
                                        payload["body"], payload.get("cc", ""))
    raise ValueError("Unknown action type.")


def confirm(user, action_id, gmail_credentials=None):
    """Execute a pending action on behalf of the user who owns it."""
    action_id = int(action_id)
    with get_conn() as c:
        _expire_old(c)
        row = c.execute("SELECT * FROM pending_actions WHERE id=? AND user_id=?",
                        (action_id, user["id"])).fetchone()
        if not row or row["status"] != "Pending":
            raise ValueError("This action is no longer pending (it may have expired or been handled).")
        kind, payload = row["kind"], json.loads(row["payload"])
        if kind == "send_email" and not gmail.has_required_gmail_scopes(gmail_credentials):
            raise ValueError("Connect Gmail in Email Assistant before confirming an email.")
        claimed = c.execute("UPDATE pending_actions SET status='Executing' WHERE id=? AND status='Pending'",
                            (action_id,)).rowcount
        if claimed == 0:
            raise ValueError("This action is already being processed.")
    try:
        result = _execute(user, kind, payload, gmail_credentials)
    except Exception as error:
        with get_conn() as c:
            c.execute("UPDATE pending_actions SET status='Failed', result=?, resolved_at=? WHERE id=?",
                      (str(error)[:300], timeutil.now_iso(), action_id))
            log_activity(user["id"], "action_failed", f"{kind} #{action_id}", conn=c)
        raise
    with get_conn() as c:
        c.execute("UPDATE pending_actions SET status='Confirmed', result=?, resolved_at=? WHERE id=?",
                  (json.dumps(result, default=str)[:500], timeutil.now_iso(), action_id))
        log_activity(user["id"], "action_confirmed", f"{kind} #{action_id}", conn=c)
    return {"action_id": action_id, "kind": kind, "result": result}
