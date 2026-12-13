import logging
import os
import traceback
from datetime import timedelta

import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from agents.briefing_agent import generate_briefing  # noqa: E402
from agents.main_agent import run_main_agent  # noqa: E402
from agents._shared import LLMError  # noqa: E402
from agents.mail_agent import draft_email  # noqa: E402
from database.db import init_db, seed_demo_data  # noqa: E402
from services import actions, auth, chat_store, gmail, knowledge_base, timeutil, tracing  # noqa: E402
from services import operations as ops  # noqa: E402

logger = logging.getLogger(__name__)
DEBUG = os.getenv("APP_DEBUG", "0") == "1"

st.set_page_config(page_title="HR AI Management System", page_icon="🏢", layout="wide")


@st.cache_resource
def bootstrap():
    init_db()
    seed_demo_data(auth.hash_password)
    return True


bootstrap()


# ------------------------------------------------------------------ helpers
def _stretch(function):
    """Full-width keyword that works on both new (width=) and older (use_container_width=) Streamlit."""
    import inspect

    try:
        params = inspect.signature(function).parameters
    except (TypeError, ValueError):
        params = {}
    return {"width": "stretch"} if "width" in params else {"use_container_width": True}


def show_table(rows, columns=None):
    if not rows:
        st.info("No records to show.")
        return
    df = pd.DataFrame(rows)
    if columns:
        df = df[[c for c in columns if c in df.columns]]
    st.dataframe(df, hide_index=True, **_stretch(st.dataframe))


def flash(kind, text):
    st.session_state.setdefault("flash", []).append((kind, text))


def show_flash():
    for kind, text in st.session_state.pop("flash", []):
        getattr(st, kind)(text)


def safe_call(function, *args, **kwargs):
    """Run an operation; show user-level errors nicely. Returns (ok, result)."""
    try:
        return True, function(*args, **kwargs)
    except (ValueError, PermissionError, auth.LoginLocked) as error:
        st.error(str(error))
    except Exception as error:
        logger.exception("Unexpected error")
        st.error("Something went wrong. Please try again.")
        if DEBUG:
            st.code("".join(traceback.format_exception(error)))
    return False, None


def gmail_creds():
    return st.session_state.get("gmail_credentials")


def logout():
    for key in list(st.session_state.keys()):
        del st.session_state[key]


# ---------------------------------------------------------------- sign-in
def login_screen():
    st.title("🏢 HR AI Management System")
    st.caption("Sign in to continue.")
    with st.form("login"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Sign in", type="primary")
    if submitted:
        try:
            user = auth.authenticate(username, password)
        except auth.LoginLocked as error:
            st.error(str(error))
            return
        if user:
            st.session_state.user = user
            st.rerun()
        st.error("Invalid username or password.")
    if os.getenv("SHOW_DEMO_ACCOUNTS", "1") != "0":
        st.info("Demo accounts (course project):")
        st.markdown(
            "- **Admin:** `admin` / `Admin123!`\n"
            "- **Manager:** `manager` / `Manager123!`\n"
            "- **Employee:** `employee` / `Employee123!`")
        st.caption("Set SHOW_DEMO_ACCOUNTS=0 in .env to hide this box.")


def force_password_change(user):
    st.title("Set a new password")
    st.warning("You are using a temporary password. Choose your own password to continue.")
    with st.form("force_pw"):
        current = st.text_input("Temporary password", type="password")
        new = st.text_input(f"New password (min {auth.MIN_PASSWORD_LENGTH} characters)", type="password")
        again = st.text_input("Repeat new password", type="password")
        submitted = st.form_submit_button("Change password", type="primary")
    if submitted:
        if new != again:
            st.error("The new passwords do not match.")
        else:
            ok, _ = safe_call(auth.change_password, user["id"], current, new)
            if ok:
                flash("success", "Password changed.")
                st.rerun()
    if st.button("Sign out"):
        logout()
        st.rerun()


# ------------------------------------------------------------- AI assistant
def render_trace(run_id):
    summary = tracing.run_summary(run_id)
    st.caption(
        f"⏱ {summary['latency_ms'] / 1000:.1f}s · {summary['llm_calls']} model call(s) · "
        f"{summary['prompt_tokens'] + summary['completion_tokens']} tokens · "
        f"{len(summary['tool_calls'])} tool call(s)"
        + (f" · ⚠ {summary['errors']} error(s)" if summary["errors"] else ""))
    events = tracing.run_events(run_id)
    show_table(
        [{"step": i + 1, "agent": e["agent"], "type": e["event"], "name": e["name"],
          "ms": e["latency_ms"], "tokens": e["prompt_tokens"] + e["completion_tokens"],
          "ok": "✓" if e["ok"] else "✗", "arguments / error": e["detail"]}
         for i, e in enumerate(events)])


def render_pending_actions(user):
    pending = actions.list_pending(user)
    if not pending:
        return
    st.divider()
    st.subheader("⏳ Waiting for your confirmation")
    st.caption("The assistant can only *prepare* these. Nothing happens until you confirm.")
    for action in pending:
        with st.container(border=True):
            st.markdown(f"**{action['summary']}**")
            if action["kind"] == "send_email":
                with st.expander("Preview full email"):
                    st.text(f"To: {action['payload']['recipient']}\nCc: {action['payload'].get('cc', '')}\n"
                            f"Subject: {action['payload']['subject']}\n\n{action['payload']['body']}")
            for warning in action["warnings"]:
                st.warning(warning)
            confirm_col, cancel_col, _ = st.columns([1, 1, 4])
            if confirm_col.button("✅ Confirm", key=f"confirm_{action['id']}", type="primary"):
                ok, _ = safe_call(actions.confirm, user, action["id"], gmail_creds())
                if ok:
                    flash("success", f"Done: {action['summary']}")
                st.rerun()
            if cancel_col.button("✖ Cancel", key=f"cancel_{action['id']}"):
                safe_call(actions.cancel, user, action["id"])
                st.rerun()


def page_assistant(user):
    st.title("🤖 AI Assistant")
    st.caption("Ask about leave, projects, attendance, HR policies or email. "
               "Specialist agents look up real data; write actions need your confirmation.")
    if gmail.has_required_gmail_scopes(gmail_creds()):
        st.success("Gmail is connected for the assistant.")
    else:
        st.info("Email questions need Gmail: connect it in **Email Assistant**.")
    if not os.getenv("GROQ_API_KEY"):
        st.error("GROQ_API_KEY is missing. Add it to your .env file to use the assistant.")

    messages = chat_store.load_messages(user["id"])
    if messages and st.button("🗑 Clear conversation"):
        chat_store.clear_messages(user["id"])
        st.rerun()
    assistant_runs = [m for m in messages if m["role"] == "assistant" and m.get("run_id")]
    for index, message in enumerate(messages):
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and message.get("run_id") and message in assistant_runs[-3:]:
                with st.expander("🔍 How the agents answered (trace)"):
                    render_trace(message["run_id"])

    prompt = st.chat_input("Ask the HR assistant…")
    if prompt:
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Agents are working…"):
                try:
                    result = run_main_agent(prompt, user, messages, gmail_credentials=gmail_creds())
                except (LLMError, RuntimeError) as error:
                    st.error(str(error))
                    result = None
                except Exception as error:
                    logger.exception("Assistant failed")
                    st.error("Something went wrong while answering. Please try again.")
                    if DEBUG:
                        st.code("".join(traceback.format_exception(error)))
                    result = None
        if result:
            chat_store.save_message(user["id"], "user", prompt)
            chat_store.save_message(user["id"], "assistant", result.answer, result.run_id)
            st.rerun()
    render_pending_actions(user)


# --------------------------------------------------------------- dashboard
def page_dashboard(user):
    st.title("Dashboard")
    stats = ops.dashboard_stats(user)
    cols = st.columns(5)
    cols[0].metric("Employees" if user["role"] != "Employee" else "Profile", stats["employees"])
    cols[1].metric("Projects", stats["projects"], delta=f"{stats['overdue_projects']} overdue" if stats["overdue_projects"] else None, delta_color="inverse")
    cols[2].metric("Pending leaves", stats["pending_leaves"])
    cols[3].metric("Checked in today", stats["checked_in_today"])
    cols[4].metric("Open feedback", stats["open_feedback"])
    projects = ops.list_projects(user)
    if projects:
        left, right = st.columns(2)
        counts = pd.Series([p["status"] for p in projects]).value_counts().reset_index()
        counts.columns = ["Status", "Projects"]
        show_chart(left, px.pie(counts, names="Status", values="Projects", title="Projects by status"))
        show_chart(right, px.bar(pd.DataFrame(projects), x="name", y="progress",
                                 title="Project progress (%)", range_y=[0, 100]))
    st.subheader("Pending actions waiting for you")
    pending = actions.list_pending(user)
    st.write(f"{len(pending)} action(s) waiting in the AI Assistant." if pending else "None.")


def show_chart(container, figure):
    """Render a Plotly chart; works across Streamlit versions."""
    container.plotly_chart(figure, **_stretch(container.plotly_chart))


# ---------------------------------------------------------------- briefing
def page_briefing(user):
    st.title("📋 Manager Briefing")
    st.caption("Facts are computed from the database; the AI only summarises and prioritises them.")
    use_ai = st.checkbox("Add AI recommendations (uses Groq)", value=bool(os.getenv("GROQ_API_KEY")))
    if st.button("Generate briefing", type="primary"):
        with st.spinner("Collecting facts…"):
            ok, result = safe_call(generate_briefing, user, use_ai)
        if ok:
            st.session_state.briefing = result
    result = st.session_state.get("briefing")
    if result:
        if result["ai_error"]:
            st.warning(f"AI recommendations unavailable: {result['ai_error']}")
        if result["narrative"]:
            st.subheader("AI recommendations")
            st.markdown(result["narrative"])
        st.subheader("Facts")
        st.markdown(result["markdown"])


# ------------------------------------------------------------------- leave
def page_leave(user):
    st.title("Leave Management")
    if user.get("employee_id"):
        balance = ops.get_leave_balance(user)
        cols = st.columns(4)
        cols[0].metric(f"Annual allowance {balance['year']}", balance["annual_leave_days"])
        cols[1].metric("Approved days used", balance["approved_days_used"])
        cols[2].metric("Pending days", balance["pending_days"])
        cols[3].metric("Available to request", balance["available_days"])
        st.caption("Counted in working days: weekends and company holidays are excluded.")

        st.subheader("Request leave")
        today = timeutil.today()
        c1, c2 = st.columns(2)
        start = c1.date_input("Start date", min_value=today, value=today + timedelta(days=1), key="leave_start")
        end = c2.date_input("End date", min_value=today, value=today + timedelta(days=1), key="leave_end")
        reason = st.text_area("Reason", key="leave_reason", max_chars=500)
        if end >= start:
            with_holidays = {h["holiday_date"] for h in ops.list_holidays()}
            st.caption(f"This request counts as **{ops.working_days_between(start, end, with_holidays)}** working day(s).")
        if st.button("Submit leave request", type="primary"):
            ok, result = safe_call(ops.create_leave_request, user, start, end, reason)
            if ok:
                flash("success", result["message"])
                st.rerun()
        st.subheader("My leave requests")
        mine = [r for r in ops.list_leave_requests(user) if r["employee_id"] == user["employee_id"]]
        show_table(mine, ["id", "start_date", "end_date", "working_days", "reason", "status", "decided_by", "manager_comment"])
    elif user["role"] == "Employee":
        st.warning("Your account is not linked to an employee profile. Ask an administrator to fix this.")

    if user["role"] in ("Manager", "Admin"):
        st.divider()
        st.subheader("Review pending requests")
        if user["role"] == "Admin":
            st.caption("Admins can only decide requests submitted by managers; other requests go to a manager.")
        pending = ops.list_leave_requests(user, "Pending")
        if not pending:
            st.info("No pending requests.")
        for row in pending:
            with st.expander(f"#{row['id']} · {row['full_name']} · {row['start_date']} → {row['end_date']} "
                             f"({row['working_days']} working days)"):
                st.write(f"**Reason:** {row['reason']}")
                ok, conflict = safe_call(ops.leave_conflicts, user, row["id"])
                if ok:
                    badge = {"Low": "🟢", "Medium": "🟠", "High": "🔴"}.get(conflict["risk"], "⚪")
                    st.write(f"{badge} **Coverage risk: {conflict['risk']}.** {conflict['note']}")
                    if conflict["overlapping"]:
                        show_table(conflict["overlapping"], ["full_name", "start_date", "end_date", "status"])
                comment = st.text_input("Comment (optional)", key=f"cm_{row['id']}")
                approve_col, reject_col, _ = st.columns([1, 1, 4])
                for label, decision, column in (("Approve", "Approved", approve_col), ("Reject", "Rejected", reject_col)):
                    if column.button(label, key=f"{decision}_{row['id']}"):
                        ok, _ = safe_call(ops.decide_leave, user, row["id"], decision, comment)
                        if ok:
                            flash("success", f"Request #{row['id']} {decision.lower()}.")
                            st.rerun()
        st.subheader("All leave requests")
        show_table(ops.list_leave_requests(user),
                   ["id", "full_name", "start_date", "end_date", "working_days", "status", "decided_by", "manager_comment"])


# ---------------------------------------------------------------- projects
def page_projects(user):
    st.title("Projects, Tasks & Clients")
    is_staff = user["role"] in ("Manager", "Admin")
    tab_projects, tab_tasks, tab_clients = st.tabs(["Projects", "Tasks", "Clients"])

    with tab_projects:
        projects = ops.list_projects(user)
        show_table(projects, ["id", "name", "client_name", "assignees", "status", "progress", "deadline"])
        if is_staff:
            employees = ops.list_employees(user)
            clients = ops.list_clients(user)
            with st.expander("➕ Create project"):
                name = st.text_input("Project name", key="np_name")
                description = st.text_area("Description", key="np_desc")
                client = st.selectbox("Client", [None] + clients, format_func=lambda c: "— none —" if c is None else c["name"], key="np_client")
                deadline = st.date_input("Deadline", min_value=timeutil.today(), value=timeutil.today() + timedelta(days=30), key="np_deadline")
                chosen = st.multiselect("Assign employees", employees, format_func=lambda e: e["full_name"], key="np_assign")
                if st.button("Create project", type="primary"):
                    assignees = [{"employee_id": e["id"], "full_name": e["full_name"]} for e in chosen]
                    ok, result = safe_call(ops.add_project, user, name, client["id"] if client else None,
                                           description, deadline, assignees)
                    if ok:
                        flash("success", result["message"])
                        st.rerun()
            if projects:
                with st.expander("✏️ Update status / progress"):
                    project = st.selectbox("Project", projects, format_func=lambda p: p["name"], key="up_project")
                    status = st.selectbox("Status", ops.PROJECT_STATUSES, index=ops.PROJECT_STATUSES.index(project["status"]) if project["status"] in ops.PROJECT_STATUSES else 0, key="up_status")
                    progress = st.slider("Progress %", 0, 100, int(project["progress"]), key="up_progress")
                    if st.button("Save changes"):
                        ok, _ = safe_call(ops.update_project, user, project["id"], status, progress)
                        if ok:
                            flash("success", "Project updated.")
                            st.rerun()
                with st.expander("👥 Assign employee to project"):
                    project = st.selectbox("Project", projects, format_func=lambda p: p["name"], key="as_project")
                    employee = st.selectbox("Employee", employees, format_func=lambda e: e["full_name"], key="as_employee")
                    if st.button("Assign"):
                        ok, result = safe_call(ops.assign_employee_to_project, user, project["id"], employee["id"])
                        if ok:
                            flash("success", result["message"])
                            st.rerun()

    with tab_tasks:
        f1, f2 = st.columns(2)
        status_filter = f1.selectbox("Status", ["All"] + list(ops.TASK_STATUSES), key="task_filter")
        overdue = f2.checkbox("Overdue only", key="task_overdue")
        tasks = ops.list_tasks(user, None if status_filter == "All" else status_filter, overdue)
        show_table(tasks, ["id", "title", "project_name", "assigned_employee", "deadline", "status"])
        own = [t for t in tasks if user.get("employee_id") and t["assigned_employee_id"] == user["employee_id"]]
        updatable = tasks if is_staff else own
        if updatable:
            with st.expander("Update task status" + ("" if is_staff else " (your tasks)")):
                task = st.selectbox("Task", updatable, format_func=lambda t: f"#{t['id']} {t['title']}", key="ut_task")
                new_status = st.selectbox("New status", ops.TASK_STATUSES, key="ut_status")
                if st.button("Update task"):
                    ok, _ = safe_call(ops.update_task_status, user, task["id"], new_status)
                    if ok:
                        flash("success", "Task updated.")
                        st.rerun()
        if is_staff and ops.list_projects(user):
            with st.expander("➕ Create task"):
                projects = ops.list_projects(user)
                project = st.selectbox("Project", projects, format_func=lambda p: p["name"], key="nt_project")
                title = st.text_input("Task title", key="nt_title")
                assignee = st.selectbox("Assign to (optional)", [None] + ops.list_employees(user),
                                        format_func=lambda e: "— unassigned —" if e is None else e["full_name"], key="nt_assignee")
                due = st.date_input("Deadline", value=timeutil.today() + timedelta(days=7), key="nt_due")
                if st.button("Create task", type="primary"):
                    ok, result = safe_call(ops.create_task, user, project["id"], title, assignee["id"] if assignee else None, due)
                    if ok:
                        flash("success", result["message"])
                        st.rerun()

    with tab_clients:
        show_table(ops.list_clients(user), ["id", "name", "contact_name", "email", "notes"])
        if is_staff:
            with st.expander("➕ Add client"):
                name = st.text_input("Client name", key="nc_name")
                contact = st.text_input("Contact person", key="nc_contact")
                email = st.text_input("Contact email", key="nc_email")
                notes = st.text_area("Notes", key="nc_notes")
                if st.button("Add client", type="primary"):
                    ok, result = safe_call(ops.create_client, user, name, contact, email, notes)
                    if ok:
                        flash("success", result["message"])
                        st.rerun()


# -------------------------------------------------------------- attendance
def page_attendance(user):
    st.title("Attendance")
    if user.get("employee_id"):
        c1, c2, _ = st.columns([1, 1, 4])
        if c1.button("Check in", type="primary"):
            ok, _ = safe_call(ops.attendance_action, user, "check_in")
            if ok:
                flash("success", "Checked in.")
                st.rerun()
        if c2.button("Check out"):
            ok, _ = safe_call(ops.attendance_action, user, "check_out")
            if ok:
                flash("success", "Checked out.")
                st.rerun()
    if user["role"] in ("Manager", "Admin"):
        st.subheader("In today")
        show_table(ops.attendance_today(user), ["full_name", "check_in", "check_out"])
    st.subheader("Records")
    show_table(ops.attendance_records(user), ["full_name", "attendance_date", "check_in", "check_out"])


# ---------------------------------------------------------------- feedback
def page_feedback(user):
    st.title("Feedback")
    with st.form("feedback"):
        category = st.selectbox("Category", ops.FEEDBACK_CATEGORIES)
        message = st.text_area("Your feedback", max_chars=2000)
        submitted = st.form_submit_button("Submit feedback", type="primary")
    if submitted:
        ok, _ = safe_call(ops.save_feedback, user, category, message)
        if ok:
            flash("success", "Thank you for your feedback.")
            st.rerun()
    items = ops.list_feedback(user)
    show_table(items, ["id", "full_name", "category", "message", "status", "created_at"])
    if user["role"] in ("Manager", "Admin") and items:
        with st.expander("Update feedback status"):
            item = st.selectbox("Feedback", items, format_func=lambda f: f"#{f['id']} {f['message'][:50]}", key="fb_item")
            status = st.selectbox("Status", ops.FEEDBACK_STATUSES, key="fb_status")
            if st.button("Save status"):
                ok, _ = safe_call(ops.update_feedback_status, user, item["id"], status)
                if ok:
                    st.rerun()


# --------------------------------------------------------- email assistant
def page_email(user):
    st.title("✉️ Email Assistant")
    st.write("Connect Gmail so the AI assistant can search relevant messages, create drafts, and prepare emails "
             "for your confirmation. Emails are **never sent without your Confirm click**.")
    st.caption("Gmail sign-in opens a browser window on the machine running this app (local use only).")
    creds = gmail_creds()
    if creds is None:
        consent = st.checkbox("I understand that selected Gmail message content is sent to Groq for processing.")
        if st.button("Connect Gmail", disabled=not consent):
            try:
                credentials = gmail.authorize_gmail()
                if not gmail.has_required_gmail_scopes(credentials):
                    st.error("Google did not grant all required permissions. Reconnect and approve them all.")
                else:
                    st.session_state.gmail_credentials = credentials
                    st.session_state.gmail_address = gmail.gmail_profile(credentials)
                    st.rerun()
            except Exception:
                logger.exception("Gmail authorization failed")
                st.error("Unable to connect Gmail. Check your Google OAuth client file and try again.")
    else:
        st.success(f"Connected Gmail account: {st.session_state.get('gmail_address', '')}")
        if st.button("Disconnect Gmail"):
            st.session_state.pop("gmail_credentials", None)
            st.session_state.pop("gmail_address", None)
            st.rerun()

    st.subheader("Draft an email with AI")
    with st.form("email_draft"):
        recipient_role = st.text_input("Recipient / audience", "Team")
        recipient_email = st.text_input("Recipient email(s) (optional, comma-separated)")
        cc_text = st.text_input("CC instructions (optional)", placeholder="CC Asha Nair")
        purpose = st.text_input("Purpose")
        context = st.text_area("Key points to include")
        generate = st.form_submit_button("Generate draft", type="primary")
    if generate:
        if not purpose.strip():
            st.error("Enter the purpose of the email.")
        else:
            ok, text = safe_call(draft_email, purpose, context, recipient_role)
            if ok:
                st.session_state.email_draft = {"text": text, "recipient": recipient_email or recipient_role, "cc": cc_text}
    draft = st.session_state.get("email_draft")
    if draft:
        text = st.text_area("Generated draft (edit before using)", draft["text"], height=260)
        subject, _, body = text.partition("\n")
        subject = subject.replace("Subject:", "", 1).strip()
        body = body.strip()
        c1, c2 = st.columns(2)
        if c1.button("Save local draft"):
            ok, result = safe_call(ops.save_email_draft, user, draft["recipient"], subject, body)
            if ok:
                st.success(result["message"])
        if c2.button("Create Gmail draft", disabled=not gmail.has_required_gmail_scopes(creds)):
            def make_draft():
                cc = ops.resolve_employee_cc(user, draft["cc"])
                return gmail.create_gmail_draft(creds, draft["recipient"], cc, subject, body)
            ok, result = safe_call(make_draft)
            if ok:
                st.success("Gmail draft created. Review and send it from Gmail.")
    st.subheader("My saved drafts")
    show_table(ops.list_email_drafts(user), ["id", "recipient", "subject", "created_at"])


# --------------------------------------------------------------- employees
def page_employees(user):
    st.title("Employees")
    rows = ops.list_employees(user, include_system=True)
    show_table(rows, ["id", "full_name", "email", "department", "designation", "joining_date", "username", "account_role", "account_status"])
    if user["role"] != "Admin":
        st.caption("Only admins can add employees or manage accounts.")
        return
    with st.expander("➕ Add employee and create login"):
        with st.form("add_employee"):
            full_name = st.text_input("Full name")
            email = st.text_input("Email")
            department = st.text_input("Department")
            designation = st.text_input("Designation")
            joining = st.date_input("Joining date", value=timeutil.today())
            allowance = st.number_input("Annual leave days", 0, 60, 12)
            submitted = st.form_submit_button("Create employee", type="primary")
        if submitted:
            ok, result = safe_call(ops.add_employee, user, full_name, email, department, designation, joining, allowance)
            if ok:
                st.success(f"{result['message']}  Username: `{result['username']}`  Temporary password: `{result['temporary_password']}`")
                st.warning("Copy this password now. It is not shown again.")
    editable = [r for r in rows if not (r.get("designation") == "Admin" and not r.get("email"))]
    if editable:
        with st.expander("✏️ Edit employee details (fix emails, department, leave allowance)"):
            target = st.selectbox("Employee", editable, format_func=lambda r: r["full_name"], key="edit_emp")
            email = st.text_input("Email", value=target.get("email") or "", key=f"ee_mail_{target['id']}")
            department = st.text_input("Department", value=target.get("department") or "", key=f"ee_dep_{target['id']}")
            designation = st.text_input("Designation", value=target.get("designation") or "", key=f"ee_des_{target['id']}")
            current = ops.get_employee_details(user, target["id"])
            allowance = st.number_input("Annual leave days", 0, 60, int(current.get("annual_leave_days") or 12), key=f"ee_al_{target['id']}")
            if st.button("Save employee"):
                ok, result = safe_call(ops.update_employee, user, target["id"], email, department, designation, allowance)
                if ok:
                    flash("success", result["message"])
                    st.rerun()
    accounts = [r for r in rows if r.get("account_role") == "Employee" and r.get("account_status") == "Active"]
    if accounts:
        with st.expander("🔑 Reset password / revoke access"):
            target = st.selectbox("Employee", accounts, format_func=lambda r: f"{r['full_name']} ({r['username']})", key="acct")
            c1, c2 = st.columns(2)
            if c1.button("Generate temporary password"):
                ok, result = safe_call(ops.reset_employee_password, user, target["id"])
                if ok:
                    st.success(f"Temporary password for `{result['username']}`: `{result['temporary_password']}`")
            if c2.button("Revoke access"):
                ok, _ = safe_call(ops.revoke_employee_access, user, target["id"])
                if ok:
                    flash("success", "Access revoked.")
                    st.rerun()
    with st.expander("📅 Company holidays (not deducted from leave)"):
        show_table(ops.list_holidays(), ["holiday_date", "name"])
        d = st.date_input("Holiday date", key="hol_date")
        n = st.text_input("Holiday name", key="hol_name")
        if st.button("Save holiday"):
            ok, _ = safe_call(ops.add_holiday, user, d, n)
            if ok:
                st.rerun()


# ----------------------------------------------------------- observability
def page_observability(user):
    st.title("📈 Agent Observability")
    st.caption("Every assistant run is traced: model calls, tool calls, latency and token use. "
               "Set TRACE_STORE_CONTENT=0 in .env to avoid storing questions/arguments.")
    days = st.selectbox("Period", [1, 7, 30], index=1, format_func=lambda d: f"Last {d} day(s)")
    m = tracing.metrics_summary(days)
    cols = st.columns(5)
    cols[0].metric("Assistant runs", m["runs"])
    cols[1].metric("Avg run time", f"{m['avg_run_ms'] / 1000:.1f}s")
    cols[2].metric("Model calls", m["llm_calls"], delta=f"{m['llm_errors']} errors" if m["llm_errors"] else None, delta_color="inverse")
    cols[3].metric("Tool calls", m["tool_calls"])
    cols[4].metric("Tokens", m["prompt_tokens"] + m["completion_tokens"])
    if m["tools"]:
        st.subheader("Tool usage")
        df = pd.DataFrame(m["tools"])
        fig = px.bar(df, x="name", y="calls", color="agent", title="Tool calls by agent")
        show_chart(st, fig)
        show_table(m["tools"], ["agent", "name", "calls", "errors", "avg_ms"])
    st.subheader("Recent runs")
    show_table(m["recent"], ["created_at", "question", "latency_ms", "ok", "run_id"])
    run_id = st.text_input("Inspect a run (paste run_id)")
    if run_id.strip():
        render_trace(run_id.strip())


# --------------------------------------------------------------- my account
def page_account(user):
    st.title("My Account")
    st.write(f"**Username:** {user['username']}  \n**Role:** {user['role']}")
    with st.form("pw"):
        current = st.text_input("Current password", type="password")
        new = st.text_input(f"New password (min {auth.MIN_PASSWORD_LENGTH} characters)", type="password")
        again = st.text_input("Repeat new password", type="password")
        submitted = st.form_submit_button("Change password", type="primary")
    if submitted:
        if new != again:
            st.error("The new passwords do not match.")
        else:
            ok, result = safe_call(auth.change_password, user["id"], current, new)
            if ok:
                st.success(result["message"])


# -------------------------------------------------------------------- main
PAGES = {
    "🤖 AI Assistant": (page_assistant, ("Employee", "Manager", "Admin")),
    "📊 Dashboard": (page_dashboard, ("Employee", "Manager", "Admin")),
    "📋 Manager Briefing": (page_briefing, ("Manager", "Admin")),
    "🌴 Leave": (page_leave, ("Employee", "Manager", "Admin")),
    "📁 Projects": (page_projects, ("Employee", "Manager", "Admin")),
    "🕘 Attendance": (page_attendance, ("Employee", "Manager", "Admin")),
    "💬 Feedback": (page_feedback, ("Employee", "Manager", "Admin")),
    "✉️ Email Assistant": (page_email, ("Employee", "Manager", "Admin")),
    "👥 Employees": (page_employees, ("Manager", "Admin")),
    "📈 Observability": (page_observability, ("Manager", "Admin")),
    "👤 My Account": (page_account, ("Employee", "Manager", "Admin")),
}


def main():
    session_user = st.session_state.get("user")
    if not session_user:
        login_screen()
        return
    user = auth.load_user(session_user["id"])  # re-check on every run: revoked users are signed out
    if not user:
        logout()
        st.error("Your access has been revoked or your account no longer exists.")
        st.stop()
    st.session_state.user = user
    if user["must_change_password"]:
        force_password_change(user)
        return

    with st.sidebar:
        st.markdown(f"### 🏢 HR AI System\n**{user['username']}** · {user['role']}")
        pending = len(actions.list_pending(user))
        options = [name for name, (_, roles) in PAGES.items() if user["role"] in roles]
        page = st.radio("Navigate", options, label_visibility="collapsed")
        if pending:
            st.warning(f"⏳ {pending} action(s) waiting for confirmation in the AI Assistant.")
        policy = knowledge_base.policy_status()
        if not policy["found"]:
            st.caption("⚠ HR policy PDF not found: policy questions are unavailable. "
                       "Place HR_Knowledge.pdf in the project folder.")
        if st.button("Sign out"):
            logout()
            st.rerun()
    show_flash()
    PAGES[page][0](user)


main()
