"""Lightweight agent observability: every run, LLM call and tool call is stored
in SQLite so the UI (and the evaluation harness) can inspect what the agents did.

Privacy: tool arguments and questions are stored truncated. Set
TRACE_STORE_CONTENT=0 to store only argument *names* and hide questions.
"""
import contextvars
import json
import logging
import os
import time
import uuid
from contextlib import contextmanager
from datetime import timedelta

from database.db import get_conn
from services import timeutil

logger = logging.getLogger(__name__)
_current = contextvars.ContextVar("trace_run", default=None)


class RunContext:
    def __init__(self, run_id, user_id, question):
        self.run_id = run_id
        self.user_id = user_id
        self.question = question or ""
        self.started = time.perf_counter()


def _store_content():
    return os.getenv("TRACE_STORE_CONTENT", "1") != "0"


def current_run():
    return _current.get()


def current_question():
    run = _current.get()
    return run.question if run else ""


def summarize_args(arguments):
    if not isinstance(arguments, dict):
        return ""
    if not _store_content():
        return ", ".join(sorted(arguments))
    try:
        return json.dumps(arguments, default=str, ensure_ascii=False)[:300]
    except Exception:
        return ""


def record(agent, event, name="", detail="", latency_ms=0, prompt_tokens=0,
           completion_tokens=0, ok=True):
    run = _current.get()
    if run is None:
        return
    try:
        with get_conn() as c:
            c.execute(
                """INSERT INTO agent_traces(run_id,user_id,agent,event,name,detail,latency_ms,
                       prompt_tokens,completion_tokens,ok,created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
                (run.run_id, run.user_id, agent, event, name, (detail or "")[:400], int(latency_ms),
                 int(prompt_tokens or 0), int(completion_tokens or 0), 1 if ok else 0,
                 timeutil.now_iso()))
    except Exception:  # tracing must never break the application
        logger.exception("Could not write trace event")


@contextmanager
def trace_run(user, label, question=""):
    run = RunContext(uuid.uuid4().hex[:12], (user or {}).get("id"), question)
    token = _current.set(run)
    ok = True
    try:
        yield run
    except Exception:
        ok = False
        raise
    finally:
        text = (question if _store_content() else "[hidden]")[:200]
        record(label, "run", label, text, (time.perf_counter() - run.started) * 1000, ok=ok)
        _current.reset(token)


def run_events(run_id):
    with get_conn() as c:
        return [dict(r) for r in c.execute(
            "SELECT * FROM agent_traces WHERE run_id=? AND event<>'run' ORDER BY id", (run_id,))]


def run_summary(run_id):
    events = run_events(run_id)
    with get_conn() as c:
        run_row = c.execute(
            "SELECT latency_ms FROM agent_traces WHERE run_id=? AND event='run'", (run_id,)).fetchone()
    return {
        "run_id": run_id,
        "latency_ms": run_row["latency_ms"] if run_row else sum(e["latency_ms"] for e in events),
        "llm_calls": sum(1 for e in events if e["event"] == "llm_call"),
        "tool_calls": [e["name"] for e in events if e["event"] == "tool_call"],
        "prompt_tokens": sum(e["prompt_tokens"] for e in events),
        "completion_tokens": sum(e["completion_tokens"] for e in events),
        "errors": sum(1 for e in events if not e["ok"]),
    }


def metrics_summary(days=7):
    since = (timeutil.now() - timedelta(days=days)).isoformat(timespec="seconds")
    with get_conn() as c:
        runs = c.execute(
            """SELECT COUNT(*) n, AVG(latency_ms) avg_ms, SUM(ok=0) failed
               FROM agent_traces WHERE event='run' AND agent='Main agent' AND created_at>=?""",
            (since,)).fetchone()
        totals = c.execute(
            """SELECT SUM(event='llm_call') llm_calls, SUM(event='tool_call') tool_calls,
                      SUM(prompt_tokens) prompt_tokens, SUM(completion_tokens) completion_tokens,
                      SUM(ok=0 AND event='llm_call') llm_errors,
                      AVG(CASE WHEN event='llm_call' AND ok=1 THEN latency_ms END) avg_llm_ms
               FROM agent_traces WHERE created_at>=?""", (since,)).fetchone()
        tools = c.execute(
            """SELECT agent, name, COUNT(*) calls, SUM(ok=0) errors, ROUND(AVG(latency_ms)) avg_ms
               FROM agent_traces WHERE event='tool_call' AND created_at>=?
               GROUP BY agent, name ORDER BY calls DESC""", (since,)).fetchall()
        recent = c.execute(
            """SELECT run_id, created_at, agent, detail AS question, latency_ms, ok
               FROM agent_traces WHERE event='run' AND agent='Main agent'
               ORDER BY id DESC LIMIT 20""").fetchall()
    return {
        "runs": runs["n"] or 0, "avg_run_ms": round(runs["avg_ms"] or 0),
        "failed_runs": runs["failed"] or 0,
        "llm_calls": totals["llm_calls"] or 0, "tool_calls": totals["tool_calls"] or 0,
        "prompt_tokens": totals["prompt_tokens"] or 0, "completion_tokens": totals["completion_tokens"] or 0,
        "llm_errors": totals["llm_errors"] or 0, "avg_llm_ms": round(totals["avg_llm_ms"] or 0),
        "tools": [dict(r) for r in tools], "recent": [dict(r) for r in recent],
    }
