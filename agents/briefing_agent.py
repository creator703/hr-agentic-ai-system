"""Proactive manager briefing: deterministic facts + an optional LLM narrative."""

import json
import logging

from agents._shared import _model_chain, chat_completion, create_groq_client, friendly_error
from services import operations as ops
from services import tracing

logger = logging.getLogger(__name__)
MAX_ITEMS = 10


def render_briefing_markdown(data):
    lines = [f"### Briefing for {data['date']}" + ("" if data["working_day"] else " (non-working day)")]

    def section(title, rows, fmt):
        lines.append(f"\n**{title} ({len(rows)})**")
        if not rows:
            lines.append("- None")
        for row in rows[:MAX_ITEMS]:
            lines.append("- " + fmt(row))
        if len(rows) > MAX_ITEMS:
            lines.append(f"- …and {len(rows) - MAX_ITEMS} more")

    section("Overdue projects", data["overdue_projects"],
            lambda p: f"{p['name']} — due {p['deadline']}, {p['status']}, {p['progress']}% ({p.get('assignees') or 'unassigned'})")
    section("Blocked projects", data["blocked_projects"],
            lambda p: f"{p['name']} — due {p['deadline']}, {p['progress']}%")
    section("Overdue tasks", data["overdue_tasks"],
            lambda t: f"{t['title']} ({t['project_name']}) — due {t['deadline']}, {t['status']}, {t['assigned_employee'] or 'unassigned'}")
    section("Pending leave requests", data["pending_leaves"],
            lambda r: f"#{r['id']} {r['full_name']} {r['start_date']}→{r['end_date']} "
                      f"({r['working_days']} working days) — coverage risk: {r['coverage_risk']}. {r['coverage_note']}")
    if data["working_day"]:
        section("Not checked in yet today", [{"n": n} for n in data["not_checked_in_today"]], lambda r: r["n"])
    lines.append(f"\n**Open feedback items:** {data['open_feedback']}")
    return "\n".join(lines)


def generate_briefing(user, use_ai=True):
    """Return {'data', 'markdown', 'narrative', 'ai_error'}; the AI part is optional."""
    data = ops.manager_briefing_data(user)
    result = {"data": data, "markdown": render_briefing_markdown(data), "narrative": None, "ai_error": None}
    if not use_ai:
        return result
    try:
        with tracing.trace_run(user, "Briefing agent", "manager briefing"):
            client, model = create_groq_client()
            compact = json.dumps(data, default=str)[:9000]
            response = chat_completion(
                client, "Briefing agent", _model_chain(model),
                messages=[
                    {"role": "system", "content": (
                        "You write a short morning briefing for a manager from the JSON facts provided. "
                        "Use ONLY those facts. Give: 1) a two-sentence overview, 2) up to five prioritised "
                        "recommended actions, most urgent first, each naming the person/project involved. "
                        "Do not invent numbers or names. Do not make decisions on the manager's behalf.")},
                    {"role": "user", "content": compact}],
                temperature=0.2)
            result["narrative"] = response.choices[0].message.content
    except RuntimeError as error:  # missing API key
        result["ai_error"] = str(error)
    except Exception as error:
        logger.exception("Briefing narrative failed")
        result["ai_error"] = friendly_error(error)
    return result
