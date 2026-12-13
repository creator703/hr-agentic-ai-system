import json
from unittest.mock import patch

import pytest

from agents import _shared, main_agent, single_agent
from services import tracing
from tests.fakes import FakeClient, FakeHTTPError, message, tool_call_message


def _run(client, user, dispatch=None, question="hi", **kw):
    dispatch = dispatch or (lambda name, args, u: {"ok": True})
    with patch.object(_shared, "create_groq_client", return_value=(client, "primary")), \
         patch.object(_shared.time, "sleep") as sleep:
        try:
            return _shared.run_llm_agent("Test agent", question, user, "SYS", [], dispatch, **kw), sleep
        except Exception:
            raise


def test_basic_tool_loop_system_prompt_and_tracing(employee):
    client = FakeClient([tool_call_message("t1", '{"a": 1}'), message("final answer")])
    seen = []
    with tracing.trace_run(employee, "Main agent", "q") as run:
        answer, _ = _run(client, employee, lambda n, a, u: seen.append((n, a)) or {"ok": 1})
    assert answer == "final answer" and seen == [("t1", {"a": 1})]
    system = client.calls[0]["messages"][0]["content"]
    assert "Today's date is 2026-11-17 (Tuesday)" in system and "role=Employee" in system
    events = tracing.run_events(run.run_id)
    assert [e["event"] for e in events] == ["llm_call", "tool_call", "llm_call"]
    assert events[0]["prompt_tokens"] == 11 and events[0]["completion_tokens"] == 7
    summary = tracing.run_summary(run.run_id)
    assert summary["llm_calls"] == 2 and summary["tool_calls"] == ["t1"]


def test_required_tool_only_on_first_round(employee):
    client = FakeClient([tool_call_message("t1"), message("done")])
    _run(client, employee, required_tool=True)
    assert client.calls[0]["tool_choice"] == "required" and client.calls[1]["tool_choice"] == "auto"


def test_retry_honours_retry_after_then_succeeds(employee):
    client = FakeClient([FakeHTTPError(429, "rate limited", retry_after=3), message("ok")])
    answer, sleep = _run(client, employee)
    assert answer == "ok" and sleep.call_args[0][0] == 3.0


def test_falls_back_to_second_model(employee, monkeypatch):
    monkeypatch.setenv("GROQ_FALLBACK_MODEL", "backup-model")
    client = FakeClient([FakeHTTPError(503)] * _shared.MAX_ATTEMPTS + [message("from backup")])
    answer, _ = _run(client, employee)
    assert answer == "from backup"
    assert client.calls[0]["model"] == "primary" and client.calls[-1]["model"] == "backup-model"


def test_fatal_error_is_not_retried_and_message_is_friendly(employee):
    client = FakeClient([FakeHTTPError(401, "bad key")])
    with pytest.raises(_shared.LLMError, match="API key was rejected"):
        _run(client, employee)
    assert len(client.calls) == 1


def test_rate_limit_after_all_attempts_gives_friendly_error(employee):
    client = FakeClient([FakeHTTPError(429)] * _shared.MAX_ATTEMPTS)
    with pytest.raises(_shared.LLMError, match="rate-limited"):
        _run(client, employee)


def test_tool_budget_exhaustion_still_returns_an_answer(employee):
    loops = [tool_call_message("t1", call_id=f"c{i}") for i in range(_shared.MAX_TOOL_ROUNDS + 1)]
    client = FakeClient(loops + [message("best effort answer")])
    answer, _ = _run(client, employee)
    assert answer == "best effort answer" and client.calls[-1]["tool_choice"] == "none"


def test_user_level_errors_reach_the_model_but_internal_errors_do_not(employee):
    def dispatch(name, args, user):
        if name == "denied":
            raise PermissionError("You can only view your own record.")
        raise RuntimeError("secret stack detail /etc/passwd")
    client = FakeClient([
        tool_call_message("denied", call_id="a"), message("x")])
    _run(client, employee, dispatch)
    assert "own record" in next(m for m in client.calls[1]["messages"] if m["role"] == "tool")["content"]
    client = FakeClient([tool_call_message("boom"), message("x")])
    _run(client, employee, dispatch)
    tool_text = next(m for m in client.calls[1]["messages"] if m["role"] == "tool")["content"]
    assert "secret" not in tool_text and "failed" in tool_text


def test_invalid_tool_arguments_are_handled(employee):
    client = FakeClient([tool_call_message("t1", "not json"), message("x")])
    _run(client, employee)
    assert "error" in next(m for m in client.calls[1]["messages"] if m["role"] == "tool")["content"]


def test_large_tool_results_are_truncated(employee):
    big = [{"i": i, "pad": "x" * 200} for i in range(500)]
    client = FakeClient([tool_call_message("t1"), message("x")])
    _run(client, employee, lambda n, a, u: big)
    content = next(m for m in client.calls[1]["messages"] if m["role"] == "tool")["content"]
    assert len(content) <= _shared.MAX_TOOL_RESULT_CHARS + 300 and '"truncated": true' in content


def test_multi_agent_delegation_end_to_end(employee):
    """main -> employee specialist -> tool; all through one scripted fake client."""
    script = [
        tool_call_message("employee_specialist", json.dumps({"question": "my leave balance?"}), "m1"),  # main
        tool_call_message("get_leave_balance", "{}", "e1"),                                            # specialist
        message("You have 12 days available."),                                                        # specialist
        message("Your leave balance is 12 days."),                                                     # main
    ]
    client = FakeClient(script)
    with patch.object(_shared, "create_groq_client", return_value=(client, "m")):
        result = main_agent.run_main_agent("How many leave days do I have?", employee)
    assert result.answer == "Your leave balance is 12 days."
    summary = tracing.run_summary(result.run_id)
    assert summary["tool_calls"] == ["get_leave_balance", "employee_specialist"]
    assert summary["llm_calls"] == 4
    assert client.calls[0]["tool_choice"] == "required"  # "leave" is a company-data keyword


def test_casual_chat_does_not_force_tools(employee):
    client = FakeClient([message("Hello!")])
    with patch.object(_shared, "create_groq_client", return_value=(client, "m")):
        assert main_agent.ask_main_agent("hello there, how are you", employee) == "Hello!"
    assert client.calls[0]["tool_choice"] == "auto"


def test_email_request_bypasses_coordinator_forced_tool_choice(employee):
    with patch.object(main_agent.mail_agent, "ask_mail_agent",
                      return_value="Draft ready.") as ask_mail:
        result = main_agent.run_main_agent(
            "Create a Gmail draft about Fun Friday.", employee)

    assert result.answer == "Draft ready."
    ask_mail.assert_called_once_with(
        "Create a Gmail draft about Fun Friday.",
        employee,
        None,
        gmail_credentials=None)


def test_incomplete_leave_submission_asks_for_details_without_forcing_tool(employee):
    client = FakeClient([message("What start date, end date, and reason should I use?")])
    with patch.object(_shared, "create_groq_client", return_value=(client, "m")):
        answer = main_agent.ask_main_agent("Please submit a leave request for me", employee)

    assert "start date" in answer
    assert len(client.calls) == 1
    assert client.calls[0]["tool_choice"] == "auto"


def test_specialist_llm_failure_is_reported_not_swallowed(employee):
    script = [tool_call_message("employee_specialist", json.dumps({"question": "q"}), "m1"),
              FakeHTTPError(401), message("Sorry, the lookup failed.")]
    client = FakeClient(script)
    with patch.object(_shared, "create_groq_client", return_value=(client, "m")):
        assert main_agent.ask_main_agent("leave?", employee) == "Sorry, the lookup failed."
    assert "API key" in next(m for m in client.calls[-1]["messages"] if m["role"] == "tool")["content"]


def test_single_agent_baseline_dispatches_all_domains(employee):
    assert {"search_hr_policy", "get_leave_balance", "list_projects", "attendance_today",
            "request_send_email"} <= {t["function"]["name"] for t in single_agent.TOOLS}
    client = FakeClient([tool_call_message("get_leave_balance"), message("12")])
    with patch.object(_shared, "create_groq_client", return_value=(client, "m")):
        assert single_agent.run_single_agent("leave balance", employee).answer == "12"


def test_trace_privacy_flag(employee, monkeypatch):
    monkeypatch.setenv("TRACE_STORE_CONTENT", "0")
    client = FakeClient([tool_call_message("t1", '{"secret": "value"}'), message("x")])
    with tracing.trace_run(employee, "Main agent", "private question") as run:
        _run(client, employee)
    tool_event = next(e for e in tracing.run_events(run.run_id) if e["event"] == "tool_call")
    assert tool_event["detail"] == "secret"
    assert tracing.metrics_summary()["recent"][0]["question"] == "[hidden]"
