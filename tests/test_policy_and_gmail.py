from unittest.mock import MagicMock, patch

import pytest

from agents import _shared, policy_agent
from services import gmail, knowledge_base
from scripts.make_sample_policy_pdf import build_pdf
from tests.fakes import FakeClient, FakeHTTPError, message, tool_call_message


@pytest.fixture
def policy_pdf(tmp_path, monkeypatch):
    path = build_pdf(tmp_path / "HR_Knowledge.pdf")
    monkeypatch.setenv("HR_KNOWLEDGE_PDF", str(path))
    knowledge_base._load_chunks.cache_clear()
    return path


@pytest.mark.parametrize("query,section", [
    ("how many days of annual leave do I get", "HR-01"),
    ("what is the notice period for resignation", "HR-09"),
    ("can I work from home", "HR-03"),
    ("how long to claim travel expenses", "HR-07"),
    ("password requirements and MFA", "HR-08"),
    ("maternity leave duration", "HR-06"),
    ("probation period length", "HR-10"),
])
def test_retrieval_ranks_the_right_section_first(policy_pdf, query, section):
    result = knowledge_base.search_hr_knowledge(query)
    assert result["matches"][0]["section"].startswith(section)
    assert result["matches"][0]["page"] >= 1


def test_irrelevant_query_returns_few_or_no_matches(policy_pdf):
    assert knowledge_base.search_hr_knowledge("quantum chromodynamics lagrangian")["matches"] == []


def test_stemming_matches_variants():
    assert knowledge_base._stem("leaves") == knowledge_base._stem("leave")
    assert knowledge_base._stem("policies") == knowledge_base._stem("policy")
    assert knowledge_base._stem("approved") == knowledge_base._stem("approve")


def test_missing_pdf_is_reported_clearly(tmp_path, monkeypatch):
    monkeypatch.setenv("HR_KNOWLEDGE_PDF", str(tmp_path / "nope.pdf"))
    assert knowledge_base.policy_status()["found"] is False
    result = policy_agent._dispatch("search_hr_policy", {"query": "leave"}, {})
    assert "missing file" in result["error"]
    assert "couldn't access" in policy_agent._raw_excerpts("leave")


def test_search_validation(policy_pdf):
    with pytest.raises(ValueError):
        knowledge_base.search_hr_knowledge("  ")
    with pytest.raises(ValueError):
        knowledge_base.search_hr_knowledge("leave", 99)


def test_policy_agent_uses_tool_and_returns_llm_answer(policy_pdf, employee):
    client = FakeClient([tool_call_message("search_hr_policy", '{"query": "annual leave days"}'),
                         message("You get 12 days (HR_Knowledge.pdf, p.2, HR-01).")])
    with patch.object(_shared, "create_groq_client", return_value=(client, "m")):
        answer = policy_agent.ask_policy_agent("How many leave days?", employee)
    assert "12 days" in answer
    tool_text = next(m for m in client.calls[1]["messages"] if m["role"] == "tool")["content"]
    assert "HR-01" in tool_text and "12 days" in tool_text
    assert client.calls[0]["tool_choice"] == "required"


def test_policy_agent_degrades_to_raw_excerpts_when_llm_down(policy_pdf, employee):
    client = FakeClient([FakeHTTPError(401)])
    with patch.object(_shared, "create_groq_client", return_value=(client, "m")):
        answer = policy_agent.ask_policy_agent("notice period resignation", employee)
    assert "AI summarizer is unavailable" in answer and "60 days" in answer and "page" in answer


# ---------------- Gmail service (no network)
def test_validate_outgoing_message():
    ok = gmail.validate_outgoing_message("a@x.com, b@x.com", "Hi", "Body", "b@x.com, c@x.com")
    assert ok["to"] == ["a@x.com", "b@x.com"] and ok["cc"] == ["c@x.com"]
    with pytest.raises(ValueError):
        gmail.validate_outgoing_message("bad", "Hi", "Body")
    with pytest.raises(ValueError):
        gmail.validate_outgoing_message("a@x.com", "Hi\nBcc: x@y.com", "Body")  # header injection
    with pytest.raises(ValueError):
        gmail.validate_outgoing_message("a@x.com", "Hi", "Body", "not-an-email")


def test_send_builds_message_from_validated_fields():
    service = MagicMock()
    service.users.return_value.messages.return_value.send.return_value.execute.return_value = {"id": "m1", "threadId": "t1"}
    with patch("googleapiclient.discovery.build", return_value=service):
        result = gmail.send_gmail_message(object(), "a@x.com", "Hi", "Body", "c@x.com")
    assert result == {"message_id": "m1", "thread_id": "t1"}
    raw = service.users.return_value.messages.return_value.send.call_args.kwargs["body"]["raw"]
    import base64
    decoded = base64.urlsafe_b64decode(raw).decode()
    assert "To: a@x.com" in decoded and "Cc: c@x.com" in decoded and "Subject: Hi" in decoded
