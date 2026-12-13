"""Shared LLM tool-calling loop used by every agent.

Adds, on top of a plain Groq tool loop: retry with exponential backoff (honouring
Groq's retry-after), optional fallback model, a graceful answer when the tool-round
budget runs out, per-call tracing (latency + tokens) and safe tool-error handling.
"""
import json
import logging
import os
import random
import time

from dotenv import load_dotenv
from groq import Groq

from services import timeutil, tracing

load_dotenv()

MAX_TOOL_ROUNDS = 5
MAX_ATTEMPTS = 4
MAX_RETRY_DELAY = 20.0
MAX_TOOL_RESULT_CHARS = 12000
DEFAULT_MODEL = "openai/gpt-oss-120b"
logger = logging.getLogger(__name__)


class LLMError(RuntimeError):
    """The AI service could not complete the request."""


def create_groq_client():
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("Groq API key is missing. Add GROQ_API_KEY to your .env file.")
    # max_retries=0: retries are handled (and traced) by chat_completion below.
    return Groq(api_key=api_key, timeout=60, max_retries=0), os.getenv("GROQ_MODEL", DEFAULT_MODEL)


def _model_chain(primary):
    chain = [primary]
    fallback = os.getenv("GROQ_FALLBACK_MODEL")
    if fallback and fallback not in chain:
        chain.append(fallback)
    return chain


def _classify(error):
    status = getattr(error, "status_code", None)
    text = str(error).lower()
    name = type(error).__name__
    if status == 429 or (isinstance(status, int) and status >= 500) \
            or name in ("APIConnectionError", "APITimeoutError"):
        return "retry"
    if status == 400 and ("tool_use_failed" in text or "failed_generation" in text):
        return "retry"  # Groq occasionally produces a malformed tool call; another try usually works
    if status == 404 or "decommissioned" in text or "model_not_found" in text \
            or "does not exist" in text:
        return "model"
    return "fatal"


def _retry_delay(error, attempt):
    try:
        header = error.response.headers.get("retry-after")
        if header:
            return min(float(header), MAX_RETRY_DELAY)
    except Exception:
        pass
    return min(MAX_RETRY_DELAY, 1.5 * (2 ** attempt) + random.uniform(0, 0.5))


def friendly_error(error):
    status = getattr(error, "status_code", None)
    if status == 429:
        return ("The AI service is rate-limited right now (Groq limits apply to free accounts). "
                "Please wait a few seconds and try again.")
    if status in (401, 403):
        return "The Groq API key was rejected. Check GROQ_API_KEY in your .env file."
    return "The AI service could not complete the request. Please try again later."


def chat_completion(client, agent, models, **kwargs):
    """Call Groq with retry/backoff, model fallback and tracing."""
    last_error = None
    for model in models:
        for attempt in range(MAX_ATTEMPTS):
            started = time.perf_counter()
            try:
                response = client.chat.completions.create(model=model, **kwargs)
            except Exception as error:
                elapsed = (time.perf_counter() - started) * 1000
                tracing.record(agent, "llm_call", model, f"{type(error).__name__}: {str(error)[:200]}",
                               elapsed, ok=False)
                last_error = error
                kind = _classify(error)
                if kind == "retry" and attempt < MAX_ATTEMPTS - 1:
                    time.sleep(_retry_delay(error, attempt))
                    continue
                if kind in ("retry", "model"):
                    break  # give the next model in the chain a chance
                raise
            usage = getattr(response, "usage", None)
            tracing.record(
                agent, "llm_call", model, "", (time.perf_counter() - started) * 1000,
                getattr(usage, "prompt_tokens", 0) or 0, getattr(usage, "completion_tokens", 0) or 0)
            return response
    raise last_error


def _serialize_result(result):
    text = json.dumps(result, default=str)
    if len(text) <= MAX_TOOL_RESULT_CHARS:
        return text
    if isinstance(result, list):
        items = list(result)
        while len(items) > 1 and len(json.dumps(items, default=str)) > MAX_TOOL_RESULT_CHARS:
            items = items[: max(1, len(items) // 2)]
        return json.dumps({"results": items, "truncated": True, "total": len(result),
                           "note": "Output was truncated; ask a narrower question."}, default=str)
    return text[:MAX_TOOL_RESULT_CHARS] + '..."[truncated]"'


def run_llm_agent(agent_name, question, user, system_prompt, tools, dispatch,
                  history=None, required_tool=False, model_role="main"):
    client, model = create_groq_client()
    if model_role == "router":
        model = os.getenv("GROQ_ROUTER_MODEL") or model
    models = _model_chain(model)
    today = timeutil.today()
    system = (
        f"{system_prompt}\n"
        f"Today's date is {today.isoformat()} ({today.strftime('%A')}); resolve relative dates "
        f"such as 'next Friday' from it.\n"
        f"The signed-in user is username={user['username']}, role={user['role']}, "
        f"employee_id={user.get('employee_id')}."
    )
    messages = [{"role": "system", "content": system}]
    for item in (history or [])[-8:]:
        if item.get("role") in ("user", "assistant") and item.get("content"):
            messages.append({"role": item["role"], "content": item["content"]})
    messages.append({"role": "user", "content": question})

    try:
        for round_number in range(MAX_TOOL_ROUNDS + 1):
            response = chat_completion(
                client, agent_name, models, messages=messages, tools=tools,
                tool_choice="required" if round_number == 0 and required_tool else "auto",
                temperature=0.2)
            message = response.choices[0].message
            if not message.tool_calls:
                return message.content or "I couldn't generate a response."
            if round_number == MAX_TOOL_ROUNDS:
                break
            messages.append({
                "role": "assistant", "content": message.content or "",
                "tool_calls": [tc.model_dump(exclude_none=True) for tc in message.tool_calls],
            })
            for tool_call in message.tool_calls:
                started = time.perf_counter()
                name, arguments, ok = tool_call.function.name, {}, True
                try:
                    arguments = json.loads(tool_call.function.arguments or "{}")
                    if not isinstance(arguments, dict):
                        raise ValueError("Tool arguments must be a JSON object.")
                    result = dispatch(name, arguments, user)
                except (ValueError, PermissionError) as error:
                    result, ok = {"error": str(error)}, False  # safe, user-level message
                except Exception:
                    logger.exception("%s tool failed: %s", agent_name, name)
                    result, ok = {"error": "The requested operation failed. Please try again."}, False
                if isinstance(result, dict) and result.get("error"):
                    ok = False
                tracing.record(agent_name, "tool_call", name, tracing.summarize_args(arguments),
                               (time.perf_counter() - started) * 1000, ok=ok)
                messages.append({"role": "tool", "tool_call_id": tool_call.id, "name": name,
                                 "content": _serialize_result(result)})

        # Tool budget exhausted: ask for a best-effort answer instead of failing.
        messages.append({"role": "system", "content": (
            "The tool-call limit was reached. Answer now using only the information already "
            "retrieved, and say clearly if something could not be completed.")})
        final = chat_completion(client, agent_name, models, messages=messages, tools=tools,
                                tool_choice="none", temperature=0.2)
        return final.choices[0].message.content or "I couldn't complete that request."
    except Exception as error:
        logger.exception("%s Groq request failed", agent_name)
        raise LLMError(friendly_error(error)) from error
