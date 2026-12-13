# Architecture

```mermaid
flowchart TD
    U[Streamlit UI] -->|question| M[Main agent / coordinator]
    M -->|delegate| E[Employee & leave agent]
    M -->|delegate| P[Project agent]
    M -->|delegate| A[Attendance agent]
    M -->|delegate| R[Policy agent - RAG]
    M -->|delegate| G[Email agent]
    E & P & A & R & G -->|tool calls| T[services/operations.py<br/>permission checks]
    R --> K[knowledge_base.py<br/>PDF → chunks → BM25]
    G --> GM[Gmail API]
    E & P & G -->|propose_* / request_*| X[services/actions.py<br/>pending actions]
    X -->|user clicks Confirm| T
    M & E & P & A & R & G -.->|every LLM/tool call| TR[services/tracing.py]
    T --> DB[(SQLite)]
    X --> DB
    TR --> DB
```

## Design decisions (good viva material)
1. **Orchestrator–worker pattern.** The coordinator only routes and merges; each specialist has a small tool set and a focused prompt, which reduces wrong-tool calls. `agents/single_agent.py` is the baseline for testing whether this actually helps (`python -m evaluation.run_eval --mode both`).
2. **Deterministic core, LLM at the edges.** Permissions, balances, conflicts and the briefing facts are plain Python/SQL. The model chooses tools and words answers; it never computes entitlements.
3. **Propose → confirm.** Agents have no tool that performs a write directly in chat. A pending action is validated twice (at proposal and at confirmation), is owner-bound, expires after 15 minutes and is idempotent.
4. **Fail closed.** Missing profile, unknown role or malformed input ⇒ denial, never a broader query.
5. **Observable by default.** Each run gets a `run_id`; model calls (latency, tokens, errors) and tool calls are stored and visualised.
6. **Graceful degradation.** Rate limits → backoff → fallback model → friendly message; policy questions fall back to raw cited excerpts without an LLM.

## Data model (main tables)
`users`, `employees`(+`is_system_profile`), `leave_requests`(+`decided_by/at`), `holidays`, `projects`, `project_assignments`, `tasks`, `clients`, `attendance`, `feedback`, `email_drafts`, `pending_actions`, `agent_traces`, `chat_messages`, `login_attempts`, `activity_logs`.
