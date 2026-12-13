# HR AI Management System

A multi-agent HR assistant built with **Streamlit + Groq + SQLite**. A coordinator agent routes each
question to specialist agents (employees & leave, projects, attendance, HR policy RAG, email) that call
permission-checked tools against a real database. Write actions are only *proposed* by agents and executed
after a human clicks **Confirm**.

## Quick start (Windows PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env        # then put your GROQ_API_KEY in .env
streamlit run app.py
```

Demo logins (hide with `SHOW_DEMO_ACCOUNTS=0`): `admin / Admin123!`, `manager / Manager123!`, `employee / Employee123!`.

### HR policy PDF
Policy questions read `HR_Knowledge.pdf`. Put your file in the project folder (or `docs/`), or set
`HR_KNOWLEDGE_PDF` in `.env`. Section headings like `HR-01. Leave Policy` are detected automatically.
No PDF yet? Generate a demo one: `python -m scripts.make_sample_policy_pdf` (written to `docs/sample/`).

### Upgrading from the previous version
Copy these files over your old project folder (keep your `.env`, `.git` and `database/employee_system.db`).
The database migrates automatically on first start: nothing is deleted, past leave decisions are recovered
from the activity log, and the auto-created "Admin" profile is marked as a system profile.
After upgrading, open **Employees → Edit** and correct any invalid emails (the old version accepted values like `abdul@5261`).

## What each role can do

| | Employee | Manager | Admin |
|---|---|---|---|
| AI assistant (own data) | ✔ | ✔ (all staff data) | ✔ |
| Request leave / see balance | ✔ (form or AI chat) | ✔ (own form or AI chat) | ✔ (own form or AI chat) |
| Approve / reject leave | – | ✔ (not own) | only manager-submitted requests |
| Leave coverage (conflict) check | – | ✔ | ✔ |
| Projects, tasks, clients | view own; update own task status | create / edit / assign | same |
| Manager briefing, observability | – | ✔ | ✔ |
| Add / edit employees, reset passwords, holidays | – | – | ✔ |
| Email assistant (Gmail) | ✔ | ✔ | ✔ |

## How the agents work

```
User ─► Coordinator (Main agent) ──► employee_specialist ──► tools: leave, balance, conflicts, propose_leave_request / propose_leave_decision
                                 ├─► project_specialist  ──► tools: projects, tasks, clients, propose_create_project
                                 ├─► attendance_specialist ► tools: attendance_today, records, feedback
                                 ├─► policy_specialist  ──► tool: search_hr_policy (BM25 over the PDF) → cited answer
                                 └─► mail_specialist    ──► tools: Gmail search/draft, request_send_email (proposal only)
```

* **Permissions live in code** (`services/operations.py`), not in prompts. A manipulated model still cannot read another employee's record.
* **Human-in-the-loop**: `propose_*`/`request_*` tools store a *pending action*; the user confirms in the panel under the chat (`services/actions.py`). Prompt injection can at worst create a flagged proposal.
* **Observability**: every run stores model calls, tool calls, latency and tokens (`services/tracing.py`) → expander under each answer and the **Observability** page.
* **Resilience**: retry with backoff (honours Groq `retry-after`), optional fallback model, graceful answer when the tool budget runs out, raw-excerpt fallback for policy questions when the LLM is down.

More detail: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/THREAT_MODEL.md](docs/THREAT_MODEL.md), [docs/EVALUATION.md](docs/EVALUATION.md), [CHANGELOG.md](CHANGELOG.md).

## Tests and evaluation

```powershell
pip install -r requirements-dev.txt
python -m pytest -q                      # 116 offline tests (no API key needed)
python -m evaluation.retrieval_eval      # offline retrieval quality
python -m evaluation.run_eval --mode both   # live: 30 golden questions, multi-agent vs single-agent (uses your Groq key)
```

## Configuration (`.env`)
See `.env.example`: `GROQ_API_KEY`, `GROQ_MODEL`, optional `GROQ_ROUTER_MODEL` / `GROQ_FALLBACK_MODEL`,
`HR_KNOWLEDGE_PDF`, `GOOGLE_OAUTH_CLIENT_SECRETS_FILE`, `APP_TIMEZONE`, `WEEKEND_DAYS`, `TRACE_STORE_CONTENT`, `SHOW_DEMO_ACCOUNTS`.

## Gmail (optional)
Create a Google Cloud OAuth *Desktop app* client, download its JSON, set `GOOGLE_OAUTH_CLIENT_SECRETS_FILE`, then use **Email Assistant → Connect Gmail**.
The sign-in window opens on the machine running Streamlit, so this works for local use only.

## Docker
```bash
docker build -t hr-ai . && docker run -p 8501:8501 --env-file .env -v hrdata:/data hr-ai
```
(Gmail sign-in does not work inside a container.)

## Known limitations
* Policy retrieval is lexical (BM25). It handles direct questions well, but pure paraphrases with no shared words can miss; the policy agent rewrites queries, which helps, but embeddings would be the next step (see docs/EVALUATION.md).
* SQLite and single-process Streamlit: fine for a course project, not for hundreds of concurrent users.
* Gmail OAuth needs a local browser. Password reset is admin-driven (no email-based reset).
* Chat history is stored per user in the database (clear it with the button in the assistant page).
