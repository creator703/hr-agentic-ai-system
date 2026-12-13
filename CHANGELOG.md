# What changed and why

## Bugs fixed
| # | Problem in the original project | Fix |
|---|---|---|
| 1 | `HR_Knowledge.pdf` missing → every policy question failed, 1 test failing | Clear "not configured" handling, sidebar warning, `HR_KNOWLEDGE_PDF`, sample generator, tests build their own PDF |
| 2 | Employee account without a profile could read **all** attendance and any employee profile (permissions failed open) | All scoping fails closed (`PermissionError`); regression tests for 12 operations |
| 3 | "Send" permission was a regex on the user's message ("send me my balance", "send-off party" authorised sending) | Removed. Agents only *propose*; the user clicks Confirm. Unknown recipients are flagged |
| 4 | Policy branch hijacked mixed questions and "email me the policy" | Policy is now a normal specialist; one question can use several agents |
| 5 | Managers/admins could not submit leave although the backend allowed it | Everyone with a profile can request leave; managers cannot decide their own; admins decide manager requests |
| 6 | Leave counted weekends, ignored the year, ignored pending requests, no balance check, rejection lost the decider | Working-day counting + holidays, per-year balances, pending reserved, validated on request **and** approval, `decided_by/decided_at` always stored |
| 7 | Invalid employee emails accepted (`abdul@5261`) | Validated on add/edit/client; admin edit screen to repair old rows |
| 8 | Auto-created "Admin" profile inflated headcount and appeared in assignee lists | `is_system_profile` flag; excluded everywhere |
| 9 | Audit log written outside the transaction (action could succeed without a log) | Logged inside the same transaction; rollback test |
| 10 | Login page showed a literal `\n\n` | Fixed (regression test) |
| 11 | No way to create tasks or clients in the app | Create/update tasks and clients; employees update their own tasks |
| 12 | No retry on Groq 429/5xx → one question fans out to many calls and fails | Backoff honouring `retry-after`, model fallback, graceful tool-budget handling |
| 13 | Raw exceptions shown, no login throttling, temp passwords never expired | Generic errors (`APP_DEBUG=1` to see tracebacks), 5-failure lockout, forced password change |

## Additional problems found and fixed
* Manager/admin could read **other users' email drafts** → drafts are private.
* The password hash was kept in the session user object → removed.
* `.env` was loaded *after* the database module was imported, so `EMPLOYEE_DB_PATH` was ignored → fixed.
* The model was never told today's date (relative dates like "next Friday" were guesses) → injected into every prompt.
* "Who is working today?" depended on the model filtering 200 rows → dedicated `attendance_today` tool.
* Timestamps used the server's timezone → `APP_TIMEZONE`.
* Forced tool calls triggered on words like "today"/"team" → narrower heuristic.

## New capabilities
Human-in-the-loop approvals · agent tracing + observability dashboard · BM25 policy retrieval with cited LLM answers · leave-coverage conflict detection · manager briefing · persistent chat history · evaluation harness with ablation (multi vs single agent) · prompt-injection tests · CI, Docker, docs.
