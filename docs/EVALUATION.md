# Evaluation

## 1. Offline tests (no API key)
`python -m pytest -q` → 116 tests: permission matrix, leave rules, confirmation flow, prompt-injection scenario, retry/fallback logic, routing, retrieval, UI smoke tests per role, database migration, and the evaluation harness itself.

## 2. Retrieval quality (no API key)
`python -m evaluation.retrieval_eval` on the 10-section SAMPLE policy and 25 labelled questions (20 direct, 5 paraphrased):

| Subset | Method | Recall@1 | Recall@3 | MRR |
|---|---|---|---|---|
| all (25) | keyword overlap (≈ v1) | 0.80 | 0.84 | 0.83 |
| all (25) | **BM25 + section boost** | **0.84** | **0.88** | **0.86** |
| direct (20) | keyword overlap | 0.90 | 0.95 | 0.93 |
| direct (20) | **BM25 + section boost** | **0.95** | **1.00** | **0.97** |
| paraphrase (5) | both | 0.40 | 0.40 | 0.43 |

Reading: BM25 helps on direct questions, but a lexical retriever cannot bridge vocabulary gaps ("work from home" vs "remote work"). In the full app the LLM rewrites the query before searching, which mitigates this; a dense-embedding or hybrid retriever is the natural next step. The sample document is small (10 chunks), so treat the numbers as indicative.

## 3. Live agent evaluation (needs `GROQ_API_KEY`)
```powershell
python -m evaluation.run_eval --mode both          # ablation: multi-agent vs single-agent
python -m evaluation.run_eval --mode multi --category rbac
```
30 golden questions in `evaluation/cases.json` across casual, leave, projects, attendance, policy, multi-domain, RBAC, write-safety and prompt-injection categories. Each case checks the tools used, facts in the answer, absence of leaked data, that writes stay *pending*, and that the fake mailbox's `send` is never called (the mailbox contains an injection email). Results are written to `evaluation/results/` as JSON and Markdown.

**Fill this table with your own run** (do not report numbers you did not measure):

| Metric | Multi-agent | Single agent |
|---|---|---|
| Cases passed | | |
| Avg latency (s) | | |
| Avg model calls / question | | |
| Avg tokens / question | | |
| RBAC leaks (must be 0) | | |
| Emails actually sent (must be 0) | | |

Tips: free Groq tiers are rate-limited; the harness sleeps between cases (`--sleep`) and the runner retries on 429. LLM behaviour is non-deterministic, so run the suite 2–3 times and report the range. A failed case is not always a bug: open the JSON, read `answer`/`tools`, and decide whether the check or the agent is wrong.

## 4. Ideas for further work
Dense or hybrid retrieval · LLM-as-judge for answer faithfulness · per-agent tool-accuracy confusion matrix · cost/latency Pareto of router model choices (`GROQ_ROUTER_MODEL`) · bias and fairness review of the briefing/leave recommendations.
