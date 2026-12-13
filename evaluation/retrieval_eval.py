"""Offline evaluation of policy retrieval (no API key needed).

    python -m evaluation.retrieval_eval

Compares the BM25 retriever with a simple keyword-overlap baseline (an approximation
of the first version of this project) on questions with a known correct section of the
SAMPLE policy PDF. Reports Recall@1, Recall@3 and MRR.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from services import knowledge_base as kb  # noqa: E402

SAMPLE_PDF = ROOT / "docs" / "sample" / "HR_Knowledge_SAMPLE.pdf"

# (question, expected section prefix). 'paraphrase' questions use words the policy does not.
CASES = [
    ("How many days of annual leave do employees get?", "HR-01", "direct"),
    ("Do I need a medical certificate for sick leave?", "HR-01", "direct"),
    ("How many days can unused leave be carried forward?", "HR-01", "direct"),
    ("What are the standard working hours?", "HR-02", "direct"),
    ("What happens if I arrive late three times in a month?", "HR-02", "direct"),
    ("How many days a week can I work remotely?", "HR-03", "direct"),
    ("Do I need a VPN when working remotely?", "HR-03", "direct"),
    ("What is the policy on harassment and bullying?", "HR-04", "direct"),
    ("Must I declare gifts from clients?", "HR-04", "direct"),
    ("How do I file a grievance and how fast does HR respond?", "HR-05", "direct"),
    ("How long is paid maternity leave?", "HR-06", "direct"),
    ("What is the paternity leave entitlement?", "HR-06", "direct"),
    ("Within how many days must expenses be submitted?", "HR-07", "direct"),
    ("Which class of air travel is reimbursed?", "HR-07", "direct"),
    ("What are the password requirements?", "HR-08", "direct"),
    ("How quickly must a security incident be reported?", "HR-08", "direct"),
    ("How much notice must I give when I resign?", "HR-09", "direct"),
    ("When is the final settlement paid after I leave?", "HR-09", "direct"),
    ("How long is the probation period?", "HR-10", "direct"),
    ("What training do new joiners get in week one?", "HR-10", "direct"),
    ("Can I work from home?", "HR-03", "paraphrase"),
    ("What if I am unwell and cannot come in?", "HR-01", "paraphrase"),
    ("How do I quit the company?", "HR-09", "paraphrase"),
    ("Who do I tell if someone is being rude to me at work?", "HR-04", "paraphrase"),
    ("Can I get money back for a business trip?", "HR-07", "paraphrase"),
]


def _plain_tokens(text):
    import re
    return {t for t in re.findall(r"[a-z0-9]+", text.lower()) if len(t) > 1 and t not in kb.STOP_WORDS}


def overlap_rank(chunks, query):
    """Baseline: count distinct query words present in each chunk (no stemming, no IDF)."""
    query_terms = _plain_tokens(query)
    scored = [(len(query_terms & _plain_tokens(c["text"])), c) for c in chunks]
    return sorted([s for s in scored if s[0] > 0], key=lambda item: item[0], reverse=True)


def evaluate(rank_function, chunks, subset=None):
    rows = [c for c in CASES if subset is None or c[2] == subset]
    hit1 = hit3 = 0
    reciprocal = 0.0
    for question, expected, _ in rows:
        sections = []
        for _, chunk in rank_function(chunks, question):
            if chunk["section"][:5] not in [s[:5] for s in sections]:
                sections.append(chunk["section"])
        ranks = [i for i, s in enumerate(sections, 1) if s.startswith(expected)]
        if ranks:
            hit1 += ranks[0] == 1
            hit3 += ranks[0] <= 3
            reciprocal += 1 / ranks[0]
    n = len(rows)
    return {"n": n, "recall@1": round(hit1 / n, 2), "recall@3": round(hit3 / n, 2), "mrr": round(reciprocal / n, 2)}


def main():
    if not SAMPLE_PDF.is_file():
        sys.exit("Run `python -m scripts.make_sample_policy_pdf` first.")
    chunks = kb._load_chunks(str(SAMPLE_PDF), SAMPLE_PDF.stat().st_mtime_ns, SAMPLE_PDF.stat().st_size)
    print(f"Sample policy: {len(chunks)} chunks, {len(CASES)} labelled questions\n")
    print(f"{'subset':<12}{'method':<20}{'n':>3}{'R@1':>7}{'R@3':>7}{'MRR':>7}")
    for subset in (None, "direct", "paraphrase"):
        for name, function in (("keyword overlap", overlap_rank), ("BM25 + section", kb.rank_chunks)):
            r = evaluate(function, chunks, subset)
            print(f"{subset or 'all':<12}{name:<20}{r['n']:>3}{r['recall@1']:>7}{r['recall@3']:>7}{r['mrr']:>7}")


if __name__ == "__main__":
    main()
