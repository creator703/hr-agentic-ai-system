"""HR policy retrieval over a PDF: chunking + BM25 ranking with section-title boosting.

The LLM (see agents/policy_agent.py) turns the retrieved passages into a cited answer.
"""
import functools
import math
import os
import re
from collections import Counter
from pathlib import Path

DEFAULT_TOP_K = 4
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 180
BM25_K1 = 1.5
BM25_B = 0.75
SECTION_BOOST = 1.5
RELATIVE_CUTOFF = 0.45
STOP_WORDS = {
    "a", "about", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for", "from",
    "how", "i", "in", "is", "it", "me", "of", "on", "or", "our", "the", "their", "they", "to", "we",
    "what", "when", "where", "which", "who", "with", "you", "your", "text", "show", "please", "tell",
    "give", "find", "retrieve", "details", "information", "my", "am", "if", "any", "there", "this",
    "that", "much", "many", "should", "would", "could", "get", "need", "want",
}
_SECTION_RE = r"(?m)^\s*((?:HR-\d+|0\.)[^\n]*)"


def _find_pdf():
    configured_path = os.getenv("HR_KNOWLEDGE_PDF")
    if configured_path:
        path = Path(configured_path).expanduser()
        if path.is_file():
            return path.resolve()
        raise FileNotFoundError(f"HR_KNOWLEDGE_PDF points to a missing file: {path}")
    root = Path(__file__).resolve().parents[1]
    candidates = (root / "HR_Knowledge.pdf", root / "docs" / "HR_Knowledge.pdf",
                  root.parent / "HR_Knowledge.pdf")
    return next((p.resolve() for p in candidates if p.is_file()), None)


def policy_status():
    """Report whether the policy PDF is configured (used by the UI and eval)."""
    try:
        path = _find_pdf()
    except FileNotFoundError as error:
        return {"found": False, "path": None, "error": str(error)}
    if path is None:
        return {"found": False, "path": None,
                "error": "HR_Knowledge.pdf not found. Place it in the project folder or set HR_KNOWLEDGE_PDF."}
    return {"found": True, "path": str(path), "error": None}


def _split_page(text, page_number, source):
    cleaned = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not cleaned:
        return []
    page_title = re.search(_SECTION_RE, cleaned)
    page_section = page_title.group(1).strip() if page_title else ""
    chunks, start = [], 0
    while start < len(cleaned):
        end = min(start + CHUNK_SIZE, len(cleaned))
        if end < len(cleaned):
            boundary = cleaned.rfind("\n", start + CHUNK_SIZE // 2, end)
            if boundary > start:
                end = boundary
        excerpt = cleaned[start:end].strip()
        if excerpt:
            title = re.search(_SECTION_RE, excerpt)
            chunks.append({"source": source, "page": page_number,
                           "section": title.group(1).strip() if title else page_section,
                           "text": excerpt})
        if end >= len(cleaned):
            break
        start = max(start + 1, end - CHUNK_OVERLAP)
    return chunks


@functools.lru_cache(maxsize=4)
def _load_chunks(path, modified_ns, file_size):
    from pypdf import PdfReader

    reader = PdfReader(path)
    chunks, source = [], Path(path).name
    for page_number, page in enumerate(reader.pages, start=1):
        chunks.extend(_split_page(page.extract_text() or "", page_number, source))
    if not chunks:
        raise ValueError(f"No extractable text was found in {source}.")
    return tuple(chunks)


def _stem(token):
    """Very small suffix stripper so 'leaves', 'leave' and 'policies'/'policy' match."""
    if len(token) <= 3:
        return token
    if token.endswith("ies") and len(token) > 4:
        token = token[:-3] + "y"
    elif token.endswith("es") and len(token) > 4 and not token.endswith("ees"):
        token = token[:-2]
    elif token.endswith("s") and not token.endswith("ss"):
        token = token[:-1]
    for suffix in ("ing", "ed"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            token = token[: -len(suffix)]
            break
    if token.endswith("e") and len(token) > 3:
        token = token[:-1]
    return token


def _tokens(text):
    return [_stem(t) for t in re.findall(r"[a-z0-9]+", text.lower())
            if len(t) > 1 and t not in STOP_WORDS]


def _build_index(chunks):
    docs, df = [], Counter()
    for chunk in chunks:
        tokens = _tokens(chunk["text"])
        tf = Counter(tokens)
        df.update(tf.keys())
        docs.append({"tf": tf, "len": len(tokens) or 1, "section": set(_tokens(chunk["section"]))})
    avgdl = sum(d["len"] for d in docs) / max(1, len(docs))
    return {"docs": docs, "df": df, "avgdl": avgdl or 1, "n": len(docs)}


_INDEX_CACHE = {}


def _index_for(chunks):
    key = id(chunks)
    cached = _INDEX_CACHE.get(key)
    if cached and cached[0] is chunks:
        return cached[1]
    index = _build_index(chunks)
    if len(_INDEX_CACHE) >= 4:
        _INDEX_CACHE.clear()
    _INDEX_CACHE[key] = (chunks, index)
    return index


def rank_chunks(chunks, query):
    """BM25 score for every chunk; returns [(score, chunk)] best first (score > 0 only)."""
    query_terms = set(_tokens(query))
    if not query_terms:
        return []
    index = _index_for(chunks)
    n, df = index["n"], index["df"]
    idf = {t: math.log(1 + (n - df.get(t, 0) + 0.5) / (df.get(t, 0) + 0.5)) for t in query_terms}
    ranked = []
    for chunk, doc in zip(chunks, index["docs"]):
        score = 0.0
        for term in query_terms:
            freq = doc["tf"].get(term, 0)
            if freq:
                norm = freq + BM25_K1 * (1 - BM25_B + BM25_B * doc["len"] / index["avgdl"])
                score += idf[term] * freq * (BM25_K1 + 1) / norm
        score += SECTION_BOOST * sum(idf[t] for t in query_terms & doc["section"])
        if score > 0:
            ranked.append((score, chunk))
    ranked.sort(key=lambda item: item[0], reverse=True)
    return ranked


def search_hr_knowledge(query, limit=DEFAULT_TOP_K):
    if not query or not query.strip():
        raise ValueError("Enter a question or search phrase.")
    limit = int(limit)
    if not 1 <= limit <= 8:
        raise ValueError("Search result limit must be between 1 and 8.")
    pdf_path = _find_pdf()
    if pdf_path is None:
        raise FileNotFoundError(
            "HR policy PDF not found. Set HR_KNOWLEDGE_PDF or place HR_Knowledge.pdf in the project folder.")
    stat = pdf_path.stat()
    chunks = _load_chunks(str(pdf_path), stat.st_mtime_ns, stat.st_size)
    ranked = rank_chunks(chunks, query)
    if not ranked:
        return {"source": pdf_path.name, "matches": []}
    cutoff = ranked[0][0] * RELATIVE_CUTOFF
    return {"source": pdf_path.name, "matches": [
        {"page": c["page"], "section": c["section"], "text": c["text"], "score": round(s, 2)}
        for s, c in ranked if s >= cutoff][:limit]}
