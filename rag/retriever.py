"""Clean, modular universal Parent-Child retriever for UniAssist.

1. Light typo normalization (`semister` -> `semester`, `subjets` -> `subjects`, etc.).
2. Active document & branch scoping from cached `ingested_documents` (60s TTL)
   only when a branch or document is explicitly named.
3. Metadata-aware lookups on `parent_sections` for:
   - Exact course codes (real, placeholder, or spaced: 25AI2104, 23CS1181, 25AIXXXX, 26CE YY46)
   - Semester curriculum tables (E1S1..E4S2)
   - Positional tail/head queries ("last course", "first course")
   - Acronym/definition queries ("what does PEC stand for")
4. Hybrid semantic (pgvector) + FTS (`search_tsv`) search on `child_chunks`
   fused with weighted RRF and reranked with `ms-marco-MiniLM-L-6-v2`.
5. Lifts matched children to complete unique `parent_sections` within a
   Groq-friendly token budget (~3,800 tokens max).
"""

from functools import lru_cache
import os
from pathlib import Path
import re
import time

from database.connection import get_connection
from database.vector_store import (
    fetch_parents_by_ids,
    fetch_parents_by_metadata,
    search_child_fts,
    search_child_vectors,
)

MAX_CONTEXT_TOKENS = 3800
_ACTIVE_DOCS_CACHE = {"ts": 0.0, "docs": []}
_ACTIVE_DOCS_TTL_SECONDS = 60.0

_TYPO_REPLACEMENTS = (
    (re.compile(r"\bsem(?:ister|ster|estr|seter|estere)\b", re.I), "semester"),
    (re.compile(r"\bsem(?:isters|sters|estrs|seters)\b", re.I), "semesters"),
    (re.compile(r"\bsu(?:bjets|jects|bects|bjcts|bjetcs)\b", re.I), "subjects"),
    (re.compile(r"\bsu(?:bjet|ject|bjct|bjetc)\b", re.I), "subject"),
    (re.compile(r"\bsyl(?:abus|lbus|labuss)\b", re.I), "syllabus"),
    (re.compile(r"\battend(?:ence|ancee|ace)\b", re.I), "attendance"),
    (re.compile(r"\bschl(?:orship|arship|orshipp)\b", re.I), "scholarship"),
    (re.compile(r"\bcurricul(?:am|m|lum)\b", re.I), "curriculum"),
    (re.compile(r"\bcour(?:ces)\b", re.I), "courses"),
)

_BRANCH_ALIAS_MAP = (
    (re.compile(r"\b(?:ai\s*&\s*ml|ai\s+and\s+ml|aiml|artificial\s+intelligence)\b", re.I), "AIML"),
    (re.compile(r"\b(?:cse|computer\s+science)\b", re.I), "CSE"),
    (re.compile(r"\b(?:civil)\b|\bce\s+(?:branch|dept|department|bos)\b", re.I), "CIVIL"),
    (re.compile(r"\b(?:ece|electronics\s+and\s+communication)\b", re.I), "ECE"),
    (re.compile(r"\b(?:eee|electrical\s+and\s+electronics)\b", re.I), "EEE"),
    (re.compile(r"\b(?:mech|mechanical)\b|\bme\s+(?:branch|dept|department|bos)\b", re.I), "MECH"),
    (re.compile(r"\bperforming\s+arts\b", re.I), "PERFORMING_ARTS"),
)

_CURRICULUM_SCOPE_RE = re.compile(
    r"\b(?:bos|branch|subjects?|courses?|curriculum|structure|credits?|syllabus|semesters?|sem|units?|lab)\b",
    re.I,
)
_NON_BOS_SCOPE_RE = re.compile(
    r"\b(?:faculty|hod|professor|professors|staff|teacher|teachers|placement|placements|package|fee|fees|noc|scholarship|scholarships|attendance|malpractice)\b",
    re.I,
)
_COMPARISON_RE = re.compile(
    r"\b(?:compare|comparison|difference|differences|versus|vs\.?|across\s+branches|both\s+branches|all\s+branches)\b",
    re.I,
)
_COURSE_LIST_CUE_RE = re.compile(r"\b(?:subjects?|courses?|curriculum|structure|credits?)\b", re.I)
_FULL_SYLLABUS_RE = re.compile(
    r"\b(?:all\s+(?:the\s+)?units?|every\s+unit|unit[- ]?wise|units\s+of|"
    r"list\s+of\s+units|complete\s+(?:course|syllabus)|full\s+(?:course|syllabus)|"
    r"entire\s+course|syllabus|full\s+details|give\s+full\s+details)\b",
    re.I,
)
_COURSE_CODE_RE = re.compile(r"\b(\d{2}[A-Z]{2}\s?[A-Z0-9]{4})\b", re.I)
_QUERY_STOP_WORDS = {
    "what", "which", "where", "when", "who", "why", "how", "does", "give", "show",
    "tell", "want", "need", "please", "about", "from", "with", "that", "this",
    "there", "their", "have", "has", "are", "the", "and", "for", "all", "unit",
    "units", "syllabus", "subject", "subjects", "course", "courses", "contact",
    "hours", "provide", "details", "detail", "full", "complete", "me", "of",
    "including", "detailed", "topics", "every", "entire", "semester", "explain",
    "list", "describe", "can", "you", "document", "branch", "under", "its", "any",
    "in", "on", "to", "is", "as", "by", "or", "at", "an",
}

_SEMESTER_SPECS = (
    ("E1S1", re.compile(r"\b(?:e1\s*[-–—]?\s*s1|(?:1st|first)\s+year\s*[:\-–—,]?\s*(?:sem(?:ester)?\s*[:\-–—]?\s*(?:1|i)(?!\s*(?:i|v|x|\d))|(?:1st|first)\s+sem(?:ester)?))\b", re.I),
             re.compile(r"\b(?:first\s+sem(?:ester)?|1st\s+sem(?:ester)?|sem(?:ester)?\s*[:\-–—]?\s*(?:1|i)(?!\s*(?:i|v|x|\d)))\b", re.I)),
    ("E1S2", re.compile(r"\b(?:e1\s*[-–—]?\s*s2|(?:1st|first)\s+year\s*[:\-–—,]?\s*(?:sem(?:ester)?\s*[:\-–—]?\s*(?:2|ii)(?!\s*(?:i|\d))|(?:2nd|second)\s+sem(?:ester)?))\b", re.I),
             re.compile(r"\b(?:second\s+sem(?:ester)?|2nd\s+sem(?:ester)?|sem(?:ester)?\s*[:\-–—]?\s*(?:2|ii)(?!\s*(?:i|\d)))\b", re.I)),
    ("E2S1", re.compile(r"\b(?:e2\s*[-–—]?\s*s1|(?:2nd|second)\s+year\s*[:\-–—,]?\s*(?:sem(?:ester)?\s*[:\-–—]?\s*(?:1|i|3|iii)(?!\s*(?:i|v|x|\d))|(?:1st|first)\s+sem(?:ester)?))\b", re.I),
             re.compile(r"\b(?:third\s+sem(?:ester)?|3rd\s+sem(?:ester)?|sem(?:ester)?\s*[:\-–—]?\s*(?:3|iii))\b", re.I)),
    ("E2S2", re.compile(r"\b(?:e2\s*[-–—]?\s*s2|(?:2nd|second)\s+year\s*[:\-–—,]?\s*(?:sem(?:ester)?\s*[:\-–—]?\s*(?:2|ii|4|iv)(?!\s*(?:i|\d))|(?:2nd|second)\s+sem(?:ester)?))\b", re.I),
             re.compile(r"\b(?:fourth\s+sem(?:ester)?|4th\s+sem(?:ester)?|sem(?:ester)?\s*[:\-–—]?\s*(?:4|iv))\b", re.I)),
    ("E3S1", re.compile(r"\b(?:e3\s*[-–—]?\s*s1|(?:3rd|third)\s+year\s*[:\-–—,]?\s*(?:sem(?:ester)?\s*[:\-–—]?\s*(?:1|i|5|v)(?!\s*i)|(?:1st|first)\s+sem(?:ester)?))\b", re.I),
             re.compile(r"\b(?:fifth\s+sem(?:ester)?|5th\s+sem(?:ester)?|sem(?:ester)?\s*[:\-–—]?\s*(?:5|v)(?!\s*i))\b", re.I)),
    ("E3S2", re.compile(r"\b(?:e3\s*[-–—]?\s*s2|(?:3rd|third)\s+year\s*[:\-–—,]?\s*(?:sem(?:ester)?\s*[:\-–—]?\s*(?:2|ii|6|vi)(?!\s*i)|(?:2nd|second)\s+sem(?:ester)?))\b", re.I),
             re.compile(r"\b(?:sixth\s+sem(?:ester)?|6th\s+sem(?:ester)?|sem(?:ester)?\s*[:\-–—]?\s*(?:6|vi)(?!\s*i))\b", re.I)),
    ("E4S1", re.compile(r"\b(?:e4\s*[-–—]?\s*s1|(?:4th|fourth|final)\s+year\s*[:\-–—,]?\s*(?:sem(?:ester)?\s*[:\-–—]?\s*(?:1|i|7|vii)(?!\s*i)|(?:1st|first)\s+sem(?:ester)?))\b", re.I),
             re.compile(r"\b(?:seventh\s+sem(?:ester)?|7th\s+sem(?:ester)?|sem(?:ester)?\s*[:\-–—]?\s*(?:7|vii)(?!\s*i))\b", re.I)),
    ("E4S2", re.compile(r"\b(?:e4\s*[-–—]?\s*s2|(?:4th|fourth|final)\s+year\s*[:\-–—,]?\s*(?:sem(?:ester)?\s*[:\-–—]?\s*(?:2|ii|8|viii)|(?:2nd|second)\s+sem(?:ester)?))\b", re.I),
             re.compile(r"\b(?:eighth\s+sem(?:ester)?|8th\s+sem(?:ester)?|sem(?:ester)?\s*[:\-–—]?\s*(?:8|viii))\b", re.I)),
)


@lru_cache(maxsize=1)
def get_embedding_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", local_files_only=True)


@lru_cache(maxsize=1)
def get_reranker_model():
    from sentence_transformers import CrossEncoder
    try:
        return CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", local_files_only=True)
    except Exception:
        cache_root = (
            Path(os.path.expanduser("~")) / ".cache" / "huggingface" / "hub"
            / "models--cross-encoder--ms-marco-MiniLM-L-6-v2" / "snapshots"
        )
        if cache_root.exists():
            for snap in sorted(cache_root.iterdir(), reverse=True):
                if (snap / "config.json").exists() and (snap / "model.safetensors").exists():
                    try:
                        return CrossEncoder(str(snap), local_files_only=True)
                    except Exception:
                        continue
    return None


def _normalize_typos(question: str) -> str:
    text = question or ""
    for pat, repl in _TYPO_REPLACEMENTS:
        text = pat.sub(repl, text)
    return text


def _normalize_doc_name(text: str) -> str:
    cleaned = re.sub(r"\.pdf\b", "", (text or "").lower())
    cleaned = re.sub(r"[_\-.]+", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _get_active_documents() -> list[tuple[str, str]]:
    now = time.monotonic()
    if _ACTIVE_DOCS_CACHE["docs"] and (now - _ACTIVE_DOCS_CACHE["ts"]) < _ACTIVE_DOCS_TTL_SECONDS:
        return _ACTIVE_DOCS_CACHE["docs"]
    try:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT document_id, document_name FROM ingested_documents "
                    "WHERE status = 'active' ORDER BY LENGTH(document_name) DESC;"
                )
                docs = cur.fetchall()
        _ACTIVE_DOCS_CACHE["ts"] = now
        _ACTIVE_DOCS_CACHE["docs"] = docs
        return docs
    except Exception:
        return _ACTIVE_DOCS_CACHE["docs"] or []


def _resolve_scope(question: str) -> tuple[str | None, str | None]:
    """Return (document_id, branch) only when explicitly named; else (None, None)."""
    q_lower = question.lower()
    q_norm = _normalize_doc_name(question)
    docs = _get_active_documents()

    for doc_id, doc_name in docs:
        if doc_name and doc_name.lower() in q_lower:
            return doc_id, None

    best = None
    for doc_id, doc_name in docs:
        stem = _normalize_doc_name(doc_name)
        if len(stem) >= 6 and re.search(rf"\b{re.escape(stem)}\b", q_norm):
            if best is None or len(stem) > best[0]:
                best = (len(stem), doc_id)
    if best:
        return best[1], None

    if _CURRICULUM_SCOPE_RE.search(question) and not _NON_BOS_SCOPE_RE.search(question):
        for pat, branch in _BRANCH_ALIAS_MAP:
            if pat.search(question):
                return None, branch
    return None, None


def _extract_course_code(question: str) -> str | None:
    m = _COURSE_CODE_RE.search(question or "")
    return re.sub(r"\s+", "", m.group(1)).upper() if m else None


def _extract_semester_code(question: str) -> str | None:
    for sem_code, explicit_re, _ in _SEMESTER_SPECS:
        if explicit_re.search(question or ""):
            return sem_code
    for sem_code, _, general_re in _SEMESTER_SPECS:
        if general_re.search(question or ""):
            return sem_code
    return None


def _extract_acronym(question: str) -> str | None:
    for pat in (
        r"\bwhat\s+does\s+([A-Za-z][A-Za-z0-9&./-]{1,12})\s+stand\s+for\b",
        r"\bfull\s+form\s+of\s+(?:the\s+)?([A-Za-z][A-Za-z0-9&./-]{1,12})\b",
        r"\bmeaning\s+of\s+(?:the\s+)?([A-Za-z][A-Za-z0-9&./-]{1,12})\b",
    ):
        m = re.search(pat, question or "", re.I)
        if m:
            return m.group(1).strip(".,;:?!()[]{}")
    return None


def _extract_keywords(question: str) -> list[str]:
    tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9&+%.-]*", question or "")
    terms, seen = [], set()
    for tok in tokens:
        cleaned = tok.strip(".,;:()[]{}")
        low = cleaned.lower()
        if (len(cleaned) >= 2 if any(ch.isdigit() for ch in cleaned) else len(cleaned) >= 3):
            if low not in _QUERY_STOP_WORDS and low not in seen:
                terms.append(cleaned)
                seen.add(low)
    return terms[:12]


def _format_parent_result(parent: dict, methods: list[str], similarity=None, rerank_score=None) -> dict:
    p_start, p_end = int(parent["page_start"]), int(parent["page_end"])
    return {
        "id": parent["parent_id"],
        "parent_id": parent["parent_id"],
        "document_id": parent["document_id"],
        "document_name": parent["document_name"],
        "branch": parent.get("branch"),
        "section_type": parent.get("section_type"),
        "course_code": parent.get("course_code"),
        "course_title": parent.get("course_title"),
        "semester_code": parent.get("semester_code"),
        "page_start": p_start,
        "page_end": p_end,
        "page_number": p_start,
        "page_numbers": list(range(p_start, p_end + 1)),
        "title": parent.get("title"),
        "content": parent["content"],
        "token_count": int(parent.get("token_count") or 0),
        "similarity": similarity,
        "rerank_score": rerank_score,
        "retrieval_methods": list(dict.fromkeys(methods)),
    }


def _apply_token_budget(results: list[dict], max_tokens: int = MAX_CONTEXT_TOKENS) -> list[dict]:
    selected, used = [], 0
    for item in results:
        tok = item.get("token_count") or int(len((item.get("content") or "").split()) * 1.35)
        if selected and (used + tok > max_tokens):
            continue
        selected.append(item)
        used += tok
    return selected


_NON_POLICY_META_DOCS = (
    "major_project_documentation.pdf",
    "verification_report.pdf",
    "meami_resume.pdf",
)
_META_DOC_CUE_RE = re.compile(
    r"\b(?:major\s+project|project\s+doc(?:umentation)?|verification\s+report|resume|cv|uniassist|meami)\b",
    re.I,
)


def _title_overlap_score(title: str | None, content: str, terms: list[str]) -> int:
    t_low = (title or "").lower().strip()
    c_low = (content or "").lower()
    score = 0
    if t_low and terms:
        joined = " ".join(t.lower() for t in terms)
        if t_low == joined:
            score += 10
    for term in terms:
        tl = term.lower()
        variants = [tl, tl[:-1]] if (len(tl) >= 5 and tl.endswith("s")) else [tl]
        if any(re.search(rf"\b{re.escape(v)}\b", t_low) for v in variants):
            score += 5
        elif any(v in t_low for v in variants):
            score += 3
        elif any(re.search(rf"\b{re.escape(v)}\b", c_low) for v in variants):
            score += 1
    return score


def retrieve_context(question: str, top_k: int = 8, document_id: str | None = None) -> list[dict]:
    """Retrieve complete parent_sections using metadata boosts + hybrid child search + reranking."""
    norm_q = _normalize_typos(question).strip()
    if not norm_q:
        return []

    scoped_doc_id, scoped_branch = (document_id, None) if document_id else _resolve_scope(norm_q)
    code = _extract_course_code(norm_q)
    sem_code = _extract_semester_code(norm_q)
    acronym = _extract_acronym(norm_q)
    kw_terms = _extract_keywords(norm_q)
    is_comparison = bool(_COMPARISON_RE.search(norm_q))
    is_full_syllabus = bool(_FULL_SYLLABUS_RE.search(norm_q))

    # 1. Positional tail/head lookup on a named document ("last course", "first course").
    if scoped_doc_id and re.search(r"\b(?:last|final)\s+course\b", norm_q, re.I):
        tail = fetch_parents_by_metadata(
            document_id=scoped_doc_id, section_types=["course", "lab"], order_desc=True, limit=1
        )
        if tail:
            return [_format_parent_result(tail[0], ["positional_last_course"])]
    if scoped_doc_id and re.search(r"\bfirst\s+course\b", norm_q, re.I):
        head = fetch_parents_by_metadata(
            document_id=scoped_doc_id, section_types=["course", "lab"], order_desc=False, limit=1
        )
        if head:
            return [_format_parent_result(head[0], ["positional_first_course"])]

    # 2. Acronym / definition lookup (prioritized before syllabus/semester tables).
    if acronym:
        defs = fetch_parents_by_metadata(
            document_id=scoped_doc_id, branch=scoped_branch, section_types=["definition"], limit=20
        )
        def_re = re.compile(rf"\b{re.escape(acronym)}\b", re.I)
        matched_defs = [p for p in defs if def_re.search(p["content"])]
        if matched_defs:
            # Prefer parents containing explicit "definition"/"stands for"/colon pattern.
            matched_defs.sort(
                key=lambda p: (
                    1 if re.search(rf"\b{re.escape(acronym)}\s*(?:[-–—:=]|,\s*definition)", p["content"], re.I) else 0,
                    1 if "definition" in (p.get("title") or "").lower() else 0,
                ),
                reverse=True,
            )
            return _apply_token_budget([_format_parent_result(p, ["acronym_definition"]) for p in matched_defs[:2]])

    # 3. Exact course code lookup (real, placeholder, or spaced: 25AI2104, 23CS1181, 25AIXXXX, 26CE YY46).
    if code:
        code_parents = fetch_parents_by_metadata(
            document_id=scoped_doc_id,
            branch=scoped_branch,
            section_types=["course", "lab"],
            course_code=code,
            limit=200,
        )
        if code_parents:
            code_parts = {code.lower()} | {p.lower() for p in _COURSE_CODE_RE.search(norm_q).group(1).split()}
            title_terms = [t for t in kw_terms if t.lower() not in code_parts]
            if len(code_parents) > 1 and title_terms:
                code_parents.sort(
                    key=lambda p: _title_overlap_score(p.get("course_title"), p["content"], title_terms),
                    reverse=True,
                )
            return _apply_token_budget([_format_parent_result(code_parents[0], ["course_code_match"])])

    # 4. Semester curriculum table lookup (E1S1..E4S2) when asking for subjects/courses/credits.
    if sem_code and _COURSE_LIST_CUE_RE.search(norm_q) and not is_full_syllabus:
        tables = fetch_parents_by_metadata(
            document_id=scoped_doc_id,
            branch=scoped_branch,
            section_types=["semester_table"],
            semester_code=sem_code,
            limit=3,
        )
        if tables:
            chosen = tables[0]
            out = [_format_parent_result(chosen, ["semester_table_match"])]
            # Also attach the matching credits distribution definition parent if in the same document.
            credits_defs = fetch_parents_by_metadata(
                document_id=chosen["document_id"], section_types=["definition"], limit=20
            )
            for cd in credits_defs:
                if "credits distribution" in (cd.get("title") or "").lower() or (
                    "credits distribution" in cd["content"].lower() and sem_code in cd["content"].upper()
                ):
                    out.append(_format_parent_result(cd, ["semester_credits_summary"]))
                    break
            return _apply_token_budget(out)

    # 5. Universal hybrid search on child_chunks (pgvector cosine + PostgreSQL FTS + weighted RRF).
    model = get_embedding_model()
    query_emb = model.encode(norm_q, normalize_embeddings=True)
    vec_hits = search_child_vectors(query_emb, top_k=30, document_id=scoped_doc_id, branch=scoped_branch)
    fts_terms = kw_terms + ([acronym, "definition"] if acronym else [])
    fts_hits = search_child_fts(fts_terms, limit=30, document_id=scoped_doc_id, branch=scoped_branch)

    rrf_k = 40
    merged: dict[str, dict] = {}
    for rank, row in enumerate(vec_hits, start=1):
        cid = row["child_id"]
        item = dict(row)
        item["rrf_score"] = 1.2 / (rrf_k + rank)
        item["methods"] = ["semantic"]
        merged[cid] = item

    for rank, row in enumerate(fts_hits, start=1):
        cid = row["child_id"]
        if cid in merged:
            merged[cid]["rrf_score"] += 1.0 / (rrf_k + rank)
            merged[cid]["methods"].append("keyword")
        else:
            item = dict(row)
            item["rrf_score"] = 1.0 / (rrf_k + rank)
            item["methods"] = ["keyword"]
            merged[cid] = item

    if not merged:
        return []

    candidates = sorted(
        merged.values(),
        key=lambda x: (x["rrf_score"], x.get("similarity") or 0.0),
        reverse=True,
    )[:25]

    reranker = get_reranker_model()
    if reranker is not None:
        scores = reranker.predict([(norm_q, c["content"]) for c in candidates])
        for c, s in zip(candidates, scores):
            c["rerank_score"] = round(float(s), 4)
            c["methods"].append("cross_encoder_rerank")
        candidates.sort(key=lambda x: (x["rerank_score"], x["rrf_score"]), reverse=True)

    # 6. Lift matched children to unique complete parent_sections.
    # For syllabus/unit queries, prefer actual course/lab parents over TOC pages.
    if is_full_syllabus:
        non_toc = [c for c in candidates if c.get("section_type") in ("course", "lab")]
        if non_toc:
            # Re-rank course/lab candidates using course_title word overlap when title words match.
            non_toc.sort(
                key=lambda c: (
                    _title_overlap_score(c.get("course_title"), "", kw_terms) >= max(2, len(kw_terms) - 1),
                    _title_overlap_score(c.get("course_title"), "", kw_terms),
                    c.get("rerank_score", c.get("rrf_score", 0.0)),
                ),
                reverse=True,
            )
            candidates = non_toc + [c for c in candidates if c not in non_toc]
    
    ordered_parent_ids = []
    meta_by_pid = {}
    suppress_meta = (scoped_doc_id is None) and (not _META_DOC_CUE_RE.search(norm_q))
    for c in candidates:
        if suppress_meta and (c.get("document_name") or "").lower() in _NON_POLICY_META_DOCS:
            continue
        pid = c["parent_id"]
        if pid not in meta_by_pid:
            ordered_parent_ids.append(pid)
            meta_by_pid[pid] = c
    
    if not ordered_parent_ids:
        for c in candidates:
            pid = c["parent_id"]
            if pid not in meta_by_pid:
                ordered_parent_ids.append(pid)
                meta_by_pid[pid] = c

    parents = fetch_parents_by_ids(ordered_parent_ids[:max(top_k, 8)])
    results = [
        _format_parent_result(
            p,
            meta_by_pid[p["parent_id"]]["methods"],
            similarity=meta_by_pid[p["parent_id"]].get("similarity"),
            rerank_score=meta_by_pid[p["parent_id"]].get("rerank_score"),
        )
        for p in parents
    ]
    
    # Single primary parent when a single course is requested without comparison words.
    if results and not is_comparison and results[0].get("section_type") in ("course", "lab"):
        if is_full_syllabus or (
            _title_overlap_score(results[0].get("course_title"), "", kw_terms) >= 2
        ):
            return _apply_token_budget(results[:1])

    return _apply_token_budget(results[:top_k])
