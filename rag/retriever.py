"""Course/syllabus-aware hybrid retriever for UniAssist.

For complete-syllabus questions, resolves course-title metadata across documents,
then retrieves the associated Unit I through Unit VI chunks in source order.
Normal semantic + keyword hybrid retrieval remains the fallback for other queries.
"""

import re
from functools import lru_cache

from database.connection import get_connection
from database.vector_store import search_similar_chunks, search_keyword_chunks


@lru_cache(maxsize=1)
def get_embedding_model():
    """Load and cache the embedding model only when semantic retrieval is needed."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2",
        local_files_only=True,
    )


@lru_cache(maxsize=1)
def get_reranker_model():
    """Load and cache a local cross-encoder reranker if available offline."""
    import os
    from pathlib import Path
    from sentence_transformers import CrossEncoder

    model_name = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    try:
        return CrossEncoder(model_name, local_files_only=True)
    except Exception:
        # Check the standard HuggingFace snapshot directory when files are
        # cached without a complete hub blob index.
        cache_root = (
            Path(os.path.expanduser("~"))
            / ".cache"
            / "huggingface"
            / "hub"
            / "models--cross-encoder--ms-marco-MiniLM-L-6-v2"
            / "snapshots"
        )
        if cache_root.exists():
            for snap in sorted(cache_root.iterdir(), reverse=True):
                if (snap / "config.json").exists() and (snap / "model.safetensors").exists():
                    try:
                        return CrossEncoder(str(snap), local_files_only=True)
                    except Exception:
                        continue
    return None


STOP_WORDS = {
    "what", "which", "where", "when", "does", "give", "show", "tell",
    "want", "need", "please", "about", "from", "with", "that", "this",
    "there", "their", "have", "has", "are", "the", "and", "for", "all",
    "unit", "units", "syllabus", "subject", "course", "contact", "hours",
    "provide", "details", "detail", "full", "complete", "me", "of",
    "including", "detailed", "topics", "every", "entire", "semester",
    "explain", "list", "describe", "please", "can", "you", "from",
}

# Additional low-discriminative question/policy words excluded from keyword
# search (kept separate from STOP_WORDS so syllabus matching is unchanged).
QUERY_STOP_WORDS = STOP_WORDS | {
    "who", "whom", "whose", "why", "how", "did", "done", "needed", "these",
    "those", "had", "was", "were", "any", "could", "would", "should", "must",
    "may", "might", "will", "shall", "your", "our", "its", "not", "many",
    "much", "get", "gets", "made", "make", "allowed",
    "minimum", "maximum", "required", "require", "requires", "appear",
    "appears", "take", "write", "rule", "rules", "guideline", "guidelines",
    "policy", "policies", "during", "towards", "toward", "under", "into",
    "over", "after", "before", "between", "within", "student", "students",
    "university", "college", "rgukt", "srikakulam", "campus",
}

# Non-policy/meta documents (project reports, test fixtures, personal resumes)
# are suppressed for general university queries unless explicitly requested.
_NON_POLICY_DOC_HINTS = (
    ("test_document", ("test document", "test_document", "test001")),
    ("project_documentation", ("project documentation", "major project", "notebook", "rag", "minilm", "embedding", "retrieval")),
    ("resume", ("resume", "cv", "curriculum vitae")),
    ("verification_report", ("verification report", "verification_report")),
)

SECTION_HEADING_RE = re.compile(
    r"^\s*((?:\d+(?:\.\d+)*\.?\s+[A-Z][A-Za-z0-9 &()/-]{2,60}:?)|(?:Annexure[-\s]*\d+\s*:\s*[A-Za-z0-9 &()/-]{2,60}))",
)

UNIT_PATTERN = re.compile(r"\bunit\s*[-–—:]?\s*(i{1,3}|iv|v|vi|1|2|3|4|5|6)\b", re.I)
COURSE_CODE_RE = re.compile(r"\b\d{2}[A-Z]{2}\s?[A-Z0-9]{4}\b", re.I)
_BRANCH_CODE_TO_DOC_HINTS = {
    "CE": ("civil",),
    "CS": ("cse",),
    "AI": ("aiml",),
    "EC": ("ece",),
    "EE": ("eee",),
    "ME": ("mech",),
}
UNIT_TO_NUMBER = {"i": 1, "ii": 2, "iii": 3, "iv": 4, "v": 5, "vi": 6,
                  "1": 1, "2": 2, "3": 3, "4": 4, "5": 5, "6": 6}


def _extract_search_terms(question):
    tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9&+.-]*", question or "")
    terms, seen = [], set()
    for token in tokens:
        cleaned = token.strip(".,;:()[]{}")
        lowered = cleaned.lower()
        if len(cleaned) >= 3 and lowered not in STOP_WORDS and lowered not in seen:
            terms.append(cleaned)
            seen.add(lowered)
    return terms[:15]


def _extract_keyword_terms(question):
    """Extract discriminative terms for hybrid keyword retrieval.

    Drops generic question/policy filler words while preserving topic nouns,
    hyphenated compounds (e.g. 'end-semester'), course codes, and percentages.
    """
    tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9&+%.-]*", question or "")
    terms, seen = [], set()
    for token in tokens:
        cleaned = token.strip(".,;:()[]{}")
        lowered = cleaned.lower()
        has_digit = any(ch.isdigit() for ch in cleaned)
        valid_len = len(cleaned) >= 2 if has_digit else len(cleaned) >= 3
        if valid_len and lowered not in QUERY_STOP_WORDS and lowered not in seen:
            terms.append(cleaned)
            seen.add(lowered)
    if not terms:
        return _extract_search_terms(question)
    return terms[:12]


def _should_skip_document(question, document_name):
    """Skip meta/test/resume artifacts unless the query explicitly targets them."""
    doc_lower = (document_name or "").lower()
    q_lower = (question or "").lower()
    for doc_hint, query_triggers in _NON_POLICY_DOC_HINTS:
        if doc_hint in doc_lower:
            return not any(trigger in q_lower for trigger in query_triggers)
    return False


def _extract_section_heading(content):
    """Return a normalized leading section heading (e.g. '8. ATTENDANCE:') if present."""
    first_line = (content or "").strip().splitlines()[0] if (content or "").strip() else ""
    match = SECTION_HEADING_RE.match(first_line)
    if not match:
        return None
    return re.sub(r"\s+", " ", match.group(1)).strip().rstrip(":").lower()


def _expand_same_section_neighbors(top_item, existing_keys, max_neighbors=2):
    """Fetch immediately adjacent chunks from the exact same policy section.

    Prevents losing opening/exception clauses (e.g. 8. ATTENDANCE A/B or F/G/H)
    when the cross-encoder ranks a middle clause (8. ATTENDANCE C/D/E) highest.
    """
    doc_id = top_item.get("document_id")
    center_idx = top_item.get("chunk_index")
    heading = _extract_section_heading(top_item.get("content", ""))
    if not doc_id or center_idx is None or not heading:
        return []

    neighbor_indices = [center_idx - 1, center_idx + 1]
    try:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT id, document_id, document_name, chunk_index,
                           page_number, page_numbers, chunk_type,
                           content, metadata
                    FROM document_chunks
                    WHERE document_id = %s
                      AND chunk_index = ANY(%s)
                    ORDER BY chunk_index;
                    """,
                    (doc_id, neighbor_indices),
                )
                rows = cur.fetchall()
                columns = [desc.name for desc in cur.description]
    except Exception:
        return []

    added = []
    for row in rows:
        item = dict(zip(columns, row))
        if _extract_section_heading(item.get("content", "")) != heading:
            continue
        key = item.get("id") or (item.get("document_id"), item.get("chunk_index"), item.get("content"))
        if key in existing_keys:
            continue
        item["retrieval_methods"] = ["same_section_neighbor"]
        added.append(item)
        existing_keys.add(key)
        if len(added) >= max_neighbors:
            break
    return added


def _is_full_syllabus_request(question):
    text = (question or "").lower()
    return any(phrase in text for phrase in (
        "syllabus", "all units", "every unit", "complete course",
        "full course", "entire course", "unit 1 to unit 6", "units 1 to 6",
        "unit i to unit vi", "units i to vi",
    ))


def _normalize_code(text):
    """Strip all whitespace and lowercase for resilient course-code matching."""
    return re.sub(r"\s+", "", text or "").lower()


def _course_code(question):
    match = COURSE_CODE_RE.search(question or "")
    return re.sub(r"\s+", "", match.group(0)).upper() if match else None


def _branch_doc_match_bonus(document_name, code=None, question=""):
    """Prefer the branch-matching BoS PDF over exact duplicate copies in other PDFs."""
    doc_lower = (document_name or "").lower()
    if code and len(code) >= 4:
        branch = code[2:4].upper()
        for hint in _BRANCH_CODE_TO_DOC_HINTS.get(branch, ()):
            if hint in doc_lower:
                return 250
    q_lower = (question or "").lower()
    for hints in _BRANCH_CODE_TO_DOC_HINTS.values():
        for hint in hints:
            if re.search(rf"\b{re.escape(hint)}\b", q_lower) and hint in doc_lower:
                return 150
    return 0


def _is_course_metadata_chunk(content):
    text = (content or "").lower()
    return any(marker in text for marker in (
        "course name", "course title", "course code:", "course code =",
        "course name =", "course name:", "l-t-p =", "l-t-p:",
    ))


def _deduplicate_chunks_prefer_doc(chunks, preferred_doc_id=None):
    """Drop exact duplicate chunk contents from other branch PDFs."""
    seen = set()
    unique = []
    # Process preferred document first if supplied so we keep its copy.
    ordered = (
        sorted(chunks, key=lambda c: 0 if c.get("document_id") == preferred_doc_id else 1)
        if preferred_doc_id is not None
        else chunks
    )
    for item in ordered:
        sig = re.sub(r"\s+", " ", (item.get("content") or "")).strip()
        if sig and sig in seen:
            continue
        if sig:
            seen.add(sig)
        unique.append(item)
    return unique


def _unit_numbers(content):
    found = set()
    for match in UNIT_PATTERN.finditer(content or ""):
        value = match.group(1).lower()
        found.add(UNIT_TO_NUMBER.get(value, 0))
    found.discard(0)
    return found


def _load_course_metadata_rows(code=None):
    """Return likely course metadata/heading chunks from the document library."""
    with get_connection() as conn:
        with conn.cursor() as cur:
            if code:
                cur.execute(
                    """
                    SELECT document_id, document_name, chunk_index, content
                    FROM document_chunks
                    WHERE content ILIKE '%%course name%%'
                       OR content ILIKE '%%course title%%'
                       OR content ILIKE '%%course code:%%'
                       OR content ILIKE '%%course code =%%'
                       OR content ILIKE '%%course name =%%'
                       OR content ILIKE '%%course name:%%'
                       OR REGEXP_REPLACE(UPPER(content), '\\s+', '', 'g') LIKE %s
                    ORDER BY document_name, chunk_index;
                    """,
                    (f"%{code.upper()}%",),
                )
            else:
                cur.execute(
                    """
                    SELECT document_id, document_name, chunk_index, content
                    FROM document_chunks
                    WHERE content ILIKE '%course name%'
                       OR content ILIKE '%course title%'
                       OR content ILIKE '%course code:%'
                       OR content ILIKE '%course code =%'
                       OR content ILIKE '%course name =%'
                       OR content ILIKE '%course name:%'
                    ORDER BY document_name, chunk_index;
                    """
                )
            return cur.fetchall()


def _score_metadata(content, terms, code=None):
    text = (content or "").lower()
    hits = sum(1 for term in terms if term.lower() in text)
    if code and _normalize_code(code) in _normalize_code(text):
        hits += 1000
    return hits


def _load_document_chunks(document_id):
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, document_id, document_name, chunk_index,
                       page_number, page_numbers, chunk_type, content, metadata
                FROM document_chunks
                WHERE document_id = %s
                ORDER BY chunk_index;
                """,
                (document_id,),
            )
            rows = cur.fetchall()
            columns = [desc.name for desc in cur.description]
    return [dict(zip(columns, row)) for row in rows]


def _chunk_pages(chunk):
    pages = set()
    if chunk.get("page_number") is not None:
        pages.add(int(chunk["page_number"]))
    for p in chunk.get("page_numbers") or []:
        if p is not None:
            pages.add(int(p))
    return pages


def _same_page_syllabus_fallback(chunks, terms, code=None, max_chunks=12):
    """Fallback when a matched metadata table chunk sits on a page with syllabus chunks.

    Includes all remaining chunks on the same page plus following adjacent chunks
    in chunk_index order until Unit VI or the next course metadata table.
    """
    best = None
    norm_code = _normalize_code(code) if code else None

    for anchor_pos, anchor in enumerate(chunks):
        anchor_text = anchor.get("content", "")
        if not _is_course_metadata_chunk(anchor_text) and not (
            norm_code and norm_code in _normalize_code(anchor_text)
        ):
            continue
        code_hit = bool(norm_code and norm_code in _normalize_code(anchor_text))
        title_hits = sum(1 for term in terms if term.lower() in anchor_text.lower())
        if not code_hit and not title_hits:
            continue

        anchor_pages = _chunk_pages(anchor)
        section = [anchor]
        section_units = set(_unit_numbers(anchor_text))
        hit_unit_vi = 6 in section_units

        for pos in range(anchor_pos + 1, min(len(chunks), anchor_pos + max_chunks)):
            nxt = chunks[pos]
            nxt_text = nxt.get("content", "")
            nxt_pages = _chunk_pages(nxt)
            same_page = bool(anchor_pages and (nxt_pages & anchor_pages))

            # Stop before the next course's metadata table once we have left the anchor chunk.
            if _is_course_metadata_chunk(nxt_text) and (
                not code_hit or norm_code not in _normalize_code(nxt_text)
            ):
                break

            # Keep chunks on the same page or while still collecting up to Unit VI.
            if same_page or not hit_unit_vi:
                section.append(nxt)
                nxt_units = _unit_numbers(nxt_text)
                section_units.update(nxt_units)
                if 6 in nxt_units:
                    hit_unit_vi = True
                    # Stop after Unit VI once we finish its page/chunk.
                    break
            else:
                break

        if len(section) < 2 and not section_units:
            continue

        score = (1000 if code_hit else 0) + (title_hits * 100) + len(section_units) * 10
        if terms and title_hits == len(terms):
            score += 150
        if section_units.issuperset({1, 2, 3, 4, 5, 6}):
            score += 30
        elif {1, 6}.issubset(section_units):
            score += 20
        score -= max(0, len(section) - 12)

        candidate = (score, section, section_units, code_hit, title_hits)
        if best is None or candidate[0] > best[0]:
            best = candidate

    if not best:
        return None

    section = best[1]
    for row in section:
        row["retrieval_methods"] = ["course_title_match", "same_page_syllabus_fallback"]
    return best


def _find_syllabus_section(chunks, terms, code=None):
    """Find a title/code-matching course anchor and its Unit I-to-VI section."""
    if not chunks:
        return None

    norm_code = _normalize_code(code) if code else None
    unit_i_positions = [i for i, row in enumerate(chunks)
                        if 1 in _unit_numbers(row.get("content", ""))]
    best = None

    for unit_i_pos in unit_i_positions:
        # Course metadata is commonly in the same chunk or a few chunks before Unit I.
        anchor_candidates = range(max(0, unit_i_pos - 10), unit_i_pos + 1)
        for anchor_pos in anchor_candidates:
            anchor_text = chunks[anchor_pos].get("content", "")
            title_hits = sum(1 for term in terms if term.lower() in anchor_text.lower())
            code_hit = bool(norm_code and norm_code in _normalize_code(anchor_text))
            if not title_hits and not code_hit:
                continue

            # Scan forward from this course heading until Unit VI or another course table.
            end_pos = None
            units_found = set()
            for pos in range(anchor_pos, min(len(chunks), anchor_pos + 35)):
                pos_text = chunks[pos].get("content", "")
                if pos > anchor_pos and _is_course_metadata_chunk(pos_text) and (
                    not code_hit or norm_code not in _normalize_code(pos_text)
                ):
                    break
                units_found.update(_unit_numbers(pos_text))
                if 6 in _unit_numbers(pos_text):
                    end_pos = pos
                    break
            if end_pos is None or 1 not in units_found:
                continue

            section = chunks[anchor_pos:end_pos + 1]
            section_units = set()
            for row in section:
                section_units.update(_unit_numbers(row.get("content", "")))

            # Prioritize exact course code, title coverage, and metadata-table anchors
            # over unit-label bonuses so a single generic word match (e.g. "Management")
            # or a body paragraph mentioning another course never beats an exact match.
            score = (1000 if code_hit else 0) + (title_hits * 100) + len(section_units) * 10
            if _is_course_metadata_chunk(anchor_text) and title_hits:
                score += 50
            if terms and title_hits == len(terms):
                score += 150
            if section_units.issuperset({1, 2, 3, 4, 5, 6}):
                score += 30
            elif {1, 6}.issubset(section_units):
                score += 20
            score -= max(0, len(section) - 12)
            candidate = (score, section, section_units, code_hit, title_hits)
            if best is None or candidate[0] > best[0]:
                best = candidate

    if not best:
        # Same-page / adjacent-chunk fallback if Unit I..VI labels were incomplete.
        fallback = _same_page_syllabus_fallback(chunks, terms, code=code)
        return fallback[1] if fallback else None

    section = best[1]
    for row in section:
        row["retrieval_methods"] = ["course_title_match", "ordered_syllabus_section"]
    return section


def _score_syllabus_candidate(section, terms, code, document_name, question):
    """Score a retrieved syllabus section by actual anchor match, completeness, and branch."""
    anchor_text = section[0].get("content", "") if section else ""
    combined_text = "\n".join(row.get("content", "") for row in section)
    norm_code = _normalize_code(code) if code else None
    code_hit = bool(norm_code and norm_code in _normalize_code(combined_text))
    title_hits = sum(1 for term in terms if term.lower() in anchor_text.lower())
    if not title_hits:
        title_hits = sum(1 for term in terms if term.lower() in combined_text.lower())

    units = set()
    for row in section:
        units.update(_unit_numbers(row.get("content", "")))

    score = (1000 if code_hit else 0) + (title_hits * 100) + len(units) * 10
    if _is_course_metadata_chunk(anchor_text) and title_hits:
        score += 50
    if terms and title_hits == len(terms):
        score += 150
    if units.issuperset({1, 2, 3, 4, 5, 6}):
        score += 30
    elif {1, 6}.issubset(units):
        score += 20
    score += _branch_doc_match_bonus(document_name, code=code, question=question)
    score -= max(0, len(section) - 12)
    return score, units, code_hit, title_hits


def _extract_acronym_query(question):
    """Extract an acronym from 'what does X stand for' / 'full form of X' / 'meaning of X'."""
    text = question or ""
    patterns = (
        r"\bwhat\s+does\s+([A-Za-z][A-Za-z0-9&./-]{1,12})\s+stand\s+for\b",
        r"\bfull\s+form\s+of\s+(?:the\s+)?([A-Za-z][A-Za-z0-9&./-]{1,12})\b",
        r"\bmeaning\s+of\s+(?:the\s+)?([A-Za-z][A-Za-z0-9&./-]{1,12})\b",
        r"\bexpansion\s+of\s+(?:the\s+)?([A-Za-z][A-Za-z0-9&./-]{1,12})\b",
    )
    for pattern in patterns:
        match = re.search(pattern, text, re.I)
        if match:
            return match.group(1).strip(".,;:?!()[]{}")
    return None


def _is_acronym_definition_chunk(content, acronym):
    """Return True if a chunk likely defines the given acronym verbatim."""
    if not content or not acronym:
        return False
    esc = re.escape(acronym)
    if re.search(rf"\b{esc}\s*,\s*definition\s*=", content, re.I):
        return True
    if re.search(rf"\b{esc}\s*(?:[-–—:=])\s*[A-Za-z]", content, re.I):
        return True
    return False


def _fetch_acronym_definition_chunks(acronym, document_id=None, limit=8):
    """Directly fetch chunks containing an acronym alongside definition cues."""
    pat_acronym = f"%{acronym}%"
    pat_def_eq = f"%{acronym}%Definition%"
    try:
        with get_connection() as conn:
            with conn.cursor() as cur:
                if document_id:
                    cur.execute(
                        """
                        SELECT id, document_id, document_name, chunk_index,
                               page_number, page_numbers, chunk_type,
                               content, metadata
                        FROM document_chunks
                        WHERE document_id = %s
                          AND content ILIKE %s
                          AND (
                              content ILIKE %s
                              OR content ILIKE '%%definition%%'
                              OR content ILIKE '%%abbreviation%%'
                              OR content ILIKE '%%stand for%%'
                              OR content ILIKE '%%full form%%'
                          )
                        ORDER BY
                            CASE WHEN content ILIKE %s THEN 0 ELSE 1 END,
                            page_number,
                            chunk_index
                        LIMIT %s;
                        """,
                        (document_id, pat_acronym, pat_def_eq, pat_def_eq, limit),
                    )
                else:
                    cur.execute(
                        """
                        SELECT id, document_id, document_name, chunk_index,
                               page_number, page_numbers, chunk_type,
                               content, metadata
                        FROM document_chunks
                        WHERE content ILIKE %s
                          AND (
                              content ILIKE %s
                              OR content ILIKE '%%definition%%'
                              OR content ILIKE '%%abbreviation%%'
                              OR content ILIKE '%%stand for%%'
                              OR content ILIKE '%%full form%%'
                          )
                        ORDER BY
                            CASE WHEN content ILIKE %s THEN 0 ELSE 1 END,
                            page_number,
                            chunk_index
                        LIMIT %s;
                        """,
                        (pat_acronym, pat_def_eq, pat_def_eq, limit),
                    )
                rows = cur.fetchall()
                columns = [desc.name for desc in cur.description]
    except Exception:
        return []

    results = []
    for row in rows:
        item = dict(zip(columns, row))
        if _is_acronym_definition_chunk(item.get("content", ""), acronym) or "definition" in (item.get("content") or "").lower():
            results.append(item)
    return results


def _normalize_doc_name(text):
    cleaned = (text or "").lower()
    cleaned = re.sub(r"\.pdf\b", "", cleaned)
    cleaned = re.sub(r"[_\-\.]+", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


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
    (re.compile(r"\bdepartm(?:nt|entt)\b", re.I), "department"),
)

_BRANCH_ALIAS_TO_BOS = (
    (re.compile(r"\b(?:ai\s*&\s*ml|ai\s+and\s+ml|aiml|artificial\s+intelligence)\b", re.I), "aiml"),
    (re.compile(r"\b(?:cse|computer\s+science)\b", re.I), "cse"),
    (re.compile(r"\b(?:civil)\b|\bce\s+(?:branch|dept|department|bos)\b", re.I), "civil"),
    (re.compile(r"\b(?:ece|electronics\s+and\s+communication)\b", re.I), "ece"),
    (re.compile(r"\b(?:eee|electrical\s+and\s+electronics)\b", re.I), "eee"),
    (re.compile(r"\b(?:mech|mechanical)\b|\bme\s+(?:branch|dept|department|bos)\b", re.I), "mech"),
)

_CURRICULUM_SCOPE_RE = re.compile(
    r"\b(?:bos|branch|subjects?|courses?|curriculum|structure|credits?|syllabus|semesters?|sem|units?)\b",
    re.I,
)
_NON_BOS_SCOPE_RE = re.compile(
    r"\b(?:faculty|hod|professor|professors|staff|teacher|teachers|placement|placements|package|fee|fees|noc|scholarship|scholarships)\b",
    re.I,
)

# Semester code -> (query detection regex, search labels with NO loose 'I-I' substring)
_SEMESTER_SPECS = (
    (
        "E1S1",
        re.compile(r"\b(?:e1\s*[-–]?\s*s1|e1\s+sem(?:ester)?\s*(?:1|i)|1st\s+year\s+(?:1st|first)\s+sem(?:ester)?|first\s+sem(?:ester)?|1st\s+sem(?:ester)?|sem(?:ester)?\s*[-–]?\s*(?:1|i)(?!\s*(?:i|v|x|\d)))\b", re.I),
        ("E1S1", "SEMESTER-1", "SEMESTER-I", "SEMESTER 1", "SEMESTER I"),
    ),
    (
        "E1S2",
        re.compile(r"\b(?:e1\s*[-–]?\s*s2|e1\s+sem(?:ester)?\s*(?:2|ii)|1st\s+year\s+(?:2nd|second)\s+sem(?:ester)?|second\s+sem(?:ester)?|2nd\s+sem(?:ester)?|sem(?:ester)?\s*[-–]?\s*(?:2|ii)(?!\s*(?:i|\d)))\b", re.I),
        ("E1S2", "SEMESTER-2", "SEMESTER-II", "SEMESTER 2", "SEMESTER II"),
    ),
    (
        "E2S1",
        re.compile(r"\b(?:e2\s*[-–]?\s*s1|e2\s+sem(?:ester)?\s*(?:1|i|3|iii)|2nd\s+year\s+(?:1st|first)\s+sem(?:ester)?|third\s+sem(?:ester)?|3rd\s+sem(?:ester)?|sem(?:ester)?\s*[-–]?\s*(?:3|iii))\b", re.I),
        ("E2S1", "SEMESTER-3", "SEMESTER-III", "SEMESTER 3", "SEMESTER III"),
    ),
    (
        "E2S2",
        re.compile(r"\b(?:e2\s*[-–]?\s*s2|e2\s+sem(?:ester)?\s*(?:2|ii|4|iv)|2nd\s+year\s+(?:2nd|second)\s+sem(?:ester)?|fourth\s+sem(?:ester)?|4th\s+sem(?:ester)?|sem(?:ester)?\s*[-–]?\s*(?:4|iv))\b", re.I),
        ("E2S2", "SEMESTER-4", "SEMESTER-IV", "SEMESTER 4", "SEMESTER IV"),
    ),
    (
        "E3S1",
        re.compile(r"\b(?:e3\s*[-–]?\s*s1|e3\s+sem(?:ester)?\s*(?:1|i|5|v)|3rd\s+year\s+(?:1st|first)\s+sem(?:ester)?|fifth\s+sem(?:ester)?|5th\s+sem(?:ester)?|sem(?:ester)?\s*[-–]?\s*(?:5|v)(?!\s*i))\b", re.I),
        ("E3S1", "SEMESTER-5", "SEMESTER-V", "SEMESTER 5", "SEMESTER V"),
    ),
    (
        "E3S2",
        re.compile(r"\b(?:e3\s*[-–]?\s*s2|e3\s+sem(?:ester)?\s*(?:2|ii|6|vi)|3rd\s+year\s+(?:2nd|second)\s+sem(?:ester)?|sixth\s+sem(?:ester)?|6th\s+sem(?:ester)?|sem(?:ester)?\s*[-–]?\s*(?:6|vi)(?!\s*i))\b", re.I),
        ("E3S2", "SEMESTER-6", "SEMESTER-VI", "SEMESTER 6", "SEMESTER VI"),
    ),
    (
        "E4S1",
        re.compile(r"\b(?:e4\s*[-–]?\s*s1|e4\s+sem(?:ester)?\s*(?:1|i|7|vii)|(?:4th|final)\s+year\s+(?:1st|first)\s+sem(?:ester)?|seventh\s+sem(?:ester)?|7th\s+sem(?:ester)?|sem(?:ester)?\s*[-–]?\s*(?:7|vii)(?!\s*i))\b", re.I),
        ("E4S1", "SEMESTER-7", "SEMESTER-VII", "SEMESTER 7", "SEMESTER VII"),
    ),
    (
        "E4S2",
        re.compile(r"\b(?:e4\s*[-–]?\s*s2|e4\s+sem(?:ester)?\s*(?:2|ii|8|viii)|(?:4th|final)\s+year\s+(?:2nd|second)\s+sem(?:ester)?|eighth\s+sem(?:ester)?|8th\s+sem(?:ester)?|sem(?:ester)?\s*[-–]?\s*(?:8|viii))\b", re.I),
        ("E4S2", "SEMESTER-8", "SEMESTER-VIII", "SEMESTER 8", "SEMESTER VIII"),
    ),
)

_SEMESTER_LIST_CUE_RE = re.compile(
    r"\b(?:subjects?|courses?|curriculum|structure|credit\s+distribution|credits?)\b",
    re.I,
)


def _normalize_query_typos(question):
    """Normalize common student typos before embedding, scoping, and keyword search."""
    text = question or ""
    for pattern, replacement in _TYPO_REPLACEMENTS:
        text = pattern.sub(replacement, text)
    return text


def _extract_semester_info(question):
    """Return (sem_code, search_labels) for a query referencing a semester, else None."""
    text = _normalize_query_typos(question)
    for sem_code, pattern, labels in _SEMESTER_SPECS:
        if pattern.search(text):
            return sem_code, labels
    return None


def _is_semester_course_list_query(question):
    text = _normalize_query_typos(question)
    if _is_full_syllabus_request(text):
        return False
    return bool(_SEMESTER_LIST_CUE_RE.search(text) and _extract_semester_info(text))


def _resolve_branch_bos_doc_id(question, docs):
    """Map branch aliases (e.g. 'ai&ml', 'cse', 'civil') to active BoS document IDs."""
    if not _CURRICULUM_SCOPE_RE.search(question) or _NON_BOS_SCOPE_RE.search(question):
        return None
    for pattern, branch_key in _BRANCH_ALIAS_TO_BOS:
        if pattern.search(question):
            # Prefer active BoS PDF matching the branch key.
            for doc_id, doc_name in docs:
                dl = (doc_name or "").lower()
                if branch_key in dl and "bos" in dl:
                    return doc_id
    return None


def _score_semester_table_chunk(chunk, sem_code, labels):
    """Score chunks to strongly prefer semester overview tables over syllabus headers."""
    content = chunk.get("content") or ""
    lower = content.lower()
    first_line = content.strip().splitlines()[0].strip().lower() if content.strip() else ""
    code_lower = sem_code.lower()
    norm_first = re.sub(r"\s+", "", first_line)

    score = 0
    if chunk.get("chunk_type") == "table":
        score += 100
    if code_lower in re.sub(r"\s+", "", lower):
        score += 80
    if code_lower in norm_first:
        score += 70
    elif any(lbl.lower() in first_line for lbl in labels):
        score += 50

    # Course-list overview table cues
    if re.search(r"course\s+type\s*=", lower) or re.search(r"course\s+code\s*=", lower):
        score += 50
    if "course title" in lower:
        score += 25
    if re.search(r"\bl\s*=", lower) and re.search(r"\bcredits?\s*=", lower):
        score += 40
    if "total, credits" in lower or re.search(r"total\s*,\s*course\s+title", lower):
        score += 30

    # Penalize individual subject syllabus headers (e.g. p=15, idx=44)
    if "*****" in content:
        score -= 90
    if "l-t-p =" in lower or "l-t-p:" in lower:
        score -= 60
    if "course objectives" in lower or "course learning objectives" in lower:
        score -= 80
    if "h. semester-wise credits distribution" in lower:
        score -= 40

    # Prefer early overview pages in BoS PDFs
    page_num = chunk.get("page_number")
    if page_num is not None and page_num <= 40:
        score += max(0, 40 - int(page_num))

    return score


def _retrieve_semester_course_table(sem_code, labels, document_id=None, max_chunks=12):
    """Retrieve the complete semester subjects overview table with contiguous siblings."""
    like_patterns = [f"%{lbl}%" for lbl in labels]
    # Also match E1-S1 / E1 S1 variants via normalized regex
    compact_code = f"%{sem_code.upper()}%"

    try:
        with get_connection() as conn:
            with conn.cursor() as cur:
                conditions = ["content ILIKE %s" for _ in like_patterns]
                conditions.append("REGEXP_REPLACE(UPPER(content), '[\\s-]+', '', 'g') LIKE %s")
                params = like_patterns + [compact_code]
                where_match = "(" + " OR ".join(conditions) + ")"
                if document_id:
                    where_sql = f"document_id = %s AND {where_match}"
                    params = [document_id] + params
                else:
                    where_sql = f"document_name ILIKE '%%BoS%%' AND {where_match}"

                cur.execute(
                    f"""
                    SELECT id, document_id, document_name, chunk_index,
                           page_number, page_numbers, chunk_type,
                           content, metadata
                    FROM document_chunks
                    WHERE {where_sql}
                    ORDER BY page_number, chunk_index;
                    """,
                    tuple(params),
                )
                rows = cur.fetchall()
                cols = [d.name for d in cur.description]
    except Exception:
        return []

    if not rows:
        return []

    candidates = [dict(zip(cols, r)) for r in rows]
    scored = [
        (_score_semester_table_chunk(item, sem_code, labels), item)
        for item in candidates
    ]
    scored.sort(key=lambda pair: (pair[0], -(pair[1].get("page_number") or 9999), -(pair[1].get("chunk_index") or 9999)), reverse=True)
    best_score, anchor = scored[0]
    if best_score < 60:
        return []

    anchor_doc_id = anchor["document_id"]
    anchor_page = anchor.get("page_number")
    anchor_idx = anchor["chunk_index"]
    anchor_heading = (anchor.get("content") or "").strip().splitlines()[0].strip().lower()

    # Expand to all contiguous sibling chunks on the same page / heading in ascending chunk_index order
    try:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT id, document_id, document_name, chunk_index,
                           page_number, page_numbers, chunk_type,
                           content, metadata
                    FROM document_chunks
                    WHERE document_id = %s
                      AND chunk_index BETWEEN %s AND %s
                    ORDER BY chunk_index ASC;
                    """,
                    (anchor_doc_id, max(0, anchor_idx - 4), anchor_idx + 10),
                )
                sib_rows = cur.fetchall()
                sib_cols = [d.name for d in cur.description]
                siblings = [dict(zip(sib_cols, r)) for r in sib_rows]

                # Also fetch the matching Semester-wise Credits Distribution chunk if available
                cur.execute(
                    """
                    SELECT id, document_id, document_name, chunk_index,
                           page_number, page_numbers, chunk_type,
                           content, metadata
                    FROM document_chunks
                    WHERE document_id = %s
                      AND content ILIKE '%%Semester-wise Credits Distribution%%'
                      AND REGEXP_REPLACE(UPPER(content), '[\\s-]+', '', 'g') LIKE %s
                    ORDER BY page_number, chunk_index
                    LIMIT 1;
                    """,
                    (anchor_doc_id, compact_code),
                )
                credit_rows = cur.fetchall()
                credit_chunks = [dict(zip(sib_cols, r)) for r in credit_rows]
    except Exception:
        return [anchor]

    def _is_matching_sibling(item):
        first = (item.get("content") or "").strip().splitlines()[0].strip().lower() if (item.get("content") or "").strip() else ""
        if anchor_heading and first == anchor_heading:
            return True
        # Allow table continuation chunks on the same page only if they do NOT
        # start with a different named heading.
        if (
            anchor_page is not None
            and item.get("page_number") == anchor_page
            and item.get("chunk_type") == "table"
            and not first
        ):
            return True
        return False

    # Keep contiguous run containing anchor
    anchor_pos = next((i for i, item in enumerate(siblings) if item["chunk_index"] == anchor_idx), None)
    if anchor_pos is None:
        selected = [anchor]
    else:
        start = anchor_pos
        while start > 0 and _is_matching_sibling(siblings[start - 1]):
            start -= 1
        end = anchor_pos
        while end + 1 < len(siblings) and _is_matching_sibling(siblings[end + 1]):
            end += 1
        selected = siblings[start:end + 1][:max_chunks]

    for item in selected:
        item["retrieval_methods"] = ["semester_table_match"]

    existing_ids = {item["id"] for item in selected}
    for cc in credit_chunks:
        if cc["id"] not in existing_ids and len(selected) < max_chunks:
            cc["retrieval_methods"] = ["semester_credits_summary"]
            selected.append(cc)

    return selected


def _resolve_document_id_from_query(question):
    """Resolve an active document_id from ingested_documents when the query names one."""
    q_norm_typos = _normalize_query_typos(question)
    q_lower = q_norm_typos.lower()
    q_norm = _normalize_doc_name(q_norm_typos)
    if not q_norm:
        return None

    try:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT document_id, document_name
                    FROM ingested_documents
                    WHERE status = 'active'
                    ORDER BY LENGTH(document_name) DESC;
                    """
                )
                docs = cur.fetchall()
    except Exception:
        return None

    # 1. Exact filename match (e.g. "AIML BoS.pdf", "CIVIL BoS 2026.pdf")
    for doc_id, doc_name in docs:
        if doc_name and doc_name.lower() in q_lower:
            return doc_id

    # 2. Normalized stem match with word boundaries (e.g. "AIML BoS", "academic rules")
    best_match = None
    for doc_id, doc_name in docs:
        stem = _normalize_doc_name(doc_name)
        if len(stem) < 6:
            continue
        if re.search(rf"\b{re.escape(stem)}\b", q_norm):
            if best_match is None or len(stem) > best_match[0]:
                best_match = (len(stem), doc_id, doc_name)

    if best_match:
        return best_match[1]

    # 3. Branch alias -> active BoS PDF (only for curriculum/semester/branch queries)
    return _resolve_branch_bos_doc_id(q_norm_typos, docs)


def _detect_positional_request(question):
    text = (question or "").lower()
    if re.search(r"\b(?:last|final)\s+course\b", text):
        return "last_course"
    if re.search(r"\bfirst\s+course\b", text):
        return "first_course"
    if re.search(r"\b(?:last|final)\s+page\b", text):
        return "last_page"
    if re.search(r"\bfirst\s+page\b", text):
        return "first_page"
    return None


def _is_positional_course_header(content):
    text = (content or "").lower()
    if any(marker in text for marker in ("course code", "course name", "course title")):
        return True
    if "course type" in text and "credits" in text:
        return True
    return False


def _retrieve_positional_chunks(document_id, mode, max_chunks=16):
    """Fetch positional tail/head chunks directly for a named document."""
    try:
        with get_connection() as conn:
            with conn.cursor() as cur:
                if mode == "last_course":
                    cur.execute(
                        """
                        SELECT id, document_id, document_name, chunk_index,
                               page_number, page_numbers, chunk_type,
                               content, metadata
                        FROM document_chunks
                        WHERE document_id = %s
                        ORDER BY chunk_index DESC
                        LIMIT 20;
                        """,
                        (document_id,),
                    )
                    rows = cur.fetchall()
                    cols = [d.name for d in cur.description]
                    tail = [dict(zip(cols, r)) for r in rows]
                    tail.reverse()  # ascending chunk_index order
                    # Find the latest course-header chunk inside the last 20 chunks
                    header_idx = None
                    for i in range(len(tail) - 1, -1, -1):
                        if _is_positional_course_header(tail[i].get("content", "")):
                            header_idx = i
                            break
                    selected = tail[header_idx:][:max_chunks] if header_idx is not None else tail[-8:]
                    method = "positional_last_course"

                elif mode == "first_course":
                    cur.execute(
                        """
                        SELECT id, document_id, document_name, chunk_index,
                               page_number, page_numbers, chunk_type,
                               content, metadata
                        FROM document_chunks
                        WHERE document_id = %s
                        ORDER BY chunk_index ASC
                        LIMIT 20;
                        """,
                        (document_id,),
                    )
                    rows = cur.fetchall()
                    cols = [d.name for d in cur.description]
                    head = [dict(zip(cols, r)) for r in rows]
                    header_idx = next(
                        (i for i, item in enumerate(head) if _is_positional_course_header(item.get("content", ""))),
                        None,
                    )
                    if header_idx is not None:
                        selected = [head[header_idx]]
                        for item in head[header_idx + 1:]:
                            if _is_positional_course_header(item.get("content", "")):
                                break
                            selected.append(item)
                            if len(selected) >= max_chunks:
                                break
                    else:
                        selected = head[:8]
                    method = "positional_first_course"

                elif mode in ("last_page", "first_page"):
                    agg = "MAX" if mode == "last_page" else "MIN"
                    cur.execute(
                        f"SELECT {agg}(page_number) FROM document_chunks WHERE document_id = %s;",
                        (document_id,),
                    )
                    target_page = cur.fetchone()[0]
                    if target_page is None:
                        return []
                    cur.execute(
                        """
                        SELECT id, document_id, document_name, chunk_index,
                               page_number, page_numbers, chunk_type,
                               content, metadata
                        FROM document_chunks
                        WHERE document_id = %s
                          AND (page_number = %s OR %s = ANY(page_numbers))
                        ORDER BY chunk_index ASC
                        LIMIT %s;
                        """,
                        (document_id, target_page, target_page, max_chunks),
                    )
                    rows = cur.fetchall()
                    cols = [d.name for d in cur.description]
                    selected = [dict(zip(cols, r)) for r in rows]
                    method = f"positional_{mode}"
                else:
                    return []
    except Exception:
        return []

    for item in selected:
        item["retrieval_methods"] = [method]
    return selected


def _retrieve_syllabus_across_documents(question, document_id=None):
    code = _course_code(question)
    code_parts = set()
    if code:
        raw_match = COURSE_CODE_RE.search(question or "")
        if raw_match:
            code_parts.update(part.lower() for part in raw_match.group(0).split())
        code_parts.add(code.lower())

    terms = [
        term for term in _extract_search_terms(question)
        if not term.isdigit() and len(term) >= 3 and term.lower() not in code_parts
    ]
    if not terms and not code:
        return None

    metadata_rows = _load_course_metadata_rows(code=code)
    if document_id:
        metadata_rows = [row for row in metadata_rows if row[0] == document_id]
    doc_scores = {}
    for document_id, document_name, chunk_index, content in metadata_rows:
        score = _score_metadata(content, terms, code)
        if score <= 0:
            continue
        current = doc_scores.get(document_id)
        if current is None or score > current["score"]:
            doc_scores[document_id] = {
                "score": score,
                "document_name": document_name,
                "anchor_chunk": chunk_index,
            }

    # Evaluate each matching document, preferring exact course code / title / branch matches.
    candidates = []
    for document_id, info in doc_scores.items():
        chunks = _load_document_chunks(document_id)
        section = _find_syllabus_section(chunks, terms, code)
        if not section:
            continue
        score, units, code_hit, title_hits = _score_syllabus_candidate(
            section, terms, code, info["document_name"], question
        )
        candidates.append((score, document_id, section, info["document_name"], units, code_hit, title_hits))

    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    _, chosen_doc_id, chosen, _, _, _, _ = candidates[0]
    chosen = _deduplicate_chunks_prefer_doc(chosen, preferred_doc_id=chosen_doc_id)
    for row in chosen:
        if "cross_document_syllabus_scan" not in row.get("retrieval_methods", []):
            row["retrieval_methods"] = list(row.get("retrieval_methods", [])) + ["cross_document_syllabus_scan"]
    return chosen


def retrieve_context(question, top_k=16, document_id=None):
    """Hybrid retrieval with typo normalization, doc scoping, semester tables, positional/acronym support, RRF, and reranking.

    Preserves the cross-document ordered syllabus retrieval path unchanged.
    """
    normalized_question = _normalize_query_typos(question)
    effective_doc_id = document_id or _resolve_document_id_from_query(normalized_question)

    # Positional tail/head lookup when a document is explicitly named.
    if effective_doc_id:
        pos_mode = _detect_positional_request(normalized_question)
        if pos_mode:
            positional = _retrieve_positional_chunks(effective_doc_id, pos_mode, max_chunks=top_k)
            if positional:
                return positional

    # Semester subjects/courses/curriculum overview table lookup (general across branches & semesters).
    if _is_semester_course_list_query(normalized_question):
        sem_info = _extract_semester_info(normalized_question)
        if sem_info:
            sem_code, sem_labels = sem_info
            sem_table = _retrieve_semester_course_table(
                sem_code,
                sem_labels,
                document_id=effective_doc_id,
                max_chunks=top_k,
            )
            if sem_table:
                return sem_table

    if _is_full_syllabus_request(normalized_question):
        syllabus = _retrieve_syllabus_across_documents(normalized_question, document_id=effective_doc_id)
        if syllabus:
            return syllabus

    acronym = _extract_acronym_query(normalized_question)
    candidate_k = max(top_k * 4, 64) if acronym else max(top_k * 2, 32)
    model = get_embedding_model()
    query_embedding = model.encode(
        normalized_question,
        normalize_embeddings=True,
    )
    semantic_results = search_similar_chunks(
        query_embedding=query_embedding,
        top_k=candidate_k,
        document_id=effective_doc_id,
    )
    keyword_terms = _extract_keyword_terms(normalized_question)
    if acronym:
        boosted_terms = [acronym, "definition", "definitions", "abbreviation", "course code"]
        existing_lower = {t.lower() for t in boosted_terms}
        for term in keyword_terms:
            if term.lower() not in existing_lower:
                boosted_terms.append(term)
                existing_lower.add(term.lower())
        keyword_terms = boosted_terms[:12]

    keyword_results = search_keyword_chunks(
        keyword_terms,
        limit=candidate_k,
        document_id=effective_doc_id,
    )

    rrf_k = 40
    semantic_weight = 1.2
    keyword_weight = 1.0
    filter_meta_docs = effective_doc_id is None

    merged = {}
    for rank, result in enumerate(semantic_results, start=1):
        if filter_meta_docs and _should_skip_document(question, result.get("document_name")):
            continue
        key = result.get("id") or (result.get("document_id"), result.get("chunk_index"), result.get("content"))
        item = dict(result)
        item["retrieval_methods"] = ["semantic"]
        item["rrf_score"] = semantic_weight / (rrf_k + rank)
        merged[key] = item

    for rank, result in enumerate(keyword_results, start=1):
        if filter_meta_docs and _should_skip_document(question, result.get("document_name")):
            continue
        key = result.get("id") or (result.get("document_id"), result.get("chunk_index"), result.get("content"))
        if key in merged:
            merged[key]["rrf_score"] += keyword_weight / (rrf_k + rank)
            merged[key]["retrieval_methods"].append("keyword")
            merged[key]["keyword_score"] = result.get("keyword_score")
            merged[key]["matched_terms"] = result.get("matched_terms")
        else:
            item = dict(result)
            item["retrieval_methods"] = ["keyword"]
            item["rrf_score"] = keyword_weight / (rrf_k + rank)
            merged[key] = item

    # For acronym/definition queries, explicitly inject verbatim definition chunks
    # so table-heavy occurrences can never crowd them out.
    if acronym:
        def_chunks = _fetch_acronym_definition_chunks(acronym, document_id=effective_doc_id)
        for rank, result in enumerate(def_chunks, start=1):
            if filter_meta_docs and _should_skip_document(question, result.get("document_name")):
                continue
            key = result.get("id") or (result.get("document_id"), result.get("chunk_index"), result.get("content"))
            is_exact_def = _is_acronym_definition_chunk(result.get("content", ""), acronym)
            boost = (0.08 if is_exact_def else 0.03) / (1.0 + 0.1 * (rank - 1))
            if key in merged:
                merged[key]["rrf_score"] += boost
                if "acronym_definition_boost" not in merged[key]["retrieval_methods"]:
                    merged[key]["retrieval_methods"].append("acronym_definition_boost")
            else:
                item = dict(result)
                item["retrieval_methods"] = ["acronym_definition_boost"]
                item["rrf_score"] = boost
                merged[key] = item

    # If filtering meta docs removed everything (e.g. a tiny test DB), fall back.
    if not merged and (semantic_results or keyword_results):
        for rank, result in enumerate(semantic_results, start=1):
            key = result.get("id") or (result.get("document_id"), result.get("chunk_index"), result.get("content"))
            item = dict(result)
            item["retrieval_methods"] = ["semantic"]
            item["rrf_score"] = semantic_weight / (rrf_k + rank)
            merged[key] = item

    candidates = sorted(
        merged.values(),
        key=lambda item: (item["rrf_score"], item.get("similarity") or 0.0),
        reverse=True,
    )
    for item in candidates:
        item["rrf_score"] = round(item["rrf_score"], 6)

    if not candidates:
        return []

    max_final_k = min(top_k, 10)
    pool_limit = max(top_k * 2, 28)
    if acronym:
        # Ensure verbatim definition chunks are prioritized before truncating rerank_pool.
        def_matches = [
            item for item in candidates
            if _is_acronym_definition_chunk(item.get("content", ""), acronym)
        ]
        other_candidates = [
            item for item in candidates
            if not _is_acronym_definition_chunk(item.get("content", ""), acronym)
        ]
        rerank_pool = (def_matches + other_candidates)[:pool_limit]
    else:
        rerank_pool = candidates[:pool_limit]
    reranker = get_reranker_model()

    if reranker is not None:
        pairs = [(question, item.get("content") or "") for item in rerank_pool]
        scores = reranker.predict(pairs)
        for item, score in zip(rerank_pool, scores):
            item["rerank_score"] = round(float(score), 4)
            if "cross_encoder_rerank" not in item["retrieval_methods"]:
                item["retrieval_methods"].append("cross_encoder_rerank")

        rerank_pool.sort(
            key=lambda item: (item["rerank_score"], item.get("rrf_score", 0.0)),
            reverse=True,
        )

        # Keep chunks within a calibrated logit gap of the best match so focused
        # questions drop weakly-related chunks while multi-section questions
        # (e.g. malpractice tables, fee rules) keep all strongly relevant clauses.
        top_score = rerank_pool[0]["rerank_score"]
        max_gap = 4.5
        selected = [
            item for item in rerank_pool
            if item["rerank_score"] >= (top_score - max_gap)
        ][:max_final_k]
        if not selected:
            selected = rerank_pool[:1]
    else:
        # Fallback if the local cross-encoder is unavailable.
        selected = rerank_pool[:min(top_k, 6)]

    # Preserve opening and exception clauses from the exact same policy section
    # as the top match when they were missed or ranked below a middle clause.
    if selected:
        top_item = selected[0]
        existing_keys = {
            item.get("id") or (item.get("document_id"), item.get("chunk_index"), item.get("content"))
            for item in selected
        }
        # Re-use already scored metadata from rerank_pool if a neighbor was there.
        pool_by_id = {item.get("id"): item for item in rerank_pool if item.get("id") is not None}
        neighbors = _expand_same_section_neighbors(top_item, existing_keys, max_neighbors=2)
        if neighbors and len(selected) < max_final_k:
            enriched_neighbors = []
            for nb in neighbors:
                if len(selected) + len(enriched_neighbors) >= max_final_k:
                    break
                cached = pool_by_id.get(nb.get("id"))
                if cached is not None:
                    merged_nb = dict(cached)
                    if "same_section_neighbor" not in merged_nb["retrieval_methods"]:
                        merged_nb["retrieval_methods"] = list(merged_nb["retrieval_methods"]) + ["same_section_neighbor"]
                    enriched_neighbors.append(merged_nb)
                else:
                    enriched_neighbors.append(nb)
            # Keep the top chunk first, then its same-section siblings in source order.
            selected = [selected[0]] + enriched_neighbors + selected[1:]

    return selected[:top_k]
