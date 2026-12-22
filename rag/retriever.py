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

UNIT_PATTERN = re.compile(r"\bunit\s*[-–:]?\s*(i{1,3}|iv|v|vi|1|2|3|4|5|6)\b", re.I)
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


def _course_code(question):
    text = (question or "").upper().replace(" ", "")
    match = re.search(r"\b\d{2}[A-Z]{2}\d{4}\b", text)
    return match.group(0) if match else None


def _unit_numbers(content):
    found = set()
    for match in UNIT_PATTERN.finditer(content or ""):
        value = match.group(1).lower()
        found.add(UNIT_TO_NUMBER.get(value, 0))
    found.discard(0)
    return found


def _load_course_metadata_rows():
    """Return likely course metadata/heading chunks from the document library."""
    with get_connection() as conn:
        with conn.cursor() as cur:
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
    if code and code.lower() in text.replace(" ", ""):
        hits += 100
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


def _find_syllabus_section(chunks, terms, code=None):
    """Find a title-matching course anchor and its Unit I-to-VI section."""
    if not chunks:
        return None

    # Unit I may be a standalone chunk or embedded in a combined syllabus chunk.
    unit_i_positions = [i for i, row in enumerate(chunks)
                        if 1 in _unit_numbers(row.get("content", ""))]
    best = None

    for unit_i_pos in unit_i_positions:
        # Course metadata is commonly in the same chunk or a few chunks before Unit I.
        anchor_candidates = range(max(0, unit_i_pos - 10), unit_i_pos + 1)
        for anchor_pos in anchor_candidates:
            anchor_text = chunks[anchor_pos].get("content", "")
            title_hits = sum(1 for term in terms if term.lower() in anchor_text.lower())
            code_hit = bool(code and code.lower() in anchor_text.lower().replace(" ", ""))
            if not title_hits and not code_hit:
                continue

            # Scan forward from this course heading until a Unit VI is found.
            end_pos = None
            units_found = set()
            for pos in range(anchor_pos, min(len(chunks), anchor_pos + 35)):
                units_found.update(_unit_numbers(chunks[pos].get("content", "")))
                if 6 in _unit_numbers(chunks[pos].get("content", "")):
                    end_pos = pos
                    break
            if end_pos is None or 1 not in units_found:
                continue

            section = chunks[anchor_pos:end_pos + 1]
            section_units = set()
            for row in section:
                section_units.update(_unit_numbers(row.get("content", "")))
            # Prefer title/code match, all six units, and a compact section.
            score = (title_hits * 20) + (100 if code_hit else 0) + len(section_units) * 10
            score += 20 if section_units.issuperset({1, 2, 3, 4, 5, 6}) else 0
            score -= max(0, len(section) - 12)
            candidate = (score, section, section_units)
            if best is None or candidate[0] > best[0]:
                best = candidate

    if not best:
        return None

    section = best[1]
    for row in section:
        row["retrieval_methods"] = ["course_title_match", "ordered_syllabus_section"]
    return section


def _retrieve_syllabus_across_documents(question):
    terms = [term for term in _extract_search_terms(question)
             if not term.isdigit() and len(term) >= 3]
    code = _course_code(question)
    if not terms and not code:
        return None

    metadata_rows = _load_course_metadata_rows()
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

    # A title may occur in course metadata that isn't labeled in a uniform way.
    # Evaluate each title-matching document, then choose the best complete section.
    candidates = []
    for document_id, info in doc_scores.items():
        chunks = _load_document_chunks(document_id)
        section = _find_syllabus_section(chunks, terms, code)
        if not section:
            continue
        units = set()
        for row in section:
            units.update(_unit_numbers(row.get("content", "")))
        score = info["score"] + len(units) * 15
        score += 100 if units.issuperset({1, 2, 3, 4, 5, 6}) else 0
        score -= max(0, len(section) - 12)
        candidates.append((score, section, info["document_name"], units))

    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    chosen = candidates[0][1]
    for row in chosen:
        row["retrieval_methods"] = ["course_title_match", "cross_document_syllabus_scan"]
    return chosen


def retrieve_context(question, top_k=16, document_id=None):
    """Hybrid retrieval with weighted RRF, cross-encoder reranking, and section awareness.

    Preserves the cross-document ordered syllabus retrieval path unchanged.
    """
    if _is_full_syllabus_request(question):
        syllabus = _retrieve_syllabus_across_documents(question)
        if syllabus:
            return syllabus

    candidate_k = max(top_k * 2, 32)
    model = get_embedding_model()
    query_embedding = model.encode(
        question,
        normalize_embeddings=True,
    )
    semantic_results = search_similar_chunks(
        query_embedding=query_embedding,
        top_k=candidate_k,
        document_id=document_id,
    )
    keyword_terms = _extract_keyword_terms(question)
    keyword_results = search_keyword_chunks(
        keyword_terms,
        limit=candidate_k,
        document_id=document_id,
    )

    rrf_k = 40
    semantic_weight = 1.2
    keyword_weight = 1.0
    filter_meta_docs = document_id is None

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
    rerank_pool = candidates[: max(top_k * 2, 28)]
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
