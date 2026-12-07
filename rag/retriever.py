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

STOP_WORDS = {
    "what", "which", "where", "when", "does", "give", "show", "tell",
    "want", "need", "please", "about", "from", "with", "that", "this",
    "there", "their", "have", "has", "are", "the", "and", "for", "all",
    "unit", "units", "syllabus", "subject", "course", "contact", "hours",
    "provide", "details", "detail", "full", "complete", "me", "of",
    "including", "detailed", "topics", "every", "entire", "semester",
    "explain", "list", "describe", "please", "can", "you", "from",
}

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
    """Hybrid retrieval, with cross-document ordered syllabus retrieval when requested."""
    if _is_full_syllabus_request(question):
        syllabus = _retrieve_syllabus_across_documents(question)
        if syllabus:
            return syllabus

    model = get_embedding_model()
    query_embedding = model.encode(
        question,
        normalize_embeddings=True,
    )
    semantic_results = search_similar_chunks(
        query_embedding=query_embedding,
        top_k=top_k,
        document_id=document_id,
    )
    keyword_results = search_keyword_chunks(
        _extract_search_terms(question),
        limit=max(top_k, 15),
    )

    merged = {}
    for rank, result in enumerate(semantic_results, start=1):
        key = result.get("id") or (result.get("document_id"), result.get("chunk_index"), result.get("content"))
        item = dict(result)
        item["retrieval_methods"] = ["semantic"]
        item["_rrf"] = 1.0 / (60 + rank)
        merged[key] = item

    for rank, result in enumerate(keyword_results, start=1):
        key = result.get("id") or (result.get("document_id"), result.get("chunk_index"), result.get("content"))
        if key in merged:
            merged[key]["_rrf"] += 1.0 / (60 + rank)
            merged[key]["retrieval_methods"].append("keyword")
        else:
            item = dict(result)
            item["retrieval_methods"] = ["keyword"]
            item["_rrf"] = 1.0 / (60 + rank)
            merged[key] = item

    ranked = sorted(merged.values(), key=lambda item: item["_rrf"], reverse=True)
    for item in ranked:
        item.pop("_rrf", None)
    return ranked[:top_k]
