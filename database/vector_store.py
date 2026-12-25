"""PostgreSQL Parent-Child vector + FTS storage helpers for UniAssist."""

import math
import re

from pgvector import Vector
from pgvector.psycopg import register_vector

from database.connection import get_connection


def _normalize_code(text: str | None) -> str:
    return re.sub(r"\s+", "", text or "").upper()


def _validate_embedding(embedding, label: str = "embedding"):
    if len(embedding) != 384:
        raise ValueError(f"Expected 384-dim {label}, got {len(embedding)}.")


def replace_document_parent_child(
    parents: list[dict],
    children: list[dict],
    document_id: str,
    document_name: str,
    source_path: str,
    file_hash: str,
    version: int,
    batch_size: int = 100,
) -> tuple[int, int]:
    """Atomically replace one document's parent_sections, child_chunks, and registry row."""
    if not parents or not children:
        raise ValueError("Refusing to replace a document with zero parents or children.")

    with get_connection() as conn:
        register_vector(conn)
        with conn.transaction():
            with conn.cursor() as cur:
                # Cascades automatically delete child_chunks linked to this document's parents.
                cur.execute(
                    "DELETE FROM parent_sections WHERE document_id = %s;",
                    (document_id,),
                )
                cur.execute(
                    "DELETE FROM child_chunks WHERE document_id = %s;",
                    (document_id,),
                )

                parent_records = [
                    (
                        p["parent_id"],
                        document_id,
                        document_name,
                        p.get("branch"),
                        p["section_type"],
                        p.get("course_code"),
                        p.get("course_title"),
                        p.get("semester_code"),
                        int(p["page_start"]),
                        int(p["page_end"]),
                        p.get("title"),
                        p["content"],
                        int(p["token_count"]),
                    )
                    for p in parents
                ]
                cur.executemany(
                    """
                    INSERT INTO parent_sections (
                        parent_id, document_id, document_name, branch,
                        section_type, course_code, course_title, semester_code,
                        page_start, page_end, title, content, token_count
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s);
                    """,
                    parent_records,
                )

                for start in range(0, len(children), batch_size):
                    batch = children[start:start + batch_size]
                    child_records = []
                    for c in batch:
                        _validate_embedding(c["embedding"], c["child_id"])
                        child_records.append((
                            c["child_id"],
                            c["parent_id"],
                            document_id,
                            document_name,
                            int(c["page_number"]),
                            int(c["chunk_index"]),
                            c["content"],
                            Vector(c["embedding"]),
                            c["content"],  # fed to to_tsvector('english', %s)
                        ))
                    cur.executemany(
                        """
                        INSERT INTO child_chunks (
                            child_id, parent_id, document_id, document_name,
                            page_number, chunk_index, content, embedding, search_tsv
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, to_tsvector('english', %s));
                        """,
                        child_records,
                    )

                cur.execute(
                    """
                    INSERT INTO ingested_documents (
                        document_id, document_name, source_path,
                        file_hash, version, status, updated_at
                    )
                    VALUES (%s, %s, %s, %s, %s, 'active', CURRENT_TIMESTAMP)
                    ON CONFLICT (document_id)
                    DO UPDATE SET
                        document_name = EXCLUDED.document_name,
                        source_path = EXCLUDED.source_path,
                        file_hash = EXCLUDED.file_hash,
                        version = EXCLUDED.version,
                        status = 'active',
                        updated_at = CURRENT_TIMESTAMP;
                    """,
                    (document_id, document_name, source_path, file_hash, version),
                )

    return len(parents), len(children)


def delete_document(document_id: str) -> int:
    """Delete a document's parent sections (and cascaded child chunks)."""
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM parent_sections WHERE document_id = %s;", (document_id,))
            return cur.rowcount


def document_has_chunks(document_id: str) -> bool:
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT EXISTS (SELECT 1 FROM child_chunks WHERE document_id = %s);",
                (document_id,),
            )
            return bool(cur.fetchone()[0])


def get_document_record(document_id: str):
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT document_id, document_name, source_path,
                       file_hash, version, status
                FROM ingested_documents
                WHERE document_id = %s;
                """,
                (document_id,),
            )
            row = cur.fetchone()
    if row is None:
        return None
    keys = ("document_id", "document_name", "source_path", "file_hash", "version", "status")
    return dict(zip(keys, row))


def find_document_by_hash(file_hash: str):
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT document_id, document_name, source_path,
                       file_hash, version, status
                FROM ingested_documents
                WHERE file_hash = %s;
                """,
                (file_hash,),
            )
            row = cur.fetchone()
    if row is None:
        return None
    keys = ("document_id", "document_name", "source_path", "file_hash", "version", "status")
    return dict(zip(keys, row))


def get_document_text(document_id: str) -> list[str]:
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT content
                FROM parent_sections
                WHERE document_id = %s
                ORDER BY page_start, parent_id;
                """,
                (document_id,),
            )
            return [row[0] for row in cur.fetchall()]


def get_all_document_texts(exclude_document_id: str | None = None) -> dict:
    with get_connection() as conn:
        with conn.cursor() as cur:
            if exclude_document_id:
                cur.execute(
                    """
                    SELECT document_id, document_name, content
                    FROM parent_sections
                    WHERE document_id <> %s
                    ORDER BY document_id, page_start, parent_id;
                    """,
                    (exclude_document_id,),
                )
            else:
                cur.execute(
                    """
                    SELECT document_id, document_name, content
                    FROM parent_sections
                    ORDER BY document_id, page_start, parent_id;
                    """
                )
            rows = cur.fetchall()

    grouped: dict = {}
    for doc_id, doc_name, content in rows:
        entry = grouped.setdefault(doc_id, {"document_name": doc_name, "chunks": []})
        entry["chunks"].append(content)
    return {
        doc_id: {"document_name": v["document_name"], "text": "\n".join(v["chunks"])}
        for doc_id, v in grouped.items()
    }


def search_child_vectors(
    query_embedding,
    top_k: int = 30,
    document_id: str | None = None,
    branch: str | None = None,
) -> list[dict]:
    """Cosine similarity search over child_chunks with optional doc/branch scoping."""
    _validate_embedding(query_embedding, "query embedding")
    where_parts = []
    params: list = [Vector(query_embedding)]
    if document_id:
        where_parts.append("c.document_id = %s")
        params.append(document_id)
    if branch:
        where_parts.append("p.branch = %s")
        params.append(branch)
    where_sql = ("WHERE " + " AND ".join(where_parts)) if where_parts else ""
    params.extend([Vector(query_embedding), top_k])

    with get_connection() as conn:
        register_vector(conn)
        with conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT c.child_id, c.parent_id, c.document_id, c.document_name,
                       c.page_number, c.chunk_index, c.content,
                       p.branch, p.section_type, p.course_code, p.course_title,
                       p.semester_code, p.page_start, p.page_end, p.title,
                       1 - (c.embedding <=> %s) AS similarity
                FROM child_chunks c
                JOIN parent_sections p ON p.parent_id = c.parent_id
                {where_sql}
                ORDER BY c.embedding <=> %s
                LIMIT %s;
                """,
                tuple(params),
            )
            cols = [d.name for d in cur.description]
            return [dict(zip(cols, row)) for row in cur.fetchall()]


def search_child_fts(
    search_terms: list[str],
    limit: int = 30,
    document_id: str | None = None,
    branch: str | None = None,
) -> list[dict]:
    """Hybrid PostgreSQL FTS (search_tsv + IDF weighting) and exact code search on child_chunks."""
    terms, seen = [], set()
    for term in search_terms or []:
        cleaned = str(term).strip()
        if not cleaned:
            continue
        has_digit = any(ch.isdigit() for ch in cleaned)
        if (not has_digit and len(cleaned) < 2) or (has_digit and len(cleaned) < 2):
            continue
        key = cleaned.lower()
        if key not in seen:
            terms.append(cleaned)
            seen.add(key)
    terms = terms[:12]
    if not terms:
        return []

    code_terms, text_terms = [], []
    for term in terms:
        if any(ch.isdigit() for ch in term) or "%" in term:
            code_terms.append(term)
        else:
            norm = re.sub(r"[-/]+", " ", term).strip()
            if norm:
                text_terms.append(norm)
    if not code_terms and not text_terms:
        return []

    scope_parts, scope_params = [], []
    if document_id:
        scope_parts.append("c.document_id = %s")
        scope_params.append(document_id)
    if branch:
        scope_parts.append("p.branch = %s")
        scope_params.append(branch)
    scope_sql = " AND ".join(scope_parts)

    with get_connection() as conn:
        with conn.cursor() as cur:
            df_exprs, df_params = [], []
            for term in text_terms:
                df_exprs.append("COUNT(*) FILTER (WHERE c.search_tsv @@ plainto_tsquery('english', %s))")
                df_params.append(term)
            for term in code_terms:
                compact = _normalize_code(term)
                df_exprs.append(
                    "COUNT(*) FILTER (WHERE c.content ILIKE %s OR REPLACE(UPPER(c.content), ' ', '') LIKE %s)"
                )
                df_params.extend([f"%{term}%", f"%{compact}%"])

            where_df = f"WHERE {scope_sql}" if scope_sql else ""
            cur.execute(
                f"""
                SELECT COUNT(*), {', '.join(df_exprs)}
                FROM child_chunks c
                JOIN parent_sections p ON p.parent_id = c.parent_id
                {where_df};
                """,
                tuple(df_params + scope_params),
            )
            stats = cur.fetchone()
            total_docs = stats[0] or 1
            raw_dfs = stats[1:]

            weighted_terms = []
            for idx, term in enumerate(text_terms):
                if raw_dfs[idx] > 0:
                    idf = math.log((total_docs + 1.0) / (raw_dfs[idx] + 1.0)) + 1.0
                    weighted_terms.append(("text", term, idf))
            offset = len(text_terms)
            for idx, term in enumerate(code_terms):
                if raw_dfs[offset + idx] > 0:
                    idf = math.log((total_docs + 1.0) / (raw_dfs[offset + idx] + 1.0)) + 1.5
                    weighted_terms.append(("code", term, idf))

            if not weighted_terms:
                return []

            match_conds, cond_params = [], []
            idf_parts, idf_params = [], []
            rank_parts, rank_params = [], []
            for kind, term, idf in weighted_terms:
                if kind == "text":
                    cond = "c.search_tsv @@ plainto_tsquery('english', %s)"
                    match_conds.append(cond)
                    cond_params.append(term)
                    idf_parts.append(f"CASE WHEN {cond} THEN %s ELSE 0.0 END")
                    idf_params.extend([term, idf])
                    rank_parts.append("ts_rank_cd(c.search_tsv, plainto_tsquery('english', %s), 32) * %s")
                    rank_params.extend([term, idf])
                else:
                    pat = f"%{term}%"
                    pat_compact = f"%{_normalize_code(term)}%"
                    cond = "(c.content ILIKE %s OR REPLACE(UPPER(c.content), ' ', '') LIKE %s)"
                    match_conds.append(cond)
                    cond_params.extend([pat, pat_compact])
                    idf_parts.append(f"CASE WHEN {cond} THEN %s ELSE 0.0 END")
                    idf_params.extend([pat, pat_compact, idf])

            where_match = "(" + " OR ".join(match_conds) + ")"
            if scope_sql:
                where_match = f"{scope_sql} AND {where_match}"
                filter_params = scope_params + cond_params
            else:
                filter_params = cond_params

            idf_expr = " + ".join(idf_parts)
            rank_expr = " + ".join(rank_parts) if rank_parts else "0.0"

            cur.execute(
                f"""
                WITH matched AS (
                    SELECT c.child_id, c.parent_id, c.document_id, c.document_name,
                           c.page_number, c.chunk_index, c.content,
                           p.branch, p.section_type, p.course_code, p.course_title,
                           p.semester_code, p.page_start, p.page_end, p.title,
                           ({idf_expr}) AS idf_score,
                           ({rank_expr}) AS ts_score
                    FROM child_chunks c
                    JOIN parent_sections p ON p.parent_id = c.parent_id
                    WHERE {where_match}
                )
                SELECT child_id, parent_id, document_id, document_name,
                       page_number, chunk_index, content,
                       branch, section_type, course_code, course_title,
                       semester_code, page_start, page_end, title,
                       ROUND((idf_score + ts_score)::numeric, 4)::double precision AS keyword_score
                FROM matched
                ORDER BY keyword_score DESC, ts_score DESC, child_id
                LIMIT %s;
                """,
                tuple(idf_params + rank_params + filter_params + [limit]),
            )
            cols = [d.name for d in cur.description]
            return [dict(zip(cols, row)) for row in cur.fetchall()]


def fetch_parents_by_ids(parent_ids: list[str]) -> list[dict]:
    """Fetch complete parent_sections preserving the supplied ID order."""
    if not parent_ids:
        return []
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT parent_id, document_id, document_name, branch,
                       section_type, course_code, course_title, semester_code,
                       page_start, page_end, title, content, token_count
                FROM parent_sections
                WHERE parent_id = ANY(%s);
                """,
                (parent_ids,),
            )
            cols = [d.name for d in cur.description]
            by_id = {row[0]: dict(zip(cols, row)) for row in cur.fetchall()}
    return [by_id[pid] for pid in parent_ids if pid in by_id]


def fetch_parents_by_metadata(
    document_id: str | None = None,
    branch: str | None = None,
    section_types: list[str] | None = None,
    course_code: str | None = None,
    semester_code: str | None = None,
    order_desc: bool = False,
    limit: int = 10,
) -> list[dict]:
    """Direct metadata lookup over parent_sections."""
    clauses, params = [], []
    if document_id:
        clauses.append("document_id = %s")
        params.append(document_id)
    if branch:
        clauses.append("branch = %s")
        params.append(branch)
    if section_types:
        clauses.append("section_type = ANY(%s)")
        params.append(section_types)
    if course_code:
        norm = _normalize_code(course_code)
        clauses.append("REGEXP_REPLACE(UPPER(COALESCE(course_code, '')), '\\s+', '', 'g') = %s")
        params.append(norm)
    if semester_code:
        clauses.append("semester_code = %s")
        params.append(semester_code.upper())

    where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    direction = "DESC" if order_desc else "ASC"
    params.append(limit)

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT parent_id, document_id, document_name, branch,
                       section_type, course_code, course_title, semester_code,
                       page_start, page_end, title, content, token_count
                FROM parent_sections
                {where_sql}
                ORDER BY page_end {direction}, page_start {direction}, parent_id {direction}
                LIMIT %s;
                """,
                tuple(params),
            )
            cols = [d.name for d in cur.description]
            return [dict(zip(cols, row)) for row in cur.fetchall()]
