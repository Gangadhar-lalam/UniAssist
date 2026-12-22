from database.connection import get_connection
from pgvector.psycopg import register_vector
from pgvector import Vector
from psycopg.types.json import Jsonb


def _prepare_record(chunk, document_id, document_name, index):
    embedding = chunk["embedding"]
    if len(embedding) != 384:
        raise ValueError(
            f"Chunk {index} has {len(embedding)} dimensions, expected 384."
        )

    page_number = chunk.get("page_number")
    page_numbers = chunk.get("page_numbers")
    if page_numbers is None and page_number is not None:
        page_numbers = [page_number]

    metadata = {
        key: value
        for key, value in chunk.items()
        if key not in {
            "content", "embedding", "page_number",
            "page_numbers", "chunk_type"
        }
    }

    return (
        document_id,
        document_name,
        index,
        page_number,
        page_numbers,
        chunk.get("chunk_type", "normal_text"),
        chunk["content"],
        Vector(embedding),
        Jsonb(metadata),
    )


def insert_chunks(chunks, document_id, document_name, batch_size=50):
    """Insert/upsert chunks using the existing document_id + chunk_index key."""
    if not chunks:
        print("No chunks to insert.")
        return 0

    inserted_count = 0
    with get_connection() as conn:
        register_vector(conn)
        with conn.cursor() as cur:
            for start in range(0, len(chunks), batch_size):
                batch = chunks[start:start + batch_size]
                records = [
                    _prepare_record(chunk, document_id, document_name, index)
                    for index, chunk in enumerate(batch, start=start)
                ]
                cur.executemany(
                    """
                    INSERT INTO document_chunks (
                        document_id, document_name, chunk_index,
                        page_number, page_numbers, chunk_type,
                        content, embedding, metadata
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (document_id, chunk_index)
                    DO UPDATE SET
                        document_name = EXCLUDED.document_name,
                        page_number = EXCLUDED.page_number,
                        page_numbers = EXCLUDED.page_numbers,
                        chunk_type = EXCLUDED.chunk_type,
                        content = EXCLUDED.content,
                        embedding = EXCLUDED.embedding,
                        metadata = EXCLUDED.metadata;
                    """,
                    records,
                )
                inserted_count += len(records)

    print(f"Successfully stored {inserted_count} chunks.")
    return inserted_count


def document_has_chunks(document_id):
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT EXISTS (SELECT 1 FROM document_chunks WHERE document_id = %s);",
                (document_id,),
            )
            return cur.fetchone()[0]


def get_document_record(document_id):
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

    keys = ("document_id", "document_name", "source_path",
            "file_hash", "version", "status")
    return dict(zip(keys, row))


def find_document_by_hash(file_hash):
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

    keys = ("document_id", "document_name", "source_path",
            "file_hash", "version", "status")
    return dict(zip(keys, row))


def register_existing_document(document_id, document_name, source_path, file_hash):
    """
    One-time baseline registration for documents already present in
    document_chunks. Does not re-embed or modify existing chunks.
    """
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO ingested_documents (
                    document_id, document_name, source_path,
                    file_hash, version, status
                )
                VALUES (%s, %s, %s, %s, 1, 'active')
                ON CONFLICT (document_id) DO NOTHING;
                """,
                (document_id, document_name, source_path, file_hash),
            )


def get_document_text(document_id):
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT content
                FROM document_chunks
                WHERE document_id = %s
                ORDER BY chunk_index;
                """,
                (document_id,),
            )
            return [row[0] for row in cur.fetchall()]


def get_all_document_texts(exclude_document_id=None):
    with get_connection() as conn:
        with conn.cursor() as cur:
            if exclude_document_id:
                cur.execute(
                    """
                    SELECT document_id, document_name, content
                    FROM document_chunks
                    WHERE document_id <> %s
                    ORDER BY document_id, chunk_index;
                    """,
                    (exclude_document_id,),
                )
            else:
                cur.execute(
                    """
                    SELECT document_id, document_name, content
                    FROM document_chunks
                    ORDER BY document_id, chunk_index;
                    """
                )
            rows = cur.fetchall()

    grouped = {}
    for document_id, document_name, content in rows:
        entry = grouped.setdefault(
            document_id, {"document_name": document_name, "chunks": []}
        )
        entry["chunks"].append(content)

    return {
        doc_id: {
            "document_name": value["document_name"],
            "text": "\n".join(value["chunks"]),
        }
        for doc_id, value in grouped.items()
    }


def replace_document_chunks(
    chunks, document_id, document_name, source_path, file_hash, version
):
    """
    Atomically replace all chunks for one document and update its registry
    record. Existing chunks are not deleted unless this function is called
    after the caller has explicitly approved the update.
    """
    if not chunks:
        raise ValueError("Refusing to replace a document with zero chunks.")

    with get_connection() as conn:
        register_vector(conn)
        with conn.cursor() as cur:
            cur.execute(
                "DELETE FROM document_chunks WHERE document_id = %s;",
                (document_id,),
            )

            records = [
                _prepare_record(chunk, document_id, document_name, index)
                for index, chunk in enumerate(chunks)
            ]

            cur.executemany(
                """
                INSERT INTO document_chunks (
                    document_id, document_name, chunk_index,
                    page_number, page_numbers, chunk_type,
                    content, embedding, metadata
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s);
                """,
                records,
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

    return len(chunks)


def delete_document_chunks(document_id):
    """Delete all vector chunks for a document."""
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "DELETE FROM document_chunks WHERE document_id = %s;",
                (document_id,),
            )
            deleted_count = cur.rowcount

    print(f"Deleted {deleted_count} chunks for {document_id}.")
    return deleted_count


def search_similar_chunks(query_embedding, top_k=5, document_id=None):
    """Retrieve relevant chunks using cosine similarity."""
    if len(query_embedding) != 384:
        raise ValueError("Query embedding must have 384 dimensions.")

    with get_connection() as conn:
        register_vector(conn)
        with conn.cursor() as cur:
            if document_id:
                cur.execute(
                    """
                    SELECT id, document_id, document_name, chunk_index,
                           page_number, page_numbers, chunk_type,
                           content, metadata,
                           1 - (embedding <=> %s) AS similarity
                    FROM document_chunks
                    WHERE document_id = %s
                    ORDER BY embedding <=> %s
                    LIMIT %s;
                    """,
                    (Vector(query_embedding), document_id,
                     Vector(query_embedding), top_k),
                )
            else:
                cur.execute(
                    """
                    SELECT id, document_id, document_name, chunk_index,
                           page_number, page_numbers, chunk_type,
                           content, metadata,
                           1 - (embedding <=> %s) AS similarity
                    FROM document_chunks
                    ORDER BY embedding <=> %s
                    LIMIT %s;
                    """,
                    (Vector(query_embedding), Vector(query_embedding), top_k),
                )

            columns = [desc.name for desc in cur.description]
            return [dict(zip(columns, row)) for row in cur.fetchall()]





def search_keyword_chunks(search_terms, limit=15, document_id=None):
    """Find chunks using PostgreSQL full-text search (with IDF weighting) plus exact code matching.

    Falls back gracefully to case-insensitive matching for course codes/numeric tokens.
    """
    import math
    import re

    terms = []
    seen = set()
    for term in search_terms or []:
        cleaned = str(term).strip()
        if not cleaned:
            continue
        has_digit = any(ch.isdigit() for ch in cleaned)
        if not has_digit and len(cleaned) < 3:
            continue
        if has_digit and len(cleaned) < 2:
            continue
        key = cleaned.lower()
        if key not in seen:
            terms.append(cleaned)
            seen.add(key)
    terms = terms[:12]
    if not terms:
        return []

    code_terms = []
    text_terms = []
    for term in terms:
        if any(ch.isdigit() for ch in term) or "%" in term:
            code_terms.append(term)
        else:
            normalized = re.sub(r"[-/]+", " ", term).strip()
            if normalized:
                text_terms.append(normalized)

    if not code_terms and not text_terms:
        return []

    with get_connection() as conn:
        with conn.cursor() as cur:
            # 1. Measure corpus size and per-term document frequency in one pass
            #    so rare topic terms (e.g. "attendance", "malpractice") outweigh
            #    common words (e.g. "examination", "student", "course").
            df_exprs = []
            df_params = []
            for term in text_terms:
                df_exprs.append(
                    "COUNT(*) FILTER (WHERE to_tsvector('english', content) @@ plainto_tsquery('english', %s))"
                )
                df_params.append(term)
            for term in code_terms:
                df_exprs.append(
                    "COUNT(*) FILTER (WHERE content ILIKE %s OR REPLACE(content, ' ', '') ILIKE %s)"
                )
                df_params.extend([f"%{term}%", f"%{term.replace(' ', '')}%"])

            where_doc = "WHERE document_id = %s" if document_id else ""
            doc_params = [document_id] if document_id else []

            cur.execute(
                f"SELECT COUNT(*), {', '.join(df_exprs)} FROM document_chunks {where_doc};",
                tuple(df_params + doc_params),
            )
            stats = cur.fetchone()
            total_docs = stats[0] or 1
            raw_dfs = stats[1:]

            weighted_terms = []
            for idx, term in enumerate(text_terms):
                df = raw_dfs[idx]
                if df > 0:
                    idf = math.log((total_docs + 1.0) / (df + 1.0)) + 1.0
                    weighted_terms.append(("text", term, idf))

            offset = len(text_terms)
            for idx, term in enumerate(code_terms):
                df = raw_dfs[offset + idx]
                if df > 0:
                    # Exact codes/percentages get a modest specificity bonus.
                    idf = math.log((total_docs + 1.0) / (df + 1.0)) + 1.5
                    weighted_terms.append(("code", term, idf))

            if not weighted_terms:
                return []

            # 2. Score matching chunks using IDF-weighted distinct term matches
            #    plus PostgreSQL ts_rank_cd density/proximity score (norm=32).
            match_conditions = []
            cond_params = []
            idf_score_parts = []
            idf_params = []
            matched_count_parts = []
            count_params = []
            rank_parts = []
            rank_params = []

            for kind, term, idf in weighted_terms:
                if kind == "text":
                    cond = "to_tsvector('english', content) @@ plainto_tsquery('english', %s)"
                    match_conditions.append(cond)
                    cond_params.append(term)

                    idf_score_parts.append(f"CASE WHEN {cond} THEN %s ELSE 0.0 END")
                    idf_params.extend([term, idf])

                    matched_count_parts.append(f"CASE WHEN {cond} THEN 1 ELSE 0 END")
                    count_params.append(term)

                    rank_parts.append(
                        "ts_rank_cd(to_tsvector('english', content), plainto_tsquery('english', %s), 32) * %s"
                    )
                    rank_params.extend([term, idf])
                else:
                    pat = f"%{term}%"
                    pat_nospace = f"%{term.replace(' ', '')}%"
                    cond = "(content ILIKE %s OR REPLACE(content, ' ', '') ILIKE %s)"
                    match_conditions.append(cond)
                    cond_params.extend([pat, pat_nospace])

                    idf_score_parts.append(f"CASE WHEN {cond} THEN %s ELSE 0.0 END")
                    idf_params.extend([pat, pat_nospace, idf])

                    matched_count_parts.append(f"CASE WHEN {cond} THEN 1 ELSE 0 END")
                    count_params.extend([pat, pat_nospace])

            # Small tie-breaker boost for matching query terms in document_name
            # ONLY when the chunk content already matched at least one term.
            doc_name_parts = []
            doc_name_params = []
            for kind, term, _idf in weighted_terms:
                doc_name_parts.append("CASE WHEN document_name ILIKE %s THEN 0.25 ELSE 0.0 END")
                doc_name_params.append(f"%{term.replace(' ', '%')}%")

            where_match = "(" + " OR ".join(match_conditions) + ")"
            if document_id:
                where_match = f"document_id = %s AND {where_match}"
                filter_params = [document_id] + cond_params
            else:
                filter_params = cond_params

            idf_expr = " + ".join(idf_score_parts)
            matched_expr = " + ".join(matched_count_parts)
            rank_expr = " + ".join(rank_parts) if rank_parts else "0.0"
            doc_name_expr = " + ".join(doc_name_parts) if doc_name_parts else "0.0"

            query = f"""
                WITH matched AS (
                    SELECT id, document_id, document_name, chunk_index,
                           page_number, page_numbers, chunk_type,
                           content, metadata,
                           ({idf_expr}) AS idf_score,
                           ({matched_expr}) AS matched_terms,
                           ({rank_expr}) AS ts_score,
                           ({doc_name_expr}) AS doc_name_boost
                    FROM document_chunks
                    WHERE {where_match}
                )
                SELECT id, document_id, document_name, chunk_index,
                       page_number, page_numbers, chunk_type,
                       content, metadata,
                       ROUND((idf_score + ts_score + doc_name_boost)::numeric, 4)::double precision AS keyword_score,
                       matched_terms
                FROM matched
                ORDER BY keyword_score DESC, matched_terms DESC, ts_score DESC, id
                LIMIT %s;
            """
            params = tuple(
                idf_params + count_params + rank_params + doc_name_params + filter_params + [limit]
            )
            cur.execute(query, params)
            columns = [desc.name for desc in cur.description]
            return [dict(zip(columns, row)) for row in cur.fetchall()]
