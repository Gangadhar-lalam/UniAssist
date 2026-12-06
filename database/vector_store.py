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
                    SELECT id, document_id, document_name,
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
                    SELECT id, document_id, document_name,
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





def search_keyword_chunks(search_terms, limit=15):
    """Find chunks containing exact syllabus/course keywords using PostgreSQL ILIKE."""
    terms = []
    for term in search_terms or []:
        term = str(term).strip()
        if len(term) >= 3 and term.lower() not in {t.lower() for t in terms}:
            terms.append(term)
    terms = terms[:12]
    if not terms:
        return []

    conditions = " OR ".join(["content ILIKE %s" for _ in terms] +
                             ["document_name ILIKE %s" for _ in terms])
    score_parts = ["CASE WHEN content ILIKE %s THEN 1 ELSE 0 END" for _ in terms]
    score_parts += ["CASE WHEN document_name ILIKE %s THEN 2 ELSE 0 END" for _ in terms]
    score_expression = " + ".join(score_parts)
    patterns = [f"%{term}%" for term in terms]

    query = f"""
        SELECT id, document_id, document_name,
               page_number, page_numbers, chunk_type,
               content, metadata,
               ({score_expression}) AS keyword_score
        FROM document_chunks
        WHERE {conditions}
        ORDER BY keyword_score DESC, document_name, chunk_index
        LIMIT %s;
    """
    params = tuple(patterns + patterns + patterns + patterns + [limit])
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(query, params)
            columns = [desc.name for desc in cur.description]
            return [dict(zip(columns, row)) for row in cur.fetchall()]
