-- UniAssist document chunks and document registry.
-- Safe to run against an existing database; existing chunks are preserved.

CREATE TABLE IF NOT EXISTS document_chunks (
    id BIGSERIAL PRIMARY KEY,
    document_id TEXT NOT NULL,
    document_name TEXT NOT NULL,
    chunk_index INTEGER,
    page_number INTEGER,
    page_numbers INTEGER[],
    chunk_type TEXT NOT NULL,
    content TEXT NOT NULL,
    embedding VECTOR(384) NOT NULL,
    metadata JSONB DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
);

-- Migration for databases where document_chunks already exists.
ALTER TABLE document_chunks
    ADD COLUMN IF NOT EXISTS chunk_index INTEGER;

-- Backfill chunk indexes only for legacy rows where the column is NULL.
WITH numbered AS (
    SELECT id,
           ROW_NUMBER() OVER (
               PARTITION BY document_id
               ORDER BY id
           ) - 1 AS new_chunk_index
    FROM document_chunks
    WHERE chunk_index IS NULL
)
UPDATE document_chunks AS target
SET chunk_index = numbered.new_chunk_index
FROM numbered
WHERE target.id = numbered.id;

ALTER TABLE document_chunks
    ALTER COLUMN chunk_index SET NOT NULL;

CREATE UNIQUE INDEX IF NOT EXISTS uq_document_chunks_document_chunk
    ON document_chunks (document_id, chunk_index);

CREATE INDEX IF NOT EXISTS idx_document_chunks_document_id
    ON document_chunks (document_id);

-- Registry for exact file fingerprints and document versions.
CREATE TABLE IF NOT EXISTS ingested_documents (
    document_id TEXT PRIMARY KEY,
    document_name TEXT NOT NULL,
    source_path TEXT,
    file_hash CHAR(64) NOT NULL UNIQUE,
    version INTEGER NOT NULL DEFAULT 1 CHECK (version >= 1),
    status TEXT NOT NULL DEFAULT 'active'
        CHECK (status IN ('active', 'superseded', 'archived')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_ingested_documents_name
    ON ingested_documents (document_name);
