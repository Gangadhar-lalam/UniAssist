-- UniAssist Parent-Child RAG schema.
-- Drops legacy document_chunks and installs parent_sections + child_chunks.


CREATE TABLE IF NOT EXISTS parent_sections (
    parent_id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL,
    document_name TEXT NOT NULL,
    branch TEXT,
    section_type TEXT NOT NULL
        CHECK (section_type IN ('course', 'lab', 'semester_table', 'definition', 'policy', 'toc', 'general')),
    course_code TEXT,
    course_title TEXT,
    semester_code TEXT,
    page_start INTEGER NOT NULL,
    page_end INTEGER NOT NULL,
    title TEXT,
    content TEXT NOT NULL,
    token_count INTEGER NOT NULL,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS child_chunks (
    child_id TEXT PRIMARY KEY,
    parent_id TEXT NOT NULL REFERENCES parent_sections(parent_id) ON DELETE CASCADE,
    document_id TEXT NOT NULL,
    document_name TEXT NOT NULL,
    page_number INTEGER NOT NULL,
    chunk_index INTEGER NOT NULL,
    content TEXT NOT NULL,
    embedding VECTOR(384) NOT NULL,
    search_tsv TSVECTOR,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- B-tree indexes for fast metadata filtering & parent lifting.
CREATE INDEX IF NOT EXISTS idx_parent_sections_lookup
    ON parent_sections (document_id, section_type, course_code, semester_code);

CREATE INDEX IF NOT EXISTS idx_parent_sections_branch
    ON parent_sections (branch);

CREATE INDEX IF NOT EXISTS idx_child_chunks_parent_id
    ON child_chunks (parent_id);

CREATE INDEX IF NOT EXISTS idx_child_chunks_document_id
    ON child_chunks (document_id);

-- Full-text search index (PostgreSQL english tsvector).
CREATE INDEX IF NOT EXISTS idx_child_chunks_search_tsv
    ON child_chunks USING GIN (search_tsv);

-- pgvector cosine similarity index (HNSW works cleanly on empty and populated tables).
CREATE INDEX IF NOT EXISTS idx_child_chunks_embedding
    ON child_chunks USING hnsw (embedding vector_cosine_ops);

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
