CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    document_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    source_id text NOT NULL,
    title text NOT NULL,
    edition text NOT NULL,
    url text NOT NULL,
    sha256 text NOT NULL,
    local_path text NOT NULL,
    registered_at timestamptz NOT NULL,
    UNIQUE (source_id, sha256)
);

CREATE TABLE IF NOT EXISTS chunks (
    document_id bigint NOT NULL REFERENCES documents(document_id),
    chunk_id text NOT NULL,
    text text NOT NULL,
    section_headings text[] NOT NULL,
    source_pages integer[] NOT NULL,
    missing_page_references boolean NOT NULL,
    batch_file text NOT NULL,
    text_sha256 text NOT NULL,
    token_count integer NOT NULL,
    embedding_model text NOT NULL,
    embedding vector(1536) NOT NULL,
    PRIMARY KEY (document_id, chunk_id)
);
