-- Manual migration only. Existing relationship metadata stays unknown (NULL).
BEGIN;

ALTER TABLE chunks
    ADD COLUMN chunk_order integer,
    ADD COLUMN previous_chunk_id text,
    ADD COLUMN next_chunk_id text,
    ADD COLUMN context_uncertain boolean;

ALTER TABLE chunks
    ADD CONSTRAINT chunks_document_order_key UNIQUE (document_id, chunk_order)
        DEFERRABLE INITIALLY DEFERRED,
    ADD CONSTRAINT chunks_previous_chunk_fk FOREIGN KEY (document_id, previous_chunk_id)
        REFERENCES chunks(document_id, chunk_id) DEFERRABLE INITIALLY DEFERRED,
    ADD CONSTRAINT chunks_next_chunk_fk FOREIGN KEY (document_id, next_chunk_id)
        REFERENCES chunks(document_id, chunk_id) DEFERRABLE INITIALLY DEFERRED;

COMMIT;

-- After verified backfill and checking every row, run separately:
-- ALTER TABLE chunks
--     ALTER COLUMN chunk_order SET NOT NULL,
--     ALTER COLUMN context_uncertain SET NOT NULL;
