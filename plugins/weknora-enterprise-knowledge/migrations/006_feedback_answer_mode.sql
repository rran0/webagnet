ALTER TABLE answers
    ADD COLUMN answer_mode TEXT NOT NULL DEFAULT 'legacy'
    CHECK (answer_mode IN ('agent', 'atomic', 'atomic_fallback', 'legacy'));
