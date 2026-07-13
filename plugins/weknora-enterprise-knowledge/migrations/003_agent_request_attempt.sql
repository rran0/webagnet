ALTER TABLE agent_requests
    ADD COLUMN attempt INTEGER NOT NULL DEFAULT 1 CHECK (attempt > 0);
