PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;
PRAGMA busy_timeout=5000;

CREATE TABLE IF NOT EXISTS agent_session_mappings (
    hermes_session_id TEXT PRIMARY KEY,
    weknora_session_id TEXT NOT NULL UNIQUE,
    agent_id TEXT NOT NULL,
    last_active_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS agent_requests (
    request_id TEXT PRIMARY KEY,
    hermes_session_id TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('pending', 'completed', 'failed')),
    answer_mode TEXT,
    final_payload TEXT,
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_agent_mappings_last_active
    ON agent_session_mappings(last_active_at);
CREATE INDEX IF NOT EXISTS idx_agent_requests_session
    ON agent_requests(hermes_session_id);
CREATE INDEX IF NOT EXISTS idx_agent_requests_updated
    ON agent_requests(updated_at);
