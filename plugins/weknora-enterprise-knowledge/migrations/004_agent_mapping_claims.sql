CREATE TABLE IF NOT EXISTS agent_mapping_claims (
    hermes_session_id TEXT PRIMARY KEY,
    request_id TEXT NOT NULL,
    created_at INTEGER NOT NULL
);
