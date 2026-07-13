import importlib.util
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

from support import ROOT


def load_clear_script():
    path = ROOT / "scripts" / "clear_agent_cache.py"
    spec = importlib.util.spec_from_file_location("clear_agent_cache_test", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class ClearAgentCacheTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.db_path = Path(self.temp.name) / "feedback.db"
        with sqlite3.connect(self.db_path) as connection:
            connection.executescript(
                """
                CREATE TABLE agent_requests (
                    request_id TEXT PRIMARY KEY,
                    hermes_session_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    answer_mode TEXT,
                    final_payload TEXT,
                    created_at INTEGER NOT NULL,
                    updated_at INTEGER NOT NULL,
                    attempt INTEGER NOT NULL DEFAULT 1
                );
                CREATE TABLE agent_session_mappings (
                    hermes_session_id TEXT PRIMARY KEY,
                    weknora_session_id TEXT NOT NULL UNIQUE,
                    agent_id TEXT NOT NULL,
                    last_active_at INTEGER NOT NULL
                );
                """
            )

    def _request_ids(self):
        with sqlite3.connect(self.db_path) as connection:
            return {
                row[0]
                for row in connection.execute(
                    "SELECT request_id FROM agent_requests ORDER BY request_id"
                )
            }

    def test_clear_payload_cache_deletes_only_terminal_old_rows(self):
        script = load_clear_script()
        with sqlite3.connect(self.db_path) as connection:
            connection.executemany(
                "INSERT INTO agent_requests "
                "(request_id, hermes_session_id, status, answer_mode, final_payload, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                [
                    ("completed-old", "h1", "completed", "agent", "{}", 1, 6000),
                    ("failed-old", "h1", "failed", None, None, 1, 5000),
                    ("completed-new", "h1", "completed", "agent", "{}", 1, 9000),
                    ("pending-old", "h1", "pending", None, None, 1, 5000),
                ],
            )

        dry = script.clear_cache(self.db_path, older_than_hours=1, dry_run=True, now=10000)
        self.assertEqual(2, dry.payload_rows_deleted)
        self.assertEqual(
            {"completed-old", "failed-old", "completed-new", "pending-old"},
            self._request_ids(),
        )

        result = script.clear_cache(self.db_path, older_than_hours=1, now=10000)
        self.assertEqual(2, result.payload_rows_deleted)
        self.assertEqual({"completed-new", "pending-old"}, self._request_ids())

    def test_mapping_clear_is_explicit_and_skips_pending_sessions(self):
        script = load_clear_script()
        with sqlite3.connect(self.db_path) as connection:
            connection.executemany(
                "INSERT INTO agent_session_mappings "
                "(hermes_session_id, weknora_session_id, agent_id, last_active_at) "
                "VALUES (?, ?, ?, ?)",
                [
                    ("inactive", "wk-inactive", "agent", 5000),
                    ("pending-session", "wk-pending", "agent", 5000),
                ],
            )
            connection.execute(
                "INSERT INTO agent_requests "
                "(request_id, hermes_session_id, status, created_at, updated_at) "
                "VALUES ('pending', 'pending-session', 'pending', 1, 5000)"
            )

        result = script.clear_cache(
            self.db_path,
            older_than_hours=1,
            include_mappings=True,
            now=10000,
        )
        self.assertEqual(1, result.mapping_rows_deleted)
        with sqlite3.connect(self.db_path) as connection:
            remaining = {
                row[0]
                for row in connection.execute(
                    "SELECT hermes_session_id FROM agent_session_mappings"
                )
            }
        self.assertEqual({"pending-session"}, remaining)


if __name__ == "__main__":
    unittest.main()
