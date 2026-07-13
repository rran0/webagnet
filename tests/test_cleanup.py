import os
import sqlite3
import tempfile
import unittest
from pathlib import Path

from support import load_plugin_module


DAY = 86400


class CleanupTests(unittest.TestCase):
    def setUp(self):
        self.cleanup = load_plugin_module("cleanup")
        self.feedback = load_plugin_module("feedback")
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        store = self.feedback.FeedbackStore(self.root / "feedback.db", "secret")
        self.old_id = store.record_answer(
            employee_id="a", session_id="old", question="q", answer="a", sources=[],
            created_at=100 * DAY,
        )
        self.new_id = store.record_answer(
            employee_id="b", session_id="new", question="q", answer="a", sources=[],
            created_at=140 * DAY,
        )
        store.close()
        self.sessions = self.root / "sessions"
        self.sessions.mkdir()

    def tearDown(self):
        self.temp.cleanup()

    def touch(self, name, timestamp):
        path = self.sessions / name
        path.write_text("data", encoding="utf-8")
        os.utime(path, (timestamp, timestamp))
        return path

    def test_removes_only_data_older_than_30_days(self):
        old_file = self.touch("old", 100 * DAY)
        new_file = self.touch("new", 140 * DAY)
        result = self.cleanup.cleanup_once(
            db_path=self.root / "feedback.db", roots=[self.sessions], now=150 * DAY
        )
        self.assertFalse(old_file.exists())
        self.assertTrue(new_file.exists())
        with sqlite3.connect(self.root / "feedback.db") as connection:
            ids = {row[0] for row in connection.execute("SELECT answer_id FROM answers")}
        self.assertEqual({self.new_id}, ids)
        self.assertEqual(1, result.database_rows_deleted)
        self.assertEqual(1, result.filesystem_entries_deleted)

    def test_symlink_is_unlinked_without_following_target(self):
        outside = self.root / "outside"
        outside.write_text("keep", encoding="utf-8")
        link = self.sessions / "old-link"
        link.symlink_to(outside)
        os.utime(link, (100 * DAY, 100 * DAY), follow_symlinks=False)
        self.cleanup.cleanup_once(
            db_path=self.root / "missing.db", roots=[self.sessions], now=150 * DAY
        )
        self.assertFalse(link.exists())
        self.assertTrue(outside.exists())

    def test_repeated_run_is_idempotent(self):
        self.touch("old", 100 * DAY)
        first = self.cleanup.cleanup_once(
            db_path=self.root / "feedback.db", roots=[self.sessions], now=150 * DAY
        )
        second = self.cleanup.cleanup_once(
            db_path=self.root / "feedback.db", roots=[self.sessions], now=150 * DAY
        )
        self.assertGreater(first.database_rows_deleted + first.filesystem_entries_deleted, 0)
        self.assertEqual(0, second.database_rows_deleted + second.filesystem_entries_deleted)
        self.assertEqual(0, second.failures)

    def test_missing_or_unreadable_root_does_not_stop_other_roots(self):
        old_file = self.touch("old", 100 * DAY)
        result = self.cleanup.cleanup_once(
            db_path=self.root / "feedback.db",
            roots=[self.root / "missing", self.sessions], now=150 * DAY,
        )
        self.assertFalse(old_file.exists())
        self.assertEqual(0, result.failures)

    def test_payload_cleanup_uses_six_hour_window(self):
        migrations = Path(self.feedback.__file__).with_name("migrations")
        with sqlite3.connect(self.root / "feedback.db") as connection:
            for name in ("002_agent_sessions.sql", "003_agent_request_attempt.sql"):
                connection.executescript(
                    (migrations / name).read_text(encoding="utf-8")
                )
            connection.executemany(
                "INSERT INTO agent_requests "
                "(request_id, hermes_session_id, status, created_at, updated_at, attempt) "
                "VALUES (?, ?, 'completed', ?, ?, 1)",
                (("old-request", "h1", 1000, 1000),
                 ("new-request", "h1", 1000, 41000)),
            )
        result = self.cleanup.cleanup_once(
            db_path=self.root / "feedback.db",
            roots=[],
            now=41000,
            run_mapping=False,
        )
        with sqlite3.connect(self.root / "feedback.db") as connection:
            requests = connection.execute(
                "SELECT request_id FROM agent_requests ORDER BY request_id"
            ).fetchall()
        self.assertEqual([("new-request",)], requests)
        self.assertEqual(1, result.database_rows_deleted)

    def test_agent_lifecycle_cleanup_deletes_inactive_mapping_after_remote_delete(self):
        migrations = Path(self.feedback.__file__).with_name("migrations")
        with sqlite3.connect(self.root / "feedback.db") as connection:
            for name in (
                "002_agent_sessions.sql", "003_agent_request_attempt.sql",
                "004_agent_mapping_claims.sql", "005_agent_mapping_claim_token.sql",
            ):
                connection.executescript(
                    (migrations / name).read_text(encoding="utf-8")
                )
            connection.executemany(
                "INSERT INTO agent_session_mappings VALUES (?, ?, 'agent', ?)",
                (("expired", "wk-expired", 10 * DAY),
                 ("active", "wk-active", 119 * DAY)),
            )
            connection.executemany(
                "INSERT INTO agent_requests "
                "(request_id, hermes_session_id, status, created_at, updated_at, attempt) "
                "VALUES (?, ?, 'pending', ?, ?, 1)",
                (("old-request", "expired", 10 * DAY, 10 * DAY),
                 ("active-request", "active", 10 * DAY, 120 * DAY)),
            )
            connection.executemany(
                "INSERT INTO agent_mapping_claims VALUES (?, ?, ?, ?)",
                (("expired", "old-request", 10 * DAY, "old-token"),
                 ("active", "active-request", 120 * DAY, "active-token")),
            )
        deleted = []
        result = self.cleanup.cleanup_once(
            db_path=self.root / "feedback.db",
            roots=[],
            now=120 * DAY,
            delete_remote_session=deleted.append,
        )
        with sqlite3.connect(self.root / "feedback.db") as connection:
            mappings = connection.execute(
                "SELECT hermes_session_id FROM agent_session_mappings"
            ).fetchall()
            requests = connection.execute(
                "SELECT request_id FROM agent_requests"
            ).fetchall()
            claims = connection.execute(
                "SELECT request_id FROM agent_mapping_claims"
            ).fetchall()
        self.assertEqual([("active",)], mappings)
        self.assertEqual([("active-request",)], requests)
        self.assertEqual([("active-request",)], claims)
        self.assertEqual(["wk-expired"], deleted)
        self.assertEqual(1, result.remote_sessions_deleted)
        self.assertEqual(3, result.database_rows_deleted)

    def test_remote_delete_failure_preserves_local_mapping(self):
        migrations = Path(self.feedback.__file__).with_name("migrations")
        with sqlite3.connect(self.root / "feedback.db") as connection:
            for name in (
                "002_agent_sessions.sql", "003_agent_request_attempt.sql",
                "004_agent_mapping_claims.sql", "005_agent_mapping_claim_token.sql",
            ):
                connection.executescript(
                    (migrations / name).read_text(encoding="utf-8")
                )
            connection.execute(
                "INSERT INTO agent_session_mappings VALUES (?, ?, 'agent', ?)",
                ("expired", "wk-expired", 10 * DAY),
            )
        def fail(_session_id):
            raise RuntimeError("delete failed")
        result = self.cleanup.cleanup_once(
            db_path=self.root / "feedback.db",
            roots=[],
            now=120 * DAY,
            delete_remote_session=fail,
        )
        with sqlite3.connect(self.root / "feedback.db") as connection:
            mappings = connection.execute(
                "SELECT hermes_session_id FROM agent_session_mappings"
            ).fetchall()
        self.assertEqual([("expired",)], mappings)
        self.assertEqual(1, result.failures)

    def test_payload_and_mapping_scan_flags_are_independent(self):
        migrations = Path(self.feedback.__file__).with_name("migrations")
        with sqlite3.connect(self.root / "feedback.db") as connection:
            for name in (
                "002_agent_sessions.sql", "003_agent_request_attempt.sql",
                "004_agent_mapping_claims.sql", "005_agent_mapping_claim_token.sql",
            ):
                connection.executescript(
                    (migrations / name).read_text(encoding="utf-8")
                )
            connection.execute(
                "INSERT INTO agent_session_mappings VALUES (?, ?, 'agent', ?)",
                ("expired", "wk-expired", 10 * DAY),
            )
            connection.execute(
                "INSERT INTO agent_requests "
                "(request_id, hermes_session_id, status, created_at, updated_at, attempt) "
                "VALUES (?, ?, 'completed', ?, ?, 1)",
                ("old-request", "expired", 10 * DAY, 10 * DAY),
            )
        self.cleanup.cleanup_once(
            db_path=self.root / "feedback.db",
            roots=[],
            now=120 * DAY,
            run_payload=True,
            run_mapping=False,
        )
        with sqlite3.connect(self.root / "feedback.db") as connection:
            self.assertEqual([], connection.execute(
                "SELECT request_id FROM agent_requests"
            ).fetchall())
            self.assertEqual([("expired",)], connection.execute(
                "SELECT hermes_session_id FROM agent_session_mappings"
            ).fetchall())

    def test_missing_agent_tables_are_tolerated_but_other_sql_errors_fail(self):
        old_db = self.root / "old.db"
        with sqlite3.connect(old_db) as connection:
            connection.execute("CREATE TABLE answers (created_at INTEGER)")
            connection.execute("INSERT INTO answers VALUES (1)")
        tolerated = self.cleanup.cleanup_once(db_path=old_db, roots=[], now=40 * DAY)
        self.assertEqual(0, tolerated.failures)

        broken_db = self.root / "broken.db"
        with sqlite3.connect(broken_db) as connection:
            connection.execute("CREATE TABLE answers (wrong_column INTEGER)")
        failed = self.cleanup.cleanup_once(db_path=broken_db, roots=[], now=40 * DAY)
        self.assertEqual(1, failed.failures)


if __name__ == "__main__":
    unittest.main()
