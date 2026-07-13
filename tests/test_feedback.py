import sqlite3
import tempfile
import threading
import unittest
from pathlib import Path

from support import load_plugin_module


class FeedbackTests(unittest.TestCase):
    def setUp(self):
        self.module = load_plugin_module("feedback")
        self.temp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp.name) / "feedback.db"
        self.store = self.module.FeedbackStore(self.db_path, "test-secret")

    def tearDown(self):
        self.store.close()
        self.temp.cleanup()

    def record(self, employee="employee-a", answer_mode="legacy"):
        return self.store.record_answer(
            employee_id=employee, session_id="session-a", question="Q", answer="A [S1]",
            sources=[{"citation_id": "S1", "document_id": "d1", "document_name": "手册",
                      "knowledge_base": "人力", "source_url": "https://kb/d1"}],
            model="model-a", input_tokens=10, output_tokens=20, elapsed_ms=30,
            answer_mode=answer_mode,
        )

    def test_records_answer_and_sources_in_wal_database(self):
        answer_id = self.record()
        with sqlite3.connect(self.db_path) as connection:
            answer = connection.execute("SELECT model, input_tokens, output_tokens FROM answers").fetchone()
            source = connection.execute("SELECT citation_id, document_name FROM answer_sources").fetchone()
            mode = connection.execute("PRAGMA journal_mode").fetchone()[0]
        self.assertEqual(("model-a", 10, 20), answer)
        self.assertEqual(("S1", "手册"), source)
        self.assertEqual("wal", mode.lower())
        self.assertTrue(answer_id)

    def test_records_explicit_and_default_answer_modes(self):
        self.record(answer_mode="atomic_fallback")
        self.record(employee="employee-b")
        with sqlite3.connect(self.db_path) as connection:
            modes = connection.execute(
                "SELECT answer_mode FROM answers ORDER BY created_at, rowid"
            ).fetchall()
        self.assertEqual([("atomic_fallback",), ("legacy",)], modes)

    def test_existing_001_through_005_database_upgrades_without_data_loss(self):
        self.store.close()
        migrations = Path(self.module.__file__).with_name("migrations")
        with sqlite3.connect(self.db_path) as connection:
            connection.execute("DROP TABLE feedback")
            connection.execute("DROP TABLE answer_sources")
            connection.execute("DROP TABLE answers")
            for name in (
                "001_init.sql", "002_agent_sessions.sql",
                "003_agent_request_attempt.sql", "004_agent_mapping_claims.sql",
                "005_agent_mapping_claim_token.sql",
            ):
                connection.executescript(
                    (migrations / name).read_text(encoding="utf-8")
                )
            connection.execute(
                "INSERT INTO answers "
                "(answer_id, employee_hash, session_id, question, answer, created_at) "
                "VALUES ('old', 'hash', 'session', 'q', 'a', 1)"
            )
        self.store = self.module.FeedbackStore(self.db_path, "test-secret")
        with sqlite3.connect(self.db_path) as connection:
            row = connection.execute(
                "SELECT answer_id, answer_mode FROM answers WHERE answer_id='old'"
            ).fetchone()
        self.assertEqual(("old", "legacy"), row)

    def test_rejects_unknown_answer_mode_without_writing(self):
        with self.assertRaises(ValueError):
            self.record(answer_mode="unknown")

    def test_concurrent_store_initialization_serializes_answer_mode_migration(self):
        self.store.close()
        migrations = Path(self.module.__file__).with_name("migrations")
        with sqlite3.connect(self.db_path) as connection:
            connection.execute("DROP TABLE feedback")
            connection.execute("DROP TABLE answer_sources")
            connection.execute("DROP TABLE answers")
            connection.executescript(
                (migrations / "001_init.sql").read_text(encoding="utf-8")
            )

        barrier = threading.Barrier(2)
        original_connect = self.module.FeedbackStore._connect

        def synchronized_connect(store):
            connection = original_connect(store)
            barrier.wait(timeout=5)
            return connection

        stores = []
        errors = []

        def initialize():
            try:
                stores.append(self.module.FeedbackStore(self.db_path, "secret"))
            except Exception as exc:
                errors.append(exc)

        self.module.FeedbackStore._connect = synchronized_connect
        threads = [threading.Thread(target=initialize) for _ in range(2)]
        try:
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=10)
            self.assertTrue(all(not thread.is_alive() for thread in threads))
            self.assertEqual([], errors)
            self.assertEqual(2, len(stores))
        finally:
            self.module.FeedbackStore._connect = original_connect
            for store in stores:
                store.close()

        self.store = self.module.FeedbackStore(self.db_path, "test-secret")
        with sqlite3.connect(self.db_path) as connection:
            columns = [
                row[1] for row in connection.execute("PRAGMA table_info(answers)")
            ]
        self.assertEqual(1, columns.count("answer_mode"))

    def test_feedback_insert_and_repeat_click_overwrite(self):
        answer_id = self.record()
        token = self.store.callback_token(answer_id, "employee-a")
        self.assertTrue(self.store.record_feedback(answer_id=answer_id, employee_id="employee-a", rating="helpful", token=token))
        self.assertTrue(self.store.record_feedback(answer_id=answer_id, employee_id="employee-a", rating="unhelpful", token=token))
        with sqlite3.connect(self.db_path) as connection:
            rows = connection.execute("SELECT rating FROM feedback").fetchall()
        self.assertEqual([("unhelpful",)], rows)

    def test_cross_employee_callback_is_rejected(self):
        answer_id = self.record()
        forged = self.store.callback_token(answer_id, "employee-b")
        with self.assertRaises(self.module.FeedbackAuthorizationError):
            self.store.record_feedback(answer_id=answer_id, employee_id="employee-b", rating="helpful", token=forged)

    def test_card_has_two_bound_feedback_actions(self):
        card = self.module.build_feedback_card("answer-1", "token-1")
        buttons = card["footer"]["elements"]
        self.assertEqual({"helpful", "unhelpful"}, {button["behaviors"][0]["value"]["rating"] for button in buttons})
        self.assertTrue(all(button["behaviors"][0]["value"]["answer_id"] == "answer-1" for button in buttons))


if __name__ == "__main__":
    unittest.main()
