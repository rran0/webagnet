import gc
import json
import sqlite3
import tempfile
import threading
import unittest
import warnings
from contextlib import closing
from pathlib import Path

from support import load_plugin_module


class SessionStoreTests(unittest.TestCase):
    def setUp(self):
        self.module = load_plugin_module("session_store")
        self.temp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp.name) / "feedback.db"
        self.store = self.module.SessionStore(self.db_path)

    def tearDown(self):
        self.temp.cleanup()

    def test_create_reuse_and_touch_mapping(self):
        created = self.store.save_mapping("hermes-a", "weknora-a", "agent-a", now=10)
        self.assertEqual(created, self.store.get_mapping("hermes-a"))
        self.store.touch_mapping("hermes-a", now=20)
        self.assertEqual(20, self.store.get_mapping("hermes-a").last_active_at)

    def test_mapping_claim_owner_pending_existing_and_stale_takeover(self):
        owner = self.store.claim_mapping("h", "r1", now=10)
        pending = self.store.claim_mapping("h", "r2", now=20)
        takeover = self.store.claim_mapping("h", "r2", now=131)
        self.assertEqual(("owner", "pending", "owner"), (
            owner.state, pending.state, takeover.state
        ))
        mapping = self.store.save_mapping(
            "h", "wk", "agent", now=132, claim_request_id="r2",
            claim_token=takeover.token,
        )
        existing = self.store.claim_mapping("h", "r3", now=133)
        self.assertEqual("existing", existing.state)
        self.assertEqual(mapping, existing.mapping)

    def test_mapping_claim_token_fences_same_request_aba(self):
        old = self.store.claim_mapping("h", "same-request", now=10)
        new = self.store.claim_mapping("h", "same-request", now=131)
        self.assertEqual(("owner", "owner"), (old.state, new.state))
        self.assertNotEqual(old.token, new.token)

        with self.assertRaises(self.module.StaleMappingClaimError):
            self.store.save_mapping(
                "h", "wk-old", "agent", now=132,
                claim_request_id="same-request", claim_token=old.token,
            )
        self.assertFalse(self.store.release_mapping_claim(
            "h", "same-request", old.token
        ))
        pending = self.store.claim_mapping("h", "other", now=132)
        self.assertEqual("pending", pending.state)

        mapping = self.store.save_mapping(
            "h", "wk-new", "agent", now=133,
            claim_request_id="same-request", claim_token=new.token,
        )
        self.assertEqual("wk-new", mapping.weknora_session_id)

    def test_different_hermes_sessions_are_isolated_and_weknora_is_unique(self):
        self.store.save_mapping("hermes-a", "weknora-a", "agent-a")
        self.store.save_mapping("hermes-b", "weknora-b", "agent-a")
        self.assertNotEqual(
            self.store.get_mapping("hermes-a").weknora_session_id,
            self.store.get_mapping("hermes-b").weknora_session_id,
        )
        with self.assertRaises(self.module.MappingConflictError):
            self.store.save_mapping("hermes-c", "weknora-a", "agent-a")

    def test_pending_completed_duplicate_and_cached_result(self):
        first = self.store.begin_request("request-a", "hermes-a")
        duplicate = self.store.begin_request("request-a", "hermes-a")
        self.assertEqual("new", first.state)
        self.assertEqual(1, first.request.attempt)
        self.assertEqual(1, first.attempt)
        self.assertTrue(first.owns_claim)
        self.assertFalse(duplicate.owns_claim)
        self.assertEqual("pending", duplicate.state)
        payload = {"answer": "ok", "sources": [1]}
        self.assertIsNone(first.request.answer_mode)
        self.store.complete_request(
            "request-a", "hermes-a", first.request.attempt, "agent", payload, now=20
        )
        completed = self.store.begin_request("request-a", "hermes-a")
        self.assertEqual("completed", completed.state)
        self.assertEqual(payload, completed.request.final_payload)
        self.assertEqual("agent", completed.request.answer_mode)

    def test_failed_request_retry_semantics(self):
        self.store.begin_request("request-a", "hermes-a")
        self.store.fail_request("request-a", "hermes-a", 1, now=20)
        no_retry = self.store.begin_request(
            "request-a", "hermes-a", retry_failed=False
        )
        retry = self.store.begin_request("request-a", "hermes-a")
        self.assertEqual("failed", no_retry.state)
        self.assertEqual("retry", retry.state)
        self.assertEqual(2, retry.request.attempt)
        self.assertEqual("pending", self.store.get_request("request-a").status)

    def test_request_id_cannot_cross_sessions(self):
        self.store.begin_request("request-a", "hermes-a")
        with self.assertRaises(self.module.RequestConflictError):
            self.store.begin_request("request-a", "hermes-b")

    def test_cross_session_and_stale_attempt_cannot_finalize(self):
        first = self.store.begin_request("request-a", "hermes-a")
        with self.assertRaises(self.module.StaleRequestClaimError):
            self.store.complete_request(
                "request-a", "hermes-b", first.request.attempt,
                "agent", {"answer": "wrong"},
            )
        self.store.fail_request("request-a", "hermes-a", first.request.attempt)
        retry = self.store.begin_request("request-a", "hermes-a")
        for finalize in (
            lambda: self.store.complete_request(
                "request-a", "hermes-a", first.request.attempt,
                "agent", {"answer": "stale"},
            ),
            lambda: self.store.fail_request(
                "request-a", "hermes-a", first.request.attempt
            ),
        ):
            with self.assertRaises(self.module.StaleRequestClaimError):
                finalize()
        current = self.store.get_request("request-a")
        self.assertEqual(("pending", retry.request.attempt), (current.status, current.attempt))

    def test_concurrent_same_request_has_only_one_new(self):
        barrier = threading.Barrier(8)
        states = []
        errors = []

        def worker():
            try:
                barrier.wait()
                states.append(
                    self.store.begin_request("request-a", "hermes-a").state
                )
            except Exception as exc:  # pragma: no cover - diagnostic capture
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual([], errors)
        self.assertEqual(1, states.count("new"))
        self.assertEqual(7, states.count("pending"))

    def test_session_lock_pool_serializes_and_reclaims_entries(self):
        active = 0
        maximum = 0
        state_lock = threading.Lock()

        def worker():
            nonlocal active, maximum
            with self.store.session_guard("shared"):
                with state_lock:
                    active += 1
                    maximum = max(maximum, active)
                threading.Event().wait(0.002)
                with state_lock:
                    active -= 1

        threads = [threading.Thread(target=worker) for _ in range(20)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        for index in range(500):
            with self.store.session_guard(f"unique-{index}"):
                pass
        self.assertEqual(1, maximum)
        self.assertEqual({}, self.store._session_locks)

    def test_transaction_rolls_back_and_can_recover(self):
        original = self.store._row_to_request

        def explode(_row):
            raise RuntimeError("boom")

        self.store._row_to_request = explode
        with self.assertRaises(RuntimeError):
            self.store.begin_request("request-a", "hermes-a")
        self.store._row_to_request = original
        self.assertIsNone(self.store.get_request("request-a"))
        self.assertEqual(
            "new", self.store.begin_request("request-a", "hermes-a").state
        )

    def test_delete_expired_preserves_active_rows(self):
        self.store.save_mapping("old", "wk-old", "agent", now=10)
        self.store.save_mapping("active", "wk-active", "agent", now=100)
        self.store.begin_request("old-request", "old", now=10)
        self.store.begin_request("active-request", "active", now=100)
        deleted = self.store.delete_expired(50)
        self.assertEqual(
            {"requests": 1, "mappings": 1, "mapping_claims": 0}, deleted
        )
        self.assertIsNone(self.store.get_mapping("old"))
        self.assertIsNotNone(self.store.get_mapping("active"))
        self.assertIsNone(self.store.get_request("old-request"))
        self.assertIsNotNone(self.store.get_request("active-request"))

    def test_migrations_are_idempotent_and_include_feedback_tables(self):
        self.store.initialize()
        self.store.initialize()
        with closing(sqlite3.connect(self.db_path)) as connection:
            tables = {
                row[0]
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                )
            }
            mode = connection.execute("PRAGMA journal_mode").fetchone()[0]
        self.assertIn("answers", tables)
        self.assertIn("agent_session_mappings", tables)
        self.assertIn("agent_requests", tables)
        self.assertEqual("wal", mode.lower())

    def test_existing_002_database_upgrades_attempts_without_losing_state(self):
        old_db = Path(self.temp.name) / "old-002.db"
        migrations = Path(self.module.__file__).with_name("migrations")
        with closing(sqlite3.connect(old_db)) as connection:
            connection.executescript(
                (migrations / "001_init.sql").read_text(encoding="utf-8")
            )
            connection.executescript(
                (migrations / "002_agent_sessions.sql").read_text(encoding="utf-8")
            )
            connection.executemany(
                "INSERT INTO agent_requests "
                "(request_id, hermes_session_id, status, answer_mode, final_payload, "
                "created_at, updated_at) VALUES (?, ?, ?, ?, ?, 10, 10)",
                (
                    ("pending", "hermes-p", "pending", None, None),
                    ("completed", "hermes-c", "completed", "agent", '{"ok":true}'),
                    ("failed", "hermes-f", "failed", None, None),
                ),
            )
            connection.commit()

        upgraded = self.module.SessionStore(old_db)
        upgraded.initialize()
        self.assertEqual(1, upgraded.get_request("pending").attempt)
        completed = upgraded.get_request("completed")
        self.assertEqual(("completed", 1, {"ok": True}), (
            completed.status, completed.attempt, completed.final_payload
        ))
        retry = upgraded.begin_request("failed", "hermes-f")
        self.assertEqual(("retry", 2), (retry.state, retry.attempt))
        self.assertEqual(1, upgraded.get_request("completed").attempt)

    def test_bad_and_oversized_payloads_are_rejected(self):
        self.store.begin_request("request-a", "hermes-a")
        with self.assertRaises(self.module.PayloadValidationError):
            self.store.complete_request(
                "request-a", "hermes-a", 1, "agent", {"bad": float("nan")}
            )
        with self.assertRaises(self.module.PayloadValidationError):
            self.store.complete_request(
                "request-a", "hermes-a", 1, "agent", {"bad": object()}
            )
        with self.assertRaises(self.module.PayloadTooLargeError):
            self.store.complete_request(
                "request-a", "hermes-a", 1, "agent",
                {"large": "x" * (1024 * 1024)}
            )

        with closing(sqlite3.connect(self.db_path)) as connection:
            connection.execute(
                "UPDATE agent_requests SET final_payload='not-json', status='completed' "
                "WHERE request_id='request-a'"
            )
            connection.commit()
        with self.assertRaises(self.module.SessionStoreCorruptionError):
            self.store.get_request("request-a")

    def test_oversized_payload_written_outside_store_is_rejected_on_read(self):
        self.store.begin_request("request-a", "hermes-a")
        oversized = json.dumps({"data": "x" * (1024 * 1024)})
        with closing(sqlite3.connect(self.db_path)) as connection:
            connection.execute(
                "UPDATE agent_requests SET final_payload=?, status='completed' "
                "WHERE request_id='request-a'", (oversized,)
            )
            connection.commit()
        with self.assertRaises(self.module.SessionStoreCorruptionError) as caught:
            self.store.get_request("request-a")
        self.assertNotIn("xxxxx", str(caught.exception))

    def test_invalid_ids_and_connection_cleanup(self):
        with self.assertRaises(ValueError):
            self.store.get_mapping("")
        with self.assertRaises(ValueError):
            self.store.begin_request("r" * 257, "h")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ResourceWarning)
            for _ in range(20):
                self.store.get_mapping("missing")
            gc.collect()
        self.assertFalse([w for w in caught if issubclass(w.category, ResourceWarning)])


if __name__ == "__main__":
    unittest.main()
