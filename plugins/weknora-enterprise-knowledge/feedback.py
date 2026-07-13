import hashlib
import hmac
import json
import queue
import secrets
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Iterable, Optional


class FeedbackAuthorizationError(PermissionError):
    pass


def hash_employee(employee_id: str, secret: str) -> str:
    return hmac.new(
        secret.encode("utf-8"), employee_id.encode("utf-8"), hashlib.sha256
    ).hexdigest()


def build_feedback_card(answer_id: str, callback_token: str) -> Dict[str, Any]:
    return {
        "schema": "2.0",
        "body": {
            "elements": [{
                "tag": "markdown",
                "content": "这次回答是否有帮助？",
            }],
        },
        "footer": {
            "elements": [
                {"tag": "button", "text": {"tag": "plain_text", "content": "有帮助"},
                 "type": "primary", "behaviors": [{"type": "callback", "value": {
                     "action": "answer_feedback", "answer_id": answer_id,
                     "rating": "helpful", "token": callback_token,
                 }}]},
                {"tag": "button", "text": {"tag": "plain_text", "content": "无帮助"},
                 "behaviors": [{"type": "callback", "value": {
                     "action": "answer_feedback", "answer_id": answer_id,
                     "rating": "unhelpful", "token": callback_token,
                 }}]},
            ],
        },
    }


class FeedbackStore:
    def __init__(self, db_path: Path, identity_secret: str):
        self.db_path = Path(db_path)
        self.identity_secret = identity_secret
        self.callback_secret = secrets.token_bytes(32)
        self.healthy = True
        self.last_error = ""
        self._writes = queue.Queue()
        self._stopped = threading.Event()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()
        self._worker = threading.Thread(target=self._write_loop, daemon=True)
        self._worker.start()

    def _connect(self):
        connection = sqlite3.connect(str(self.db_path), timeout=5)
        connection.execute("PRAGMA foreign_keys=ON")
        connection.execute("PRAGMA busy_timeout=5000")
        return connection

    def _initialize(self):
        migrations = Path(__file__).with_name("migrations")
        initial = migrations / "001_init.sql"
        answer_mode = migrations / "006_feedback_answer_mode.sql"
        with self._connect() as connection:
            connection.executescript(initial.read_text(encoding="utf-8"))
            connection.execute("BEGIN IMMEDIATE")
            try:
                columns = {
                    row[1]
                    for row in connection.execute("PRAGMA table_info(answers)")
                }
                if "answer_mode" not in columns:
                    connection.execute(answer_mode.read_text(encoding="utf-8"))
                connection.commit()
            except Exception:
                connection.rollback()
                raise

    def _write_loop(self):
        while not self._stopped.is_set() or not self._writes.empty():
            try:
                operation, done, result = self._writes.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                result["value"] = operation()
            except Exception as exc:
                self.healthy = False
                self.last_error = type(exc).__name__
                result["error"] = exc
            finally:
                done.set()
                self._writes.task_done()

    def _submit(self, operation, timeout=5):
        if not self.healthy:
            return None
        done = threading.Event()
        result = {}
        self._writes.put((operation, done, result))
        if not done.wait(timeout):
            self.healthy = False
            self.last_error = "write_timeout"
            return None
        if "error" in result:
            return None
        return result.get("value")

    def record_answer(
        self, *, employee_id: str, session_id: str, question: str, answer: str,
        sources: Iterable[Dict[str, Any]], model: str = "", input_tokens: int = 0,
        output_tokens: int = 0, elapsed_ms: int = 0, created_at: Optional[int] = None,
        answer_mode: str = "legacy",
    ) -> Optional[str]:
        if answer_mode not in {"agent", "atomic", "atomic_fallback", "legacy"}:
            raise ValueError("invalid answer mode")
        answer_id = uuid.uuid4().hex
        employee_hash = hash_employee(employee_id, self.identity_secret)
        source_list = list(sources)
        timestamp = int(created_at or time.time())

        def write():
            with self._connect() as connection:
                connection.execute(
                    "INSERT INTO answers "
                    "(answer_id, employee_hash, session_id, question, answer, model, "
                    "input_tokens, output_tokens, elapsed_ms, created_at, answer_mode) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (answer_id, employee_hash, session_id, question, answer, model,
                     input_tokens, output_tokens, elapsed_ms, timestamp, answer_mode),
                )
                for source in source_list:
                    connection.execute(
                        "INSERT INTO answer_sources VALUES (?, ?, ?, ?, ?, ?)",
                        (answer_id, str(source.get("citation_id") or ""),
                         str(source.get("document_id") or ""),
                         str(source.get("document_name") or ""),
                         str(source.get("knowledge_base") or ""),
                         str(source.get("source_url") or "")),
                    )
            return answer_id

        return self._submit(write)

    def callback_token(self, answer_id: str, employee_id: str) -> str:
        payload = f"{answer_id}:{hash_employee(employee_id, self.identity_secret)}"
        return hmac.new(self.callback_secret, payload.encode(), hashlib.sha256).hexdigest()

    def record_feedback(self, *, answer_id: str, employee_id: str, rating: str, token: str) -> bool:
        if rating not in {"helpful", "unhelpful"}:
            raise ValueError("invalid feedback rating")
        employee_hash = hash_employee(employee_id, self.identity_secret)
        expected = self.callback_token(answer_id, employee_id)
        if not hmac.compare_digest(expected, token):
            raise FeedbackAuthorizationError("invalid feedback callback")
        with self._connect() as connection:
            owner = connection.execute(
                "SELECT employee_hash FROM answers WHERE answer_id=?", (answer_id,)
            ).fetchone()
        if not owner or not hmac.compare_digest(owner[0], employee_hash):
            raise FeedbackAuthorizationError("feedback owner mismatch")

        def write():
            with self._connect() as connection:
                connection.execute(
                    "INSERT INTO feedback VALUES (?, ?, ?, ?) "
                    "ON CONFLICT(answer_id) DO UPDATE SET rating=excluded.rating, updated_at=excluded.updated_at",
                    (answer_id, employee_hash, rating, int(time.time())),
                )
            return True

        result = self._submit(write)
        if result is None and isinstance(self.last_error, str):
            return False
        return bool(result)

    def close(self):
        self._stopped.set()
        self._worker.join(timeout=5)
