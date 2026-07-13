"""Durable, concurrency-safe Hermes to WeKnora session state."""

import json
import secrets
import sqlite3
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, Optional


MAX_ID_LENGTH = 256
MAX_PAYLOAD_BYTES = 1024 * 1024


class SessionStoreError(RuntimeError):
    """Base class for safe storage failures."""


class SessionStoreUnavailableError(SessionStoreError):
    """The database could not be read or locked within the configured timeout."""


class SessionStoreCorruptionError(SessionStoreError):
    """Persisted session data is corrupt or violates its contract."""


class MappingConflictError(SessionStoreError):
    pass


class RequestConflictError(SessionStoreError):
    pass


class InvalidRequestTransitionError(SessionStoreError):
    pass


class StaleRequestClaimError(InvalidRequestTransitionError):
    """The request claim is stale or belongs to another Hermes session."""


class StaleMappingClaimError(SessionStoreError):
    """A mapping creator no longer owns the fenced database claim."""


class PayloadValidationError(ValueError):
    pass


class PayloadTooLargeError(PayloadValidationError):
    pass


@dataclass(frozen=True)
class SessionMapping:
    hermes_session_id: str
    weknora_session_id: str
    agent_id: str
    last_active_at: int


@dataclass(frozen=True)
class RequestRecord:
    request_id: str
    hermes_session_id: str
    status: str
    answer_mode: Optional[str]
    final_payload: Optional[Any]
    attempt: int
    created_at: int
    updated_at: int


@dataclass(frozen=True)
class BeginRequestResult:
    state: str
    request: RequestRecord

    @property
    def attempt(self) -> int:
        """CAS version to pass to finalize calls when this result owns the claim."""
        return self.request.attempt

    @property
    def owns_claim(self) -> bool:
        return self.state in {"new", "retry"}


@dataclass(frozen=True)
class MappingClaimResult:
    state: str
    mapping: Optional[SessionMapping] = None
    token: Optional[str] = None


@dataclass
class _LockEntry:
    lock: threading.RLock
    users: int = 0


class SessionStore:
    def __init__(self, db_path: Path, *, timeout_seconds: float = 5.0):
        self.db_path = Path(db_path)
        self.timeout_seconds = float(timeout_seconds)
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        self._locks_guard = threading.Lock()
        self._session_locks: Dict[str, _LockEntry] = {}
        try:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise SessionStoreUnavailableError("session database is unavailable") from exc
        self.initialize()

    def _open(self) -> sqlite3.Connection:
        connection = sqlite3.connect(
            str(self.db_path), timeout=self.timeout_seconds, isolation_level=None
        )
        try:
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys=ON")
            connection.execute("PRAGMA busy_timeout=%d" % int(self.timeout_seconds * 1000))
            return connection
        except Exception:
            connection.close()
            raise

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        connection = None
        try:
            connection = self._open()
            yield connection
        except sqlite3.DatabaseError as exc:
            message = str(exc).lower()
            error_type = (
                SessionStoreCorruptionError
                if "malformed" in message or "not a database" in message
                else SessionStoreUnavailableError
            )
            raise error_type("session database operation failed") from exc
        finally:
            if connection is not None:
                connection.close()

    def initialize(self) -> None:
        migrations = Path(__file__).with_name("migrations")
        try:
            base_scripts = [
                (migrations / name).read_text(encoding="utf-8")
                for name in ("001_init.sql", "002_agent_sessions.sql")
            ]
            attempt_migration = (
                migrations / "003_agent_request_attempt.sql"
            ).read_text(encoding="utf-8")
            mapping_claims_migration = (
                migrations / "004_agent_mapping_claims.sql"
            ).read_text(encoding="utf-8")
            mapping_token_migration = (
                migrations / "005_agent_mapping_claim_token.sql"
            ).read_text(encoding="utf-8")
        except OSError as exc:
            raise SessionStoreUnavailableError("session migrations are unavailable") from exc
        with self._connection() as connection:
            for script in base_scripts:
                connection.executescript(script)
            connection.execute("BEGIN IMMEDIATE")
            try:
                columns = {
                    row["name"]
                    for row in connection.execute("PRAGMA table_info(agent_requests)")
                }
                if "attempt" not in columns:
                    connection.execute(attempt_migration)
                connection.executescript(mapping_claims_migration)
                claim_columns = {
                    row["name"]
                    for row in connection.execute("PRAGMA table_info(agent_mapping_claims)")
                }
                if "token" not in claim_columns:
                    connection.executescript(mapping_token_migration)
                connection.commit()
            except Exception:
                connection.rollback()
                raise

    @staticmethod
    def _validate_id(value: str, field: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field} must be a non-empty string")
        if len(value) > MAX_ID_LENGTH:
            raise ValueError(f"{field} exceeds {MAX_ID_LENGTH} characters")
        return value

    @staticmethod
    def _timestamp(now: Optional[int]) -> int:
        value = int(time.time() if now is None else now)
        if value < 0:
            raise ValueError("timestamp must be non-negative")
        return value

    @contextmanager
    def session_guard(self, hermes_session_id: str) -> Iterator[None]:
        session_id = self._validate_id(hermes_session_id, "hermes_session_id")
        with self._locks_guard:
            entry = self._session_locks.get(session_id)
            if entry is None:
                entry = _LockEntry(threading.RLock())
                self._session_locks[session_id] = entry
            entry.users += 1
        try:
            with entry.lock:
                yield
        finally:
            with self._locks_guard:
                entry.users -= 1
                if entry.users == 0 and self._session_locks.get(session_id) is entry:
                    del self._session_locks[session_id]

    @staticmethod
    def _row_to_mapping(row: sqlite3.Row) -> SessionMapping:
        return SessionMapping(
            row["hermes_session_id"], row["weknora_session_id"],
            row["agent_id"], row["last_active_at"]
        )

    def get_mapping(self, hermes_session_id: str) -> Optional[SessionMapping]:
        session_id = self._validate_id(hermes_session_id, "hermes_session_id")
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM agent_session_mappings WHERE hermes_session_id=?",
                (session_id,),
            ).fetchone()
        return self._row_to_mapping(row) if row else None

    def save_mapping(
        self, hermes_session_id: str, weknora_session_id: str, agent_id: str,
        *, now: Optional[int] = None, claim_request_id: Optional[str] = None,
        claim_token: Optional[str] = None,
    ) -> SessionMapping:
        session_id = self._validate_id(hermes_session_id, "hermes_session_id")
        weknora_id = self._validate_id(weknora_session_id, "weknora_session_id")
        validated_agent = self._validate_id(agent_id, "agent_id")
        timestamp = self._timestamp(now)
        if (claim_request_id is None) != (claim_token is None):
            raise ValueError("claim_request_id and claim_token must be provided together")
        with self.session_guard(session_id), self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                validated_claim = None
                validated_token = None
                if claim_request_id is not None:
                    validated_claim = self._validate_id(claim_request_id, "request_id")
                    validated_token = self._validate_id(claim_token, "claim_token")
                    owned = connection.execute(
                        "SELECT 1 FROM agent_mapping_claims WHERE hermes_session_id=? "
                        "AND request_id=? AND token=?",
                        (session_id, validated_claim, validated_token),
                    ).fetchone()
                    if owned is None:
                        raise StaleMappingClaimError("mapping claim is stale or not owned")
                elif connection.execute(
                    "SELECT 1 FROM agent_mapping_claims WHERE hermes_session_id=?",
                    (session_id,),
                ).fetchone() is not None:
                    raise StaleMappingClaimError("mapping claim token is required")
                row = connection.execute(
                    "SELECT * FROM agent_session_mappings WHERE hermes_session_id=?",
                    (session_id,),
                ).fetchone()
                if row:
                    if (row["weknora_session_id"], row["agent_id"]) != (
                        weknora_id, validated_agent
                    ):
                        raise MappingConflictError("Hermes session mapping already exists")
                    connection.execute(
                        "UPDATE agent_session_mappings SET last_active_at=? "
                        "WHERE hermes_session_id=?", (timestamp, session_id)
                    )
                else:
                    try:
                        connection.execute(
                            "INSERT INTO agent_session_mappings VALUES (?, ?, ?, ?)",
                            (session_id, weknora_id, validated_agent, timestamp),
                        )
                    except sqlite3.IntegrityError as exc:
                        raise MappingConflictError(
                            "WeKnora session mapping already exists"
                        ) from exc
                row = connection.execute(
                    "SELECT * FROM agent_session_mappings WHERE hermes_session_id=?",
                    (session_id,),
                ).fetchone()
                result = self._row_to_mapping(row)
                if validated_claim is not None:
                    cursor = connection.execute(
                        "DELETE FROM agent_mapping_claims WHERE hermes_session_id=? "
                        "AND request_id=? AND token=?",
                        (session_id, validated_claim, validated_token)
                    )
                    if cursor.rowcount != 1:
                        raise StaleMappingClaimError("mapping claim is stale or not owned")
                connection.commit()
                return result
            except Exception:
                connection.rollback()
                raise

    def claim_mapping(
        self, hermes_session_id: str, request_id: str, *, now: Optional[int] = None,
        stale_after_seconds: int = 120,
    ) -> MappingClaimResult:
        session_id = self._validate_id(hermes_session_id, "hermes_session_id")
        validated_request = self._validate_id(request_id, "request_id")
        timestamp = self._timestamp(now)
        if not isinstance(stale_after_seconds, int) or stale_after_seconds <= 0:
            raise ValueError("stale_after_seconds must be positive")
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                row = connection.execute(
                    "SELECT * FROM agent_session_mappings WHERE hermes_session_id=?",
                    (session_id,),
                ).fetchone()
                if row:
                    result = MappingClaimResult("existing", self._row_to_mapping(row))
                else:
                    claim = connection.execute(
                        "SELECT request_id, created_at, token FROM agent_mapping_claims "
                        "WHERE hermes_session_id=?", (session_id,)
                    ).fetchone()
                    if claim is None:
                        token = secrets.token_hex(16)
                        connection.execute(
                            "INSERT INTO agent_mapping_claims "
                            "(hermes_session_id, request_id, created_at, token) "
                            "VALUES (?, ?, ?, ?)",
                            (session_id, validated_request, timestamp, token),
                        )
                        result = MappingClaimResult("owner", token=token)
                    elif claim["created_at"] <= timestamp - stale_after_seconds:
                        token = secrets.token_hex(16)
                        connection.execute(
                            "UPDATE agent_mapping_claims SET request_id=?, created_at=?, token=? "
                            "WHERE hermes_session_id=?",
                            (validated_request, timestamp, token, session_id),
                        )
                        result = MappingClaimResult("owner", token=token)
                    else:
                        result = MappingClaimResult("pending")
                connection.commit()
                return result
            except Exception:
                connection.rollback()
                raise

    def release_mapping_claim(
        self, hermes_session_id: str, request_id: str, token: str
    ) -> bool:
        session_id = self._validate_id(hermes_session_id, "hermes_session_id")
        validated_request = self._validate_id(request_id, "request_id")
        validated_token = self._validate_id(token, "claim_token")
        with self._connection() as connection:
            cursor = connection.execute(
                "DELETE FROM agent_mapping_claims WHERE hermes_session_id=? "
                "AND request_id=? AND token=?",
                (session_id, validated_request, validated_token),
            )
            return cursor.rowcount == 1

    def touch_mapping(
        self, hermes_session_id: str, *, now: Optional[int] = None
    ) -> bool:
        session_id = self._validate_id(hermes_session_id, "hermes_session_id")
        timestamp = self._timestamp(now)
        with self.session_guard(session_id), self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            cursor = connection.execute(
                "UPDATE agent_session_mappings SET last_active_at=? "
                "WHERE hermes_session_id=?", (timestamp, session_id)
            )
            connection.commit()
            return cursor.rowcount == 1

    @staticmethod
    def _decode_payload(raw: Optional[str]) -> Optional[Any]:
        if raw is None:
            return None
        if not isinstance(raw, str):
            raise SessionStoreCorruptionError("stored request payload is invalid")
        try:
            payload_size = len(raw.encode("utf-8"))
        except UnicodeError as exc:
            raise SessionStoreCorruptionError("stored request payload is invalid") from exc
        if payload_size > MAX_PAYLOAD_BYTES:
            raise SessionStoreCorruptionError("stored request payload exceeds size limit")
        try:
            return json.loads(raw, parse_constant=lambda _value: (_ for _ in ()).throw(
                ValueError("non-finite JSON number")
            ))
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            raise SessionStoreCorruptionError("stored request payload is invalid") from exc

    def _row_to_request(self, row: sqlite3.Row) -> RequestRecord:
        return RequestRecord(
            row["request_id"], row["hermes_session_id"], row["status"],
            row["answer_mode"], self._decode_payload(row["final_payload"]),
            row["attempt"], row["created_at"], row["updated_at"]
        )

    def get_request(self, request_id: str) -> Optional[RequestRecord]:
        validated = self._validate_id(request_id, "request_id")
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM agent_requests WHERE request_id=?", (validated,)
            ).fetchone()
        return self._row_to_request(row) if row else None

    def begin_request(
        self, request_id: str, hermes_session_id: str,
        *, retry_failed: bool = True, now: Optional[int] = None,
    ) -> BeginRequestResult:
        validated_request = self._validate_id(request_id, "request_id")
        session_id = self._validate_id(hermes_session_id, "hermes_session_id")
        timestamp = self._timestamp(now)
        with self.session_guard(session_id), self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                row = connection.execute(
                    "SELECT * FROM agent_requests WHERE request_id=?",
                    (validated_request,),
                ).fetchone()
                if row is None:
                    connection.execute(
                        "INSERT INTO agent_requests "
                        "(request_id, hermes_session_id, status, answer_mode, "
                        "final_payload, attempt, created_at, updated_at) "
                        "VALUES (?, ?, 'pending', NULL, NULL, 1, ?, ?)",
                        (validated_request, session_id, timestamp, timestamp),
                    )
                    state = "new"
                else:
                    if row["hermes_session_id"] != session_id:
                        raise RequestConflictError("request belongs to another session")
                    state = row["status"]
                    if state == "failed" and retry_failed:
                        connection.execute(
                            "UPDATE agent_requests SET status='pending', answer_mode=NULL, "
                            "final_payload=NULL, attempt=attempt+1, updated_at=? "
                            "WHERE request_id=? AND status='failed'",
                            (timestamp, validated_request),
                        )
                        state = "retry"
                row = connection.execute(
                    "SELECT * FROM agent_requests WHERE request_id=?",
                    (validated_request,),
                ).fetchone()
                result = BeginRequestResult(state, self._row_to_request(row))
                connection.commit()
                return result
            except Exception:
                connection.rollback()
                raise

    @staticmethod
    def _encode_payload(payload: Any) -> str:
        try:
            encoded = json.dumps(
                payload, ensure_ascii=False, allow_nan=False,
                separators=(",", ":"), sort_keys=True
            )
        except (TypeError, ValueError) as exc:
            raise PayloadValidationError("final payload must be valid JSON") from exc
        if len(encoded.encode("utf-8")) > MAX_PAYLOAD_BYTES:
            raise PayloadTooLargeError("final payload exceeds size limit")
        return encoded

    def complete_request(
        self, request_id: str, hermes_session_id: str, attempt: int,
        answer_mode: str, final_payload: Any,
        *, now: Optional[int] = None
    ) -> RequestRecord:
        mode = self._validate_id(answer_mode, "answer_mode")
        return self._transition_request(
            request_id, hermes_session_id, attempt, "completed",
            self._encode_payload(final_payload), now,
            answer_mode=mode,
        )

    def fail_request(
        self, request_id: str, hermes_session_id: str, attempt: int,
        *, now: Optional[int] = None
    ) -> RequestRecord:
        return self._transition_request(
            request_id, hermes_session_id, attempt, "failed", None, now
        )

    def _transition_request(
        self, request_id: str, hermes_session_id: str, attempt: int,
        status: str, payload: Optional[str], now: Optional[int],
        *, answer_mode: Optional[str] = None,
    ) -> RequestRecord:
        validated = self._validate_id(request_id, "request_id")
        session_id = self._validate_id(hermes_session_id, "hermes_session_id")
        if not isinstance(attempt, int) or isinstance(attempt, bool) or attempt <= 0:
            raise ValueError("attempt must be a positive integer")
        timestamp = self._timestamp(now)
        with self.session_guard(session_id), self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                cursor = connection.execute(
                    "UPDATE agent_requests SET status=?, answer_mode=?, final_payload=?, "
                    "updated_at=? WHERE request_id=? AND hermes_session_id=? "
                    "AND status='pending' AND attempt=?",
                    (status, answer_mode, payload, timestamp, validated, session_id, attempt)
                )
                if cursor.rowcount != 1:
                    raise StaleRequestClaimError("request claim is stale or not owned")
                row = connection.execute(
                    "SELECT * FROM agent_requests WHERE request_id=?", (validated,)
                ).fetchone()
                result = self._row_to_request(row)
                connection.commit()
                return result
            except Exception:
                connection.rollback()
                raise

    def delete_expired(self, cutoff: int) -> Dict[str, int]:
        timestamp = self._timestamp(cutoff)
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                requests = connection.execute(
                    "DELETE FROM agent_requests WHERE updated_at < ?", (timestamp,)
                ).rowcount
                mappings = connection.execute(
                    "DELETE FROM agent_session_mappings WHERE last_active_at < ?",
                    (timestamp,),
                ).rowcount
                claims = connection.execute(
                    "DELETE FROM agent_mapping_claims WHERE created_at < ?", (timestamp,)
                ).rowcount
                connection.commit()
                return {
                    "requests": max(requests, 0),
                    "mappings": max(mappings, 0),
                    "mapping_claims": max(claims, 0),
                }
            except Exception:
                connection.rollback()
                raise
