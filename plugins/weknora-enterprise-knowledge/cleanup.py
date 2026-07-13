import argparse
import importlib.util
import os
import shutil
import sqlite3
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterable, Optional


@dataclass
class CleanupResult:
    database_rows_deleted: int = 0
    filesystem_entries_deleted: int = 0
    remote_sessions_deleted: int = 0
    failures: int = 0
    elapsed_ms: int = 0

    def to_dict(self):
        return asdict(self)


def _load_agent_client_class():
    try:
        from .agent_client import WeKnoraAgentClient  # type: ignore
        return WeKnoraAgentClient
    except ImportError:
        package_name = "weknora_enterprise_knowledge"
        package_dir = Path(__file__).resolve().parent
        if package_name not in sys.modules:
            import types
            package = types.ModuleType(package_name)
            package.__path__ = [str(package_dir)]
            sys.modules[package_name] = package
        module_name = f"{package_name}.agent_client"
        spec = importlib.util.spec_from_file_location(
            module_name, package_dir / "agent_client.py"
        )
        if spec is None or spec.loader is None:
            raise ImportError("cannot load WeKnora Agent client")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
        return module.WeKnoraAgentClient


def remote_session_deleter_from_environment() -> Callable[[str], None]:
    client = _load_agent_client_class().from_environment()

    def delete(session_id: str) -> None:
        client.delete_session(session_id, timeout_seconds=5)

    return delete


def _cleanup_expired_mappings(
    connection: sqlite3.Connection,
    cutoff: int,
    result: CleanupResult,
    *,
    delete_remote_session: Optional[Callable[[str], None]] = None,
) -> None:
    rows = connection.execute(
        "SELECT hermes_session_id, weknora_session_id "
        "FROM agent_session_mappings AS mappings "
        "WHERE mappings.last_active_at < ? "
        "AND NOT EXISTS (SELECT 1 FROM agent_requests AS requests "
        "WHERE requests.hermes_session_id=mappings.hermes_session_id "
        "AND requests.updated_at >= ?) "
        "AND NOT EXISTS (SELECT 1 FROM agent_mapping_claims AS claims "
        "WHERE claims.hermes_session_id=mappings.hermes_session_id "
        "AND claims.created_at >= ?)",
        (cutoff, cutoff, cutoff),
    ).fetchall()
    for hermes_session_id, weknora_session_id in rows:
        if delete_remote_session is not None:
            try:
                delete_remote_session(str(weknora_session_id))
                result.remote_sessions_deleted += 1
            except Exception:
                result.failures += 1
                continue
        cursor = connection.execute(
            "DELETE FROM agent_session_mappings WHERE hermes_session_id=?",
            (hermes_session_id,),
        )
        result.database_rows_deleted += max(cursor.rowcount, 0)


def cleanup_database(
    db_path: Path,
    *,
    general_cutoff: int,
    payload_cutoff: int,
    mapping_cutoff: int,
    result: CleanupResult,
    delete_remote_session: Optional[Callable[[str], None]] = None,
) -> None:
    if not db_path.exists():
        return
    try:
        with sqlite3.connect(str(db_path), timeout=5) as connection:
            connection.execute("PRAGMA foreign_keys=ON")
            connection.execute("PRAGMA busy_timeout=5000")
            # Every table after 001 is optional during a rolling upgrade. Delete
            # dependants before mappings and retain a mapping while a recent
            # request or claim can still use it.
            statements = (
                ("DELETE FROM answers WHERE created_at < ?", (general_cutoff,)),
                ("DELETE FROM approvals WHERE created_at < ?", (general_cutoff,)),
                ("DELETE FROM diagnostics WHERE created_at < ?", (general_cutoff,)),
                ("DELETE FROM agent_requests WHERE updated_at < ?", (payload_cutoff,)),
                ("DELETE FROM agent_mapping_claims WHERE created_at < ?", (mapping_cutoff,)),
            )
            for statement, parameters in statements:
                try:
                    cursor = connection.execute(statement, parameters)
                    result.database_rows_deleted += max(cursor.rowcount, 0)
                except sqlite3.OperationalError as exc:
                    if "no such table" not in str(exc).lower():
                        raise
            try:
                _cleanup_expired_mappings(
                    connection,
                    mapping_cutoff,
                    result,
                    delete_remote_session=delete_remote_session,
                )
            except sqlite3.OperationalError as exc:
                if "no such table" not in str(exc).lower():
                    raise
    except (OSError, sqlite3.Error):
        result.failures += 1


def cleanup_roots(roots: Iterable[Path], cutoff: int, result: CleanupResult) -> None:
    for root in roots:
        root = Path(root)
        if not root.exists() or root.is_symlink():
            continue
        try:
            entries = list(os.scandir(root))
        except OSError:
            result.failures += 1
            continue
        for entry in entries:
            try:
                if entry.stat(follow_symlinks=False).st_mtime >= cutoff:
                    continue
                path = Path(entry.path)
                if entry.is_symlink():
                    path.unlink()
                elif entry.is_dir(follow_symlinks=False):
                    shutil.rmtree(path)
                else:
                    path.unlink()
                result.filesystem_entries_deleted += 1
            except OSError:
                result.failures += 1


def cleanup_once(
    *, db_path: Path, roots: Iterable[Path], now: Optional[int] = None,
    retention_days: int = 30, payload_retention_hours: int = 6,
    mapping_retention_days: int = 7,
    run_payload: bool = True, run_mapping: bool = True,
    delete_remote_session: Optional[Callable[[str], None]] = None,
) -> CleanupResult:
    started = time.monotonic()
    result = CleanupResult()
    current = int(now if now is not None else time.time())
    general_cutoff = current - retention_days * 86400
    payload_cutoff = (
        current - payload_retention_hours * 3600 if run_payload else -1
    )
    mapping_cutoff = (
        current - mapping_retention_days * 86400 if run_mapping else -1
    )
    cleanup_database(
        Path(db_path),
        general_cutoff=general_cutoff,
        payload_cutoff=payload_cutoff,
        mapping_cutoff=mapping_cutoff,
        result=result,
        delete_remote_session=delete_remote_session if run_mapping else None,
    )
    cleanup_roots(roots, general_cutoff, result)
    result.elapsed_ms = int((time.monotonic() - started) * 1000)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="/opt/data")
    parser.add_argument("--retention-days", type=int, default=30)
    parser.add_argument("--payload-retention-hours", type=int, default=6)
    parser.add_argument("--payload-interval-seconds", type=int, default=21600)
    parser.add_argument("--mapping-retention-days", type=int, default=7)
    parser.add_argument("--mapping-interval-seconds", type=int, default=86400)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    data = Path(args.data_root)
    delete_remote_session = None
    try:
        delete_remote_session = remote_session_deleter_from_environment()
    except Exception:
        def delete_remote_session(_session_id: str) -> None:
            raise RuntimeError("remote WeKnora session delete is unavailable")
    payload_interval = max(60, args.payload_interval_seconds)
    mapping_interval = max(60, args.mapping_interval_seconds)
    last_payload = -float(payload_interval)
    last_mapping = -float(mapping_interval)
    while True:
        monotonic_now = time.monotonic()
        run_payload = args.once or monotonic_now - last_payload >= payload_interval
        run_mapping = args.once or monotonic_now - last_mapping >= mapping_interval
        result = cleanup_once(
            db_path=data / "feedback" / "feedback.db",
            roots=(data / "sessions", data / "attachments", data / "tmp"),
            retention_days=max(1, args.retention_days),
            payload_retention_hours=max(1, args.payload_retention_hours),
            mapping_retention_days=max(1, args.mapping_retention_days),
            run_payload=run_payload,
            run_mapping=run_mapping,
            delete_remote_session=delete_remote_session,
        )
        print(result.to_dict(), flush=True)
        if run_payload:
            last_payload = monotonic_now
        if run_mapping:
            last_mapping = monotonic_now
        if args.once:
            return 0 if result.failures == 0 else 1
        time.sleep(min(payload_interval, mapping_interval))


if __name__ == "__main__":
    raise SystemExit(main())
