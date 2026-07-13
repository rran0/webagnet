import argparse
import os
import shutil
import sqlite3
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Optional


@dataclass
class CleanupResult:
    database_rows_deleted: int = 0
    filesystem_entries_deleted: int = 0
    failures: int = 0
    elapsed_ms: int = 0

    def to_dict(self):
        return asdict(self)


def cleanup_database(db_path: Path, cutoff: int, result: CleanupResult) -> None:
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
                ("DELETE FROM answers WHERE created_at < ?", (cutoff,)),
                ("DELETE FROM approvals WHERE created_at < ?", (cutoff,)),
                ("DELETE FROM diagnostics WHERE created_at < ?", (cutoff,)),
                ("DELETE FROM agent_requests WHERE updated_at < ?", (cutoff,)),
                ("DELETE FROM agent_mapping_claims WHERE created_at < ?", (cutoff,)),
                (
                    "DELETE FROM agent_session_mappings AS mappings "
                    "WHERE mappings.last_active_at < ? "
                    "AND NOT EXISTS (SELECT 1 FROM agent_requests AS requests "
                    "WHERE requests.hermes_session_id=mappings.hermes_session_id "
                    "AND requests.updated_at >= ?) "
                    "AND NOT EXISTS (SELECT 1 FROM agent_mapping_claims AS claims "
                    "WHERE claims.hermes_session_id=mappings.hermes_session_id "
                    "AND claims.created_at >= ?)",
                    (cutoff, cutoff, cutoff),
                ),
            )
            for statement, parameters in statements:
                try:
                    cursor = connection.execute(statement, parameters)
                    result.database_rows_deleted += max(cursor.rowcount, 0)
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
    retention_days: int = 30,
) -> CleanupResult:
    started = time.monotonic()
    result = CleanupResult()
    current = int(now if now is not None else time.time())
    cutoff = current - retention_days * 86400
    cleanup_database(Path(db_path), cutoff, result)
    cleanup_roots(roots, cutoff, result)
    result.elapsed_ms = int((time.monotonic() - started) * 1000)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="/opt/data")
    parser.add_argument("--retention-days", type=int, default=30)
    parser.add_argument("--interval-seconds", type=int, default=86400)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    data = Path(args.data_root)
    while True:
        result = cleanup_once(
            db_path=data / "feedback" / "feedback.db",
            roots=(data / "sessions", data / "attachments", data / "tmp"),
            retention_days=max(1, args.retention_days),
        )
        print(result.to_dict(), flush=True)
        if args.once:
            return 0 if result.failures == 0 else 1
        time.sleep(max(60, args.interval_seconds))


if __name__ == "__main__":
    raise SystemExit(main())
