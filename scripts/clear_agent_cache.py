#!/usr/bin/env python3
"""Manually clear Hermes WeKnora Agent cache rows from SQLite."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sqlite3
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Optional


DEFAULT_DB_PATH = "/opt/data/feedback/feedback.db"


@dataclass
class ClearResult:
    db_path: str
    payload_rows_deleted: int = 0
    mapping_rows_deleted: int = 0
    remote_sessions_deleted: int = 0
    failures: int = 0
    dry_run: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def _load_agent_client_class():
    package_dir = Path(__file__).resolve().parents[1] / "plugins" / "weknora-enterprise-knowledge"
    package_name = "weknora_enterprise_knowledge"
    if package_name not in sys.modules:
        import types

        package = types.ModuleType(package_name)
        package.__path__ = [str(package_dir)]
        sys.modules[package_name] = package
    module_name = f"{package_name}.agent_client"
    spec = importlib.util.spec_from_file_location(module_name, package_dir / "agent_client.py")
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


def _execute_count(
    connection: sqlite3.Connection,
    statement: str,
    parameters: tuple,
    *,
    dry_run: bool,
) -> int:
    if dry_run:
        count_sql = "SELECT COUNT(*) FROM " + statement.split("FROM ", 1)[1]
        return int(connection.execute(count_sql, parameters).fetchone()[0])
    cursor = connection.execute(statement, parameters)
    return max(cursor.rowcount, 0)


def clear_cache(
    db_path: Path,
    *,
    older_than_hours: float = 0.0,
    include_mappings: bool = False,
    delete_remote_sessions: bool = False,
    dry_run: bool = False,
    now: Optional[int] = None,
) -> ClearResult:
    result = ClearResult(db_path=str(db_path), dry_run=dry_run)
    if not db_path.exists():
        return result
    current = int(time.time() if now is None else now)
    cutoff = current - int(max(0.0, older_than_hours) * 3600)
    remote_delete = (
        remote_session_deleter_from_environment()
        if include_mappings and delete_remote_sessions and not dry_run
        else None
    )
    try:
        with sqlite3.connect(str(db_path), timeout=5) as connection:
            connection.execute("PRAGMA foreign_keys=ON")
            connection.execute("PRAGMA busy_timeout=5000")
            result.payload_rows_deleted = _execute_count(
                connection,
                "DELETE FROM agent_requests "
                "WHERE status IN ('completed','failed') AND updated_at <= ?",
                (cutoff,),
                dry_run=dry_run,
            )
            if include_mappings:
                rows = connection.execute(
                    "SELECT hermes_session_id, weknora_session_id "
                    "FROM agent_session_mappings "
                    "WHERE last_active_at <= ? "
                    "AND NOT EXISTS (SELECT 1 FROM agent_requests "
                    "WHERE agent_requests.hermes_session_id=agent_session_mappings.hermes_session_id "
                    "AND agent_requests.status='pending')",
                    (cutoff,),
                ).fetchall()
                if dry_run:
                    result.mapping_rows_deleted = len(rows)
                else:
                    for hermes_session_id, weknora_session_id in rows:
                        if remote_delete is not None:
                            try:
                                remote_delete(str(weknora_session_id))
                                result.remote_sessions_deleted += 1
                            except Exception:
                                result.failures += 1
                                continue
                        cursor = connection.execute(
                            "DELETE FROM agent_session_mappings WHERE hermes_session_id=?",
                            (hermes_session_id,),
                        )
                        result.mapping_rows_deleted += max(cursor.rowcount, 0)
    except (OSError, sqlite3.Error):
        result.failures += 1
    return result


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Clear Hermes WeKnora Agent SQLite cache rows."
    )
    parser.add_argument(
        "--db",
        default=os.getenv("WEKNORA_AGENT_STATE_DB", DEFAULT_DB_PATH),
        help="Path to feedback.db; defaults to WEKNORA_AGENT_STATE_DB or /opt/data/feedback/feedback.db.",
    )
    parser.add_argument(
        "--older-than-hours",
        type=float,
        default=0.0,
        help="Only clear cache rows older than this many hours. Default clears completed/failed payload cache immediately.",
    )
    parser.add_argument(
        "--include-mappings",
        action="store_true",
        help="Also clear inactive Hermes-WeKnora session mappings. Default keeps mappings.",
    )
    parser.add_argument(
        "--delete-remote-sessions",
        action="store_true",
        help="When clearing mappings, delete remote WeKnora sessions before deleting local mappings.",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    result = clear_cache(
        Path(args.db),
        older_than_hours=args.older_than_hours,
        include_mappings=args.include_mappings,
        delete_remote_sessions=args.delete_remote_sessions,
        dry_run=args.dry_run,
    )
    print(json.dumps(result.to_dict(), ensure_ascii=False, sort_keys=True))
    return 0 if result.failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
