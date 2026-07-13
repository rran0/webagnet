#!/usr/bin/env python3
"""Compare direct WeKnora Agent answers with Hermes orchestration safely."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from support import load_plugin_module  # noqa: E402


MAX_CASES = 1000
MAX_INPUT_BYTES = 10 * 1024 * 1024
MAX_OUTPUT_ROWS = MAX_CASES * 2


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare direct Agent and Hermes paths without emitting questions or answers."
    )
    parser.add_argument("input", type=Path, help="NDJSON containing case_id and question")
    parser.add_argument("output", type=Path, help="NDJSON summary output")
    parser.add_argument("--limit", type=int, default=None, help="process at most N cases")
    parser.add_argument("--dry-run", action="store_true", help="validate input without network calls")
    args = parser.parse_args(argv)
    if args.limit is not None and not 1 <= args.limit <= MAX_CASES:
        parser.error(f"--limit must be between 1 and {MAX_CASES}")
    if args.input.resolve() == args.output.resolve():
        parser.error("input and output must differ")
    return args


def read_cases(path: Path, limit: int | None) -> list[tuple[str, str]]:
    cases = []
    seen_case_ids = set()
    effective_limit = MAX_CASES if limit is None else min(limit, MAX_CASES)
    try:
        stream = path.open("rb")
    except OSError as exc:
        raise ValueError("input could not be opened") from exc
    with stream:
        line_number = 0
        total_bytes = 0
        while True:
            remaining = MAX_INPUT_BYTES - total_bytes
            raw_line = stream.readline(remaining + 1)
            if not raw_line:
                break
            line_number += 1
            total_bytes += len(raw_line)
            if total_bytes > MAX_INPUT_BYTES:
                raise ValueError("input exceeds maximum size")
            try:
                line = raw_line.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise ValueError(f"invalid UTF-8 at line {line_number}") from exc
            if not line.strip():
                continue
            if limit is None and len(cases) >= effective_limit:
                raise ValueError("input exceeds maximum case count")
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid NDJSON at line {line_number}") from exc
            case_id = item.get("case_id") if isinstance(item, dict) else None
            question = item.get("question") if isinstance(item, dict) else None
            if not isinstance(case_id, str) or not case_id.strip():
                raise ValueError(f"invalid case_id at line {line_number}")
            if not isinstance(question, str) or not question.strip():
                raise ValueError(f"invalid question at line {line_number}")
            if len(case_id) > 200 or len(question.encode("utf-8")) > 65536:
                raise ValueError(f"oversized input at line {line_number}")
            case_id = case_id.strip()
            if case_id in seen_case_ids:
                raise ValueError(f"duplicate case_id at line {line_number}")
            seen_case_ids.add(case_id)
            cases.append((case_id, question.strip()))
            if limit is not None and len(cases) >= effective_limit:
                break
    if not cases:
        raise ValueError("input contains no cases")
    return cases


def _unique_strings(values: Iterable[Any]) -> list[str]:
    return sorted({value for value in values if isinstance(value, str) and value.strip()})


def summarize(case_id: str, mode: str, result: Any, elapsed: float) -> dict[str, Any]:
    text = getattr(result, "text", "")
    sources = getattr(result, "sources", [])
    events = getattr(result, "tool_events", [])
    answer_mode = mode
    if isinstance(result, dict):
        text = result.get("text", "")
        sources = result.get("sources", [])
        events = result.get("tool_events", [])
        answer_mode = str(result.get("answer_mode") or mode)
    tool_names = []
    for event in events if isinstance(events, list) else []:
        if not isinstance(event, dict):
            continue
        data = event.get("data", {})
        tool_names.extend((event.get("tool_name"), event.get("name")))
        if isinstance(data, dict):
            tool_names.extend((data.get("tool_name"), data.get("name")))
    document_names = []
    for source in sources if isinstance(sources, list) else []:
        if isinstance(source, dict):
            document_names.extend((
                source.get("document_name"), source.get("knowledge_title"),
                source.get("title"), source.get("name"),
            ))
    safe_text = text if isinstance(text, str) else ""
    return {
        "case_id": case_id,
        "mode": answer_mode,
        "tool_names": _unique_strings(tool_names),
        "cited_document_names": _unique_strings(document_names),
        "latency_ms": max(0, round(elapsed * 1000)),
        "answer_sha256": hashlib.sha256(safe_text.encode("utf-8")).hexdigest(),
        "review_status": "",
    }


def write_atomic(path: Path, rows: list[dict[str, Any]]) -> None:
    if len(rows) > MAX_OUTPUT_ROWS:
        raise ValueError("output exceeds maximum row count")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, path)
    except BaseException:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise


def run(args: argparse.Namespace) -> int:
    cases = read_cases(args.input, args.limit)
    if args.dry_run:
        rows = [
            summarize(case_id, mode, {}, 0)
            for case_id, _question in cases
            for mode in ("direct_dry_run", "hermes_dry_run")
        ]
        write_atomic(args.output, rows)
        return 0

    required = ("WEKNORA_BASE_URL", "WEKNORA_API_KEY", "WEKNORA_AGENT_ID")
    if not all(os.getenv(name, "").strip() for name in required):
        raise ValueError("required WeKnora environment is incomplete")
    agent_m = load_plugin_module("agent_client")
    atomic_m = load_plugin_module("atomic_client")
    store_m = load_plugin_module("session_store")
    orch_m = load_plugin_module("orchestrator")
    agent = agent_m.WeKnoraAgentClient.from_environment()
    atomic = atomic_m.WeKnoraAtomicClient.from_environment()
    direct_session = ""
    rows = []
    with tempfile.TemporaryDirectory() as temp:
        store = store_m.SessionStore(Path(temp) / "comparison.db")
        orchestrator = orch_m.KnowledgeOrchestrator(store, agent, atomic)
        hermes_session = "comparison-" + os.urandom(12).hex()
        try:
            direct_session = agent.create_session()
            for index, (case_id, question) in enumerate(cases):
                started = time.monotonic()
                direct = agent.ask(direct_session, question, f"direct-{index}")
                rows.append(summarize(case_id, "direct_agent", direct, time.monotonic() - started))
                if len(rows) > MAX_OUTPUT_ROWS:
                    raise ValueError("output exceeds maximum row count")
                started = time.monotonic()
                hermes = orchestrator.ask(hermes_session, f"hermes-{index}", question)
                rows.append(summarize(case_id, "hermes", hermes, time.monotonic() - started))
                if len(rows) > MAX_OUTPUT_ROWS:
                    raise ValueError("output exceeds maximum row count")
        finally:
            hermes_created = ""
            try:
                mapping = store.get_mapping(hermes_session)
                hermes_created = mapping.weknora_session_id if mapping else ""
            except Exception:
                pass
            for session_id in _unique_strings((direct_session, hermes_created)):
                try:
                    agent.delete_session(session_id)
                except Exception:
                    pass
    write_atomic(args.output, rows)
    return 0


def main(argv: list[str] | None = None) -> int:
    try:
        return run(parse_args(argv))
    except (ValueError, OSError):
        print("comparison failed: invalid input, configuration, or service response", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
