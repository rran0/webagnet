import json
import threading
import time
from typing import Any, Dict, Optional

from .compaction import truncate_string


AGENT_TERMINAL_TTL_SECONDS = 600

_evidence_lock = threading.Lock()
_session_evidence: Dict[str, list] = {}
_turn_records: Dict[tuple[str, str], Dict[str, Any]] = {}
_pending_direct_agent_queries: Dict[str, Dict[str, str]] = {}
_terminal_agent_records: Dict[str, Dict[str, Any]] = {}


def number_sources(sources: Any) -> list:
    if not isinstance(sources, list):
        return []
    numbered = []
    for index, source in enumerate(sources, start=1):
        if isinstance(source, dict):
            item = dict(source)
            item.setdefault("citation_id", f"S{index}")
            if not item.get("document_name"):
                item["document_name"] = (
                    item.get("title") or item.get("knowledge_title")
                    or item.get("file_name") or item.get("filename")
                    or item.get("doc_name") or item.get("doc")
                    or item.get("name") or ""
                )
            if not item.get("knowledge_base") and item.get("knowledge_base_name"):
                item["knowledge_base"] = item["knowledge_base_name"]
            if not item.get("knowledge_base") and item.get("kb_name"):
                item["knowledge_base"] = item["kb_name"]
            numbered.append(item)
    return numbered


def clear_turn_runtime_state(session_id: str) -> None:
    with _evidence_lock:
        _terminal_agent_records.pop(session_id, None)


def remember_pending_agent_query(session_id: str, query: str, request_id: str, turn_id: str) -> None:
    with _evidence_lock:
        _pending_direct_agent_queries[session_id] = {
            "query": query,
            "request_id": request_id,
            "turn_id": turn_id,
        }


def consume_pending_agent_query(session_id: str) -> Optional[Dict[str, str]]:
    with _evidence_lock:
        return _pending_direct_agent_queries.pop(session_id, None)


def remember_terminal_agent_record(
    session_id: str, turn_id: str, payload: Dict[str, Any]
) -> None:
    if payload.get("answer_mode") != "agent":
        return
    text = str(payload.get("text") or "").strip()
    if not text:
        return
    with _evidence_lock:
        _terminal_agent_records[session_id] = {
            "turn_id": turn_id,
            "payload": dict(payload),
            "created_at": time.monotonic(),
        }


def terminal_agent_short_circuit(
    session_id: str, turn_id: str
) -> Optional[Dict[str, Any]]:
    with _evidence_lock:
        record = _terminal_agent_records.get(session_id)
        if not isinstance(record, dict):
            return None
        if record.get("turn_id") != turn_id:
            return None
        created_at = record.get("created_at")
        if not isinstance(created_at, (int, float)) or time.monotonic() - created_at > AGENT_TERMINAL_TTL_SECONDS:
            _terminal_agent_records.pop(session_id, None)
            return None
        payload = record.get("payload")
        if not isinstance(payload, dict):
            return None
        answer = str(payload.get("text") or "").strip()
        sources = payload.get("sources", [])
    return {
        "ok": True,
        "answer_mode": "agent_terminal",
        "status": "agent_answer_already_available",
        "message": (
            "A WeKnora Agent answer has already been produced for this turn. "
            "Do not call more knowledge-search tools; write the final answer from that result."
        ),
        "text": truncate_string(answer, 4000),
        "sources": sources if isinstance(sources, list) else [],
        "diagnostics": {"blocked_redundant_atomic_after_agent": True},
    }


def remember(session_id: str, payload: Dict[str, Any], request_id: str = "") -> None:
    with _evidence_lock:
        key = (session_id, request_id)
        for stale_key in [item for item in _turn_records if item[0] == session_id and item != key]:
            _turn_records.pop(stale_key, None)
        current = _turn_records.get(key)
        if (
            isinstance(current, dict)
            and current.get("answer_mode") == "atomic"
            and payload.get("answer_mode") == "atomic"
        ):
            merged = dict(current)
            merged["sources"] = number_sources(
                list(current.get("sources", [])) + list(payload.get("sources", []))
            )[:200]
            _turn_records[key] = merged
        else:
            _turn_records[key] = payload


def consume_record(session_id: str, request_id: str = "") -> Optional[Dict[str, Any]]:
    with _evidence_lock:
        exact = _turn_records.pop((session_id, request_id), None)
        if exact is not None:
            return exact
        if request_id:
            return None
        candidates = [key for key in _turn_records if key[0] == session_id]
        if len(candidates) == 1:
            return _turn_records.pop(candidates[0])
        return None


def remember_atomic(session_id: str, turn_id: str, sources: Any) -> list:
    """Legacy evidence hook compatibility for old Hermes atomic result payloads."""
    safe_sources = [dict(item) for item in sources if isinstance(item, dict)] if isinstance(sources, list) else []
    with _evidence_lock:
        key = (session_id, turn_id)
        for stale_key in [item for item in _turn_records if item[0] == session_id and item != key]:
            _turn_records.pop(stale_key, None)
        current = _turn_records.get(key, {"ok": True, "answer_mode": "atomic", "sources": []})
        merged = list(current.get("sources", []))
        known = {
            json.dumps({k: v for k, v in item.items() if k != "citation_id"}, sort_keys=True, ensure_ascii=False, default=str)
            for item in merged if isinstance(item, dict)
        }
        assigned = []
        for source in safe_sources:
            fingerprint = json.dumps(
                {k: v for k, v in source.items() if k != "citation_id"},
                sort_keys=True,
                ensure_ascii=False,
                default=str,
            )
            if fingerprint in known:
                existing = next(
                    item for item in merged
                    if json.dumps({k: v for k, v in item.items() if k != "citation_id"}, sort_keys=True, ensure_ascii=False, default=str) == fingerprint
                )
                assigned.append(existing)
                continue
            if len(merged) >= 200:
                break
            source["citation_id"] = f"S{len(merged) + 1}"
            merged.append(source)
            assigned.append(source)
            known.add(fingerprint)
        _turn_records[key] = {"ok": True, "answer_mode": "atomic", "sources": merged}
        return assigned
