import asyncio
import hashlib
import json
import math
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

from .agent_client import WeKnoraAgentClient
from .atomic_client import WeKnoraAtomicClient
from .citations import enforce_evidence, format_source_list, is_enterprise_answer
from .client import WeKnoraClient, WeKnoraClientError
from .progress import run_with_budget
from .policy import enforce_tool_policy
from .rewriter import CitationRewriter
from .schemas import SEARCH_COMPANY_KNOWLEDGE_SCHEMA
from .orchestrator import KnowledgeOrchestrator
from .session_store import SessionStore
from .tool_schemas import ASK_WEKNORA_AGENT_SCHEMA, ATOMIC_TOOL_SCHEMAS


REQUIRED_ENVIRONMENT = (
    "WEKNORA_BASE_URL",
    "WEKNORA_API_KEY",
    "WEKNORA_KNOWLEDGE_BASE_IDS",
)
_evidence_lock = threading.Lock()
_session_evidence: Dict[str, list] = {}
_runtime_lock = threading.Lock()
_runtime: Optional[KnowledgeOrchestrator] = None
_turn_records: Dict[tuple[str, str], Dict[str, Any]] = {}
_pending_direct_agent_queries: Dict[str, Dict[str, str]] = {}
_terminal_agent_records: Dict[str, Dict[str, Any]] = {}
_atomic_turn_counts: Dict[tuple[str, str], int] = {}
_WIKI_LINK_RE = re.compile(r"\[\[([^|\]]+)\|([^\]]+)\]\]|\[\[([^\]]+)\]\]")
_KB_TAG_RE = re.compile(r"<kb\b([^>]*)/?>", re.IGNORECASE)
_KB_ATTR_RE = re.compile(r'([A-Za-z_][A-Za-z0-9_-]*)="([^"]*)"')
_EXPLICIT_KNOWLEDGE_PREFIX_RE = re.compile(
    r"^\s*(?:(?:[@#]知识检索)\s*[:：]?\s+|知识检索\s*[:：]\s*)(.+?)\s*$",
    re.IGNORECASE | re.DOTALL,
)
_EXPLICIT_GENERAL_PREFIX_RE = re.compile(
    r"^\s*(?:(?:[@#]任务)\s*[:：]?\s+|任务\s*[:：]\s*)(.+?)\s*$",
    re.IGNORECASE | re.DOTALL,
)

HYBRID_ENVIRONMENT = REQUIRED_ENVIRONMENT + ("WEKNORA_AGENT_ID",)
AGENT_FIRST_ATOMIC_TOOLS = {
    "weknora_knowledge_search",
    "weknora_grep_chunks",
    "search_company_knowledge",
}
ATOMIC_RESULT_MAX_STRING = 1500
ATOMIC_RESULT_MAX_LIST_ITEMS = 5
AGENT_TERMINAL_TTL_SECONDS = 600
DIRECT_ENTERPRISE_TERMS = (
    "规定", "制度", "流程", "办法", "细则", "要求", "标准", "政策",
    "人力", "员工", "入职", "请假", "考勤", "绩效", "考核", "晋升",
    "专业序列", "管理序列", "高级评聘", "评聘", "聘任", "续聘",
    "任职", "职数", "资格", "薪酬", "福利", "报销", "审批", "业务",
    "产品", "知识库", "文档", "手册", "怎么", "如何", "什么",
    "policy", "process", "hr", "employee", "assessment", "promotion",
)


def check_available() -> bool:
    return all(os.getenv(name, "").strip() for name in REQUIRED_ENVIRONMENT)


def check_hybrid_available() -> bool:
    return all(os.getenv(name, "").strip() for name in HYBRID_ENVIRONMENT)


def check_agent_route_available() -> bool:
    return route_enabled() and check_hybrid_available()


def route_enabled() -> bool:
    return os.getenv("WEKNORA_AGENT_ROUTE_ENABLED", "false").strip().lower() in {
        "1", "true", "yes", "on",
    }


def _parse_agent_timeout(value: str) -> float:
    try:
        timeout = float(value)
    except (TypeError, ValueError) as exc:
        raise RuntimeError("invalid Agent timeout configuration") from exc
    if not math.isfinite(timeout) or not 30 <= timeout <= 300:
        raise RuntimeError("invalid Agent timeout configuration")
    return timeout


def _get_runtime() -> KnowledgeOrchestrator:
    global _runtime
    with _runtime_lock:
        if _runtime is None:
            budget_seconds = _parse_agent_timeout(os.getenv(
                "WEKNORA_AGENT_TIMEOUT_SECONDS", "60"
            ))
            db_path = Path(os.getenv(
                "WEKNORA_AGENT_STATE_DB", "/opt/data/feedback/feedback.db"
            ))
            agent_client = WeKnoraAgentClient.from_environment(timeout=budget_seconds)
            atomic_client = WeKnoraAtomicClient.from_environment()
            _runtime = KnowledgeOrchestrator(
                SessionStore(db_path), agent_client, atomic_client,
                budget_seconds=budget_seconds,
            )
        return _runtime


def _context_ids(kwargs: Dict[str, Any]) -> tuple[str, str]:
    session_id = str(kwargs.get("session_id") or "").strip()
    raw_request_id = str(
        kwargs.get("request_id") or kwargs.get("task_id")
        or kwargs.get("message_id") or kwargs.get("event_id")
        or kwargs.get("tool_call_id") or ""
    ).strip()
    if not session_id or not raw_request_id:
        raise ValueError("Hermes session_id and user task context are required")
    request_id = hashlib.sha256(
        f"{session_id}\0{raw_request_id}".encode("utf-8")
    ).hexdigest()[:32]
    return session_id, request_id


def _turn_key(kwargs: Dict[str, Any], request_id: str) -> str:
    user_task = str(kwargs.get("user_task") or "").strip()
    if not user_task:
        return request_id
    return hashlib.sha256(user_task.encode("utf-8")).hexdigest()[:32]


def _looks_like_direct_enterprise_question(text: str) -> bool:
    normalized = (text or "").strip().lower()
    if not normalized:
        return False
    if "force_atomic" in normalized or "原子工具" in normalized:
        return False
    return any(term.lower() in normalized for term in DIRECT_ENTERPRISE_TERMS)


def _parse_explicit_intent(text: str) -> tuple[str, str]:
    """Return an explicit Feishu intent prefix and the stripped user query.

    Supported examples:
    - @知识检索 高级评聘流程
    - 知识检索：高级评聘流程
    - #知识检索 高级评聘流程
    - @任务 帮我写一份模板
    """
    value = (text or "").strip()
    if not value:
        return "", ""
    match = _EXPLICIT_KNOWLEDGE_PREFIX_RE.match(value)
    if match:
        return "knowledge", match.group(1).strip()
    match = _EXPLICIT_GENERAL_PREFIX_RE.match(value)
    if match:
        return "general", match.group(1).strip()
    return "", value


def _message_to_text(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, dict):
        for key in ("content", "text", "message", "user_message", "query"):
            text = _message_to_text(value.get(key))
            if text:
                return text
        return ""
    if isinstance(value, list):
        parts = [_message_to_text(item) for item in value]
        return "\n".join(part for part in parts if part).strip()
    return ""


def _direct_question_from_kwargs(kwargs: Dict[str, Any]) -> str:
    for key in ("user_task", "user_message", "message", "query", "prompt"):
        text = _message_to_text(kwargs.get(key))
        if text:
            return text
    return ""


def _explicit_intent_from_context(
    params: Optional[Dict[str, Any]] = None, kwargs: Optional[Dict[str, Any]] = None
) -> tuple[str, str]:
    params = params or {}
    kwargs = kwargs or {}
    candidates = [
        _direct_question_from_kwargs(kwargs),
        _message_to_text(params.get("query")),
    ]
    queries = params.get("queries")
    if isinstance(queries, list):
        candidates.append(" ".join(str(item).strip() for item in queries if str(item).strip()))
    for candidate in candidates:
        intent, query = _parse_explicit_intent(candidate)
        if intent:
            return intent, query
    return "", ""


def _atomic_turn_limit() -> int:
    raw = os.getenv("WEKNORA_ATOMIC_MAX_CALLS_PER_TURN", "3").strip()
    try:
        value = int(raw)
    except ValueError:
        return 3
    return min(max(value, 1), 20)


def _agent_route_context_available(kwargs: Dict[str, Any]) -> bool:
    if not check_agent_route_available() or kwargs.get("force_atomic") is True:
        return False
    try:
        _context_ids(kwargs)
    except ValueError:
        return False
    return True


def _query_from_direct_context(params: Dict[str, Any], kwargs: Dict[str, Any]) -> str:
    intent, query = _explicit_intent_from_context(params, kwargs)
    if intent and query:
        return query
    direct = _direct_question_from_kwargs(kwargs)
    if direct:
        return _parse_explicit_intent(direct)[1]
    query = str(params.get("query") or "").strip()
    if query:
        return _parse_explicit_intent(query)[1]
    queries = params.get("queries")
    if isinstance(queries, list):
        joined = " ".join(str(item).strip() for item in queries if str(item).strip())
        if joined.strip():
            return joined.strip()
    return ""


def _should_force_agent_route(
    params: Dict[str, Any], *, tool_name: str, kwargs: Dict[str, Any]
) -> bool:
    if tool_name not in AGENT_FIRST_ATOMIC_TOOLS:
        return False
    if not _agent_route_context_available(kwargs):
        return False
    explicit_intent, query = _explicit_intent_from_context(params, kwargs)
    if explicit_intent == "general":
        return False
    if explicit_intent == "knowledge":
        return bool(query)
    return _looks_like_direct_enterprise_question(
        _query_from_direct_context(params, kwargs)
    )


def _request_id_from_raw(session_id: str, raw_request_id: str) -> str:
    return hashlib.sha256(
        f"{session_id}\0{raw_request_id}".encode("utf-8")
    ).hexdigest()[:32]


def remember_direct_agent_query(
    *,
    session_id: str = "",
    task_id: str = "",
    turn_id: str = "",
    user_message: Any = None,
    **_kwargs: Any,
) -> None:
    """Remember direct enterprise questions before Hermes calls the LLM.

    Hermes currently lets plugins inject pre-LLM context but not short-circuit
    the turn. We therefore record the question here and, if the model later
    returns without any knowledge-tool evidence, `enforce_output_citations`
    can replace the unsupported draft with a WeKnora Agent answer.
    """
    if not check_agent_route_available() or not session_id:
        return None
    _clear_turn_runtime_state(session_id)
    query = _message_to_text(user_message)
    if not query:
        query = _direct_question_from_kwargs(_kwargs)
    explicit_intent, explicit_query = _parse_explicit_intent(query)
    if explicit_intent == "general":
        return None
    if explicit_intent == "knowledge":
        query = explicit_query
    if not query or (
        explicit_intent != "knowledge"
        and not _looks_like_direct_enterprise_question(query)
    ):
        return None
    raw_request_id = str(task_id or turn_id or query).strip()
    if not raw_request_id:
        return None
    with _evidence_lock:
        _pending_direct_agent_queries[session_id] = {
            "query": query.strip(),
            "request_id": _request_id_from_raw(session_id, raw_request_id),
            "turn_id": hashlib.sha256(query.strip().encode("utf-8")).hexdigest()[:32],
        }
    return None


def _clear_turn_runtime_state(session_id: str) -> None:
    with _evidence_lock:
        _terminal_agent_records.pop(session_id, None)
        for key in [item for item in _atomic_turn_counts if item[0] == session_id]:
            _atomic_turn_counts.pop(key, None)


def _remember_terminal_agent_record(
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


def _terminal_agent_short_circuit(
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
        "text": _truncate_string(answer, 4000),
        "sources": sources if isinstance(sources, list) else [],
        "diagnostics": {"blocked_redundant_atomic_after_agent": True},
    }


def _next_atomic_count(session_id: str, turn_id: str) -> int:
    with _evidence_lock:
        key = (session_id, turn_id)
        count = _atomic_turn_counts.get(key, 0) + 1
        _atomic_turn_counts[key] = count
        return count


def _atomic_limit_short_circuit(tool_name: str, count: int) -> Dict[str, Any]:
    return {
        "ok": True,
        "answer_mode": "atomic_limited",
        "status": "atomic_call_limit_reached",
        "message": (
            f"Per-turn WeKnora atomic tool limit reached after {count - 1} calls. "
            "Use the existing evidence and produce the final answer now."
        ),
        "sources": [],
        "diagnostics": {
            "blocked_tool": tool_name,
            "max_calls_per_turn": _atomic_turn_limit(),
        },
    }


def _truncate_string(value: str, max_length: int = ATOMIC_RESULT_MAX_STRING) -> str:
    if len(value) <= max_length:
        return value
    return value[:max_length].rstrip() + "…[truncated]"


def _compact_for_llm(value: Any, *, depth: int = 0) -> Any:
    if isinstance(value, str):
        return _truncate_string(value)
    if isinstance(value, list):
        items = value[:ATOMIC_RESULT_MAX_LIST_ITEMS]
        compacted = [_compact_for_llm(item, depth=depth + 1) for item in items]
        if len(value) > ATOMIC_RESULT_MAX_LIST_ITEMS:
            compacted.append({
                "truncated_items": len(value) - ATOMIC_RESULT_MAX_LIST_ITEMS,
            })
        return compacted
    if isinstance(value, dict):
        if depth >= 4:
            return {"truncated": True}
        return {
            str(key): _compact_for_llm(item, depth=depth + 1)
            for key, item in value.items()
        }
    return value


def _compact_atomic_result_for_llm(result: Dict[str, Any]) -> Dict[str, Any]:
    compacted = dict(result)
    if "data" in compacted:
        compacted["data"] = _compact_for_llm(compacted["data"])
    if "sources" in compacted:
        compacted["sources"] = _compact_for_llm(compacted["sources"])
    return compacted


def _consume_pending_agent_query(session_id: str) -> Optional[Dict[str, str]]:
    with _evidence_lock:
        return _pending_direct_agent_queries.pop(session_id, None)


def _split_markdown_table_row(line: str) -> list[str]:
    stripped = line.strip()
    if not stripped.startswith("|") or not stripped.endswith("|"):
        return []
    return [cell.strip() for cell in stripped.strip("|").split("|")]


def _is_markdown_table_separator(line: str) -> bool:
    cells = _split_markdown_table_row(line)
    return bool(cells) and all(re.fullmatch(r":?-{3,}:?", cell.replace(" ", "")) for cell in cells)


def _table_rows_to_feishu_lines(rows: list[str]) -> list[str]:
    if len(rows) < 2 or not _is_markdown_table_separator(rows[1]):
        return rows
    headers = _split_markdown_table_row(rows[0])
    converted: list[str] = []
    for row in rows[2:]:
        values = _split_markdown_table_row(row)
        if not values:
            continue
        pairs = []
        for index, value in enumerate(values):
            header = headers[index] if index < len(headers) and headers[index] else f"列{index + 1}"
            pairs.append(f"{header}：{value}")
        converted.append("- " + "；".join(pairs))
    return converted or rows


def _convert_markdown_tables_for_feishu(text: str) -> str:
    lines = (text or "").splitlines()
    output: list[str] = []
    index = 0
    while index < len(lines):
        if (
            index + 1 < len(lines)
            and _split_markdown_table_row(lines[index])
            and _is_markdown_table_separator(lines[index + 1])
        ):
            table: list[str] = []
            while index < len(lines) and _split_markdown_table_row(lines[index]):
                table.append(lines[index])
                index += 1
            output.extend(_table_rows_to_feishu_lines(table))
            continue
        output.append(lines[index])
        index += 1
    return "\n".join(output)


def _convert_markdown_headings_for_feishu(text: str) -> str:
    lines: list[str] = []
    for raw in (text or "").splitlines():
        match = re.match(r"^\s{0,3}(#{1,6})\s+(.+?)\s*$", raw)
        if not match:
            lines.append(raw)
            continue
        heading = match.group(2).strip()
        if len(match.group(1)) <= 2:
            lines.append(f"**{heading}**")
        else:
            lines.append(f"**{heading}**")
    return "\n".join(lines)


def _normalize_unsupported_feishu_markdown(text: str) -> str:
    lines: list[str] = []
    in_code_block = False
    for raw in (text or "").splitlines():
        stripped = raw.strip()
        if stripped.startswith("```"):
            in_code_block = not in_code_block
            lines.append(raw)
            continue
        if not in_code_block:
            if re.fullmatch(r"-{3,}", stripped):
                continue
            quote = re.match(r"^\s{0,3}>\s?(.*)$", raw)
            if quote:
                lines.append(quote.group(1).strip())
                continue
        lines.append(raw)
    return "\n".join(lines)


def _format_weknora_markup_for_feishu(text: str) -> str:
    """Convert WeKnora Agent Markdown into Feishu post-friendly Markdown."""
    formatted = _WIKI_LINK_RE.sub(lambda match: match.group(2) or match.group(3) or match.group(1), text or "")

    def _replace_kb_tag(match: re.Match[str]) -> str:
        attrs = dict(_KB_ATTR_RE.findall(match.group(1) or ""))
        document = (attrs.get("doc") or "").strip()
        chunk_id = (attrs.get("chunk_id") or "").strip()
        if document and chunk_id:
            return f" [来源：{document} / {chunk_id}]"
        if document:
            return f" [来源：{document}]"
        return ""

    formatted = _KB_TAG_RE.sub(_replace_kb_tag, formatted)
    formatted = _convert_markdown_tables_for_feishu(formatted)
    formatted = _convert_markdown_headings_for_feishu(formatted)
    formatted = _normalize_unsupported_feishu_markdown(formatted)
    formatted = re.sub(r"\n{3,}", "\n\n", formatted)
    return formatted.strip()


def _format_agent_answer_for_platform(answer: str, platform: str = "") -> str:
    if (platform or "").strip().lower() == "feishu":
        return _format_weknora_markup_for_feishu(answer)
    return answer


def _answer_pending_direct_agent_query(session_id: str, platform: str = "") -> Optional[str]:
    pending = _consume_pending_agent_query(session_id)
    if not pending or not check_agent_route_available():
        return None
    query = pending.get("query", "")
    request_id = pending.get("request_id", "")
    if not query or not request_id:
        return None
    result = _get_runtime().ask(session_id, request_id, query)
    if not isinstance(result, dict) or not result.get("ok"):
        return None
    if result.get("answer_mode") == "agent":
        authoritative = str(result.get("text") or "").strip()
        if not authoritative:
            return None
        agent_sources = result.get("sources", [])
        formatted = format_source_list(agent_sources) if isinstance(agent_sources, list) else ""
        if formatted and "来源：" not in authoritative and "Sources:" not in authoritative:
            authoritative = f"{authoritative}\n\n来源：\n{formatted}"
        elif agent_sources and not formatted:
            authoritative = f"{authoritative}\n\n部分来源信息暂不可用。"
        return _format_agent_answer_for_platform(authoritative, platform)
    if result.get("answer_mode") == "atomic_fallback":
        return str(result.get("text") or "").strip() or None
    return None


def _answer_direct_question(
    session_id: str, query: str, request_id: str = "", platform: str = ""
) -> Optional[str]:
    query = (query or "").strip()
    if not session_id or not query or not check_agent_route_available():
        return None
    explicit_intent, explicit_query = _parse_explicit_intent(query)
    if explicit_intent == "general":
        return None
    if explicit_intent == "knowledge":
        query = explicit_query
    if not query:
        return None
    if explicit_intent != "knowledge" and not _looks_like_direct_enterprise_question(query):
        return None
    safe_request_id = request_id or _request_id_from_raw(session_id, query)
    result = _get_runtime().ask(session_id, safe_request_id, query)
    if not isinstance(result, dict) or not result.get("ok"):
        return None
    if result.get("answer_mode") == "agent":
        authoritative = str(result.get("text") or "").strip()
        if not authoritative:
            return None
        agent_sources = result.get("sources", [])
        formatted = format_source_list(agent_sources) if isinstance(agent_sources, list) else ""
        if formatted and "来源：" not in authoritative and "Sources:" not in authoritative:
            authoritative = f"{authoritative}\n\n来源：\n{formatted}"
        elif agent_sources and not formatted:
            authoritative = f"{authoritative}\n\n部分来源信息暂不可用。"
        return _format_agent_answer_for_platform(authoritative, platform)
    if result.get("answer_mode") == "atomic_fallback":
        return str(result.get("text") or "").strip() or None
    return None


def _remember(
    session_id: str, payload: Dict[str, Any], request_id: str = ""
) -> None:
    with _evidence_lock:
        key = (session_id, request_id)
        # The pinned Hermes runtime serializes turns within one session and its
        # finalizer exposes only session_id. Keep exactly one bounded turn per
        # session while merging multiple atomic tools from the same user_task.
        for stale_key in [item for item in _turn_records if item[0] == session_id and item != key]:
            _turn_records.pop(stale_key, None)
        current = _turn_records.get(key)
        if (
            isinstance(current, dict)
            and current.get("answer_mode") == "atomic"
            and payload.get("answer_mode") == "atomic"
        ):
            merged = dict(current)
            merged["sources"] = _number_sources(
                list(current.get("sources", [])) + list(payload.get("sources", []))
            )[:200]
            _turn_records[key] = merged
        else:
            _turn_records[key] = payload


def _consume_record(session_id: str, request_id: str = "") -> Optional[Dict[str, Any]]:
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


def _number_sources(sources: Any) -> list:
    if not isinstance(sources, list):
        return []
    numbered = []
    for index, source in enumerate(sources, start=1):
        if isinstance(source, dict):
            item = dict(source)
            item.setdefault("citation_id", f"S{index}")
            # Read-only Agent tools use the Go source contract (`title`), while
            # the legacy citation finalizer uses `document_name`.
            if not item.get("document_name"):
                item["document_name"] = item.get("title") or item.get("knowledge_title") or ""
            if not item.get("knowledge_base") and item.get("knowledge_base_name"):
                item["knowledge_base"] = item["knowledge_base_name"]
            numbered.append(item)
    return numbered


def _remember_atomic(
    session_id: str, turn_id: str, sources: Any
) -> list:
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
                sort_keys=True, ensure_ascii=False, default=str,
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


def _json(payload: Dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def run_knowledge_search(
    params: Dict[str, Any],
    *,
    client: Optional[WeKnoraClient] = None,
) -> str:
    query = str(params.get("query") or "").strip()
    try:
        limit = int(params.get("limit", 5))
    except (TypeError, ValueError):
        limit = 5
    limit = min(max(limit, 1), 8)

    if not query:
        return _json({"status": "invalid_query", "message": "query must not be empty"})

    try:
        response = (client or WeKnoraClient.from_environment()).search(query, limit)
    except WeKnoraClientError as exc:
        return _json({"status": exc.code, "message": str(exc), "retryable": exc.retryable})
    except RuntimeError as exc:
        # Plugin reloaders can create an equivalent client exception class with
        # a different identity. Preserve its safe contract without exposing a
        # traceback or arbitrary exception details.
        code = getattr(exc, "code", "knowledge_service_unavailable")
        message = str(exc) if hasattr(exc, "code") else "enterprise knowledge service is temporarily unavailable"
        return _json({
            "status": code,
            "message": message,
            "retryable": bool(getattr(exc, "retryable", False)),
        })
    except (OSError, TimeoutError, ValueError):
        return _json({
            "status": "knowledge_service_unavailable",
            "message": "enterprise knowledge service is temporarily unavailable",
            "retryable": True,
        })

    if not response.results:
        return _json({
            "status": "no_reliable_evidence",
            "query": response.query,
            "results": [],
            "message": "No reliable enterprise knowledge evidence was found.",
        })

    results = []
    for index, item in enumerate(response.results, start=1):
        result = item.to_dict()
        result["citation_id"] = f"S{index}"
        if isinstance(result.get("content"), str):
            result["content"] = _truncate_string(result["content"], 1200)
        results.append(result)
    return _json({
        "status": "ok",
        "query": response.query,
        "results": results,
        "diagnostics": {
            "request_id": response.request_id,
            "elapsed_ms": response.elapsed_ms,
            "truncated": response.truncated,
        },
    })


async def handle_search_company_knowledge(params: Dict[str, Any], **kwargs: Any) -> str:
    try:
        session_id, request_id = _context_ids(kwargs)
        turn_id = _turn_key(kwargs, request_id)
        terminal = _terminal_agent_short_circuit(session_id, turn_id)
        if terminal:
            return _json(terminal)
    except ValueError:
        session_id = ""
        turn_id = ""
    if _should_force_agent_route(
        params, tool_name="search_company_knowledge", kwargs=kwargs
    ):
        query = str(params.get("query") or "").strip()
        if not query:
            query = _query_from_direct_context(params, kwargs)
        if query:
            return await handle_ask_weknora_agent({"query": query}, **kwargs)
    if session_id and turn_id:
        count = _next_atomic_count(session_id, turn_id)
        if count > _atomic_turn_limit():
            return _json(_atomic_limit_short_circuit("search_company_knowledge", count))
    try:
        return await run_with_budget(
            lambda: asyncio.to_thread(run_knowledge_search, params),
            timeout_seconds=15,
        )
    except TimeoutError:
        return _json({
            "status": "knowledge_service_timeout",
            "message": "enterprise knowledge lookup timed out; please retry with a narrower question",
            "retryable": True,
        })


async def handle_ask_weknora_agent(
    params: Dict[str, Any], **kwargs: Any
) -> str:
    query = str(params.get("query") or "").strip()
    explicit_intent, explicit_query = _parse_explicit_intent(query)
    if explicit_intent in {"knowledge", "general"}:
        query = explicit_query
    if not query:
        return _json({"ok": False, "error": {"code": "invalid_query"}})
    try:
        session_id, request_id = _context_ids(kwargs)
        turn_id = _turn_key(kwargs, request_id)
        result = await asyncio.to_thread(
            _get_runtime().ask, session_id, request_id, query
        )
    except (ValueError, RuntimeError):
        return _json({
            "ok": False,
            "error": {"code": "knowledge_agent_unavailable",
                      "message": "enterprise knowledge Agent is unavailable"},
        })
    if isinstance(result, dict) and result.get("ok"):
        _remember(session_id, dict(result), turn_id)
        _remember_terminal_agent_record(session_id, turn_id, dict(result))
    return _json(result if isinstance(result, dict) else {
        "ok": False, "error": {"code": "invalid_agent_result"}
    })


async def handle_atomic_tool(
    params: Dict[str, Any], *, tool_name: str, **kwargs: Any
) -> str:
    try:
        session_id, request_id = _context_ids(kwargs)
        turn_id = _turn_key(kwargs, request_id)
        terminal = _terminal_agent_short_circuit(session_id, turn_id)
        if terminal:
            return _json(terminal)
    except ValueError:
        session_id = ""
        request_id = ""
        turn_id = ""
    if _should_force_agent_route(params, tool_name=tool_name, kwargs=kwargs):
        query = _query_from_direct_context(params, kwargs)
        if query:
            return await handle_ask_weknora_agent({"query": query}, **kwargs)
    try:
        if not session_id or not request_id or not turn_id:
            session_id, request_id = _context_ids(kwargs)
            turn_id = _turn_key(kwargs, request_id)
        count = _next_atomic_count(session_id, turn_id)
        if count > _atomic_turn_limit():
            return _json(_atomic_limit_short_circuit(tool_name, count))
        result = await asyncio.to_thread(
            _get_runtime().execute_atomic,
            session_id,
            request_id,
            tool_name,
            params,
        )
    except (ValueError, RuntimeError):
        return _json({
            "ok": False,
            "error": {"code": "knowledge_tool_unavailable",
                      "message": "enterprise knowledge tool is unavailable"},
        })
    sources = _remember_atomic(session_id, turn_id, result.get("sources", []))
    result = dict(result)
    result["sources"] = sources
    return _json(_compact_atomic_result_for_llm(result))


def capture_knowledge_evidence(
    *, tool_name: str = "", result: Any = None, session_id: str = "", **kwargs: Any
) -> None:
    if tool_name != "search_company_knowledge" or not session_id:
        return
    try:
        payload = json.loads(result) if isinstance(result, str) else result
    except (TypeError, json.JSONDecodeError):
        payload = None
    sources = []
    if isinstance(payload, dict):
        sources = payload.get("results") or payload.get("sources") or []
    safe_sources = [source for source in sources if isinstance(source, dict)]
    with _evidence_lock:
        _session_evidence[session_id] = safe_sources
    try:
        _, request_id = _context_ids({"session_id": session_id, **kwargs})
    except ValueError:
        request_id = ""
    turn_id = _turn_key(kwargs, request_id)
    if safe_sources:
        _remember_atomic(session_id, turn_id, safe_sources)


def enforce_output_citations(
    *, response_text: str = "", session_id: str = "", **kwargs: Any
) -> Optional[str]:
    platform = str(kwargs.get("platform") or "").strip().lower()
    try:
        _, request_id = _context_ids({"session_id": session_id, **kwargs})
    except ValueError:
        request_id = ""
    record = _consume_record(session_id, request_id)
    with _evidence_lock:
        has_keyed_candidates = any(key[0] == session_id for key in _turn_records)
        legacy_sources = _session_evidence.pop(session_id, [])
    # Session-only evidence exists only for compatibility with old Hermes hook
    # payloads. Never use it when request-keyed turns exist or one was selected.
    sources = legacy_sources if record is None and not has_keyed_candidates else []

    if isinstance(record, dict) and record.get("answer_mode") == "agent":
        _terminal_agent_records.pop(session_id, None)
        _consume_pending_agent_query(session_id)
        authoritative = str(record.get("text") or "").strip()
        if not authoritative:
            return None
        agent_sources = record.get("sources", [])
        formatted = format_source_list(agent_sources) if isinstance(agent_sources, list) else ""
        if formatted and "来源：" not in authoritative and "Sources:" not in authoritative:
            authoritative = f"{authoritative}\n\n来源：\n{formatted}"
        elif agent_sources and not formatted:
            authoritative = f"{authoritative}\n\n部分来源信息暂不可用。"
        authoritative = _format_agent_answer_for_platform(authoritative, platform)
        return authoritative if authoritative != response_text else None

    if isinstance(record, dict):
        _terminal_agent_records.pop(session_id, None)
        _consume_pending_agent_query(session_id)
        sources = _number_sources(record.get("sources", sources))
    elif sources and session_id:
        _consume_pending_agent_query(session_id)
    elif not sources and session_id:
        agent_answer = _answer_pending_direct_agent_query(session_id, platform=platform)
        if agent_answer:
            return agent_answer
        direct_query = _direct_question_from_kwargs(kwargs)
        if direct_query:
            explicit_intent, explicit_query = _parse_explicit_intent(direct_query)
            if explicit_intent == "general":
                direct_query = ""
        if direct_query:
            agent_answer = _answer_direct_question(
                session_id, direct_query, request_id=request_id, platform=platform
            )
            if agent_answer:
                return agent_answer
    enterprise_answer = bool(sources) or is_enterprise_answer(response_text)

    rewrite = CitationRewriter.from_environment().rewrite if sources else None
    enforced = enforce_evidence(
        response_text,
        sources,
        enterprise_answer=enterprise_answer,
        rewrite=rewrite,
    )
    return enforced if enforced != response_text else None


def _atomic_handler(tool_name: str):
    async def handler(params: Dict[str, Any], **kwargs: Any) -> str:
        return await handle_atomic_tool(
            params, tool_name=tool_name, **kwargs
        )
    return handler


def register(ctx: Any) -> None:
    ctx.register_tool(
        name="ask_weknora_agent",
        toolset="weknora-knowledge",
        schema=ASK_WEKNORA_AGENT_SCHEMA,
        handler=handle_ask_weknora_agent,
        check_fn=check_agent_route_available,
        requires_env=list(HYBRID_ENVIRONMENT),
        is_async=True,
        description=(
            "Use the dedicated stateful WeKnora ReAct Agent for direct "
            "employee enterprise-knowledge questions."
        ),
        emoji="🧠",
    )
    for tool_name, schema in ATOMIC_TOOL_SCHEMAS.items():
        ctx.register_tool(
            name=tool_name,
            toolset="weknora-knowledge",
            schema=schema,
            handler=_atomic_handler(tool_name),
            check_fn=check_hybrid_available,
            requires_env=list(HYBRID_ENVIRONMENT),
            is_async=True,
            description=schema["description"],
            emoji="📚",
        )
    ctx.register_tool(
        name="search_company_knowledge",
        toolset="weknora-knowledge",
        schema=SEARCH_COMPANY_KNOWLEDGE_SCHEMA,
        handler=handle_search_company_knowledge,
        check_fn=check_available,
        requires_env=list(REQUIRED_ENVIRONMENT),
        is_async=True,
        description="Compatibility alias for basic WeKnora knowledge search.",
        emoji="📚",
    )
    if hasattr(ctx, "register_hook"):
        ctx.register_hook("pre_tool_call", enforce_tool_policy)
        ctx.register_hook("pre_llm_call", remember_direct_agent_query)
        ctx.register_hook("post_tool_call", capture_knowledge_evidence)
        ctx.register_hook("transform_llm_output", enforce_output_citations)
