import json
from typing import Any, Optional

from . import context, runtime, state
from .citations import enforce_evidence, is_enterprise_answer
from .formatting import format_authoritative_agent_answer
from .rewriter import CitationRewriter


def remember_direct_agent_query(
    *,
    session_id: str = "",
    task_id: str = "",
    turn_id: str = "",
    user_message: Any = None,
    **kwargs: Any,
) -> None:
    if not runtime.check_agent_route_available() or not session_id:
        return None
    state.clear_turn_runtime_state(session_id)
    query = context.message_to_text(user_message)
    if not query:
        query = context.direct_question_from_kwargs(kwargs)
    explicit_intent, explicit_query = context.parse_explicit_intent(query)
    if explicit_intent == "general":
        return None
    if explicit_intent == "knowledge":
        query = explicit_query
    if not query or (
        explicit_intent != "knowledge"
        and not context.looks_like_direct_enterprise_question(query)
    ):
        return None
    query = query.strip()
    if not query:
        return None
    state.remember_pending_agent_query(
        session_id,
        query,
        context.agent_request_id(session_id, query),
        context.query_hash(query),
    )
    return None


def answer_pending_direct_agent_query(session_id: str, platform: str = "") -> Optional[str]:
    pending = state.consume_pending_agent_query(session_id)
    if not pending or not runtime.check_agent_route_available():
        return None
    query = pending.get("query", "")
    request_id = pending.get("request_id", "")
    if not query or not request_id:
        return None
    result = runtime.get_runtime().ask(session_id, request_id, query)
    if not isinstance(result, dict) or not result.get("ok"):
        return None
    authoritative = str(result.get("text") or "").strip()
    if not authoritative:
        return None
    return format_authoritative_agent_answer(
        authoritative, result.get("sources", []), platform
    )


def answer_direct_question(
    session_id: str, query: str, request_id: str = "", platform: str = ""
) -> Optional[str]:
    query = (query or "").strip()
    if not session_id or not query or not runtime.check_agent_route_available():
        return None
    explicit_intent, explicit_query = context.parse_explicit_intent(query)
    if explicit_intent == "general":
        return None
    if explicit_intent == "knowledge":
        query = explicit_query
    if not query:
        return None
    if explicit_intent != "knowledge" and not context.looks_like_direct_enterprise_question(query):
        return None
    safe_request_id = context.agent_request_id(session_id, query)
    result = runtime.get_runtime().ask(session_id, safe_request_id, query)
    if not isinstance(result, dict) or not result.get("ok"):
        return None
    authoritative = str(result.get("text") or "").strip()
    if not authoritative:
        return None
    return format_authoritative_agent_answer(
        authoritative, result.get("sources", []), platform
    )


def capture_knowledge_evidence(
    *, tool_name: str = "", result: Any = None, session_id: str = "", **kwargs: Any
) -> None:
    """Legacy compatibility for old Hermes post-tool evidence hooks."""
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
    with state._evidence_lock:
        state._session_evidence[session_id] = safe_sources
    try:
        _, request_id = context.context_ids({"session_id": session_id, **kwargs})
    except ValueError:
        request_id = ""
    turn_id = context.turn_key(kwargs, request_id)
    if safe_sources:
        state.remember_atomic(session_id, turn_id, safe_sources)


def enforce_output_citations(
    *, response_text: str = "", session_id: str = "", **kwargs: Any
) -> Optional[str]:
    platform = str(kwargs.get("platform") or "").strip().lower()
    try:
        _, request_id = context.context_ids({"session_id": session_id, **kwargs})
    except ValueError:
        request_id = ""
    record = state.consume_record(session_id, request_id)
    with state._evidence_lock:
        has_keyed_candidates = any(key[0] == session_id for key in state._turn_records)
        legacy_sources = state._session_evidence.pop(session_id, [])
    sources = legacy_sources if record is None and not has_keyed_candidates else []

    if isinstance(record, dict) and record.get("answer_mode") == "agent":
        state._terminal_agent_records.pop(session_id, None)
        state.consume_pending_agent_query(session_id)
        authoritative = str(record.get("text") or "").strip()
        if not authoritative:
            return None
        authoritative = format_authoritative_agent_answer(
            authoritative, record.get("sources", []), platform
        )
        return authoritative if authoritative != response_text else None

    if isinstance(record, dict):
        state._terminal_agent_records.pop(session_id, None)
        state.consume_pending_agent_query(session_id)
        sources = state.number_sources(record.get("sources", sources))
    elif sources and session_id:
        state.consume_pending_agent_query(session_id)
    elif not sources and session_id:
        agent_answer = answer_pending_direct_agent_query(session_id, platform=platform)
        if agent_answer:
            return agent_answer
        direct_query = context.direct_question_from_kwargs(kwargs)
        if direct_query:
            explicit_intent, explicit_query = context.parse_explicit_intent(direct_query)
            if explicit_intent == "general":
                direct_query = ""
        if direct_query:
            agent_answer = answer_direct_question(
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
