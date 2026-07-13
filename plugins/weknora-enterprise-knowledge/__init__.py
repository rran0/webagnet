from typing import Any, Dict, Optional

from . import compaction as _compaction
from . import context as _context
from . import formatting as _formatting
from . import handlers as _handlers
from . import hooks as _hooks
from . import runtime as _runtime_module
from . import state as _state
from .policy import enforce_tool_policy
from .schemas import SEARCH_COMPANY_KNOWLEDGE_SCHEMA
from .tool_schemas import ASK_WEKNORA_AGENT_SCHEMA


WeKnoraAgentClient = _runtime_module.WeKnoraAgentClient
KnowledgeOrchestrator = _runtime_module.KnowledgeOrchestrator
SessionStore = _runtime_module.SessionStore
CitationRewriter = _hooks.CitationRewriter
_DEFAULT_CITATION_REWRITER = _hooks.CitationRewriter

REQUIRED_ENVIRONMENT = _runtime_module.REQUIRED_ENVIRONMENT
HYBRID_ENVIRONMENT = _runtime_module.HYBRID_ENVIRONMENT
DIRECT_ENTERPRISE_TERMS = _context.DIRECT_ENTERPRISE_TERMS
AGENT_RESULT_MAX_SOURCES = _compaction.AGENT_RESULT_MAX_SOURCES
AGENT_RESULT_MAX_SOURCE_CONTENT = _compaction.AGENT_RESULT_MAX_SOURCE_CONTENT
AGENT_TERMINAL_TTL_SECONDS = _state.AGENT_TERMINAL_TTL_SECONDS

_runtime = None
_evidence_lock = _state._evidence_lock
_session_evidence = _state._session_evidence
_turn_records = _state._turn_records
_pending_direct_agent_queries = _state._pending_direct_agent_queries
_terminal_agent_records = _state._terminal_agent_records


def _sync_runtime_bindings() -> None:
    global _runtime
    _runtime_module.WeKnoraAgentClient = WeKnoraAgentClient
    _runtime_module.SessionStore = SessionStore
    if _runtime is not _runtime_module._runtime:
        _runtime_module._runtime = _runtime


def _sync_hook_bindings() -> None:
    _hooks.CitationRewriter = CitationRewriter


def check_available() -> bool:
    return _runtime_module.check_available()


def check_hybrid_available() -> bool:
    return _runtime_module.check_hybrid_available()


def check_agent_route_available() -> bool:
    return _runtime_module.check_agent_route_available()


def route_enabled() -> bool:
    return _runtime_module.route_enabled()


def _parse_agent_timeout(value: str) -> float:
    return _runtime_module.parse_agent_timeout(value)


def _get_runtime() -> KnowledgeOrchestrator:
    global _runtime
    _sync_runtime_bindings()
    value = _runtime_module.get_runtime()
    _runtime = value
    return value


def _request_id_from_raw(session_id: str, raw_request_id: str) -> str:
    return _context.request_id_from_raw(session_id, raw_request_id)


def _query_hash(query: str) -> str:
    return _context.query_hash(query)


def _agent_request_id(session_id: str, query: str) -> str:
    return _context.agent_request_id(session_id, query)


def _context_ids(kwargs: Dict[str, Any]) -> tuple[str, str]:
    return _context.context_ids(kwargs)


def _turn_key(kwargs: Dict[str, Any], request_id: str) -> str:
    return _context.turn_key(kwargs, request_id)


def _looks_like_direct_enterprise_question(text: str) -> bool:
    return _context.looks_like_direct_enterprise_question(text)


def _parse_explicit_intent(text: str) -> tuple[str, str]:
    return _context.parse_explicit_intent(text)


def _message_to_text(value: Any) -> str:
    return _context.message_to_text(value)


def _direct_question_from_kwargs(kwargs: Dict[str, Any]) -> str:
    return _context.direct_question_from_kwargs(kwargs)


def _explicit_intent_from_context(
    params: Optional[Dict[str, Any]] = None, kwargs: Optional[Dict[str, Any]] = None
) -> tuple[str, str]:
    return _context.explicit_intent_from_context(params, kwargs)


def _query_from_direct_context(params: Dict[str, Any], kwargs: Dict[str, Any]) -> str:
    return _context.query_from_direct_context(params, kwargs)


def _clear_turn_runtime_state(session_id: str) -> None:
    _state.clear_turn_runtime_state(session_id)


def _remember_terminal_agent_record(
    session_id: str, turn_id: str, payload: Dict[str, Any]
) -> None:
    _state.remember_terminal_agent_record(session_id, turn_id, payload)


def _terminal_agent_short_circuit(
    session_id: str, turn_id: str
) -> Optional[Dict[str, Any]]:
    return _state.terminal_agent_short_circuit(session_id, turn_id)


def _truncate_string(value: str, max_length: int = _compaction.MAX_STRING) -> str:
    return _compaction.truncate_string(value, max_length)


def _compact_for_llm(value: Any, *, depth: int = 0) -> Any:
    return _compaction.compact_for_llm(value, depth=depth)


def _compact_agent_source_for_llm(source: Any) -> Any:
    return _compaction.compact_agent_source_for_llm(source)


def _compact_agent_result_for_llm(result: Dict[str, Any]) -> Dict[str, Any]:
    return _compaction.compact_agent_result_for_llm(result)


def _consume_pending_agent_query(session_id: str) -> Optional[Dict[str, str]]:
    return _state.consume_pending_agent_query(session_id)


_split_markdown_table_row = _formatting.split_markdown_table_row
_is_markdown_table_separator = _formatting.is_markdown_table_separator
_table_rows_to_feishu_lines = _formatting.table_rows_to_feishu_lines
_convert_markdown_tables_for_feishu = _formatting.convert_markdown_tables_for_feishu
_convert_markdown_headings_for_feishu = _formatting.convert_markdown_headings_for_feishu
_normalize_unsupported_feishu_markdown = _formatting.normalize_unsupported_feishu_markdown
_format_weknora_markup_for_feishu = _formatting.format_weknora_markup_for_feishu
_format_agent_answer_for_platform = _formatting.format_agent_answer_for_platform
_looks_like_chunk_identifier = _formatting.looks_like_chunk_identifier
_document_from_inline_source = _formatting.document_from_inline_source
_source_document = _formatting.source_document
_source_knowledge_base = _formatting.source_knowledge_base
_source_identity = _formatting.source_identity
_source_from_kb_attrs = _formatting.source_from_kb_attrs
_source_from_inline_source = _formatting.source_from_inline_source
_merge_agent_sources_with_inline = _formatting.merge_agent_sources_with_inline
_append_display_source = _formatting.append_display_source
_replace_agent_inline_references = _formatting.replace_agent_inline_references
_display_source_id = _formatting.display_source_id
_format_agent_source_list_for_display = _formatting.format_agent_source_list_for_display
_source_title_aliases = _formatting.source_title_aliases
_already_has_display_ref = _formatting.already_has_display_ref
_insert_refs_by_source_titles = _formatting.insert_refs_by_source_titles
_format_authoritative_agent_answer = _formatting.format_authoritative_agent_answer


def _answer_pending_direct_agent_query(session_id: str, platform: str = "") -> Optional[str]:
    _sync_runtime_bindings()
    return _hooks.answer_pending_direct_agent_query(session_id, platform)


def _answer_direct_question(
    session_id: str, query: str, request_id: str = "", platform: str = ""
) -> Optional[str]:
    _sync_runtime_bindings()
    return _hooks.answer_direct_question(session_id, query, request_id, platform)


def _remember(session_id: str, payload: Dict[str, Any], request_id: str = "") -> None:
    _state.remember(session_id, payload, request_id)


def _consume_record(session_id: str, request_id: str = "") -> Optional[Dict[str, Any]]:
    return _state.consume_record(session_id, request_id)


def _number_sources(sources: Any) -> list:
    return _state.number_sources(sources)


def _remember_atomic(session_id: str, turn_id: str, sources: Any) -> list:
    return _state.remember_atomic(session_id, turn_id, sources)


def _json(payload: Dict[str, Any]) -> str:
    return _handlers.json_response(payload)


async def handle_search_company_knowledge(params: Dict[str, Any], **kwargs: Any) -> str:
    _sync_runtime_bindings()
    return await _handlers.handle_search_company_knowledge(params, **kwargs)


async def handle_ask_weknora_agent(params: Dict[str, Any], **kwargs: Any) -> str:
    _sync_runtime_bindings()
    return await _handlers.handle_ask_weknora_agent(params, **kwargs)


async def handle_atomic_tool(
    params: Dict[str, Any], *, tool_name: str, **kwargs: Any
) -> str:
    return await _handlers.handle_atomic_tool(params, tool_name=tool_name, **kwargs)


def remember_direct_agent_query(
    *,
    session_id: str = "",
    task_id: str = "",
    turn_id: str = "",
    user_message: Any = None,
    **kwargs: Any,
) -> None:
    _sync_runtime_bindings()
    return _hooks.remember_direct_agent_query(
        session_id=session_id,
        task_id=task_id,
        turn_id=turn_id,
        user_message=user_message,
        **kwargs,
    )


def capture_knowledge_evidence(
    *, tool_name: str = "", result: Any = None, session_id: str = "", **kwargs: Any
) -> None:
    return _hooks.capture_knowledge_evidence(
        tool_name=tool_name,
        result=result,
        session_id=session_id,
        **kwargs,
    )


def enforce_output_citations(
    *, response_text: str = "", session_id: str = "", **kwargs: Any
) -> Optional[str]:
    _sync_runtime_bindings()
    _sync_hook_bindings()
    try:
        return _hooks.enforce_output_citations(
            response_text=response_text,
            session_id=session_id,
            **kwargs,
        )
    finally:
        _hooks.CitationRewriter = _DEFAULT_CITATION_REWRITER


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
    ctx.register_tool(
        name="search_company_knowledge",
        toolset="weknora-knowledge",
        schema=SEARCH_COMPANY_KNOWLEDGE_SCHEMA,
        handler=handle_search_company_knowledge,
        check_fn=check_agent_route_available,
        requires_env=list(HYBRID_ENVIRONMENT),
        is_async=True,
        description="Compatibility alias that routes enterprise knowledge questions to WeKnoraAgent.",
        emoji="📚",
    )
    if hasattr(ctx, "register_hook"):
        ctx.register_hook("pre_tool_call", enforce_tool_policy)
        ctx.register_hook("pre_llm_call", remember_direct_agent_query)
        ctx.register_hook("post_tool_call", capture_knowledge_evidence)
        ctx.register_hook("transform_llm_output", enforce_output_citations)
