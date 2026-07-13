import asyncio
import json
from typing import Any, Dict

from . import context, runtime, state
from .compaction import compact_agent_result_for_llm


def json_response(payload: Dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


async def handle_search_company_knowledge(params: Dict[str, Any], **kwargs: Any) -> str:
    try:
        session_id, request_id = context.context_ids(kwargs)
        turn_id = context.turn_key(kwargs, request_id)
        terminal = state.terminal_agent_short_circuit(session_id, turn_id)
        if terminal:
            return json_response(terminal)
    except ValueError:
        pass
    query = str(params.get("query") or "").strip()
    if not query:
        query = context.query_from_direct_context(params, kwargs)
    if not query:
        return json_response({"ok": False, "error": {"code": "invalid_query"}})
    return await handle_ask_weknora_agent({"query": query}, **kwargs)


async def handle_ask_weknora_agent(params: Dict[str, Any], **kwargs: Any) -> str:
    query = str(params.get("query") or "").strip()
    explicit_intent, explicit_query = context.parse_explicit_intent(query)
    if explicit_intent in {"knowledge", "general"}:
        query = explicit_query
    if not query:
        return json_response({"ok": False, "error": {"code": "invalid_query"}})
    try:
        session_id, turn_request_id = context.context_ids(kwargs)
        request_id = context.agent_request_id(session_id, query)
        turn_id = context.turn_key(kwargs, turn_request_id)
        result = await asyncio.to_thread(
            runtime.get_runtime().ask, session_id, request_id, query
        )
    except (ValueError, RuntimeError):
        return json_response({
            "ok": False,
            "error": {
                "code": "knowledge_agent_unavailable",
                "message": "enterprise knowledge Agent is unavailable",
            },
        })
    if isinstance(result, dict) and result.get("ok"):
        state.remember(session_id, dict(result), turn_id)
        state.remember_terminal_agent_record(session_id, turn_id, dict(result))
    if isinstance(result, dict):
        return json_response(compact_agent_result_for_llm(result))
    return json_response({
        "ok": False,
        "error": {"code": "invalid_agent_result"},
    })


async def handle_atomic_tool(
    params: Dict[str, Any], *, tool_name: str, **kwargs: Any
) -> str:
    return json_response({
        "ok": False,
        "error": {
            "code": "direct_weknora_tools_disabled",
            "message": "Direct WeKnora retrieval tools are disabled; use ask_weknora_agent.",
        },
    })
