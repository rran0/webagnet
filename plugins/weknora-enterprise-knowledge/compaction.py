from typing import Any, Dict


MAX_STRING = 1500
MAX_LIST_ITEMS = 5
AGENT_RESULT_MAX_SOURCES = 8
AGENT_RESULT_MAX_SOURCE_CONTENT = 300


def truncate_string(value: str, max_length: int = MAX_STRING) -> str:
    if len(value) <= max_length:
        return value
    return value[:max_length].rstrip() + "...[truncated]"


def compact_for_llm(value: Any, *, depth: int = 0) -> Any:
    if isinstance(value, str):
        return truncate_string(value)
    if isinstance(value, list):
        items = value[:MAX_LIST_ITEMS]
        compacted = [compact_for_llm(item, depth=depth + 1) for item in items]
        if len(value) > MAX_LIST_ITEMS:
            compacted.append({"truncated_items": len(value) - MAX_LIST_ITEMS})
        return compacted
    if isinstance(value, dict):
        if depth >= 4:
            return {"truncated": True}
        return {
            str(key): compact_for_llm(item, depth=depth + 1)
            for key, item in value.items()
        }
    return value


def compact_agent_source_for_llm(source: Any) -> Any:
    if not isinstance(source, dict):
        return source
    keep_keys = {
        "citation_id", "title", "document_name", "knowledge_title",
        "file_name", "filename", "doc_name", "doc", "name",
        "knowledge_base", "knowledge_base_name", "knowledge_base_id", "kb_name",
        "source_url", "url", "document_id", "knowledge_id", "chunk_id", "score",
    }
    compacted = {
        str(key): value
        for key, value in source.items()
        if key in keep_keys and value not in (None, "")
    }
    for content_key in ("content", "text", "chunk_content", "summary"):
        content = source.get(content_key)
        if isinstance(content, str) and content.strip():
            compacted[content_key] = truncate_string(
                content.strip(), AGENT_RESULT_MAX_SOURCE_CONTENT
            )
            break
    return compacted


def compact_agent_result_for_llm(result: Dict[str, Any]) -> Dict[str, Any]:
    compacted: Dict[str, Any] = {}
    for key in ("ok", "answer_mode", "status", "message", "error"):
        if key in result:
            compacted[key] = result[key]
    if isinstance(result.get("text"), str):
        compacted["text"] = result["text"]
    sources = result.get("sources")
    if isinstance(sources, list):
        compacted["sources"] = [
            compact_agent_source_for_llm(item)
            for item in sources[:AGENT_RESULT_MAX_SOURCES]
        ]
        if len(sources) > AGENT_RESULT_MAX_SOURCES:
            compacted.setdefault("diagnostics", {})["truncated_sources"] = (
                len(sources) - AGENT_RESULT_MAX_SOURCES
            )
    elif "sources" in result:
        compacted["sources"] = []
    if "data" in result:
        compacted["data"] = compact_for_llm(result["data"])
    diagnostics = result.get("diagnostics")
    if isinstance(diagnostics, dict):
        merged = dict(compacted.get("diagnostics") or {})
        merged.update(compact_for_llm(diagnostics))
        compacted["diagnostics"] = merged
    tool_events = result.get("tool_events")
    if isinstance(tool_events, list):
        compacted.setdefault("diagnostics", {})["omitted_tool_events"] = len(tool_events)
    elif "tool_events" in result:
        compacted.setdefault("diagnostics", {})["omitted_tool_events"] = 1
    return compacted
