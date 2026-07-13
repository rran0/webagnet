"""Hermes schemas for the five allowlisted WeKnora read-only tools."""


def _tool(name, description, properties, required):
    return {
        "name": name,
        "description": description,
        "parameters": {
            "type": "object",
            "properties": properties,
            "required": required,
            "additionalProperties": False,
        },
    }


_QUERIES = {
    "type": "array",
    "items": {"type": "string"},
    "minItems": 1,
    "maxItems": 5,
}
_KB_IDS = {
    "type": "array",
    "items": {"type": "string"},
    "minItems": 1,
    "maxItems": 10,
}


ATOMIC_TOOL_SCHEMAS = {
    "weknora_knowledge_search": _tool(
        "weknora_knowledge_search",
        "Search enterprise knowledge semantically with one to five concise queries.",
        {
            "queries": dict(_QUERIES),
            "knowledge_base_ids": {
                **_KB_IDS,
                "minItems": 0,
                "description": "Optional KB IDs within the agent's authorized scope.",
            },
        },
        ["queries"],
    ),
    "weknora_grep_chunks": _tool(
        "weknora_grep_chunks",
        "Find candidate chunks using one to five regex queries.",
        {
            "queries": dict(_QUERIES),
            "knowledge_base_ids": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Optional KB IDs within the agent's authorized scope.",
            },
            "limit": {"type": "integer", "minimum": 1, "maximum": 100, "default": 30},
        },
        ["queries"],
    ),
    "weknora_list_knowledge_chunks": _tool(
        "weknora_list_knowledge_chunks",
        "Read a page of full chunks from one knowledge document.",
        {
            "knowledge_id": {"type": "string"},
            "limit": {"type": "integer", "minimum": 1, "maximum": 100, "default": 20},
            "offset": {"type": "integer", "minimum": 0, "default": 0},
        },
        ["knowledge_id"],
    ),
    "weknora_get_document_info": _tool(
        "weknora_get_document_info",
        "Get metadata for one or more knowledge documents.",
        {
            "knowledge_ids": {
                "type": "array",
                "items": {"type": "string"},
            },
        },
        ["knowledge_ids"],
    ),
    "weknora_query_knowledge_graph": _tool(
        "weknora_query_knowledge_graph",
        "Explore entities and relationships in configured knowledge graphs.",
        {
            "knowledge_base_ids": {
                "type": "array",
                "items": {"type": "string"},
            },
            "query": {"type": "string"},
        },
        ["knowledge_base_ids", "query"],
    ),
}

PRIMARY_TOOLS = tuple(ATOMIC_TOOL_SCHEMAS)

ASK_WEKNORA_AGENT_SCHEMA = _tool(
    "ask_weknora_agent",
    "Ask the dedicated WeKnora ReAct Agent to research and answer an enterprise knowledge question.",
    {
        "query": {
            "type": "string",
            "minLength": 1,
            "description": "The employee's current enterprise knowledge question.",
        },
    },
    ["query"],
)
