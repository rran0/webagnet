SEARCH_COMPANY_KNOWLEDGE_SCHEMA = {
    "name": "search_company_knowledge",
    "description": (
        "Search the approved WeKnora enterprise knowledge bases. "
        "Use this tool before answering company policy, process, assessment, "
        "HR, or business knowledge questions."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "minLength": 1,
                "description": "A concise enterprise knowledge question.",
            },
            "limit": {
                "type": "integer",
                "minimum": 1,
                "maximum": 8,
                "default": 5,
                "description": "Maximum number of evidence chunks to return.",
            },
        },
        "required": ["query"],
        "additionalProperties": False,
    },
}
