"""Hermes schema for the dedicated WeKnora Agent route."""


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
