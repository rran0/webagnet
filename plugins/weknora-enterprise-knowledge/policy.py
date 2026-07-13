from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, Optional


class Decision(str, Enum):
    ALLOW = "allow"
    REQUIRE_APPROVAL = "require_approval"
    DENY = "deny"


@dataclass(frozen=True)
class PolicyDecision:
    decision: Decision
    reason: str
    native_approval_supported: bool = False


AUTO_ALLOW = {
    "search_company_knowledge",
    "ask_weknora_agent",
    "weknora_knowledge_search",
    "weknora_grep_chunks",
    "weknora_list_knowledge_chunks",
    "weknora_get_document_info",
    "weknora_query_knowledge_graph",
    "read_file",
    "list_files",
    "get_status",
    "web_search",
}
NATIVE_APPROVAL = {
    "computer_use",
    "skill_manage",
    "memory_manage",
}
SIDE_EFFECT_TOOLS = {
    "terminal",
    "shell_exec",
    "write_file",
    "patch",
    "send_message",
    "http_request",
}
DENIED_NAMES = {
    "docker",
    "docker_socket",
    "credential_read",
    "session_read_other",
    "deployment_config_write",
}


def classify_tool(tool_name: str, args: Optional[Dict[str, Any]] = None) -> PolicyDecision:
    name = (tool_name or "").strip().lower()
    if name in AUTO_ALLOW:
        return PolicyDecision(Decision.ALLOW, "approved read-only operation")
    if name in DENIED_NAMES or any(token in name for token in ("docker_socket", "credential")):
        return PolicyDecision(Decision.DENY, "access to protected runtime resources is forbidden")
    if name in NATIVE_APPROVAL:
        return PolicyDecision(
            Decision.REQUIRE_APPROVAL,
            "operation has side effects and must use Hermes native approval",
            native_approval_supported=True,
        )
    if name in SIDE_EFFECT_TOOLS or name.startswith("mcp_"):
        return PolicyDecision(
            Decision.REQUIRE_APPROVAL,
            "side-effecting tool is disabled until this Hermes runtime can guarantee per-call approval",
            native_approval_supported=False,
        )
    return PolicyDecision(Decision.DENY, "tool is not in the approved policy matrix")


def enforce_tool_policy(*, tool_name: str = "", args: Any = None, **_kwargs: Any):
    decision = classify_tool(tool_name, args if isinstance(args, dict) else {})
    if decision.decision == Decision.ALLOW:
        return None
    if decision.decision == Decision.REQUIRE_APPROVAL and decision.native_approval_supported:
        return None
    return {"action": "block", "message": decision.reason}
