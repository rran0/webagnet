import math
import os
import threading
from pathlib import Path
from typing import Optional

from .agent_client import WeKnoraAgentClient
from .orchestrator import KnowledgeOrchestrator
from .session_store import SessionStore


REQUIRED_ENVIRONMENT = (
    "WEKNORA_BASE_URL",
    "WEKNORA_API_KEY",
)
HYBRID_ENVIRONMENT = REQUIRED_ENVIRONMENT + ("WEKNORA_AGENT_ID",)

_runtime_lock = threading.Lock()
_runtime: Optional[KnowledgeOrchestrator] = None


def route_enabled() -> bool:
    return os.getenv("WEKNORA_AGENT_ROUTE_ENABLED", "false").strip().lower() in {
        "1", "true", "yes", "on",
    }


def check_hybrid_available() -> bool:
    return all(os.getenv(name, "").strip() for name in HYBRID_ENVIRONMENT)


def check_agent_route_available() -> bool:
    return route_enabled() and check_hybrid_available()


def check_available() -> bool:
    return check_agent_route_available()


def parse_agent_timeout(value: str) -> float:
    try:
        timeout = float(value)
    except (TypeError, ValueError) as exc:
        raise RuntimeError("invalid Agent timeout configuration") from exc
    if not math.isfinite(timeout) or not 30 <= timeout <= 300:
        raise RuntimeError("invalid Agent timeout configuration")
    return timeout


def get_runtime() -> KnowledgeOrchestrator:
    global _runtime
    with _runtime_lock:
        if _runtime is None:
            budget_seconds = parse_agent_timeout(os.getenv(
                "WEKNORA_AGENT_TIMEOUT_SECONDS", "60"
            ))
            db_path = Path(os.getenv(
                "WEKNORA_AGENT_STATE_DB", "/opt/data/feedback/feedback.db"
            ))
            agent_client = WeKnoraAgentClient.from_environment(timeout=budget_seconds)
            _runtime = KnowledgeOrchestrator(
                SessionStore(db_path), agent_client,
                budget_seconds=budget_seconds,
            )
        return _runtime
