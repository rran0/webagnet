import asyncio
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Dict, Optional


STAGE_LABELS = {
    "understanding": "正在理解问题",
    "retrieving": "正在检索企业知识",
    "organizing": "正在整理依据",
    "completed": "已完成",
    "timed_out": "处理超时",
    "failed": "处理失败",
}


@dataclass(frozen=True)
class ProgressEvent:
    stage: str
    label: str
    terminal: bool = False


class ProgressTracker:
    def __init__(self):
        self._last_stage: Dict[str, str] = {}

    def emit(self, session_id: str, stage: str) -> Optional[ProgressEvent]:
        if stage not in STAGE_LABELS:
            raise ValueError(f"unknown progress stage: {stage}")
        if self._last_stage.get(session_id) == stage:
            return None
        self._last_stage[session_id] = stage
        terminal = stage in {"completed", "timed_out", "failed"}
        if terminal:
            self._last_stage.pop(session_id, None)
        return ProgressEvent(stage, STAGE_LABELS[stage], terminal)


async def run_with_budget(
    operation: Callable[[], Awaitable[Any]],
    *,
    timeout_seconds: float,
) -> Any:
    try:
        return await asyncio.wait_for(operation(), timeout=timeout_seconds)
    except asyncio.TimeoutError as exc:
        raise TimeoutError("enterprise knowledge lookup exceeded its execution budget") from exc
