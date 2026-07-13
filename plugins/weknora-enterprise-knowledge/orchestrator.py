"""Idempotent Agent-only knowledge orchestration."""

from __future__ import annotations

import time
import hashlib
import json
from typing import Any, Callable, Optional

from .session_store import PayloadTooLargeError, StaleRequestClaimError


DEFAULT_BUDGET_SECONDS = 60.0
DEFAULT_SEARCH_LIMIT = 10
MAX_STOP_SECONDS = 2.0
MAX_CACHED_SOURCE_CONTENT_CHARS = 300
MAX_CACHED_TOOL_EVENTS = 0
NON_FALLBACK_CODES = {
    "authentication_failed",
    "permission_denied",
    "configuration_error",
    "invalid_request",
    "tool_not_allowed",
}


class _DeadlineExceeded(RuntimeError):
    code = "timeout"
    retryable = True


class _EmptyAnswer(RuntimeError):
    code = "empty_answer"
    retryable = False


class KnowledgeOrchestrator:
    """Coordinate durable Hermes requests against one mapped Agent session."""

    def __init__(
        self,
        session_store: Any,
        agent_client: Any,
        *,
        agent_id: Optional[str] = None,
        budget_seconds: float = DEFAULT_BUDGET_SECONDS,
        fallback_reserve_seconds: float = 0.0,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        search_limit: int = DEFAULT_SEARCH_LIMIT,
    ):
        if budget_seconds <= 0:
            raise ValueError("budget_seconds must be positive")
        if not isinstance(search_limit, int) or isinstance(search_limit, bool) or search_limit <= 0:
            raise ValueError("search_limit must be a positive integer")
        resolved_agent_id = agent_id or getattr(agent_client, "agent_id", "")
        if not isinstance(resolved_agent_id, str) or not resolved_agent_id:
            raise ValueError("agent_id must be configured")
        self.store = session_store
        self.agent_client = agent_client
        self.agent_id = resolved_agent_id
        self.budget_seconds = float(budget_seconds)
        self.fallback_reserve_seconds = max(0.0, float(fallback_reserve_seconds))
        self.clock = clock
        self.sleep = sleep
        self.search_limit = search_limit

    @staticmethod
    def _error(code: str, message: str) -> dict[str, Any]:
        return {"ok": False, "error": {"code": code, "message": message}}

    @staticmethod
    def _code(exc: BaseException) -> str:
        code = getattr(exc, "code", "orchestration_failed")
        return code if isinstance(code, str) and code else "orchestration_failed"

    @staticmethod
    def _truncate(value: str, limit: int) -> str:
        if len(value) <= limit:
            return value
        return value[:limit].rstrip() + "…[truncated]"

    def _compact_value_for_cache(self, value: Any, *, depth: int = 0) -> Any:
        if isinstance(value, str):
            return self._truncate(value, 1000)
        if isinstance(value, list):
            if depth >= 3:
                return {"omitted_items": len(value)}
            compacted = [
                self._compact_value_for_cache(item, depth=depth + 1)
                for item in value[:5]
            ]
            if len(value) > 5:
                compacted.append({"omitted_items": len(value) - 5})
            return compacted
        if isinstance(value, dict):
            if depth >= 3:
                return {"truncated": True}
            return {
                str(key): self._compact_value_for_cache(item, depth=depth + 1)
                for key, item in list(value.items())[:20]
            }
        return value

    def _compact_source_for_cache(self, source: Any) -> Any:
        if not isinstance(source, dict):
            return source
        keep_keys = {
            "citation_id", "title", "document_name", "knowledge_title",
            "knowledge_base", "knowledge_base_name", "knowledge_base_id",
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
                compacted[content_key] = self._truncate(
                    content.strip(), MAX_CACHED_SOURCE_CONTENT_CHARS
                )
                break
        return compacted

    def _compact_result_for_cache(self, result: dict[str, Any]) -> dict[str, Any]:
        compacted: dict[str, Any] = {}
        for key in ("ok", "answer_mode", "status", "message", "error", "text"):
            if key in result:
                compacted[key] = result[key]
        sources = result.get("sources")
        if isinstance(sources, list):
            compacted["sources"] = [
                self._compact_source_for_cache(item) for item in sources[:20]
            ]
            omitted_sources = max(0, len(sources) - 20)
        else:
            omitted_sources = 0
            if "sources" in result:
                compacted["sources"] = []
        diagnostics = result.get("diagnostics")
        compacted["diagnostics"] = (
            self._compact_value_for_cache(diagnostics)
            if isinstance(diagnostics, dict) else {}
        )
        compacted["diagnostics"]["cache_truncated"] = True
        tool_events = result.get("tool_events")
        if isinstance(tool_events, list):
            compacted["tool_events"] = tool_events[:MAX_CACHED_TOOL_EVENTS]
            compacted["diagnostics"]["omitted_tool_events"] = len(tool_events)
        elif "tool_events" in result:
            compacted["tool_events"] = []
            compacted["diagnostics"]["omitted_tool_events"] = 1
        if omitted_sources:
            compacted["diagnostics"]["omitted_sources"] = omitted_sources
        if "data" in result:
            compacted["data"] = self._compact_value_for_cache(result["data"])
        return compacted

    def _minimal_cached_result(self, result: dict[str, Any]) -> dict[str, Any]:
        return {
            "ok": bool(result.get("ok")),
            "answer_mode": result.get("answer_mode", "agent"),
            "status": "cache_truncated",
            "diagnostics": {"cache_truncated": True, "cache_minimal": True},
        }

    def _remaining_until(self, deadline: float) -> float:
        remaining = deadline - self.clock()
        if remaining <= 0:
            raise _DeadlineExceeded("knowledge request exceeded its time budget")
        return remaining

    def _mapping(self, hermes_session_id: str, request_id: str, agent_deadline: float) -> Any:
        while True:
            claim = self.store.claim_mapping(hermes_session_id, request_id)
            if claim.state == "existing":
                self.store.touch_mapping(hermes_session_id)
                return claim.mapping
            if claim.state == "pending":
                remaining = self._remaining_until(agent_deadline)
                self.sleep(min(0.05, remaining))
                continue
            break

        created = ""
        try:
            created = self.agent_client.create_session(
                timeout_seconds=self._remaining_until(agent_deadline)
            )
        except BaseException:
            self.store.release_mapping_claim(
                hermes_session_id, request_id, claim.token
            )
            raise

        try:
            try:
                return self.store.save_mapping(
                    hermes_session_id, created, self.agent_id,
                    claim_request_id=request_id,
                    claim_token=claim.token,
                )
            except BaseException:
                try:
                    winner = self.store.get_mapping(hermes_session_id)
                except Exception:
                    winner = None
                if (
                    winner is not None
                    and winner.weknora_session_id == created
                ):
                    return winner
                try:
                    self.agent_client.delete_session(
                        created,
                        timeout_seconds=max(
                            0.001, min(2.0, agent_deadline - self.clock())
                        ),
                    )
                except Exception:
                    pass
                if winner is not None:
                    return winner
                raise
        finally:
            self.store.release_mapping_claim(
                hermes_session_id, request_id, claim.token
            )

    def _complete_result(
        self, request_id: str, hermes_session_id: str, attempt: int,
        result: dict[str, Any],
    ) -> dict[str, Any]:
        try:
            self.store.complete_request(
                request_id, hermes_session_id, attempt,
                result["answer_mode"], result,
            )
        except Exception as exc:
            if not isinstance(exc, PayloadTooLargeError) and exc.__class__.__name__ != "PayloadTooLargeError":
                raise
            compacted = self._compact_result_for_cache(result)
            try:
                self.store.complete_request(
                    request_id, hermes_session_id, attempt,
                    compacted.get("answer_mode", result.get("answer_mode", "agent")),
                    compacted,
                )
            except Exception as compact_exc:
                if (
                    not isinstance(compact_exc, PayloadTooLargeError)
                    and compact_exc.__class__.__name__ != "PayloadTooLargeError"
                ):
                    raise
                minimal = self._minimal_cached_result(result)
                self.store.complete_request(
                    request_id, hermes_session_id, attempt,
                    minimal["answer_mode"], minimal,
                )
        return result

    def _fail(self, request_id: str, hermes_session_id: str, attempt: int) -> None:
        try:
            self.store.fail_request(request_id, hermes_session_id, attempt)
        except StaleRequestClaimError:
            pass

    def ask(
        self,
        hermes_session_id: str,
        request_id: str,
        query: str,
        progress: Optional[Callable[[dict[str, Any]], None]] = None,
    ) -> dict[str, Any]:
        started = self.clock()
        total_deadline = started + self.budget_seconds
        agent_deadline = total_deadline - self.fallback_reserve_seconds
        try:
            with self.store.session_guard(hermes_session_id):
                claim = self.store.begin_request(request_id, hermes_session_id)
                if claim.state == "completed":
                    return claim.request.final_payload
                if not claim.owns_claim:
                    return self._error(
                        "request_in_progress" if claim.state == "pending" else "request_failed",
                        "knowledge request is already in progress" if claim.state == "pending" else "knowledge request previously failed",
                    )
                attempt = claim.attempt
                try:
                    mapping = self._mapping(
                        hermes_session_id, request_id, agent_deadline
                    )
                    result = self._agent_then_fallback(
                        mapping.weknora_session_id, request_id, query, progress,
                        agent_deadline, total_deadline,
                    )
                    return self._complete_result(
                        request_id, hermes_session_id, attempt, result
                    )
                except StaleRequestClaimError:
                    return self._error("stale_request", "knowledge request claim is stale")
                except BaseException as exc:
                    self._fail(request_id, hermes_session_id, attempt)
                    return self._error(
                        self._code(exc), "knowledge request could not be completed"
                    )
        except BaseException as exc:
            return self._error(self._code(exc), "knowledge request could not be started")

    def execute_atomic(
        self,
        hermes_session_id: str,
        request_id: str,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> dict[str, Any]:
        return self._error(
            "direct_weknora_tools_disabled",
            "Direct WeKnora retrieval tools are disabled; use the WeKnora Agent route.",
        )

    def _agent_then_fallback(
        self,
        session_id: str,
        request_id: str,
        query: str,
        progress: Optional[Callable[[dict[str, Any]], None]],
        agent_deadline: float,
        total_deadline: float,
    ) -> dict[str, Any]:
        diagnostics: dict[str, Any] = {"agent_attempts": []}
        message_id = ""

        def forward(event: dict[str, Any]) -> None:
            nonlocal message_id
            if isinstance(event, dict):
                candidate = event.get("message_id", event.get("assistant_message_id", ""))
                if isinstance(candidate, str) and candidate:
                    message_id = candidate
            if progress:
                try:
                    progress(event)
                except Exception:
                    pass

        # Opt in without changing the Agent client's existing public progress stream.
        forward._include_agent_query = True  # type: ignore[attr-defined]

        last_error: BaseException = _EmptyAnswer("empty Agent answer")
        for _attempt_number in range(2):
            try:
                answer = self.agent_client.ask(
                    session_id, query, request_id, progress=forward,
                    timeout_seconds=self._remaining_until(agent_deadline),
                )
                text = getattr(answer, "text", "")
                if not isinstance(text, str) or not text:
                    raise _EmptyAnswer("empty Agent answer")
                diagnostics["agent_attempts"].append({"status": "success"})
                return {
                    "ok": True,
                    "answer_mode": "agent",
                    "text": text,
                    "sources": getattr(answer, "sources", []),
                    "tool_events": getattr(answer, "tool_events", []),
                    "diagnostics": diagnostics,
                }
            except BaseException as exc:
                last_error = exc
                code = self._code(exc)
                diagnostics["agent_attempts"].append({"status": "failed", "code": code})
                if code in NON_FALLBACK_CODES:
                    raise
                if code == "timeout" and self.clock() >= agent_deadline:
                    break
                if not getattr(exc, "retryable", False):
                    break

        if self._code(last_error) == "timeout" and message_id:
            try:
                stop_timeout = min(MAX_STOP_SECONDS, self._remaining_until(total_deadline))
                self.agent_client.stop(
                    session_id, message_id, timeout_seconds=stop_timeout
                )
                diagnostics["agent_stop"] = "requested"
            except Exception:
                diagnostics["agent_stop"] = "failed"

        raise last_error
