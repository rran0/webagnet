"""Safe stateful WeKnora Agent client with bounded SSE parsing."""

from __future__ import annotations

import codecs
import json
import math
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Optional

from .http_utils import NO_REDIRECT_OPENER, normalize_base_url

DEFAULT_TIMEOUT_SECONDS = 20.0
MAX_EVENT_BYTES = 256 * 1024
MAX_STREAM_BYTES = 8 * 1024 * 1024
MAX_ANSWER_BYTES = 2 * 1024 * 1024
MAX_SOURCES = 200
SAFE_ID = re.compile(r"^[A-Za-z0-9._:-]{1,36}$")
FINAL_ANSWER_BLOCK = re.compile(
    r"<\s*生成回答\s*>(?P<body>.*?)<\s*/\s*生成回答\s*>",
    re.DOTALL,
)
REFERENCE_KEYS = (
    "knowledge_references", "references", "sources", "source",
    "results", "documents", "chunks",
)
SOURCE_HINT_KEYS = {
    "citation_id", "title", "document_name", "knowledge_title", "file_name",
    "filename", "name", "doc", "doc_name", "knowledge_id", "document_id",
    "chunk_id", "source_url", "url", "knowledge_base", "knowledge_base_name",
}


class WeKnoraAgentClientError(RuntimeError):
    def __init__(self, code: str, message: str, *, retryable: bool = False):
        super().__init__(message)
        self.code = code
        self.retryable = retryable


@dataclass(frozen=True)
class AgentAnswer:
    text: str
    sources: list[dict[str, Any]] = field(default_factory=list)
    tool_events: list[dict[str, Any]] = field(default_factory=list)
    message_id: str = ""


def _set_socket_timeout(response: Any, timeout: float) -> None:
    """Best effort across urllib/http.client implementations and test doubles."""
    candidates = [response]
    for path in (("fp",), ("fp", "raw"), ("fp", "raw", "_sock"), ("_sock",)):
        value = response
        try:
            for name in path:
                value = getattr(value, name)
            candidates.append(value)
        except (AttributeError, ValueError):
            pass
    for candidate in reversed(candidates):
        setter = getattr(candidate, "settimeout", None)
        if setter:
            try:
                setter(max(0.001, timeout))
                return
            except (OSError, TypeError, ValueError):
                pass


def _select_final_answer_text(text: str) -> str:
    """Prefer WeKnora's explicit final-answer block over earlier draft text."""
    blocks = [
        match.group("body").strip()
        for match in FINAL_ANSWER_BLOCK.finditer(text or "")
        if match.group("body").strip()
    ]
    return blocks[-1] if blocks else text


def _looks_like_source(value: Any) -> bool:
    return isinstance(value, dict) and bool(SOURCE_HINT_KEYS.intersection(value))


def _append_reference_items(
    output: list[dict[str, Any]], value: Any, *, strict: bool = False, depth: int = 0
) -> None:
    if len(output) >= MAX_SOURCES or depth > 5:
        return
    if isinstance(value, list):
        if strict and not all(isinstance(item, dict) for item in value):
            raise WeKnoraAgentClientError(
                "invalid_event", "knowledge service returned invalid references"
            )
        for item in value:
            if len(output) >= MAX_SOURCES:
                break
            if _looks_like_source(item):
                output.append(dict(item))
            elif isinstance(item, dict):
                _append_reference_items(output, item, strict=False, depth=depth + 1)
        return
    if isinstance(value, dict):
        if _looks_like_source(value):
            output.append(dict(value))
            return
        for key in REFERENCE_KEYS:
            if key in value:
                _append_reference_items(output, value.get(key), strict=strict, depth=depth + 1)
        for nested_key in ("data", "metadata", "payload", "result", "output"):
            nested = value.get(nested_key)
            if isinstance(nested, (dict, list)):
                _append_reference_items(output, nested, strict=False, depth=depth + 1)


def _extract_references(item: dict[str, Any], *, strict: bool = False) -> list[dict[str, Any]]:
    refs: list[dict[str, Any]] = []
    _append_reference_items(refs, item, strict=strict)
    content = item.get("content")
    if isinstance(content, str) and content.strip().startswith(("{", "[")):
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, (dict, list)):
            _append_reference_items(refs, parsed)
    return refs[:MAX_SOURCES]


def _extend_sources(sources: list[dict[str, Any]], refs: list[dict[str, Any]]) -> None:
    seen = {
        json.dumps(source, ensure_ascii=False, sort_keys=True, default=str)
        for source in sources
    }
    for ref in refs:
        if len(sources) >= MAX_SOURCES:
            return
        key = json.dumps(ref, ensure_ascii=False, sort_keys=True, default=str)
        if key in seen:
            continue
        seen.add(key)
        sources.append(ref)


class _Response:
    def __init__(self, response: Any, deadline: float, clock: Callable[[], float] = time.monotonic):
        self.response = response
        self.status = response.status
        self.headers = dict(response.headers.items())
        self.deadline = deadline
        self.clock = clock

    def __iter__(self):
        while True:
            remaining = self.deadline - self.clock()
            if remaining <= 0:
                raise TimeoutError
            _set_socket_timeout(self.response, remaining)
            chunk = self.response.read(8192)
            if self.clock() >= self.deadline:
                raise TimeoutError
            if not chunk:
                return
            yield chunk

    def close(self):
        self.response.close()


def _default_transport(url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float):
    request = urllib.request.Request(url, json.dumps(payload, separators=(",", ":")).encode(), headers, method="POST")
    deadline = time.monotonic() + timeout
    try:
        return _Response(NO_REDIRECT_OPENER.open(request, timeout=timeout), deadline)
    except urllib.error.HTTPError as exc:
        return _Response(exc, deadline)


def _default_delete_transport(url: str, headers: dict[str, str], timeout: float):
    request = urllib.request.Request(url, headers=headers, method="DELETE")
    deadline = time.monotonic() + timeout
    try:
        return _Response(NO_REDIRECT_OPENER.open(request, timeout=timeout), deadline)
    except urllib.error.HTTPError as exc:
        return _Response(exc, deadline)


def _events(chunks: Iterable[bytes]) -> Iterable[str]:
    decoder = codecs.getincrementaldecoder("utf-8")("strict")
    buffer = ""
    total = 0
    event_size = 0
    data: list[str] = []
    for chunk in chunks:
        if not isinstance(chunk, bytes):
            raise WeKnoraAgentClientError("invalid_stream", "knowledge service returned an invalid stream")
        total += len(chunk)
        if total > MAX_STREAM_BYTES:
            raise WeKnoraAgentClientError("stream_too_large", "knowledge service stream exceeded the size limit")
        try:
            buffer += decoder.decode(chunk)
        except UnicodeDecodeError:
            raise WeKnoraAgentClientError("invalid_stream", "knowledge service returned invalid UTF-8") from None
        while "\n" in buffer:
            line, buffer = buffer.split("\n", 1)
            line = line.removesuffix("\r")
            event_size += len(line.encode("utf-8")) + 1
            if event_size > MAX_EVENT_BYTES:
                raise WeKnoraAgentClientError("event_too_large", "knowledge service event exceeded the size limit")
            if line == "":
                if data:
                    yield "\n".join(data)
                data, event_size = [], 0
            elif not line.startswith(":") and line.startswith("data:"):
                value = line[5:]
                data.append(value[1:] if value.startswith(" ") else value)
        if len(buffer.encode("utf-8")) > MAX_EVENT_BYTES:
            raise WeKnoraAgentClientError("event_too_large", "knowledge service event exceeded the size limit")
    try:
        buffer += decoder.decode(b"", final=True)
    except UnicodeDecodeError:
        raise WeKnoraAgentClientError("invalid_stream", "knowledge service returned invalid UTF-8") from None
    if buffer:
        line = buffer.removesuffix("\r")
        if line.startswith("data:"):
            value = line[5:]
            data.append(value[1:] if value.startswith(" ") else value)
    if data:
        yield "\n".join(data)


class WeKnoraAgentClient:
    def __init__(self, base_url: str, api_key: str, agent_id: str, *, timeout: float = DEFAULT_TIMEOUT_SECONDS, transport: Optional[Callable] = None, delete_transport: Optional[Callable] = None, clock: Callable[[], float] = time.monotonic):
        if not isinstance(base_url, str) or not isinstance(api_key, str) or not isinstance(agent_id, str):
            raise WeKnoraAgentClientError("configuration_error", "WeKnora Agent client configuration is invalid")
        self.api_key, self.agent_id = api_key.strip(), agent_id.strip()
        if not base_url.strip() or not self.api_key or not self.agent_id or timeout <= 0:
            raise WeKnoraAgentClientError("configuration_error", "WeKnora Agent client configuration is incomplete")
        try:
            self.base_url = normalize_base_url(base_url)
        except Exception:
            raise WeKnoraAgentClientError("configuration_error", "WeKnora Agent client configuration is invalid") from None
        self.timeout, self.transport, self.clock = timeout, transport or _default_transport, clock
        self.delete_transport = delete_transport or _default_delete_transport

    @classmethod
    def from_environment(cls, **kwargs):
        if "timeout" not in kwargs:
            configured_timeout = os.getenv("WEKNORA_AGENT_TIMEOUT_SECONDS", "").strip()
            if configured_timeout:
                try:
                    timeout = float(configured_timeout)
                except ValueError:
                    raise WeKnoraAgentClientError(
                        "configuration_error",
                        "WeKnora Agent timeout configuration is invalid",
                    ) from None
                if not math.isfinite(timeout) or not 30 <= timeout <= 300:
                    raise WeKnoraAgentClientError(
                        "configuration_error",
                        "WeKnora Agent timeout configuration is invalid",
                    )
                kwargs["timeout"] = timeout
        return cls(os.getenv("WEKNORA_BASE_URL", ""), os.getenv("WEKNORA_API_KEY", ""), os.getenv("WEKNORA_AGENT_ID", ""), **kwargs)

    def _post(self, path: str, payload: dict[str, Any], *, request_id: str = "", timeout_seconds: Optional[float] = None):
        headers = {"Content-Type": "application/json", "Accept": "text/event-stream, application/json", "X-API-Key": self.api_key}
        if request_id:
            headers["X-Request-ID"] = request_id
        timeout = self.timeout if timeout_seconds is None else min(self.timeout, timeout_seconds)
        if timeout <= 0:
            raise WeKnoraAgentClientError("timeout", "knowledge service request timed out", retryable=True)
        deadline = self.clock() + timeout
        try:
            response = self.transport(f"{self.base_url}{path}", headers, payload, timeout)
            if self.clock() >= deadline:
                try:
                    response.close()
                finally:
                    raise WeKnoraAgentClientError(
                        "timeout", "knowledge service request timed out", retryable=True
                    )
            return response
        except TimeoutError:
            raise WeKnoraAgentClientError("timeout", "knowledge service request timed out", retryable=True) from None
        except OSError:
            raise WeKnoraAgentClientError("network_error", "knowledge service could not be reached", retryable=True) from None

    @staticmethod
    def _check_status(response):
        if response.status in (401, 403):
            raise WeKnoraAgentClientError("authentication_failed", "knowledge service authentication failed")
        if response.status == 409:
            raise WeKnoraAgentClientError("request_in_progress", "knowledge service request is already in progress", retryable=True)
        if response.status == 429 or response.status >= 500:
            raise WeKnoraAgentClientError("service_unavailable", "knowledge service is temporarily unavailable", retryable=True)
        if response.status < 200 or response.status >= 300:
            raise WeKnoraAgentClientError("request_failed", "knowledge service request failed")

    def _chunks(self, response: Any, deadline: float):
        try:
            for chunk in response:
                if self.clock() >= deadline:
                    raise WeKnoraAgentClientError("timeout", "knowledge service request timed out", retryable=True)
                yield chunk
        except TimeoutError:
            raise WeKnoraAgentClientError("timeout", "knowledge service request timed out", retryable=True) from None

    def create_session(self, *, timeout_seconds: Optional[float] = None) -> str:
        timeout = self.timeout if timeout_seconds is None else min(self.timeout, timeout_seconds)
        deadline = self.clock() + timeout
        response = self._post("/api/v1/sessions", {"agent_id": self.agent_id}, timeout_seconds=timeout)
        try:
            self._check_status(response)
            chunks, size = [], 0
            for chunk in self._chunks(response, deadline):
                if not isinstance(chunk, bytes):
                    raise WeKnoraAgentClientError("invalid_response", "knowledge service returned an invalid response")
                size += len(chunk)
                if size > MAX_EVENT_BYTES:
                    raise WeKnoraAgentClientError("response_too_large", "knowledge service response exceeded the size limit")
                chunks.append(chunk)
            raw = b"".join(chunks)
            value = json.loads(raw.decode())
            data = value.get("data", value) if isinstance(value, dict) else {}
            session_id = data.get("id", data.get("session_id")) if isinstance(data, dict) else None
            if not isinstance(session_id, str) or not session_id:
                raise ValueError
            return session_id
        except (ValueError, UnicodeDecodeError, json.JSONDecodeError):
            raise WeKnoraAgentClientError("invalid_response", "knowledge service returned an invalid response") from None
        finally:
            response.close()

    def ask(self, session_id: str, query: str, request_id: str, *, progress: Optional[Callable[[dict[str, Any]], None]] = None, timeout_seconds: Optional[float] = None) -> AgentAnswer:
        if not isinstance(query, str) or not query or not isinstance(session_id, str) or not isinstance(request_id, str) or not SAFE_ID.fullmatch(session_id) or not SAFE_ID.fullmatch(request_id):
            raise WeKnoraAgentClientError("invalid_request", "Agent request is invalid")
        timeout = self.timeout if timeout_seconds is None else min(self.timeout, timeout_seconds)
        deadline = self.clock() + timeout
        response = self._post(f"/api/v1/agent-chat/{session_id}", {"query": query, "agent_id": self.agent_id, "agent_enabled": True, "disable_title": True, "channel": "im"}, request_id=request_id, timeout_seconds=timeout)
        answer, sources, tools, message_id, complete = [], [], [], "", False
        upstream_error_seen = False
        try:
            self._check_status(response)
            for payload in _events(self._chunks(response, deadline)):
                try:
                    item = json.loads(payload)
                except json.JSONDecodeError:
                    raise WeKnoraAgentClientError("invalid_event", "knowledge service returned an invalid event") from None
                if not isinstance(item, dict) or not isinstance(item.get("response_type"), str):
                    raise WeKnoraAgentClientError("invalid_event", "knowledge service returned an invalid event")
                kind = item["response_type"]
                if kind == "agent_query" and isinstance(item.get("assistant_message_id"), str):
                    message_id = item["assistant_message_id"]
                    if progress and getattr(progress, "_include_agent_query", False):
                        try:
                            progress({"type": "agent_query", "message_id": message_id})
                        except Exception:
                            pass
                elif kind == "answer":
                    content = item.get("content", "")
                    if not isinstance(content, str):
                        raise WeKnoraAgentClientError("invalid_event", "knowledge service returned an invalid event")
                    answer.append(content)
                    if sum(len(x.encode()) for x in answer) > MAX_ANSWER_BYTES:
                        raise WeKnoraAgentClientError("answer_too_large", "knowledge service answer exceeded the size limit")
                elif kind in ("references", "source"):
                    _extend_sources(sources, _extract_references(item, strict=True))
                elif kind in ("tool_call", "tool_result"):
                    event = {"type": kind, "content": item.get("content", ""), "data": item.get("data", {})}
                    tools.append(event)
                    if kind == "tool_result":
                        _extend_sources(sources, _extract_references(item))
                    if progress:
                        try:
                            progress(event)
                        except Exception:
                            pass
                elif kind == "error":
                    upstream_error_seen = True
                    event = {"type": kind, "content": item.get("content", ""), "data": item.get("data", {})}
                    tools.append(event)
                    if progress:
                        try:
                            progress(event)
                        except Exception:
                            pass
                elif kind == "complete":
                    complete = True
            text = _select_final_answer_text("".join(answer))
            if not complete:
                raise WeKnoraAgentClientError("incomplete_stream", "knowledge service stream ended before completion", retryable=True)
            if not text:
                if upstream_error_seen:
                    raise WeKnoraAgentClientError("upstream_error", "knowledge service Agent execution failed", retryable=False)
                raise WeKnoraAgentClientError("empty_answer", "knowledge service returned an empty answer")
            return AgentAnswer(text, sources, tools, message_id)
        finally:
            response.close()

    def stop(self, session_id: str, message_id: str, *, timeout_seconds: Optional[float] = None) -> None:
        if not isinstance(session_id, str) or not isinstance(message_id, str) or not SAFE_ID.fullmatch(session_id) or not SAFE_ID.fullmatch(message_id):
            raise WeKnoraAgentClientError("invalid_request", "Agent stop request is invalid")
        response = self._post(f"/api/v1/sessions/{session_id}/stop", {"message_id": message_id}, timeout_seconds=timeout_seconds)
        try:
            self._check_status(response)
        finally:
            response.close()

    def delete_session(self, session_id: str, *, timeout_seconds: Optional[float] = None) -> None:
        if not isinstance(session_id, str) or not SAFE_ID.fullmatch(session_id):
            raise WeKnoraAgentClientError("invalid_request", "Agent delete request is invalid")
        timeout = self.timeout if timeout_seconds is None else min(self.timeout, timeout_seconds)
        if timeout <= 0:
            raise WeKnoraAgentClientError("timeout", "knowledge service request timed out", retryable=True)
        headers = {"Accept": "application/json", "X-API-Key": self.api_key}
        deadline = self.clock() + timeout
        try:
            response = self.delete_transport(
                f"{self.base_url}/api/v1/sessions/{session_id}", headers, timeout
            )
            if self.clock() >= deadline:
                response.close()
                raise WeKnoraAgentClientError("timeout", "knowledge service request timed out", retryable=True)
        except WeKnoraAgentClientError:
            raise
        except TimeoutError:
            raise WeKnoraAgentClientError("timeout", "knowledge service request timed out", retryable=True) from None
        except OSError:
            raise WeKnoraAgentClientError("network_error", "knowledge service could not be reached", retryable=True) from None
        try:
            if response.status == 404:
                return None
            self._check_status(response)
        finally:
            response.close()
