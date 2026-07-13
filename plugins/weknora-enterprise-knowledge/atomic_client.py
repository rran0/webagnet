"""Bounded HTTP client for WeKnora's allowlisted read-only agent tools."""

import json
import os
import posixpath
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable, Dict, Optional, Tuple


MAX_RESPONSE_BYTES = 1 << 20
DEFAULT_TIMEOUT_SECONDS = 20.0

HERMES_TO_WEKNORA_TOOL = {
    "weknora_knowledge_search": "knowledge_search",
    "weknora_grep_chunks": "grep_chunks",
    "weknora_list_knowledge_chunks": "list_knowledge_chunks",
    "weknora_get_document_info": "get_document_info",
    "weknora_query_knowledge_graph": "query_knowledge_graph",
}
SOURCE_STRING_FIELDS = (
    "knowledge_base_id", "knowledge_base_name", "knowledge_base",
    "knowledge_id", "document_id", "chunk_id", "title", "document_name",
    "source_url", "content",
)

Transport = Callable[
    [str, Dict[str, str], Dict[str, Any], float, int],
    Tuple[int, Dict[str, str], bytes],
]


class WeKnoraAtomicClientError(RuntimeError):
    """A safe, typed failure suitable for orchestration-layer handling."""

    def __init__(self, code: str, message: str, *, retryable: bool = False):
        super().__init__(message)
        self.code = code
        self.retryable = retryable


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_NO_REDIRECT_OPENER = urllib.request.build_opener(_NoRedirectHandler())


def _normalize_base_url(value: str) -> str:
    if not isinstance(value, str):
        raise WeKnoraAtomicClientError(
            "configuration_error", "WeKnora atomic client configuration is invalid"
        )
    try:
        parsed = urllib.parse.urlsplit(value.strip())
        port = parsed.port
    except ValueError:
        parsed = None
        port = None
    if (
        parsed is None
        or parsed.scheme.lower() not in ("http", "https")
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise WeKnoraAtomicClientError(
            "configuration_error", "WeKnora atomic client configuration is invalid"
        )
    hostname = parsed.hostname.lower()
    if ":" in hostname:
        hostname = f"[{hostname}]"
    if (parsed.scheme.lower(), port) in (("http", 80), ("https", 443)):
        port = None
    netloc = hostname if port is None else f"{hostname}:{port}"
    normalized_path = posixpath.normpath("/" + parsed.path.lstrip("/"))
    if normalized_path == "/":
        normalized_path = ""
    return urllib.parse.urlunsplit((parsed.scheme.lower(), netloc, normalized_path, "", ""))


def _set_socket_timeout(response: Any, timeout: float) -> None:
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


def _read_bounded_deadline(
    response: Any, max_bytes: int, deadline: float,
    clock: Callable[[], float] = time.monotonic,
) -> bytes:
    chunks = []
    size = 0
    while True:
        remaining = deadline - clock()
        if remaining <= 0:
            raise TimeoutError
        _set_socket_timeout(response, remaining)
        chunk = response.read(min(8192, max_bytes + 1 - size))
        if clock() >= deadline:
            raise TimeoutError
        if not chunk:
            break
        if not isinstance(chunk, bytes):
            raise WeKnoraAtomicClientError(
                "invalid_response", "knowledge service returned an invalid response"
            )
        chunks.append(chunk)
        size += len(chunk)
        if size > max_bytes:
            raise WeKnoraAtomicClientError(
                "response_too_large", "knowledge service response exceeded the size limit"
            )
    return b"".join(chunks)


def _default_transport(
    url: str,
    headers: Dict[str, str],
    payload: Dict[str, Any],
    timeout: float,
    max_bytes: int,
) -> Tuple[int, Dict[str, str], bytes]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload, separators=(",", ":")).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    deadline = time.monotonic() + timeout
    try:
        with _NO_REDIRECT_OPENER.open(request, timeout=timeout) as response:
            return response.status, dict(response.headers.items()), _read_bounded_deadline(
                response, max_bytes, deadline
            )
    except urllib.error.HTTPError as exc:
        try:
            return exc.code, dict(exc.headers.items()), _read_bounded_deadline(
                exc, max_bytes, deadline
            )
        finally:
            exc.close()


class WeKnoraAtomicClient:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        agent_id: str,
        *,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        max_response_bytes: int = MAX_RESPONSE_BYTES,
        transport: Optional[Transport] = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.api_key = api_key.strip()
        self.agent_id = agent_id.strip()
        self.timeout = timeout
        self.max_response_bytes = max_response_bytes
        self.transport = transport or _default_transport
        self.clock = clock
        if not base_url.strip() or not self.api_key or not self.agent_id:
            raise WeKnoraAtomicClientError(
                "configuration_error", "WeKnora atomic client configuration is incomplete"
            )
        self.base_url = _normalize_base_url(base_url)

    @classmethod
    def from_environment(cls) -> "WeKnoraAtomicClient":
        return cls(
            os.getenv("WEKNORA_BASE_URL", ""),
            os.getenv("WEKNORA_API_KEY", ""),
            os.getenv("WEKNORA_AGENT_ID", ""),
        )

    def execute(
        self, tool_name: str, arguments: Dict[str, Any], *, session_id: str,
        timeout_seconds: Optional[float] = None,
    ) -> Dict[str, Any]:
        go_name = HERMES_TO_WEKNORA_TOOL.get(tool_name)
        if go_name is None:
            raise WeKnoraAtomicClientError("tool_not_allowed", "atomic tool is not allowed")
        if not isinstance(arguments, dict) or not isinstance(session_id, str) or not session_id.strip():
            raise WeKnoraAtomicClientError("invalid_request", "atomic tool request is invalid")

        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "X-API-Key": self.api_key,
        }
        payload = {
            "agent_id": self.agent_id,
            "session_id": session_id,
            "arguments": arguments,
        }
        try:
            timeout = self.timeout if timeout_seconds is None else min(self.timeout, timeout_seconds)
            if timeout <= 0:
                raise WeKnoraAtomicClientError(
                    "timeout", "knowledge service request timed out", retryable=True
                )
            deadline = self.clock() + timeout
            status, _response_headers, body = self.transport(
                f"{self.base_url}/api/v1/agent-tools/read-only/{go_name}",
                headers,
                payload,
                timeout,
                self.max_response_bytes,
            )
            if self.clock() >= deadline:
                raise WeKnoraAtomicClientError(
                    "timeout", "knowledge service request timed out", retryable=True
                )
        except WeKnoraAtomicClientError:
            raise
        except TimeoutError:
            raise WeKnoraAtomicClientError(
                "timeout", "knowledge service request timed out", retryable=True
            ) from None
        except OSError:
            raise WeKnoraAtomicClientError(
                "network_error", "knowledge service could not be reached", retryable=True
            ) from None

        if status in (401, 403):
            raise WeKnoraAtomicClientError(
                "authentication_failed", "knowledge service authentication failed"
            )
        if status == 429 or 500 <= status < 600:
            raise WeKnoraAtomicClientError(
                "service_unavailable", "knowledge service is temporarily unavailable", retryable=True
            )
        if status < 200 or status >= 300:
            raise WeKnoraAtomicClientError("request_failed", "knowledge service request failed")
        if not isinstance(body, bytes):
            raise WeKnoraAtomicClientError(
                "invalid_response", "knowledge service returned an invalid response"
            )
        if len(body) > self.max_response_bytes:
            raise WeKnoraAtomicClientError(
                "response_too_large", "knowledge service response exceeded the size limit"
            )

        try:
            decoded = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise WeKnoraAtomicClientError(
                "invalid_response", "knowledge service returned an invalid response"
            ) from None

        if self.clock() >= deadline:
            raise WeKnoraAtomicClientError(
                "timeout", "knowledge service request timed out", retryable=True
            )

        if not isinstance(decoded, dict):
            raise WeKnoraAtomicClientError(
                "invalid_response", "knowledge service returned an invalid response"
            )
        if decoded.get("success") is not True:
            raise WeKnoraAtomicClientError("upstream_error", "knowledge tool execution failed")
        data = decoded.get("data")
        sources = decoded.get("sources")
        diagnostics = decoded.get("diagnostics")
        valid_sources = isinstance(sources, list) and all(
            isinstance(source, dict)
            and all(
                field not in source or isinstance(source[field], str)
                for field in SOURCE_STRING_FIELDS
            )
            for source in sources or []
        )
        valid_diagnostics = (
            isinstance(diagnostics, dict)
            and type(diagnostics.get("elapsed_ms")) is int
            and diagnostics["elapsed_ms"] >= 0
            and type(diagnostics.get("truncated")) is bool
        )
        if (
            decoded.get("tool_name") != go_name
            or decoded.get("session_id") != session_id
            or not isinstance(data, dict)
            or not valid_sources
            or not valid_diagnostics
        ):
            raise WeKnoraAtomicClientError(
                "invalid_response", "knowledge service returned an invalid response"
            )
        if self.clock() >= deadline:
            raise WeKnoraAtomicClientError(
                "timeout", "knowledge service request timed out", retryable=True
            )
        normalized_sources = sources or _derive_sources(go_name, data)
        return {
            "data": data,
            "sources": normalized_sources,
            "diagnostics": diagnostics,
        }


def _first_string(*values: Any) -> str:
    for value in values:
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _source_from_dict(item: Dict[str, Any], parent: Optional[Dict[str, Any]] = None) -> Dict[str, str]:
    parent = parent or {}
    knowledge_id = _first_string(item.get("knowledge_id"), parent.get("knowledge_id"), item.get("document_id"))
    chunk_id = _first_string(item.get("chunk_id"), item.get("id"))
    title = _first_string(
        item.get("title"), item.get("document_name"), item.get("knowledge_title"),
        parent.get("title"), parent.get("document_name"), parent.get("knowledge_title"),
    )
    knowledge_base = _first_string(
        item.get("knowledge_base_name"), item.get("knowledge_base"),
        parent.get("knowledge_base_name"), parent.get("knowledge_base"),
        item.get("knowledge_base_id"), parent.get("knowledge_base_id"),
    )
    source: Dict[str, str] = {}
    if knowledge_id:
        source["knowledge_id"] = knowledge_id
        source["document_id"] = knowledge_id
    if chunk_id:
        source["chunk_id"] = chunk_id
    if title:
        source["title"] = title
        source["document_name"] = title
    if knowledge_base:
        source["knowledge_base"] = knowledge_base
        if _first_string(item.get("knowledge_base_name"), parent.get("knowledge_base_name")):
            source["knowledge_base_name"] = knowledge_base
        else:
            source["knowledge_base_id"] = knowledge_base
    content = _first_string(item.get("content"), item.get("summary"), item.get("text"))
    if content:
        source["content"] = content[:3000]
    source_url = _first_string(item.get("source_url"), item.get("url"))
    if source_url:
        source["source_url"] = source_url
    return source


def _append_source(
    output: list[Dict[str, str]], seen: set[str], item: Any, parent: Optional[Dict[str, Any]] = None,
) -> None:
    if not isinstance(item, dict):
        return
    source = _source_from_dict(item, parent)
    if not (source.get("document_name") or source.get("title")):
        return
    fingerprint = json.dumps(
        {
            "knowledge_id": source.get("knowledge_id", ""),
            "chunk_id": source.get("chunk_id", ""),
            "document_name": source.get("document_name", ""),
            "knowledge_base": source.get("knowledge_base", ""),
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    if fingerprint in seen:
        return
    seen.add(fingerprint)
    output.append(source)


def _derive_sources(tool_name: str, data: Dict[str, Any]) -> list[Dict[str, str]]:
    """Derive citation sources from legacy read-only tool payloads.

    Older WeKnora read-only tool endpoints return rich document/chunk metadata
    inside `data` but leave the top-level `sources` array empty. Hermes needs
    stable sources for final citation validation, so the adapter normalizes the
    common result shapes without changing the WeKnora API contract.
    """
    sources: list[Dict[str, str]] = []
    seen: set[str] = set()

    candidates: list[Any] = []
    for key in ("results", "knowledge_results", "documents", "document_infos", "chunks"):
        value = data.get(key)
        if isinstance(value, list):
            candidates.extend(value)

    if tool_name == "list_knowledge_chunks":
        parent = {
            "knowledge_id": data.get("knowledge_id"),
            "knowledge_title": data.get("knowledge_title"),
            "knowledge_base": data.get("knowledge_base"),
            "knowledge_base_id": data.get("knowledge_base_id"),
        }
        for item in data.get("chunks", []) if isinstance(data.get("chunks"), list) else []:
            _append_source(sources, seen, item, parent)
        return sources

    for item in candidates:
        _append_source(sources, seen, item)
    return sources
