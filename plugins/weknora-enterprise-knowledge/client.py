import json
import os
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from .models import KnowledgeResult, KnowledgeSearchResponse


Transport = Callable[[str, Dict[str, str], Dict[str, Any], float], Tuple[int, Dict[str, str], bytes]]


_GENERIC_QUERY_TERMS = {
    "产品",
    "公司",
    "银行",
    "介绍",
    "信息",
    "内容",
    "资料",
    "文档",
    "详情",
    "流程",
    "制度",
}


class WeKnoraClientError(RuntimeError):
    def __init__(self, code: str, message: str, retryable: bool = False):
        super().__init__(message)
        self.code = code
        self.retryable = retryable


def _default_transport(
    url: str,
    headers: Dict[str, str],
    payload: Dict[str, Any],
    timeout: float,
) -> Tuple[int, Dict[str, str], bytes]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, dict(response.headers.items()), response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, dict(exc.headers.items()), exc.read()


class WeKnoraClient:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        knowledge_base_ids: Iterable[str],
        timeout: float = 10.0,
        max_results: int = 8,
        max_item_chars: int = 4000,
        max_total_chars: int = 16000,
        transport: Optional[Transport] = None,
        sleep: Optional[Callable[[float], None]] = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key.strip()
        self.knowledge_base_ids = [item.strip() for item in knowledge_base_ids if item.strip()]
        self.timeout = timeout
        self.max_results = max(1, max_results)
        self.max_item_chars = max(1, max_item_chars)
        self.max_total_chars = max(1, max_total_chars)
        self.transport = transport or _default_transport
        self.sleep = sleep or time.sleep

        if not self.base_url or not self.api_key or not self.knowledge_base_ids:
            raise ValueError("WeKnora base URL, API key, and knowledge base IDs are required")

    @classmethod
    def from_environment(cls) -> "WeKnoraClient":
        ids = os.getenv("WEKNORA_KNOWLEDGE_BASE_IDS", "").split(",")
        return cls(
            base_url=os.getenv("WEKNORA_BASE_URL", ""),
            api_key=os.getenv("WEKNORA_API_KEY", ""),
            knowledge_base_ids=ids,
        )

    def search(self, query: str, limit: Optional[int] = None) -> KnowledgeSearchResponse:
        query = query.strip()
        if not query:
            raise WeKnoraClientError("invalid_query", "query must not be empty")

        requested_limit = min(max(1, limit or self.max_results), self.max_results)
        payload = {
            "query": query,
            "knowledge_base_ids": list(self.knowledge_base_ids),
        }
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "X-API-Key": self.api_key,
        }

        started = time.monotonic()
        status = 0
        response_headers: Dict[str, str] = {}
        body = b""
        for attempt in range(2):
            try:
                status, response_headers, body = self.transport(
                    f"{self.base_url}/api/v1/knowledge-search",
                    headers,
                    payload,
                    self.timeout,
                )
            except (OSError, TimeoutError) as exc:
                if attempt == 0:
                    self.sleep(0.2)
                    continue
                raise WeKnoraClientError(
                    "knowledge_service_unavailable",
                    "enterprise knowledge service is temporarily unavailable",
                    retryable=True,
                ) from exc

            if status == 429 or 500 <= status < 600:
                if attempt == 0:
                    self.sleep(0.2)
                    continue
                raise WeKnoraClientError(
                    "knowledge_service_unavailable",
                    "enterprise knowledge service is temporarily unavailable",
                    retryable=True,
                )
            break

        if status in (401, 403):
            raise WeKnoraClientError("authentication_failed", "knowledge service authentication failed")
        if status < 200 or status >= 300:
            raise WeKnoraClientError("request_failed", f"knowledge search failed with HTTP {status}")

        try:
            decoded = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise WeKnoraClientError("invalid_response", "knowledge service returned invalid JSON") from exc
        if not isinstance(decoded, dict) or not isinstance(decoded.get("data"), list):
            raise WeKnoraClientError("invalid_response", "knowledge service response is missing data")

        results, truncated = self._normalize_results(decoded["data"], requested_limit)
        results, noise_filtered = self._filter_by_primary_anchor(query, results)
        truncated = truncated or noise_filtered
        request_id = ""
        for key, value in response_headers.items():
            if key.lower() == "x-request-id":
                request_id = str(value)
                break
        elapsed_ms = int((time.monotonic() - started) * 1000)
        return KnowledgeSearchResponse(
            query=query,
            results=results,
            request_id=request_id,
            elapsed_ms=elapsed_ms,
            truncated=truncated,
        )

    @staticmethod
    def _filter_by_primary_anchor(
        query: str,
        results: List[KnowledgeResult],
    ) -> Tuple[List[KnowledgeResult], bool]:
        anchor = next(
            (
                term
                for term in (part.strip().casefold() for part in query.split())
                if len(term) >= 2 and term not in _GENERIC_QUERY_TERMS
            ),
            "",
        )
        if not anchor or not results:
            return results, False

        matched = [
            item
            for item in results
            if anchor in f"{item.document_name} {item.content}".casefold()
        ]
        if not matched:
            return results, False
        return matched, len(matched) < len(results)

    def _normalize_results(
        self,
        raw_results: List[Any],
        limit: int,
    ) -> Tuple[List[KnowledgeResult], bool]:
        normalized: List[KnowledgeResult] = []
        seen = set()
        remaining = self.max_total_chars
        truncated = len(raw_results) > limit

        sortable = [item for item in raw_results if isinstance(item, dict)]
        sortable.sort(key=lambda item: float(item.get("score") or 0), reverse=True)
        for item in sortable:
            chunk_id = str(item.get("id") or "").strip()
            document_id = str(item.get("knowledge_id") or "").strip()
            dedupe_key = chunk_id or (document_id, str(item.get("chunk_index") or ""))
            if not dedupe_key or dedupe_key in seen:
                truncated = True
                continue
            seen.add(dedupe_key)
            if len(normalized) >= limit or remaining <= 0:
                truncated = True
                break

            content = str(item.get("content") or "").strip()
            allowed = min(self.max_item_chars, remaining)
            if len(content) > allowed:
                content = content[:allowed]
                truncated = True
            remaining -= len(content)

            metadata = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
            normalized.append(KnowledgeResult(
                chunk_id=chunk_id,
                content=content,
                score=float(item.get("score") or 0),
                document_id=document_id,
                document_name=str(
                    item.get("knowledge_title")
                    or item.get("knowledge_filename")
                    or document_id
                ),
                knowledge_base_id=str(metadata.get("knowledge_base_id") or item.get("knowledge_base_id") or ""),
                knowledge_base=str(item.get("knowledge_base_name") or metadata.get("knowledge_base_name") or ""),
                source_url=str(item.get("source_url") or metadata.get("source_url") or item.get("knowledge_source") or ""),
                metadata={
                    key: metadata[key]
                    for key in ("page", "section", "source_type")
                    if key in metadata
                },
            ))

        return normalized, truncated
