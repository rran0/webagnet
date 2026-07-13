from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List


@dataclass(frozen=True)
class KnowledgeResult:
    chunk_id: str
    content: str
    score: float
    document_id: str
    document_name: str
    knowledge_base_id: str = ""
    knowledge_base: str = ""
    source_url: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class KnowledgeSearchResponse:
    query: str
    results: List[KnowledgeResult]
    request_id: str = ""
    elapsed_ms: int = 0
    truncated: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "results": [item.to_dict() for item in self.results],
            "diagnostics": {
                "request_id": self.request_id,
                "elapsed_ms": self.elapsed_ms,
                "truncated": self.truncated,
            },
        }

