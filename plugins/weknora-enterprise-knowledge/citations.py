import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Set


CITATION_PATTERN = re.compile(r"\[S(\d+)\]")
SOURCE_HEADING_PATTERN = re.compile(
    r"^[ \t]*(?:#{1,6}[ \t]+)?(?:\*\*)?(?:来源|sources)[ \t]*[:：](?:\*\*)?[ \t]*$",
    re.IGNORECASE,
)
SOURCE_ENTRY_PATTERN = re.compile(
    r"^[ \t]*(?:(?:[-*+]|\d+[.)])[ \t]+)?\[S\d+\]",
    re.IGNORECASE,
)
ENTERPRISE_ASSERTION_TERMS = (
    "公司规定", "公司制度", "内部规定", "按照规定", "制度要求", "政策要求",
    "必须", "不得", "应当", "需要走", "办理流程", "审批流程", "报销标准",
    "考核标准", "绩效标准", "试用期为", "薪酬政策", "福利政策", "业务规范",
    "company policy", "hr policy", "must comply", "is required to",
    "performance review standard", "reimbursement policy",
)
STRONG_POLICY_TERMS = (
    "公司规定", "公司制度", "内部规定", "按照规定", "制度要求", "政策要求",
    "company policy", "hr policy",
)
CREATIVE_TEMPLATE_TERMS = ("模板", "示例", "可按需修改", "参考文案", "sample template")
SAFE_FALLBACK = "未找到足够可靠的企业知识依据，暂时无法确认该规定。请联系对应业务负责人核实。"


@dataclass(frozen=True)
class CitationValidation:
    valid: bool
    cited_ids: Set[str]
    unknown_ids: Set[str]
    reason: str = ""


def extract_citation_ids(answer: str) -> Set[str]:
    return {f"S{match}" for match in CITATION_PATTERN.findall(answer or "")}


def _extract_citation_ids_in_order(answer: str) -> List[str]:
    ordered: List[str] = []
    seen: Set[str] = set()
    for match in CITATION_PATTERN.findall(answer or ""):
        citation_id = f"S{match}"
        if citation_id not in seen:
            seen.add(citation_id)
            ordered.append(citation_id)
    return ordered


def _remove_generated_source_sections(answer: str) -> str:
    """Remove exact source-list sections without matching prose using 'sources'."""
    lines = (answer or "").splitlines()
    kept: List[str] = []
    index = 0
    while index < len(lines):
        if not SOURCE_HEADING_PATTERN.fullmatch(lines[index]):
            kept.append(lines[index])
            index += 1
            continue

        index += 1
        while index < len(lines) and (
            not lines[index].strip() or SOURCE_ENTRY_PATTERN.match(lines[index])
        ):
            index += 1
    return "\n".join(kept).rstrip()


def is_enterprise_answer(answer: str) -> bool:
    lowered = (answer or "").lower()
    if any(term.lower() in lowered for term in CREATIVE_TEMPLATE_TERMS) and not any(
        term.lower() in lowered for term in STRONG_POLICY_TERMS
    ):
        return False
    return any(term.lower() in lowered for term in ENTERPRISE_ASSERTION_TERMS)


def validate_answer(
    answer: str,
    sources: Iterable[Dict[str, Any]],
    *,
    enterprise_answer: bool,
) -> CitationValidation:
    available = {
        str(source.get("citation_id") or "")
        for source in sources
        if source.get("citation_id")
    }
    cited = extract_citation_ids(answer)
    unknown = cited - available
    if unknown:
        return CitationValidation(False, cited, unknown, "unknown_citation")
    if enterprise_answer and (not available or not cited):
        return CitationValidation(False, cited, unknown, "missing_evidence")
    return CitationValidation(True, cited, unknown)


def format_source_list(sources: Iterable[Dict[str, Any]]) -> str:
    lines: List[str] = []
    for source in sources:
        citation_id = str(source.get("citation_id") or "").strip()
        document = str(source.get("document_name") or "").strip()
        knowledge_base = str(source.get("knowledge_base") or "").strip()
        source_url = str(source.get("source_url") or "").strip()
        if not citation_id or not document:
            continue
        metadata = " / ".join(part for part in (document, knowledge_base) if part)
        if source_url.startswith(("https://", "http://")):
            lines.append(f"- [{citation_id}] [{metadata}]({source_url})")
        else:
            lines.append(f"- [{citation_id}] {metadata}")
    return "\n".join(lines)


def enforce_evidence(
    answer: str,
    sources: Iterable[Dict[str, Any]],
    *,
    enterprise_answer: bool,
    rewrite: Optional[Callable[[str, List[Dict[str, Any]]], str]] = None,
) -> str:
    source_list = list(sources)
    candidate = _remove_generated_source_sections(answer) if enterprise_answer else answer
    validation = validate_answer(candidate, source_list, enterprise_answer=enterprise_answer)
    if not validation.valid and rewrite is not None:
        candidate = rewrite(candidate, source_list)
        candidate = _remove_generated_source_sections(candidate)
        validation = validate_answer(candidate, source_list, enterprise_answer=enterprise_answer)
    if not validation.valid:
        return SAFE_FALLBACK
    if enterprise_answer:
        sources_by_id = {
            str(source.get("citation_id") or "").strip(): source
            for source in source_list
            if source.get("citation_id")
        }
        used_sources = [
            sources_by_id[citation_id]
            for citation_id in _extract_citation_ids_in_order(candidate)
            if citation_id in sources_by_id
        ]
        formatted = format_source_list(used_sources)
        if formatted:
            candidate = f"{candidate.rstrip()}\n\n来源：\n{formatted}"
    return candidate
