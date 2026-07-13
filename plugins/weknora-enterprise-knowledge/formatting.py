import re
from typing import Any

from .state import number_sources


_WIKI_LINK_RE = re.compile(r"\[\[([^|\]]+)\|([^\]]+)\]\]|\[\[([^\]]+)\]\]")
_KB_TAG_RE = re.compile(r"[\[<]kb\b([^>\]\n]*?)(?:/?>|\])", re.IGNORECASE)
_KB_ATTR_RE = re.compile(r'([A-Za-z_][A-Za-z0-9_-]*)="([^"]*)"')
_INLINE_REFERENCE_RE = re.compile(
    r"(?P<kb>[\[<]kb\b(?P<kb_attrs>[^>\]\n]*?)(?:/?>|\]))"
    r"|(?P<source>\s*\[来源[:：](?P<source_body>[^\]\n]{1,600})\])",
    re.IGNORECASE,
)
_DISPLAY_SOURCE_CITATION_RE = re.compile(r"\[S(\d+)\]")
_WEKNORA_REFERENCE_FOOTER_RE = re.compile(
    r"^\s*(?:\*\*)?(?:参考资料|来源)\s*(?:\*\*)?\s*[:：]\s*"
    r"(?:\[\d+\]\s*)+$"
)


def split_markdown_table_row(line: str) -> list[str]:
    stripped = line.strip()
    if not stripped.startswith("|") or not stripped.endswith("|"):
        return []
    return [cell.strip() for cell in stripped.strip("|").split("|")]


def is_markdown_table_separator(line: str) -> bool:
    cells = split_markdown_table_row(line)
    return bool(cells) and all(re.fullmatch(r":?-{3,}:?", cell.replace(" ", "")) for cell in cells)


def table_rows_to_feishu_lines(rows: list[str]) -> list[str]:
    if len(rows) < 2 or not is_markdown_table_separator(rows[1]):
        return rows
    headers = split_markdown_table_row(rows[0])
    converted: list[str] = []
    for row in rows[2:]:
        values = split_markdown_table_row(row)
        if not values:
            continue
        pairs = []
        for index, value in enumerate(values):
            header = headers[index] if index < len(headers) and headers[index] else f"列{index + 1}"
            pairs.append(f"{header}：{value}")
        converted.append("- " + "；".join(pairs))
    return converted or rows


def convert_markdown_tables_for_feishu(text: str) -> str:
    lines = (text or "").splitlines()
    output: list[str] = []
    index = 0
    while index < len(lines):
        if (
            index + 1 < len(lines)
            and split_markdown_table_row(lines[index])
            and is_markdown_table_separator(lines[index + 1])
        ):
            table: list[str] = []
            while index < len(lines) and split_markdown_table_row(lines[index]):
                table.append(lines[index])
                index += 1
            output.extend(table_rows_to_feishu_lines(table))
            continue
        output.append(lines[index])
        index += 1
    return "\n".join(output)


def convert_markdown_headings_for_feishu(text: str) -> str:
    lines: list[str] = []
    for raw in (text or "").splitlines():
        match = re.match(r"^\s{0,3}(#{1,6})\s+(.+?)\s*$", raw)
        if not match:
            lines.append(raw)
            continue
        heading = match.group(2).strip()
        lines.append(f"**{heading}**")
    return "\n".join(lines)


def normalize_unsupported_feishu_markdown(text: str) -> str:
    lines: list[str] = []
    in_code_block = False
    for raw in (text or "").splitlines():
        stripped = raw.strip()
        if stripped.startswith("```"):
            in_code_block = not in_code_block
            lines.append(raw)
            continue
        if not in_code_block:
            if re.fullmatch(r"-{3,}", stripped):
                continue
            quote = re.match(r"^\s{0,3}>\s?(.*)$", raw)
            if quote:
                lines.append(quote.group(1).strip())
                continue
        lines.append(raw)
    return "\n".join(lines)


def format_weknora_markup_for_feishu(text: str) -> str:
    formatted = _WIKI_LINK_RE.sub(
        lambda match: match.group(2) or match.group(3) or match.group(1),
        text or "",
    )
    formatted = _KB_TAG_RE.sub("", formatted)
    formatted = convert_markdown_tables_for_feishu(formatted)
    formatted = convert_markdown_headings_for_feishu(formatted)
    formatted = normalize_unsupported_feishu_markdown(formatted)
    formatted = re.sub(r"\n{3,}", "\n\n", formatted)
    return formatted.strip()


def format_agent_answer_for_platform(answer: str, platform: str = "") -> str:
    if (platform or "").strip().lower() == "feishu":
        return format_weknora_markup_for_feishu(answer)
    return answer


def looks_like_chunk_identifier(value: str) -> bool:
    candidate = (value or "").strip()
    if not candidate:
        return False
    return bool(re.fullmatch(r"[A-Za-z0-9._:-]{6,80}", candidate))


def document_from_inline_source(value: str) -> str:
    cleaned = re.sub(r"\s+", " ", value or "").strip()
    if not cleaned:
        return ""
    parts = [part.strip() for part in re.split(r"\s+/\s+", cleaned) if part.strip()]
    if len(parts) >= 2 and looks_like_chunk_identifier(parts[-1]):
        return " / ".join(parts[:-1]).strip()
    return cleaned


def source_document(source: dict[str, Any]) -> str:
    return str(
        source.get("document_name")
        or source.get("title")
        or source.get("knowledge_title")
        or source.get("file_name")
        or source.get("filename")
        or source.get("doc_name")
        or source.get("doc")
        or source.get("name")
        or ""
    ).strip()


def source_knowledge_base(source: dict[str, Any]) -> str:
    return str(
        source.get("knowledge_base")
        or source.get("knowledge_base_name")
        or source.get("kb_name")
        or ""
    ).strip()


def source_identity(source: dict[str, Any]) -> str:
    document = source_document(source)
    if document:
        return f"doc:{document}"
    knowledge_base = source_knowledge_base(source)
    return f"kb:{knowledge_base}"


def normalized_document_key(document: str) -> str:
    cleaned = re.sub(r"\.(?:pdf|docx?|xlsx?|pptx?|txt)$", "", document or "", flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip().lower()
    return cleaned


def sources_refer_to_same_document(left: dict[str, Any], right: dict[str, Any]) -> bool:
    left_chunk = str(left.get("chunk_id") or "").strip()
    right_chunk = str(right.get("chunk_id") or "").strip()
    if left_chunk and right_chunk and left_chunk == right_chunk:
        return True
    left_doc = normalized_document_key(source_document(left))
    right_doc = normalized_document_key(source_document(right))
    return bool(left_doc and right_doc and left_doc == right_doc)


def raw_agent_sources(agent_sources: Any) -> list[dict[str, Any]]:
    if not isinstance(agent_sources, list):
        return []
    return [
        dict(item)
        for item in agent_sources
        if isinstance(item, dict) and source_document(item)
    ]


def enrich_source_from_agent_sources(
    source: dict[str, Any], agent_sources: Any
) -> dict[str, Any]:
    normalized = dict(source)
    for candidate in raw_agent_sources(agent_sources):
        if not sources_refer_to_same_document(normalized, candidate):
            continue
        for key in (
            "knowledge_base",
            "knowledge_base_name",
            "kb_name",
            "knowledge_base_id",
            "source_url",
            "url",
        ):
            if not normalized.get(key) and candidate.get(key):
                normalized[key] = candidate[key]
        return normalized
    return normalized


def source_from_kb_attrs(raw_attrs: str) -> dict[str, Any]:
    attrs = dict(_KB_ATTR_RE.findall(raw_attrs or ""))
    document = (
        attrs.get("doc")
        or attrs.get("document_name")
        or attrs.get("title")
        or attrs.get("knowledge_title")
        or ""
    ).strip()
    source: dict[str, Any] = {}
    if document:
        source["title"] = document
    for source_key, attr_names in {
        "chunk_id": ("chunk_id", "chunk"),
        "knowledge_id": ("knowledge_id", "document_id", "doc_id"),
        "knowledge_base_name": ("knowledge_base_name", "knowledge_base", "kb_name"),
        "knowledge_base_id": ("knowledge_base_id", "kb_id"),
    }.items():
        for attr_name in attr_names:
            value = str(attrs.get(attr_name) or "").strip()
            if value:
                source[source_key] = value
                break
    return source


def source_from_inline_source(value: str) -> dict[str, Any]:
    cleaned = re.sub(r"\s+", " ", value or "").strip()
    document = document_from_inline_source(cleaned)
    source: dict[str, Any] = {"title": document} if document else {}
    parts = [part.strip() for part in re.split(r"\s+/\s+", cleaned) if part.strip()]
    if len(parts) >= 2 and looks_like_chunk_identifier(parts[-1]):
        source["chunk_id"] = parts[-1]
    return source


def merge_agent_sources_with_inline(agent_sources: Any) -> tuple[list, dict[str, int]]:
    merged: list[dict[str, Any]] = []
    key_to_index: dict[str, int] = {}
    for source in raw_agent_sources(agent_sources):
        key = source_identity(source)
        if key in key_to_index:
            continue
        merged.append(source)
        key_to_index[key] = len(merged)
    return merged, key_to_index


def append_display_source(
    display_sources: list, key_to_index: dict[str, int], source: dict[str, Any]
) -> int:
    document = source_document(source)
    if not document:
        return 0
    normalized = dict(source)
    key = source_identity(normalized)
    if key in key_to_index:
        return key_to_index[key]
    display_sources.append(normalized)
    index = len(display_sources)
    key_to_index[key] = index
    return index


def replace_agent_inline_references(
    answer: str,
    display_sources: list,
    key_to_index: dict[str, int],
    agent_sources: Any = None,
) -> tuple[str, bool]:
    had_inline_reference = False

    def replace(match: re.Match[str]) -> str:
        nonlocal had_inline_reference
        if match.group("kb"):
            source = source_from_kb_attrs(match.group("kb_attrs") or "")
        else:
            source = source_from_inline_source(match.group("source_body") or "")
        source = enrich_source_from_agent_sources(source, agent_sources)
        index = append_display_source(display_sources, key_to_index, source)
        if not index:
            return ""
        had_inline_reference = True
        return f"[{index}]"

    replaced = _INLINE_REFERENCE_RE.sub(replace, answer or "")
    replaced = re.sub(r"[ \t]+([:：,，.。;；])", r"\1", replaced)
    replaced = re.sub(r"\n{3,}", "\n\n", replaced)
    return replaced.strip(), had_inline_reference


def remove_weknora_reference_footer(text: str) -> str:
    lines = (text or "").splitlines()
    output = [line for line in lines if not _WEKNORA_REFERENCE_FOOTER_RE.match(line)]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(output)).strip()


def display_source_id(citation_id: str, fallback_index: int) -> str:
    match = re.fullmatch(r"S(\d+)", str(citation_id or "").strip())
    return match.group(1) if match else str(fallback_index)


def format_agent_source_list_for_display(sources: Any) -> str:
    if not isinstance(sources, list):
        return ""
    numbered = number_sources(sources)
    lines: list[str] = []
    for index, source in enumerate(numbered, start=1):
        document = source_document(source)
        knowledge_base = source_knowledge_base(source)
        source_url = str(source.get("source_url") or source.get("url") or "").strip()
        if not document:
            continue
        display_id = display_source_id(str(source.get("citation_id") or ""), index)
        metadata = (
            f"{document}，知识库：{knowledge_base}"
            if knowledge_base else document
        )
        if source_url.startswith(("https://", "http://")):
            lines.append(f"- [{display_id}] [{metadata}]({source_url})")
        else:
            lines.append(f"- [{display_id}] {metadata}")
    return "\n".join(lines)


def source_title_aliases(document: str) -> list[str]:
    cleaned = re.sub(r"\.(?:pdf|docx?|xlsx?|pptx?|txt)$", "", document or "", flags=re.IGNORECASE).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    candidates = [cleaned]
    candidates.extend(match.strip() for match in re.findall(r"《([^》]{2,80})》", cleaned))
    without_bank = re.sub(r"^青岛银行", "", cleaned).strip()
    if without_bank:
        candidates.append(without_bank)
    without_notice = re.sub(r"^关于印发", "", cleaned).strip("《》 的通知")
    if without_notice and without_notice != cleaned:
        candidates.append(without_notice)
    normalized: list[str] = []
    seen: set[str] = set()
    for candidate in candidates:
        candidate = re.sub(r"[（(][^）)]{0,40}(?:修订|版|年|月)[^）)]*[）)]", "", candidate).strip()
        candidate = candidate.strip("《》 　")
        if len(candidate) < 4 or candidate in seen:
            continue
        seen.add(candidate)
        normalized.append(candidate)
    return sorted(normalized, key=len, reverse=True)


def already_has_display_ref(text: str, position: int) -> bool:
    return bool(re.match(r"\s*\[\d+\]", text[position:position + 12]))


def insert_refs_by_source_titles(cleaned: str, sources: list) -> tuple[str, bool]:
    inserted_any = False
    result = cleaned
    for index, source in enumerate(number_sources(sources), start=1):
        document = source_document(source)
        display_id = display_source_id(str(source.get("citation_id") or ""), index)
        if not document or not display_id:
            continue
        for alias in source_title_aliases(document):
            match = re.search(re.escape(alias), result)
            if not match:
                continue
            insert_at = match.end()
            if insert_at < len(result) and result[insert_at] in "》」”\"'）)":
                insert_at += 1
            if already_has_display_ref(result, insert_at):
                inserted_any = True
                break
            result = f"{result[:insert_at]}[{display_id}]{result[insert_at:]}"
            inserted_any = True
            break
    return result, inserted_any


def format_authoritative_agent_answer(
    authoritative: str, agent_sources: Any, platform: str = ""
) -> str:
    has_inline_reference = bool(_INLINE_REFERENCE_RE.search(authoritative or ""))
    if has_inline_reference:
        display_sources, key_to_index = [], {}
    else:
        display_sources, key_to_index = merge_agent_sources_with_inline(agent_sources)
    cleaned, had_inline_reference = replace_agent_inline_references(
        authoritative, display_sources, key_to_index, agent_sources
    )
    cleaned = _DISPLAY_SOURCE_CITATION_RE.sub(r"[\1]", cleaned)
    cleaned = format_agent_answer_for_platform(cleaned, platform)
    cleaned = remove_weknora_reference_footer(cleaned)
    formatted = format_agent_source_list_for_display(display_sources)
    if formatted:
        inserted_title_refs = False
        if not had_inline_reference and not _DISPLAY_SOURCE_CITATION_RE.search(authoritative):
            cleaned, inserted_title_refs = insert_refs_by_source_titles(cleaned, display_sources)
        if not had_inline_reference and not inserted_title_refs and not _DISPLAY_SOURCE_CITATION_RE.search(authoritative):
            refs = "".join(
                f"[{display_source_id(str(source.get('citation_id') or ''), index)}]"
                for index, source in enumerate(number_sources(display_sources), start=1)
                if source_document(source)
            )
            if refs:
                cleaned = f"{cleaned.rstrip()}\n\n主要依据见文末来源：{refs}"
        return f"{cleaned.rstrip()}\n\n来源：\n{formatted}"
    if agent_sources or _INLINE_REFERENCE_RE.search(authoritative or ""):
        return f"{cleaned.rstrip()}\n\n部分来源信息暂不可用。"
    return cleaned
