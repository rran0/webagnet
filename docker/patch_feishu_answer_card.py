"""Patch Hermes Feishu final answers to use interactive markdown cards.

The pinned Hermes release can send normal Feishu text/post messages, but its
post `md` elements do not render the enterprise answer Markdown the same way as
Feishu interactive cards. We patch the image at build time so final assistant
answers can be delivered as cards while progress, approvals, media, and normal
short messages keep the upstream path.
"""

from pathlib import Path


ADAPTER = Path("/opt/hermes/plugins/platforms/feishu/adapter.py")
PATCH_MARKER = "# BEGIN WEKNORA ANSWER CARD PATCH"

HELPERS = r'''

# BEGIN WEKNORA ANSWER CARD PATCH
_WEKNORA_CARD_MARKDOWN_RE = re.compile(
    r"(^#{1,6}\s)|(\*\*[^*\n].+?\*\*)|(^\s*[-*]\s)|(^\s*\d+\.\s)|(^\s*---+\s*$)",
    re.MULTILINE,
)


def _weknora_should_send_answer_card(content: str, metadata: Optional[Dict[str, Any]]) -> bool:
    if os.environ.get("FEISHU_ANSWER_CARD_ENABLED", "true").strip().lower() not in {"1", "true", "yes", "on"}:
        return False
    if isinstance(metadata, dict) and metadata.get("expect_edits"):
        return False
    text = content or ""
    if len(text.strip()) < 80:
        return False
    if "[Feishu]" in text or "Command Approval Required" in text:
        return False
    enterprise_hint = any(token in text for token in ("来源：", "企业知识", "专业序列", "公司规定", "制度", "知识库"))
    return enterprise_hint and bool(_WEKNORA_CARD_MARKDOWN_RE.search(text))


def _weknora_extract_explicit_intent(content: str) -> tuple[str, str]:
    text = (content or "").strip()
    if not text:
        return "", ""
    match = re.match(r"^(?:[@#]知识检索)\s*[:：]?\s+(.+?)\s*$", text, re.IGNORECASE | re.DOTALL)
    if match:
        return "knowledge", match.group(1).strip()
    match = re.match(r"^知识检索\s*[:：]\s*(.+?)\s*$", text, re.IGNORECASE | re.DOTALL)
    if match:
        return "knowledge", match.group(1).strip()
    match = re.match(r"^(?:[@#]任务)\s*[:：]?\s+(.+?)\s*$", text, re.IGNORECASE | re.DOTALL)
    if match:
        return "general", match.group(1).strip()
    match = re.match(r"^任务\s*[:：]\s*(.+?)\s*$", text, re.IGNORECASE | re.DOTALL)
    if match:
        return "general", match.group(1).strip()
    return "", text


def _weknora_rewrite_inbound_intent(content: str) -> str:
    intent, query = _weknora_extract_explicit_intent(content)
    if intent == "knowledge" and query:
        return (
            "ROUTING OVERRIDE: This Feishu message explicitly requests enterprise knowledge search. "
            "You MUST call the tool ask_weknora_agent exactly once with this query, then answer from that tool result without rewriting unsupported claims. "
            f"Query: {query}"
        )
    if intent == "general" and query:
        return (
            "ROUTING OVERRIDE: This Feishu message explicitly requests a general Hermes task. "
            "Do not force WeKnora Agent routing unless the user later asks for enterprise knowledge search. "
            f"Task: {query}"
        )
    return content


def _weknora_card_title(content: str) -> str:
    for raw in (content or "").splitlines():
        line = raw.strip()
        if line.startswith("#"):
            title = line.lstrip("#").strip()
            return title[:60] or "企业知识回答"
    return "企业知识回答"


def _weknora_split_markdown_table_row(line: str) -> list[str]:
    stripped = line.strip()
    if not stripped.startswith("|") or not stripped.endswith("|"):
        return []
    return [cell.strip() for cell in stripped.strip("|").split("|")]


def _weknora_is_markdown_table_separator(line: str) -> bool:
    cells = _weknora_split_markdown_table_row(line)
    return bool(cells) and all(re.fullmatch(r":?-{3,}:?", cell.replace(" ", "")) for cell in cells)


def _weknora_table_rows_to_lines(rows: list[str]) -> list[str]:
    if len(rows) < 2 or not _weknora_is_markdown_table_separator(rows[1]):
        return rows
    headers = _weknora_split_markdown_table_row(rows[0])
    converted: list[str] = []
    for row in rows[2:]:
        values = _weknora_split_markdown_table_row(row)
        if not values:
            continue
        pairs = []
        for index, value in enumerate(values):
            header = headers[index] if index < len(headers) and headers[index] else f"列{index + 1}"
            pairs.append(f"{header}：{value}")
        converted.append("- " + "；".join(pairs))
    return converted or rows


def _weknora_convert_markdown_tables(content: str) -> str:
    lines = (content or "").splitlines()
    output: list[str] = []
    index = 0
    while index < len(lines):
        if (
            index + 1 < len(lines)
            and _weknora_split_markdown_table_row(lines[index])
            and _weknora_is_markdown_table_separator(lines[index + 1])
        ):
            table: list[str] = []
            while index < len(lines) and _weknora_split_markdown_table_row(lines[index]):
                table.append(lines[index])
                index += 1
            output.extend(_weknora_table_rows_to_lines(table))
            continue
        output.append(lines[index])
        index += 1
    return "\n".join(output)


def _weknora_normalize_card_markdown(content: str) -> str:
    text = _weknora_convert_markdown_tables(content or "")
    lines = []
    in_code_block = False
    for raw in text.splitlines():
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
        heading = re.match(r"^\s{0,3}#{1,6}\s+(.+?)\s*$", raw)
        if heading:
            lines.append(f"**{heading.group(1).strip()}**")
        else:
            lines.append(raw)
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _weknora_build_answer_card(content: str) -> str:
    title = _weknora_card_title(content)
    body = _weknora_normalize_card_markdown(content)
    return json.dumps(
        {
            "config": {"wide_screen_mode": True},
            "header": {
                "template": "blue",
                "title": {"tag": "plain_text", "content": title},
            },
            "elements": [
                {"tag": "markdown", "content": body},
            ],
        },
        ensure_ascii=False,
    )
# END WEKNORA ANSWER CARD PATCH
'''

SEND_BRANCH = '''\
                if _weknora_should_send_answer_card(chunk, metadata):
                    response = await self._feishu_send_with_retry(
                        chat_id=chat_id,
                        msg_type="interactive",
                        payload=_weknora_build_answer_card(chunk),
                        reply_to=reply_to,
                        metadata=metadata,
                    )
                    last_response = response
                    continue
'''

INBOUND_REWRITE = '''\
        if inbound_type == MessageType.TEXT:
            text = _weknora_rewrite_inbound_intent(text)
'''


def main() -> None:
    source = ADAPTER.read_text(encoding="utf-8")
    if PATCH_MARKER in source:
        return

    helper_anchor = "# ---------------------------------------------------------------------------\n# Media type sets and upload constants\n# ---------------------------------------------------------------------------"
    if helper_anchor not in source:
        raise RuntimeError("Feishu adapter helper anchor not found")
    source = source.replace(helper_anchor, HELPERS + "\n\n" + helper_anchor, 1)

    send_anchor = "            for chunk in chunks:\n                msg_type, payload = self._build_outbound_payload(chunk)\n"
    if send_anchor not in source:
        raise RuntimeError("Feishu adapter send anchor not found")
    source = source.replace(
        send_anchor,
        "            for chunk in chunks:\n" + SEND_BRANCH + "                msg_type, payload = self._build_outbound_payload(chunk)\n",
        1,
    )

    inbound_anchor = "        normalized = MessageEvent(\n            text=text,\n"
    if inbound_anchor not in source:
        raise RuntimeError("Feishu adapter inbound anchor not found")
    source = source.replace(
        inbound_anchor,
        INBOUND_REWRITE + "        normalized = MessageEvent(\n            text=text,\n",
        1,
    )

    ADAPTER.write_text(source, encoding="utf-8")


if __name__ == "__main__":
    main()
