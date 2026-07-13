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


def _weknora_should_send_progress_card(content: str, metadata: Optional[Dict[str, Any]]) -> bool:
    if os.environ.get("FEISHU_PROGRESS_CARD_ENABLED", "true").strip().lower() not in {"1", "true", "yes", "on"}:
        return False
    if isinstance(metadata, dict) and metadata.get("expect_edits"):
        return False
    text = (content or "").strip()
    return bool(re.match(r"^📚\s*(?:search_company_knowledge|ask_weknora_agent)\s*:", text))


_WEKNORA_ENTERPRISE_HINTS = (
    "规定", "制度", "流程", "办法", "细则", "要求", "标准", "政策",
    "人力", "员工", "入职", "请假", "考勤", "绩效", "考核", "晋升",
    "专业序列", "管理序列", "高级评聘", "评聘", "聘任", "续聘",
    "任职", "职数", "资格", "薪酬", "福利", "报销", "审批", "业务",
    "产品", "知识库", "文档", "手册",
    "policy", "process", "hr", "employee", "assessment", "promotion",
)


_WEKNORA_INTERNAL_BANK_ANCHOR_RE = re.compile(
    r"(?:青岛银行|本行|我行|总行|分行|支行|子公司)",
    re.IGNORECASE,
)
_WEKNORA_INTERNAL_OBJECT_RE = re.compile(
    r"(?:[\u4e00-\u9fffA-Za-z0-9（）()]{2,40}"
    r"(?:部|室|中心|团队|小组|委员会|办公室|条线|序列|岗位|职位|职级|部门))",
    re.IGNORECASE,
)
_WEKNORA_INTERNAL_ARTIFACT_RE = re.compile(
    r"(?:[\u4e00-\u9fffA-Za-z0-9（）()《》]{2,80}"
    r"(?:制度|流程|办法|细则|规定|标准|政策|手册|指南|通知))",
    re.IGNORECASE,
)
_WEKNORA_QUESTION_OR_EXPLAIN_INTENT_RE = re.compile(
    r"(?:[？?]|吗|么|如何|怎么|怎样|什么|干嘛|做什么|职责|负责|作用|"
    r"流程|要求|标准|在哪|在哪里|多少|能不能|可不可以|是否)",
    re.IGNORECASE,
)
_WEKNORA_EMPLOYEE_SERVICE_REQUEST_RE = re.compile(
    r"(?:如何|怎么|怎样|在哪|在哪里|能不能|可不可以|是否|想要|我想|需要|"
    r"办理|申请|预约|开具|查询|查看|提交|发起|领取|报销|请假|证明|权限|账号|系统)",
    re.IGNORECASE,
)


def _weknora_looks_like_enterprise_query(content: str) -> bool:
    text = (content or "").strip()
    if not text or "force_atomic" in text.lower() or "原子工具" in text:
        return False
    if _WEKNORA_INTERNAL_ARTIFACT_RE.search(text):
        return True
    if _WEKNORA_QUESTION_OR_EXPLAIN_INTENT_RE.search(text) and (
        _WEKNORA_INTERNAL_BANK_ANCHOR_RE.search(text)
        or _WEKNORA_INTERNAL_OBJECT_RE.search(text)
    ):
        return True
    if _WEKNORA_EMPLOYEE_SERVICE_REQUEST_RE.search(text):
        return True
    normalized = text.lower()
    return any(hint.lower() in normalized for hint in _WEKNORA_ENTERPRISE_HINTS)


def _weknora_build_progress_card(content: str) -> str:
    query = ""
    match = re.search(r":\s*[\"“]?(.+?)[\"”]?\s*$", content or "", re.DOTALL)
    if match:
        query = match.group(1).strip()
    if len(query) > 80:
        query = query[:77].rstrip() + "..."
    query_line = f"\n\n问题：{query}" if query else ""
    body = (
        "**企业知识检索中**\n\n"
        "●●●○  正在整理答案与校验来源\n\n"
        "1. ✓ 理解问题\n"
        "2. ✓ 检索企业知识\n"
        "3. ● 整理答案\n"
        "4. ○ 校验来源"
        f"{query_line}"
    )
    return json.dumps(
        {
            "config": {"wide_screen_mode": True},
            "header": {
                "template": "turquoise",
                "title": {"tag": "plain_text", "content": "企业知识检索中"},
            },
            "elements": [{"tag": "markdown", "content": body}],
        },
        ensure_ascii=False,
    )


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


def _weknora_progress_query_from_inbound(content: str) -> str:
    intent, query = _weknora_extract_explicit_intent(content)
    if intent == "knowledge":
        return query
    if intent == "general":
        return ""
    text = (content or "").strip()
    return text if _weknora_looks_like_enterprise_query(text) else ""


def _weknora_read_named_value(value: Any, names: tuple[str, ...]) -> Any:
    if isinstance(value, dict):
        for name in names:
            if value.get(name):
                return value.get(name)
        return None
    for name in names:
        try:
            candidate = getattr(value, name)
        except Exception:
            candidate = None
        if candidate:
            return candidate
    return None


def _weknora_find_inbound_value(scope: Dict[str, Any], names: tuple[str, ...]) -> Any:
    seen: set[int] = set()

    def visit(value: Any, depth: int = 0) -> Any:
        if depth > 4 or value is None or isinstance(value, (str, bytes, int, float, bool)):
            return None
        marker = id(value)
        if marker in seen:
            return None
        seen.add(marker)
        direct = _weknora_read_named_value(value, names)
        if direct:
            return direct
        if isinstance(value, dict):
            children = value.values()
        else:
            children = []
            for attr in ("event", "message", "data", "body", "header", "sender"):
                try:
                    child = getattr(value, attr)
                except Exception:
                    child = None
                if child is not None:
                    children.append(child)
        for child in children:
            found = visit(child, depth + 1)
            if found:
                return found
        return None

    direct = _weknora_read_named_value(scope, names)
    if direct:
        return direct
    for value in scope.values():
        found = visit(value)
        if found:
            return found
    return None


async def _weknora_maybe_send_inbound_progress(adapter: Any, scope: Dict[str, Any], content: str) -> None:
    if os.environ.get("FEISHU_PROGRESS_CARD_ENABLED", "true").strip().lower() not in {"1", "true", "yes", "on"}:
        return
    query = _weknora_progress_query_from_inbound(content)
    if not query:
        return
    chat_id = _weknora_find_inbound_value(
        scope, ("chat_id", "open_chat_id", "chatId", "openChatId")
    )
    if not chat_id:
        return
    reply_to = _weknora_find_inbound_value(
        scope, ("message_id", "open_message_id", "messageId", "openMessageId")
    )
    try:
        await adapter._feishu_send_with_retry(
            chat_id=str(chat_id),
            msg_type="interactive",
            payload=_weknora_build_progress_card(f'📚 ask_weknora_agent: "{query}"'),
            reply_to=str(reply_to) if reply_to else None,
            metadata={"weknora_progress": True},
        )
    except Exception:
        pass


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
    if intent == "" and _weknora_looks_like_enterprise_query(query):
        return (
            "ROUTING OVERRIDE: This Feishu message is an enterprise knowledge question. "
            "You MUST call the tool ask_weknora_agent exactly once with this query verbatim; do not rewrite, summarize, expand, or keyword-optimize the query before the tool call. "
            "After the tool succeeds, answer only from that tool result without rewriting unsupported claims. "
            f"Query: {query}"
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
                if _weknora_should_send_progress_card(chunk, metadata):
                    response = await self._feishu_send_with_retry(
                        chat_id=chat_id,
                        msg_type="interactive",
                        payload=_weknora_build_progress_card(chunk),
                        reply_to=reply_to,
                        metadata=metadata,
                    )
                    last_response = response
                    continue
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
            await _weknora_maybe_send_inbound_progress(self, locals(), text)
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
    inbound_scope = source.find("async def _process_inbound_message")
    inbound_position = source.find(inbound_anchor, inbound_scope if inbound_scope >= 0 else 0)
    if inbound_scope < 0 or inbound_position < 0:
        raise RuntimeError("Feishu adapter inbound anchor not found")
    source = (
        source[:inbound_position]
        + INBOUND_REWRITE
        + source[inbound_position:]
    )

    ADAPTER.write_text(source, encoding="utf-8")


if __name__ == "__main__":
    main()
