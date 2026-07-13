import hashlib
import re
from typing import Any, Dict, Optional


DIRECT_ENTERPRISE_TERMS = (
    "规定", "制度", "流程", "办法", "细则", "要求", "标准", "政策",
    "人力", "员工", "入职", "请假", "考勤", "绩效", "考核", "晋升",
    "专业序列", "管理序列", "高级评聘", "评聘", "聘任", "续聘",
    "任职", "职数", "资格", "薪酬", "福利", "报销", "审批", "业务",
    "产品", "知识库", "文档", "手册",
    "policy", "process", "hr", "employee", "assessment", "promotion",
)
INTERNAL_BANK_ANCHOR_RE = re.compile(
    r"(?:青岛银行|本行|我行|总行|分行|支行|子公司)",
    re.IGNORECASE,
)
INTERNAL_OBJECT_RE = re.compile(
    r"(?:[\u4e00-\u9fffA-Za-z0-9（）()]{2,40}"
    r"(?:部|室|中心|团队|小组|委员会|办公室|条线|序列|岗位|职位|职级|部门))",
    re.IGNORECASE,
)
INTERNAL_ARTIFACT_RE = re.compile(
    r"(?:[\u4e00-\u9fffA-Za-z0-9（）()《》]{2,80}"
    r"(?:制度|流程|办法|细则|规定|标准|政策|手册|指南|通知))",
    re.IGNORECASE,
)
QUESTION_OR_EXPLAIN_INTENT_RE = re.compile(
    r"(?:[？?]|吗|么|如何|怎么|怎样|什么|干嘛|做什么|职责|负责|作用|"
    r"流程|要求|标准|在哪|在哪里|多少|能不能|可不可以|是否)",
    re.IGNORECASE,
)
EMPLOYEE_SERVICE_REQUEST_RE = re.compile(
    r"(?:如何|怎么|怎样|在哪|在哪里|能不能|可不可以|是否|想要|我想|需要|"
    r"办理|申请|预约|开具|查询|查看|提交|发起|领取|报销|请假|证明|权限|账号|系统)",
    re.IGNORECASE,
)
_EXPLICIT_KNOWLEDGE_PREFIX_RE = re.compile(
    r"^\s*(?:(?:[@#]知识检索)\s*[:：]?\s+|知识检索\s*[:：]\s*)(.+?)\s*$",
    re.IGNORECASE | re.DOTALL,
)
_EXPLICIT_GENERAL_PREFIX_RE = re.compile(
    r"^\s*(?:(?:[@#]任务)\s*[:：]?\s+|任务\s*[:：]\s*)(.+?)\s*$",
    re.IGNORECASE | re.DOTALL,
)


def request_id_from_raw(session_id: str, raw_request_id: str) -> str:
    return hashlib.sha256(
        f"{session_id}\0{raw_request_id}".encode("utf-8")
    ).hexdigest()[:32]


def query_hash(query: str) -> str:
    normalized = str(query or "").strip()
    if not normalized:
        return ""
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:32]


def agent_request_id(session_id: str, query: str) -> str:
    query_fingerprint = query_hash(query)
    if not session_id or not query_fingerprint:
        raise ValueError("Hermes session_id and query context are required")
    return request_id_from_raw(session_id, query_fingerprint)


def context_ids(kwargs: Dict[str, Any]) -> tuple[str, str]:
    session_id = str(kwargs.get("session_id") or "").strip()
    raw_request_id = str(
        kwargs.get("turn_id") or kwargs.get("request_id")
        or kwargs.get("message_id") or kwargs.get("event_id")
        or kwargs.get("tool_call_id") or kwargs.get("task_id") or ""
    ).strip()
    if not session_id or not raw_request_id:
        raise ValueError("Hermes session_id and user task context are required")
    return session_id, request_id_from_raw(session_id, raw_request_id)


def turn_key(kwargs: Dict[str, Any], request_id: str) -> str:
    user_task = str(kwargs.get("user_task") or "").strip()
    if not user_task:
        return request_id
    return hashlib.sha256(user_task.encode("utf-8")).hexdigest()[:32]


def looks_like_direct_enterprise_question(text: str) -> bool:
    raw = (text or "").strip()
    normalized = raw.lower()
    if not normalized:
        return False
    if "force_atomic" in normalized or "原子工具" in normalized:
        return False
    explicit_intent, _query = parse_explicit_intent(raw)
    if explicit_intent == "general":
        return False
    if explicit_intent == "knowledge":
        return True
    if INTERNAL_ARTIFACT_RE.search(raw):
        return True
    if QUESTION_OR_EXPLAIN_INTENT_RE.search(raw) and (
        INTERNAL_BANK_ANCHOR_RE.search(raw) or INTERNAL_OBJECT_RE.search(raw)
    ):
        return True
    if EMPLOYEE_SERVICE_REQUEST_RE.search(raw):
        return True
    return any(term.lower() in normalized for term in DIRECT_ENTERPRISE_TERMS)


def parse_explicit_intent(text: str) -> tuple[str, str]:
    value = (text or "").strip()
    if not value:
        return "", ""
    match = _EXPLICIT_KNOWLEDGE_PREFIX_RE.match(value)
    if match:
        return "knowledge", match.group(1).strip()
    match = _EXPLICIT_GENERAL_PREFIX_RE.match(value)
    if match:
        return "general", match.group(1).strip()
    return "", value


def message_to_text(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, dict):
        for key in ("content", "text", "message", "user_message", "query"):
            text = message_to_text(value.get(key))
            if text:
                return text
        return ""
    if isinstance(value, list):
        parts = [message_to_text(item) for item in value]
        return "\n".join(part for part in parts if part).strip()
    return ""


def direct_question_from_kwargs(kwargs: Dict[str, Any]) -> str:
    for key in ("user_task", "user_message", "message", "query", "prompt"):
        text = message_to_text(kwargs.get(key))
        if text:
            return text
    return ""


def explicit_intent_from_context(
    params: Optional[Dict[str, Any]] = None, kwargs: Optional[Dict[str, Any]] = None
) -> tuple[str, str]:
    params = params or {}
    kwargs = kwargs or {}
    candidates = [
        direct_question_from_kwargs(kwargs),
        message_to_text(params.get("query")),
    ]
    queries = params.get("queries")
    if isinstance(queries, list):
        candidates.append(" ".join(str(item).strip() for item in queries if str(item).strip()))
    for candidate in candidates:
        intent, query = parse_explicit_intent(candidate)
        if intent:
            return intent, query
    return "", ""


def query_from_direct_context(params: Dict[str, Any], kwargs: Dict[str, Any]) -> str:
    intent, query = explicit_intent_from_context(params, kwargs)
    if intent and query:
        return query
    direct = direct_question_from_kwargs(kwargs)
    if direct:
        return parse_explicit_intent(direct)[1]
    query = str(params.get("query") or "").strip()
    if query:
        return parse_explicit_intent(query)[1]
    queries = params.get("queries")
    if isinstance(queries, list):
        joined = " ".join(str(item).strip() for item in queries if str(item).strip())
        if joined.strip():
            return joined.strip()
    return ""
