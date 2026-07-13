from pathlib import Path
import asyncio
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]


class ImageContractTests(unittest.TestCase):
    def test_dockerfile_pins_release_and_installs_overlay(self) -> None:
        dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")

        self.assertIn("ARG HERMES_IMAGE=nousresearch/hermes-agent:v2026.7.1", dockerfile)
        self.assertIn("FROM ${HERMES_IMAGE}", dockerfile)
        self.assertNotIn("latest", dockerfile)
        self.assertIn("COPY plugins/", dockerfile)
        self.assertIn("COPY scripts/", dockerfile)
        self.assertIn("COPY skills/", dockerfile)
        self.assertIn("patch_feishu_answer_card.py", dockerfile)
        self.assertIn("RUN python /opt/hermes-overlay/patch_feishu_answer_card.py", dockerfile)

    def test_feishu_answer_card_patch_is_baked_into_image(self) -> None:
        patch = (ROOT / "docker" / "patch_feishu_answer_card.py").read_text(
            encoding="utf-8"
        )

        self.assertIn("_weknora_should_send_answer_card", patch)
        self.assertIn("_weknora_should_send_progress_card", patch)
        self.assertIn("_weknora_maybe_send_inbound_progress", patch)
        self.assertIn("FEISHU_PROGRESS_CARD_ENABLED", patch)
        self.assertIn('msg_type="interactive"', patch)
        self.assertIn('"tag": "markdown"', patch)
        self.assertIn('metadata.get("expect_edits")', patch)

    def test_feishu_answer_card_patch_produces_valid_python(self) -> None:
        import importlib.util

        patch_path = ROOT / "docker" / "patch_feishu_answer_card.py"
        spec = importlib.util.spec_from_file_location("patch_feishu_answer_card_test", patch_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        source = '''\
import json
import os
import re
from typing import Any, Dict, Optional

# ---------------------------------------------------------------------------
# Regex patterns
# ---------------------------------------------------------------------------
_POST_CONTENT_INVALID_RE = re.compile("x")

# ---------------------------------------------------------------------------
# Media type sets and upload constants
# ---------------------------------------------------------------------------

class FeishuAdapter:
    async def _feishu_send_with_retry(self, **kwargs):
        return object()

    async def _process_inbound_message(self):
        text = "@知识检索 高级评聘的完整流程"
        inbound_type = MessageType.TEXT
        normalized = MessageEvent(
            text=text,
        )
        return normalized

    async def send(self, chat_id, content, reply_to=None, metadata=None):
        formatted = content
        chunks = [formatted]
        last_response = None
        try:
            for chunk in chunks:
                msg_type, payload = self._build_outbound_payload(chunk)
                response = await self._feishu_send_with_retry(
                    chat_id=chat_id,
                    msg_type=msg_type,
                    payload=payload,
                    reply_to=reply_to,
                    metadata=metadata,
                )
                last_response = response
            return last_response
        except Exception as exc:
            raise
'''
        with tempfile.TemporaryDirectory() as temp:
            adapter = Path(temp) / "adapter.py"
            adapter.write_text(source, encoding="utf-8")
            with mock.patch.object(module, "ADAPTER", adapter):
                module.main()
            patched = adapter.read_text(encoding="utf-8")

        compile(patched, "adapter.py", "exec")
        self.assertIn("if _weknora_should_send_progress_card(chunk, metadata):", patched)
        self.assertIn("if _weknora_should_send_answer_card(chunk, metadata):", patched)
        self.assertIn("await _weknora_maybe_send_inbound_progress(self, locals(), text)", patched)
        self.assertIn('msg_type="interactive"', patched)
        self.assertIn("_weknora_rewrite_inbound_intent(text)", patched)

    def test_feishu_patch_rewrites_explicit_inbound_knowledge_intent(self) -> None:
        import importlib.util
        import types

        patch_path = ROOT / "docker" / "patch_feishu_answer_card.py"
        spec = importlib.util.spec_from_file_location("patch_feishu_answer_card_test", patch_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        source = '''\
import json
import os
import re
from typing import Any, Dict, Optional

# ---------------------------------------------------------------------------
# Media type sets and upload constants
# ---------------------------------------------------------------------------

class MessageType:
    TEXT = "text"

class MessageEvent:
    def __init__(self, text):
        self.text = text

class FeishuAdapter:
    async def _process_inbound_message(self):
        text = "@知识检索 高级评聘的完整流程"
        inbound_type = MessageType.TEXT
        normalized = MessageEvent(
            text=text,
        )
        return normalized

    async def send(self, chat_id, content, reply_to=None, metadata=None):
        formatted = content
        chunks = [formatted]
        last_response = None
        try:
            for chunk in chunks:
                msg_type, payload = self._build_outbound_payload(chunk)
                last_response = payload
            return last_response
        except Exception as exc:
            raise
'''
        with tempfile.TemporaryDirectory() as temp:
            adapter = Path(temp) / "adapter.py"
            adapter.write_text(source, encoding="utf-8")
            with mock.patch.object(module, "ADAPTER", adapter):
                module.main()
            namespace = {}
            exec(adapter.read_text(encoding="utf-8"), namespace)

        result = asyncio.run(namespace["FeishuAdapter"]()._process_inbound_message())
        self.assertIn("ROUTING OVERRIDE", result.text)
        self.assertIn("ask_weknora_agent", result.text)
        self.assertIn("Query: 高级评聘的完整流程", result.text)
        rewritten = namespace["_weknora_rewrite_inbound_intent"]("我想预约会议室，怎么操作？")
        self.assertIn("ROUTING OVERRIDE", rewritten)
        self.assertIn("ask_weknora_agent", rewritten)
        self.assertIn("verbatim", rewritten)
        self.assertIn("Query: 我想预约会议室，怎么操作？", rewritten)
        self.assertNotIn("会议室预约流程 操作指南", rewritten)
        proof = namespace["_weknora_rewrite_inbound_intent"]("如何开具收入证明")
        self.assertIn("ROUTING OVERRIDE", proof)
        self.assertIn("Query: 如何开具收入证明", proof)
        general = namespace["_weknora_rewrite_inbound_intent"]("@任务 帮我写一段会议室预约通知")
        self.assertIn("general Hermes task", general)
        self.assertIn("Task: 帮我写一段会议室预约通知", general)

    def test_feishu_patch_sends_inbound_progress_card_for_enterprise_question(self) -> None:
        import importlib.util

        patch_path = ROOT / "docker" / "patch_feishu_answer_card.py"
        spec = importlib.util.spec_from_file_location("patch_feishu_answer_card_test", patch_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        source = '''\
import json
import os
import re
from typing import Any, Dict, Optional

# ---------------------------------------------------------------------------
# Media type sets and upload constants
# ---------------------------------------------------------------------------

class MessageType:
    TEXT = "text"

class MessageEvent:
    def __init__(self, text):
        self.text = text

class FeishuAdapter:
    def __init__(self):
        self.sent = []

    async def _feishu_send_with_retry(self, **kwargs):
        self.sent.append(kwargs)
        return kwargs

    async def _process_inbound_message(self):
        chat_id = "oc_test"
        message_id = "om_test"
        text = "员工福利都有哪些？有价位标准吗？"
        inbound_type = MessageType.TEXT
        normalized = MessageEvent(
            text=text,
        )
        return normalized

    def _build_outbound_payload(self, chunk):
        return "text", chunk

    async def send(self, chat_id, content, reply_to=None, metadata=None):
        chunks = [content]
        last_response = None
        try:
            for chunk in chunks:
                msg_type, payload = self._build_outbound_payload(chunk)
                response = await self._feishu_send_with_retry(
                    chat_id=chat_id,
                    msg_type=msg_type,
                    payload=payload,
                    reply_to=reply_to,
                    metadata=metadata,
                )
                last_response = response
            return last_response
        except Exception as exc:
            raise
'''
        with tempfile.TemporaryDirectory() as temp:
            adapter = Path(temp) / "adapter.py"
            adapter.write_text(source, encoding="utf-8")
            with mock.patch.object(module, "ADAPTER", adapter):
                module.main()
            namespace = {}
            exec(adapter.read_text(encoding="utf-8"), namespace)

        adapter_instance = namespace["FeishuAdapter"]()
        result = asyncio.run(adapter_instance._process_inbound_message())
        self.assertIn("ROUTING OVERRIDE", result.text)
        self.assertIn("ask_weknora_agent", result.text)
        self.assertIn("Query: 员工福利都有哪些？有价位标准吗？", result.text)
        self.assertEqual(1, len(adapter_instance.sent))
        sent = adapter_instance.sent[0]
        self.assertEqual("oc_test", sent["chat_id"])
        self.assertEqual("om_test", sent["reply_to"])
        self.assertEqual("interactive", sent["msg_type"])
        payload = json.loads(sent["payload"])
        body = payload["elements"][0]["content"]
        self.assertEqual("企业知识检索中", payload["header"]["title"]["content"])
        self.assertIn("●●●○", body)
        self.assertIn("员工福利都有哪些？有价位标准吗？", body)

    def test_feishu_answer_card_normalizes_unsupported_markdown(self) -> None:
        import importlib.util

        patch_path = ROOT / "docker" / "patch_feishu_answer_card.py"
        spec = importlib.util.spec_from_file_location("patch_feishu_answer_card_test", patch_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        source = '''\
import json
import os
import re
from typing import Any, Dict, Optional

# ---------------------------------------------------------------------------
# Media type sets and upload constants
# ---------------------------------------------------------------------------

class MessageType:
    TEXT = "text"


class MessageEvent:
    def __init__(self, *, text):
        self.text = text

class FeishuAdapter:
    async def _feishu_send_with_retry(self, **kwargs):
        return kwargs

    async def _process_inbound_message(self):
        text = "hello"
        inbound_type = MessageType.TEXT
        normalized = MessageEvent(
            text=text,
        )
        return normalized

    async def send(self, chat_id, content, reply_to=None, metadata=None):
        chunks = [content]
        last_response = None
        try:
            for chunk in chunks:
                msg_type, payload = self._build_outbound_payload(chunk)
                response = await self._feishu_send_with_retry(
                    chat_id=chat_id,
                    msg_type=msg_type,
                    payload=payload,
                    reply_to=reply_to,
                    metadata=metadata,
                )
                last_response = response
            return last_response
        except Exception as exc:
            raise

    def normalize(self, inbound_type, text):
        normalized = MessageEvent(
            text=text,
        )
        return normalized
'''
        with tempfile.TemporaryDirectory() as temp:
            adapter = Path(temp) / "adapter.py"
            adapter.write_text(source, encoding="utf-8")
            with mock.patch.object(module, "ADAPTER", adapter):
                module.main()
            namespace = {}
            exec(adapter.read_text(encoding="utf-8"), namespace)

        adapter_instance = namespace["FeishuAdapter"]()
        result = asyncio.run(adapter_instance.send(
            "chat",
            "## 一、专业序列分类\n\n"
            "以下是企业知识内容，来源：制度。该段用于验证飞书卡片会对企业知识回答进行 markdown 兼容转换。\n\n"
            "| 等级 | 积分 |\n"
            "|---|---|\n"
            "| 中级 | 8分 |\n\n"
            "---\n\n"
            "> 以上依据公司制度。",
        ))
        payload = json.loads(result["payload"])
        body = payload["elements"][0]["content"]
        self.assertIn("**一、专业序列分类**", body)
        self.assertIn("- 等级：中级；积分：8分", body)
        self.assertIn("以上依据公司制度。", body)
        self.assertNotIn("## 一、专业序列分类", body)
        self.assertNotIn("| 等级 | 积分 |", body)
        self.assertNotIn("\n---\n", body)
        self.assertNotIn("> 以上依据", body)

    def test_feishu_progress_card_for_enterprise_tool_progress(self) -> None:
        import importlib.util

        patch_path = ROOT / "docker" / "patch_feishu_answer_card.py"
        spec = importlib.util.spec_from_file_location("patch_feishu_answer_card_test", patch_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        source = '''\
import json
import os
import re
from typing import Any, Dict, Optional

# ---------------------------------------------------------------------------
# Media type sets and upload constants
# ---------------------------------------------------------------------------

class MessageType:
    TEXT = "text"


class MessageEvent:
    def __init__(self, *, text):
        self.text = text

class FeishuAdapter:
    async def _feishu_send_with_retry(self, **kwargs):
        return kwargs

    def _build_outbound_payload(self, chunk):
        return "text", chunk

    async def _process_inbound_message(self):
        text = "hello"
        inbound_type = MessageType.TEXT
        normalized = MessageEvent(
            text=text,
        )
        return normalized

    async def send(self, chat_id, content, reply_to=None, metadata=None):
        chunks = [content]
        last_response = None
        try:
            for chunk in chunks:
                msg_type, payload = self._build_outbound_payload(chunk)
                response = await self._feishu_send_with_retry(
                    chat_id=chat_id,
                    msg_type=msg_type,
                    payload=payload,
                    reply_to=reply_to,
                    metadata=metadata,
                )
                last_response = response
            return last_response
        except Exception as exc:
            raise

    def normalize(self, inbound_type, text):
        normalized = MessageEvent(
            text=text,
        )
        return normalized
'''
        with tempfile.TemporaryDirectory() as temp:
            adapter = Path(temp) / "adapter.py"
            adapter.write_text(source, encoding="utf-8")
            with mock.patch.object(module, "ADAPTER", adapter):
                module.main()
            namespace = {}
            exec(adapter.read_text(encoding="utf-8"), namespace)

        adapter_instance = namespace["FeishuAdapter"]()
        result = asyncio.run(adapter_instance.send(
            "chat",
            '📚 search_company_knowledge: "员工福利 福利标准"',
        ))
        payload = json.loads(result["payload"])
        body = payload["elements"][0]["content"]
        self.assertEqual("interactive", result["msg_type"])
        self.assertEqual("企业知识检索中", payload["header"]["title"]["content"])
        self.assertIn("●●●○", body)
        self.assertIn("员工福利 福利标准", body)

        with mock.patch.dict(os.environ, {"FEISHU_PROGRESS_CARD_ENABLED": "false"}):
            disabled = asyncio.run(adapter_instance.send(
                "chat",
                '📚 search_company_knowledge: "员工福利 福利标准"',
            ))
        self.assertEqual("text", disabled["msg_type"])

    def test_compose_has_hardened_gateway_and_persistent_volumes(self) -> None:
        compose = (ROOT / "compose.yaml").read_text(encoding="utf-8")

        self.assertIn("hermes-gateway:", compose)
        self.assertIn("hermes-cleanup:", compose)
        self.assertIn("restart: unless-stopped", compose)
        self.assertIn("read_only: true", compose)
        self.assertIn("no-new-privileges:true", compose)
        self.assertIn('command: ["gateway", "run"]', compose)
        self.assertIn("--payload-retention-hours", compose)
        self.assertIn("--mapping-retention-days", compose)
        self.assertNotIn("network_mode: none", compose)
        self.assertIn("weknora-internal:", compose)
        self.assertIn("hermes-data:", compose)
        self.assertIn("hermes-feedback:", compose)
        self.assertIn("hermes-sessions:", compose)

    def test_config_enables_plugin_and_limits_concurrency(self) -> None:
        config = (ROOT / "config" / "config.yaml").read_text(encoding="utf-8")

        self.assertIn("max_concurrent_sessions: 20", config)
        self.assertIn("- weknora-enterprise-knowledge", config)
        self.assertNotIn("- request-id-tracer", config)
        self.assertIn("memory_enabled: false", config)
        self.assertIn("user_profile_enabled: false", config)

    def test_overlay_installs_enterprise_context_for_hermes(self) -> None:
        overlay = (ROOT / "docker" / "50-enterprise-overlay").read_text(
            encoding="utf-8"
        )
        context = (ROOT / "config" / "agent-context.md").read_text(encoding="utf-8")

        self.assertIn(
            "cp /opt/hermes-overlay/agent-context.md /opt/data/AGENTS.md", overlay
        )
        self.assertIn(
            "cp /opt/hermes-overlay/agent-context.md /opt/data/agent-context.md",
            overlay,
        )
        self.assertIn(
            "chown hermes:hermes /opt/data/config.yaml /opt/data/AGENTS.md "
            "/opt/data/agent-context.md",
            overlay,
        )
        self.assertIn("Pass the user's question through as-is", context)
        self.assertIn("WeKnora Agent text as the authoritative answer", context)
        self.assertIn("[1]", context)

    def test_env_example_contains_names_but_no_live_secrets(self) -> None:
        env_text = (ROOT / ".env.example").read_text(encoding="utf-8")

        required = {
            "FEISHU_APP_ID",
            "FEISHU_APP_SECRET",
            "WEKNORA_BASE_URL",
            "WEKNORA_API_KEY",
            "WEKNORA_AGENT_ID",
            "WEKNORA_AGENT_ROUTE_ENABLED",
            "WEKNORA_AGENT_TIMEOUT_SECONDS",
            "WEKNORA_AGENT_STATE_DB",
            "OPENAI_BASE_URL",
            "OPENAI_API_KEY",
        }
        keys = {
            line.split("=", 1)[0]
            for line in env_text.splitlines()
            if line and not line.startswith("#") and "=" in line
        }

        self.assertLessEqual(required, keys)
        self.assertIn("WEKNORA_AGENT_ROUTE_ENABLED=false", env_text)
        self.assertIn("WEKNORA_AGENT_TIMEOUT_SECONDS=60", env_text)
        self.assertNotIn("WEKNORA_KNOWLEDGE_BASE_IDS", env_text)
        self.assertNotIn("kb-assessment", env_text)
        self.assertNotIn("kb-business", env_text)
        self.assertNotIn("MAX_RETRIES", env_text)
        self.assertNotIn("sk-", env_text)

    def test_agent_route_load_script_skips_without_environment(self) -> None:
        import importlib.util

        script = ROOT / "scripts" / "load_agent_route.py"
        spec = importlib.util.spec_from_file_location("load_agent_route_test", script)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        output = StringIO()
        with mock.patch.dict(os.environ, {}, clear=True), redirect_stdout(output):
            code = module.main([])
        self.assertEqual(2, code)
        report = json.loads(output.getvalue())
        self.assertEqual("not_run", report["status"])


if __name__ == "__main__":
    unittest.main()
