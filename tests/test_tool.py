import json
import os
import asyncio
import unittest
from pathlib import Path
from unittest import mock

from support import load_plugin_module


class FakeContext:
    def __init__(self):
        self.tools = []

    def register_tool(self, **kwargs):
        self.tools.append(kwargs)


class KnowledgeToolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plugin = load_plugin_module("__init__")

    def test_register_exposes_hybrid_tools_and_compatibility_alias(self):
        context = FakeContext()
        self.plugin.register(context)

        names = {tool["name"] for tool in context.tools}
        self.assertEqual({"ask_weknora_agent", "search_company_knowledge"}, names)
        self.assertTrue(all(tool["toolset"] == "weknora-knowledge" for tool in context.tools))
        self.assertTrue(all(tool["is_async"] for tool in context.tools))
        alias = next(tool for tool in context.tools if tool["name"] == "search_company_knowledge")
        properties = alias["schema"]["parameters"]["properties"]
        self.assertEqual({"query", "limit"}, set(properties))

    def test_environment_check_requires_all_settings(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertFalse(self.plugin.check_available())
        with mock.patch.dict(os.environ, {
            "WEKNORA_BASE_URL": "http://weknora",
            "WEKNORA_API_KEY": "secret",
        }, clear=True):
            self.assertFalse(self.plugin.check_available())
            self.assertFalse(self.plugin.check_hybrid_available())
        with mock.patch.dict(os.environ, {
            "WEKNORA_BASE_URL": "http://weknora",
            "WEKNORA_API_KEY": "secret",
            "WEKNORA_AGENT_ID": "agent-1",
            "WEKNORA_AGENT_ROUTE_ENABLED": "true",
        }, clear=True):
            self.assertTrue(self.plugin.check_available())
            self.assertTrue(self.plugin.check_hybrid_available())
            self.assertTrue(self.plugin.route_enabled())
            self.assertTrue(self.plugin.check_agent_route_available())
        with mock.patch.dict(os.environ, {
            "WEKNORA_BASE_URL": "http://weknora",
            "WEKNORA_API_KEY": "secret",
            "WEKNORA_AGENT_ID": "agent-1",
            "WEKNORA_AGENT_ROUTE_ENABLED": "false",
        }, clear=True):
            self.assertFalse(self.plugin.check_agent_route_available())

    def test_agent_timeout_configuration_is_finite_and_bounded(self):
        for value, expected in (("30", 30.0), ("60", 60.0), ("300", 300.0)):
            with self.subTest(value=value):
                self.assertEqual(expected, self.plugin._parse_agent_timeout(value))
        for value in (
            "", "secret-value", "nan", "inf", "-inf", "5", "15", "15.1", "301"
        ):
            with self.subTest(value=value):
                with self.assertRaisesRegex(
                    RuntimeError, "^invalid Agent timeout configuration$"
                ) as caught:
                    self.plugin._parse_agent_timeout(value)
                if value:
                    self.assertNotIn(value, str(caught.exception))

    def test_direct_enterprise_detection_prefers_internal_objects(self):
        self.assertTrue(self.plugin._looks_like_direct_enterprise_question(
            "信息技术部的it架构室是干嘛的？"
        ))
        self.assertTrue(self.plugin._looks_like_direct_enterprise_question(
            "青岛银行信息技术部的IT架构室负责什么？"
        ))
        self.assertTrue(self.plugin._looks_like_direct_enterprise_question(
            "某客户经理岗位的职责是什么？"
        ))
        self.assertTrue(self.plugin._looks_like_direct_enterprise_question(
            "如何开具收入证明"
        ))
        self.assertTrue(self.plugin._looks_like_direct_enterprise_question(
            "我想预约会议室，怎么操作？"
        ))
        self.assertFalse(self.plugin._looks_like_direct_enterprise_question(
            "@任务 帮我写一段信息技术部欢迎语"
        ))
        self.assertFalse(self.plugin._looks_like_direct_enterprise_question(
            "你是什么模型？"
        ))

    def test_invalid_agent_timeout_does_not_construct_runtime(self):
        self.plugin._runtime = None
        with mock.patch.dict(os.environ, {
            "WEKNORA_AGENT_TIMEOUT_SECONDS": "not-a-number-secret",
        }, clear=True), mock.patch.object(
            self.plugin.WeKnoraAgentClient, "from_environment"
        ) as agent, mock.patch.object(self.plugin, "SessionStore") as store:
            with self.assertRaisesRegex(
                RuntimeError, "^invalid Agent timeout configuration$"
            ) as caught:
                self.plugin._get_runtime()
        self.assertNotIn("not-a-number-secret", str(caught.exception))
        agent.assert_not_called()
        store.assert_not_called()
        self.assertIsNone(self.plugin._runtime)

    def test_minimum_agent_timeout_constructs_runtime(self):
        self.plugin._runtime = None
        agent_client = mock.Mock(agent_id="agent-1")
        session_store = mock.Mock()
        try:
            with mock.patch.dict(os.environ, {
                "WEKNORA_AGENT_TIMEOUT_SECONDS": "30",
                "WEKNORA_AGENT_STATE_DB": "/tmp/test-state.db",
            }, clear=True), mock.patch.object(
                self.plugin.WeKnoraAgentClient, "from_environment",
                return_value=agent_client,
            ) as agent_factory, mock.patch.object(
                self.plugin, "SessionStore", return_value=session_store
            ) as store_factory:
                runtime = self.plugin._get_runtime()
            self.assertEqual(30.0, runtime.budget_seconds)
            self.assertIs(session_store, runtime.store)
            agent_factory.assert_called_once_with(timeout=30.0)
            store_factory.assert_called_once_with(Path("/tmp/test-state.db"))
        finally:
            self.plugin._runtime = None

    def test_search_company_knowledge_alias_routes_to_agent(self):
        class Runtime:
            def __init__(self):
                self.calls = []

            def ask(self, session_id, request_id, query):
                self.calls.append((session_id, request_id, query))
                return {
                    "ok": True, "answer_mode": "agent", "text": "agent answer",
                    "sources": [], "tool_events": [], "diagnostics": {},
                }

        original = self.plugin._runtime
        runtime = Runtime()
        self.plugin._runtime = runtime
        try:
            output = asyncio.run(self.plugin.handle_search_company_knowledge(
                {"query": "报销制度是什么", "limit": 8},
                session_id="alias-session", task_id="tool-1",
                turn_id="turn-1", user_task="报销制度是什么",
            ))
        finally:
            self.plugin._runtime = original
        decoded = json.loads(output)
        self.assertEqual("agent", decoded["answer_mode"])
        self.assertEqual("agent answer", decoded["text"])
        self.assertEqual([(
            "alias-session",
            self.plugin._agent_request_id("alias-session", "报销制度是什么"),
            "报销制度是什么",
        )], runtime.calls)

    def test_ask_handler_requires_stable_context_and_records_mode(self):
        class Runtime:
            def __init__(self):
                self.calls = []

            def ask(self, session_id, request_id, query):
                self.calls.append((session_id, request_id, query))
                return {
                    "ok": True, "answer_mode": "agent", "text": query,
                    "sources": [], "tool_events": [], "diagnostics": {},
                }

        original = self.plugin._runtime
        runtime = Runtime()
        self.plugin._runtime = runtime
        try:
            output = asyncio.run(self.plugin.handle_ask_weknora_agent(
                {"query": "制度是什么"},
                session_id="session-1", task_id="tool-1",
                turn_id="turn-1", user_task="制度是什么",
            ))
        finally:
            self.plugin._runtime = original
        decoded = json.loads(output)
        self.assertEqual("agent", decoded["answer_mode"])
        self.assertEqual("制度是什么", decoded["text"])
        self.assertEqual(1, len(runtime.calls))
        self.assertEqual(
            self.plugin._agent_request_id("session-1", "制度是什么"),
            runtime.calls[0][1],
        )
        _, request_id = self.plugin._context_ids({
            "session_id": "session-1", "task_id": "tool-1",
            "turn_id": "turn-1", "user_task": "制度是什么",
        })
        turn_id = self.plugin._turn_key({"user_task": "制度是什么"}, request_id)
        with self.plugin._evidence_lock:
            self.plugin._turn_records.pop(("session-1", turn_id), None)

        fallback_session, fallback_request = self.plugin._context_ids({
            "session_id": "session-1", "task_id": "tool-1",
        })
        self.assertEqual("session-1", fallback_session)
        self.assertEqual(32, len(fallback_request))
        _, second_request = self.plugin._context_ids({
            "session_id": "session-1", "task_id": "tool-2", "user_task": "制度是什么",
        })
        self.assertNotEqual(fallback_request, second_request)

    def test_ask_handler_splits_agent_cache_by_query_and_compacts_payload(self):
        long_answer = "完整回答。" * 3000
        huge_event = "E" * 50000
        huge_chunk = "C" * 5000

        class Runtime:
            def __init__(self):
                self.calls = []

            def ask(self, session_id, request_id, query):
                self.calls.append((session_id, request_id, query))
                return {
                    "ok": True,
                    "answer_mode": "agent",
                    "text": f"answer:{query}\n{long_answer}",
                    "sources": [{
                        "title": "员工手册",
                        "knowledge_base_name": "HR",
                        "chunk_id": "chunk-1",
                        "content": huge_chunk,
                    }],
                    "tool_events": [{"payload": huge_event}],
                    "diagnostics": {"raw": huge_event},
                }

        original = self.plugin._runtime
        runtime = Runtime()
        self.plugin._runtime = runtime
        try:
            first = asyncio.run(self.plugin.handle_ask_weknora_agent(
                {"query": "报销制度是什么"},
                session_id="session-2", task_id="same-task",
                turn_id="turn-a", user_task="报销制度是什么",
            ))
            second = asyncio.run(self.plugin.handle_ask_weknora_agent(
                {"query": "请假制度是什么"},
                session_id="session-2", task_id="same-task",
                turn_id="turn-b", user_task="请假制度是什么",
            ))
        finally:
            self.plugin._runtime = original
            with self.plugin._evidence_lock:
                for key in list(self.plugin._turn_records):
                    if key[0] == "session-2":
                        self.plugin._turn_records.pop(key, None)

        self.assertEqual(2, len(runtime.calls))
        self.assertNotEqual(runtime.calls[0][1], runtime.calls[1][1])
        self.assertEqual("报销制度是什么", runtime.calls[0][2])
        self.assertEqual("请假制度是什么", runtime.calls[1][2])
        self.assertEqual(
            self.plugin._agent_request_id("session-2", "报销制度是什么"),
            runtime.calls[0][1],
        )
        self.assertEqual(
            self.plugin._agent_request_id("session-2", "请假制度是什么"),
            runtime.calls[1][1],
        )

        first_payload = json.loads(first)
        second_payload = json.loads(second)
        self.assertEqual(f"answer:报销制度是什么\n{long_answer}", first_payload["text"])
        self.assertEqual(f"answer:请假制度是什么\n{long_answer}", second_payload["text"])
        self.assertNotIn(huge_event, first)
        self.assertNotIn(huge_chunk, first)
        self.assertIn(long_answer, first)
        self.assertLess(len(first), len(long_answer) + 12000)
        self.assertEqual(1, first_payload["diagnostics"]["omitted_tool_events"])
        self.assertLessEqual(len(first_payload["sources"][0]["content"]), 330)

    def test_ask_handler_reuses_agent_cache_id_for_same_query_across_turns(self):
        class Runtime:
            def __init__(self):
                self.calls = []

            def ask(self, session_id, request_id, query):
                self.calls.append((session_id, request_id, query))
                return {
                    "ok": True, "answer_mode": "agent", "text": query,
                    "sources": [], "tool_events": [], "diagnostics": {},
                }

        original = self.plugin._runtime
        runtime = Runtime()
        self.plugin._runtime = runtime
        try:
            asyncio.run(self.plugin.handle_ask_weknora_agent(
                {"query": "年假怎么算"},
                session_id="session-3", task_id="same-task",
                turn_id="turn-a", user_task="年假怎么算",
            ))
            asyncio.run(self.plugin.handle_ask_weknora_agent(
                {"query": "年假怎么算"},
                session_id="session-3", task_id="same-task",
                turn_id="turn-b", user_task="年假怎么算",
            ))
        finally:
            self.plugin._runtime = original
            with self.plugin._evidence_lock:
                for key in list(self.plugin._turn_records):
                    if key[0] == "session-3":
                        self.plugin._turn_records.pop(key, None)

        self.assertEqual(2, len(runtime.calls))
        self.assertEqual(runtime.calls[0][1], runtime.calls[1][1])
        self.assertEqual(
            self.plugin._agent_request_id("session-3", "年假怎么算"),
            runtime.calls[0][1],
        )


if __name__ == "__main__":
    unittest.main()
