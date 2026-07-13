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
        self.assertEqual({
            "ask_weknora_agent", "search_company_knowledge",
            "weknora_knowledge_search", "weknora_grep_chunks",
            "weknora_list_knowledge_chunks", "weknora_get_document_info",
            "weknora_query_knowledge_graph",
        }, names)
        self.assertTrue(all(tool["toolset"] == "weknora-knowledge" for tool in context.tools))
        self.assertTrue(all(tool["is_async"] for tool in context.tools))
        alias = next(tool for tool in context.tools if tool["name"] == "search_company_knowledge")
        properties = alias["schema"]["parameters"]["properties"]
        self.assertEqual({"query", "limit"}, set(properties))

    def test_handler_returns_numbered_structured_sources(self):
        fake_result = mock.Mock()
        fake_result.results = [
            mock.Mock(to_dict=lambda: {"content": "A", "chunk_id": "c1"}),
            mock.Mock(to_dict=lambda: {"content": "B", "chunk_id": "c2"}),
        ]
        fake_result.query = "leave"
        fake_result.request_id = "req-1"
        fake_result.elapsed_ms = 12
        fake_result.truncated = False
        fake_client = mock.Mock(search=lambda query, limit: fake_result)

        output = self.plugin.run_knowledge_search(
            {"query": "leave", "limit": 5},
            client=fake_client,
        )
        decoded = json.loads(output)

        self.assertEqual("ok", decoded["status"])
        self.assertEqual("S1", decoded["results"][0]["citation_id"])
        self.assertEqual("S2", decoded["results"][1]["citation_id"])

    def test_handler_returns_stable_empty_and_error_statuses(self):
        client_module = load_plugin_module("client")
        empty = mock.Mock(
            results=[], query="missing", request_id="", elapsed_ms=1, truncated=False
        )
        empty_output = json.loads(self.plugin.run_knowledge_search(
            {"query": "missing"}, client=mock.Mock(search=lambda *_args, **_kwargs: empty)
        ))
        self.assertEqual("no_reliable_evidence", empty_output["status"])

        def fail(*_args, **_kwargs):
            raise client_module.WeKnoraClientError(
                "knowledge_service_unavailable", "safe message", retryable=True
            )

        error_output = json.loads(self.plugin.run_knowledge_search(
            {"query": "policy"}, client=mock.Mock(search=fail)
        ))
        self.assertEqual("knowledge_service_unavailable", error_output["status"])
        self.assertNotIn("traceback", error_output)

    def test_environment_check_requires_all_settings(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertFalse(self.plugin.check_available())
        with mock.patch.dict(os.environ, {
            "WEKNORA_BASE_URL": "http://weknora",
            "WEKNORA_API_KEY": "secret",
            "WEKNORA_KNOWLEDGE_BASE_IDS": "kb-1",
        }, clear=True):
            self.assertTrue(self.plugin.check_available())
            self.assertFalse(self.plugin.check_hybrid_available())
        with mock.patch.dict(os.environ, {
            "WEKNORA_BASE_URL": "http://weknora",
            "WEKNORA_API_KEY": "secret",
            "WEKNORA_KNOWLEDGE_BASE_IDS": "kb-1",
            "WEKNORA_AGENT_ID": "agent-1",
            "WEKNORA_AGENT_ROUTE_ENABLED": "true",
        }, clear=True):
            self.assertTrue(self.plugin.check_hybrid_available())
            self.assertTrue(self.plugin.route_enabled())
            self.assertTrue(self.plugin.check_agent_route_available())
        with mock.patch.dict(os.environ, {
            "WEKNORA_BASE_URL": "http://weknora",
            "WEKNORA_API_KEY": "secret",
            "WEKNORA_KNOWLEDGE_BASE_IDS": "kb-1",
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

    def test_invalid_agent_timeout_does_not_construct_runtime(self):
        self.plugin._runtime = None
        with mock.patch.dict(os.environ, {
            "WEKNORA_AGENT_TIMEOUT_SECONDS": "not-a-number-secret",
        }, clear=True), mock.patch.object(
            self.plugin.WeKnoraAgentClient, "from_environment"
        ) as agent, mock.patch.object(
            self.plugin.WeKnoraAtomicClient, "from_environment"
        ) as atomic, mock.patch.object(self.plugin, "SessionStore") as store:
            with self.assertRaisesRegex(
                RuntimeError, "^invalid Agent timeout configuration$"
            ) as caught:
                self.plugin._get_runtime()
        self.assertNotIn("not-a-number-secret", str(caught.exception))
        agent.assert_not_called()
        atomic.assert_not_called()
        store.assert_not_called()
        self.assertIsNone(self.plugin._runtime)

    def test_minimum_agent_timeout_constructs_runtime(self):
        self.plugin._runtime = None
        agent_client = mock.Mock(agent_id="agent-1")
        atomic_client = mock.Mock()
        session_store = mock.Mock()
        try:
            with mock.patch.dict(os.environ, {
                "WEKNORA_AGENT_TIMEOUT_SECONDS": "30",
                "WEKNORA_AGENT_STATE_DB": "/tmp/test-state.db",
            }, clear=True), mock.patch.object(
                self.plugin.WeKnoraAgentClient, "from_environment",
                return_value=agent_client,
            ) as agent_factory, mock.patch.object(
                self.plugin.WeKnoraAtomicClient, "from_environment",
                return_value=atomic_client,
            ) as atomic_factory, mock.patch.object(
                self.plugin, "SessionStore", return_value=session_store
            ) as store_factory:
                runtime = self.plugin._get_runtime()
            self.assertEqual(30.0, runtime.budget_seconds)
            self.assertIs(session_store, runtime.store)
            agent_factory.assert_called_once_with(timeout=30.0)
            atomic_factory.assert_called_once_with()
            store_factory.assert_called_once_with(Path("/tmp/test-state.db"))
        finally:
            self.plugin._runtime = None

    def test_atomic_tool_schemas_match_go_parameter_contracts(self):
        schemas = load_plugin_module("tool_schemas")
        expected = {
            "weknora_knowledge_search": ({"queries", "knowledge_base_ids"}, {"queries"}),
            "weknora_grep_chunks": ({"queries", "knowledge_base_ids", "limit"}, {"queries"}),
            "weknora_list_knowledge_chunks": ({"knowledge_id", "limit", "offset"}, {"knowledge_id"}),
            "weknora_get_document_info": ({"knowledge_ids"}, {"knowledge_ids"}),
            "weknora_query_knowledge_graph": ({"knowledge_base_ids", "query"}, {"knowledge_base_ids", "query"}),
        }
        self.assertEqual(set(expected), set(schemas.ATOMIC_TOOL_SCHEMAS))
        for name, (properties, required) in expected.items():
            with self.subTest(tool=name):
                schema = schemas.ATOMIC_TOOL_SCHEMAS[name]
                parameters = schema["parameters"]
                self.assertEqual(name, schema["name"])
                self.assertEqual(properties, set(parameters["properties"]))
                self.assertEqual(required, set(parameters["required"]))
                self.assertFalse(parameters["additionalProperties"])

        grep_properties = schemas.ATOMIC_TOOL_SCHEMAS["weknora_grep_chunks"]["parameters"]["properties"]
        self.assertNotIn("patterns", grep_properties)
        self.assertNotIn("max_results", grep_properties)
        self.assertNotIn("minItems", grep_properties["knowledge_base_ids"])
        self.assertNotIn("maxItems", grep_properties["knowledge_base_ids"])

        get_ids = schemas.ATOMIC_TOOL_SCHEMAS["weknora_get_document_info"]["parameters"]["properties"]["knowledge_ids"]
        self.assertNotIn("minItems", get_ids)
        self.assertNotIn("maxItems", get_ids)
        graph_properties = schemas.ATOMIC_TOOL_SCHEMAS["weknora_query_knowledge_graph"]["parameters"]["properties"]
        self.assertNotIn("maxItems", graph_properties["knowledge_base_ids"])
        self.assertNotIn("minLength", graph_properties["query"])
        self.assertNotIn("maxLength", graph_properties["query"])

    def test_ask_handler_requires_stable_context_and_records_mode(self):
        class Runtime:
            def ask(self, session_id, request_id, query):
                return {
                    "ok": True, "answer_mode": "agent", "text": query,
                    "sources": [], "tool_events": [], "diagnostics": {},
                }

        original = self.plugin._runtime
        self.plugin._runtime = Runtime()
        try:
            output = asyncio.run(self.plugin.handle_ask_weknora_agent(
                {"query": "制度是什么"},
                session_id="session-1", task_id="tool-1", user_task="制度是什么",
            ))
        finally:
            self.plugin._runtime = original
        decoded = json.loads(output)
        self.assertEqual("agent", decoded["answer_mode"])
        self.assertEqual("制度是什么", decoded["text"])
        _, request_id = self.plugin._context_ids({
            "session_id": "session-1", "task_id": "tool-1", "user_task": "制度是什么",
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


if __name__ == "__main__":
    unittest.main()
