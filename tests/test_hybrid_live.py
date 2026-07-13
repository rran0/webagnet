"""Opt-in contract checks against a real WeKnora deployment."""

import os
from pathlib import Path
import tempfile
import unittest
import uuid

try:
    from .support import load_plugin_module
except ImportError:
    from support import load_plugin_module


def _cleanup_created_session(store, hermes_session_id, agent):
    """Delete only the WeKnora session mapped to this test's random identity."""
    try:
        mapping = store.get_mapping(hermes_session_id)
    except Exception:
        return
    if mapping is None:
        return
    try:
        agent.delete_session(mapping.weknora_session_id)
    except Exception:
        pass


@unittest.skipUnless(
    os.getenv("RUN_HERMES_WEKNORA_LIVE_TESTS") == "1",
    "hybrid WeKnora live tests disabled",
)
class HybridWeKnoraLiveTests(unittest.TestCase):
    def test_agent_conversation_and_all_read_only_endpoints(self):
        agent_m = load_plugin_module("agent_client")
        atomic_m = load_plugin_module("atomic_client")
        store_m = load_plugin_module("session_store")
        orch_m = load_plugin_module("orchestrator")
        required = (
            "WEKNORA_BASE_URL",
            "WEKNORA_API_KEY",
            "WEKNORA_AGENT_ID",
            "WEKNORA_KNOWLEDGE_BASE_IDS",
        )
        self.assertTrue(all(os.getenv(name, "").strip() for name in required))

        agent = agent_m.WeKnoraAgentClient.from_environment()
        atomic = atomic_m.WeKnoraAtomicClient.from_environment()
        with tempfile.TemporaryDirectory() as temp:
            store = store_m.SessionStore(Path(temp) / "live-state.db")
            orchestrator = orch_m.KnowledgeOrchestrator(store, agent, atomic)
            hermes_session = "live-" + uuid.uuid4().hex
            try:
                first = orchestrator.ask(
                    hermes_session, "live-turn-1", "请简要说明你能查询的企业知识范围。"
                )
                self.assertTrue(first.get("ok"))
                self.assertEqual("agent", first.get("answer_mode"))
                mapping = store.get_mapping(hermes_session)
                self.assertIsNotNone(mapping)
                created_session = mapping.weknora_session_id

                second = orchestrator.ask(
                    hermes_session, "live-turn-2", "请基于上一轮再给出一句使用建议。"
                )
                self.assertTrue(second.get("ok"))
                self.assertEqual("agent", second.get("answer_mode"))
                self.assertEqual(created_session, store.get_mapping(hermes_session).weknora_session_id)

                search = orchestrator.execute_atomic(
                    hermes_session,
                    "live-atomic-search",
                    "weknora_knowledge_search",
                    {"queries": ["员工制度"]},
                )
                self.assertTrue(search.get("ok"), msg="weknora_knowledge_search contract failed")
                self.assertEqual("atomic", search.get("answer_mode"))
                results = search.get("data", {}).get("results", [])
                self.assertTrue(results, msg="live search returned no document to validate detail tools")
                knowledge_id = results[0].get("knowledge_id")
                self.assertTrue(knowledge_id)
                knowledge_base_ids = [
                    item.strip()
                    for item in os.environ["WEKNORA_KNOWLEDGE_BASE_IDS"].split(",")
                    if item.strip()
                ]

                cases = {
                    "weknora_grep_chunks": {"queries": ["员工|employee"], "limit": 1},
                    "weknora_list_knowledge_chunks": {"knowledge_id": knowledge_id, "limit": 1, "offset": 0},
                    "weknora_get_document_info": {"knowledge_ids": [knowledge_id]},
                    "weknora_query_knowledge_graph": {"knowledge_base_ids": knowledge_base_ids, "query": "live contract"},
                }
                for index, (tool_name, arguments) in enumerate(cases.items(), start=1):
                    result = orchestrator.execute_atomic(
                        hermes_session, f"live-atomic-{index}", tool_name, arguments
                    )
                    self.assertTrue(result.get("ok"), msg=f"{tool_name} contract failed")
                    self.assertEqual("atomic", result.get("answer_mode"))
            finally:
                # Re-read after every failure point: create may have committed
                # its mapping before a later Agent call failed.
                _cleanup_created_session(store, hermes_session, agent)


if __name__ == "__main__":
    unittest.main()
