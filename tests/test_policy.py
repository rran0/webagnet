import unittest

from support import load_plugin_module


class ToolPolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.policy = load_plugin_module("policy")

    def test_read_only_knowledge_and_status_are_allowed(self):
        for name in (
            "search_company_knowledge", "ask_weknora_agent", "read_file", "get_status",
        ):
            decision = self.policy.classify_tool(name)
            self.assertEqual(self.policy.Decision.ALLOW, decision.decision)

    def test_direct_weknora_tools_are_denied(self):
        for name in (
            "weknora_knowledge_search", "weknora_grep_chunks",
            "weknora_list_knowledge_chunks", "weknora_get_document_info",
            "weknora_query_knowledge_graph",
        ):
            decision = self.policy.classify_tool(name)
            self.assertEqual(self.policy.Decision.DENY, decision.decision)

    def test_native_side_effect_tools_require_approval(self):
        for name in ("computer_use", "skill_manage", "memory_manage"):
            decision = self.policy.classify_tool(name)
            self.assertEqual(self.policy.Decision.REQUIRE_APPROVAL, decision.decision)
            self.assertTrue(decision.native_approval_supported)

    def test_unconditionally_approvable_shell_is_disabled_in_fixed_runtime(self):
        for name in ("terminal", "write_file", "send_message", "mcp_write_record"):
            decision = self.policy.classify_tool(name)
            self.assertEqual(self.policy.Decision.REQUIRE_APPROVAL, decision.decision)
            self.assertFalse(decision.native_approval_supported)
            self.assertEqual("block", self.policy.enforce_tool_policy(tool_name=name)["action"])

    def test_protected_runtime_resources_are_denied(self):
        for name in ("docker_socket", "credential_read", "session_read_other"):
            self.assertEqual(
                self.policy.Decision.DENY,
                self.policy.classify_tool(name).decision,
            )

    def test_unknown_tools_fail_closed(self):
        result = self.policy.enforce_tool_policy(tool_name="new_unreviewed_tool")
        self.assertEqual("block", result["action"])


if __name__ == "__main__":
    unittest.main()
