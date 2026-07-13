import unittest

from support import load_plugin_module


class CitationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.citations = load_plugin_module("citations")
        cls.sources = [
            {
                "citation_id": "S1",
                "document_name": "员工手册",
                "knowledge_base": "人力",
                "source_url": "https://kb.example/handbook",
            },
            {
                "citation_id": "S2",
                "document_name": "考核办法",
                "knowledge_base": "考核",
                "source_url": "",
            },
        ]

    def test_valid_enterprise_answer_gets_source_list(self):
        answer = self.citations.enforce_evidence(
            "公司的试用期规则见员工手册。[S1]",
            self.sources,
            enterprise_answer=True,
        )
        self.assertIn("来源：", answer)
        self.assertIn("[员工手册 / 人力](https://kb.example/handbook)", answer)

    def test_source_list_only_contains_sources_cited_by_answer(self):
        answer = self.citations.enforce_evidence(
            "考核规则见考核办法。[S2]", self.sources, enterprise_answer=True
        )
        self.assertIn("[S2] 考核办法 / 考核", answer)
        self.assertNotIn("[S1]", answer)
        self.assertNotIn("员工手册", answer)

    def test_generated_source_section_is_replaced_from_body_citations(self):
        answer = self.citations.enforce_evidence(
            "考核规则见考核办法。[S2]\n\n"
            "来源：\n"
            "- [S1] 员工手册 / 人力\n"
            "- [S2] 考核办法 / 考核",
            self.sources,
            enterprise_answer=True,
        )
        self.assertEqual(1, answer.count("来源："))
        self.assertIn("[S2] 考核办法 / 考核", answer)
        self.assertNotIn("[S1]", answer)
        self.assertNotIn("员工手册", answer)

    def test_sources_word_in_body_is_not_treated_as_a_source_section(self):
        body = "The policy sources are maintained by HR, as documented here.[S1]"
        answer = self.citations.enforce_evidence(
            body, self.sources, enterprise_answer=True
        )
        self.assertIn(body, answer)
        self.assertIn("来源：", answer)

    def test_unknown_citation_is_blocked(self):
        result = self.citations.enforce_evidence(
            "公司规定如此。[S9]", self.sources, enterprise_answer=True
        )
        self.assertEqual(self.citations.SAFE_FALLBACK, result)

    def test_missing_source_enterprise_conclusion_is_blocked(self):
        result = self.citations.enforce_evidence(
            "公司的请假制度允许这样操作。", [], enterprise_answer=True
        )
        self.assertEqual(self.citations.SAFE_FALLBACK, result)

    def test_rewrite_runs_once_and_must_produce_valid_citation(self):
        calls = []

        def rewrite(_answer, _sources):
            calls.append(True)
            return "两份制度适用范围不同，应并列核对。[S1][S2]"

        result = self.citations.enforce_evidence(
            "制度存在冲突。", self.sources, enterprise_answer=True, rewrite=rewrite
        )
        self.assertEqual(1, len(calls))
        self.assertIn("[S1][S2]", result)

    def test_failed_rewrite_falls_back(self):
        result = self.citations.enforce_evidence(
            "制度结论。",
            self.sources,
            enterprise_answer=True,
            rewrite=lambda *_args: "仍然没有引用",
        )
        self.assertEqual(self.citations.SAFE_FALLBACK, result)

    def test_unknown_citation_is_rewritten_once_and_product_details_survive(self):
        calls = []

        def rewrite(answer, sources):
            calls.append((answer, sources))
            return "票易贴可以线上办理，并支持材料预审。[S2]"

        result = self.citations.enforce_evidence(
            "票易贴可以线上办理，并支持材料预审。[S9]",
            self.sources,
            enterprise_answer=True,
            rewrite=rewrite,
        )
        self.assertEqual(1, len(calls))
        self.assertIn("票易贴可以线上办理，并支持材料预审。[S2]", result)
        self.assertNotIn("[S1]", result)

    def test_non_enterprise_answer_passes_without_sources(self):
        result = self.citations.enforce_evidence(
            "你好，我可以帮助你。", [], enterprise_answer=False
        )
        self.assertEqual("你好，我可以帮助你。", result)

    def test_creative_onboarding_template_is_not_a_policy_assertion(self):
        answer = "# 新员工入职小 Tips\n\n欢迎加入团队！这里是一份可按需修改的模板，必须项请自行补充。"
        self.assertFalse(self.citations.is_enterprise_answer(answer))
        self.assertEqual(
            answer,
            self.citations.enforce_evidence(answer, [], enterprise_answer=False),
        )

    def test_explicit_internal_policy_assertion_requires_evidence(self):
        answer = "按照公司规定，请病假必须走审批流程。"
        self.assertTrue(self.citations.is_enterprise_answer(answer))
        self.assertEqual(
            self.citations.SAFE_FALLBACK,
            self.citations.enforce_evidence(answer, [], enterprise_answer=True),
        )

    def test_plugin_hook_scopes_evidence_to_one_session_and_turn(self):
        plugin = load_plugin_module("__init__")
        payload = {
            "status": "ok",
            "results": [self.sources[0]],
        }
        plugin.capture_knowledge_evidence(
            tool_name="search_company_knowledge",
            result=__import__("json").dumps(payload),
            session_id="employee-a",
        )
        transformed = plugin.enforce_output_citations(
            response_text="按照公司规定，规则见手册。[S1]", session_id="employee-a"
        )
        self.assertIn("来源：", transformed)

        # Evidence is consumed after one final response and cannot leak into
        # another turn or employee session.
        blocked = plugin.enforce_output_citations(
            response_text="按照公司规定，规则见手册。[S1]", session_id="employee-b"
        )
        self.assertEqual(self.citations.SAFE_FALLBACK, blocked)

    def test_plugin_hook_uses_model_rewriter_at_most_once(self):
        plugin = load_plugin_module("__init__")
        payload = {"status": "ok", "results": [self.sources[0]]}
        plugin.capture_knowledge_evidence(
            tool_name="search_company_knowledge",
            result=__import__("json").dumps(payload),
            session_id="rewrite-session",
        )
        calls = []

        class FakeRewriter:
            @classmethod
            def from_environment(cls):
                return cls()

            def rewrite(self, answer, sources):
                calls.append((answer, sources))
                return "票易贴支持线上办理。[S1]"

        original = plugin.CitationRewriter
        plugin.CitationRewriter = FakeRewriter
        try:
            transformed = plugin.enforce_output_citations(
                response_text="票易贴支持线上办理。",
                session_id="rewrite-session",
            )
        finally:
            plugin.CitationRewriter = original

        self.assertEqual(1, len(calls))
        self.assertIn("票易贴支持线上办理。[S1]", transformed)

    def test_agent_mode_uses_authoritative_text_without_rewrite(self):
        plugin = load_plugin_module("__init__")
        authoritative = "WeKnora 的最终结论，引用格式保持不变。[文档A]"
        plugin._remember("agent-session", {
            "ok": True,
            "answer_mode": "agent",
            "text": authoritative,
            "sources": [{"document_name": "文档A"}],
        })

        class ForbiddenRewriter:
            @classmethod
            def from_environment(cls):
                raise AssertionError("Agent mode must not invoke CitationRewriter")

        original = plugin.CitationRewriter
        plugin.CitationRewriter = ForbiddenRewriter
        try:
            transformed = plugin.enforce_output_citations(
                response_text="模型擅自改写的内容", session_id="agent-session"
            )
        finally:
            plugin.CitationRewriter = original

        self.assertTrue(transformed.startswith(authoritative))
        self.assertIn("部分来源信息暂不可用", transformed)
        self.assertNotIn("模型擅自改写", transformed)

    def test_agent_mode_formats_weknora_markdown_for_feishu(self):
        plugin = load_plugin_module("__init__")
        authoritative = (
            "# 专业序列晋升规定\n\n"
            "专业序列分为 **专业技术类**。[[concept/zhuanye-xulie|专业序列]]\n\n"
            "| 等级 | 所需积分 | 绩效要求 |\n"
            "|---|---:|:---|\n"
            "| 12 | 8分 | B及以上 |\n"
            "| 11 | 8分 | B及以上 |\n\n"
            "---\n\n"
            "> 以上依据公司制度。\n\n"
            "中级及以下按积分确定。<kb doc=\"附件5：专业技术类序列中级及以下晋升所需积分和绩效考核结果要求.docx\" chunk_id=\"37db\" kb_id=\"kb-1\" />"
        )
        plugin._remember("agent-feishu", {
            "ok": True,
            "answer_mode": "agent",
            "text": authoritative,
            "sources": [],
        })

        transformed = plugin.enforce_output_citations(
            response_text="draft",
            session_id="agent-feishu",
            platform="feishu",
        )

        self.assertIn("**专业序列晋升规定**", transformed)
        self.assertNotIn("# 专业序列晋升规定", transformed)
        self.assertIn("**专业技术类**", transformed)
        self.assertIn("专业序列", transformed)
        self.assertNotIn("[[concept/zhuanye-xulie|专业序列]]", transformed)
        self.assertNotIn("|---", transformed)
        self.assertNotIn("| 等级 | 所需积分 | 绩效要求 |", transformed)
        self.assertNotIn("\n---\n", transformed)
        self.assertNotIn("> 以上依据", transformed)
        self.assertIn("以上依据公司制度。", transformed)
        self.assertNotIn("<kb doc=", transformed)
        self.assertIn("- 等级：12；所需积分：8分；绩效要求：B及以上", transformed)
        self.assertIn("来源：附件5：专业技术类序列中级及以下晋升所需积分和绩效考核结果要求.docx / 37db", transformed)

    def test_agent_mode_record_is_consumed_and_isolated(self):
        plugin = load_plugin_module("__init__")
        plugin._remember("employee-a", {
            "ok": True, "answer_mode": "agent", "text": "A的答案", "sources": [],
        })
        self.assertEqual(
            "A的答案",
            plugin.enforce_output_citations(response_text="changed", session_id="employee-a"),
        )
        self.assertNotEqual(
            "A的答案",
            plugin.enforce_output_citations(response_text="普通回答", session_id="employee-b"),
        )

    def test_same_session_atomic_tools_merge_into_one_finalizable_turn(self):
        plugin = load_plugin_module("__init__")
        plugin._remember("same-session", {
            "ok": True, "answer_mode": "atomic", "sources": [self.sources[0]],
        }, "turn-hash")
        plugin._remember("same-session", {
            "ok": True, "answer_mode": "atomic", "sources": [self.sources[1]],
        }, "turn-hash")

        result = plugin.enforce_output_citations(
            response_text="按照公司规定，两个来源均适用。[S1][S2]",
            session_id="same-session",
        )
        self.assertIn("[S1]", result)
        self.assertIn("[S2]", result)
        with plugin._evidence_lock:
            self.assertFalse(any(key[0] == "same-session" for key in plugin._turn_records))

    def test_new_same_session_turn_replaces_stale_unfinalized_turn(self):
        plugin = load_plugin_module("__init__")
        plugin._remember("ambiguous", {
            "ok": True, "answer_mode": "atomic", "sources": [self.sources[0]],
        }, "request-1")
        plugin._remember("ambiguous", {
            "ok": True, "answer_mode": "atomic", "sources": [self.sources[1]],
        }, "request-2")
        with plugin._evidence_lock:
            plugin._session_evidence["ambiguous"] = [self.sources[1]]

        result = plugin.enforce_output_citations(
            response_text="按照公司规定，规则见手册。[S2]", session_id="ambiguous"
        )
        self.assertIn("考核办法", result)
        with plugin._evidence_lock:
            self.assertFalse(any(key[0] == "ambiguous" for key in plugin._turn_records))

    def test_atomic_sources_receive_unique_turn_wide_ids(self):
        plugin = load_plugin_module("__init__")
        first = plugin._remember_atomic("source-session", "turn", [{
            "citation_id": "S1", "document_name": "文档一", "content": "A",
        }])
        second = plugin._remember_atomic("source-session", "turn", [{
            "citation_id": "S1", "document_name": "文档二", "content": "B",
        }])
        self.assertEqual("S1", first[0]["citation_id"])
        self.assertEqual("S2", second[0]["citation_id"])
        result = plugin.enforce_output_citations(
            response_text="按照公司规定，两份文档分别说明了要求。[S1][S2]",
            session_id="source-session",
        )
        self.assertIn("文档一", result)
        self.assertIn("文档二", result)

    def test_atomic_source_cap_never_returns_uncached_citation_ids(self):
        plugin = load_plugin_module("__init__")
        initial = [{"document_name": f"文档{i}", "content": str(i)} for i in range(200)]
        assigned = plugin._remember_atomic("cap-session", "turn", initial)
        overflow = plugin._remember_atomic("cap-session", "turn", [
            {"citation_id": "S1", "document_name": "溢出文档", "content": "overflow"}
        ])
        self.assertEqual(200, len(assigned))
        self.assertEqual([], overflow)
        with plugin._evidence_lock:
            self.assertEqual(200, len(plugin._turn_records[("cap-session", "turn")]["sources"]))


if __name__ == "__main__":
    unittest.main()
