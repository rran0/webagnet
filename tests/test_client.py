import json
import unittest

from support import load_plugin_module


class FakeTransport:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def __call__(self, url, headers, payload, timeout):
        self.calls.append((url, headers, payload, timeout))
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


class WeKnoraClientTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client_module = load_plugin_module("client")

    def make_client(self, transport, **overrides):
        values = {
            "base_url": "http://weknora:8080",
            "api_key": "secret-value",
            "knowledge_base_ids": ["kb-hr", "kb-business"],
            "transport": transport,
            "sleep": lambda _: None,
        }
        values.update(overrides)
        return self.client_module.WeKnoraClient(**values)

    def test_search_maps_results_and_keeps_auth_out_of_output(self):
        body = json.dumps({
            "success": True,
            "data": [{
                "id": "chunk-1",
                "content": "Annual leave policy",
                "knowledge_id": "doc-1",
                "knowledge_title": "Leave Policy",
                "knowledge_filename": "leave.pdf",
                "score": 0.91,
                "metadata": {"knowledge_base_id": "kb-hr", "knowledge_base_name": "HR"},
            }],
        }).encode()
        transport = FakeTransport([(200, {"X-Request-ID": "req-1"}, body)])

        result = self.make_client(transport).search("annual leave", limit=5)

        self.assertEqual("chunk-1", result.results[0].chunk_id)
        self.assertEqual("Leave Policy", result.results[0].document_name)
        self.assertEqual("kb-hr", result.results[0].knowledge_base_id)
        self.assertEqual("req-1", result.request_id)
        self.assertNotIn("secret-value", json.dumps(result.to_dict()))
        self.assertEqual(["kb-hr", "kb-business"], transport.calls[0][2]["knowledge_base_ids"])

    def test_search_returns_empty_results(self):
        transport = FakeTransport([(200, {}, b'{"success":true,"data":[]}')])
        result = self.make_client(transport).search("unknown")
        self.assertEqual([], result.results)

    def test_search_retries_once_for_server_error(self):
        transport = FakeTransport([
            (503, {}, b'{"message":"temporary"}'),
            (200, {}, b'{"success":true,"data":[]}'),
        ])
        self.make_client(transport).search("policy")
        self.assertEqual(2, len(transport.calls))

    def test_search_does_not_retry_authentication_error(self):
        transport = FakeTransport([(401, {}, b'{"message":"bad key"}')])
        with self.assertRaises(self.client_module.WeKnoraClientError) as caught:
            self.make_client(transport).search("policy")
        self.assertEqual("authentication_failed", caught.exception.code)
        self.assertEqual(1, len(transport.calls))

    def test_search_rejects_invalid_response_shape(self):
        transport = FakeTransport([(200, {}, b'{"success":true}')])
        with self.assertRaises(self.client_module.WeKnoraClientError) as caught:
            self.make_client(transport).search("policy")
        self.assertEqual("invalid_response", caught.exception.code)

    def test_search_deduplicates_and_truncates_results(self):
        body = json.dumps({"success": True, "data": [
            {"id": "same", "content": "123456", "knowledge_id": "doc", "score": 0.9},
            {"id": "same", "content": "duplicate", "knowledge_id": "doc", "score": 0.8},
            {"id": "other", "content": "abcdef", "knowledge_id": "doc2", "score": 0.7},
        ]}).encode()
        transport = FakeTransport([(200, {}, body)])

        result = self.make_client(
            transport,
            max_item_chars=4,
            max_total_chars=6,
        ).search("policy", limit=10)

        self.assertEqual(2, len(result.results))
        self.assertEqual("1234", result.results[0].content)
        self.assertEqual("ab", result.results[1].content)
        self.assertTrue(result.truncated)

    def test_search_filters_results_that_miss_primary_query_anchor(self):
        body = json.dumps({"success": True, "data": [
            {
                "id": "loan",
                "content": "数据资产贷是针对企业数据资产的融资产品。",
                "knowledge_id": "doc-loan",
                "knowledge_title": "数据资产贷产品手册",
                "score": 0.99,
            },
            {
                "id": "ticket",
                "content": "票易贴由青岛银行与七色光合作提供。",
                "knowledge_id": "doc-ticket",
                "knowledge_title": "票易贴产品手册",
                "score": 0.91,
            },
        ]}).encode()
        transport = FakeTransport([(200, {}, body)])

        result = self.make_client(transport).search("票易贴 产品 青岛银行 七色光")

        self.assertEqual(["ticket"], [item.chunk_id for item in result.results])
        self.assertTrue(result.truncated)

    def test_search_preserves_ranked_results_when_no_result_matches_primary_anchor(self):
        body = json.dumps({"success": True, "data": [
            {
                "id": "first",
                "content": "人力资源制度说明。",
                "knowledge_id": "doc-hr",
                "score": 0.95,
            },
            {
                "id": "second",
                "content": "业务考核办法。",
                "knowledge_id": "doc-review",
                "score": 0.80,
            },
        ]}).encode()
        transport = FakeTransport([(200, {}, body)])

        result = self.make_client(transport).search("票易贴 产品")

        self.assertEqual(["first", "second"], [item.chunk_id for item in result.results])
        self.assertFalse(result.truncated)

    def test_search_skips_generic_term_before_selecting_entity_anchor(self):
        body = json.dumps({"success": True, "data": [
            {
                "id": "unrelated-bank",
                "content": "银行对公账户开户流程。",
                "knowledge_id": "doc-account",
                "score": 0.98,
            },
            {
                "id": "ticket",
                "content": "票易贴产品办理说明。",
                "knowledge_id": "doc-ticket",
                "score": 0.90,
            },
        ]}).encode()
        transport = FakeTransport([(200, {}, body)])

        result = self.make_client(transport).search("银行 票易贴 详情")

        self.assertEqual(["ticket"], [item.chunk_id for item in result.results])
        self.assertTrue(result.truncated)


if __name__ == "__main__":
    unittest.main()
