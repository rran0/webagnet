import http.server
import io
import json
import os
import threading
import unittest
from unittest import mock

from support import load_plugin_module


class RecordingTransport:
    def __init__(self, *, status=200, body=None, error=None):
        self.status = status
        self.body = body
        self.error = error
        self.calls = []

    def __call__(self, url, headers, payload, timeout, max_bytes):
        self.calls.append((url, headers, payload, timeout, max_bytes))
        if self.error:
            raise self.error
        body = self.body if self.body is not None else {
            "success": True,
            "tool_name": url.rsplit("/", 1)[-1],
            "session_id": payload["session_id"],
            "data": {"native": "result"},
            "sources": [{"knowledge_id": "doc-1"}],
            "diagnostics": {"elapsed_ms": 4, "truncated": False},
        }
        encoded = body if isinstance(body, bytes) else json.dumps(body).encode()
        return self.status, {"Content-Type": "application/json"}, encoded


class AtomicClientTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = load_plugin_module("atomic_client")

    def client(self, transport):
        return self.module.WeKnoraAtomicClient(
            "https://weknora.example/", "super-secret-key", "agent-1", transport=transport
        )

    def test_each_hermes_tool_maps_to_expected_url_and_body(self):
        mappings = {
            "weknora_knowledge_search": "knowledge_search",
            "weknora_grep_chunks": "grep_chunks",
            "weknora_list_knowledge_chunks": "list_knowledge_chunks",
            "weknora_get_document_info": "get_document_info",
            "weknora_query_knowledge_graph": "query_knowledge_graph",
        }
        for hermes_name, go_name in mappings.items():
            with self.subTest(tool=hermes_name):
                transport = RecordingTransport()
                result = self.client(transport).execute(
                    hermes_name, {"input": go_name}, session_id="session-1"
                )
                url, headers, payload, timeout, max_bytes = transport.calls[0]
                self.assertEqual(
                    f"https://weknora.example/api/v1/agent-tools/read-only/{go_name}", url
                )
                self.assertEqual("super-secret-key", headers["X-API-Key"])
                self.assertEqual("application/json", headers["Content-Type"])
                self.assertEqual("application/json", headers["Accept"])
                self.assertEqual({
                    "agent_id": "agent-1",
                    "session_id": "session-1",
                    "arguments": {"input": go_name},
                }, payload)
                self.assertEqual(20.0, timeout)
                self.assertEqual(1 << 20, max_bytes)
                self.assertEqual({"native": "result"}, result["data"])
                self.assertEqual([{"knowledge_id": "doc-1"}], result["sources"])
                self.assertEqual({"elapsed_ms": 4, "truncated": False}, result["diagnostics"])

    def test_rejects_non_allowlisted_name_before_transport(self):
        transport = RecordingTransport()
        with self.assertRaises(self.module.WeKnoraAtomicClientError) as raised:
            self.client(transport).execute("database_query", {}, session_id="session-1")
        self.assertEqual("tool_not_allowed", raised.exception.code)
        self.assertEqual([], transport.calls)

    def test_environment_requires_all_three_settings_without_leaking_values(self):
        environment = {
            "WEKNORA_BASE_URL": "https://secret-host.example",
            "WEKNORA_API_KEY": "secret-api-key",
        }
        with mock.patch.dict(os.environ, environment, clear=True):
            with self.assertRaises(self.module.WeKnoraAtomicClientError) as raised:
                self.module.WeKnoraAtomicClient.from_environment()
        self.assertEqual("configuration_error", raised.exception.code)
        self.assertNotIn("secret", str(raised.exception))

    def test_base_url_is_validated_and_normalized(self):
        transport = RecordingTransport()
        client = self.module.WeKnoraAtomicClient(
            "HTTPS://WEKNORA.EXAMPLE//tenant/../gateway/", "key", "agent", transport=transport
        )
        client.execute("weknora_knowledge_search", {}, session_id="s")
        self.assertEqual(
            "https://weknora.example/gateway/api/v1/agent-tools/read-only/knowledge_search",
            transport.calls[0][0],
        )
        for value in (
            "ftp://weknora.example",
            "https:///missing-host",
            "https://user:password@weknora.example",
            "https://weknora.example?token=secret",
            "https://weknora.example/#fragment",
        ):
            with self.subTest(value=value):
                with self.assertRaises(self.module.WeKnoraAtomicClientError) as raised:
                    self.module.WeKnoraAtomicClient(value, "key", "agent")
                self.assertEqual("configuration_error", raised.exception.code)

    def test_401_and_5xx_are_not_retried(self):
        for status, code in ((401, "authentication_failed"), (503, "service_unavailable")):
            with self.subTest(status=status):
                transport = RecordingTransport(status=status, body=b"sensitive upstream body")
                with self.assertRaises(self.module.WeKnoraAtomicClientError) as raised:
                    self.client(transport).execute(
                        "weknora_knowledge_search", {"queries": ["x"]}, session_id="s"
                    )
                self.assertEqual(code, raised.exception.code)
                self.assertEqual(1, len(transport.calls))
                self.assertNotIn("sensitive", str(raised.exception))
                self.assertNotIn("super-secret-key", str(raised.exception))

    def test_network_and_timeout_errors_are_typed_and_safe(self):
        for error, code in ((OSError("secret-api-key"), "network_error"),
                            (TimeoutError("secret-api-key"), "timeout")):
            with self.subTest(code=code):
                transport = RecordingTransport(error=error)
                with self.assertRaises(self.module.WeKnoraAtomicClientError) as raised:
                    self.client(transport).execute(
                        "weknora_knowledge_search", {"queries": ["x"]}, session_id="s"
                    )
                self.assertEqual(code, raised.exception.code)
                self.assertNotIn("secret", str(raised.exception))

    def test_oversized_invalid_json_and_wrong_shape_are_typed(self):
        cases = (
            (b"x" * ((1 << 20) + 1), "response_too_large"),
            (b"not-json", "invalid_response"),
            ({"success": True, "data": {}, "sources": {}, "diagnostics": []}, "invalid_response"),
            ({"success": False, "data": {}, "sources": [], "diagnostics": {}}, "upstream_error"),
        )
        for body, code in cases:
            with self.subTest(code=code):
                with self.assertRaises(self.module.WeKnoraAtomicClientError) as raised:
                    self.client(RecordingTransport(body=body)).execute(
                        "weknora_knowledge_search", {"queries": ["x"]}, session_id="s"
                    )
                self.assertEqual(code, raised.exception.code)

    def test_response_must_match_requested_tool_and_session(self):
        for field, value in (("tool_name", "grep_chunks"), ("session_id", "other-session")):
            with self.subTest(field=field):
                body = {
                    "success": True,
                    "tool_name": "knowledge_search",
                    "session_id": "session-1",
                    "data": {},
                    "sources": [],
                    "diagnostics": {"elapsed_ms": 0, "truncated": False},
                }
                body[field] = value
                with self.assertRaises(self.module.WeKnoraAtomicClientError) as raised:
                    self.client(RecordingTransport(body=body)).execute(
                        "weknora_knowledge_search", {}, session_id="session-1"
                    )
                self.assertEqual("invalid_response", raised.exception.code)

    def test_response_data_and_sources_require_stable_object_shapes(self):
        valid = {
            "success": True,
            "tool_name": "knowledge_search",
            "session_id": "session-1",
            "data": {},
            "sources": [],
            "diagnostics": {"elapsed_ms": 0, "truncated": False},
        }
        variants = (
            {**valid, "data": None},
            {**valid, "data": []},
            {**valid, "sources": ["doc-1"]},
            {**valid, "sources": [{"knowledge_id": 123}]},
            {**valid, "sources": [{"title": None}]},
        )
        for body in variants:
            with self.subTest(body=body):
                with self.assertRaises(self.module.WeKnoraAtomicClientError) as raised:
                    self.client(RecordingTransport(body=body)).execute(
                        "weknora_knowledge_search", {}, session_id="session-1"
                    )
                self.assertEqual("invalid_response", raised.exception.code)

    def test_empty_sources_are_derived_from_search_results(self):
        body = {
            "success": True,
            "tool_name": "knowledge_search",
            "session_id": "session-1",
            "data": {"results": [{
                "knowledge_id": "doc-1",
                "knowledge_title": "专业技术序列实施细则.pdf",
                "knowledge_base_name": "人力知识库",
                "chunk_id": "chunk-1",
                "content": "专业序列晋升根据积分和绩效考核要求确定。",
            }]},
            "sources": [],
            "diagnostics": {"elapsed_ms": 0, "truncated": False},
        }
        result = self.client(RecordingTransport(body=body)).execute(
            "weknora_knowledge_search", {"queries": ["专业序列晋升"]},
            session_id="session-1",
        )
        self.assertEqual("doc-1", result["sources"][0]["knowledge_id"])
        self.assertEqual("专业技术序列实施细则.pdf", result["sources"][0]["document_name"])
        self.assertEqual("人力知识库", result["sources"][0]["knowledge_base"])
        self.assertIn("积分和绩效", result["sources"][0]["content"])

    def test_empty_sources_are_derived_from_list_chunks_parent_metadata(self):
        body = {
            "success": True,
            "tool_name": "list_knowledge_chunks",
            "session_id": "session-1",
            "data": {
                "knowledge_id": "doc-2",
                "knowledge_title": "行员等级管理办法.pdf",
                "knowledge_base": "人力知识库",
                "chunks": [{
                    "chunk_id": "chunk-2",
                    "content": "员工晋升需满足基础要求、专业要求、绩效考核要求和积分要求。",
                }],
            },
            "sources": [],
            "diagnostics": {"elapsed_ms": 0, "truncated": False},
        }
        result = self.client(RecordingTransport(body=body)).execute(
            "weknora_list_knowledge_chunks", {"knowledge_id": "doc-2"},
            session_id="session-1",
        )
        self.assertEqual("doc-2", result["sources"][0]["knowledge_id"])
        self.assertEqual("chunk-2", result["sources"][0]["chunk_id"])
        self.assertEqual("行员等级管理办法.pdf", result["sources"][0]["document_name"])
        self.assertIn("绩效考核要求", result["sources"][0]["content"])

    def test_response_diagnostics_requires_exact_field_types_and_nonnegative_elapsed(self):
        base = {
            "success": True,
            "tool_name": "knowledge_search",
            "session_id": "session-1",
            "data": {},
            "sources": [],
        }
        variants = (
            {},
            {"elapsed_ms": 0},
            {"truncated": False},
            {"elapsed_ms": True, "truncated": False},
            {"elapsed_ms": -1, "truncated": False},
            {"elapsed_ms": 0.5, "truncated": False},
            {"elapsed_ms": 0, "truncated": 0},
        )
        for diagnostics in variants:
            with self.subTest(diagnostics=diagnostics):
                body = {**base, "diagnostics": diagnostics}
                with self.assertRaises(self.module.WeKnoraAtomicClientError) as raised:
                    self.client(RecordingTransport(body=body)).execute(
                        "weknora_knowledge_search", {}, session_id="session-1"
                    )
                self.assertEqual("invalid_response", raised.exception.code)

    def test_default_transport_reads_only_one_byte_past_bound(self):
        class Response:
            status = 200
            headers = {}

            def __init__(self):
                self.read_sizes = []

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def read(self, size):
                self.read_sizes.append(size)
                return b"x" * size

        response = Response()
        with mock.patch.object(self.module._NO_REDIRECT_OPENER, "open", return_value=response):
            with self.assertRaises(self.module.WeKnoraAtomicClientError) as raised:
                self.module._default_transport(
                    "https://weknora.example/api", {}, {}, 20.0, 8
                )
        self.assertEqual([9], response.read_sizes)
        self.assertEqual("response_too_large", raised.exception.code)

    def test_default_transport_slow_trickle_times_out_and_closes(self):
        class Clock:
            now = 0.0
            def __call__(self):
                return self.now
        clock = Clock()

        class Response:
            status = 200
            headers = {}
            closed = False
            def __enter__(self):
                return self
            def __exit__(self, *_args):
                self.closed = True
            def read(self, _size):
                clock.now += 0.6
                return b"x"

        response = Response()
        with mock.patch.object(self.module.time, "monotonic", side_effect=clock):
            with mock.patch.object(self.module._NO_REDIRECT_OPENER, "open", return_value=response):
                with self.assertRaises(TimeoutError):
                    self.module._default_transport(
                        "https://weknora.example/api", {}, {}, 1.0, 100
                    )
        self.assertTrue(response.closed)

    def test_injected_transport_cannot_return_after_deadline(self):
        class Clock:
            now = 0.0
            def __call__(self):
                return self.now
        clock = Clock()
        transport = RecordingTransport()
        original = transport.__call__
        def slow(*args):
            clock.now += 3
            return original(*args)
        client = self.module.WeKnoraAtomicClient(
            "https://weknora.example", "key", "agent",
            transport=slow, clock=clock,
        )
        with self.assertRaises(self.module.WeKnoraAtomicClientError) as raised:
            client.execute(
                "weknora_knowledge_search", {}, session_id="s", timeout_seconds=2
            )
        self.assertEqual("timeout", raised.exception.code)

    def test_default_transport_closes_http_error_for_normal_and_oversized_bodies(self):
        class TrackedBody(io.BytesIO):
            def __init__(self, value):
                super().__init__(value)
                self.was_closed = False

            def close(self):
                self.was_closed = True
                super().close()

        cases = ((b"failure", 20, None), (b"oversized", 3, "response_too_large"))
        for content, max_bytes, expected_code in cases:
            with self.subTest(expected_code=expected_code):
                body = TrackedBody(content)
                error = self.module.urllib.error.HTTPError(
                    "https://weknora.example/api", 400, "bad request", {}, body
                )
                with mock.patch.object(self.module._NO_REDIRECT_OPENER, "open", side_effect=error):
                    if expected_code:
                        with self.assertRaises(self.module.WeKnoraAtomicClientError) as raised:
                            self.module._default_transport(
                                "https://weknora.example/api", {}, {}, 20.0, max_bytes
                            )
                        self.assertEqual(expected_code, raised.exception.code)
                    else:
                        status, _headers, result = self.module._default_transport(
                            "https://weknora.example/api", {}, {}, 20.0, max_bytes
                        )
                        self.assertEqual(400, status)
                        self.assertEqual(content, result)
                self.assertTrue(body.was_closed)

    def test_default_transport_refuses_cross_origin_redirect_without_leaking_key(self):
        destination_requests = []

        class Destination(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                destination_requests.append(self.headers.get("X-API-Key"))
                self.send_response(200)
                self.end_headers()

            def log_message(self, *_args):
                pass

        destination = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Destination)
        destination_thread = threading.Thread(target=destination.serve_forever, daemon=True)
        destination_thread.start()

        redirect_target = f"http://127.0.0.1:{destination.server_port}/capture"

        class Redirector(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                self.send_response(307)
                self.send_header("Location", redirect_target)
                self.end_headers()

            def log_message(self, *_args):
                pass

        redirector = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Redirector)
        redirector_thread = threading.Thread(target=redirector.serve_forever, daemon=True)
        redirector_thread.start()
        try:
            client = self.module.WeKnoraAtomicClient(
                f"http://127.0.0.1:{redirector.server_port}", "redirect-secret", "agent"
            )
            with self.assertRaises(self.module.WeKnoraAtomicClientError) as raised:
                client.execute("weknora_knowledge_search", {}, session_id="session")
            self.assertEqual("request_failed", raised.exception.code)
            self.assertEqual([], destination_requests)
            self.assertNotIn("redirect-secret", str(raised.exception))
        finally:
            redirector.shutdown()
            destination.shutdown()
            redirector.server_close()
            destination.server_close()
            redirector_thread.join()
            destination_thread.join()


if __name__ == "__main__":
    unittest.main()
