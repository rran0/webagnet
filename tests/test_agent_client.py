import json
import os
import unittest
from unittest import mock

from support import load_plugin_module


class Response:
    def __init__(self, chunks, status=200):
        self.status, self.headers, self.chunks, self.closed = status, {}, chunks, False
    def __iter__(self):
        return iter(self.chunks)
    def close(self):
        self.closed = True


class Transport:
    def __init__(self, responses):
        self.responses, self.calls = list(responses), []
    def __call__(self, url, headers, payload, timeout):
        self.calls.append((url, headers, payload, timeout))
        return self.responses.pop(0)


class DeleteTransport:
    def __init__(self, responses):
        self.responses, self.calls = list(responses), []
    def __call__(self, url, headers, timeout):
        self.calls.append((url, headers, timeout))
        return self.responses.pop(0)


def sse(*events):
    return "".join("data: " + json.dumps(event) + "\r\n\r\n" for event in events).encode()


class AgentClientTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = load_plugin_module("agent_client")

    def test_create_ask_and_stop_contract(self):
        stream = sse(
            {"response_type": "agent_query", "assistant_message_id": "m1", "done": True},
            {"response_type": "thinking", "content": "secret chain"},
            {"response_type": "tool_call", "content": "search", "data": {"name": "knowledge_search"}},
            {"response_type": "references", "knowledge_references": [{"knowledge_id": "d1"}]},
            {"response_type": "answer", "content": "hello ", "done": False},
            {"response_type": "answer", "content": "world", "done": True},
            {"response_type": "complete", "content": "", "done": True},
        )
        responses = [Response([b'{"data":{"id":"s1"}}']), Response([stream[:13], stream[13:37], stream[37:]]), Response([b"{}"]) ]
        transport = Transport(responses)
        client = self.m.WeKnoraAgentClient("https://weknora.example", "secret", "agent", transport=transport)
        self.assertEqual("s1", client.create_session())
        progress = []
        answer = client.ask("s1", "question", "stable-1", progress=progress.append)
        self.assertEqual("hello world", answer.text)
        self.assertEqual("m1", answer.message_id)
        self.assertEqual([{"knowledge_id": "d1"}], answer.sources)
        self.assertEqual("tool_call", progress[0]["type"])
        _, headers, body, timeout = transport.calls[1]
        self.assertEqual("stable-1", headers["X-Request-ID"])
        self.assertEqual({"query": "question", "agent_id": "agent", "agent_enabled": True, "disable_title": True, "channel": "im"}, body)
        self.assertEqual(20.0, timeout)
        client.stop("s1", "m1")
        self.assertTrue(all(response.closed for response in responses))

    def test_multiline_comments_utf8_split_and_crlf(self):
        event_a = '{"response_type":"answer",'
        event_b = '"content":"你好","done":true}'
        complete = '{"response_type":"complete","done":true}'
        raw = (": ping\r\ndata: " + event_a + "\r\ndata: " + event_b + "\r\n\r\ndata: " + complete + "\r\n\r\n").encode()
        response = Response([raw[:45], raw[45:46], raw[46:]])
        client = self.m.WeKnoraAgentClient("https://x.test", "k", "a", transport=Transport([response]))
        answer = client.ask("s", "q", "r")
        self.assertEqual("你好", answer.text)

    def test_final_answer_block_replaces_draft_answer_text(self):
        stream = sse(
            {"response_type": "answer", "content": "草稿答案，不应展示。\n\n", "done": False},
            {"response_type": "answer", "content": "<生成回答>\n最终答案。[kb doc=\"制度\" />\n</生成回答>", "done": True},
            {"response_type": "complete", "done": True},
        )
        response = Response([stream])
        client = self.m.WeKnoraAgentClient("https://x.test", "secret", "a", transport=Transport([response]))
        answer = client.ask("s", "q", "r")
        self.assertEqual("最终答案。[kb doc=\"制度\" />", answer.text)
        self.assertNotIn("草稿答案", answer.text)

    def test_last_final_answer_block_wins(self):
        stream = sse(
            {"response_type": "answer", "content": "<生成回答>旧答案</生成回答>", "done": False},
            {"response_type": "answer", "content": "\n<生成回答>新答案</生成回答>", "done": True},
            {"response_type": "complete", "done": True},
        )
        response = Response([stream])
        client = self.m.WeKnoraAgentClient("https://x.test", "secret", "a", transport=Transport([response]))
        self.assertEqual("新答案", client.ask("s", "q", "r").text)

    def test_recoverable_error_event_is_kept_as_tool_event(self):
        stream = sse(
            {"response_type": "error", "content": "tool validation failed"},
            {"response_type": "answer", "content": "recovered", "done": True},
            {"response_type": "complete", "done": True},
        )
        response = Response([stream])
        progress = []
        client = self.m.WeKnoraAgentClient("https://x.test", "secret", "a", transport=Transport([response]))
        answer = client.ask("s", "q", "r", progress=progress.append)
        self.assertEqual("recovered", answer.text)
        self.assertEqual("error", answer.tool_events[0]["type"])
        self.assertEqual("error", progress[0]["type"])
        self.assertTrue(response.closed)

    def test_sources_are_recovered_from_tool_result_data(self):
        stream = sse(
            {
                "response_type": "tool_result",
                "content": "found",
                "data": {
                    "results": [{
                        "file_name": "青岛银行行员等级管理办法.pdf",
                        "knowledge_base_name": "人力制度库",
                        "chunk_id": "chunk-1",
                    }],
                },
            },
            {"response_type": "answer", "content": "晋升路径如下。", "done": True},
            {"response_type": "complete", "done": True},
        )
        response = Response([stream])
        client = self.m.WeKnoraAgentClient("https://x.test", "secret", "a", transport=Transport([response]))
        answer = client.ask("s", "q", "r")
        self.assertEqual("晋升路径如下。", answer.text)
        self.assertEqual("青岛银行行员等级管理办法.pdf", answer.sources[0]["file_name"])

    def test_sources_are_recovered_from_tool_result_json_content(self):
        stream = sse(
            {
                "response_type": "tool_result",
                "content": json.dumps({
                    "references": [{
                        "doc_name": "专业技术序列实施细则.docx",
                        "kb_name": "人力制度库",
                    }],
                }, ensure_ascii=False),
                "data": {},
            },
            {"response_type": "answer", "content": "专业序列如下。", "done": True},
            {"response_type": "complete", "done": True},
        )
        response = Response([stream])
        client = self.m.WeKnoraAgentClient("https://x.test", "secret", "a", transport=Transport([response]))
        answer = client.ask("s", "q", "r")
        self.assertEqual("专业技术序列实施细则.docx", answer.sources[0]["doc_name"])

    def test_errors_are_typed_and_response_is_closed(self):
        cases = [
            (Response([sse({"response_type": "error", "content": "sensitive"}, {"response_type": "complete", "done": True})]), "upstream_error"),
            (Response([sse({"response_type": "answer", "content": "x", "done": True})]), "incomplete_stream"),
            (Response([sse({"response_type": "complete", "done": True})]), "empty_answer"),
            (Response([b"data: nope\n\n"]), "invalid_event"),
            (Response([b""], status=409), "request_in_progress"),
        ]
        for response, code in cases:
            with self.subTest(code=code):
                client = self.m.WeKnoraAgentClient("https://x.test", "secret", "a", transport=Transport([response]))
                with self.assertRaises(self.m.WeKnoraAgentClientError) as raised:
                    client.ask("s", "q", "r")
                self.assertEqual(code, raised.exception.code)
                self.assertTrue(response.closed)
                self.assertNotIn("sensitive", str(raised.exception))

    def test_request_id_is_limited_to_database_width(self):
        client = self.m.WeKnoraAgentClient("https://x.test", "secret", "a", transport=Transport([]))
        with self.assertRaises(self.m.WeKnoraAgentClientError) as raised:
            client.ask("s", "q", "x" * 37)
        self.assertEqual("invalid_request", raised.exception.code)

    def test_delete_session_is_idempotent_for_missing_remote_session(self):
        response = Response([b"{}"], status=404)
        delete_transport = DeleteTransport([response])
        client = self.m.WeKnoraAgentClient(
            "https://x.test", "secret", "a",
            transport=Transport([]), delete_transport=delete_transport,
        )
        self.assertIsNone(client.delete_session("s"))
        self.assertTrue(response.closed)

    def test_from_environment_uses_agent_timeout_without_leaking_bad_value(self):
        env = {
            "WEKNORA_BASE_URL": "https://x.test",
            "WEKNORA_API_KEY": "secret",
            "WEKNORA_AGENT_ID": "agent",
            "WEKNORA_AGENT_TIMEOUT_SECONDS": "60",
        }
        with mock.patch.dict(os.environ, env, clear=True):
            client = self.m.WeKnoraAgentClient.from_environment(transport=Transport([]))
        self.assertEqual(60.0, client.timeout)

        env["WEKNORA_AGENT_TIMEOUT_SECONDS"] = "bad-secret-timeout"
        with mock.patch.dict(os.environ, env, clear=True):
            with self.assertRaises(self.m.WeKnoraAgentClientError) as raised:
                self.m.WeKnoraAgentClient.from_environment(transport=Transport([]))
        self.assertEqual("configuration_error", raised.exception.code)
        self.assertNotIn("bad-secret-timeout", str(raised.exception))

    def test_create_session_rejects_oversize_incrementally_and_closes(self):
        response = Response([b"x" * self.m.MAX_EVENT_BYTES, b"x"])
        client = self.m.WeKnoraAgentClient("https://x.test", "k", "a", transport=Transport([response]))
        with self.assertRaises(self.m.WeKnoraAgentClientError) as raised:
            client.create_session()
        self.assertEqual("response_too_large", raised.exception.code)
        self.assertTrue(response.closed)

    def test_large_chunk_of_small_events_and_progress_failure(self):
        tool = sse({"response_type": "tool_call", "content": "secret"})
        heartbeat = b": heartbeat\n\n"
        raw = heartbeat * 21000 + tool + sse(
            {"response_type": "answer", "content": "ok", "done": True},
            {"response_type": "complete", "done": True},
        )
        self.assertGreater(len(raw), self.m.MAX_EVENT_BYTES)
        client = self.m.WeKnoraAgentClient("https://x.test", "k", "a", transport=Transport([Response([raw])]))
        def broken(_event):
            raise RuntimeError("secret callback failure")
        self.assertEqual("ok", client.ask("s", "q", "r", progress=broken).text)

    def test_single_sse_line_over_limit_is_rejected(self):
        raw = b"data: " + b"x" * (self.m.MAX_EVENT_BYTES + 1)
        client = self.m.WeKnoraAgentClient("https://x.test", "k", "a", transport=Transport([Response([raw])]))
        with self.assertRaises(self.m.WeKnoraAgentClientError) as raised:
            client.ask("s", "q", "r")
        self.assertEqual("event_too_large", raised.exception.code)

    def test_create_and_stream_deadlines_are_typed_and_close_response(self):
        class Clock:
            now = 0.0
            def __call__(self):
                return self.now
        clock = Clock()

        class TimedResponse(Response):
            def __iter__(self):
                for chunk in self.chunks:
                    clock.now += 3
                    yield chunk

        create_response = TimedResponse([b'{"data":{"id":"s1"}}'])
        client = self.m.WeKnoraAgentClient(
            "https://x.test", "k", "a",
            transport=Transport([create_response]), clock=clock,
        )
        with self.assertRaises(self.m.WeKnoraAgentClientError) as raised:
            client.create_session(timeout_seconds=2)
        self.assertEqual("timeout", raised.exception.code)
        self.assertTrue(create_response.closed)

        clock.now = 0
        stream_response = TimedResponse([sse(
            {"response_type": "agent_query", "assistant_message_id": "m1"},
            {"response_type": "answer", "content": "late", "done": True},
            {"response_type": "complete", "done": True},
        )])
        client.transport = Transport([stream_response])
        with self.assertRaises(self.m.WeKnoraAgentClientError) as raised:
            client.ask("s", "q", "r", timeout_seconds=2)
        self.assertEqual("timeout", raised.exception.code)
        self.assertTrue(stream_response.closed)

        clock.now = 0
        stop_response = Response([b"{}"])
        def slow_transport(url, headers, payload, timeout):
            clock.now += timeout
            return stop_response
        client.transport = slow_transport
        with self.assertRaises(self.m.WeKnoraAgentClientError) as raised:
            client.stop("s", "m", timeout_seconds=2)
        self.assertEqual("timeout", raised.exception.code)
        self.assertTrue(stop_response.closed)


if __name__ == "__main__":
    unittest.main()
