import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

from support import load_plugin_module


class AgentError(RuntimeError):
    def __init__(self, code="service_unavailable", retryable=True):
        super().__init__("safe agent failure")
        self.code, self.retryable = code, retryable


class Answer:
    def __init__(self, text="verbatim", sources=None, tools=None, message_id="m1"):
        self.text = text
        self.sources = sources or [{"title": "original"}]
        self.tool_events = tools or [{"type": "tool_call"}]
        self.message_id = message_id


class Agent:
    agent_id = "agent-fixed"

    def __init__(self, outcomes=None):
        self.outcomes = list(outcomes or [Answer()])
        self.created = 0
        self.calls = []
        self.stops = []

    def create_session(self, *, timeout_seconds=None):
        self.created += 1
        return "wk-session"

    def ask(self, session_id, query, request_id, *, progress=None, timeout_seconds=None):
        self.calls.append((session_id, query, request_id))
        if progress:
            progress({"type": "agent_query", "message_id": "m-progress"})
            progress({"type": "tool_call", "content": "search"})
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    def stop(self, session_id, message_id, *, timeout_seconds=None):
        self.stops.append((session_id, message_id))

    def delete_session(self, session_id, *, timeout_seconds=None):
        pass


class Atomic:
    def __init__(self, outcome=None):
        self.outcome = outcome or {
            "data": {"answer": "atomic text"},
            "sources": [{"title": "atomic"}],
            "diagnostics": {"elapsed_ms": 1, "truncated": False},
        }
        self.calls = []

    def execute(self, name, arguments, *, session_id, timeout_seconds=None):
        self.calls.append((name, arguments, session_id, timeout_seconds))
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        return self.outcome


class OrchestratorTests(unittest.TestCase):
    def setUp(self):
        self.m = load_plugin_module("orchestrator")
        store_m = load_plugin_module("session_store")
        self.temp = tempfile.TemporaryDirectory()
        self.store = store_m.SessionStore(Path(self.temp.name) / "state.db")

    def tearDown(self):
        self.temp.cleanup()

    def make(self, agent=None, atomic=None, **kwargs):
        return self.m.KnowledgeOrchestrator(
            self.store, agent or Agent(), atomic or Atomic(), **kwargs
        )

    def test_first_success_is_verbatim_and_progress_forwarded(self):
        progress = []
        agent = Agent([Answer("exact [9] text", [{"id": "raw"}])])
        result = self.make(agent).ask("h1", "r1", "secret query", progress.append)
        self.assertEqual("agent", result["answer_mode"])
        self.assertEqual("exact [9] text", result["text"])
        self.assertEqual([{"id": "raw"}], result["sources"])
        self.assertEqual([{"type": "tool_call"}], result["tool_events"])
        self.assertEqual("tool_call", progress[-1]["type"])
        self.assertEqual(1, agent.created)

    def test_retry_exactly_once_with_same_ids(self):
        agent = Agent([AgentError(), Answer("ok")])
        result = self.make(agent).ask("h1", "r1", "q")
        self.assertEqual("agent", result["answer_mode"])
        self.assertEqual(2, len(agent.calls))
        self.assertEqual(agent.calls[0], agent.calls[1])

    def test_nonretryable_is_typed_and_does_not_fallback(self):
        agent, atomic = Agent([AgentError("authentication_failed", False)]), Atomic()
        result = self.make(agent, atomic).ask("h1", "r1", "q")
        self.assertEqual("authentication_failed", result["error"]["code"])
        self.assertEqual(1, len(agent.calls))
        self.assertEqual([], atomic.calls)
        self.assertEqual("failed", self.store.get_request("r1").status)

    def test_completed_cache_and_pending(self):
        agent = Agent()
        orch = self.make(agent)
        first = orch.ask("h1", "r1", "q")
        self.assertEqual(first, orch.ask("h1", "r1", "different"))
        self.assertEqual(1, len(agent.calls))
        self.store.begin_request("r2", "h1")
        pending = orch.ask("h1", "r2", "q")
        self.assertEqual("request_in_progress", pending["error"]["code"])

    def test_atomic_execution_is_durable_and_request_scoped(self):
        agent, atomic = Agent(), Atomic()
        orch = self.make(agent, atomic)
        arguments = {"queries": ["票易贴"]}
        first = orch.execute_atomic(
            "h1", "message-1", "weknora_knowledge_search", arguments
        )
        second = orch.execute_atomic(
            "h1", "message-1", "weknora_knowledge_search", arguments
        )
        self.assertEqual(first, second)
        self.assertEqual("atomic", first["answer_mode"])
        self.assertEqual(1, len(atomic.calls))
        self.assertEqual(1, agent.created)

    def test_mapping_created_once_and_reused(self):
        agent = Agent([Answer(), Answer()])
        orch = self.make(agent)
        orch.ask("h1", "r1", "q")
        orch.ask("h1", "r2", "q")
        self.assertEqual(1, agent.created)
        self.assertEqual("wk-session", agent.calls[0][0])

    def test_same_session_serial_and_different_sessions_parallel(self):
        entered, release = threading.Event(), threading.Event()
        active, maxima, lock = {}, {}, threading.Lock()

        class BlockingAgent(Agent):
            def create_session(inner, *, timeout_seconds=None):
                return "wk-" + threading.current_thread().name

            def ask(inner, sid, query, rid, *, progress=None, timeout_seconds=None):
                key = query
                with lock:
                    active[key] = active.get(key, 0) + 1
                    maxima[key] = max(maxima.get(key, 0), active[key])
                entered.set()
                release.wait(1)
                with lock:
                    active[key] -= 1
                return Answer()

        agent = BlockingAgent([Answer()] * 4)
        orch = self.make(agent)
        threads = [
            threading.Thread(target=orch.ask, name=str(i), args=(h, "r" + str(i), q))
            for i, (h, q) in enumerate((("same", "same"), ("same", "same"), ("a", "different"), ("b", "different")))
        ]
        for thread in threads:
            thread.start()
        entered.wait(1); time.sleep(.03); release.set()
        for thread in threads:
            thread.join(2)
        self.assertEqual(1, maxima["same"])
        self.assertGreaterEqual(maxima["different"], 2)

    def test_timeout_stops_known_message(self):
        class TimeoutAgent(Agent):
            def ask(inner, sid, query, rid, *, progress=None, timeout_seconds=None):
                progress({"type": "agent_query", "message_id": "m-progress"})
                raise AgentError("timeout", True)
        agent = TimeoutAgent([Answer()])
        result = self.make(agent).ask("h1", "r1", "q")
        self.assertEqual("atomic_fallback", result["answer_mode"])
        self.assertEqual([("wk-session", "m-progress")], agent.stops)

    def test_agent_deadline_reserves_fallback_and_bounds_stop(self):
        class Clock:
            now = 0.0
            def __call__(self):
                return self.now
        clock = Clock()

        class DeadlineAgent(Agent):
            def __init__(inner):
                super().__init__([Answer()])
                inner.ask_timeouts, inner.stop_timeouts = [], []
            def ask(inner, sid, query, rid, *, progress=None, timeout_seconds=None):
                inner.ask_timeouts.append(timeout_seconds)
                progress({"type": "agent_query", "message_id": "m-progress"})
                clock.now += timeout_seconds
                raise AgentError("timeout", True)
            def stop(inner, sid, mid, *, timeout_seconds=None):
                inner.stop_timeouts.append(timeout_seconds)
                clock.now += timeout_seconds

        class DeadlineAtomic(Atomic):
            def __init__(inner):
                super().__init__()
                inner.timeouts = []
            def execute(inner, name, arguments, *, session_id, timeout_seconds=None):
                inner.timeouts.append(timeout_seconds)
                return super().execute(name, arguments, session_id=session_id, timeout_seconds=timeout_seconds)

        agent, atomic = DeadlineAgent(), DeadlineAtomic()
        result = self.make(agent, atomic, clock=clock).ask("h1", "r1", "q")
        self.assertEqual("atomic_fallback", result["answer_mode"])
        self.assertEqual([45.0], agent.ask_timeouts)
        self.assertEqual([2.0], agent.stop_timeouts)
        self.assertEqual([13.0], atomic.timeouts)
        self.assertLessEqual(clock.now, 60.0)

    def test_late_atomic_result_is_not_returned_as_success(self):
        class Clock:
            now = 0.0
            def __call__(self):
                return self.now
        clock = Clock()

        class LateAtomic(Atomic):
            def execute(inner, name, arguments, *, session_id, timeout_seconds=None):
                clock.now += timeout_seconds
                return super().execute(
                    name, arguments, session_id=session_id,
                    timeout_seconds=timeout_seconds,
                )

        result = self.make(
            Agent([AgentError(), AgentError()]), LateAtomic(), clock=clock
        ).ask("h1", "r1", "q")
        self.assertEqual("timeout", result["error"]["code"])
        self.assertEqual("failed", self.store.get_request("r1").status)

    def test_two_stores_create_one_mapping_and_both_requests_use_it(self):
        store_m = load_plugin_module("session_store")
        second_store = store_m.SessionStore(self.store.db_path)
        created = threading.Event()
        release = threading.Event()

        class SharedAgent(Agent):
            def __init__(inner):
                super().__init__([Answer()] * 2)
                inner.lock = threading.Lock()
            def create_session(inner, *, timeout_seconds=None):
                with inner.lock:
                    inner.created += 1
                created.set()
                release.wait(1)
                return "wk-shared"
            def ask(inner, session_id, query, request_id, *, progress=None, timeout_seconds=None):
                with inner.lock:
                    inner.calls.append((session_id, query, request_id))
                return Answer()

        agent = SharedAgent()
        orchestrators = (
            self.m.KnowledgeOrchestrator(self.store, agent, Atomic()),
            self.m.KnowledgeOrchestrator(second_store, agent, Atomic()),
        )
        results = []
        first = threading.Thread(target=lambda: results.append(
            orchestrators[0].ask("same", "r1", "q1")
        ))
        second = threading.Thread(target=lambda: results.append(
            orchestrators[1].ask("same", "r2", "q2")
        ))
        first.start(); created.wait(1); second.start(); time.sleep(.03); release.set()
        first.join(2); second.join(2)
        self.assertEqual(1, agent.created)
        self.assertEqual(2, len(results))
        self.assertEqual({"wk-shared"}, {call[0] for call in agent.calls})

    def test_mapping_owner_failure_releases_for_takeover(self):
        class FailOnceAgent(Agent):
            def create_session(inner, *, timeout_seconds=None):
                inner.created += 1
                if inner.created == 1:
                    raise AgentError("service_unavailable", True)
                return "wk-takeover"
        agent = FailOnceAgent([Answer()])
        first = self.make(agent).ask("h1", "r1", "q")
        second = self.make(agent).ask("h1", "r2", "q")
        self.assertFalse(first["ok"])
        self.assertEqual("agent", second["answer_mode"])
        self.assertEqual(2, agent.created)

    def test_mapping_conflict_deletes_orphan_and_uses_winner(self):
        winner = SimpleNamespace(weknora_session_id="wk-winner")
        class ConflictStore:
            def claim_mapping(inner, *_args):
                return SimpleNamespace(state="owner", token="token")
            def save_mapping(inner, *_args, **_kwargs):
                raise self.m.MappingConflictError("lost race")
            def get_mapping(inner, *_args):
                return winner
            def release_mapping_claim(inner, *_args):
                return True
        class DeletingAgent(Agent):
            def __init__(inner):
                super().__init__()
                inner.deleted = []
            def create_session(inner, *, timeout_seconds=None):
                return "wk-orphan"
            def delete_session(inner, session_id, *, timeout_seconds=None):
                inner.deleted.append(session_id)
        agent = DeletingAgent()
        orch = self.m.KnowledgeOrchestrator(ConflictStore(), agent, Atomic())
        mapping = orch._mapping("h1", "r1", orch.clock() + 10)
        self.assertIs(winner, mapping)
        self.assertEqual(["wk-orphan"], agent.deleted)

    def test_stale_save_delete_failure_preserves_original_error(self):
        original = RuntimeError("database save failed")
        class StaleStore:
            released = False
            def claim_mapping(inner, *_args):
                return SimpleNamespace(state="owner", token="old-token")
            def save_mapping(inner, *_args, **_kwargs):
                raise original
            def get_mapping(inner, *_args):
                return None
            def release_mapping_claim(inner, *_args):
                inner.released = True
                return False
        class BrokenDeleteAgent(Agent):
            def __init__(inner):
                super().__init__()
                inner.deleted = []
            def create_session(inner, *, timeout_seconds=None):
                return "wk-orphan"
            def delete_session(inner, session_id, *, timeout_seconds=None):
                inner.deleted.append(session_id)
                raise AgentError("service_unavailable", True)
        store, agent = StaleStore(), BrokenDeleteAgent()
        orch = self.m.KnowledgeOrchestrator(store, agent, Atomic())
        with self.assertRaises(RuntimeError) as raised:
            orch._mapping("h1", "r1", orch.clock() + 10)
        self.assertIs(original, raised.exception)
        self.assertEqual(["wk-orphan"], agent.deleted)
        self.assertTrue(store.released)

    def test_ambiguous_save_preserves_committed_created_session(self):
        committed = SimpleNamespace(weknora_session_id="wk-created")
        class AmbiguousStore:
            released = False
            def claim_mapping(inner, *_args):
                return SimpleNamespace(state="owner", token="token")
            def save_mapping(inner, *_args, **_kwargs):
                raise RuntimeError("commit acknowledgement lost")
            def get_mapping(inner, *_args):
                return committed
            def release_mapping_claim(inner, *_args):
                inner.released = True
                return False
        class TrackingAgent(Agent):
            def __init__(inner):
                super().__init__()
                inner.deleted = []
            def create_session(inner, *, timeout_seconds=None):
                return "wk-created"
            def delete_session(inner, session_id, *, timeout_seconds=None):
                inner.deleted.append(session_id)
        store, agent = AmbiguousStore(), TrackingAgent()
        orch = self.m.KnowledgeOrchestrator(store, agent, Atomic())
        self.assertIs(committed, orch._mapping("h1", "r1", orch.clock() + 10))
        self.assertEqual([], agent.deleted)
        self.assertTrue(store.released)

    def test_oversized_result_is_cached_as_terminal_error(self):
        agent = Agent([Answer("x" * (2 * 1024 * 1024))])
        orch = self.make(agent)
        first = orch.ask("h1", "r1", "q")
        second = orch.ask("h1", "r1", "q")
        self.assertEqual("result_too_large", first["error"]["code"])
        self.assertEqual(first, second)
        self.assertEqual(1, len(agent.calls))
        self.assertEqual("completed", self.store.get_request("r1").status)

    def test_result_below_cache_boundary_is_cached_normally(self):
        text = "x" * (1024 * 1024 - 1000)
        agent = Agent([Answer(text, sources=[], tools=[])])
        orch = self.make(agent)
        first = orch.ask("h1", "r1", "q")
        second = orch.ask("h1", "r1", "q")
        self.assertEqual("agent", first["answer_mode"])
        self.assertEqual(first, second)
        self.assertEqual(1, len(agent.calls))

    def test_two_failures_fallback_once_with_label(self):
        agent, atomic = Agent([AgentError(), AgentError()]), Atomic()
        result = self.make(agent, atomic).ask("h1", "r1", "q")
        self.assertEqual("atomic_fallback", result["answer_mode"])
        self.assertIn("降级", result["text"])
        self.assertEqual(1, len(atomic.calls))
        self.assertEqual(("weknora_knowledge_search", {"queries": ["q"]}, "wk-session"), atomic.calls[0][:3])

    def test_empty_answer_falls_back(self):
        result = self.make(Agent([Answer(""), Answer("")])).ask("h1", "r1", "q")
        self.assertEqual("atomic_fallback", result["answer_mode"])

    def test_fallback_failure_is_typed_and_failed(self):
        atomic = Atomic(AgentError("atomic_failed", False))
        result = self.make(Agent([AgentError(), AgentError()]), atomic).ask("h1", "r1", "q")
        self.assertEqual("atomic_failed", result["error"]["code"])
        self.assertEqual("failed", self.store.get_request("r1").status)

    def test_stale_cas_cannot_overwrite(self):
        agent = Agent([AgentError(), AgentError()])
        original = self.store.complete_request
        def stale(*args, **kwargs):
            raise self.m.StaleRequestClaimError("stale")
        self.store.complete_request = stale
        result = self.make(agent).ask("h1", "r1", "q")
        self.assertEqual("stale_request", result["error"]["code"])
        self.store.complete_request = original


if __name__ == "__main__":
    unittest.main()
