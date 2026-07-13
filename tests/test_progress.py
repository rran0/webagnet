import asyncio
import unittest

from support import load_plugin_module


class ProgressTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.progress = load_plugin_module("progress")

    def test_all_public_stages_have_safe_labels(self):
        tracker = self.progress.ProgressTracker()
        expected = [
            "understanding", "retrieving", "organizing",
            "completed", "timed_out", "failed",
        ]
        for stage in expected:
            event = tracker.emit(stage, stage)
            self.assertEqual(stage, event.stage)
            self.assertNotIn("thought", event.label.lower())
            self.assertNotIn("reasoning", event.label.lower())

    def test_duplicate_stage_is_coalesced(self):
        tracker = self.progress.ProgressTracker()
        self.assertIsNotNone(tracker.emit("employee-a", "retrieving"))
        self.assertIsNone(tracker.emit("employee-a", "retrieving"))
        self.assertIsNotNone(tracker.emit("employee-b", "retrieving"))

    def test_terminal_stage_resets_session(self):
        tracker = self.progress.ProgressTracker()
        tracker.emit("employee-a", "completed")
        self.assertIsNotNone(tracker.emit("employee-a", "completed"))

    def test_budget_returns_result(self):
        async def operation():
            return "ok"

        result = asyncio.run(self.progress.run_with_budget(
            operation, timeout_seconds=0.1
        ))
        self.assertEqual("ok", result)

    def test_budget_cancels_timed_out_operation(self):
        cancelled = []

        async def operation():
            try:
                await asyncio.sleep(1)
            except asyncio.CancelledError:
                cancelled.append(True)
                raise

        with self.assertRaises(TimeoutError):
            asyncio.run(self.progress.run_with_budget(
                operation, timeout_seconds=0.01
            ))
        self.assertEqual([True], cancelled)


if __name__ == "__main__":
    unittest.main()
