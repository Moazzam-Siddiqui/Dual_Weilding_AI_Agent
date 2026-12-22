"""Exercise throttled Groq calls without real waits or network access."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from tests.test_agent_evidence import agent, response
from duel_agent.rate_limits import GroqBusy, RateWindow, retry_seconds


def busy(delay=None, message="Rate limited"):
    exc = RuntimeError(message)
    exc.status_code = 429
    exc.response = SimpleNamespace(headers={} if delay is None else {"retry-after": str(delay)})
    return exc


class RateLimitTests(unittest.TestCase):
    def setUp(self):
        self.client = Mock()
        self.create = self.client.chat.completions.create
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name)
        self.now = 1000.0
        self.delays = []
        self.deadlines = {}
        self.events = []
        for p in (patch.object(agent, "get_api_key", return_value="fixture"),
                  patch.object(agent, "Groq", return_value=self.client),
                  patch("duel_agent.rate_limits.time.monotonic", side_effect=lambda: self.now),
                  patch("duel_agent.rate_limits.time.sleep", side_effect=self.pause)):
            p.start()
            self.addCleanup(p.stop)

    def pause(self, seconds):
        self.delays.append(seconds)
        self.now += seconds

    def run_task(self, mode, task):
        return agent.run_agent(mode, task, self.root, model_limits={agent.FALLBACK_MODEL: 512},
                               model_cooldowns=self.deadlines, on_event=self.events.append)

    def test_waits_for_first_free_model_without_replaying_write(self):
        self.create.side_effect = [
            response(name="write_file", path="app.py", content="count = 2\n", reason="fixture"),
            busy(19), busy(9), response("Updated app.py."),
        ]
        result = self.run_task("builder", "Create app.py with count 2.")
        self.assertTrue(result["passed"], result["error"])
        self.assertEqual(self.delays, [9.1])
        self.assertEqual(result["tool_calls"], 1)
        self.assertEqual(sum(e.startswith("Wrote ") for e in self.events), 1)
        self.assertEqual((self.root / "app.py").read_text(), "count = 2\n")
        calls = [call.kwargs for call in self.create.call_args_list]
        self.assertEqual(calls[1]["messages"], calls[-1]["messages"])
        self.assertEqual(calls[-1]["max_completion_tokens"], 512)
        self.assertEqual(calls[-1]["model"], agent.FALLBACK_MODEL)
        self.assertIn(agent.MODEL_DEFAULT, self.deadlines)

    def test_report_handoff_and_expiry_use_one_session_clock(self):
        (self.root / "app.py").write_text("count = 2\n")
        self.create.side_effect = [busy(16), response("Inspected app.py:1."),
                                   response("Reviewed app.py."), response("Reviewed again.")]
        audit = self.run_task("debugger", "")
        self.assertTrue(audit["passed"])
        self.assertNotIn("tools", self.create.call_args.kwargs)
        self.run_task("builder", "Review the code.")
        self.assertEqual(self.create.call_args.kwargs["model"], agent.FALLBACK_MODEL)
        self.assertEqual(self.create.call_args.kwargs["max_completion_tokens"], 512)
        self.now += 17
        self.run_task("builder", "Review again.")
        self.assertEqual(self.create.call_args.kwargs["model"], agent.MODEL_DEFAULT)
        self.assertEqual(self.create.call_count, 4)
        self.assertFalse(self.delays)

    def test_long_wait_keeps_diff_blocks_incomplete_run_and_avoids_more_requests(self):
        self.create.side_effect = [
            response(name="write_file", path="app.py", content="value = 1", reason="fixture"),
            busy(240), busy(150),
        ]
        result = self.run_task("builder", "Create app.py")
        self.assertFalse(result["passed"])
        self.assertIn("3m", result["error"])
        self.assertIn("Partial work", result["summary"])
        self.assertIn("+value = 1", result["changes"][0]["diff"])
        self.assertFalse(self.run_task("builder", "Review app.py")["passed"])
        self.assertEqual(self.create.call_count, 3)
        self.assertFalse(self.delays)

    def test_report_only_exhaustion_explains_local_summary(self):
        (self.root / "app.py").write_text("count = 1\n")
        self.create.side_effect = [busy(90), busy(80)]
        result = self.run_task("debugger", "")
        self.assertTrue(result["local_summary"])
        self.assertIn("80s", result["review_note"])
        self.assertEqual(result["evaluation"]["status"], "review")
        self.assertFalse(result["fix_supported"])
        self.assertEqual(self.create.call_count, 2)

    def test_wait_budget_is_per_run_and_invalid_delays_are_bounded(self):
        rates = RateWindow()
        send = Mock(side_effect=[busy(35), "ok", busy(30)])
        self.assertEqual(rates.request("small", send), "ok")
        with self.assertRaisesRegex(GroqBusy, "30s"):
            rates.request("small", send)
        self.assertEqual(self.delays, [35.1])
        self.assertEqual(retry_seconds(busy("unknown")), 5)
        error = busy()
        error.body = {"error": {"message": "Please try again in 1m3.5s."}}
        self.assertEqual(retry_seconds(error), 63.5)
        self.assertAlmostEqual(retry_seconds(busy(message="Please try again in 350ms.")), 0.35)

    def test_unknown_reset_delay_retries_once_and_stops(self):
        send = Mock(side_effect=busy())
        with self.assertRaises(GroqBusy):
            RateWindow(fallback="second").request("first", send)
        self.assertEqual(self.delays, [5.1])
        self.assertEqual(send.call_count, 3)
