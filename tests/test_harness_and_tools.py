from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
import sys
import json
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import duel_agent.agent as agent_module
from duel_agent.agent import RepositoryTools
from duel_agent.harness import run_harness


class HarnessTests(unittest.TestCase):
    def test_harness_reports_python_syntax_failure(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "broken.py").write_text("def broken(:\n", encoding="utf-8")
            report = run_harness(root)
            self.assertFalse(report.passed)
            self.assertEqual(report.failures[0].name, "Python syntax")

    def test_harness_passes_valid_python(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "app.py").write_text("answer = 42\n", encoding="utf-8")
            report = run_harness(root)
            self.assertTrue(report.passed)


class RepositoryToolTests(unittest.TestCase):
    def test_write_and_read_stay_inside_workspace(self):
        with tempfile.TemporaryDirectory() as temp:
            tools = RepositoryTools(temp)
            result = tools.dispatch("write_file", {"path": "src/example.py", "content": "answer = 42\n", "reason": "test"})
            self.assertIn("Updated", result)
            self.assertEqual(tools.dispatch("read_file", {"path": "src/example.py"}), "answer = 42\n")
            self.assertIn("escapes", tools.dispatch("read_file", {"path": "../outside.py"}))

    def test_secret_file_write_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            tools = RepositoryTools(temp)
            result = tools.dispatch("write_file", {"path": ".env", "content": "SECRET=bad", "reason": "test"})
            self.assertIn("protected", result)
            self.assertFalse((Path(temp) / ".env").exists())

    def test_secret_file_read_is_rejected_and_not_listed(self):
        with tempfile.TemporaryDirectory() as temp:
            (Path(temp) / ".env").write_text("GROQ_API_KEYY=do-not-read", encoding="utf-8")
            tools = RepositoryTools(temp)
            self.assertIn("protected", tools.dispatch("read_file", {"path": ".env"}))
            self.assertNotIn(".env", tools.dispatch("list_files", {}))


class AgentLoopTests(unittest.TestCase):
    def test_agent_tool_loop_writes_file_runs_harness_and_returns_diff(self):
        class FakeGroq:
            def __init__(self, api_key):
                self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))
                self.calls = 0

            def create(self, **_kwargs):
                self.calls += 1
                if self.calls == 1:
                    call = SimpleNamespace(id="call-1", function=SimpleNamespace(name="write_file", arguments=json.dumps({"path": "app.py", "content": "answer = 42\n", "reason": "fixture"})))
                    message = SimpleNamespace(content=None, tool_calls=[call])
                else:
                    message = SimpleNamespace(content="Implemented the requested change.", tool_calls=None)
                return SimpleNamespace(choices=[SimpleNamespace(message=message)])

        with tempfile.TemporaryDirectory() as temp, patch.dict("os.environ", {"GROQ_API_KEYY": "test-only-key"}), patch.object(agent_module, "Groq", FakeGroq):
            result = agent_module.run_agent("builder", "Create a basic Python file", temp, max_iterations=2)
            self.assertTrue(result["passed"])
            self.assertEqual((Path(temp) / "app.py").read_text(encoding="utf-8"), "answer = 42\n")
            self.assertIn("app.py", result["changes"][0]["path"])


if __name__ == "__main__":
    unittest.main()
