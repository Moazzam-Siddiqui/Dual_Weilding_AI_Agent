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
from duel_agent.github import GitHubRepoError, parse_github_url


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
            self.assertFalse(list(root.rglob("__pycache__")))

    def test_quick_scan_skips_test_suites_and_prunes_generated_folders(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "app.py").write_text("answer = 42\n", encoding="utf-8")
            (root / "tests").mkdir()
            (root / "tests" / "test_slow.py").write_text("import time\n", encoding="utf-8")
            (root / ".git").mkdir()
            (root / ".git" / "broken.py").write_text("def broken(:\n", encoding="utf-8")
            report = run_harness(root, full=False)
            self.assertEqual(report.mode, "quick")
            self.assertTrue(report.passed)
            tests = next(check for check in report.checks if check.name == "Python tests")
            self.assertEqual(tests.status, "skipped")
            syntax = next(check for check in report.checks if check.name == "Python syntax")
            self.assertEqual(syntax.summary, "Parsed 2 Python files successfully.")

    def test_harness_checks_static_site_markup_and_css(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "index.html").write_text("<!doctype html><html lang='en'><head><title>Site</title><meta name='viewport' content='width=device-width, initial-scale=1'><link rel='stylesheet' href='style.css'></head><body><main id='main'><h1>Welcome</h1><a href='#main'>Start</a></main></body></html>", encoding="utf-8")
            (root / "style.css").write_text("main { color: #fff; }\n", encoding="utf-8")
            report = run_harness(root, full=False)
            self.assertTrue(report.passed)
            self.assertEqual({check.name for check in report.checks}, {"HTML structure", "CSS structure", "Test execution"})

    def test_harness_reports_broken_html_links_and_css_blocks(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "index.html").write_text("<!doctype html><html><head><link rel='stylesheet' href='missing.css'></head><body><h1 id='x'>One</h1><h1 id='x'>Two</h1><img src='image.png'></body></html>", encoding="utf-8")
            (root / "style.css").write_text(".card { color: red;\n", encoding="utf-8")
            report = run_harness(root, full=False)
            self.assertFalse(report.passed)
            self.assertIn("missing.css", report.failures[0].details)
            css = next(check for check in report.failures if check.name == "CSS structure")
            self.assertIn("unclosed", css.details)

    def test_harness_detects_nested_devops_manifests_and_placeholder_tests(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            app = root / "app"
            app.mkdir()
            (app / "package.json").write_text(json.dumps({"scripts": {"test": "echo \\\"Error: no test specified\\\" && exit 1"}}), encoding="utf-8")
            (app / "app.js").write_text("console.log('ok');\n", encoding="utf-8")
            (root / "docker").mkdir()
            (root / "docker" / "Dockerfile").write_text("FROM node:20\n", encoding="utf-8")
            (root / "jenkins").mkdir()
            (root / "jenkins" / "Jenkinsfile").write_text("pipeline { agent any }\n", encoding="utf-8")
            report = run_harness(root, full=False)
            self.assertTrue(report.passed)
            detection = next(check for check in report.checks if check.name == "Project detection")
            self.assertIn("Node package: app", detection.summary)
            self.assertIn("Docker: docker/Dockerfile", detection.summary)
            self.assertIn("Jenkins pipeline: jenkins/Jenkinsfile", detection.summary)
            node_tests = next(check for check in report.checks if check.name.startswith("Node tests"))
            self.assertEqual(node_tests.status, "skipped")
            self.assertIn("placeholder", node_tests.summary)
            quick_test_execution = next(check for check in report.checks if check.name == "Test execution")
            self.assertIn("Quick scan", quick_test_execution.summary)

            full_report = run_harness(root, full=True)
            self.assertEqual(full_report.mode, "full")
            full_test_execution = next(check for check in full_report.checks if check.name == "Test execution")
            self.assertIn("no runnable automated test suites", full_test_execution.summary)
            self.assertNotEqual(quick_test_execution.summary, full_test_execution.summary)
            self.assertIn("QUICK SCAN", report.to_markdown())
            self.assertIn("FULL SUITE", full_report.to_markdown())

    def test_harness_fails_invalid_json_yaml_and_dockerfile(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "app").mkdir()
            (root / "app" / "package.json").write_text('{ "scripts": ', encoding="utf-8")
            (root / ".github" / "workflows").mkdir(parents=True)
            (root / ".github" / "workflows" / "ci.yml").write_text("jobs: [broken\n", encoding="utf-8")
            (root / "Dockerfile").write_text("BROKEN command\n", encoding="utf-8")
            report = run_harness(root, full=False)
            self.assertFalse(report.passed)
            failed_names = {check.name for check in report.failures}
            self.assertIn("JSON configuration", failed_names)
            self.assertIn("YAML configuration", failed_names)
            self.assertIn("Dockerfile structure", failed_names)


class RepositoryToolTests(unittest.TestCase):
    def test_write_and_read_stay_inside_workspace(self):
        with tempfile.TemporaryDirectory() as temp:
            tools = RepositoryTools(temp)
            result = tools.dispatch("write_file", {"path": "src/example.py", "content": "answer = 42\n", "reason": "test"})
            self.assertIn("Updated", result)
            self.assertIn("1: answer = 42", tools.dispatch("read_file", {"path": "src/example.py"}))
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

    def test_read_only_tools_reject_file_writes(self):
        with tempfile.TemporaryDirectory() as temp:
            tools = RepositoryTools(temp, read_only=True)
            result = tools.dispatch("write_file", {"path": "bugfix.py", "content": "fixed = True", "reason": "test"})
            self.assertIn("read-only", result)
            self.assertFalse((Path(temp) / "bugfix.py").exists())


class AgentLoopTests(unittest.TestCase):
    def test_tool_schemas_are_strict_and_reject_extra_arguments(self):
        for tool in agent_module.TOOL_DEFINITIONS:
            function = tool["function"]
            self.assertTrue(function["strict"])
            self.assertFalse(function["parameters"]["additionalProperties"])
            self.assertEqual(set(function["parameters"]["required"]), set(function["parameters"]["properties"]))

    def test_config_only_changes_use_quick_harness_and_code_changes_use_full_suite(self):
        self.assertFalse(agent_module._needs_full_suite(["render.yaml", "README.md"]))
        self.assertTrue(agent_module._needs_full_suite(["src/app.py"]))

    def test_new_render_yaml_uses_target_context_without_read_round_trip(self):
        class FakeGroq:
            instances = []

            def __init__(self, api_key):
                self.instances.append(self)
                self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))
                self.calls = 0

            def create(self, **kwargs):
                self.calls += 1
                if self.calls == 1:
                    prompt = kwargs["messages"][0]["content"]
                    if "Requested file `render.yaml` does not exist yet." not in prompt:
                        raise AssertionError("Forge should know the named target is new before its first tool call")
                    call = SimpleNamespace(id="call-1", function=SimpleNamespace(name="write_file", arguments=json.dumps({
                        "path": "render.yaml",
                        "content": "services:\n  - type: web\n    name: demo\n    env: python\n    buildCommand: pip install -r requirements.txt\n    startCommand: uvicorn app:app\n",
                        "reason": "Add the requested Render service configuration",
                    })))
                    message = SimpleNamespace(content=None, tool_calls=[call])
                else:
                    message = SimpleNamespace(content="Added and checked render.yaml.", tool_calls=None)
                return SimpleNamespace(choices=[SimpleNamespace(message=message)])

        with tempfile.TemporaryDirectory() as temp, patch.dict("os.environ", {"GROQ_API_KEYY": "test-only-key"}), patch.object(agent_module, "Groq", FakeGroq):
            result = agent_module.run_agent("builder", "Create a simple render.yaml for the web app", temp, max_iterations=1)
            self.assertEqual(FakeGroq.instances[-1].calls, 2)
            self.assertTrue(result["passed"])
            self.assertEqual(result["changes"][0]["path"], "render.yaml")

    def test_agent_tool_loop_writes_file_runs_harness_and_returns_diff(self):
        class FakeGroq:
            def __init__(self, api_key):
                self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))
                self.calls = 0

            def create(self, **_kwargs):
                self.calls += 1
                if self.calls == 1:
                    call = SimpleNamespace(id="call-1", function=SimpleNamespace(name="read_file", arguments=json.dumps({"path": "app.py", "start_line": None, "max_lines": 120})))
                    message = SimpleNamespace(content=None, tool_calls=[call])
                elif self.calls == 2:
                    call = SimpleNamespace(id="call-2", function=SimpleNamespace(name="write_file", arguments=json.dumps({"path": "app.py", "content": "answer = 42\n", "reason": "fixture"})))
                    message = SimpleNamespace(content=None, tool_calls=[call])
                else:
                    message = SimpleNamespace(content="Implemented the requested change.", tool_calls=None)
                return SimpleNamespace(choices=[SimpleNamespace(message=message)])

        with tempfile.TemporaryDirectory() as temp, patch.dict("os.environ", {"GROQ_API_KEYY": "test-only-key"}), patch.object(agent_module, "Groq", FakeGroq):
            result = agent_module.run_agent("builder", "Create a basic Python file", temp, max_iterations=2)
            self.assertTrue(result["passed"])
            self.assertEqual((Path(temp) / "app.py").read_text(encoding="utf-8"), "answer = 42\n")
            self.assertIn("app.py", result["changes"][0]["path"])

    def test_agent_retries_tool_parse_failure_with_fallback_model(self):
        class FakeGroq:
            def __init__(self, api_key):
                self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))
                self.models = []

            def create(self, **kwargs):
                self.models.append(kwargs["model"])
                if "tools" in kwargs:
                    self.assert_single_tool(kwargs)
                if len(self.models) < 3:
                    raise RuntimeError("400 output_parse_failed")
                message = SimpleNamespace(content="Repository reviewed.", tool_calls=None)
                return SimpleNamespace(choices=[SimpleNamespace(message=message)])

            def assert_single_tool(self, kwargs):
                if kwargs.get("parallel_tool_calls") is not False:
                    raise AssertionError("tool calls should be serialized")
                if kwargs["model"].startswith("openai/gpt-oss-") and kwargs.get("include_reasoning") is not False:
                    raise AssertionError("GPT-OSS reasoning should be hidden for tool calls")

        with tempfile.TemporaryDirectory() as temp, patch.dict("os.environ", {"GROQ_API_KEYY": "test-only-key"}), patch.object(agent_module, "Groq", FakeGroq):
            result = agent_module.run_agent("builder", "Review this repository", temp, model="custom-model", max_iterations=1)
            self.assertFalse(result["error"])
            self.assertEqual(result["summary"], "Repository reviewed.")

    def test_sentinel_is_audit_only_and_has_no_write_tool(self):
        class FakeGroq:
            def __init__(self, api_key):
                self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

            def create(self, **kwargs):
                names = {tool["function"]["name"] for tool in kwargs["tools"]}
                if "write_file" in names:
                    raise AssertionError("Sentinel must not receive the write tool")
                if "read-only" not in kwargs["messages"][0]["content"].casefold():
                    raise AssertionError("Sentinel's audit instructions must be explicit")
                message = SimpleNamespace(content="## High: error path is unhandled\nEvidence: app.py:12", tool_calls=None)
                return SimpleNamespace(choices=[SimpleNamespace(message=message)])

        with tempfile.TemporaryDirectory() as temp, patch.dict("os.environ", {"GROQ_API_KEYY": "test-only-key"}), patch.object(agent_module, "Groq", FakeGroq):
            result = agent_module.run_agent("debugger", "Audit for bugs", temp)
            self.assertIn("High", result["summary"])
            self.assertEqual(result["changes"], [])
            self.assertTrue(result["passed"])

    def test_sentinel_always_generates_final_report_after_read_budget(self):
        class FakeGroq:
            def __init__(self, api_key):
                self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))
                self.calls = 0

            def create(self, **kwargs):
                self.calls += 1
                if "tools" not in kwargs:
                    message = SimpleNamespace(content="## Confirmed bug\\n- `app.js:12`: unhealthy state never recovers.", tool_calls=None)
                    return SimpleNamespace(choices=[SimpleNamespace(message=message)])
                call = SimpleNamespace(id=f"call-{self.calls}", function=SimpleNamespace(name="list_files", arguments=json.dumps({"limit": 5})))
                message = SimpleNamespace(content=None, tool_calls=[call])
                return SimpleNamespace(choices=[SimpleNamespace(message=message)])

        with tempfile.TemporaryDirectory() as temp, patch.dict("os.environ", {"GROQ_API_KEYY": "test-only-key"}), patch.object(agent_module, "Groq", FakeGroq):
            result = agent_module.run_agent("debugger", "Audit for bugs", temp)
            self.assertIn("Confirmed bug", result["summary"])
            self.assertEqual(result["changes"], [])
            self.assertTrue(result["passed"])

    def test_partial_write_is_reported_when_a_later_tool_call_fails(self):
        class FakeGroq:
            def __init__(self, api_key):
                self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))
                self.calls = 0

            def create(self, **_kwargs):
                self.calls += 1
                if self.calls == 1:
                    call = SimpleNamespace(id="call-1", function=SimpleNamespace(name="write_file", arguments=json.dumps({"path": "index.html", "content": "<h1>Demo</h1>\n", "reason": "fixture"})))
                    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=None, tool_calls=[call]))])
                raise RuntimeError("400 output_parse_failed")

        with tempfile.TemporaryDirectory() as temp, patch.dict("os.environ", {"GROQ_API_KEYY": "test-only-key"}), patch.object(agent_module, "Groq", FakeGroq):
            result = agent_module.run_agent("builder", "Create a simple demo page", temp, max_iterations=1)
            self.assertIn("Partial work", result["summary"])
            self.assertIn("Earlier edits were applied", result["error"])
            self.assertEqual(result["changes"][0]["path"], "index.html")

    def test_agent_retries_tpm_limit_with_shorter_context_and_output(self):
        class FakeClient:
            def __init__(self):
                self.calls = []
                self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

            def create(self, **kwargs):
                self.calls.append(kwargs)
                if len(self.calls) == 1:
                    raise RuntimeError("Request too large: tokens per minute (TPM): Limit 8000, Requested 8542; code rate_limit_exceeded")
                message = SimpleNamespace(content="Continued with a smaller request.", tool_calls=None)
                return SimpleNamespace(choices=[SimpleNamespace(message=message)])

        client = FakeClient()
        history = [{"role": "user", "content": "Review this repository."},
                   {"role": "assistant", "content": None, "tool_calls": [{"function": {"arguments": "x" * 12_000}}]},
                   {"role": "tool", "content": "Earlier file content " * 1_000}]
        response = agent_module._create_completion(client, "openai/gpt-oss-120b", history, [], lambda _event: None)
        self.assertEqual(response.choices[0].message.content, "Continued with a smaller request.")
        self.assertEqual(client.calls[1]["max_completion_tokens"], 900)
        self.assertLess(sum(len(message.get("content") or "") for message in client.calls[1]["messages"]), 6_000)


class GitHubUrlTests(unittest.TestCase):
    def test_parses_repository_and_branch_links(self):
        repo = parse_github_url("https://github.com/Moazzam-Siddiqui/Dual_Weilding_AI_Agent/tree/main/src")
        self.assertEqual(repo["owner"], "Moazzam-Siddiqui")
        self.assertEqual(repo["repo"], "Dual_Weilding_AI_Agent")
        self.assertEqual(repo["branch"], "main")
        self.assertEqual(repo["clone_url"], "https://github.com/Moazzam-Siddiqui/Dual_Weilding_AI_Agent.git")

    def test_rejects_non_github_hosts(self):
        with self.assertRaises(GitHubRepoError):
            parse_github_url("https://example.com/owner/repo")


if __name__ == "__main__":
    unittest.main()
