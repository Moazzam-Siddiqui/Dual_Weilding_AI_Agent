"""Offline checks for code tracing, edit feedback and evidence review."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
from groq import BadRequestError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from duel_agent import agent
from duel_agent.prompts import audit_request


def response(text=None, name=None, **args):
    calls = [SimpleNamespace(id="call", function=SimpleNamespace(name=name, arguments=json.dumps(args)))] if name else []
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text, tool_calls=calls))])


def output_limit_error(cap=512):
    message = (f"\x60max_completion_tokens\x60 must be less than or equal to \x60{cap}\x60, the maximum value for "
               "\x60max_completion_tokens\x60 is less than the \x60context_window\x60 for this model")
    body = {"error": {"message": message, "type": "invalid_request_error", "param": "max_completion_tokens"}}
    request = httpx.Request("POST", "https://example.invalid")
    return BadRequestError(message, response=httpx.Response(400, request=request, json=body), body=body)


class AgentEvidenceTests(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name)
        self.tools = agent.RepositoryTools(self.root, read_only=True)

    def write(self, name, source):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")

    def test_output_limit_preserves_full_task_and_applies_to_later_calls_and_summary(self):
        self.write("app.py", "count = 1\n")
        client = Mock()
        create = client.chat.completions.create
        create.side_effect = [
            output_limit_error(),
            response(name="read_file", path="app.py"),
            response(name="replace_text", path="app.py", old="count = 1", new="count = 2", reason="requested"),
            response("Updated app.py."),
        ]
        task = "Update count to 2.\n" + "Full audit line.\n" * 250 + "Keep this last instruction."
        with patch.object(agent, "get_api_key", return_value="local"), patch.object(agent, "Groq", return_value=client), \
                patch.object(agent, "MAX_TOOL_CALLS_PER_PASS", 2):
            result = agent.run_agent("builder", task, self.root, model="small-model")
        self.assertTrue(result["passed"], result["error"])
        self.assertEqual((self.root / "app.py").read_text(), "count = 2\n")
        calls = [c.kwargs for c in create.call_args_list]
        self.assertEqual([c["max_completion_tokens"] for c in calls], [2000, 512, 512, 512])
        self.assertEqual(calls[0]["messages"], calls[1]["messages"])
        self.assertEqual(calls[0]["tools"], calls[1]["tools"])
        self.assertNotIn("tools", calls[-1])
        for call in calls:
            self.assertEqual(call["model"], "small-model")
            self.assertIn(task, "\n".join(m["content"] for m in call["messages"]))

    def test_text_only_request_learns_model_specific_cap(self):
        client = Mock()
        limits = {}
        create = client.chat.completions.create
        create.side_effect = [output_limit_error(384), response("Audit"), response("Review"), response("Other")]
        for model in ("small", "small", "large"):
            self.assertTrue(agent._report_text(client, model, "debugger", "evidence", limits=limits))
        self.assertEqual([c.kwargs["max_completion_tokens"] for c in create.call_args_list], [1500, 384, 384, 1500])
        self.assertEqual(limits, {"small": 384})

    def test_handoff_uses_same_model_limit_and_preserves_original_task(self):
        self.write("app.py", "count = 1\nvalue = 2\n")
        client = Mock()
        limits = {}
        create = client.chat.completions.create
        create.side_effect = [output_limit_error(), response(
            "High · app.py:1-2 starts at one.\nFORGE_FIX:\napp.py:1 Start at zero and check the result."),
            response("Reviewed the evidence.")]
        with patch.object(agent, "get_api_key", return_value="local"), patch.object(agent, "Groq", return_value=client):
            task = "Review app.py " + "原始请求 " * 300
            audit = agent.run_agent("debugger", task, self.root, model_limits=limits)
            self.assertTrue(audit["fix_supported"])
            draft = audit_request(task, audit["summary"], audit["fix_prompt"])
            budget = agent.task_budget("builder", draft, agent.MODEL_DEFAULT, limits)
            self.assertEqual(budget.output, 512)
            agent.run_agent("builder", draft, self.root, model_limits=limits)
        self.assertEqual(create.call_count, 3)
        self.assertEqual(create.call_args.kwargs["max_completion_tokens"], 512)
        self.assertIn(draft, create.call_args.kwargs["messages"][0]["content"])

    def test_blank_audit_of_fully_read_project_needs_only_a_report(self):
        self.write("app.py", "print(1 / 0)\n")
        client = Mock()
        create = client.chat.completions.create
        create.side_effect = [output_limit_error(), response("Division by zero in app.py:1.")]
        limits = {}
        with patch.object(agent, "get_api_key", return_value="local"), patch.object(agent, "Groq", return_value=client):
            audit = agent.run_agent("debugger", "", self.root, model_limits=limits)
        self.assertEqual(audit["tool_calls"], 0)
        self.assertNotIn("tools", create.call_args.kwargs)
        self.assertIn("app.py:1 | print(1 / 0)", create.call_args.kwargs["messages"][-1]["content"])
        self.assertEqual(limits, {agent.MODEL_DEFAULT: 512})
        self.assertTrue(audit["citations"][0]["matched"])

    def test_preflight_rejects_oversized_drafts_before_any_actions(self):
        with patch.object(agent, "get_api_key", return_value="local"), patch.object(agent, "Groq") as client, \
                patch.dict("os.environ", GROQ_REQUEST_TOKEN_BUDGET="8000"):
            for mode in ("builder", "debugger"):
                task = "Issue 🔎" * 3500
                self.assertTrue(agent.task_budget(mode, task, "small").warning)
                with self.assertRaisesRegex(ValueError, "full draft is preserved"):
                    agent.run_agent(mode, task, self.root, model="small")
            client.assert_not_called()

    def test_actual_request_counts_schema_and_trims_only_history(self):
        client = Mock()
        client.chat.completions.create.return_value = response("Reviewed.")
        task = "Review the entire audit " * 130 + "END"
        prompt, tools = agent._instructions("builder", task)
        with patch.dict("os.environ", GROQ_REQUEST_TOKEN_BUDGET="8000"):
            initial = agent.task_budget("builder", task, "test")
        total = initial.input_estimate + 300
        history = [{"role": "user", "content": prompt},
                   {"role": "user", "content": agent.OBSERVATIONS + "文" * 3000}]
        with patch.dict("os.environ", GROQ_REQUEST_TOKEN_BUDGET=str(total)):
            agent._create_completion(client, "test", history, tools, lambda _: None)
            sent = client.chat.completions.create.call_args.kwargs
            self.assertIn(task, sent["messages"][0]["content"])
            self.assertNotIn("文" * 3000, sent["messages"][0]["content"])
            budget = agent.request_budget(sent, {})
            self.assertLessEqual(budget.input_estimate + sent["max_completion_tokens"], total)
            self.assertGreater(budget.input_estimate, agent.request_budget({**sent, "tools": []}, {}).input_estimate)

    def test_unrelated_inspected_repair_location_needs_review(self):
        self.write("app.py", "count = 1\nvalue = 2\n")
        client = Mock()
        client.chat.completions.create.return_value = response(
            "High · app.py:1 starts at one.\nFORGE_FIX:\napp.py:2 change value")
        with patch.object(agent, "get_api_key", return_value="local"), patch.object(agent, "Groq", return_value=client):
            result = agent.run_agent("debugger", "Review app.py", self.root)
        self.assertFalse(result["fix_supported"])
        self.assertEqual(result["evaluation"]["status"], "review")
        self.assertTrue(result["fix_prompt"])

    def test_invalid_actions_never_reach_dispatch(self):
        for mode, message in [
            ("debugger", response(name="write_file", path="app.py", content="bad", reason="denied")),
            ("builder", response(name="write_file", path="app.py", content="bad", reason="x", shell=True)),
            ("builder", response(name="read_file", path="app.py", start_line=True)),
            ("builder", response(name="replace_text", path="app.py", old="a", new="b")),
        ]:
            client = Mock()
            client.chat.completions.create.side_effect = [message, response("No edits made.")]
            with patch.object(agent, "get_api_key", return_value="local"), patch.object(agent, "Groq", return_value=client), \
                    patch.object(agent.RepositoryTools, "dispatch") as dispatch:
                agent.run_agent(mode, "Review app.py", self.root)
                dispatch.assert_not_called()

    def test_unsupported_test_claim_preserves_actual_edits_for_review(self):
        client = Mock()
        client.chat.completions.create.side_effect = [
            response(name="write_file", path="app.py", content="answer = 42", reason="answer"),
            response("Updated app.py. All tests passed."),
        ]
        with patch.object(agent, "get_api_key", return_value="local"), patch.object(agent, "Groq", return_value=client):
            result = agent.run_agent("builder", "Create app.py", self.root)
        self.assertTrue(result["iterations"][-1]["passed"])
        self.assertFalse(result["passed"])
        self.assertEqual(result["evaluation"]["status"], "blocked")
        self.assertTrue(result["local_summary"])
        self.assertNotIn("tests passed", result["summary"])
        self.assertIn("+answer = 42", result["changes"][0]["diff"])

    def test_answer_grading_uses_verified_paths_scope_and_test_results(self):
        report = {"passed": True, "checks": [{"name": "Python tests", "status": "passed"}]}
        result = dict(changes=[{"path": "app.py"}], iterations=[report], summary="Updated app.py. All tests passed.")
        self.assertEqual(agent.evaluate_answer("builder", result, ("app.py",))["status"], "supported")
        self.assertEqual(agent.evaluate_answer("builder", result, ("other.py",))["status"], "blocked")
        result["summary"] = "Updated unrelated.py."
        self.assertEqual(agent.evaluate_answer("builder", result)["status"], "review")
        result.update(summary="Changed files: none.", changes=[])
        self.assertEqual(agent.evaluate_answer("builder", result)["status"], "review")
        result["summary"] = "Pushed to GitHub."
        self.assertEqual(agent.evaluate_answer("builder", result)["status"], "blocked")

    def test_limit_retry_is_bounded_and_ignores_unrelated_errors(self):
        client = Mock()
        params = {"model": "small", "max_completion_tokens": 2000}
        create = client.chat.completions.create
        create.side_effect = [output_limit_error(), output_limit_error(), RuntimeError("context_window limit 512")]
        with self.assertRaises(BadRequestError):
            agent._request_chat(client, params, {})
        with self.assertRaisesRegex(RuntimeError, "context_window"):
            agent._request_chat(client, params, {})
        self.assertEqual(create.call_count, 3)
        self.assertEqual(agent._completion_cap(RuntimeError(str(output_limit_error()))), 512)

    def test_short_cooldown_is_bounded_and_keeps_learned_limit(self):
        client = Mock()
        limited = RuntimeError("Too many tokens")
        limited.status_code = 429
        limited.response = SimpleNamespace(headers={"retry-after": "2"})
        create = client.chat.completions.create
        create.side_effect = [output_limit_error(), limited, limited, limited]
        params = {"model": "small", "max_completion_tokens": 2000}
        with patch.object(agent.time, "sleep") as sleep:
            with self.assertRaises(RuntimeError):
                agent._request_chat(client, params, {})
            self.assertEqual([c.kwargs["max_completion_tokens"] for c in create.call_args_list], [2000, 512, 512])
            limited.response.headers["retry-after"] = "120"
            with self.assertRaises(RuntimeError):
                agent._request_chat(client, params, {})
            sleep.assert_called_once_with(2.1)

    def test_truncated_action_after_output_limit_never_writes(self):
        client = Mock()
        incomplete = response(name="write_file", path="bad.py", content="bad", reason="cut off")
        incomplete.choices[0].finish_reason = "length"
        client.chat.completions.create.side_effect = [output_limit_error(), incomplete, response("Reviewed.")]
        with patch.object(agent, "get_api_key", return_value="local"), patch.object(agent, "Groq", return_value=client):
            result = agent.run_agent("builder", "Review app.py", self.root)
        self.assertEqual(result["tool_calls"], 0)
        self.assertFalse((self.root / "bad.py").exists())
        self.assertFalse(result["error"])

    def test_trace_finds_aliases_and_tests_and_ignores_secrets_and_comments(self):
        self.write("prices.py", "def price(amount):\n    return amount\n")
        self.write("api.py", "from prices import price as quote\nquote(5)\n# price(9)\n")
        self.write("tests/test_api.py", "from prices import price\nassert price(3) == 3\n")
        self.write("secrets.py", "price('private')\n")
        self.write("vendor/demo.py", "price('ignored')\n")
        result = self.tools.dispatch("trace_symbol", {"symbol": "price"})
        self.assertIn("definition prices.py:1", result)
        self.assertIn("call api.py:2: quote(5)", result)
        self.assertIn("test tests/test_api.py:2", result)
        self.assertEqual(set(self.tools.seen), {"prices.py", "api.py", "tests/test_api.py"})
        self.assertNotIn("api.py:3", result)
        self.assertIn("Tool error", self.tools.dispatch("trace_symbol", {"symbol": "price(5)"}))

    def test_trace_uses_word_boundaries_and_does_not_cache_stale_results(self):
        self.write("product.ts", "export function cost() { return 5; }\n")
        self.write("ui.ts", "costly();\ncost();\n")
        self.write("product.spec.ts", "expect(cost()).toBe(5);\n")
        result = self.tools.dispatch("trace_symbol", {"symbol": "cost"})
        self.assertIn("definition product.ts:1", result)
        self.assertIn("test product.spec.ts:1", result)
        self.assertIn("call ui.ts:2", result)
        self.assertNotIn("costly", result)
        self.write("ui.ts", "total();\n")
        self.assertNotIn("ui.ts", self.tools.dispatch("trace_symbol", {"symbol": "cost"}))

    def test_rejected_edit_gets_one_recovery_and_a_real_diff(self):
        self.write("app.py", "a = 1\nb = 1\n")
        client = Mock()
        create = client.chat.completions.create
        create.side_effect = [
            response(name="replace_text", path="app.py", old="1", new="2", reason="ambiguous"),
            response("Updated the value."),
            response(name="replace_text", path="app.py", old="b = 1", new="b = 2", reason="unique"),
            response("Updated b."),
        ]
        with patch.object(agent, "get_api_key", return_value="local"), patch.object(agent, "Groq", return_value=client):
            result = agent.run_agent("builder", "Change b to 2 in app.py", self.root)
        self.assertTrue(result["passed"], result)
        self.assertEqual(create.call_count, 4)
        self.assertIn("Possible anchor lines: 1, 2", create.call_args_list[2].kwargs["messages"][-1]["content"])
        receipt = create.call_args.kwargs["messages"][-1]["content"]
        self.assertIn("-b = 1\n+b = 2", receipt)
        self.assertEqual((self.root / "app.py").read_text(), "a = 1\nb = 2\n")

    def test_source_review_is_read_only_and_only_upgrades_on_success(self):
        self.write("app.py", "total = 0\nreturn_value = 5 / total\n")
        draft = "High impact at app.py:2"
        client = Mock()
        create = client.chat.completions.create
        create.side_effect = [RuntimeError("offline"), response("Wrong at app.py:900"),
                              response("Division by zero at app.py:2")]
        for _ in range(2):
            text, note = agent._review_citations(client, "model", "Audit", draft, self.tools)
            self.assertEqual(text, draft)
            self.assertFalse(self.tools.seen)
        text, note = agent._review_citations(client, "model", "Audit", draft, self.tools)
        self.assertIn("Division by zero", text)
        self.assertNotIn("tools", create.call_args.kwargs)
        self.assertIn("5 / total", create.call_args.kwargs["messages"][-1]["content"])
        self.assertEqual(self.tools.seen["app.py"][2], "return_value = 5 / total")
        agent._review_citations(client, "model", "Audit", text, self.tools)
        self.assertEqual(create.call_count, 3)

    def test_invalid_or_protected_references_do_not_trigger_model_requests(self):
        self.write("secrets.py", "secret = 1")
        client = Mock()
        draft = "secrets.py:1 missing.py:4 ../outside.py:1"
        self.assertEqual(agent._review_citations(client, "model", "Audit", draft, self.tools), (draft, ""))
        client.chat.completions.create.assert_not_called()

    def run_to_summary(self, mode, *summary_responses, edit=None):
        self.write("app.py", "value = 0\n")
        self.client = Mock()
        reads = [response(name="read_file", path="app.py") for _ in range(3)]
        actions = [edit] if edit else []
        self.client.chat.completions.create.side_effect = [*actions, *reads, *summary_responses]
        with patch.object(agent, "get_api_key", return_value="local"), patch.object(agent, "Groq", return_value=self.client):
            return agent.run_agent(mode, "Check _get_user_data in app.py", self.root, max_iterations=1)

    def test_summary_retries_without_replaying_actions_or_failed_generation(self):
        rejection = RuntimeError("400 tool_use_failed: Tool choice is none, but model called a tool. "
                                 'failed_generation: {"name":"repo_browser.search","arguments":{"path":"app.py"}}')
        result = self.run_to_summary("debugger", rejection, response("Insufficient evidence in app.py:1."))
        self.assertFalse(result["error"])
        self.assertFalse(result["local_summary"])
        self.assertEqual(result["tool_calls"], 3)
        self.assertTrue(result["citations"][0]["matched"])
        reports = self.client.chat.completions.create.call_args_list[3:]
        self.assertEqual([call.kwargs["model"] for call in reports], [agent.MODEL_DEFAULT, agent.FALLBACK_MODEL])
        for call in reports:
            params = call.kwargs
            self.assertNotIn("tools", params)
            self.assertNotIn("tool_choice", params)
            messages = params["messages"]
            self.assertEqual([m["role"] for m in messages], ["system", "user"])
            self.assertIn("_get_user_data", messages[1]["content"])
            self.assertIn("1: value = 0", messages[1]["content"])
            for forbidden in ("repo_browser.search", "tool_call_id", "trace_symbol", "Make one valid tool call"):
                self.assertNotIn(forbidden, str(messages))

    def test_two_rejected_summaries_preserve_forge_diff_and_verification(self):
        edit = response(name="replace_text", path="app.py", old="value = 0", new="value = 1", reason="adjust")
        error = RuntimeError("400 tool_use_failed: Tool choice is none, but model called a tool")
        result = self.run_to_summary("builder", error, error, edit=edit)
        self.assertTrue(result["local_summary"])
        self.assertTrue(result["passed"])
        self.assertFalse(result["error"])
        self.assertIn("app.py", result["summary"])
        self.assertIn("+value = 1", result["changes"][0]["diff"])
        self.assertTrue(result["iterations"][-1]["passed"])
        self.assertIn("+value = 1", self.client.chat.completions.create.call_args.kwargs["messages"][-1]["content"])

    def test_summary_never_executes_or_publishes_returned_actions(self):
        action = response(name="write_file", path="unexpected.py", content="oops", reason="unexpected")
        serialized = response('{"name": "repo_browser.search", "arguments": {"query":"_get_user_data"}}')
        result = self.run_to_summary("debugger", action, serialized)
        self.assertTrue(result["local_summary"])
        self.assertFalse(result["error"])
        self.assertFalse(result["fix_prompt"])
        self.assertFalse(result["changes"])
        self.assertNotIn("repo_browser", result["summary"])
        self.assertFalse((self.root / "unexpected.py").exists())
        self.assertEqual(self.client.chat.completions.create.call_count, 5)

    def test_local_summary_keeps_failed_verification_visible(self):
        edit = response(name="replace_text", path="app.py", old="value = 0", new="value = (", reason="invalid")
        result = self.run_to_summary("builder", response(""), response(None), edit=edit)
        self.assertTrue(result["local_summary"])
        self.assertFalse(result["passed"])
        self.assertIn("Python syntax", result["summary"])

    def test_repair_runs_before_final_reporting(self):
        self.write("app.py", "value = 0\n")
        client = Mock()
        client.chat.completions.create.side_effect = [
            response(name="replace_text", path="app.py", old="value = 0", new="value = (", reason="first edit"),
            response(name="replace_text", path="app.py", old="value = (", new="value = 1", reason="repair"),
            response("Updated app.py."),
        ]
        with patch.object(agent, "get_api_key", return_value="local"), patch.object(agent, "Groq", return_value=client), \
                patch.object(agent, "MAX_TOOL_CALLS_PER_PASS", 1):
            result = agent.run_agent("builder", "Change value in app.py", self.root, max_iterations=2)
        self.assertEqual([r["passed"] for r in result["iterations"]], [False, True])
        self.assertEqual(["tools" in c.kwargs for c in client.chat.completions.create.call_args_list],
                         [True, True, False])
        self.assertTrue(result["passed"])
        self.assertEqual(result["summary"], "Updated app.py.")

    def test_markdown_handoff_preserves_unicode_line_ranges(self):
        text = "High risk at prices.py:1\u20112\n\n**FORGE_FIX:**\nprices.py:2 change the comparison"
        report, fix = agent.split_audit(text)
        self.assertIn("prices.py:2 change the comparison", fix)
        self.assertNotIn("FORGE_FIX", report)
        seen = {"prices.py": {1: "def discount_rate(count):"}}
        self.assertFalse(agent.audit_evidence(report, seen)[0]["matched"])
        seen["prices.py"][2] = "    return 10 if count > 10 else 0"
        self.assertTrue(agent.audit_evidence(report, seen)[0]["matched"])

    def test_file_limit_blocks_both_write_tools_even_after_a_full_read(self):
        self.write("test_prices.py", "assert 1 == 1\n")
        scope = agent.write_scope("Fix checkout.\nChange only prices.py. Keep the boundary tests.")
        self.assertEqual(scope, ("prices.py",))
        self.assertEqual(agent.write_scope("Only edit ./src/a.ts, src/b.ts and tests/a.spec.ts."),
                         ("src/a.ts", "src/b.ts", "tests/a.spec.ts"))
        self.assertEqual(agent.write_scope("Review prices.py and change only what is necessary."), ())
        tools = agent.RepositoryTools(self.root, allowed_paths=scope)
        tools.dispatch("read_file", {"path": "test_prices.py"})
        for action in ("write_file", "replace_text"):
            output = tools.dispatch(action, {"path": "test_prices.py", "reason": "unexpected",
                                             "content": "pass", "old": "1 == 1", "new": "True"})
            self.assertIn("Write rejected", output)
        self.assertEqual((self.root / "test_prices.py").read_text(), "assert 1 == 1\n")
        self.assertFalse(tools.changes())
        tools.dispatch("write_file", {"path": "prices.py", "reason": "requested", "content": "rate = 10\n"})
        self.assertEqual([entry["path"] for entry in tools.changes()], ["prices.py"])
