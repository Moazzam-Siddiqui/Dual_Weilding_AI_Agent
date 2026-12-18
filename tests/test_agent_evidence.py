"""Offline checks for code tracing, edit feedback and evidence review."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from duel_agent import agent


def response(text=None, name=None, **args):
    calls = [SimpleNamespace(id="call", function=SimpleNamespace(name=name, arguments=json.dumps(args)))] if name else []
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text, tool_calls=calls))])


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
