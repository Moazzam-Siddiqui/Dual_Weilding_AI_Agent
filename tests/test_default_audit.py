"""Blind audit regression cases use source fixtures only. Nothing in the checkout is imported."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from duel_agent import agent
from duel_agent.flows import case_cleared, inspect_flows
from duel_agent.harness import run_harness
from duel_agent.prompts import case_request


BACKEND = '''
def signed_in(handler):
    def wrapped():
        if expired():
            return redirect(url_for("welcome"))
        return handler()
    return wrapped

@api.route("/welcome")
def welcome():
    return render_template("welcome.html")

@api.post("/lookup")
@signed_in
def lookup():
    data = request.get_json() or {}
    term = data.get("term", "").strip()
    return jsonify(term)
'''

PAGE = '''<html><body><a href="/welcome">Welcome</a><img src="{{ avatar }}" alt="">
<script>
const response = await fetch("/lookup", {method:"POST"});
const result = await response.json();
</script></body></html>'''


def answer(text="", calls=None):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text, tool_calls=calls))])


class DefaultAuditTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.server = self.root / "server.py"
        self.server.write_text("# filler\n" * 600 + BACKEND, encoding="utf-8")
        self.page = self.root / "templates" / "welcome.html"
        self.page.parent.mkdir()
        self.page.write_text(PAGE, encoding="utf-8")
        self.tools = agent.RepositoryTools(self.root, read_only=True)

    def cases(self):
        return inspect_flows(["server.py", "templates/welcome.html"], self.tools.source)

    def test_blank_prompt_collects_both_sides_without_tool_round_trips(self):
        client = Mock()
        create = client.chat.completions.create
        create.return_value = answer("High impact at server.py:616")
        before = self.server.read_bytes(), self.page.read_bytes()
        with patch.object(agent, "get_api_key", return_value="local"), patch.object(agent, "Groq", return_value=client):
            result = agent.run_agent("debugger", "", self.root)
        self.assertEqual(len(result["regression_cases"]), 2)
        self.assertEqual(create.call_count, 1)
        self.assertNotIn("tools", create.call_args.kwargs)
        evidence = create.call_args.kwargs["messages"][-1]["content"]
        for expected in ('data.get("term", "").strip()', "response.json()", 'redirect(url_for("welcome"))',
                         'render_template("welcome.html")', '{"term": null}'):
            self.assertIn(expected, evidence)
        self.assertNotIn("# filler", evidence)
        self.assertEqual(before, (self.server.read_bytes(), self.page.read_bytes()))
        self.assertFalse(result["error"])
        self.assertTrue(result["citations"][0]["matched"])

    def test_safe_variants_and_deleted_route(self):
        null_case, redirect_case = self.cases()
        self.assertFalse(case_cleared(null_case, self.tools.source))
        self.assertFalse(case_cleared(redirect_case, self.tools.source))
        self.server.write_text(BACKEND.replace('data.get("term", "")', '(data.get("term") or "")'))
        self.page.write_text(PAGE.replace("const result", "if (response.redirected) return;\nconst result"))
        self.assertFalse(self.cases())
        self.assertTrue(case_cleared(null_case, self.tools.source))
        self.assertTrue(case_cleared(redirect_case, self.tools.source))
        self.server.write_text("")
        self.assertFalse(case_cleared(null_case, self.tools.source))

    def test_template_links_are_distinct_from_broken_assets(self):
        report = run_harness(self.root, full=False)
        self.assertTrue(report.passed)
        self.assertTrue(any(c.name == "Template markup" and c.status == "warning" for c in report.checks))
        self.page.write_text(PAGE + '<script src="/static/missing.js"></script>')
        report = run_harness(self.root, full=False)
        self.assertFalse(report.passed)
        self.assertIn("missing.js", report.failures[0].details)
        self.assertNotIn("avatar", report.failures[0].details)
        self.assertNotIn("/welcome\n", report.failures[0].details)

    def test_single_case_repair_stops_after_reinspection(self):
        case = self.cases()[0]
        client = Mock()
        args = dict(path="server.py", old='data.get("term", "")', new='(data.get("term") or "")', reason="null")
        call = SimpleNamespace(id="edit", function=SimpleNamespace(name="replace_text", arguments=json.dumps(args)))
        client.chat.completions.create.return_value = answer(calls=[call])
        with patch.object(agent, "get_api_key", return_value="local"), patch.object(agent, "Groq", return_value=client):
            result = agent.run_agent("builder", case_request(case), self.root, regression_case=case)
        self.assertTrue(result["passed"], result["error"])
        self.assertEqual(client.chat.completions.create.call_count, 1)
        self.assertEqual(result["iterations"][0]["mode"], "full")
        self.assertEqual([c["path"] for c in result["changes"]], ["server.py"])

    def test_unchanged_case_cannot_pass_because_syntax_is_valid(self):
        case = self.cases()[0]
        client = Mock()
        client.chat.completions.create.return_value = answer("Fixed the issue.")
        with patch.object(agent, "get_api_key", return_value="local"), patch.object(agent, "Groq", return_value=client):
            result = agent.run_agent("builder", case_request(case), self.root, regression_case=case)
        self.assertFalse(result["passed"])
        self.assertIn("could not verify", result["error"])
        self.assertEqual(result["iterations"][-1]["checks"][-1]["status"], "failed")

    def test_targeted_requests_prioritize_route_and_import_over_file_headers(self):
        _, context = agent._task_file_context(self.tools, "Investigate /lookup")
        self.assertIn('api.post("/lookup")', context)
        self.assertIn('fetch("/lookup"', context)
        self.server.write_text("from pricing import charge\n")
        for i in range(10):
            (self.root / f"helper{i}.py").write_text("pass\n")
        (self.root / "pricing.py").write_text("def charge(): return 1\n")
        _, context = agent._task_file_context(self.tools, "Audit server.py")
        self.assertIn("def charge()", context)

    def test_rate_limit_switches_models_and_markdown_tables_resolve(self):
        client = Mock()
        error = RuntimeError("throttled")
        error.status_code = 429
        create = client.chat.completions.create
        create.side_effect = [error, answer("Reviewed.")]
        agent._create_completion(client, agent.MODEL_DEFAULT, [{"role": "user", "content": "Audit"}], [], lambda _: None)
        self.assertEqual([c.kwargs["model"] for c in create.call_args_list], [agent.MODEL_DEFAULT, agent.FALLBACK_MODEL])
        refs = agent.audit_evidence("| High | server.py | 616 | trigger |", {"server.py": {616: "term"}})
        self.assertTrue(refs[0]["matched"])
