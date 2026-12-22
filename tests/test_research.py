"""Regression coverage for deeper local research and bounded model requests."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from tests.test_agent_evidence import agent, response


class ResearchTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.source = self.root / "orders.py"
        self.source.write_text("".join(f"qty_{n} = 'order status and total {n}'\n" for n in range(1, 901)))

    def tools(self, depth):
        return agent.RepositoryTools(self.root, research=agent.RESEARCH[depth])

    def test_initial_context_expands_and_includes_distant_citations(self):
        sizes = []
        for depth in ("Compact", "Expanded", "Deep"):
            _, content = agent._task_file_context(self.tools(depth), "Inspect orders.py")
            sizes.append(len(content))
        self.assertGreater(sizes[1], sizes[0] * 3)
        self.assertGreater(sizes[2], sizes[0] * 5)
        _, context = agent._task_file_context(self.tools("Deep"), "Compare orders.py:8 and orders.py:887")
        self.assertIn("8: qty_8 =", context)
        self.assertIn("887: qty_887 =", context)

    def test_adjacent_file_and_line_fields_must_match_collected_source(self):
        text = "**File:** \x60pricing.py\x60  \n**Faulty line:** \x60226: return price\x60"
        self.assertEqual(agent.locations(text), [("pricing.py", 226, 226)])
        self.assertFalse(agent.audit_evidence(text, {"pricing.py": {2: "pass"}})[0]["matched"])
        self.assertTrue(agent.audit_evidence(text, {"pricing.py": {226: "return price"}})[0]["matched"])
        self.assertFalse(agent.locations(text.replace("\n", "\nA separate issue\n")))

    def test_deep_scans_beyond_old_symbol_and_flow_limits(self):
        names = [f"module{i}.py" for i in range(430)]
        def load(name):
            if name != names[-1]:
                return "pass"
            return ('@app.post("/preview")\ndef preview_order():\n'
                    '    data = request.get_json() or {}\n    term = data.get("term", "").strip()\n')
        _, focus = agent.select_sources(names, "Trace preview_order()", load, scale=4)
        self.assertEqual(focus[names[-1]], 2)
        self.assertFalse(agent.inspect_flows(names, load))
        self.assertEqual(agent.inspect_flows(names, load, scale=4)[0]["route"], "/preview")

    def test_larger_file_reads_keep_edit_and_secret_protection(self):
        self.source.write_text("# large file\n" * 28000 + "final_price = 7\n")
        tools = self.tools("Deep")
        self.assertIn("final_price", tools.dispatch("read_file", dict(path="orders.py", start_line=28001)))
        result = tools.dispatch("replace_text", dict(path="orders.py", old="7", new="9", reason="fixture"))
        self.assertIn("Write rejected", result)
        (self.root / ".env").write_text("SECRET=private")
        self.assertIn("protected", tools.dispatch("read_file", dict(path=".env")))

    def test_compaction_cannot_grant_whole_file_write(self):
        tools = self.tools("Deep")
        self.source.write_text("price = 1\n" * 200)
        excerpt = tools.excerpt("orders.py")
        tools.confirm_delivery([{"content": agent._retain_evidence(excerpt, 500)}])
        self.assertNotIn("orders.py", tools.full_reads)
        result = tools.dispatch("write_file", dict(path="orders.py", content="pass", reason="fixture"))
        self.assertIn("Write rejected", result)
        self.assertEqual(self.source.read_text(), "price = 1\n" * 200)

    def test_large_history_and_report_respect_request_limits(self):
        client = Mock()
        client.chat.completions.create.return_value = response("Reviewed.")
        task = "Investigate orders.py:8 and orders.py:887. Preserve everything."
        context = agent.OBSERVATIONS + "FIRST SOURCE\n" + "价格🔎" * 6000 + "\nLAST SOURCE"
        dialogue = [{"role": "user", "content": task}, {"role": "user", "content": context}]
        with patch.dict("os.environ", GROQ_REQUEST_TOKEN_BUDGET="8000"):
            agent._create_completion(client, "small", dialogue, agent.TOOL_DEFINITIONS, lambda _: None,
                                     limits={"small": 512}, research=agent.RESEARCH["Deep"])
            agent._report_text(client, "small", "debugger", task + context, protected=len(task),
                               limits={"small": 512})
            for call in client.chat.completions.create.call_args_list:
                params = call.kwargs
                sent = params["messages"][-1]["content"]
                self.assertIn(task, sent)
                self.assertIn("FIRST SOURCE", sent)
                self.assertIn("LAST SOURCE", sent)
                self.assertIn("context omitted", sent)
                self.assertEqual(params["max_completion_tokens"], 512)
                self.assertLessEqual(agent.request_budget(params, {}).input_estimate + 512, 8000)
            self.assertEqual(dialogue[1]["content"], context)
