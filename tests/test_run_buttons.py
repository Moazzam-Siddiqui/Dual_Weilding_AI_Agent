"""Exercise the Streamlit button callbacks without network access or credentials."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from duel_agent.github import GitHubRepoError
from duel_agent.harness import run_harness
from duel_agent.prompts import AUDIT_TASK


class RunButtonTests(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.url = "https://github.com/demo/project"
        self.repo = dict(owner="demo", repo="project", url=self.url, workspace=workspace.name, action="cloned",
                         branch_name="main", commit="abc", base_commit="abcdef", dirty=False)
        (Path(workspace.name) / "example.py").write_text("value = 1\n", encoding="utf-8")
        self.start_patch("dotenv.load_dotenv")
        self.key = self.start_patch("duel_agent.agent.get_api_key", return_value="test-only")
        self.connect = self.start_patch("duel_agent.github.connect_github_repo", return_value=self.repo)
        self.start_patch("duel_agent.github.checkout_paths", return_value=[])
        self.agent = self.start_patch("duel_agent.agent.run_agent", side_effect=lambda *args, **kwargs: dict(
            iterations=[run_harness(workspace.name, full=False).to_dict()], changes=[], passed=True,
            error="", summary="Test report", seconds=1, tool_calls=1))
        self.app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=10).run()

    def start_patch(self, name, **kwargs):
        mock = patch(name, **kwargs)
        self.addCleanup(mock.stop)
        return mock.start()

    def click_run(self, mode, label):
        button = self.app.button(key=mode + "_run")
        self.assertEqual(button.label, label)
        self.assertFalse(button.disabled)
        button.click().run()
        self.assertFalse(self.app.exception)

    def test_forge_runs_once_and_sentinel_reuses_checkout(self):
        self.app.text_input(key="github_url").set_value(self.url)
        self.app.text_area(key="builder_task").set_value("Improve docs")
        self.click_run("builder", "Run Forge")
        self.assertEqual(self.agent.call_args.args[:2], ("builder", "Improve docs"))
        self.app.radio(key="workflow").set_value("Sentinel").run()
        self.click_run("debugger", "Run Sentinel")
        self.assertEqual(self.agent.call_args.args[:2], ("debugger", AUDIT_TASK))
        self.assertEqual(self.agent.call_count, 2)
        self.connect.assert_called_once()

    def test_missing_agent_requirements_show_guidance_without_running(self):
        self.app.text_input(key="github_url").set_value(self.url)
        self.click_run("builder", "Run Forge")
        self.assertTrue(any("Describe a change" in w.value for w in self.app.warning))
        self.key.return_value = None
        self.app.radio(key="workflow").set_value("Sentinel").run()
        self.click_run("debugger", "Run Sentinel")
        self.assertTrue(any("GROQ_API_KEYY" in w.value for w in self.app.warning))
        self.agent.assert_not_called()
        self.connect.assert_not_called()

    def test_harness_runs_both_levels_without_groq(self):
        self.key.return_value = None
        self.app.radio(key="workflow").set_value("Harness").run()
        self.click_run("harness", "Run Harness")
        self.assertTrue(any("GitHub repository link" in e.value for e in self.app.error))
        self.app.text_input(key="github_url").set_value(self.url)
        for level, expected in [("Quick scan", "quick"), ("Full suite", "full")]:
            self.app.radio(key="check_level").set_value(level)
            self.click_run("harness", "Run Harness")
            self.assertEqual(self.app.session_state["standalone_report"][0]["mode"], expected)
        self.connect.assert_called_once()
        self.agent.assert_not_called()

    def test_failed_connection_never_runs_on_previous_checkout(self):
        self.app.text_input(key="github_url").set_value(self.url)
        self.app.button(key="connect_repo").click().run()
        self.connect.side_effect = GitHubRepoError("Could not open new link")
        self.app.text_input(key="github_url").set_value(self.url + "/tree/other")
        self.app.text_area(key="builder_task").set_value("Change the README")
        self.click_run("builder", "Run Forge")
        self.assertTrue(any("Could not open new link" in e.value for e in self.app.error))
        self.agent.assert_not_called()
