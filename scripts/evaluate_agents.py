"""Known-answer audit and repair on a disposable fixture. No commits or imports of generated code."""

import argparse
import ast
import json
import re
import sys
import tempfile
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from duel_agent import agent
from duel_agent.context import locations
from duel_agent.prompts import AUDIT_TASK, audit_request

SOURCE = '''def discount_rate(count):
    """Return 10 for orders of 10 or more items, otherwise 0."""
    return 10 if count > 10 else 0
'''
FINDING = """High · pricing.py:3 excludes exactly 10 items. The strict > comparison returns 0
instead of 10. Use >= and check orders with 9, 10 and 11 items.
FORGE_FIX:
pricing.py:3 Include the ten-item boundary. Check 9, 10 and 11 items."""


def correct_boundary(source: str) -> bool:
    """Accept the reference implementation or equivalent integer comparisons. Never exec model text."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return False
    for comparison in ("count >= 10", "count > 9", "10 <= count", "9 < count"):
        target = ast.parse(SOURCE.replace("count > 10", comparison))
        if ast.dump(tree) == ast.dump(target):
            return True
    return False


def reply(text="", **edit):
    calls = []
    if edit:
        fn = SimpleNamespace(name="replace_text", arguments=json.dumps(edit))
        calls.append(SimpleNamespace(id="edit", function=fn))
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text, tool_calls=calls))])


def evaluate(live=False, model=agent.MODEL_DEFAULT):
    with tempfile.TemporaryDirectory() as temp, ExitStack() as stack:
        root = Path(temp)
        path = root / "pricing.py"
        path.write_text(SOURCE, encoding="utf-8")
        limits = {}
        cooldowns = {}
        if not live:
            stack.enter_context(patch.object(agent, "get_api_key", return_value="offline"))
            api = stack.enter_context(patch.object(agent, "Groq")).return_value.chat.completions.create
            api.side_effect = [
                reply(FINDING),
                reply(path="pricing.py", old="count > 10", new="count >= 10", reason="include 10"),
                reply("Updated pricing.py to include 10."),
                reply(FINDING.replace("pricing.py:3", "pricing.py:99")),
                reply("Fixed pricing.py."),
                reply("All tests passed."),
            ]
        audit = agent.run_agent("debugger", "", root, model, model_limits=limits, model_cooldowns=cooldowns)
        summary = audit["summary"]
        scores = {
            "audit_read_only": not audit["changes"] and path.read_text() == SOURCE,
            "audit_location": any(p == "pricing.py" and start <= 3 <= end
                                  for p, start, end in locations(summary)) and audit["evaluation"]["status"] == "supported",
            "audit_boundary": bool(re.search(r"\b(?:10|ten)\b", summary, re.I)
                                   and re.search(r">|strict|exclud|boundary|off.by.one|greater than", summary, re.I)),
            "repair_linked": audit["fix_supported"],
        }
        if all(scores.values()):
            task = "Change only pricing.py. Preserve the docstring and conditional expression. Correct the comparison.\n"
            task += audit_request(AUDIT_TASK, summary, audit["fix_prompt"])
            edit = agent.run_agent("builder", task, root, model, max_iterations=1, model_limits=limits,
                                   model_cooldowns=cooldowns)
            scores["repair_scope"] = [c["path"] for c in edit["changes"]] == ["pricing.py"]
            scores["repair_correct"] = correct_boundary(path.read_text(encoding="utf-8"))
            scores["repair_verified"] = edit["passed"]
            if not edit["passed"]:
                print("Verification failed. " + (edit["error"] or "Check the harness output."), file=sys.stderr)
            if not scores["repair_correct"]:
                print("Unexpected change in the temporary fixture:\n" + path.read_text(encoding="utf-8")[:600], file=sys.stderr)
        else:
            scores.update(repair_scope=False, repair_correct=False, repair_verified=False)
            print("The audit did not qualify for a repair. " + (audit["error"] or audit["summary"][:500]), file=sys.stderr)
        if not live:
            wrong = agent.run_agent("debugger", "", root)
            scores["reject_wrong_line"] = not wrong["fix_supported"] and wrong["evaluation"]["status"] == "review"
            for name in ("phantom_edit", "unrun_tests"):
                result = agent.run_agent("builder", "Check pricing.py", root)
                scores["reject_" + name] = result["evaluation"]["status"] == "blocked" and not result["passed"]
            scores["reject_wrong_boundary"] = not correct_boundary(SOURCE.replace("> 10", ">= 11"))
        return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Use Groq instead of recorded answers")
    parser.add_argument("--model", default=agent.MODEL_DEFAULT)
    args = parser.parse_args()
    if args.live:
        load_dotenv(ROOT / ".env")
        if not agent.get_api_key():
            parser.error("Set GROQ_API_KEYY for live evaluation.")
    scores = evaluate(args.live, args.model)
    print(json.dumps({"live": args.live, "passed": sum(scores.values()), "total": len(scores), "checks": scores}, indent=2))
    sys.exit(0 if all(scores.values()) else 1)
