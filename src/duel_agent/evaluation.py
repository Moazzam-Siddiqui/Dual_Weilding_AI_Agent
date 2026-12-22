"""Compare agent answers with observed source lines, edits and harness results."""

from __future__ import annotations

import re
from pathlib import Path

from .context import FILE, locations


def linked_fix(summary: str, fix: str, citations: list[dict], fix_refs: list[dict]) -> bool:
    """A repair must refer back to a finding, even if other files were inspected."""
    if not citations or not fix_refs or not all(r["matched"] for r in citations + fix_refs):
        return False
    findings = locations(summary)
    repairs = locations(fix)
    return bool(repairs) and all(any(path == name and start <= last and first <= end
                                     for name, first, last in findings)
                                 for path, start, end in repairs)


_EDIT = re.compile(
    r"(?im)^\s*[-*#\s]*(?:(?:I|we)(?:'ve| have)?\s+)?(?:successfully\s+)?"
    r"(?:implemented|updated|created|added|fixed|modified|wrote|patched|changed)\b"
    r"(?!\s+(?:files?\s*:\s*)?(?:none|no\b|nothing|0\b))"
)
_PUBLISHED = re.compile(
    r"(?im)^\s*[-*#\s]*(?:(?:I|we)(?:'ve| have)?\s+|(?:changes|code)\s+(?:were\s+)?)?"
    r"(?:successfully\s+)?(?:committed|pushed|deployed)\b"
)
_TEST_SUCCESS = re.compile(r"(?im)(?:^[-*#\s]*|[.!]\s+)(?:all\s+)?tests?\s+(?:have\s+)?pass(?:ed|ing)?\b")


def evaluate_answer(mode: str, result: dict, scope: tuple[str, ...] = ()) -> dict:
    """Evidence checks are separate from whether the harness ran successfully."""
    checks = []

    def check(name: str, status: str, detail: str) -> None:
        checks.append(dict(name=name, status=status, detail=detail))

    summary = result["summary"]
    report = result.get("recheck", result["iterations"][-1])
    changed = [item["path"] for item in result["changes"]]
    if result.get("error") or not summary.strip():
        check("Completion", "blocked", "The agent did not complete the run.")
    elif result.get("local_summary"):
        check("Completion", "review", "Only local activity is available for review.")
    elif _PUBLISHED.search(summary):
        check("Publication", "blocked", "The agent cannot commit, push or deploy during a run.")
    if mode == "debugger":
        if changed:
            check("Read-only audit", "blocked", "Unexpected edits during an audit.")
        refs = result["citations"]
        count = sum(r["matched"] for r in refs)
        check("Source evidence", "supported" if refs and count == len(refs) else "review",
              f"{count} of {len(refs)} citations match inspected lines." if refs else
              "No inspected line was cited. This audit cannot establish that the project is bug-free.")
        if result.get("fix_prompt"):
            linked = result["fix_supported"]
            check("Repair evidence", "supported" if linked else "review",
                  "The repair cites an inspected finding." if linked else
                  "The repair needs a matching finding and verified source locations.")
    elif changed:
        allowed = {Path(p) for p in scope}
        if allowed and any(Path(p) not in allowed for p in changed):
            check("Write scope", "blocked", "Changes exceed the requested file list.")
        else:
            check("Recorded edits", "supported", f"The diff contains {len(changed)} changed file(s).")
        for line in summary.splitlines():
            if _EDIT.match(line) and (target := FILE.search(line)):
                name = target.group().removeprefix("./")
                if not any(path == name or path.endswith("/" + name) for path in changed):
                    check("Reported path", "review", f"The diff does not contain the reported file {name}.")
                    break
    elif not result.get("error"):
        check("Recorded edits", "blocked" if _EDIT.search(summary) else "review",
              "Forge recorded no diff. An implementation cannot be confirmed.")

    tests = [c for c in report["checks"] if " tests" in c["name"].lower()]
    completed = sum(c["status"] == "passed" for c in tests)
    if _TEST_SUCCESS.search(summary) and (not completed or completed != len(tests)):
        check("Test claim", "blocked", "The recorded test results do not support a passing test claim.")
    if mode == "builder":
        if not report["passed"]:
            check("Verification", "review", "Failed checks still require attention.")
        elif not completed or completed != len(tests):
            check("Test coverage", "review", "Some tests were skipped or no test suite ran. Verify the behavior.")
        else:
            check("Test coverage", "supported", f"{completed} detected test suite(s) passed.")
    verdict = next(s for s in ("blocked", "review", "supported") if any(c["status"] == s for c in checks))
    return {"status": verdict, "checks": checks}
