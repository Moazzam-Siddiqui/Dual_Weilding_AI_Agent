"""Small, explainable checks for common production-code breakages."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import tokenize
from dataclasses import asdict, dataclass, field
from pathlib import Path


SKIP_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"}
COMMAND_TIMEOUT_SECONDS = 90


@dataclass
class Check:
    name: str
    status: str
    summary: str
    details: str = ""
    duration_seconds: float = 0.0


@dataclass
class HarnessReport:
    root: str
    checks: list[Check] = field(default_factory=list)
    started_at: float = field(default_factory=time.time)

    @property
    def passed(self) -> bool:
        return all(check.status in {"passed", "skipped", "warning"} for check in self.checks)

    @property
    def failures(self) -> list[Check]:
        return [check for check in self.checks if check.status == "failed"]

    def to_dict(self) -> dict:
        return {"root": self.root, "passed": self.passed, "checks": [asdict(c) for c in self.checks]}

    def to_markdown(self) -> str:
        result = "PASS" if self.passed else "FAIL"
        rows = [f"Harness result: **{result}**", f"Repository: `{self.root}`", "", "| Check | Result | Summary |", "|---|---|---|"]
        for check in self.checks:
            rows.append(f"| {check.name} | {check.status.upper()} | {check.summary.replace('|', '/')} |")
        for check in self.checks:
            if check.details:
                rows.extend(["", f"#### {check.name}", "```text", check.details[-12000:], "```"])
        return "\n".join(rows)


def _run(name: str, command: list[str], root: Path, report: HarnessReport) -> None:
    started = time.monotonic()
    try:
        result = subprocess.run(command, cwd=root, capture_output=True, text=True, timeout=COMMAND_TIMEOUT_SECONDS,
                                env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
        output = (result.stdout + "\n" + result.stderr).strip()
        report.checks.append(Check(name, "passed" if result.returncode == 0 else "failed",
                                   f"Exited with code {result.returncode}.", output[-12000:], time.monotonic() - started))
    except subprocess.TimeoutExpired as exc:
        output = "\n".join(part.decode(errors="replace") if isinstance(part, bytes) else part or "" for part in (exc.stdout, exc.stderr))
        report.checks.append(Check(name, "failed", f"Timed out after {COMMAND_TIMEOUT_SECONDS} seconds.", output[-12000:], time.monotonic() - started))
    except OSError as exc:
        report.checks.append(Check(name, "failed", f"Could not start command: {exc}"))


def _has_files(root: Path, patterns: tuple[str, ...]) -> bool:
    return any(any(root.glob(pattern)) for pattern in patterns)


def _check_python_syntax(files: list[Path], report: HarnessReport) -> None:
    started = time.monotonic()
    errors = []
    for path in files:
        try:
            with tokenize.open(path) as source_file:
                compile(source_file.read(), str(path), "exec")
        except (OSError, SyntaxError, UnicodeError) as exc:
            errors.append(f"{path}: {exc}")
    report.checks.append(Check("Python syntax", "failed" if errors else "passed",
                               f"{len(errors)} syntax/encoding error(s) across {len(files)} Python files." if errors else f"Parsed {len(files)} Python files successfully.",
                               "\n".join(errors), time.monotonic() - started))


def run_harness(workspace: str | Path) -> HarnessReport:
    """Run checks that are discoverable from the project; never install dependencies."""
    root = Path(workspace).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"Workspace is not a directory: {root}")
    report = HarnessReport(str(root))

    py_files = [p for p in root.rglob("*.py") if not any(part in SKIP_DIRS for part in p.parts)]
    if py_files:
        _check_python_syntax(py_files, report)
        if _has_files(root, ("tests/test_*.py", "test_*.py", "tests/**/test_*.py")):
            pytest = shutil.which("pytest")
            if pytest:
                _run("Python tests", [pytest, "-q"], root, report)
            else:
                _run("Python tests", [sys.executable, "-m", "unittest", "discover", "-q"], root, report)

    package_file = root / "package.json"
    if package_file.is_file():
        try:
            package = json.loads(package_file.read_text(encoding="utf-8"))
            scripts = package.get("scripts", {})
            if shutil.which("npm") and "test" in scripts:
                _run("Node tests", ["npm", "test"], root, report)
            elif shutil.which("node") and _has_files(root, ("test/**/*.test.js", "tests/**/*.test.js", "*.test.js")):
                _run("Node tests", ["node", "--test"], root, report)
            elif "test" in scripts:
                report.checks.append(Check("Node tests", "skipped", "npm is not installed."))
        except (OSError, json.JSONDecodeError) as exc:
            report.checks.append(Check("package.json", "failed", f"Could not parse package.json: {exc}"))

    if not py_files and not package_file.exists():
        report.checks.append(Check("Project detection", "warning", "No Python or Node project manifest/source files were found."))
    if not report.checks:
        report.checks.append(Check("Project detection", "warning", "No runnable checks were discovered."))
    return report

