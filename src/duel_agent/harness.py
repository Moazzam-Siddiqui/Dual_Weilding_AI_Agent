"""Small, explainable checks for common production-code breakages."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import tokenize
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path


SKIP_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".next", ".nuxt", "dist", "build", "coverage", "vendor", "target", ".turbo"}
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
            rows.append(f"| {check.name} | {check.status.upper()} | {check.summary.replace('|', '/')} ({check.duration_seconds:.1f}s) |")
        for check in self.checks:
            if check.details:
                rows.extend(["", f"#### {check.name}", "```text", check.details[-12000:], "```"])
        return "\n".join(rows)


def _run(name: str, command: list[str], root: Path) -> Check:
    started = time.monotonic()
    try:
        result = subprocess.run(command, cwd=root, capture_output=True, text=True, timeout=COMMAND_TIMEOUT_SECONDS,
                                env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
        output = (result.stdout + "\n" + result.stderr).strip()
        return Check(name, "passed" if result.returncode == 0 else "failed",
                     f"Exited with code {result.returncode}.", output[-12000:], time.monotonic() - started)
    except subprocess.TimeoutExpired as exc:
        output = "\n".join(part.decode(errors="replace") if isinstance(part, bytes) else part or "" for part in (exc.stdout, exc.stderr))
        return Check(name, "failed", f"Timed out after {COMMAND_TIMEOUT_SECONDS} seconds.", output[-12000:], time.monotonic() - started)
    except OSError as exc:
        return Check(name, "failed", f"Could not start command: {exc}", duration_seconds=time.monotonic() - started)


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


def _python_files(root: Path) -> list[Path]:
    files = []
    for current, directories, names in os.walk(root):
        directories[:] = [name for name in directories if name.lower() not in SKIP_DIRS]
        files.extend(Path(current) / name for name in names if name.endswith(".py"))
    return files


def _is_python_test(path: Path, root: Path) -> bool:
    relative = path.relative_to(root)
    return path.name.startswith("test_") and (len(relative.parts) == 1 or relative.parts[0] == "tests")


def run_harness(workspace: str | Path, *, full: bool = True) -> HarnessReport:
    """Run discovered syntax checks and optionally the project's full test suites."""
    root = Path(workspace).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"Workspace is not a directory: {root}")
    report = HarnessReport(str(root))

    py_files = _python_files(root)
    test_jobs = []
    if py_files:
        _check_python_syntax(py_files, report)
        if any(_is_python_test(path, root) for path in py_files):
            if not full:
                report.checks.append(Check("Python tests", "skipped", "Skipped in quick scan; choose Full suite to run all tests."))
            else:
                pytest = shutil.which("pytest")
                python_test = ("Python tests", [pytest, "-q"]) if pytest else ("Python tests", [sys.executable, "-m", "unittest", "discover", "-q"])
                test_jobs = [python_test]
        else:
            test_jobs = []
    else:
        test_jobs = []

    package_file = root / "package.json"
    node_job = None
    if package_file.is_file():
        try:
            package = json.loads(package_file.read_text(encoding="utf-8"))
            scripts = package.get("scripts", {})
            if shutil.which("npm") and "test" in scripts:
                node_job = ("Node tests", ["npm", "test"])
            elif shutil.which("node") and _has_files(root, ("test/**/*.test.js", "tests/**/*.test.js", "*.test.js")):
                node_job = ("Node tests", ["node", "--test"])
            elif "test" in scripts:
                report.checks.append(Check("Node tests", "skipped", "npm is not installed."))
        except (OSError, json.JSONDecodeError) as exc:
            report.checks.append(Check("package.json", "failed", f"Could not parse package.json: {exc}"))

    if package_file.is_file() and node_job:
        if full:
            test_jobs.append(node_job)
        else:
            report.checks.append(Check("Node tests", "skipped", "Skipped in quick scan; choose Full suite to run all tests."))

    if test_jobs:
        with ThreadPoolExecutor(max_workers=len(test_jobs)) as executor:
            report.checks.extend(executor.map(lambda job: _run(job[0], job[1], root), test_jobs))

    if not py_files and not package_file.exists():
        report.checks.append(Check("Project detection", "warning", "No Python or Node project manifest/source files were found."))
    if not report.checks:
        report.checks.append(Check("Project detection", "warning", "No runnable checks were discovered."))
    return report

