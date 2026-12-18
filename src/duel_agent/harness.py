"""Small, explainable checks for common production-code breakages."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
import tokenize
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlparse


SKIP_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".next", ".nuxt", "dist", "build", "coverage", "vendor", "target", ".turbo"}
COMMAND_TIMEOUT_SECONDS = 90
PROJECT_MANIFESTS = {
    "package.json", "pyproject.toml", "setup.py", "setup.cfg", "requirements.txt",
    "Cargo.toml", "go.mod", "pom.xml", "build.gradle", "build.gradle.kts",
    "Gemfile", "composer.json", "*.csproj", "*.sln", "Makefile", "CMakeLists.txt",
}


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
    mode: str = "full"
    checks: list[Check] = field(default_factory=list)
    started_at: float = field(default_factory=time.time)

    @property
    def passed(self) -> bool:
        return all(check.status in {"passed", "skipped", "warning"} for check in self.checks)

    @property
    def failures(self) -> list[Check]:
        return [check for check in self.checks if check.status == "failed"]

    def to_dict(self) -> dict:
        return {"root": self.root, "mode": self.mode, "passed": self.passed, "checks": [asdict(c) for c in self.checks]}

    def to_markdown(self) -> str:
        result = "PASS" if self.passed else "FAIL"
        result += " - QUICK SCAN" if self.mode == "quick" else " - FULL SUITE"
        skipped = sum(check.status == "skipped" for check in self.checks)
        if skipped:
            result += f" ({skipped} skipped)"
        rows = [f"Harness result: **{result}**", f"Repository: `{self.root}`", "", "| Check | Result | Summary |", "|---|---|---|"]
        for check in self.checks:
            rows.append(f"| {check.name} | {check.status.upper()} | {check.summary.replace('|', '/')} ({check.duration_seconds:.1f}s) |")
        for check in self.checks:
            if check.details:
                rows.extend(["", f"#### {check.name}", "```text", check.details[-12000:], "```"])
        return "\n".join(rows)


def _run(name: str, command: list[str], root: Path, cwd: Path | None = None) -> Check:
    started = time.monotonic()
    env = {key: value for key, value in os.environ.items()
           if key.upper() not in {"GROQ_API_KEY", "GROQ_API_KEYY", "GITHUB_TOKEN", "GH_TOKEN"}}
    try:
        result = subprocess.run(command, cwd=cwd or root, capture_output=True, text=True, timeout=COMMAND_TIMEOUT_SECONDS,
                                encoding="utf-8", errors="replace", env={**env, "PYTHONDONTWRITEBYTECODE": "1"})
        output = (result.stdout + "\n" + result.stderr).strip()
        if name == "Python tests" and result.returncode == 0 and re.search(r"(?m)^Ran 0 tests? in ", output):
            return Check(name, "skipped", "Python discovery ran zero tests. Check the runner and test directory.",
                         output[-12000:], time.monotonic() - started)
        return Check(name, "passed" if result.returncode == 0 else "failed",
                     f"Exited with code {result.returncode}.", output[-12000:], time.monotonic() - started)
    except subprocess.TimeoutExpired as exc:
        output = "\n".join(part.decode(errors="replace") if isinstance(part, bytes) else part or "" for part in (exc.stdout, exc.stderr))
        return Check(name, "failed", f"Timed out after {COMMAND_TIMEOUT_SECONDS} seconds.", output[-12000:], time.monotonic() - started)
    except OSError as exc:
        return Check(name, "failed", f"Could not start command: {exc}", duration_seconds=time.monotonic() - started)


def _inventory(root: Path) -> list[Path]:
    """Build one stable list for all project, config and syntax detectors."""
    files = []
    for current, directories, names in os.walk(root):
        directories[:] = sorted(d for d in directories if d.lower() not in SKIP_DIRS)
        for name in sorted(names):
            path = Path(current) / name
            if not path.is_symlink() and path.is_file():
                files.append(path)
    return files


def _command_works(executable: str | None) -> bool:
    if not executable:
        return False
    try:
        return subprocess.run([executable, "--version"], capture_output=True, timeout=3).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def _check_render_commands(data: object, report: HarnessReport) -> None:
    """Catch common CLI mistakes. This does not validate the remote Blueprint schema."""
    if not isinstance(data, dict) or "services" not in data:
        return
    services = data["services"]
    if not isinstance(services, list):
        report.checks.append(Check("Render commands", "failed", "render.yaml must list services as a sequence."))
        return
    issues = []
    examined = 0
    for number, service in enumerate(services, 1):
        if not isinstance(service, dict):
            issues.append(f"render.yaml service {number} must be a mapping.")
            continue
        command = service.get("startCommand")
        if command is None:
            continue
        examined += 1
        if not isinstance(command, str) or not command.strip():
            issues.append(f"render.yaml service {number} has an empty startCommand.")
        elif re.search(r"(?:^|\s)--(?:server\.)?(?:port|host|address)(?:=|\s+)?(?=$|\s*--)", command.strip()):
            issues.append(f"render.yaml service {number} has a missing host or port argument. Check the value after the flag.")
    if issues or examined:
        report.checks.append(Check("Render commands", "failed" if issues else "passed",
                                   f"Found {len(issues)} Render command issue(s)." if issues else
                                   f"Checked {examined} start command(s) for empty values and missing flag arguments.",
                                   "\n".join(issues)))


def _check_config_syntax(root: Path, report: HarnessReport, files: list[Path]) -> None:
    json_files = [path for path in files if path.name in
                  {"package.json", "package-lock.json", "tsconfig.json", "composer.json", "manifest.json"}]
    yaml_files = [path for path in files if path.suffix.lower() in {".yml", ".yaml"}]
    toml_files = [path for path in files if path.suffix.lower() == ".toml"]

    if json_files:
        started, errors = time.monotonic(), []
        for path in json_files:
            try:
                if path.stat().st_size > 1_000_000:
                    errors.append(f"{path.relative_to(root)}: file exceeds the 1 MB syntax-check limit")
                else:
                    json.loads(path.read_text(encoding="utf-8"))
            except (OSError, UnicodeError, json.JSONDecodeError) as exc:
                errors.append(f"{path.relative_to(root)}: {exc}")
        report.checks.append(Check("JSON configuration", "failed" if errors else "passed",
                                   f"Found {len(errors)} invalid JSON file(s) among {len(json_files)} manifests." if errors else f"Parsed {len(json_files)} JSON manifests.",
                                   "\n".join(errors), time.monotonic() - started))

    if yaml_files:
        started, errors = time.monotonic(), []
        try:
            import yaml
        except ImportError:
            report.checks.append(Check("YAML configuration", "skipped", f"Found {len(yaml_files)} YAML files; PyYAML is not installed."))
        else:
            for path in yaml_files:
                try:
                    if path.stat().st_size > 1_000_000:
                        errors.append(f"{path.relative_to(root)}: file exceeds the 1 MB syntax-check limit")
                    else:
                        content = path.read_text(encoding="utf-8-sig")
                        if path == root / "render.yaml":
                            _check_render_commands(yaml.load(content, Loader=yaml.BaseLoader), report)
                        else:
                            yaml.compose(content, Loader=yaml.BaseLoader)
                except (OSError, UnicodeError, yaml.YAMLError) as exc:
                    mark = getattr(exc, "problem_mark", None)
                    suffix = f" at line {mark.line + 1}" if mark else ""
                    errors.append(f"{path.relative_to(root)}{suffix}: {exc}")
            report.checks.append(Check("YAML configuration", "failed" if errors else "passed",
                                       f"Found {len(errors)} YAML syntax error(s) across {len(yaml_files)} files." if errors else f"Parsed {len(yaml_files)} YAML files.",
                                       "\n".join(errors), time.monotonic() - started))

    if toml_files:
        started, errors = time.monotonic(), []
        try:
            import tomllib
        except ImportError:
            try:
                import tomli as tomllib
            except ImportError:
                report.checks.append(Check("TOML configuration", "skipped", f"Found {len(toml_files)} TOML files; install tomli or use Python 3.11+ to parse them."))
                return
        for path in toml_files:
            try:
                tomllib.loads(path.read_text(encoding="utf-8"))
            except (OSError, UnicodeError, tomllib.TOMLDecodeError) as exc:
                errors.append(f"{path.relative_to(root)}: {exc}")
        report.checks.append(Check("TOML configuration", "failed" if errors else "passed",
                                   f"Found {len(errors)} TOML syntax error(s) across {len(toml_files)} files." if errors else f"Parsed {len(toml_files)} TOML files.",
                                   "\n".join(errors), time.monotonic() - started))


def _check_dockerfiles(files: list[Path], root: Path, report: HarnessReport) -> None:
    if not files:
        return
    started, errors = time.monotonic(), []
    valid_instructions = {"ADD", "ARG", "CMD", "COPY", "ENTRYPOINT", "ENV", "EXPOSE", "FROM", "HEALTHCHECK", "LABEL", "MAINTAINER", "ONBUILD", "RUN", "SHELL", "STOPSIGNAL", "USER", "VOLUME", "WORKDIR"}
    for path in files:
        instructions = []
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeError) as exc:
            errors.append(f"{path.relative_to(root)}: could not read file: {exc}")
            continue
        continued = ""
        start_line = 0
        for line_no, line in enumerate(lines, 1):
            stripped = line.strip()
            if not stripped or (stripped.startswith("#") and not continued):
                continue
            if not continued:
                start_line = line_no
            continued += " " + stripped.rstrip("\\").strip()
            if stripped.endswith("\\"):
                continue
            instruction = continued.strip().split(None, 1)[0].upper()
            if instruction not in valid_instructions:
                errors.append(f"{path.relative_to(root)}:{start_line}: unknown Dockerfile instruction {instruction!r}")
            instructions.append((start_line, instruction))
            continued = ""
        if continued:
            errors.append(f"{path.relative_to(root)}:{start_line}: unfinished line continuation")
        if not any(instruction == "FROM" for _, instruction in instructions):
            errors.append(f"{path.relative_to(root)}: missing required FROM instruction")
    report.checks.append(Check("Dockerfile structure", "failed" if errors else "passed",
                               f"Found {len(errors)} structural issue(s) across {len(files)} Dockerfiles." if errors else f"Checked required FROM and recognized instructions in {len(files)} Dockerfiles.",
                               "\n".join(errors), time.monotonic() - started))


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


class _HTMLAuditParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.errors: list[str] = []
        self.ids: set[str] = set()
        self.fragments: list[str] = []
        self.local_assets: list[str] = []
        self.nav_labels: list[tuple[int, str]] = []
        self.in_title = False
        self.title = ""
        self.h1_count = 0
        self.has_doctype = False
        self.has_lang = False
        self.has_viewport = False

    def handle_decl(self, decl: str) -> None:
        if decl.casefold().startswith("doctype html"):
            self.has_doctype = True

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        line = self.getpos()[0]
        element_id = values.get("id")
        if element_id:
            if element_id in self.ids:
                self.errors.append(f"line {line}: duplicate id {element_id!r}")
            self.ids.add(element_id)
        if tag == "html":
            self.has_lang = bool(values.get("lang"))
        elif tag == "title":
            self.in_title = True
        elif tag == "h1":
            self.h1_count += 1
        elif tag == "meta" and (values.get("name") or "").casefold() == "viewport":
            self.has_viewport = "width=device-width" in (values.get("content") or "").casefold()
        elif tag == "img" and "alt" not in values:
            self.errors.append(f"line {line}: image is missing alt text")
        elif tag == "nav":
            self.nav_labels.append((line, values.get("aria-label") or values.get("aria-labelledby") or ""))
        if tag == "a" and (values.get("target") or "").casefold() == "_blank":
            rel = set((values.get("rel") or "").casefold().split())
            if not {"noopener", "noreferrer"}.issubset(rel):
                self.errors.append(f"line {line}: target=_blank link should include rel=noopener noreferrer")
        for attr in ("href", "src"):
            value = values.get(attr)
            if not value:
                continue
            parsed = urlparse(value)
            if parsed.scheme or value.startswith("//") or value.startswith("data:"):
                continue
            if value.startswith("#"):
                if value[1:]:
                    self.fragments.append(value[1:])
            elif tag in {"a", "link", "script", "img", "source"}:
                self.local_assets.append(value.split("?", 1)[0].split("#", 1)[0])

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self.in_title = False

    def handle_data(self, data: str) -> None:
        if self.in_title:
            self.title += data.strip()


def _check_html(files: list[Path], root: Path, report: HarnessReport, py_files: list[Path]) -> None:
    started = time.monotonic()
    errors: list[str] = []
    notes: list[str] = []
    routes = set()
    if any("templates" in p.relative_to(root).parts for p in files):
        for source in py_files[:250]:
            try:
                if source.stat().st_size <= 300_000:
                    routes.update(re.findall(r"""(?m)^\s*@[\w.]+\.(?:get|route)\(\s*["'](/[^"']*)["']""",
                                             source.read_text(encoding="utf-8")))
            except (OSError, UnicodeError):
                continue
    for path in files:
        parser = _HTMLAuditParser()
        try:
            parser.feed(path.read_text(encoding="utf-8"))
            parser.close()
        except (OSError, UnicodeError, ValueError) as exc:
            errors.append(f"{path.relative_to(root)}: could not parse HTML: {exc}")
            continue
        relative = path.relative_to(root)
        template = "templates" in relative.parts
        for required, label in ((parser.has_doctype, "HTML doctype"), (parser.has_lang, "html lang"),
                                (parser.has_viewport, "viewport metadata"), (bool(parser.title), "non-empty title"),
                                (parser.h1_count == 1, "exactly one h1")):
            if not required:
                target = notes if template else errors
                target.append(f"{relative}: missing or invalid {label}")
        errors.extend(f"{relative}: {error}" for error in parser.errors)
        if len(parser.nav_labels) > 1:
            notes.extend(f"{relative}: line {line}: distinguish multiple navigation landmarks with names"
                         for line, label in parser.nav_labels if not label)
        errors.extend(f"{relative}: fragment #{fragment} has no matching id" for fragment in parser.fragments if fragment not in parser.ids)
        for asset in parser.local_assets:
            if not asset:
                continue
            if template and ("{{" in asset or "{%" in asset or asset in routes):
                continue
            if asset.startswith("/"):
                asset_path = (root / asset.lstrip("/")).resolve()
                if asset_path.is_dir():
                    asset_path = (asset_path / "index.html").resolve()
            else:
                asset_path = (path.parent / asset).resolve()
            if root not in asset_path.parents and asset_path != root:
                errors.append(f"{relative}: local asset path escapes the repository: {asset}")
            elif not asset_path.is_file():
                errors.append(f"{relative}: referenced local asset is missing: {asset}")
    report.checks.append(Check("HTML structure", "failed" if errors else "passed",
                               f"Found {len(errors)} markup/accessibility issue(s) across {len(files)} HTML files." if errors else f"Checked {len(files)} HTML files, landmarks, IDs, and local links.",
                               "\n".join(errors), time.monotonic() - started))
    if notes:
        report.checks.append(Check("Template markup", "warning",
                                   f"Review {len(notes)} document-level suggestion(s) in the rendered pages.",
                                   "\n".join(notes)))


def _check_css(files: list[Path], root: Path, report: HarnessReport) -> None:
    started = time.monotonic()
    errors: list[str] = []
    for path in files:
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            errors.append(f"{path.relative_to(root)}: could not read CSS: {exc}")
            continue
        cleaned = re.sub(r"/\*[\s\S]*?\*/", "", text)
        stack: list[tuple[str, int]] = []
        quote: str | None = None
        escaped = False
        line_no = 1
        for char in cleaned:
            if char == "\n":
                line_no += 1
            if quote:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == quote:
                    quote = None
                continue
            if char in {"'", '"'}:
                quote = char
            elif char in "({[":
                stack.append((char, line_no))
            elif char in ")}]":
                pairs = {")": "(", "}": "{", "]": "["}
                if not stack or stack[-1][0] != pairs[char]:
                    errors.append(f"{path.relative_to(root)}: unmatched {char!r} near line {line_no}")
                else:
                    stack.pop()
        if quote:
            errors.append(f"{path.relative_to(root)}: unclosed string literal")
        errors.extend(f"{path.relative_to(root)}: unclosed {token!r} from line {line}" for token, line in stack)
    report.checks.append(Check("CSS structure", "failed" if errors else "passed",
                               f"Found {len(errors)} bracket/string issue(s) across {len(files)} CSS files." if errors else f"Checked balanced rules and strings in {len(files)} CSS files.",
                               "\n".join(errors), time.monotonic() - started))


def _is_python_test(path: Path, root: Path) -> bool:
    return path.name.startswith("test_") or path.name.endswith("_test.py")


def run_harness(workspace: str | Path, *, full: bool = True) -> HarnessReport:
    """Run discovered syntax checks and optionally the project's full test suites."""
    root = Path(workspace).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"Workspace is not a directory: {root}")
    report = HarnessReport(str(root), mode="full" if full else "quick")

    files = _inventory(root)

    def named(name: str) -> list[Path]:
        return [path for path in files if path.name == name]

    def matching(extensions: set[str]) -> list[Path]:
        return [path for path in files if path.suffix.lower() in extensions]

    source_files = matching({".py", ".html", ".htm", ".css", ".js", ".mjs", ".cjs"})
    manifest_files = [path for path in files if path.name in PROJECT_MANIFESTS or path.suffix.lower() in {".sln", ".csproj"}]
    _check_config_syntax(root, report, files)
    py_files = [path for path in source_files if path.suffix.lower() == ".py"]
    html_files = [path for path in source_files if path.suffix.lower() in {".html", ".htm"}]
    css_files = [path for path in source_files if path.suffix.lower() == ".css"]
    js_files = [path for path in source_files if path.suffix.lower() in {".js", ".mjs", ".cjs"}]
    test_jobs: list[tuple[str, list[str], Path]] = []
    test_suites: list[str] = []
    if py_files:
        _check_python_syntax(py_files, report)
        if any(_is_python_test(path, root) for path in py_files):
            if not full:
                report.checks.append(Check("Python tests", "skipped", "Skipped in quick scan; choose Full suite to run all tests."))
            else:
                pytest = shutil.which("pytest")
                python_test = ("Python tests", [pytest, "-q"], root) if pytest else ("Python tests", [sys.executable, "-m", "unittest", "discover", "-q"], root)
                test_jobs = [python_test]
                test_suites.append("Python tests")
        else:
            test_jobs = []
    else:
        test_jobs = []

    if html_files:
        _check_html(html_files, root, report, py_files)
    if css_files:
        _check_css(css_files, root, report)
    if js_files:
        node = shutil.which("node")
        if node:
            test_jobs.extend((f"JavaScript syntax ({path.relative_to(root).as_posix()})", [node, "--check", str(path)], root) for path in js_files)
        else:
            report.checks.append(Check("JavaScript syntax", "skipped", "Node.js is not installed."))

    package_files = named("package.json")
    for package_file in package_files:
        try:
            package = json.loads(package_file.read_text(encoding="utf-8"))
            if not isinstance(package, dict) or not isinstance(package.get("scripts", {}), dict):
                raise ValueError("Expected an object with an optional scripts object.")
            scripts = package.get("scripts", {})
            package_dir = package_file.parent
            test_script = scripts.get("test", "")
            if isinstance(test_script, str) and "no test specified" in test_script.casefold():
                report.checks.append(Check("Node tests", "skipped", f"{package_dir.relative_to(root)} has npm's placeholder test script; no automated tests are configured."))
            elif test_script and not full:
                report.checks.append(Check(f"Node tests ({package_dir.relative_to(root)})", "skipped", "Skipped in quick scan."))
            elif shutil.which("npm") and test_script:
                suite_name = f"Node tests ({package_dir.relative_to(root)})"
                test_jobs.append((suite_name, ["npm", "test", "--prefix", str(package_dir)], root))
                test_suites.append(suite_name)
            elif test_script:
                report.checks.append(Check("Node tests", "skipped", f"npm is not installed; could not run tests in {package_dir.relative_to(root)}."))
            elif shutil.which("node") and any(
                path.name.endswith(".test.js") and (path.parent == package_dir or
                    path.is_relative_to(package_dir / "tests") or path.is_relative_to(package_dir / "test"))
                for path in js_files
            ):
                suite_name = f"Node tests ({package_dir.relative_to(root)})"
                test_jobs.append((suite_name, ["node", "--test"], package_dir))
                test_suites.append(suite_name)
        except (OSError, ValueError) as exc:
            report.checks.append(Check(f"package.json ({package_file.parent.relative_to(root)})", "failed", f"Could not parse package.json: {exc}"))

    dockerfiles = named("Dockerfile")
    jenkinsfiles = named("Jenkinsfile")
    _check_dockerfiles(dockerfiles, root, report)
    shell_files = matching({".sh"})
    bash = shutil.which("bash")
    if shell_files and _command_works(bash):
        test_jobs.extend((f"Shell syntax ({path.relative_to(root)})", [bash, "-n", str(path)], root) for path in shell_files)
    elif shell_files:
        report.checks.append(Check("Shell syntax", "skipped", "Bash is not available in this environment; shell scripts were discovered but not parsed."))

    if manifest_files or dockerfiles or jenkinsfiles:
        components = [f"Node package: {path.parent.relative_to(root).as_posix()}" for path in package_files]
        components.extend(f"Docker: {path.relative_to(root).as_posix()}" for path in dockerfiles)
        components.extend(f"Jenkins pipeline: {path.relative_to(root).as_posix()}" for path in jenkinsfiles)
        other_manifests = [path for path in manifest_files if path.name != "package.json"]
        components.extend(f"Project manifest: {path.relative_to(root).as_posix()}" for path in other_manifests)
        workflow_files = [path for path in matching({".yml", ".yaml"}) if ".github" in path.parts and "workflows" in path.parts]
        components.extend(f"GitHub Actions: {path.relative_to(root).as_posix()}" for path in workflow_files)
        report.checks.append(Check("Project detection", "passed", "Detected " + "; ".join(components) + "."))
        hadolint = shutil.which("hadolint")
        for path in dockerfiles:
            if hadolint:
                test_jobs.append((f"Dockerfile lint ({path.relative_to(root)})", [hadolint, str(path)], root))
            else:
                report.checks.append(Check(f"Dockerfile lint ({path.relative_to(root).as_posix()})", "skipped", "hadolint is not installed; Dockerfile was detected but not linted."))
        for path in jenkinsfiles:
            report.checks.append(Check(f"Jenkins pipeline ({path.relative_to(root).as_posix()})", "skipped", "Pipeline file was detected; Jenkins/Groovy validation is not configured in this harness."))

    test_targets: list[tuple[str, Path, str, list[str]]] = []
    test_targets.extend(("Go tests", path.parent, "go", ["test", "./..."]) for path in named("go.mod"))
    test_targets.extend(("Rust tests", path.parent, "cargo", ["test", "--workspace"]) for path in named("Cargo.toml"))
    test_targets.extend(("Maven tests", path.parent, "mvn", ["-B", "test"]) for path in named("pom.xml"))
    gradle_files = named("build.gradle") + named("build.gradle.kts")
    for path in gradle_files:
        wrapper = path.parent / ("gradlew.bat" if os.name == "nt" else "gradlew")
        executable = str(wrapper) if wrapper.is_file() else "gradle"
        args = ["test", "--no-daemon"]
        test_targets.append(("Gradle tests", path.parent, executable, args))
    solution_files = matching({".sln", ".csproj"})
    dotnet_targets = [path for path in solution_files if path.suffix.lower() == ".sln"] or [path for path in solution_files if path.suffix.lower() == ".csproj"]
    test_targets.extend((".NET tests", path.parent, "dotnet", ["test", str(path)]) for path in dotnet_targets)
    for name, cwd, executable, args in test_targets:
        command_path = shutil.which(executable) if not Path(executable).is_file() else executable
        if full and command_path:
            test_suites.append(f"{name} ({cwd.relative_to(root).as_posix()})")
            test_jobs.append((f"{name} ({cwd.relative_to(root).as_posix()})", [command_path, *args], cwd))
        elif not full:
            report.checks.append(Check(name, "skipped", "Skipped in quick scan; select Full suite to run this project test command."))
        else:
            report.checks.append(Check(name, "skipped", f"Detected testable project files, but {executable} is not installed."))

    if test_jobs:
        jobs_to_run = test_jobs if full else [job for job in test_jobs if job[0].startswith(("JavaScript syntax", "Shell syntax", "Dockerfile lint"))]
        if jobs_to_run:
            with ThreadPoolExecutor(max_workers=min(len(jobs_to_run), 4)) as executor:
                report.checks.extend(executor.map(lambda job: _run(job[0], job[1], root, job[2]), jobs_to_run))

    if not full:
        report.checks.append(Check("Test execution", "skipped", "Quick scan does not run test suites; select Full suite to execute discovered tests."))
    elif not test_suites:
        report.checks.append(Check("Test execution", "skipped", "Full suite was selected, but no runnable automated test suites are configured or discovered."))

    if not source_files and not manifest_files and not package_files and not dockerfiles and not jenkinsfiles:
        report.checks.append(Check("Project detection", "warning", "No supported source files or project manifests were found."))
    if not report.checks:
        report.checks.append(Check("Project detection", "warning", "No runnable checks were discovered."))
    return report

