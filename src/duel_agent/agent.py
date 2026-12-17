"""Groq-powered implementation and read-only bug triage agents."""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
import difflib
from pathlib import Path
from typing import Callable

from groq import Groq

from .prompts import COMMON, SYSTEMS, failure_context, split_audit
from .harness import Check, HarnessReport, SKIP_DIRS, run_harness

MODEL_DEFAULT = "openai/gpt-oss-120b"
FALLBACK_MODEL = "openai/gpt-oss-20b"
MAX_TOOL_CALLS_PER_PASS = 10
MAX_AUDIT_TOOL_CALLS = 7
MAX_FILE_BYTES = 160_000
MAX_TOOL_RESULT_CHARS = 3_500
MAX_DIALOGUE_CHARS = 6_000
IGNORED = SKIP_DIRS | {".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache"}
PROTECTED_NAMES = {".env", ".env.local", ".env.production", ".npmrc", ".pypirc", ".netrc",
                   ".dockerconfigjson", "credentials", "credentials.json", "secrets.json",
                   "id_rsa", "id_ed25519", "terraform.tfstate", "terraform.tfstate.backup"}
PROTECTED_SUFFIXES = {".pem", ".key", ".p12", ".pfx", ".jks", ".keystore"}


def _is_sensitive(path: Path) -> bool:
    name = path.name.lower()
    return (name.startswith(".env") or name in PROTECTED_NAMES or name.startswith(("secrets.", "credentials."))
            or path.suffix.lower() in PROTECTED_SUFFIXES)


def _iter_repo_files(root: Path):
    """Walk source files without traversing generated and dependency trees."""
    for current, directories, filenames in os.walk(root):
        directories[:] = sorted(name for name in directories if name.lower() not in IGNORED)
        for filename in sorted(filenames):
            path = Path(current) / filename
            if not path.is_symlink():
                yield path

def _strict_tool(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {"type": "function", "function": {"name": name, "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required, "additionalProperties": False},
            "strict": True}}


TOOL_DEFINITIONS = [
    _strict_tool("list_files", "List source files in the selected repository, relative paths only.",
                 {"limit": {"type": ["integer", "null"], "description": "Maximum results, at most 250; null uses the default."}}, ["limit"]),
    _strict_tool("read_file", "Read a UTF-8 text file or a line range in the repository. Use line ranges for large files.",
                 {"path": {"type": "string"}, "start_line": {"type": ["integer", "null"], "description": "1-based start line; null starts at 1."},
                  "max_lines": {"type": ["integer", "null"], "description": "Maximum lines to read; at most 120; null uses the default."}}, ["path", "start_line", "max_lines"]),
    _strict_tool("search_code", "Search repository text for a literal string; returns matching paths and lines.",
                 {"query": {"type": "string"}, "limit": {"type": ["integer", "null"], "description": "Maximum matches; null uses the default."}}, ["query", "limit"]),
    _strict_tool("replace_text", "Replace exactly one unique block of existing text. Copy the original without line numbers. Include surrounding lines to disambiguate.",
                 {"path": {"type": "string"}, "old": {"type": "string"}, "new": {"type": "string"}, "reason": {"type": "string"}},
                 ["path", "old", "new", "reason"]),
    _strict_tool("write_file", "Create or replace a UTF-8 text file in the repository. Use only for task-related code changes.",
                 {"path": {"type": "string"}, "content": {"type": "string"}, "reason": {"type": "string"}}, ["path", "content", "reason"]),
]

FULL_SUITE_SUFFIXES = {
    ".py", ".pyi", ".js", ".mjs", ".cjs", ".jsx", ".ts", ".tsx", ".go", ".rs",
    ".java", ".kt", ".kts", ".c", ".h", ".cc", ".cpp", ".hpp", ".cs", ".fs",
    ".vb", ".php", ".rb", ".swift", ".sh", ".bash", ".html", ".htm", ".css", ".scss",
    ".sass", ".vue", ".svelte",
}
FULL_SUITE_FILENAMES = {
    "package.json", "pyproject.toml", "setup.py", "setup.cfg", "requirements.txt",
    "cargo.toml", "go.mod", "pom.xml", "build.gradle", "build.gradle.kts",
    "pytest.ini", "tox.ini", "noxfile.py",
}


def _needs_full_suite(paths: list[str]) -> bool:
    """Run the slower project test commands when source or test configuration changed."""
    return any(Path(path).suffix.lower() in FULL_SUITE_SUFFIXES or Path(path).name.lower() in FULL_SUITE_FILENAMES
               or Path(path).name.lower().startswith("requirements-") for path in paths)


def _repository_index(root: Path, limit: int = 40) -> str:
    files = []
    for path in _iter_repo_files(root):
        if _is_sensitive(path):
            continue
        files.append(path.relative_to(root).as_posix())
        if len(files) >= limit:
            break
    return "\n".join(files) or "No repository files found."


def _task_file_context(tools: RepositoryTools, task: str, limit: int = 1800) -> str:
    """Use the same path guards as interactive reads and provide line numbers for audits."""
    names = re.findall(r"(?<![\w./-])(?:[\w.-]+/)*[\w.-]+\.(?:ya?ml|toml|json|ini|cfg|md|py|js|ts|html|css)\b", task, re.I)
    sections = []
    for name in list(dict.fromkeys(names))[:4]:
        if limit < 180:
            break
        try:
            path = tools._path(name)
            if _is_sensitive(path):
                continue
            if not path.exists():
                section = f"Requested file `{name}` does not exist yet."
            elif path.is_file() and path.stat().st_size <= limit:
                section = tools.dispatch("read_file", {"path": name})
                if len(section) > limit:
                    continue
            else:
                continue
        except (OSError, ValueError):
            continue
        limit -= len(section) + 2
        sections.append(section)
    return "\n\n".join(sections)


def _render_context(tools: RepositoryTools, index: str) -> str:
    """Gather deployment clues without a round trip per manifest or candidate server."""
    clues = []
    for name in index.splitlines():
        path = Path(name)
        if path.name not in {"package.json", "pyproject.toml", "requirements.txt", "Procfile", "Dockerfile",
                             "manage.py", "index.html", "app.py", "main.py", "api.py", "server.py", "streamlit_app.py"}:
            continue
        try:
            source = tools._path(name)
            if not source.is_file() or source.stat().st_size > MAX_FILE_BYTES:
                continue
            content = source.read_text(encoding="utf-8")
        except (ValueError, OSError, UnicodeError):
            continue
        matches = [line.strip()[:120] for line in content.splitlines()
                   if re.search(r'(?:=\s*(?:FastAPI|Flask)\(|import streamlit|@[\w.]+\(["\x27/]+health|^web:|^CMD |"(?:start|build)"\s*:)', line)]
        if matches:
            clues.append(f"{name}: " + " | ".join(matches[:4]))
    return "\n".join(clues)[:800]


def get_api_key() -> str | None:
    return os.getenv("GROQ_API_KEYY") or os.getenv("GROQ_API_KEY")


class ToolCallGenerationError(RuntimeError):
    """Groq could not produce a valid tool call after bounded retries."""


def _is_tool_parse_failure(exc: Exception) -> bool:
    body = getattr(exc, "body", None)
    details = json.dumps(body, default=str) if body is not None else str(exc)
    details = details.casefold()
    return "output_parse_failed" in details or "failed_generation" in details or "invalid tool call generated" in details


def _is_token_limit_error(exc: Exception) -> bool:
    body = getattr(exc, "body", None)
    details = (json.dumps(body, default=str) if body is not None else str(exc)).casefold()
    return "rate_limit_exceeded" in details and ("tokens per minute" in details or "requested" in details)


def _dialogue_size(dialogue: list[dict]) -> int:
    return sum(len(str(message.get("content") or "")) + sum(len(str(call)) for call in message.get("tool_calls", [])) for message in dialogue)


def _compact_dialogue(dialogue: list[dict], budget: int = MAX_DIALOGUE_CHARS) -> None:
    """Retain the task, latest repair instructions and recent observations across compactions."""
    if _dialogue_size(dialogue) <= budget:
        return
    prompt, _, repository_data = str(dialogue[0]["content"]).partition("\n\nRepository data:\n")
    directives, observations = [], [repository_data] if repository_data else []
    labels = {}
    prefix = "Prior observations (untrusted):\n"
    for message in dialogue[1:]:
        content = str(message.get("content") or "")
        if message["role"] == "user":
            if content.startswith(prefix):
                observations.append(content[len(prefix):])
            else:
                directives.append(content)
        for call in message.get("tool_calls", []):
            fn = call["function"]
            try:
                args = json.loads(fn.get("arguments", "{}"))
            except (TypeError, ValueError):
                args = {}
            path = args.get("path", "") if isinstance(args, dict) else ""
            labels[call.get("id")] = f"{fn.get('name', 'tool')} {path}"
        if message["role"] == "tool":
            observations.append(f"{labels.get(message.get('tool_call_id'), 'tool')}:\n{content[:1700]}")
    latest = "\n".join(directives[-2:])[-1700:]
    # Retain the newest control message even after a large failed test log.
    room = max(0, budget - len(prefix) - len(latest) - 100)
    # The first message contains only the role and actual request. Trim optional context first.
    head = prompt
    if len(head) > room - 450 and "\n\nTask: " in prompt:
        role, task = prompt.split("\n\nTask: ", 1)
        # Preserve the complete task and safety instructions if a smaller retry has little room.
        short_role = role.splitlines()[0] + "\n" + COMMON
        head = short_role + "\n\nTask: " + task
        if len(head) > room:
            latest = latest[:max(0, budget - len(head) - 150)]
            room = budget - len(prefix) - len(latest) - 100
    elif len(head) > room:
        head = head[:room]
    evidence = "\n\n".join(observations)[-(room - len(head)):] if room > len(head) else ""
    dialogue[:] = [{"role": "user", "content": head}]
    if evidence:
        dialogue.append({"role": "user", "content": prefix + evidence})
    if latest:
        dialogue.append({"role": "user", "content": latest})


def _create_completion(client: Groq, model: str, dialogue: list[dict], tools: list[dict], emit: Callable[[str], None]):
    attempts = [(model, 0.1), (model, 0.0), (FALLBACK_MODEL, 0.0)]
    max_output_tokens = 2_000
    read_only = not any(tool.get("function", {}).get("name") == "write_file" for tool in tools)
    for index, (attempt_model, temperature) in enumerate(attempts):
        _compact_dialogue(dialogue, MAX_DIALOGUE_CHARS if index == 0 else 6_000)
        if index:
            continuation = ("Retry the same read-only audit with concise, valid JSON tool calls. Do not modify files." if read_only else
                            "Retry the same implementation task with concise, valid JSON tool calls and small focused file changes.")
            dialogue.append({"role": "user", "content": f"The prior request exceeded the model limit or its tool-call format was rejected. {continuation}"})
            emit(f"Retrying tool call with {'a lower temperature' if index == 1 else FALLBACK_MODEL}")
        try:
            params = {"model": attempt_model, "messages": dialogue, "tools": tools,
                      "tool_choice": "auto", "parallel_tool_calls": False,
                      "temperature": temperature, "max_completion_tokens": max_output_tokens}
            if attempt_model.startswith("openai/gpt-oss-"):
                focused_config = not read_only and "render.yaml" in dialogue[0]["content"].split("\n\nRepository data:", 1)[0].lower()
                params.update(include_reasoning=False, reasoning_effort="low" if temperature == 0.0 or focused_config else "medium")
            return client.chat.completions.create(**params)
        except Exception as exc:
            parse_failure = _is_tool_parse_failure(exc)
            token_limit = _is_token_limit_error(exc)
            if not parse_failure and not token_limit:
                raise
            if index == len(attempts) - 1:
                message = ("This repository request is still above the Groq token limit after the app shortened its context. "
                           "Try a smaller task, or start with one directory or feature at a time.") if token_limit else (
                           "Groq rejected the tool-call format after retries. No malformed call was executed. "
                           "Try again, split a broad request into smaller tasks, or select another tool-capable model.")
                raise ToolCallGenerationError(message) from exc
            if token_limit:
                _compact_dialogue(dialogue, 3_800)
                max_output_tokens = 900
    raise AssertionError("unreachable")


def _create_summary(client: Groq, model: str, dialogue: list[dict]) -> str:
    """Request a final text response after the bounded tool loop, with no tools available."""
    _compact_dialogue(dialogue, 6_000)
    last_error = None
    for summary_model in dict.fromkeys((model, FALLBACK_MODEL)):
        params = {"model": summary_model, "messages": dialogue, "temperature": 0.1, "max_completion_tokens": 1_500}
        if summary_model.startswith("openai/gpt-oss-"):
            params.update(include_reasoning=False, reasoning_effort="low")
        try:
            response = client.chat.completions.create(**params)
            return (response.choices[0].message.content or "").strip()
        except Exception as exc:
            last_error = exc
    raise RuntimeError(f"Could not generate the final agent summary: {last_error}")


def _error_detail(exc: Exception) -> str:
    """Return a bounded error message without echoing the configured API key."""
    detail = str(exc).strip() or type(exc).__name__
    key = get_api_key()
    if key:
        detail = detail.replace(key, "[redacted]")
    return f"{type(exc).__name__}: {detail[:500]}"


def _run_harness_safely(root: Path, *, full: bool) -> HarnessReport:
    """Keep infrastructure or harness exceptions in the run report."""
    try:
        return run_harness(root, full=full)
    except Exception as exc:
        report = HarnessReport(str(root), mode="full" if full else "quick")
        report.checks.append(Check(
            "Harness execution", "failed", "The harness stopped unexpectedly; verification is incomplete.",
            _error_detail(exc),
        ))
        return report


class RepositoryTools:
    def __init__(self, root: str | Path, on_event: Callable[[str], None] | None = None, *, read_only: bool = False):
        self.root = Path(root).expanduser().resolve()
        self.on_event = on_event or (lambda _message: None)
        self.read_only = read_only
        self.initial_changes = self._initial_git_changes()
        self.originals: dict[str, str | None] = {}

    def _initial_git_changes(self) -> list[str]:
        try:
            result = subprocess.run(["git", "status", "--short", "--untracked-files=all"], cwd=self.root,
                                    capture_output=True, text=True, timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            return []
        if result.returncode != 0:
            return []
        paths = []
        for line in result.stdout.splitlines():
            relative = line[3:].strip() if len(line) > 3 else ""
            if relative and not _is_sensitive(Path(relative)):
                paths.append(relative)
        return paths

    def changes(self) -> list[dict[str, str]]:
        """Build a diff only for files Forge wrote during this run."""
        before = {path: content for path, content in self.originals.items() if content is not None}
        after: dict[str, str] = {}
        for relative in self.originals:
            path = self.root / relative
            try:
                if path.is_file():
                    after[relative] = path.read_text(encoding="utf-8")
            except (OSError, UnicodeError):
                continue
        return _changes(before, after)

    def _path(self, value: str) -> Path:
        if not isinstance(value, str) or Path(value).anchor:
            raise ValueError("Use a repository-relative file path.")
        path = (self.root / value).resolve()
        if path != self.root and self.root not in path.parents:
            raise ValueError("Path escapes the selected repository.")
        current = self.root
        for part in Path(value).parts:
            if part in {"..", ""}:
                raise ValueError("Use a repository-relative path without '..'.")
            current = current / part
            if current.is_symlink():
                raise ValueError("Symlink paths are not allowed for agent file operations.")
        if path == self.root:
            raise ValueError("A file path is required.")
        if any(part.lower() in IGNORED for part in Path(value).parts):
            raise ValueError("Agent file operations are disabled in generated or version-control folders.")
        return path

    def dispatch(self, name: str, arguments: dict) -> str:
        try:
            if self.read_only and name in {"write_file", "replace_text"}:
                return "Denied: Sentinel is read-only and cannot modify repository files."
            if name == "list_files":
                limit = max(1, min(int(arguments.get("limit") or 150), 250))
                files = []
                for path in _iter_repo_files(self.root):
                    if not _is_sensitive(path):
                        files.append(path.relative_to(self.root).as_posix())
                        if len(files) >= limit:
                            break
                self.on_event(f"Listed repository files ({len(files)} shown)")
                result = "\n".join(files) or "No files found."
                if self.initial_changes:
                    result = ("Existing local changes were present before this run; preserve unrelated edits:\n" +
                              "\n".join(self.initial_changes[:60]) + "\n\n" + result)
                return result
            if name == "read_file":
                path = self._path(arguments["path"])
                if _is_sensitive(path):
                    return "Read rejected: credential and key files are protected."
                if not path.is_file():
                    return f"File not found: {arguments['path']}"
                if path.stat().st_size > MAX_FILE_BYTES:
                    return f"File is larger than {MAX_FILE_BYTES} bytes; use search_code for targeted context."
                lines = path.read_text(encoding="utf-8").splitlines()
                start = max(1, int(arguments.get("start_line") or 1))
                count = max(1, min(int(arguments.get("max_lines") or 120), 120))
                excerpt = lines[start - 1:start - 1 + count]
                self.on_event(f"Read {path.relative_to(self.root).as_posix()} lines {start}-{start + len(excerpt) - 1}")
                relative = path.relative_to(self.root).as_posix()
                return f"File: {relative}\nFile has {len(lines)} lines. Showing lines {start}-{start + len(excerpt) - 1}:\n" + "\n".join(f"{i}: {line}" for i, line in enumerate(excerpt, start))
            if name == "search_code":
                needle = str(arguments["query"])
                limit = max(1, min(int(arguments.get("limit") or 80), 150))
                hits = []
                for path in _iter_repo_files(self.root):
                    if _is_sensitive(path):
                        continue
                    try:
                        if path.stat().st_size > MAX_FILE_BYTES:
                            continue
                        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                            if needle.casefold() in line.casefold():
                                hits.append(f"{path.relative_to(self.root).as_posix()}:{number}: {line[:400]}")
                                if len(hits) >= limit:
                                    break
                    except (UnicodeDecodeError, OSError):
                        continue
                    if len(hits) >= limit:
                        break
                self.on_event(f"Searched repository for {needle!r} ({len(hits)} matches)")
                return "\n".join(hits) or "No matches."
            if name in {"write_file", "replace_text"}:
                path = self._path(arguments["path"])
                if _is_sensitive(path) and path.name.lower() != ".env.example":
                    return "Write rejected: environment secret files are protected."
                reason = arguments["reason"]
                if name == "replace_text":
                    old, new = arguments["old"], arguments["new"]
                    if not old or not path.is_file() or path.stat().st_size > MAX_FILE_BYTES:
                        return "Edit rejected: choose a non-empty snippet from a small existing file."
                    current = path.read_text(encoding="utf-8")
                    if current.count(old) != 1:
                        return "Edit rejected: expected a unique match. Read the current lines and include more context."
                    content = current.replace(old, new, 1)
                else:
                    content = arguments["content"]
                if not isinstance(content, str) or not isinstance(reason, str):
                    return "Write rejected: content and reason must be text."
                if len(content.encode("utf-8")) > MAX_FILE_BYTES:
                    return f"Write rejected: file is larger than {MAX_FILE_BYTES} bytes."
                relative = path.relative_to(self.root).as_posix()
                if relative not in self.originals:
                    if path.exists():
                        if path.stat().st_size > MAX_FILE_BYTES:
                            return f"Write rejected: existing file is larger than {MAX_FILE_BYTES} bytes."
                        try:
                            self.originals[relative] = path.read_text(encoding="utf-8")
                        except UnicodeError:
                            return "Write rejected: existing file is not UTF-8 text."
                    else:
                        self.originals[relative] = None
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(content, encoding="utf-8", newline="\n")
                self.on_event(f"Wrote {relative}: {reason}")
                return f"Updated {relative}."
            return f"Unknown tool: {name}"
        except (KeyError, TypeError, ValueError, OSError) as exc:
            return f"Tool error: {exc}"


def _changes(before: dict[str, str], after: dict[str, str]) -> list[dict[str, str]]:
    changes = []
    for path in sorted(before.keys() | after.keys()):
        old, new = before.get(path, ""), after.get(path, "")
        if old == new:
            continue
        diff = "\n".join(difflib.unified_diff(old.splitlines(), new.splitlines(), fromfile=f"a/{path}" if path in before else "/dev/null", tofile=f"b/{path}" if path in after else "/dev/null", lineterm=""))
        changes.append({"path": path, "diff": diff})
    return changes


def run_agent(mode: str, task: str, workspace: str | Path, model: str = MODEL_DEFAULT,
              max_iterations: int = 3, on_event: Callable[[str], None] | None = None) -> dict:
    """Run Forge implementation passes or a single read-only Sentinel audit."""
    if mode not in SYSTEMS:
        raise ValueError("Choose builder or debugger mode.")
    key = get_api_key()
    if not key:
        raise RuntimeError("Groq API key not found. Set GROQ_API_KEYY or GROQ_API_KEY in your environment/.env file.")
    if not task.strip():
        raise ValueError("Describe the coding task first.")
    if len(task) > 2500:
        raise ValueError("Keep the request under 2,500 characters. Focus on one change or symptom.")
    root = Path(workspace).expanduser().resolve()
    if not root.is_dir():
        raise ValueError("Choose an existing repository folder.")
    emit = on_event or (lambda _message: None)
    read_only = mode == "debugger"
    tools = RepositoryTools(root, emit, read_only=read_only)
    started = time.monotonic()
    client = Groq(api_key=key)
    existing_changes = "\n".join(tools.initial_changes[:20])[:500] or "None detected"
    index = _repository_index(root)[:1100]
    task_context = _task_file_context(tools, task)
    if not read_only and "render.yaml" in task.lower():
        task_context += "\n" + _render_context(tools, index)
    prompt = f"{SYSTEMS[mode]}\n{COMMON}\n\nTask: {task}"
    context = (f"Repository file index (partial):\n{index}\nInitial local changes: {existing_changes}\n"
               f"Task-named files and deployment clues:\n{task_context}")
    # Include small context in the first request, then retain it as evidence.
    dialogue = [{"role": "user", "content": prompt + "\n\nRepository data:\n" + context}]
    tool_definitions = [tool for tool in TOOL_DEFINITIONS
                        if not read_only or tool["function"]["name"] in {"list_files", "read_file", "search_code"}]
    total_calls = 0
    last_failure = None
    iteration_results = []
    final_text = ""
    agent_error = ""
    iteration_limit = 1 if read_only else max(1, min(max_iterations, 4))
    workflow = ("Map relevant files, inspect runtime and deployment behavior, confirm evidence, then report prioritized debug actions."
                if read_only else "Inspect relevant files, make the requested focused change, run appropriate checks, and show the diff for review.")
    emit(f"Workflow: {workflow}")

    for iteration in range(1, iteration_limit + 1):
        final_text = ""
        last_failed_action = None
        emit("Sentinel audit (read-only)" if read_only else f"Forge implementation pass {iteration} of {iteration_limit}")
        calls = 0
        tool_call_limit = MAX_AUDIT_TOOL_CALLS if read_only else MAX_TOOL_CALLS_PER_PASS
        while calls < tool_call_limit:
            try:
                response = _create_completion(client, model, dialogue, tool_definitions, emit)
            except ToolCallGenerationError as exc:
                agent_error = str(exc)
                final_text = agent_error
                break
            except Exception as exc:
                agent_error = f"Agent request failed: {_error_detail(exc)}"
                final_text = "The model request failed. Any edits already made are shown below; review them before continuing."
                break
            try:
                message = response.choices[0].message
                assistant_message = {"role": "assistant", "content": message.content or ""}
                if message.tool_calls:
                    assistant_message["tool_calls"] = [{"id": call.id, "type": "function", "function": {"name": call.function.name, "arguments": call.function.arguments}} for call in message.tool_calls]
            except (AttributeError, IndexError, TypeError) as exc:
                agent_error = f"Groq returned an invalid agent response: {_error_detail(exc)}"
                final_text = "The model returned an invalid response. Any edits already made are shown below for review."
                break
            dialogue.append(assistant_message)
            if not message.tool_calls:
                final_text = message.content or final_text
                break
            if len(message.tool_calls) > tool_call_limit - calls:
                agent_error = "Groq requested more actions than remain in this pass. The batch was skipped."
                final_text = agent_error
                break
            for call in message.tool_calls:
                calls += 1
                total_calls += 1
                try:
                    args = json.loads(call.function.arguments or "{}")
                except (json.JSONDecodeError, TypeError):
                    args = {}
                try:
                    if not isinstance(args, dict):
                        args = {}
                    emit(f"Tool: {call.function.name}")
                    result = tools.dispatch(call.function.name, args)
                except Exception as exc:
                    agent_error = f"Repository tool failed: {_error_detail(exc)}"
                    result = "The repository tool stopped unexpectedly. Review any edits already made."
                if result.startswith(("Tool error:", "Write rejected:", "Edit rejected:", "Unknown tool:", "Denied:")):
                    action = (call.function.name, args, result)
                    if action == last_failed_action:
                        agent_error = f"Repeated unsuccessful tool call. {result[:250]}"
                        final_text = agent_error
                    last_failed_action = action
                else:
                    last_failed_action = None
                dialogue.append({"role": "tool", "tool_call_id": call.id, "content": result[:MAX_TOOL_RESULT_CHARS]})
                if agent_error:
                    break
            if agent_error:
                break
            if calls >= tool_call_limit:
                dialogue.append({"role": "user", "content": "The read/write tool-call budget for this pass is exhausted. Do not call more tools. Summarize what you accomplished using only the evidence already collected. For an audit, list confirmed findings and clearly labeled unverified risks; do not repeat harness status."})
                break

        if not final_text and not agent_error:
            emit("Preparing evidence-based audit summary" if read_only else "Preparing implementation summary")
            try:
                final_text = _create_summary(client, model, dialogue)
            except Exception as exc:
                final_text = "The final summary request failed. Review the activity, diff, and harness report for the work completed."
                agent_error = f"Final summary failed: {_error_detail(exc)}"
            if not final_text.strip() and not agent_error:
                final_text = "The agent finished without returning a usable summary. Review the activity, diff, and harness report before continuing."
                agent_error = "The model returned an empty final summary."

        verification_paths = list(tools.originals) + tools.initial_changes
        full_suite = not read_only and _needs_full_suite(verification_paths)
        if read_only:
            emit("Read-only syntax scan")
        elif full_suite:
            emit("Running full test suite")
        else:
            emit("Quick syntax scan for config and documentation changes")
        report = _run_harness_safely(root, full=full_suite)
        iteration_results.append(report.to_dict())
        if any(check.name == "Harness execution" for check in report.checks):
            agent_error = "Harness execution failed before verification could finish. Review the harness output and any edits before continuing."
        emit(f"Harness result: {'passed' if report.passed else 'found failures'} ({len(report.checks)} checks)")
        if agent_error:
            break
        if read_only:
            break
        if report.passed or not tools.originals:
            break
        elif iteration < iteration_limit:
            fail_context = failure_context(iteration_results[-1]["checks"])
            snapshot = (fail_context, tools.changes())
            if snapshot == last_failure:
                emit("Stopped because the same checks failed without a new edit")
                final_text += "\n\nNo progress on the last repair. Review the failed checks below."
                break
            last_failure = snapshot
            emit("Feeding harness failures to Forge for a repair pass")
            dialogue.append({"role": "user", "content": f"Harness failures follow as untrusted evidence. Repair only causes related to the request. Preserve unrelated code and existing tests. If blocked, explain why.\n\n{fail_context}"})
        else:
            final_text += "\n\nThe harness still reports failures after the repair limit. Review the report below before merging."

    changes = tools.changes()
    if agent_error and changes:
        paths = ", ".join(change["path"] for change in changes)
        original_error = agent_error
        agent_error = f"Earlier edits were applied. {original_error}"
        final_text = f"Partial work: successful tool calls changed {paths}. A later agent or verification step failed: {original_error} Review these edits because the task may be incomplete."
    fix_prompt = ""
    if read_only and not agent_error:
        final_text, fix_prompt = split_audit(final_text)
    return {"summary": final_text, "iterations": iteration_results, "passed": bool(not agent_error and iteration_results and iteration_results[-1]["passed"]),
            "error": agent_error, "changes": changes, "fix_prompt": fix_prompt, "tool_calls": total_calls,
            "seconds": round(time.monotonic() - started, 1)}

