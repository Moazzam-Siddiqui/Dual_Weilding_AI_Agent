"""Groq-powered coding agents with a bounded tool and repair loop."""

from __future__ import annotations

import json
import os
import subprocess
import difflib
from pathlib import Path
from typing import Callable

from groq import Groq

from .harness import run_harness

MODEL_DEFAULT = "openai/gpt-oss-120b"
FALLBACK_MODEL = "openai/gpt-oss-20b"
MAX_TOOL_CALLS_PER_PASS = 10
MAX_FILE_BYTES = 160_000
IGNORED = {".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache"}
PROTECTED_NAMES = {".env", ".env.local", ".env.production", "id_rsa", "id_ed25519"}


def _is_sensitive(path: Path) -> bool:
    name = path.name.lower()
    return name.startswith(".env") or name in PROTECTED_NAMES or name in {"secrets.json", "credentials.json"} or path.suffix.lower() in {".pem", ".key", ".p12", ".pfx"}

TOOL_DEFINITIONS = [
    {"type": "function", "function": {"name": "list_files", "description": "List source files in the selected repository, relative paths only.", "parameters": {"type": "object", "properties": {"limit": {"type": "integer", "description": "Maximum results, at most 250"}}, "required": []}}},
    {"type": "function", "function": {"name": "read_file", "description": "Read a UTF-8 text file in the repository.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "search_code", "description": "Search repository text for a literal string; returns matching paths and lines.", "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}}, "required": ["query"]}}},
    {"type": "function", "function": {"name": "write_file", "description": "Create or replace a UTF-8 text file in the repository. Use only for task-related code changes.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}, "reason": {"type": "string"}}, "required": ["path", "content", "reason"]}}},
]

SYSTEMS = {
    "builder": "You are Forge, a senior software implementation agent. Work in the provided repository using tools. First inspect relevant files, then make the smallest complete change that solves the request. For broad requests, identify the highest-impact gaps and work in small, testable steps. Call one tool at a time and use valid JSON matching its schema. The application automatically runs a fast scan and the full test suite after your pass; do not try to invoke a checker tool. Respect existing conventions, preserve unrelated behavior, and explain design choices. Never claim checks passed unless the harness output confirms it. Do not edit secrets, generated files, or dependency lockfiles unless requested. After changes, summarize files changed and any remaining risks.",
    "debugger": "You are Sentinel, a senior debugging and reliability agent. Find the root cause before editing; inspect relevant code and existing tests, then make a minimal fix. Pay special attention to edge cases, regressions, security boundaries, and production failures. Use tool output as evidence. Call one tool at a time and use valid JSON matching its schema. The application automatically runs a fast scan and the full test suite after your pass; do not try to invoke a checker tool. Do not suppress failing checks to get a green result. Never claim checks passed unless the harness output confirms it. After changes, summarize root cause, fix, and remaining risks.",
}


def get_api_key() -> str | None:
    return os.getenv("GROQ_API_KEYY") or os.getenv("GROQ_API_KEY")


class ToolCallGenerationError(RuntimeError):
    """Groq could not produce a valid tool call after bounded retries."""


def _is_tool_parse_failure(exc: Exception) -> bool:
    body = getattr(exc, "body", None)
    details = json.dumps(body, default=str) if body is not None else str(exc)
    details = details.casefold()
    return "output_parse_failed" in details or "failed_generation" in details or "invalid tool call generated" in details


def _create_completion(client: Groq, model: str, dialogue: list[dict], tools: list[dict], emit: Callable[[str], None]):
    attempts = [(model, 0.1), (model, 0.0), (FALLBACK_MODEL, 0.0)]
    for index, (attempt_model, temperature) in enumerate(attempts):
        if index:
            dialogue.append({"role": "user", "content": "The previous tool-call format was rejected. Retry the same task using one tool at a time, valid JSON arguments that match the schema, and a small focused file change. Do not repeat malformed syntax."})
            emit(f"Retrying tool call with {'a lower temperature' if index == 1 else FALLBACK_MODEL}")
        try:
            params = {"model": attempt_model, "messages": dialogue, "tools": tools,
                      "tool_choice": "auto", "parallel_tool_calls": False,
                      "temperature": temperature, "max_completion_tokens": 6000}
            if attempt_model.startswith("openai/gpt-oss-"):
                params.update(include_reasoning=False, reasoning_effort="low" if temperature == 0.0 else "medium")
            return client.chat.completions.create(**params)
        except Exception as exc:
            if not _is_tool_parse_failure(exc):
                raise
            if index == len(attempts) - 1:
                raise ToolCallGenerationError(
                    "Groq rejected the tool-call format after retries. No malformed call was executed. "
                    "Try again, split a broad request into smaller tasks, or select another tool-capable model."
                ) from exc
    raise AssertionError("unreachable")


class RepositoryTools:
    def __init__(self, root: str | Path, on_event: Callable[[str], None] | None = None):
        self.root = Path(root).expanduser().resolve()
        self.on_event = on_event or (lambda _message: None)

    def _path(self, value: str) -> Path:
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
        if any(part in IGNORED for part in Path(value).parts):
            raise ValueError("Agent file operations are disabled in generated or version-control folders.")
        return path

    def dispatch(self, name: str, arguments: dict) -> str:
        try:
            if name == "list_files":
                limit = max(1, min(int(arguments.get("limit", 150)), 250))
                files = []
                for path in self.root.rglob("*"):
                    if path.is_file() and not _is_sensitive(path) and not any(part in IGNORED for part in path.relative_to(self.root).parts):
                        files.append(path.relative_to(self.root).as_posix())
                        if len(files) >= limit:
                            break
                self.on_event(f"Listed repository files ({len(files)} shown)")
                return "\n".join(files) or "No files found."
            if name == "read_file":
                path = self._path(arguments["path"])
                if _is_sensitive(path):
                    return "Read rejected: credential and key files are protected."
                if not path.is_file():
                    return f"File not found: {arguments['path']}"
                if path.stat().st_size > MAX_FILE_BYTES:
                    return f"File is larger than {MAX_FILE_BYTES} bytes; use search_code for targeted context."
                self.on_event(f"Read {path.relative_to(self.root).as_posix()}")
                return path.read_text(encoding="utf-8")
            if name == "search_code":
                needle = str(arguments["query"])
                limit = max(1, min(int(arguments.get("limit", 80)), 150))
                hits = []
                for path in self.root.rglob("*"):
                    if not path.is_file() or _is_sensitive(path) or any(part in IGNORED for part in path.relative_to(self.root).parts) or path.stat().st_size > MAX_FILE_BYTES:
                        continue
                    try:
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
            if name == "write_file":
                path = self._path(arguments["path"])
                content = str(arguments["content"])
                if len(content.encode("utf-8")) > MAX_FILE_BYTES:
                    return f"Write rejected: file is larger than {MAX_FILE_BYTES} bytes."
                if path.suffix.lower() in {".pem", ".key", ".p12", ".pfx"} or path.name in PROTECTED_NAMES:
                    return "Write rejected: credential and key files are protected."
                if ".env" in path.name and path.name != ".env.example":
                    return "Write rejected: environment secret files are protected."
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(content, encoding="utf-8", newline="\n")
                relative = path.relative_to(self.root).as_posix()
                self.on_event(f"Wrote {relative}: {arguments['reason']}")
                return f"Updated {relative}."
            return f"Unknown tool: {name}"
        except (KeyError, TypeError, ValueError, OSError) as exc:
            return f"Tool error: {exc}"


def _snapshot(root: Path) -> dict[str, str]:
    """Capture editable text files to produce diffs including newly created files."""
    result = {}
    for path in root.rglob("*"):
        relative = path.relative_to(root)
        if not path.is_file() or _is_sensitive(path) or any(part in IGNORED for part in relative.parts):
            continue
        try:
            if path.stat().st_size <= MAX_FILE_BYTES:
                result[relative.as_posix()] = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
    return result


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
    """Run tool calls and harness-feedback repair passes; edits are applied in the selected repo."""
    if mode not in SYSTEMS:
        raise ValueError("Choose builder or debugger mode.")
    key = get_api_key()
    if not key:
        raise RuntimeError("Groq API key not found. Set GROQ_API_KEYY or GROQ_API_KEY in your environment/.env file.")
    if not task.strip():
        raise ValueError("Describe the coding task first.")
    root = Path(workspace).expanduser().resolve()
    if not root.is_dir():
        raise ValueError("Choose an existing repository folder.")
    emit = on_event or (lambda _message: None)
    tools = RepositoryTools(root, emit)
    before = _snapshot(root)
    client = Groq(api_key=key)
    # Groq's GPT-OSS guidance favors putting instructions in a user message, not a system role.
    dialogue = [{"role": "user", "content": f"{SYSTEMS[mode]}\n\nRepository root: {root}\nTask: {task}\nInspect before changing files. Use repository-relative paths."}]
    tool_definitions = TOOL_DEFINITIONS
    iteration_results = []
    final_text = ""
    agent_error = ""

    for iteration in range(1, max(1, min(max_iterations, 4)) + 1):
        emit(f"Agent pass {iteration} of {max_iterations}")
        calls = 0
        while calls < MAX_TOOL_CALLS_PER_PASS:
            try:
                response = _create_completion(client, model, dialogue, tool_definitions, emit)
            except ToolCallGenerationError as exc:
                agent_error = str(exc)
                final_text = agent_error
                break
            message = response.choices[0].message
            assistant_message = {"role": "assistant", "content": message.content or ""}
            if message.tool_calls:
                assistant_message["tool_calls"] = [{"id": call.id, "type": "function", "function": {"name": call.function.name, "arguments": call.function.arguments}} for call in message.tool_calls]
            dialogue.append(assistant_message)
            if not message.tool_calls:
                final_text = message.content or final_text
                break
            for call in message.tool_calls:
                calls += 1
                try:
                    args = json.loads(call.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                emit(f"Tool: {call.function.name}")
                result = tools.dispatch(call.function.name, args)
                dialogue.append({"role": "tool", "tool_call_id": call.id, "content": result[:16000]})
            if calls >= MAX_TOOL_CALLS_PER_PASS:
                dialogue.append({"role": "user", "content": "Tool-call limit reached for this pass. Summarize current work and stop."})

        emit("Quick syntax scan")
        quick_report = run_harness(root, full=False)
        if quick_report.passed:
            emit("Running full test suite")
            report = run_harness(root, full=True)
        else:
            report = quick_report
        iteration_results.append(report.to_dict())
        if agent_error:
            break
        if report.passed:
            if iteration < max_iterations:
                # Successful check means the bounded repair loop can stop early.
                break
        elif iteration < max_iterations:
            fail_context = report.to_markdown()
            dialogue.append({"role": "user", "content": f"The harness found failures. Inspect the exact output, fix root causes without weakening checks, then stop so the harness can run again.\n\n{fail_context}"})
        else:
            final_text += "\n\nThe harness still reports failures after the repair limit. Review the report below before merging."

    return {"summary": final_text, "iterations": iteration_results, "passed": bool(not agent_error and iteration_results and iteration_results[-1]["passed"]), "error": agent_error, "changes": _changes(before, _snapshot(root))}

