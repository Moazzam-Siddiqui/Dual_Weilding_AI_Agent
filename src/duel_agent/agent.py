"""Groq-powered implementation and read-only bug triage agents."""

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
MAX_AUDIT_TOOL_CALLS = 7
MAX_FILE_BYTES = 160_000
MAX_TOOL_RESULT_CHARS = 3_500
MAX_DIALOGUE_CHARS = 6_000
IGNORED = {".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache"}
PROTECTED_NAMES = {".env", ".env.local", ".env.production", "id_rsa", "id_ed25519"}


def _is_sensitive(path: Path) -> bool:
    name = path.name.lower()
    return name.startswith(".env") or name in PROTECTED_NAMES or name in {"secrets.json", "credentials.json"} or path.suffix.lower() in {".pem", ".key", ".p12", ".pfx"}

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
    _strict_tool("write_file", "Create or replace a UTF-8 text file in the repository. Use only for task-related code changes.",
                 {"path": {"type": "string"}, "content": {"type": "string"}, "reason": {"type": "string"}}, ["path", "content", "reason"]),
]

SYSTEMS = {
    "builder": "You are Forge, the implementation agent. The user wants code changed. Inspect the relevant repository files, implement the requested change, and add or update tests where practical. For broad tasks, split the work into small, testable steps. You may create or edit repository files with the write_file tool. Call one tool at a time and use valid JSON matching its schema. The application automatically checks your changes after each pass. Never claim checks passed unless the harness output confirms it. Do not edit secrets or generated files. Summarize changes and any remaining risks.",
    "debugger": "You are Sentinel, a READ-ONLY bug investigator. Never change, create, delete, or write files. Analyze program behavior and deployment logic, not just lint or test status. Do not repeat the harness summary; it is shown separately. Read project documentation before labeling behavior a defect. Only report a bug when repository evidence shows a reachable behavior violates a documented requirement or produces an objectively broken result. Do not label optional hardening, style preferences, or caller-specific expectations (such as JSON response format) as bugs without a repository contract. Separate confirmed bugs from unverified risks; keep unverified risks to at most two. For every finding include exact file:line evidence, trigger/reproduction, impact, and next debug/fix action. If none are confirmed, say so. Never invent evidence or claim tests ran. Avoid rereading files. Inspect README, core logic, and relevant deployment files, then stop within the read-call budget and report concisely.",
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


def _is_token_limit_error(exc: Exception) -> bool:
    body = getattr(exc, "body", None)
    details = (json.dumps(body, default=str) if body is not None else str(exc)).casefold()
    return "rate_limit_exceeded" in details and ("tokens per minute" in details or "requested" in details)


def _dialogue_size(dialogue: list[dict]) -> int:
    return sum(len(str(message.get("content") or "")) + sum(len(str(call)) for call in message.get("tool_calls", [])) for message in dialogue)


def _compact_dialogue(dialogue: list[dict], budget: int = MAX_DIALOGUE_CHARS) -> None:
    if _dialogue_size(dialogue) <= budget:
        return
    first = dialogue[0]
    call_labels: dict[str, str] = {}
    observations: list[tuple[str, str]] = []
    for message in dialogue[1:]:
        if message.get("role") == "assistant":
            for call in message.get("tool_calls", []):
                function = call.get("function", {})
                try:
                    args = json.loads(function.get("arguments") or "{}")
                except json.JSONDecodeError:
                    args = {}
                label = str(args.get("path") or function.get("name") or "tool result")
                call_labels[call.get("id", "")] = label
        elif message.get("role") == "tool":
            label = call_labels.get(message.get("tool_call_id", ""), "tool result")
            observations.append((label, str(message.get("content") or "")))
    kept = []
    remaining = max(2_000, budget - len(str(first.get("content") or "")) - 500)
    seen_paths: set[str] = set()
    for label, observation in reversed(observations):
        if remaining <= 0:
            break
        if label in seen_paths and label != "list_files":
            continue
        seen_paths.add(label)
        excerpt = f"Evidence from {label}:\n{observation[-min(1_500, remaining - min(200, remaining)):] if remaining > 200 else observation[-remaining:]}"
        if not excerpt:
            continue
        kept.append(excerpt)
        remaining -= len(excerpt) + 48
    context = "Earlier tool-call history was compacted to fit Groq's TPM limit. Evidence entries are labeled with their repository-relative paths. Do not claim a file was inspected unless it appears below.\n\n" + "\n\n---\n\n".join(reversed(kept))
    dialogue[:] = [first, {"role": "user", "content": context}]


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
                params.update(include_reasoning=False, reasoning_effort="low" if temperature == 0.0 else "medium")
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


class RepositoryTools:
    def __init__(self, root: str | Path, on_event: Callable[[str], None] | None = None, *, read_only: bool = False):
        self.root = Path(root).expanduser().resolve()
        self.on_event = on_event or (lambda _message: None)
        self.read_only = read_only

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
            if self.read_only and name == "write_file":
                return "Denied: Sentinel is read-only and cannot modify repository files."
            if name == "list_files":
                limit = max(1, min(int(arguments.get("limit") or 150), 250))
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
    """Run Forge implementation passes or a single read-only Sentinel audit."""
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
    read_only = mode == "debugger"
    tools = RepositoryTools(root, emit, read_only=read_only)
    before = _snapshot(root)
    client = Groq(api_key=key)
    # Groq's GPT-OSS guidance favors putting instructions in a user message, not a system role.
    dialogue = [{"role": "user", "content": f"{SYSTEMS[mode]}\n\nRepository root: {root}\nTask: {task}\nInspect before changing files. Use repository-relative paths."}]
    tool_definitions = [tool for tool in TOOL_DEFINITIONS if not (read_only and tool["function"]["name"] == "write_file")]
    iteration_results = []
    final_text = ""
    agent_error = ""
    iteration_limit = 1 if read_only else max(1, min(max_iterations, 4))

    for iteration in range(1, iteration_limit + 1):
        emit("Sentinel audit (read-only)" if read_only else f"Forge implementation pass {iteration} of {iteration_limit}")
        calls = 0
        tool_call_limit = MAX_AUDIT_TOOL_CALLS if read_only else MAX_TOOL_CALLS_PER_PASS
        budget_reached = False
        while calls < tool_call_limit:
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
                dialogue.append({"role": "tool", "tool_call_id": call.id, "content": result[:MAX_TOOL_RESULT_CHARS]})
            if calls >= tool_call_limit:
                dialogue.append({"role": "user", "content": "The read/write tool-call budget for this pass is exhausted. Do not call more tools. Summarize what you accomplished using only the evidence already collected. For an audit, list confirmed findings and clearly labeled unverified risks; do not repeat harness status."})
                budget_reached = True
                break

        if not final_text and (budget_reached or read_only):
            emit("Preparing evidence-based audit summary" if read_only else "Preparing implementation summary")
            try:
                final_text = _create_summary(client, model, dialogue)
            except Exception as exc:
                final_text = "The tool-call limit was reached, but the final summary request failed. Review the activity and harness report for the evidence collected."
                agent_error = str(exc)

        emit("Read-only syntax scan" if read_only else "Quick syntax scan")
        quick_report = run_harness(root, full=False)
        if quick_report.passed and not read_only:
            emit("Running full test suite")
            report = run_harness(root, full=True)
        else:
            report = quick_report
        iteration_results.append(report.to_dict())
        if agent_error:
            break
        if read_only:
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

    changes = _changes(before, _snapshot(root))
    if agent_error and changes:
        paths = ", ".join(change["path"] for change in changes)
        agent_error = "Groq could not parse a later tool call. Earlier edits were applied; review the diff because the task may be incomplete."
        final_text = f"Partial work: successful tool calls changed {paths}. A later model step failed, so these edits may not complete the request. Review them before applying."
    return {"summary": final_text, "iterations": iteration_results, "passed": bool(not agent_error and iteration_results and iteration_results[-1]["passed"]), "error": agent_error, "changes": changes}

