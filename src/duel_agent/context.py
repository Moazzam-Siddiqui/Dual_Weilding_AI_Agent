"""Select a small, reproducible set of source windows for a task or traceback."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Callable

from .harness import PROJECT_MANIFESTS


ENTRY_POINTS = {"app", "main", "server", "api", "index", "manage", "streamlit_app", "program"}
DEPLOY_FILES = {"dockerfile", "procfile", "render.yaml", "jenkinsfile", "docker-compose.yml", "compose.yaml"}
MANIFESTS = {name.lower() for name in PROJECT_MANIFESTS}
SOURCE_SUFFIXES = set("""
py pyi js ts jsx tsx mjs cjs vue svelte java kt kts scala cs fs go rs c cpp cc h hpp rb php swift
html htm css scss sh bash ps1 sql tf dart lua ex exs r pl yaml yml toml json ini cfg xml md txt
""".split())
FILE = re.compile(
    r"(?<![\w./-])(?:[\w.-]+/)*(?:[\w.-]+\.(?:" + "|".join(sorted(SOURCE_SUFFIXES)) +
    r")|Dockerfile|Procfile|Jenkinsfile|Makefile)\b", re.I
)
LOCATION = re.compile(
    r"""(?<![\w./-])((?:[\w.-]+/)*[\w.-]+)[\x60'"]?(?::(?:L)?|#L|(?:,| at)?\s+line\s+)(\d{1,8})"""
    r"(?:[ \t]*[-\u2010-\u2015\u2212][ \t]*L?(\d{1,8}))?\b", re.I
)


def locations(text: str) -> list[tuple[str, int, int]]:
    """Accept relative path:line, GitHub anchors and Python traceback frames."""
    text = re.sub(r"(?<![\w./-])\./", "", text.replace("\\", "/"))
    return list(dict.fromkeys(
        (name, int(start), int(end or start))
        for name, start, end in LOCATION.findall(text)
        if "." in name or "/" in name or name.lower() in DEPLOY_FILES | {"makefile"}
    ))


def _words(text: str) -> set[str]:
    words = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
    return set(re.findall(r"[a-z0-9]{3,}", words.lower())) - {
        "the", "and", "for", "file", "line", "from", "this", "with", "that", "fix", "add", "src",
    }


def select_sources(names: list[str], task: str, load: Callable[[str], str]) -> tuple[list[str], dict[str, int]]:
    """Rank explicit references first. Look up distinctive symbols within a bounded local read budget."""
    task = re.sub(r"(?<![\w./-])\./", "", task.replace("\\", "/"))
    refs = dict.fromkeys(FILE.findall(task))
    focus = {name: start for name, start, _ in reversed(locations(task))}
    # Python syntax errors often print a full path followed by just "(basename.py, line 14)".
    if focus:
        counts = Counter(Path(name).name for name in names)
        for name in names:
            base = Path(name).name
            if base in focus and counts[base] == 1:
                focus.setdefault(name, focus[base])
    words = _words(task)
    deploying = bool(words & {"render", "deploy", "deployment", "startup", "dependencies", "docker"})
    scores = {}
    for name in names:
        path = Path(name)
        base = path.name.lower()
        if name in focus or name in refs:
            scores[name] = 300 if name in focus else 250
            continue
        if base.endswith((".min.js", ".min.css", ".lock", "-lock.json")):
            continue
        parts = _words(name)
        score = 12 * len(words & parts) - min(name.count("/"), 8)
        if path.name in refs:
            score += 100
        if base in MANIFESTS | DEPLOY_FILES:
            score += 35 if deploying else 10
        elif path.stem.lower() in ENTRY_POINTS and path.suffix[1:].lower() in SOURCE_SUFFIXES:
            score += 22
        elif path.suffix[1:].lower() in SOURCE_SUFFIXES:
            score += 4
        if "test" in parts and "test" not in words:
            score -= 3
        scores[name] = score

    symbols = re.findall(r"\b[A-Za-z_]\w{2,79}\b", task)
    explicit = re.findall(r"\b([a-zA-Z_]\w{2,79})\(", task)
    keys = list(dict.fromkeys(explicit + [s for s in symbols if "_" in s or re.search(r"[a-z][A-Z]", s)]))[:8]
    if keys:
        token = re.compile(r"\b(?:" + "|".join(map(re.escape, keys)) + r")\b")
        remaining = 2_000_000
        for name in sorted(scores, key=scores.get, reverse=True)[:160]:
            if remaining <= 0:
                break
            if name in focus or Path(name).suffix[1:].lower() not in SOURCE_SUFFIXES:
                continue
            try:
                source = load(name)
            except (OSError, ValueError):
                continue
            remaining -= len(source)
            best = 0
            for number, line in enumerate(source.splitlines(), 1):
                if not token.search(line):
                    continue
                weight = 75 if re.search(r"\b(def|class|function|func|fn|const|interface|type)\s+", line) else 45
                if weight > best:
                    best, focus[name] = weight, number
            scores[name] += best
    return sorted(scores, key=scores.get, reverse=True), focus


def audit_evidence(text: str, seen: dict[str, dict[int, str]]) -> list[dict]:
    """Match exact lines against the excerpts supplied to Sentinel. Never open model-provided paths."""
    rows = []
    for name, start, end in locations(text):
        lines = seen.get(name, {})
        matched = 0 < start <= end and end - start < 120 and all(i in lines for i in range(start, end + 1))
        label = f"{name}:{start}" + (f"-{end}" if end != start else "")
        snippet = "\n".join(f"{i}: {lines[i]}" for i in range(start, min(end, start + 5) + 1)) if matched else ""
        rows.append({"location": label, "matched": matched, "snippet": snippet})
    return rows


def missing_windows(draft: str, seen: dict[str, dict[int, str]], load: Callable[[str], str],
                    budget: int = 1650) -> dict[str, dict[int, str]]:
    """Fetch only missing citations, using the same guarded loader as repository reads."""
    windows: dict[str, dict[int, str]] = {}
    for name, start, end in locations(draft)[:10]:
        if not 0 < start <= end or end - start >= 12:
            continue
        known = seen.get(name, {}) | windows.get(name, {})
        if all(i in known for i in range(start, end + 1)):
            continue
        try:
            lines = load(name).splitlines()
        except (OSError, ValueError):
            continue
        if end > len(lines):
            continue
        for radius in (3, 1, 0):
            window = {i: lines[i - 1] for i in range(max(1, start - radius), min(len(lines), end + radius) + 1)}
            size = len(name) + 10 + sum(len(line) + 10 for line in window.values())
            if size <= budget:
                windows.setdefault(name, {}).update(window)
                budget -= size
                break
        if budget < 100 or len(windows) >= 3:
            break
    return windows
