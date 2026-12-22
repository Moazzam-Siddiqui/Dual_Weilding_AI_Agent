"""Select a small, reproducible set of source windows for a task or traceback."""

from __future__ import annotations

import ast
import posixpath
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
    # Accept explicit adjacent Markdown fields. Never pair a number with a distant filename.
    text = re.sub(
        r"(?im)^[ \t*]*file:[ \t*\x60]*([\w./-]+\.[\w-]+)[ \t*\x60]*\r?\n"
        r"[ \t*]*(?:faulty |affected )?line:[ \t*\x60]*L?(\d{1,8})\b",
        r"\1:\2", text,
    )
    # Markdown reports sometimes split a path and its line number into adjacent cells.
    text = re.sub(r"(?m)(\|[ \t]*[\x60*]*)([\w./-]+\.[\w-]+)[\x60*]*[ \t]*\|[ \t]*[\x60*]*L?(\d+)",
                  r"\1\2:\3", text)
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


def _imports(name: str, source: str) -> set[str]:
    """Resolve common local imports to candidates in the existing file inventory."""
    parent = posixpath.dirname(name)
    candidates = set()
    if name.endswith(".py"):
        try:
            tree = ast.parse(source)
        except (SyntaxError, ValueError, RecursionError):
            return candidates
        for node in tree.body:
            if isinstance(node, ast.ImportFrom):
                modules = [node.module] if node.module else [item.name for item in node.names]
                roots = [posixpath.join(parent, *[".."] * (node.level - 1))] if node.level else ["", "src", parent]
            elif isinstance(node, ast.Import):
                modules, roots = [item.name for item in node.names], ["", "src", parent]
            else:
                continue
            for base in roots:
                for module in modules:
                    path = posixpath.normpath(posixpath.join(base, module.replace(".", "/")))
                    candidates.update((path + ".py", path + "/__init__.py"))
    else:
        for ref in re.findall(r"""(?:from\s+|require\(\s*|import\s*)['"](\.{1,2}/[^'"]+)['"]""", source):
            path = posixpath.normpath(posixpath.join(parent, ref))
            candidates.add(path)
            for ext in ("ts", "tsx", "js", "jsx"):
                candidates.update((f"{path}.{ext}", f"{path}/index.{ext}"))
    return candidates


def select_sources(names: list[str], task: str, load: Callable[[str], str], *,
                   scale: int = 1) -> tuple[list[str], dict[str, int]]:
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
        if parts & {"test", "tests", "spec"}:
            score += 10 if not deploying else -10
        if base == "readme.md":
            score += 6
        scores[name] = score

    symbols = re.findall(r"\b[A-Za-z_]\w{2,79}\b", task)
    explicit = re.findall(r"\b([a-zA-Z_]\w{2,79})\(", task)
    keys = list(dict.fromkeys(explicit + [s for s in symbols if "_" in s or re.search(r"[a-z][A-Z]", s)]))[:8 * scale]
    routes = re.findall(r"""(?<![\w./])/[a-zA-Z][\w/-]*""", task)[:5 * scale]
    if keys or routes or (words and not deploying):
        token = re.compile(r"\b(?:" + "|".join(map(re.escape, keys)) + r")\b") if keys else None
        remaining = 2_000_000 * scale
        scan_types = SOURCE_SUFFIXES if keys else {"py", "js", "ts", "jsx", "tsx", "vue", "html", "htm"}
        for name in sorted(scores, key=scores.get, reverse=True)[:(160 if keys or routes else 12) * scale]:
            if remaining <= 0:
                break
            if name in focus or Path(name).suffix[1:].lower() not in scan_types:
                continue
            try:
                source = load(name)
            except (OSError, ValueError):
                continue
            remaining -= len(source)
            best = 0
            for number, line in enumerate(source.splitlines(), 1):
                endpoint = any(f'"{r}"' in line or f"'{r}'" in line for r in routes)
                route = re.search(r"""(?:\.(?:route|get|post)|fetch)\(\s*['"](/[\w/-]+)['"]""", line)
                related_route = bool(route and words.intersection(_words(route[1])))
                if not endpoint and not related_route and not (token and token.search(line)):
                    continue
                weight = 75 if re.search(r"\b(def|class|function|func|fn|const|interface|type)\s+", line) else 45
                if endpoint:
                    weight = 95 if "@" in line or "fetch(" in line else 70
                elif related_route:
                    weight = 60
                if weight > best:
                    best, focus[name] = weight, number
            scores[name] += best
    if not deploying:
        seeds = sorted(scores, key=scores.get, reverse=True)[:3 * scale]
        for seed in seeds:
            if not seed.endswith((".py", ".ts", ".tsx", ".js", ".jsx")):
                continue
            try:
                related = _imports(seed, load(seed))
            except (OSError, ValueError):
                continue
            for name in related.intersection(scores):
                scores[name] = max(scores[name], 18)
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
