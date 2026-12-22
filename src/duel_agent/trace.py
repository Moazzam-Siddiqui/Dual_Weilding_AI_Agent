"""Bounded, read-only symbol lookup. No project modules are imported or executed."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

from .context import SOURCE_SUFFIXES

CODE = SOURCE_SUFFIXES - {"json", "yaml", "yml", "toml", "ini", "cfg", "txt", "md", "xml"}
TEST_PATH = re.compile(r"(?:^|[/_.-])(?:tests?|specs?|__tests__)(?:[/_.-]|$)|(?:Test|Spec)\.")
KINDS = ("definition", "call", "test", "import", "reference")


@dataclass(frozen=True)
class Hit:
    kind: str
    path: str
    number: int
    line: str


def _python_hits(source: str, symbol: str) -> dict[int, str]:
    tree = ast.parse(source)
    hits = {}
    aliases = {symbol}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == symbol:
            hits[node.lineno] = "definition"
        elif isinstance(node, ast.ImportFrom):
            for item in node.names:
                if item.name == symbol:
                    aliases.add(item.asname or symbol)
                    hits[item.lineno] = "import"
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            if ((isinstance(fn, ast.Name) and fn.id in aliases)
                    or (isinstance(fn, ast.Attribute) and fn.attr == symbol)):
                hits.setdefault(node.lineno, "call")
        elif isinstance(node, ast.Name) and node.id in aliases and isinstance(node.ctx, ast.Load):
            hits.setdefault(node.lineno, "reference")
    return hits


def _text_hits(lines: list[str], symbol: str) -> dict[int, str]:
    token = r"\b" + re.escape(symbol) + r"\b"
    word = re.compile(token)
    definition = re.compile(r"\b(?:class|def|interface|function|func|fn|struct|enum|const|let|var)\s+" + token)
    call = re.compile(token + r"\s*\(")
    hits = {}
    for number, line in enumerate(lines, 1):
        if not word.search(line) or line.lstrip().startswith(("//", "#", "/*", "*")):
            continue
        if definition.search(line):
            hits[number] = "definition"
        elif re.search(r"\b(?:import|require|include|use)\b", line):
            hits[number] = "import"
        elif call.search(line):
            hits[number] = "call"
        else:
            hits[number] = "reference"
    return hits


def trace_symbol(symbol: str, names: Iterable[str], load: Callable[[str], str], *,
                 scale: int = 1) -> tuple[list[Hit], int, bool]:
    """Return candidate locations across files, balancing definitions, callers and tests."""
    if not isinstance(symbol, str) or not symbol.isidentifier() or len(symbol) > 100:
        raise ValueError("Provide one identifier without parentheses or a module prefix.")
    groups: dict[str, list[Hit]] = {kind: [] for kind in KINDS}
    remaining = 6_000_000 * scale
    scanned = 0
    partial = False
    for name in names:
        suffix = Path(name).suffix[1:].lower()
        if suffix not in CODE or name.endswith((".min.js", ".min.css")):
            continue
        if remaining <= 0 or scanned >= 600 * scale:
            partial = True
            break
        try:
            source = load(name)
        except (ValueError, OSError):
            partial = True
            continue
        scanned += 1
        remaining -= len(source)
        if symbol not in source:
            continue
        lines = source.split("\n")
        try:
            matches = _python_hits(source, symbol) if suffix in {"py", "pyi"} else _text_hits(lines, symbol)
        except (SyntaxError, ValueError, RecursionError):
            matches = _text_hits(lines, symbol)
        counts = dict.fromkeys(KINDS, 0)
        for number, kind in sorted(matches.items()):
            if TEST_PATH.search(name) and kind in {"call", "reference"}:
                kind = "test"
            if counts[kind] >= 3 * scale or len(groups[kind]) >= 12 * scale:
                partial = True
                continue
            counts[kind] += 1
            groups[kind].append(Hit(kind, name, number, lines[number - 1]))
    ordered = [group[i] for i in range(12 * scale) for group in groups.values() if i < len(group)]
    return ordered, scanned, partial
