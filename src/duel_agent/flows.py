"""Read-only leads from Python request handlers and corresponding browser calls."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import Callable, Iterable


FETCH = re.compile(r"""(?:const|let|var)\s+(\w+)\s*=\s*await\s+fetch\(\s*['"](/[^'"]*)['"]""")


def _routes(tree: ast.Module):
    for fn in tree.body:
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for dec in fn.decorator_list:
            if (isinstance(dec, ast.Call) and isinstance(dec.func, ast.Attribute)
                    and dec.func.attr in {"route", "get", "post", "put", "patch", "delete"}
                    and dec.args and isinstance(dec.args[0], ast.Constant) and isinstance(dec.args[0].value, str)):
                yield dec.args[0].value, dec.lineno, fn


def _json_fields(fn):
    """Look for unchecked string operations on values obtained directly from JSON."""
    bodies = {}
    for position, stmt in enumerate(fn.body):
        if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1 or not isinstance(stmt.targets[0], ast.Name):
            continue
        value = stmt.value
        target = stmt.targets[0].id
        bodies.pop(target, None)
        if isinstance(value, ast.BoolOp) and isinstance(value.op, ast.Or):
            value = value.values[0]
        method = value.func if isinstance(value, ast.Call) else value
        if (isinstance(method, ast.Attribute) and method.attr in {"get_json", "json"}
                and isinstance(method.value, ast.Name) and method.value.id == "request"):
            bodies[target] = (position, stmt.lineno)
            continue
        if not (isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute)
                and value.func.attr in {"strip", "lower", "upper", "casefold", "split"}):
            continue
        lookup = value.func.value
        if not (isinstance(lookup, ast.Call) and isinstance(lookup.func, ast.Attribute)
                and lookup.func.attr == "get" and isinstance(lookup.func.value, ast.Name)
                and lookup.func.value.id in bodies and lookup.args
                and isinstance(lookup.args[0], ast.Constant) and isinstance(lookup.args[0].value, str)):
            continue
        previous, start = bodies[lookup.func.value.id]
        # A validation branch or conversion between these lines may have handled the case.
        if position == previous + 1:
            yield start, stmt.lineno, lookup.args[0].value, value.func.attr


def inspect_flows(names: Iterable[str], load: Callable[[str], str], *, scale: int = 1) -> list[dict]:
    """Build candidate regression cases without importing, starting or sending requests to the app."""
    findings, redirects, readers = [], {}, []
    remaining, count = 3_000_000 * scale, 0
    for name in names:
        suffix = Path(name).suffix.lower()
        if suffix not in {".py", ".html", ".htm", ".js", ".jsx", ".ts", ".tsx", ".vue"}:
            continue
        if count >= 200 * scale or remaining <= 0:
            break
        count += 1
        try:
            source = load(name)
        except (OSError, ValueError):
            continue
        remaining -= len(source)
        if suffix != ".py":
            for match in FETCH.finditer(source):
                variable, route = match.groups()
                tail = source[match.end():match.end() + 600]
                parse = re.search(rf"\b{re.escape(variable)}\.json\(\s*\)", tail)
                if not parse or re.search(r"\.(?:redirected|status|headers)\b|\bfetch\(", tail[:parse.start()]):
                    continue
                line = source.count("\n", 0, match.start()) + 1
                readers.append((route, name, line, line + tail.count("\n", 0, parse.start())))
            continue
        if "@" not in source:
            continue
        try:
            tree = ast.parse(source)
        except (SyntaxError, ValueError, RecursionError):
            continue
        guards, pages = {}, {}
        for fn in tree.body:
            if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for node in ast.walk(fn):
                    if not (isinstance(node, ast.Return) and isinstance(node.value, ast.Call)
                            and isinstance(node.value.func, ast.Name)):
                        continue
                    if node.value.func.id == "render_template":
                        pages[fn.name] = node.lineno
                    if node.value.func.id == "redirect" and node.value.args:
                        destination = node.value.args[0]
                        if (isinstance(destination, ast.Call) and isinstance(destination.func, ast.Name)
                                and destination.func.id == "url_for" and destination.args
                                and isinstance(destination.args[0], ast.Constant)):
                            guards[fn.name] = (node.lineno, destination.args[0].value)
        for url, route_line, fn in _routes(tree):
            for dec in fn.decorator_list:
                if isinstance(dec, ast.Name) and dec.id in guards:
                    redirect, destination = guards[dec.id]
                    if destination in pages:
                        redirects[url] = (name, redirect, pages[destination], route_line, dec.lineno)
            for start, line, key, operation in _json_fields(fn):
                payload = json.dumps({key: None})
                guards_before = [i for stmt in fn.body if isinstance(stmt, ast.If) and stmt.lineno < start
                                 and stmt.body and isinstance(stmt.body[0], ast.Return)
                                 for i in (stmt.lineno, stmt.body[0].lineno)]
                findings.append({
                    "route": url,
                    "title": f"{url} · null {key} field",
                    "test": f"Start from a valid request to {url}. Set the field as in {payload}. Expect a controlled validation response.",
                    "risk": f"An explicit null bypasses the dictionary default. Calling .{operation}() on None raises AttributeError.",
                    "lines": {name: [route_line, *guards_before[-4:], start, line]},
                })
    for url, name, fetch, parse in readers:
        if url not in redirects:
            continue
        server, redirect, page, route, decorator = redirects[url]
        findings.append({
            "route": url,
            "title": f"{url} · redirect before JSON parsing",
            "test": f"Repeat the {url} action when its redirect condition holds. Expect navigation or a handled response.",
            "risk": "The browser can follow a redirect to a rendered page. Parsing that HTML as JSON fails.",
            "lines": {server: [redirect - 1, redirect, page, route, decorator], name: [fetch, parse]},
        })
    return findings[:6 * scale]


def case_cleared(case: dict, load: Callable[[str], str]) -> bool:
    """Recheck a selected source pattern. Never treat a missing route or caller as a repair."""
    names = list(case["lines"])
    try:
        files = {name: load(name) for name in names}
        tree = ast.parse(files[names[0]])
        if not any(url == case["route"] for url, _, _ in _routes(tree)):
            return False
        for name in names[1:]:
            if not any(match[2] == case["route"] for match in FETCH.finditer(files[name])):
                return False
    except (OSError, SyntaxError, ValueError, RecursionError):
        return False
    return not any(f["title"] == case["title"] for f in inspect_flows(names, files.__getitem__))


def flow_context(findings: list[dict], load: Callable[[str], str], seen: dict, budget: int = 2450) -> str:
    """Attach actual lines, so suspected failures can be challenged and cited."""
    records = []
    for item in findings:
        record = [item["title"], item["risk"], item["test"]]
        snippets = {}
        for name, numbers in item["lines"].items():
            try:
                lines = load(name).split("\n")
            except (OSError, ValueError):
                continue
            snippets[name] = {i: lines[i - 1] for i in sorted(set(numbers)) if 0 < i <= len(lines)}
            record.extend(f"{name}:{i}: {line}" for i, line in snippets[name].items())
        chunk = "\n".join(record)
        if len(chunk) + 2 > budget or len(snippets) != len(item["lines"]):
            continue
        for path, lines in snippets.items():
            seen.setdefault(path, {}).update(lines)
        records.append(chunk)
        budget -= len(chunk) + 2
    return "\n\n".join(records)
