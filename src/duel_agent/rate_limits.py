"""Bounded Groq recovery. Only the rejected inference is retried, never a repository action."""

from __future__ import annotations

import math
import re
import time
from collections.abc import Callable
from email.utils import parsedate_to_datetime

MAX_WAIT_SECONDS = 60.0


class GroqBusy(RuntimeError):
    """The next model slot exceeds this run's retry or wait budget."""


def retry_seconds(exc: Exception) -> float:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", {})
    value = str(headers.get("retry-after", headers.get("Retry-After", ""))).strip()
    if re.fullmatch(r"\d{1,9}(?:\.\d+)?", value):
        return max(0.1, float(value))
    if value:
        try:
            return max(0.1, parsedate_to_datetime(value).timestamp() - time.time())
        except (ValueError, OverflowError, TypeError, OSError):
            pass
    # Some Groq errors only include the delay in the response body, e.g. "1m2.5s".
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        body = body.get("error", body)
    message = body.get("message") if isinstance(body, dict) else body
    match = re.search(r"try again in\s+((?:\d{1,9}(?:\.\d+)?\s*(?:ms|[dhms])\s*)+)", str(message or exc), re.I)
    if match:
        units = {"d": 86400, "h": 3600, "m": 60, "s": 1, "ms": 0.001}
        parts = re.findall(r"(\d+(?:\.\d+)?)\s*(ms|[dhms])", match[1].lower())
        return max(0.1, sum(float(n) * units[unit] for n, unit in parts))
    return 5.0


def duration(seconds: float) -> str:
    if seconds >= 3600:
        return f"{math.ceil(seconds / 3600)}h"
    if seconds >= 120:
        return f"{math.ceil(seconds / 60)}m"
    return f"{math.ceil(seconds)}s"


class RateWindow:
    """Share only model deadlines across a session. The wait budget resets on a new run."""

    def __init__(self, emit: Callable[[str], None] | None = None,
                 deadlines: dict[str, float] | None = None, fallback: str = ""):
        self.emit = emit or (lambda _: None)
        self.deadlines = deadlines if deadlines is not None else {}
        self.fallback = fallback
        self.remaining = MAX_WAIT_SECONDS

    def request(self, model: str, send: Callable):
        models = [model]
        if self.fallback and self.fallback != model:
            models.append(self.fallback)
        waited = False
        # One attempt per available model, then at most one retry after a cooldown.
        for _ in range(len(models) + 1):
            now = time.monotonic()
            selected = min(models, key=lambda m: max(now, self.deadlines.get(m, 0)))
            delay = self.deadlines.get(selected, 0) - now
            if delay > 0:
                if waited or delay > self.remaining:
                    break
                self.remaining -= delay
                waited = True
                self.emit(f"Groq is busy. Resuming this step on {selected} in {duration(delay)}")
                time.sleep(math.ceil(delay * 100) / 100 + 0.1)
            if selected != model:
                self.emit(f"Using {selected} while {model} cools down")
            try:
                response = send(selected)
            except Exception as exc:
                if getattr(exc, "status_code", None) != 429:
                    raise
                seconds = retry_seconds(exc)
                self.deadlines[selected] = time.monotonic() + seconds
                self.emit(f"Groq rate limit on {selected}. Retry in {duration(seconds)}")
            else:
                self.deadlines.pop(selected, None)
                return response
        delay = min(self.deadlines.get(m, 0) for m in models) - time.monotonic()
        hint = f"Try again in about {duration(delay)}." if delay > 0 else "Try again now."
        raise GroqBusy(f"Groq is rate limited. {hint} Your draft and any successful edits are preserved.")
