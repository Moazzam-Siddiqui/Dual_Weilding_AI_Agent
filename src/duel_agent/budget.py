"""Shared preflight for Groq requests and editable agent drafts."""

import json
import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Research:
    """Local scan multiplier and character ceilings. Groq still sets the final request limit."""
    scale: int
    initial: int
    excerpt: int
    dialogue: int
    report: int


RESEARCH = {
    "Compact": Research(scale=1, initial=1900, excerpt=2700, dialogue=6000, report=3700),
    "Expanded": Research(scale=2, initial=6500, excerpt=5500, dialogue=15000, report=8000),
    "Deep": Research(scale=4, initial=12000, excerpt=9000, dialogue=30000, report=14000),
}
DEFAULT_DEPTH = "Expanded"


@dataclass(frozen=True)
class Budget:
    total: int
    input_estimate: int
    output: int

    @property
    def warning(self) -> str:
        if self.output:
            return ""
        return (f"The draft exceeds the {self.total:,}-token request budget after allowing for "
                "instructions, context and a response. The full draft is preserved. "
                "Run one finding at a time or shorten the request.")


def request_budget(params: dict, limits: dict[str, int] | None, reserve: int = 0) -> Budget:
    """Estimate the serialized prompt including tool schemas, with margin for chat framing."""
    try:
        total = int(os.getenv("GROQ_REQUEST_TOKEN_BUDGET", "8000"))
    except ValueError:
        total = 8000
    if total <= 0:
        total = 8000
    payload = json.dumps([params.get("messages", []), params.get("tools", [])],
                         ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    estimate = (len(payload) + 2) // 3 + 200 + reserve
    requested = params["max_completion_tokens"]
    ceiling = min(requested, (limits or {}).get(params["model"], requested))
    available = total - estimate
    output = min(ceiling, available) if available >= min(256, ceiling) else 0
    return Budget(total, estimate, output)
