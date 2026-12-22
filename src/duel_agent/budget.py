"""Shared preflight for Groq requests and editable agent drafts."""

import json
import os
from dataclasses import dataclass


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
