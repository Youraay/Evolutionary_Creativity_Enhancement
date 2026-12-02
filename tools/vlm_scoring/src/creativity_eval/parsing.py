from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ParsedRating:
    score: float | None
    reasoning: str | None
    error: str | None


def parse_rating(text: str, score_min: float, score_max: float) -> ParsedRating:
    if not text or not text.strip():
        return ParsedRating(None, None, "empty_response")

    candidates = [text.strip()]
    candidates.extend(re.findall(r"```(?:json)?\s*(.*?)```", text, flags=re.IGNORECASE | re.DOTALL))
    candidates.extend(re.findall(r"\{.*?\}", text, flags=re.DOTALL))
    for candidate in candidates:
        try:
            payload: Any = json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(payload, dict) and "score" in payload:
            return _validated(payload["score"], payload.get("reasoning"), score_min, score_max)

    match = re.search(
        r"(?:^|[\s\"'])score[\s\"']*[:=]\s*([-+]?\d+(?:\.\d+)?)",
        text,
        flags=re.IGNORECASE,
    )
    if match:
        return _validated(match.group(1), None, score_min, score_max)
    return ParsedRating(None, None, "score_not_found")


def _validated(value: Any, reasoning: Any, score_min: float, score_max: float) -> ParsedRating:
    try:
        score = float(value)
    except (TypeError, ValueError):
        return ParsedRating(
            None, str(reasoning) if reasoning is not None else None, "score_not_numeric"
        )
    if not math.isfinite(score):
        return ParsedRating(
            None, str(reasoning) if reasoning is not None else None, "score_not_finite"
        )
    if not score_min <= score <= score_max:
        return ParsedRating(
            score, str(reasoning) if reasoning is not None else None, "score_out_of_range"
        )
    return ParsedRating(score, str(reasoning) if reasoning is not None else None, None)
