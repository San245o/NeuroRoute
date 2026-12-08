"""Typed routing questions shared across collection, training, and inference."""

from __future__ import annotations

import hashlib
import json
from typing import Any

INITIAL_QUESTIONS: dict[str, dict[str, Any]] = {
    "model_role": {
        "type": "choice",
        "instructions": "Select the minimum answer-model capability needed.",
        "criteria": {
            "fast": "Simple transformation or direct answer with sufficient evidence.",
            "strong": "Difficult synthesis or reasoning likely to defeat the fast model.",
        },
    },
    "retrieval": {
        "type": "choice",
        "instructions": "Decide what external document evidence is required.",
        "criteria": {
            "none": "The supplied input is sufficient; no external document facts are needed.",
            "single": "A document lookup should supply the required evidence.",
            "iterative": "Related facts must be gathered through dependent lookups.",
        },
    },
    "calculator": {
        "type": "choice",
        "instructions": "Does answering require numerical computation?",
        "criteria": {
            "use": "Compute or check quantities, totals, ratios, or arithmetic.",
            "skip": "No numerical computation is necessary.",
        },
    },
}

VERIFICATION_QUESTION: dict[str, Any] = {
    "type": "choice",
    "instructions": "Select the level of post-generation verification required.",
    "criteria": {
        "checks": "Deterministic checks and evidence validation are sufficient.",
        "checks_and_model": "Run deterministic checks plus an independent model verification pass.",
    },
}

WEB_SEARCH_QUESTION: dict[str, Any] = {
    "type": "choice",
    "instructions": "Does answering require live internet or current real-time web information (news, stock prices, weather, recent events)?",
    "criteria": {
        "search": "Requires live or up-to-date facts from the internet.",
        "skip": "Can be answered from general knowledge, local documents, or math without searching the web.",
    },
}

FULL_QUESTIONS: dict[str, dict[str, Any]] = {
    **INITIAL_QUESTIONS,
    "verification": VERIFICATION_QUESTION,
}


def questions_hash(questions: dict[str, dict[str, Any]] | None = None) -> str:
    """Compute a stable SHA-256 digest of the routing question schema."""
    payload = questions or INITIAL_QUESTIONS
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
