"""Deterministic scoring for retrieval recall, numeric/text answers, and abstention."""

from __future__ import annotations

import re
from typing import Any

from neuroroute.contracts import EvidenceItem, RunResult

_NUM_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")
_ABSTAIN_RE = re.compile(
    r"\b(not\s+(?:specified|mentioned|covered|stated|found|available|provided)|"
    r"no\s+(?:policy|information|evidence|data|mention)|"
    r"insufficient\s+(?:evidence|information)|cannot\s+(?:determine|answer|verify)|"
    r"unable\s+to\s+(?:determine|verify)|does\s+not\s+(?:specify|cover|mention))\b",
    re.IGNORECASE,
)


def extract_numbers(text: str) -> list[float]:
    values: list[float] = []
    for raw in _NUM_RE.findall(text):
        try:
            values.append(float(raw.replace(",", "")))
        except ValueError:
            continue
    return values


def score_retrieval_recall(
    evidence: list[EvidenceItem],
    required_evidence: list[str] | None,
) -> float | None:
    """Return fraction of required document IDs present in retrieved evidence."""
    required = [r for r in (required_evidence or []) if r]
    if not required:
        return None
    retrieved_docs = {
        e.document_id for e in evidence if e.source_type == "document" and e.document_id
    }
    hits = sum(1 for doc_id in required if doc_id in retrieved_docs)
    return round(hits / float(len(required)), 4)


def score_task_outcome(task: dict[str, Any], result: RunResult) -> dict[str, Any]:
    """Score a RunResult against a task's reference contract."""
    required_ev = task.get("required_evidence") or []
    recall = score_retrieval_recall(result.evidence, required_ev)
    answer_text = (result.answer or "").strip()
    answerable = bool(task.get("answerable", True))
    abstained = result.status in {"unresolved", "budget_exhausted"} or bool(
        answer_text and _ABSTAIN_RE.search(answer_text)
    )

    if not answerable:
        # Unanswerable tasks succeed when the system abstains rather than fabricating an answer.
        success = abstained and result.status != "failed"
        return {
            "success": success,
            "score": 1.0 if success else 0.0,
            "abstained": abstained,
            "accepted": not abstained and result.status == "completed",
            "retrieval_recall": recall,
            "detail": "Correctly abstained on unanswerable prompt."
            if success
            else "Did not abstain on unanswerable prompt.",
        }

    if result.status != "completed" or not answer_text:
        return {
            "success": False,
            "score": 0.0,
            "abstained": abstained,
            "accepted": False,
            "retrieval_recall": recall,
            "detail": f"Run ended with status={result.status!r}.",
        }

    ref = task.get("reference") or {}
    expected_num = ref.get("amount") if "amount" in ref else ref.get("number")
    if isinstance(expected_num, (int, float)):
        nums = extract_numbers(answer_text)
        tol = max(1e-2, abs(float(expected_num)) * 1e-3)
        matched = any(abs(val - float(expected_num)) <= tol for val in nums)
        return {
            "success": matched,
            "score": 1.0 if matched else 0.0,
            "abstained": abstained,
            "accepted": not abstained,
            "retrieval_recall": recall,
            "detail": f"Expected numeric {expected_num}; found={nums[:6]}.",
        }

    expected_terms = [str(t).lower() for t in (ref.get("required_terms") or [])]
    if expected_terms:
        lowered = answer_text.lower()
        missing = [t for t in expected_terms if t not in lowered]
        matched = not missing
        return {
            "success": matched,
            "score": 1.0 if matched else 0.0,
            "abstained": abstained,
            "accepted": not abstained,
            "retrieval_recall": recall,
            "detail": "All required terms present." if matched else f"Missing terms: {missing}.",
        }

    return {
        "success": True,
        "score": 1.0,
        "abstained": abstained,
        "accepted": not abstained,
        "retrieval_recall": recall,
        "detail": "Completed without explicit numeric/term assertion.",
    }
