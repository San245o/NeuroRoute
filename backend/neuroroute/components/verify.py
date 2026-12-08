"""Answer verification checks (deterministic + optional semantic verifier model)."""

from __future__ import annotations

import json
import re
from typing import Any

from neuroroute.contracts import CheckResult, EvidenceItem
from neuroroute.providers.base import GenerationRequest, GenerationResult, Provider

_CITE_RE = re.compile(r"\[([A-Za-z0-9_.:-]+)\]")
_NUMBER_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")


def _extract_numbers(text: str) -> list[float]:
    values: list[float] = []
    for match in _NUMBER_RE.findall(text):
        try:
            values.append(float(match.replace(",", "")))
        except ValueError:
            continue
    return values


def _lexical_overlap(answer: str, evidence_text: str) -> float:
    ans_words = set(re.findall(r"[a-z0-9]{3,}", answer.lower()))
    ev_words = set(re.findall(r"[a-z0-9]{3,}", evidence_text.lower()))
    if not ans_words or not ev_words:
        return 0.0
    return len(ans_words & ev_words) / float(max(1, min(len(ans_words), 25)))


def run_deterministic_checks(
    *,
    prompt: str,
    answer: str | None,
    evidence: list[EvidenceItem],
    check_citations: bool,
    check_arithmetic: bool,
) -> list[CheckResult]:
    """Run deterministic structural, citation, and arithmetic verification checks."""
    checks: list[CheckResult] = []

    if not answer or not answer.strip():
        checks.append(
            CheckResult(
                name="answer_present",
                outcome="fail",
                detail="Generated answer is empty.",
            )
        )
        return checks

    checks.append(
        CheckResult(
            name="answer_present",
            outcome="pass",
            detail=f"Answer contains {len(answer.strip())} characters.",
        )
    )

    if check_citations:
        doc_evidence = [e for e in evidence if e.source_type in {"document", "web"}]
        if not doc_evidence:
            checks.append(
                CheckResult(
                    name="evidence_available",
                    outcome="fail",
                    detail="Retrieval was required, but no document evidence was gathered.",
                )
            )
        else:
            doc_ev_by_id = {e.evidence_id: e for e in doc_evidence}
            all_ev_by_id = {e.evidence_id: e for e in evidence}
            cited = _CITE_RE.findall(answer)
            valid_cited = [cid for cid in cited if cid in all_ev_by_id]
            valid_doc_cited = [cid for cid in cited if cid in doc_ev_by_id]
            invalid_cited = [cid for cid in cited if cid not in all_ev_by_id]

            if invalid_cited:
                checks.append(
                    CheckResult(
                        name="citation_existence",
                        outcome="fail",
                        detail=f"Answer cites unknown evidence IDs: {invalid_cited}.",
                        evidence_ids=valid_cited,
                    )
                )
            elif not valid_doc_cited:
                checks.append(
                    CheckResult(
                        name="citation_existence",
                        outcome="unknown",
                        detail="Answer did not include explicit bracketed document evidence IDs.",
                        evidence_ids=[e.evidence_id for e in doc_evidence[:3]],
                    )
                )
            else:
                checks.append(
                    CheckResult(
                        name="citation_existence",
                        outcome="pass",
                        detail=f"Verified {len(valid_cited)} cited evidence ID(s).",
                        evidence_ids=valid_cited,
                    )
                )

            # Part 2 of citation check: lexical grounding overlap (semantic verification runs in model check).
            combined_text = " ".join(
                doc_ev_by_id[cid].text for cid in (valid_doc_cited or list(doc_ev_by_id.keys()))
            )
            overlap = _lexical_overlap(answer, combined_text)
            if overlap >= 0.15:
                checks.append(
                    CheckResult(
                        name="evidence_grounding_lexical",
                        outcome="pass",
                        detail=f"Lexical support overlap={overlap:.2f}.",
                        evidence_ids=valid_doc_cited or [e.evidence_id for e in doc_evidence[:2]],
                    )
                )
            else:
                checks.append(
                    CheckResult(
                        name="evidence_grounding_lexical",
                        outcome="unknown",
                        detail=f"Low lexical overlap ({overlap:.2f}) between answer and retrieved evidence.",
                        evidence_ids=[e.evidence_id for e in doc_evidence[:2]],
                    )
                )

    if check_arithmetic:
        calc_items = [e for e in evidence if e.source_type == "calculation"]
        if not calc_items:
            checks.append(
                CheckResult(
                    name="arithmetic_consistency",
                    outcome="unknown",
                    detail="Calculator check requested, but no calculation evidence exists.",
                )
            )
        else:
            ans_nums = _extract_numbers(answer)
            matched_ids: list[str] = []
            mismatched: list[str] = []
            for item in calc_items:
                expected = item.metadata.get("result")
                if not isinstance(expected, (int, float)):
                    continue
                if any(abs(n - float(expected)) <= max(1e-4, abs(float(expected)) * 1e-4) for n in ans_nums):
                    matched_ids.append(item.evidence_id)
                else:
                    mismatched.append(f"{item.evidence_id} expected {expected}")

            if mismatched:
                checks.append(
                    CheckResult(
                        name="arithmetic_consistency",
                        outcome="fail",
                        detail="Answer disagrees with computed arithmetic: " + "; ".join(mismatched),
                        evidence_ids=[e.evidence_id for e in calc_items],
                    )
                )
            elif matched_ids:
                checks.append(
                    CheckResult(
                        name="arithmetic_consistency",
                        outcome="pass",
                        detail="Answer matches computed calculator output.",
                        evidence_ids=matched_ids,
                    )
                )
            else:
                checks.append(
                    CheckResult(
                        name="arithmetic_consistency",
                        outcome="unknown",
                        detail="No numeric calculator result found to compare.",
                    )
                )

    return checks


async def run_model_verification(
    *,
    prompt: str,
    answer: str,
    evidence: list[EvidenceItem],
    provider: Provider,
    max_output_tokens: int,
    timeout_seconds: float,
) -> tuple[CheckResult, GenerationResult]:
    """Run an independent model verification pass checking semantic support and completeness."""
    ev_lines = [f"[{e.evidence_id}] ({e.source_type}): {e.text}" for e in evidence]
    ev_block = "\n".join(ev_lines) if ev_lines else "No external evidence."

    req = GenerationRequest(
        system=(
            "You are an independent verifier. Judge whether the candidate answer is factually "
            "supported by the evidence, free of unsupported claims, and arithmetically consistent. "
            'Return strict JSON: {"verdict": "pass"|"fail"|"unknown", "reason": "...", "supported_ids": ["..."]}.'
        ),
        user=f"Prompt:\n{prompt}\n\nEvidence:\n{ev_block}\n\nCandidate Answer:\n{answer}",
        max_output_tokens=max_output_tokens,
        timeout_seconds=timeout_seconds,
        temperature=0.0,
    )
    gen = await provider.generate(req)

    cleaned = gen.text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.startswith("json"):
            cleaned = cleaned[4:].strip()

    try:
        parsed: dict[str, Any] = json.loads(cleaned)
        verdict = parsed.get("verdict")
        if verdict not in {"pass", "fail", "unknown"}:
            verdict = "unknown"
        reason = str(parsed.get("reason") or "Model verifier completed.")
        ev_ids = [str(x) for x in parsed.get("supported_ids", []) if isinstance(x, str)]
        return (
            CheckResult(
                name="model_verification",
                outcome=verdict,
                detail=reason,
                evidence_ids=ev_ids,
            ),
            gen,
        )
    except Exception:
        return (
            CheckResult(
                name="model_verification",
                outcome="unknown",
                detail=f"Verifier output was not valid JSON: {gen.text[:160]}",
            ),
            gen,
        )
