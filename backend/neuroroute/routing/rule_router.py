"""Explicit deterministic rule-based router baseline."""

from __future__ import annotations

import re

from neuroroute.components.web_search import prompt_needs_web_search
from neuroroute.contracts import AttachmentMetadata, Mode, RouteDecision, RunRequest

_CALC_PATTERN = re.compile(
    r"(\b(calculate|compute|sum|total|ratio|percentage|percent|average|mean|tax|discount|reimbursable|multiply|divide|subtract|add)\b|[\d]+\s*[\+\-\*/]\s*[\d]+)",
    re.IGNORECASE,
)
_ITERATIVE_RETRIEVAL_PATTERN = re.compile(
    r"\b(compare|across|combine|both|policy.*and|multi-step|step by step|reconcile)\b",
    re.IGNORECASE,
)
_STRONG_REASONING_PATTERN = re.compile(
    r"\b(analyze|explain why|prove|contradiction|ambiguous|trade-?off|synthesize|evaluate|complex)\b",
    re.IGNORECASE,
)


class RuleRouter:
    """Explicit heuristic router used as a transparent baseline and safe fallback."""

    policy_id = "rule-baseline-v1"

    def decide(
        self,
        request: RunRequest,
        attachments: list[AttachmentMetadata] | None = None,
        available_capabilities: list[str] | None = None,
    ) -> RouteDecision:
        att_list = attachments or []
        has_images = any(a.modality == "image" for a in att_list)
        has_audio = any(a.modality == "audio" for a in att_list)

        if not request.collection_id:
            retrieval = "none"
        elif _ITERATIVE_RETRIEVAL_PATTERN.search(request.prompt) or request.mode == Mode.CAREFUL:
            retrieval = "iterative"
        else:
            retrieval = "single"

        calculator = bool(_CALC_PATTERN.search(request.prompt))
        web_available = available_capabilities is None or "web_search" in available_capabilities
        if request.web_search is True:
            web_search = True
        elif request.web_search is False:
            web_search = False
        else:
            web_search = web_available and prompt_needs_web_search(request.prompt)

        if request.mode == Mode.FAST:
            model_role = "fast"
            verification = "checks"
        elif request.mode == Mode.CAREFUL:
            model_role = "strong"
            verification = "checks_and_model"
        else:
            needs_strong = (
                bool(_STRONG_REASONING_PATTERN.search(request.prompt))
                or len(request.prompt) > 600
                or retrieval == "iterative"
            )
            model_role = "strong" if needs_strong else "fast"
            verification = "checks_and_model" if needs_strong else "checks"

        reasons = [
            f"mode={request.mode.value}",
            f"model_role={model_role}",
            f"retrieval={retrieval}",
            f"calculator={calculator}",
        ]
        if web_search:
            reasons.append("web_search=True")
        if has_images:
            reasons.append("image_attachment_present")
        if has_audio:
            reasons.append("audio_attachment_present")

        return RouteDecision(
            model_role=model_role,
            retrieval=retrieval,
            calculator=calculator,
            web_search=web_search,
            image_processing=has_images,
            audio_processing=has_audio,
            verification=verification,
            needs_review=False,
            routing_details={"router": "rule_baseline", "policy_id": self.policy_id},
            explanation="Rule router selected " + ", ".join(reasons) + ".",
        )
