"""Typed execution planner and bounded plan-extension logic."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from neuroroute.contracts import AttachmentMetadata, ExecutionPlan, PlanNode, RouteDecision, RunRequest
from neuroroute.planning.registry import ComponentRegistry, default_registry
from neuroroute.planning.validation import validate_plan

EscalationActionType = Literal[
    "refine_retrieval",
    "recompute_calculation",
    "escalate_strong_model",
    "repair_format",
    "model_verify",
]


@dataclass(frozen=True)
class EscalationAction:
    action_type: EscalationActionType
    reason: str
    parameters: dict[str, Any]


class Planner:
    """Builds and extends validated DAG plans from routing decisions and check outcomes."""

    def __init__(self, registry: ComponentRegistry | None = None) -> None:
        self.registry = registry or default_registry()

    @staticmethod
    def _available_inputs(request: RunRequest, attachments: list[AttachmentMetadata]) -> set[str]:
        inputs = {"prompt"}
        if request.collection_id:
            inputs.add("collection_id")
        if any(a.modality == "image" for a in attachments):
            inputs.add("image_attachments")
        if any(a.modality == "audio" for a in attachments):
            inputs.add("audio_attachments")
        return inputs

    def initial_plan(
        self,
        request: RunRequest,
        decision: RouteDecision,
        attachments: list[AttachmentMetadata] | None = None,
    ) -> ExecutionPlan:
        att_list = attachments or []
        nodes: list[PlanNode] = []
        evidence_deps: list[str] = []

        has_images = any(a.modality == "image" for a in att_list)
        has_audio = any(a.modality == "audio" for a in att_list)

        if decision.image_processing and has_images:
            nodes.append(
                PlanNode(
                    id="image_extract",
                    component="extract_image",
                    depends_on=[],
                    parameters={"attachment_ids": [a.id for a in att_list if a.modality == "image"]},
                )
            )
            evidence_deps.append("image_extract")

        if decision.audio_processing and has_audio:
            nodes.append(
                PlanNode(
                    id="audio_transcribe",
                    component="transcribe",
                    depends_on=[],
                    parameters={"attachment_ids": [a.id for a in att_list if a.modality == "audio"]},
                )
            )
            evidence_deps.append("audio_transcribe")

        if decision.retrieval != "none" and request.collection_id:
            top_k = 4 if decision.retrieval == "single" else 6
            nodes.append(
                PlanNode(
                    id="evidence",
                    component="retrieve",
                    depends_on=[],
                    parameters={
                        "collection_id": request.collection_id,
                        "query": request.prompt,
                        "top_k": top_k,
                        "mode": decision.retrieval,
                    },
                )
            )
            evidence_deps.append("evidence")

        if decision.web_search:
            nodes.append(
                PlanNode(
                    id="web",
                    component="web_search",
                    depends_on=[],
                    parameters={
                        "query": request.prompt,
                        "max_results": 5,
                    },
                )
            )
            evidence_deps.append("web")

        if decision.calculator:
            nodes.append(
                PlanNode(
                    id="calc",
                    component="calculate",
                    depends_on=list(evidence_deps),
                    parameters={"prompt": request.prompt},
                )
            )
            evidence_deps.append("calc")

        nodes.append(
            PlanNode(
                id="answer",
                component="generate",
                depends_on=list(evidence_deps),
                parameters={"role": decision.model_role},
            )
        )

        nodes.append(
            PlanNode(
                id="check",
                component="verify",
                depends_on=["answer", *evidence_deps],
                parameters={
                    "mode": decision.verification,
                    "check_citations": (decision.retrieval != "none" and bool(request.collection_id))
                    or decision.web_search,
                    "check_arithmetic": decision.calculator,
                },
            )
        )

        plan = ExecutionPlan(version=1, nodes=nodes)
        validate_plan(
            plan,
            self.registry,
            available_inputs=self._available_inputs(request, att_list),
            attachments=att_list,
            require_verify=True,
        )
        return plan

    def extend(
        self,
        plan: ExecutionPlan,
        request: RunRequest,
        action: EscalationAction,
        attachments: list[AttachmentMetadata] | None = None,
    ) -> ExecutionPlan:
        att_list = attachments or []
        next_version = plan.version + 1
        suffix = f"r{next_version}"
        existing_ids = {n.id for n in plan.nodes}

        def _unique(base: str) -> str:
            candidate = f"{base}_{suffix}"
            idx = 2
            while candidate in existing_ids:
                candidate = f"{base}_{suffix}_{idx}"
                idx += 1
            existing_ids.add(candidate)
            return candidate

        new_nodes = list(plan.nodes)
        latest_answer = next(
            (n.id for n in reversed(plan.nodes) if n.component == "generate"),
            None,
        )
        latest_evidence = [
            n.id
            for n in plan.nodes
            if n.component in {"retrieve", "web_search", "calculate", "extract_image", "transcribe"}
        ]

        has_citation_sources = bool(request.collection_id) or any(
            n.component == "web_search" for n in new_nodes
        )

        if action.action_type == "refine_retrieval":
            if not request.collection_id:
                raise ValueError("Cannot refine retrieval without collection_id.")
            ev_id = _unique("evidence")
            ans_id = _unique("answer")
            chk_id = _unique("check")
            new_nodes.extend(
                [
                    PlanNode(
                        id=ev_id,
                        component="retrieve",
                        depends_on=[],
                        parameters={
                            "collection_id": request.collection_id,
                            "query": action.parameters.get("query", request.prompt),
                            "top_k": int(action.parameters.get("top_k", 6)),
                            "mode": "iterative",
                        },
                    ),
                    PlanNode(
                        id=ans_id,
                        component="generate",
                        depends_on=[*latest_evidence, ev_id],
                        parameters={"role": action.parameters.get("role", "strong")},
                    ),
                    PlanNode(
                        id=chk_id,
                        component="verify",
                        depends_on=[ans_id, *latest_evidence, ev_id],
                        parameters={
                            "mode": "checks_and_model",
                            "check_citations": True,
                            "check_arithmetic": any(n.component == "calculate" for n in new_nodes),
                        },
                    ),
                ]
            )
        elif action.action_type == "recompute_calculation":
            calc_id = _unique("calc")
            ans_id = _unique("answer")
            chk_id = _unique("check")
            new_nodes.extend(
                [
                    PlanNode(
                        id=calc_id,
                        component="calculate",
                        depends_on=list(latest_evidence),
                        parameters={
                            "prompt": request.prompt,
                            "expression": action.parameters.get("expression"),
                        },
                    ),
                    PlanNode(
                        id=ans_id,
                        component="generate",
                        depends_on=[*latest_evidence, calc_id],
                        parameters={"role": action.parameters.get("role", "fast")},
                    ),
                    PlanNode(
                        id=chk_id,
                        component="verify",
                        depends_on=[ans_id, *latest_evidence, calc_id],
                        parameters={
                            "mode": "checks",
                            "check_citations": has_citation_sources,
                            "check_arithmetic": True,
                        },
                    ),
                ]
            )
        elif action.action_type == "escalate_strong_model":
            ans_id = _unique("answer")
            chk_id = _unique("check")
            new_nodes.extend(
                [
                    PlanNode(
                        id=ans_id,
                        component="generate",
                        depends_on=list(latest_evidence),
                        parameters={"role": "strong"},
                    ),
                    PlanNode(
                        id=chk_id,
                        component="verify",
                        depends_on=[ans_id, *latest_evidence],
                        parameters={
                            "mode": "checks_and_model",
                            "check_citations": has_citation_sources,
                            "check_arithmetic": any(n.component == "calculate" for n in new_nodes),
                        },
                    ),
                ]
            )
        elif action.action_type == "repair_format":
            ans_id = _unique("answer")
            chk_id = _unique("check")
            deps = [*latest_evidence]
            if latest_answer:
                deps.append(latest_answer)
            new_nodes.extend(
                [
                    PlanNode(
                        id=ans_id,
                        component="generate",
                        depends_on=deps,
                        parameters={
                            "role": action.parameters.get("role", "fast"),
                            "repair_format": True,
                        },
                    ),
                    PlanNode(
                        id=chk_id,
                        component="verify",
                        depends_on=[ans_id, *latest_evidence],
                        parameters={
                            "mode": "checks",
                            "check_citations": has_citation_sources,
                            "check_arithmetic": any(n.component == "calculate" for n in new_nodes),
                        },
                    ),
                ]
            )
        elif action.action_type == "model_verify":
            if not latest_answer:
                raise ValueError("Cannot add model verification without an answer node.")
            chk_id = _unique("check")
            new_nodes.append(
                PlanNode(
                    id=chk_id,
                    component="verify",
                    depends_on=[latest_answer, *latest_evidence],
                    parameters={
                        "mode": "checks_and_model",
                        "check_citations": has_citation_sources,
                        "check_arithmetic": any(n.component == "calculate" for n in new_nodes),
                    },
                )
            )
        else:
            raise ValueError(f"Unsupported escalation action: {action.action_type}")

        extended = ExecutionPlan(
            version=next_version,
            nodes=new_nodes,
            revision_reason=action.reason,
        )
        validate_plan(
            extended,
            self.registry,
            available_inputs=self._available_inputs(request, att_list),
            attachments=att_list,
            require_verify=True,
        )
        return extended
