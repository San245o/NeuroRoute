"""Asynchronous state-machine executor with atomic budgets, verification, and bounded escalation."""

from __future__ import annotations

import asyncio
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from neuroroute.components.calculate import (
    CalculationError,
    evaluate_expression,
    extract_expression_with_model,
)
from neuroroute.components.extract_image import extract_image_evidence
from neuroroute.components.generate import generate_answer
from neuroroute.components.retrieve import KnowledgeStore
from neuroroute.components.transcribe import transcribe_audio_evidence
from neuroroute.components.verify import run_deterministic_checks, run_model_verification
from neuroroute.components.web_search import search_web_tavily
from neuroroute.contracts import (
    AttachmentMetadata,
    CheckResult,
    EvidenceItem,
    ExecutionPlan,
    NodeExecutionRecord,
    PlanNode,
    RouteDecision,
    RunRequest,
    RunResult,
    RunStatusLiteral,
    Usage,
)
from neuroroute.execution.budget import BudgetExhaustedError, BudgetTracker
from neuroroute.execution.events import RunEventBus
from neuroroute.planning.planner import EscalationAction, Planner
from neuroroute.planning.registry import ComponentRegistry, default_registry
from neuroroute.planning.validation import validate_plan
from neuroroute.providers.base import Provider, ProviderError
from neuroroute.routing.laya_router import LayaRouter
from neuroroute.routing.rule_router import RuleRouter
from neuroroute.storage.database import Database

_EXPR_CANDIDATE_RE = re.compile(
    r"((?:\(*\s*\d+(?:\.\d+)?\s*\)*)(?:\s*[\+\-\*/%]\s*\(*\s*\d+(?:\.\d+)?\s*\)*)+)"
)


@dataclass
class Assessment:
    acceptable: bool
    failed_checks: list[CheckResult] = field(default_factory=list)
    unknown_checks: list[CheckResult] = field(default_factory=list)


@dataclass
class RunState:
    run_id: str
    request: RunRequest
    policy_version: str
    budget: BudgetTracker
    attachments: list[tuple[AttachmentMetadata, bytes]] = field(default_factory=list)
    decision: RouteDecision | None = None
    plans: list[ExecutionPlan] = field(default_factory=list)
    node_records: dict[str, NodeExecutionRecord] = field(default_factory=dict)
    evidence: list[EvidenceItem] = field(default_factory=list)
    checks: list[CheckResult] = field(default_factory=list)
    latest_answer: str | None = None
    latest_answer_role: str | None = None
    escalation_count: int = 0
    tried_actions: set[str] = field(default_factory=set)
    provider_failures: list[dict[str, Any]] = field(default_factory=list)
    cancelled: bool = False
    error: str | None = None


class ProviderPool:
    """Resolves providers by role and supports compatibility-checked availability fallback."""

    def __init__(
        self,
        *,
        fast: Provider | None = None,
        strong: Provider | None = None,
        verifier: Provider | None = None,
        strong_fallback: Provider | None = None,
    ) -> None:
        self.fast = fast
        self.strong = strong
        self.verifier = verifier
        self.strong_fallback = strong_fallback

    def for_role(self, role: str) -> Provider | None:
        if role == "fast":
            return self.fast or self.strong or self.strong_fallback
        if role == "strong":
            return self.strong or self.strong_fallback or self.fast
        if role == "verifier":
            return self.verifier or self.strong or self.strong_fallback or self.fast
        return self.fast

    def fallback_for(
        self,
        failed_provider_name: str,
        *,
        required_modalities: set[str] | None = None,
    ) -> Provider | None:
        needed = required_modalities or {"text"}
        for candidate in (self.strong_fallback, self.strong, self.verifier, self.fast):
            if candidate is None or candidate.name == failed_provider_name:
                continue
            if needed.issubset(candidate.supported_modalities):
                return candidate
        return None

    def available_capabilities(self) -> list[str]:
        caps = ["retrieve", "calculator"]
        if self.fast is not None:
            caps.append("fast")
        if self.strong is not None:
            caps.append("strong")
        if self.verifier is not None:
            caps.append("verifier")
        return caps


def assess_checks(checks: list[CheckResult]) -> Assessment:
    failed = [c for c in checks if c.outcome == "fail"]
    unknown = [c for c in checks if c.outcome == "unknown"]
    acceptable = bool(checks) and not failed and not any(
        c.name in {"answer_present", "evidence_available", "model_verification"} and c.outcome != "pass"
        for c in checks
    )
    return Assessment(acceptable=acceptable, failed_checks=failed, unknown_checks=unknown)


def choose_escalation(state: RunState, assessment: Assessment) -> EscalationAction | None:
    """Select a targeted recovery action based on observed check failures."""
    if state.escalation_count >= 2:
        return None

    failed_names = {c.name for c in assessment.failed_checks}
    unknown_names = {c.name for c in assessment.unknown_checks}

    if "arithmetic_consistency" in failed_names and "recompute_calculation" not in state.tried_actions:
        return EscalationAction(
            action_type="recompute_calculation",
            reason="Arithmetic consistency check failed; recomputing expression and regenerating answer.",
            parameters={"role": state.latest_answer_role or "fast"},
        )

    if (
        ({"evidence_available", "citation_existence"} & failed_names)
        and state.request.collection_id
        and "refine_retrieval" not in state.tried_actions
    ):
        return EscalationAction(
            action_type="refine_retrieval",
            reason="Missing or invalid evidence citations; refining document retrieval.",
            parameters={"query": state.request.prompt, "top_k": 6, "role": "strong"},
        )

    if "answer_present" in failed_names and "repair_format" not in state.tried_actions:
        return EscalationAction(
            action_type="repair_format",
            reason="Generated answer was empty or malformed; attempting one bounded repair.",
            parameters={"role": state.latest_answer_role or "fast"},
        )

    if (
        "citation_existence" in (failed_names | unknown_names)
        and "evidence_grounding_lexical" not in (failed_names | unknown_names)
        and "model_verification" not in failed_names
        and "repair_format" not in state.tried_actions
    ):
        return EscalationAction(
            action_type="repair_format",
            reason="Citation IDs need repair; retrying with current model role.",
            parameters={"role": state.latest_answer_role or "fast"},
        )

    if (
        (
            ("model_verification" in failed_names)
            or ({"evidence_grounding_lexical", "citation_existence"} & (failed_names | unknown_names))
        )
        and state.latest_answer_role != "strong"
        and "escalate_strong_model" not in state.tried_actions
    ):
        return EscalationAction(
            action_type="escalate_strong_model",
            reason="Escalating to strong model role with available evidence.",
            parameters={"role": "strong"},
        )

    if (
        ({"citation_existence", "evidence_grounding_lexical"} & unknown_names)
        and "model_verify" not in state.tried_actions
    ):
        return EscalationAction(
            action_type="model_verify",
            reason="Deterministic citation/grounding was inconclusive; running independent model verifier.",
            parameters={},
        )

    return None


class RunExecutor:
    """Executes NeuroRoute runs asynchronously and persists every state transition."""

    def __init__(
        self,
        *,
        db: Database,
        event_bus: RunEventBus,
        knowledge_store: KnowledgeStore,
        providers: ProviderPool,
        laya_router: LayaRouter | None = None,
        rule_router: RuleRouter | None = None,
        planner: Planner | None = None,
        registry: ComponentRegistry | None = None,
        tavily_api_key: str = "",
    ) -> None:
        self.db = db
        self.event_bus = event_bus
        self.knowledge_store = knowledge_store
        self.providers = providers
        self.laya_router = laya_router
        self.rule_router = rule_router or RuleRouter()
        self.registry = registry or default_registry()
        self.planner = planner or Planner(self.registry)
        self.tavily_api_key = tavily_api_key.strip()
        self._cancel_flags: dict[str, asyncio.Event] = {}

    def request_cancel(self, run_id: str) -> None:
        flag = self._cancel_flags.get(run_id)
        if flag is not None:
            flag.set()

    def _is_cancelled(self, run_id: str) -> bool:
        flag = self._cancel_flags.get(run_id)
        return flag.is_set() if flag is not None else False

    def _load_attachments(self, attachment_ids: list[str]) -> list[tuple[AttachmentMetadata, bytes]]:
        loaded: list[tuple[AttachmentMetadata, bytes]] = []
        for att_id in attachment_ids:
            found = self.db.get_attachment(att_id)
            if found is None:
                raise FileNotFoundError(f"Attachment '{att_id}' not found.")
            meta, storage_path = found
            raw = storage_path.read_bytes()
            loaded.append((meta, raw))
        return loaded

    async def _route(self, state: RunState) -> RouteDecision:
        att_metas = [m for m, _ in state.attachments]
        requested_policy = state.request.policy_id or state.policy_version
        capabilities = self.providers.available_capabilities()
        if self.tavily_api_key:
            capabilities.append("web_search")

        if self.laya_router is not None and not requested_policy.startswith("rule-"):
            try:
                return await self.laya_router.decide(
                    state.request,
                    att_metas,
                    available_capabilities=capabilities,
                    policy_id=requested_policy,
                )
            except Exception as exc:
                decision = self.rule_router.decide(
                    state.request,
                    att_metas,
                    available_capabilities=capabilities,
                )
                decision.needs_review = True
                decision.routing_details["laya_fallback_error"] = str(exc)
                decision.explanation = (
                    f"Laya unavailable ({exc}); fell back to {decision.explanation}"
                )
                return decision

        return self.rule_router.decide(
            state.request,
            att_metas,
            available_capabilities=capabilities,
        )

    async def _invoke_with_fallback(
        self,
        *,
        state: RunState,
        role: str,
        required_modalities: set[str],
        initial_max_tokens: int,
        invoke_fn: Any,
        primary_reservation: Any = None,
        allow_fallback: bool = True,
    ) -> Any:
        provider = self.providers.for_role(role)
        if provider is None:
            raise ProviderError(
                "unavailable",
                f"No provider configured for role '{role}'.",
                provider="none",
            )
        try:
            res_out = await invoke_fn(provider, initial_max_tokens)
            return res_out, None, False
        except ProviderError as exc:
            state.provider_failures.append(
                {
                    "provider": exc.provider,
                    "model": exc.model,
                    "kind": exc.kind,
                    "retry_after_seconds": exc.retry_after_seconds,
                    "message": str(exc),
                }
            )
            if (
                exc.kind == "rate_limited"
                and state.budget.can_continue()
                and state.budget.remaining_seconds() > ((exc.retry_after_seconds or 4.0) + 2.0)
            ):
                wait_s = min(12.0, max(1.0, exc.retry_after_seconds or 4.0))
                if primary_reservation is not None:
                    await state.budget.record_failed_attempt(primary_reservation, output_tokens_spent=0)
                    primary_consumed = True
                else:
                    primary_consumed = False
                rem = state.budget.remaining_output_tokens()
                retry_tok = min(initial_max_tokens, rem) if rem >= 64 else 0
                retry_res = None
                if retry_tok >= 64:
                    try:
                        retry_res = await state.budget.reserve(model_calls=1, output_tokens=retry_tok)
                    except BudgetExhaustedError:
                        retry_res = None
                if retry_res is not None:
                    await asyncio.sleep(wait_s)
                    try:
                        retried = await invoke_fn(provider, retry_tok)
                        return retried, retry_res, primary_consumed
                    except ProviderError as retry_exc:
                        await state.budget.record_failed_attempt(retry_res, output_tokens_spent=0)
                        state.provider_failures.append(
                            {
                                "provider": retry_exc.provider,
                                "model": retry_exc.model,
                                "kind": retry_exc.kind,
                                "message": f"Retry failed: {retry_exc}",
                            }
                        )
                        exc = retry_exc
                    except Exception:
                        await state.budget.release(retry_res)
                        raise
            else:
                primary_consumed = False

            recoverable = {"timeout", "rate_limited", "quota_exhausted", "unavailable", "malformed_output"}
            if not allow_fallback or exc.kind not in recoverable:
                raise

            if primary_reservation is not None and not primary_consumed:
                spent_primary = initial_max_tokens if exc.kind == "malformed_output" else 0
                await state.budget.record_failed_attempt(primary_reservation, output_tokens_spent=spent_primary)
                primary_consumed = True

            candidates: list[Provider] = []
            alt = self.providers.fallback_for(provider.name, required_modalities=required_modalities)
            if alt is not None:
                candidates.append(alt)
            if (
                self.providers.fast is not None
                and self.providers.fast is not provider
                and self.providers.fast not in candidates
                and required_modalities.issubset(self.providers.fast.supported_modalities)
            ):
                candidates.append(self.providers.fast)

            last_exc: ProviderError = exc
            for cand in candidates:
                if not state.budget.can_continue():
                    break
                rem = state.budget.remaining_output_tokens()
                if rem < 64:
                    break
                fb_tok = min(1200 if cand is not self.providers.fast else 600, rem)
                res = await state.budget.reserve(model_calls=1, output_tokens=fb_tok)
                try:
                    result = await invoke_fn(cand, fb_tok)
                    return result, res, primary_consumed
                except ProviderError as fb_exc:
                    spent = fb_tok if fb_exc.kind == "malformed_output" else 0
                    await state.budget.record_failed_attempt(res, output_tokens_spent=spent)
                    state.provider_failures.append(
                        {
                            "provider": fb_exc.provider,
                            "model": fb_exc.model,
                            "kind": fb_exc.kind,
                            "message": f"Fallback failed: {fb_exc}",
                        }
                    )
                    last_exc = fb_exc
                    if fb_exc.kind not in recoverable:
                        raise
                except Exception:
                    await state.budget.release(res)
                    raise
            raise last_exc

    async def _run_node(self, node: PlanNode, state: RunState) -> NodeExecutionRecord:
        started_at = datetime.now(timezone.utc)
        t0 = time.perf_counter()
        await self.event_bus.emit(
            state.run_id,
            "node.started",
            node_id=node.id,
            data={"component": node.component, "parameters": node.parameters},
        )

        spec = self.registry.get(node.component)
        reservation = None
        invoked_model = False
        used_provider: str | None = None
        used_model: str | None = None
        node_usage = Usage(elapsed_ms=0.0)
        summary: dict[str, Any] = {}

        try:
            if state.cancelled or self._is_cancelled(state.run_id):
                state.cancelled = True
                raise asyncio.CancelledError("Run cancelled before node execution.")

            if spec and spec.invokes_model:
                target_tokens = spec.estimated_output_tokens or 700
                if node.component == "generate":
                    if node.parameters.get("role") == "strong":
                        target_tokens = max(
                            1200,
                            min(2400, state.budget.spec.max_output_tokens_total - 600),
                        )
                    else:
                        target_tokens = max(
                            700,
                            min(1600, state.budget.spec.max_output_tokens_total - 1000),
                        )
                rem_tokens = state.budget.remaining_output_tokens()
                est_tokens = min(target_tokens, max(64, rem_tokens))
                reservation = await state.budget.reserve(
                    model_calls=spec.estimated_model_calls or 1,
                    output_tokens=est_tokens,
                )
                invoked_model = True

            if node.component == "retrieve":
                collection_id = str(node.parameters.get("collection_id") or state.request.collection_id)
                query = str(node.parameters.get("query") or state.request.prompt)
                top_k = int(node.parameters.get("top_k", 4))
                index = self.knowledge_store.load_collection(collection_id)
                found = index.search(query, top_k=top_k)
                existing_ids = {e.evidence_id for e in state.evidence}
                for item in found:
                    if item.evidence_id not in existing_ids:
                        state.evidence.append(item)
                        existing_ids.add(item.evidence_id)
                summary = {
                    "collection_id": collection_id,
                    "evidence_count": len(found),
                    "evidence_ids": [item.evidence_id for item in found],
                }
                node_usage = Usage(elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2))

            elif node.component == "web_search":
                query = str(node.parameters.get("query") or state.request.prompt)
                max_results = int(node.parameters.get("max_results", 5))
                found = await search_web_tavily(
                    query=query,
                    api_key=self.tavily_api_key,
                    max_results=max_results,
                    timeout_seconds=min(15.0, max(2.0, state.budget.remaining_seconds())),
                )
                existing_ids = {e.evidence_id for e in state.evidence}
                for item in found:
                    if item.evidence_id not in existing_ids:
                        state.evidence.append(item)
                        existing_ids.add(item.evidence_id)
                used_provider = "tavily"
                used_model = "tavily-search"
                summary = {
                    "query": query,
                    "result_count": len(found),
                    "evidence_ids": [item.evidence_id for item in found],
                }
                node_usage = Usage(elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2))

            elif node.component == "calculate":
                explicit_expr = node.parameters.get("expression")
                expr = explicit_expr
                if not expr:
                    m = _EXPR_CANDIDATE_RE.search(state.request.prompt)
                    if m:
                        expr = m.group(1)

                calc_out = None
                if expr:
                    try:
                        calc_out = evaluate_expression(str(expr))
                    except CalculationError:
                        if explicit_expr is not None:
                            raise
                        calc_out = None

                # If no literal expression was extracted from the prompt, try model formula extraction
                # when a fast/strong provider is available and budget permits.
                if calc_out is None and explicit_expr is None:
                    extractor = self.providers.for_role("fast")
                    if extractor is not None and state.budget.can_continue():
                        c_res = None
                        try:
                            rem_tokens = max(
                                64,
                                state.budget.spec.max_output_tokens_total - state.budget.output_tokens_used,
                            )
                            c_tok = min(256, rem_tokens)
                            c_res = await state.budget.reserve(model_calls=1, output_tokens=c_tok)
                            extracted_expr, c_gen = await extract_expression_with_model(
                                prompt=state.request.prompt,
                                evidence=state.evidence,
                                provider=extractor,
                                max_output_tokens=c_tok,
                                timeout_seconds=max(1.0, state.budget.remaining_seconds()),
                            )
                            used_provider = c_gen.provider
                            used_model = c_gen.model
                            node_usage = Usage(
                                input_tokens=c_gen.input_tokens,
                                output_tokens=c_gen.output_tokens,
                                elapsed_ms=c_gen.elapsed_ms,
                                estimated_usd=c_gen.estimated_usd,
                                pricing_version=c_gen.pricing_version,
                            )
                            await state.budget.reconcile(c_res, node_usage, invoked_model=True)
                            c_res = None
                            if extracted_expr:
                                expr = extracted_expr
                                calc_out = evaluate_expression(extracted_expr)
                        except (BudgetExhaustedError, ProviderError, CalculationError):
                            if c_res is not None:
                                await state.budget.release(c_res)
                            calc_out = None

                if calc_out is not None:
                    ev_id = f"calc:{node.id}"
                    state.evidence.append(
                        EvidenceItem(
                            evidence_id=ev_id,
                            source_type="calculation",
                            text=f"{calc_out.normalized_expression} = {calc_out.result}",
                            metadata={
                                "expression": calc_out.expression,
                                "normalized_expression": calc_out.normalized_expression,
                                "result": calc_out.result,
                            },
                        )
                    )
                    summary = {
                        "expression": calc_out.normalized_expression,
                        "result": calc_out.result,
                        "evidence_id": ev_id,
                    }
                else:
                    summary = {"skipped": True, "reason": "No valid arithmetic expression extracted."}
                if node_usage.elapsed_ms == 0.0:
                    node_usage = Usage(elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2))

            elif node.component == "extract_image":
                img_atts = [(m, b) for m, b in state.attachments if m.modality == "image"]
                provider = self.providers.for_role("strong") or self.providers.for_role("fast")
                if provider is None:
                    raise ProviderError("unavailable", "No image-capable provider configured.", provider="none")
                items, gens = await extract_image_evidence(
                    prompt=state.request.prompt,
                    attachments=img_atts,
                    provider=provider,
                    max_output_tokens=min(400, state.budget.spec.max_output_tokens_total),
                    timeout_seconds=max(1.0, state.budget.remaining_seconds()),
                )
                state.evidence.extend(items)
                if gens:
                    used_provider = gens[0].provider
                    used_model = gens[0].model
                    node_usage = Usage(
                        input_tokens=sum(g.input_tokens or 0 for g in gens)
                        if all(g.input_tokens is not None for g in gens)
                        else None,
                        output_tokens=sum(g.output_tokens or 0 for g in gens)
                        if all(g.output_tokens is not None for g in gens)
                        else None,
                        elapsed_ms=round(sum(g.elapsed_ms for g in gens), 2),
                        estimated_usd=sum(g.estimated_usd or 0.0 for g in gens)
                        if all(g.estimated_usd is not None for g in gens)
                        else None,
                        pricing_version=gens[0].pricing_version,
                    )
                summary = {"extracted_count": len(items), "evidence_ids": [i.evidence_id for i in items]}

            elif node.component == "transcribe":
                aud_atts = [(m, b) for m, b in state.attachments if m.modality == "audio"]
                provider = self.providers.for_role("strong") or self.providers.for_role("fast")
                if provider is None:
                    raise ProviderError("unavailable", "No audio-capable provider configured.", provider="none")
                items, gens = await transcribe_audio_evidence(
                    prompt=state.request.prompt,
                    attachments=aud_atts,
                    provider=provider,
                    max_output_tokens=min(400, state.budget.spec.max_output_tokens_total),
                    timeout_seconds=max(1.0, state.budget.remaining_seconds()),
                )
                state.evidence.extend(items)
                if gens:
                    used_provider = gens[0].provider
                    used_model = gens[0].model
                    node_usage = Usage(
                        input_tokens=gens[0].input_tokens,
                        output_tokens=gens[0].output_tokens,
                        elapsed_ms=gens[0].elapsed_ms,
                        estimated_usd=gens[0].estimated_usd,
                        pricing_version=gens[0].pricing_version,
                    )
                summary = {"transcribed_count": len(items), "evidence_ids": [i.evidence_id for i in items]}

            elif node.component == "generate":
                role = str(node.parameters.get("role") or "fast")
                repair = bool(node.parameters.get("repair_format", False))
                max_tok = min(
                    reservation.output_tokens if reservation else 700,
                    state.budget.spec.max_output_tokens_total,
                )
                timeout_s = max(1.0, state.budget.remaining_seconds())
                gen, extra_res, primary_consumed = await self._invoke_with_fallback(
                    state=state,
                    role=role,
                    required_modalities={"text"},
                    initial_max_tokens=max_tok,
                    primary_reservation=reservation,
                    invoke_fn=lambda p, tok: generate_answer(
                        prompt=state.request.prompt,
                        evidence=state.evidence,
                        provider=p,
                        max_output_tokens=tok,
                        timeout_seconds=timeout_s,
                        repair_format=repair,
                        prior_answer=state.latest_answer if repair else None,
                    ),
                )
                if primary_consumed:
                    reservation = None
                if extra_res is not None:
                    await state.budget.reconcile(
                        extra_res,
                        Usage(
                            input_tokens=gen.input_tokens,
                            output_tokens=gen.output_tokens,
                            elapsed_ms=gen.elapsed_ms,
                            estimated_usd=gen.estimated_usd,
                            pricing_version=gen.pricing_version,
                        ),
                        invoked_model=True,
                    )
                    # Prevent double-accounting in outer node reconcile when primary was already charged.
                    reconciled_by_fallback = True
                else:
                    reconciled_by_fallback = False

                state.latest_answer = gen.text
                state.latest_answer_role = role
                used_provider = gen.provider
                used_model = gen.model
                node_usage = Usage(
                    input_tokens=gen.input_tokens,
                    output_tokens=gen.output_tokens,
                    elapsed_ms=gen.elapsed_ms,
                    estimated_usd=gen.estimated_usd,
                    pricing_version=gen.pricing_version,
                )
                summary = {
                    "role": role,
                    "provider": gen.provider,
                    "model": gen.model,
                    "answer_chars": len(gen.text),
                    "finish_reason": gen.finish_reason,
                }

            elif node.component == "verify":
                mode = str(node.parameters.get("mode") or "checks")
                checks = run_deterministic_checks(
                    prompt=state.request.prompt,
                    answer=state.latest_answer,
                    evidence=state.evidence,
                    check_citations=bool(node.parameters.get("check_citations", False)),
                    check_arithmetic=bool(node.parameters.get("check_arithmetic", False)),
                )
                if mode == "checks_and_model" and state.latest_answer:
                    verifier = self.providers.for_role("verifier")
                    if verifier is not None and state.budget.can_continue():
                        v_res = None
                        try:
                            remaining_out = max(64, state.budget.remaining_output_tokens())
                            verifier_max_tokens = min(1024, remaining_out)
                            v_res = await state.budget.reserve(
                                model_calls=1,
                                output_tokens=verifier_max_tokens,
                            )
                            m_check, m_gen = await run_model_verification(
                                prompt=state.request.prompt,
                                answer=state.latest_answer,
                                evidence=state.evidence,
                                provider=verifier,
                                max_output_tokens=verifier_max_tokens,
                                timeout_seconds=max(1.0, state.budget.remaining_seconds()),
                            )
                            checks.append(m_check)
                            used_provider = m_gen.provider
                            used_model = m_gen.model
                            node_usage = Usage(
                                input_tokens=m_gen.input_tokens,
                                output_tokens=m_gen.output_tokens,
                                elapsed_ms=m_gen.elapsed_ms,
                                estimated_usd=m_gen.estimated_usd,
                                pricing_version=m_gen.pricing_version,
                            )
                            await state.budget.reconcile(v_res, node_usage, invoked_model=True)
                        except BudgetExhaustedError:
                            if v_res is not None:
                                await state.budget.release(v_res)
                            checks.append(
                                CheckResult(
                                    name="model_verification",
                                    outcome="unknown",
                                    detail="Skipped model verification because request budget was reached.",
                                )
                            )
                        except ProviderError as exc:
                            if v_res is not None:
                                await state.budget.release(v_res)
                            checks.append(
                                CheckResult(
                                    name="model_verification",
                                    outcome="unknown",
                                    detail=f"Verifier provider error ({exc.kind}): {exc}",
                                )
                            )

                state.checks = checks
                if node_usage.elapsed_ms == 0.0:
                    node_usage = Usage(elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2))
                summary = {
                    "checks": [c.model_dump() for c in checks],
                }
                await self.event_bus.emit(
                    state.run_id,
                    "check.completed",
                    node_id=node.id,
                    data={"checks": [c.model_dump() for c in checks]},
                )

            else:
                raise ValueError(f"Unsupported component: {node.component}")

            if reservation is not None:
                await state.budget.reconcile(reservation, node_usage, invoked_model=invoked_model)
                reservation = None

            finished_at = datetime.now(timezone.utc)
            record = NodeExecutionRecord(
                node_id=node.id,
                component=node.component,
                status="completed",
                started_at=started_at,
                finished_at=finished_at,
                usage=node_usage,
                provider=used_provider,
                model=used_model,
                output_summary=summary,
            )
            state.node_records[node.id] = record
            await self.event_bus.emit(
                state.run_id,
                "node.completed",
                node_id=node.id,
                data={"elapsed_ms": node_usage.elapsed_ms, **summary},
            )
            await self.event_bus.emit(
                state.run_id,
                "budget.updated",
                data=state.budget.snapshot().model_dump(mode="json"),
            )
            return record

        except Exception as exc:
            if reservation is not None:
                await state.budget.release(reservation)
            finished_at = datetime.now(timezone.utc)
            elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
            record = NodeExecutionRecord(
                node_id=node.id,
                component=node.component,
                status="failed",
                started_at=started_at,
                finished_at=finished_at,
                usage=Usage(elapsed_ms=elapsed),
                provider=used_provider,
                model=used_model,
                error=str(exc),
            )
            state.node_records[node.id] = record
            await self.event_bus.emit(
                state.run_id,
                "node.failed",
                node_id=node.id,
                data={"error": str(exc), "elapsed_ms": elapsed},
            )
            raise

    async def _run_plan_nodes(self, plan: ExecutionPlan, state: RunState) -> None:
        att_metas = [m for m, _ in state.attachments]
        available_inputs = self.planner._available_inputs(state.request, att_metas)
        ordered = validate_plan(
            plan,
            self.registry,
            available_inputs=available_inputs,
            attachments=att_metas,
            require_verify=True,
        )

        pending = {n.id: n for n in ordered if n.id not in state.node_records}
        while pending:
            if state.cancelled or self._is_cancelled(state.run_id):
                state.cancelled = True
                return

            ready = [
                n
                for n in pending.values()
                if all(
                    dep in state.node_records and state.node_records[dep].status == "completed"
                    for dep in n.depends_on
                )
            ]
            if not ready:
                raise RuntimeError("No ready nodes left to execute (dependency failed or blocked).")

            results = await asyncio.gather(
                *(self._run_node(node, state) for node in ready),
                return_exceptions=True,
            )
            for node, res in zip(ready, results):
                pending.pop(node.id, None)
                if isinstance(res, asyncio.CancelledError):
                    state.cancelled = True
                    return
                if isinstance(res, BudgetExhaustedError):
                    raise res
                if isinstance(res, Exception):
                    raise res

    async def execute(self, run_id: str, request: RunRequest) -> RunResult:
        """Execute a run end-to-end and persist final status and telemetry."""
        active_policy = self.db.get_active_policy()
        default_policy = (
            active_policy["id"]
            if active_policy is not None
            else (
                "laya-unadapted"
                if self.laya_router is not None
                else self.rule_router.policy_id
            )
        )
        policy_version = request.policy_id or default_policy
        budget = BudgetTracker(request.budget)
        state = RunState(
            run_id=run_id,
            request=request,
            policy_version=policy_version,
            budget=budget,
        )
        self._cancel_flags[run_id] = asyncio.Event()

        try:
            await self.event_bus.emit(
                run_id,
                "run.created",
                data={"mode": request.mode.value, "collection_id": request.collection_id},
            )
            state.attachments = self._load_attachments(request.attachment_ids)

            decision = await self._route(state)
            state.decision = decision
            await self.event_bus.emit(
                run_id,
                "routing.completed",
                data=decision.model_dump(mode="json"),
            )

            att_metas = [m for m, _ in state.attachments]
            plan = self.planner.initial_plan(request, decision, att_metas)
            state.plans.append(plan)
            await self.event_bus.emit(
                run_id,
                "plan.created",
                data=plan.model_dump(mode="json"),
            )

            final_status: RunStatusLiteral = "unresolved"
            while True:
                try:
                    await self._run_plan_nodes(plan, state)
                except BudgetExhaustedError as exc:
                    state.error = str(exc)
                    final_status = "budget_exhausted"
                    break

                if state.cancelled or self._is_cancelled(run_id):
                    final_status = "cancelled"
                    break

                assessment = assess_checks(state.checks)
                if assessment.acceptable:
                    final_status = "completed"
                    break

                if not state.budget.can_continue():
                    final_status = "budget_exhausted"
                    break

                action = choose_escalation(state, assessment)
                if action is None:
                    final_status = "unresolved"
                    break

                state.escalation_count += 1
                state.tried_actions.add(action.action_type)
                plan = self.planner.extend(plan, request, action, att_metas)
                state.plans.append(plan)
                await self.event_bus.emit(
                    run_id,
                    "plan.revised",
                    data={
                        "version": plan.version,
                        "reason": action.reason,
                        "action_type": action.action_type,
                        "plan": plan.model_dump(mode="json"),
                    },
                )

            result = RunResult(
                run_id=run_id,
                status=final_status,
                answer=state.latest_answer,
                checks=state.checks,
                evidence=state.evidence,
                decision=state.decision,
                plans=state.plans,
                node_records=list(state.node_records.values()),
                usage=state.budget.aggregate_usage(),
                budget=state.budget.snapshot(),
                policy_version=state.policy_version,
                escalation_count=state.escalation_count,
                error=state.error,
            )
        except Exception as exc:
            result = RunResult(
                run_id=run_id,
                status="cancelled" if state.cancelled else "failed",
                answer=state.latest_answer,
                checks=state.checks,
                evidence=state.evidence,
                decision=state.decision,
                plans=state.plans,
                node_records=list(state.node_records.values()),
                usage=state.budget.aggregate_usage(),
                budget=state.budget.snapshot(),
                policy_version=state.policy_version,
                escalation_count=state.escalation_count,
                error=str(exc),
            )
        finally:
            self.db.finish_run(result)
            await self.event_bus.emit(
                run_id,
                "run.finished",
                data={
                    "status": result.status,
                    "escalation_count": result.escalation_count,
                    "error": result.error,
                },
            )
            await self.event_bus.close_run(run_id)
            self._cancel_flags.pop(run_id, None)

        return result
