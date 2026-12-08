"""Priority tests for NeuroRoute planning, budgets, verification, recovery, API, and splits."""

from __future__ import annotations

import asyncio
import io
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from PIL import Image

from neuroroute.api import AppContainer, create_app
from neuroroute.components.calculate import CalculationError, evaluate_expression
from neuroroute.components.retrieve import DocumentChunk, LexicalIndex
from neuroroute.contracts import (
    AttachmentMetadata,
    BudgetSpec,
    ExecutionPlan,
    Mode,
    PlanNode,
    RunRequest,
)
from neuroroute.execution.budget import BudgetExhaustedError, BudgetTracker
from neuroroute.execution.events import RunEventBus
from neuroroute.execution.executor import ProviderPool, RunExecutor
from neuroroute.planning.registry import default_registry
from neuroroute.planning.validation import PlanValidationError, validate_plan
from neuroroute.providers.base import (
    GenerationRequest,
    GenerationResult,
    ModelPricing,
    ProviderError,
    compute_estimated_usd,
)
from neuroroute.providers.gemini_provider import GeminiProvider
from neuroroute.providers.groq_provider import GroqProvider
from neuroroute.routing.splits import split_by_group
from neuroroute.settings import Settings
from neuroroute.storage.database import Database


class FakeProvider:
    """Deterministic fake provider for offline executor and API tests."""

    def __init__(
        self,
        *,
        name: str = "fake",
        model: str = "fake-model-1",
        responses: list[str] | None = None,
        supported_modalities: frozenset[str] | None = None,
        pricing: ModelPricing | None = None,
        delay_seconds: float = 0.0,
        raise_error: ProviderError | None = None,
    ) -> None:
        self.name = name
        self.model = model
        self._responses = list(responses or ["The computed result is 1250 [policy:c001]."])
        self.supported_modalities = supported_modalities or frozenset({"text"})
        self.pricing = pricing
        self.delay_seconds = delay_seconds
        self.raise_error = raise_error
        self.calls: list[GenerationRequest] = []

    async def generate(self, request: GenerationRequest) -> GenerationResult:
        self.calls.append(request)
        if self.delay_seconds > 0:
            await asyncio.sleep(self.delay_seconds)
        if self.raise_error is not None:
            raise self.raise_error
        for att in request.attachments:
            if att.modality not in self.supported_modalities:
                raise ProviderError(
                    "unsupported_modality",
                    f"Unsupported modality: {att.modality}",
                    provider=self.name,
                    model=self.model,
                )
        idx = min(len(self.calls) - 1, len(self._responses) - 1)
        text = self._responses[idx]
        est_usd, pricing_ver = compute_estimated_usd(40, 20, self.pricing)
        return GenerationResult(
            text=text,
            provider=self.name,
            model=self.model,
            input_tokens=40,
            output_tokens=20,
            elapsed_ms=5.0,
            finish_reason="stop",
            estimated_usd=est_usd,
            pricing_version=pricing_ver,
        )


def test_plan_rejects_cycle() -> None:
    registry = default_registry()
    cyclic = ExecutionPlan(
        version=1,
        nodes=[
            PlanNode(id="a", component="calculate", depends_on=["b"]),
            PlanNode(id="b", component="generate", depends_on=["a"]),
            PlanNode(id="c", component="verify", depends_on=["b"]),
        ],
    )
    with pytest.raises(PlanValidationError, match="cycle"):
        validate_plan(cyclic, registry, available_inputs={"prompt"})


@pytest.mark.asyncio
async def test_parallel_nodes_cannot_exceed_reserved_call_budget() -> None:
    tracker = BudgetTracker(BudgetSpec(max_model_calls=2, max_output_tokens_total=1600, deadline_seconds=30))

    async def try_reserve(i: int) -> bool:
        try:
            await tracker.reserve(model_calls=1, output_tokens=200)
            return True
        except BudgetExhaustedError:
            return False

    outcomes = await asyncio.gather(*(try_reserve(i) for i in range(6)))
    assert sum(1 for ok in outcomes if ok) == 2
    assert tracker.model_calls_reserved == 2


def test_missing_price_remains_unknown() -> None:
    est_usd, pricing_ver = compute_estimated_usd(100, 50, None)
    assert est_usd is None
    assert pricing_ver is None


@pytest.mark.asyncio
async def test_missing_price_in_budget_aggregate_remains_unknown() -> None:
    tracker = BudgetTracker(BudgetSpec(max_model_calls=3, max_output_tokens_total=1000))
    r1 = await tracker.reserve(model_calls=1, output_tokens=200)
    await tracker.reconcile(
        r1,
        # Provider returned tokens but no pricing was available.
        type("U", (), {"input_tokens": 50, "output_tokens": 20, "elapsed_ms": 10.0, "estimated_usd": None, "pricing_version": None})(),  # type: ignore[arg-type]
        invoked_model=True,
    )
    agg = tracker.aggregate_usage()
    assert agg.estimated_usd is None


@pytest.mark.asyncio
async def test_failed_arithmetic_selects_calculator_recovery(tmp_path: Path) -> None:
    db = Database(tmp_path / "test.sqlite")
    bus = RunEventBus(db)
    knowledge_dir = tmp_path / "knowledge" / "demo"
    knowledge_dir.mkdir(parents=True)
    (knowledge_dir / "policy.md").write_text(
        "---\nid: policy\nversion: v2\n---\nMeal cap is 450 per day.",
        encoding="utf-8",
    )
    from neuroroute.components.retrieve import KnowledgeStore

    # First answer claims wrong total 999, second answer after calculator recovery returns 1350.
    fast = FakeProvider(
        name="fake-fast",
        responses=[
            "The total is 999.",
            "The verified total is 1350.",
        ],
    )
    verifier = FakeProvider(
        name="fake-verifier",
        responses=['{"verdict": "pass", "reason": "Matches calc", "supported_ids": ["calc:calc_r2"]}'],
    )
    executor = RunExecutor(
        db=db,
        event_bus=bus,
        knowledge_store=KnowledgeStore(tmp_path / "knowledge"),
        providers=ProviderPool(fast=fast, strong=fast, verifier=verifier),
    )

    req = RunRequest(
        prompt="Calculate 450 * 3 for three days of meals.",
        mode=Mode.BALANCED,
        budget=BudgetSpec(max_model_calls=5, max_output_tokens_total=1600, deadline_seconds=30),
    )
    db.create_run(run_id="run-arith", status="running", policy_version="rule-baseline-v1", configuration={})
    result = await executor.execute("run-arith", req)

    assert result.status == "completed"
    assert result.escalation_count == 1
    assert any(p.revision_reason and "Arithmetic consistency" in p.revision_reason for p in result.plans)
    assert "1350" in (result.answer or "")


@pytest.mark.asyncio
async def test_budget_exhaustion_returns_unresolved_status_without_extra_calls(tmp_path: Path) -> None:
    db = Database(tmp_path / "test.sqlite")
    bus = RunEventBus(db)
    from neuroroute.components.retrieve import KnowledgeStore

    # Fast model emits empty text -> answer_present check fails -> needs recovery,
    # but max_model_calls=1 forbids any extra model call.
    fast = FakeProvider(name="fake-fast", responses=["   "])
    executor = RunExecutor(
        db=db,
        event_bus=bus,
        knowledge_store=KnowledgeStore(tmp_path / "knowledge"),
        providers=ProviderPool(fast=fast),
    )
    req = RunRequest(
        prompt="Calculate 10 + 20.",
        mode=Mode.FAST,
        budget=BudgetSpec(max_model_calls=1, max_output_tokens_total=1600, deadline_seconds=30),
    )
    db.create_run(run_id="run-budget", status="running", policy_version="rule-baseline-v1", configuration={})
    result = await executor.execute("run-budget", req)

    assert result.status == "budget_exhausted"
    assert len(fast.calls) == 1
    assert result.budget is not None
    assert result.budget.model_calls_used == 1


def test_training_and_test_groups_do_not_overlap() -> None:
    records = [
        {"id": f"task-{g}-{p}", "group_id": f"family-{g}", "prompt": f"Prompt {g} variant {p}"}
        for g in range(10)
        for p in range(3)
    ]
    splits = split_by_group(records, group_key="group_id", seed=42)
    split_groups = {
        name: {row["group_id"] for row in rows}
        for name, rows in splits.items()
    }
    names = list(split_groups.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            assert split_groups[names[i]].isdisjoint(split_groups[names[j]])
    assert sum(len(v) for v in splits.values()) == len(records)


def test_calculator_safety_and_bounds() -> None:
    out = evaluate_expression("(1250 + 250) * 2 / 3")
    assert round(float(out.result), 2) == 1000.0
    with pytest.raises(CalculationError):
        evaluate_expression("__import__('os').system('echo pwned')")
    with pytest.raises(CalculationError):
        evaluate_expression("2 ** 500")
    with pytest.raises(CalculationError):
        evaluate_expression("1 / 0")


@pytest.mark.asyncio
async def test_provider_error_taxonomy_and_unsupported_modality() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "429" in str(request.url):
            return httpx.Response(429, headers={"Retry-After": "3"}, json={"error": "rate limit"})
        return httpx.Response(200, json={"choices": [{"message": {"content": "not json"}, "finish_reason": "stop"}]})

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        groq = GroqProvider(api_key="k", model="llama", client=client)
        with pytest.raises(ProviderError) as exc_info:
            await groq.generate(
                GenerationRequest(
                    system="s",
                    user="u",
                    max_output_tokens=64,
                    timeout_seconds=5.0,
                    attachments=[
                        type("Att", (), {"attachment_id": "1", "mime_type": "audio/wav", "modality": "audio", "data": b"RIFF"})()  # type: ignore[arg-type]
                    ],
                )
            )
        assert exc_info.value.kind == "unsupported_modality"

    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(429, headers={"Retry-After": "7"}, text="rate limited"))) as client:
        groq_rl = GroqProvider(api_key="k", model="llama", client=client)
        with pytest.raises(ProviderError) as rl_exc:
            await groq_rl.generate(GenerationRequest(system="s", user="u", max_output_tokens=64, timeout_seconds=5.0))
        assert rl_exc.value.kind == "rate_limited"
        assert rl_exc.value.retry_after_seconds == 7.0

    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200, text="bad-json"))) as client:
        gem = GeminiProvider(api_key="k", model="gemini-2.5-flash", client=client)
        with pytest.raises(ProviderError) as mal_exc:
            await gem.generate(GenerationRequest(system="s", user="u", max_output_tokens=64, timeout_seconds=5.0))
        assert mal_exc.value.kind == "malformed_output"


def test_source_attribution_preserved_in_retrieval() -> None:
    index = LexicalIndex(
        [
            DocumentChunk(
                document_id="travel-policy",
                chunk_id="c001",
                source_location="travel.md#chunk-1",
                document_version="2026.1",
                text="Domestic meal reimbursement is capped at 1250 INR per day.",
            )
        ],
        collection_id="corp",
    )
    items = index.search("meal reimbursement cap", top_k=2)
    assert len(items) == 1
    assert items[0].document_id == "travel-policy"
    assert items[0].chunk_id == "c001"
    assert items[0].source_location == "travel.md#chunk-1"
    assert items[0].document_version == "2026.1"


@pytest.mark.asyncio
async def test_api_run_sse_reconnect_cancellation_and_policy_activation(tmp_path: Path) -> None:
    knowledge_dir = tmp_path / "data" / "knowledge" / "corp"
    knowledge_dir.mkdir(parents=True)
    (knowledge_dir / "meals.md").write_text(
        "---\nid: meals\nversion: v1\n---\nReimbursable meal limit is 1250 INR.",
        encoding="utf-8",
    )
    settings = Settings(
        database_path=tmp_path / "runtime" / "app.sqlite",
        uploads_dir=tmp_path / "runtime" / "uploads",
        artifacts_dir=tmp_path / "artifacts",
        data_dir=tmp_path / "data",
    )
    fast = FakeProvider(
        name="fake-fast",
        responses=["The reimbursable meal limit is 1250 INR [meals:c001]."],
        delay_seconds=0.05,
    )
    container = AppContainer(settings=settings, providers=ProviderPool(fast=fast))
    app = create_app(settings=settings, container=container)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8000") as client:
        # Readiness hides secrets
        r_ready = await client.get("/api/readiness")
        assert r_ready.status_code == 200
        assert "groq_api_key" not in r_ready.text

        # Attachment upload validation
        img_buf = io.BytesIO()
        Image.new("RGB", (8, 8), color="red").save(img_buf, format="PNG")
        r_up = await client.post(
            "/api/attachments",
            files={"file": ("sample.png", img_buf.getvalue(), "image/png")},
        )
        assert r_up.status_code == 201
        assert r_up.json()["modality"] == "image"

        # Invalid MIME rejected
        r_bad = await client.post(
            "/api/attachments",
            files={"file": ("bad.exe", b"MZ", "application/octet-stream")},
        )
        assert r_bad.status_code == 415

        # Create run under rule baseline
        r_run = await client.post(
            "/api/runs",
            json={
                "prompt": "What is the meal limit?",
                "collection_id": "corp",
                "mode": "fast",
                "policy_id": "rule-baseline-v1",
            },
        )
        assert r_run.status_code == 202
        run_id = r_run.json()["run_id"]

        # Wait briefly for completion
        for _ in range(30):
            r_get = await client.get(f"/api/runs/{run_id}")
            if r_get.json()["status"] != "running":
                break
            await asyncio.sleep(0.05)
        assert r_get.json()["status"] == "completed"

        # SSE reconnection using Last-Event-ID
        r_sse_all = await client.get(f"/api/runs/{run_id}/events")
        assert r_sse_all.status_code == 200
        assert "run.finished" in r_sse_all.text

        r_sse_resume = await client.get(
            f"/api/runs/{run_id}/events",
            headers={"Last-Event-ID": "3"},
        )
        assert r_sse_resume.status_code == 200
        assert "id: 1\n" not in r_sse_resume.text
        assert "run.finished" in r_sse_resume.text

        # Policy activation
        r_act = await client.post("/api/policies/rule-baseline-v1/activate")
        assert r_act.status_code == 200
        r_pol = await client.get("/api/policies")
        active_ids = [p["id"] for p in r_pol.json()["policies"] if p["is_active"]]
        assert active_ids == ["rule-baseline-v1"]

        # Cross-origin mutation blocked
        r_cors = await client.post(
            "/api/policies/rule-baseline-v1/activate",
            headers={"Origin": "https://evil.example"},
        )
        assert r_cors.status_code == 403


def test_fictional_company_retrieval_recall_and_scoring() -> None:
    from neuroroute.components.retrieve import KnowledgeStore
    from neuroroute.contracts import RunResult
    from neuroroute.evaluation.scoring import score_retrieval_recall, score_task_outcome

    root = Path(__file__).resolve().parents[2]
    store = KnowledgeStore(root / "data" / "knowledge")
    index = store.load_collection("fictional-company-v1")

    tasks = [
        json.loads(line)
        for line in (root / "data" / "development" / "pilot_tasks.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(tasks) == 50

    recalls = []
    for task in tasks:
        req_ev = task.get("required_evidence") or []
        if req_ev:
            found = index.search(task["prompt"], top_k=4)
            recall = score_retrieval_recall(found, req_ev)
            assert recall is not None
            recalls.append(recall)

    mean_recall = sum(recalls) / len(recalls)
    assert mean_recall >= 0.85, f"Expected high retrieval recall on pilot tasks, got {mean_recall}"

    # Verify numeric and abstention scoring
    num_res = RunResult(run_id="r1", status="completed", answer="The cap is 6,875 INR [policy-meals-v1:c001].", policy_version="v1")
    scored_num = score_task_outcome({"answerable": True, "reference": {"amount": 6875}}, num_res)
    assert scored_num["success"] is True

    abs_res = RunResult(run_id="r2", status="completed", answer="This is not specified in the supplied policies.", policy_version="v1")
    scored_abs = score_task_outcome({"answerable": False, "reference": {}}, abs_res)
    assert scored_abs["success"] is True
    assert scored_abs["abstained"] is True


@pytest.mark.asyncio
async def test_word_problem_calculator_extraction(tmp_path: Path) -> None:
    from neuroroute.components.retrieve import KnowledgeStore

    db = Database(tmp_path / "calc.sqlite")
    bus = RunEventBus(db)
    kdir = tmp_path / "knowledge" / "fictional-company-v1"
    kdir.mkdir(parents=True)
    (kdir / "policy-meals-v1.md").write_text(
        "---\nid: policy-meals-v1\nversion: 2026.1\n---\nDomestic meal cap is 1250 INR per day. Over 3 days adds 10%.",
        encoding="utf-8",
    )

    # First call is calculator expression extractor, second call is answer generator.
    fast = FakeProvider(
        name="fake-fast",
        responses=[
            '{"expression": "1250 * 1.10 * 5"}',
            "The reimbursable amount is 6875 INR [policy-meals-v1:c001].",
        ],
    )
    executor = RunExecutor(
        db=db,
        event_bus=bus,
        knowledge_store=KnowledgeStore(tmp_path / "knowledge"),
        providers=ProviderPool(fast=fast),
    )
    req = RunRequest(
        prompt="Using the meal policy, calculate the reimbursable meal allowance for 5 days.",
        collection_id="fictional-company-v1",
        mode=Mode.FAST,
        budget=BudgetSpec(max_model_calls=4, max_output_tokens_total=1600, deadline_seconds=30),
    )
    db.create_run(run_id="run-word", status="running", policy_version="rule-baseline-v1", configuration={})
    res = await executor.execute("run-word", req)

    assert res.status == "completed"
    assert any(e.source_type == "calculation" and e.metadata.get("result") == 6875.0 for e in res.evidence)
    assert "6875" in (res.answer or "")


def test_nvidia_strong_readiness_and_fallback() -> None:
    s = Settings(
        gemini_api_key="gk",
        gemini_fast_model="gemini-3.5-flash-lite",
        gemini_strong_model="gemini-4-hydrogen",
        nvidia_api_key="nk",
        nvidia_strong_model="nvidia/nemotron-3.5-super-vl-120b-a12b",
        nvidia_verifier_model="nvidia/nemotron-3-ultra-550b-a55b",
    )
    r = s.provider_readiness()
    assert r["roles"]["fast"]["model"] == "gemini-3.5-flash-lite"
    assert r["roles"]["strong"]["model"] == "gemini-4-hydrogen"
    assert r["nvidia"]["strong_model"] == "nvidia/nemotron-3.5-super-vl-120b-a12b"


def test_citing_calc_id_alongside_doc_id_passes_citation_check() -> None:
    from neuroroute.components.verify import run_deterministic_checks
    from neuroroute.contracts import EvidenceItem

    ev = [
        EvidenceItem(
            evidence_id="policy-meals-v1:c001",
            source_type="document",
            document_id="policy-meals-v1",
            chunk_id="c001",
            text="Domestic meal cap is 1250 INR per travel day with 10% bonus above 3 days.",
        ),
        EvidenceItem(
            evidence_id="calc:calc",
            source_type="calculation",
            text="1250 * 1.1 * 5 = 6875.0",
            metadata={"result": 6875.0},
        ),
    ]
    checks = run_deterministic_checks(
        prompt="Calculate 5-day domestic meal allowance.",
        answer="The allowance is 6875 INR [policy-meals-v1:c001] [calc:calc].",
        evidence=ev,
        check_citations=True,
        check_arithmetic=True,
    )
    by_name = {c.name: c for c in checks}
    assert by_name["citation_existence"].outcome == "pass"
    assert by_name["arithmetic_consistency"].outcome == "pass"


@pytest.mark.asyncio
async def test_strong_reasoning_length_fallback_uses_higher_headroom_and_fast_backup(tmp_path: Path) -> None:
    from neuroroute.components.retrieve import KnowledgeStore

    db = Database(tmp_path / "fb.sqlite")
    bus = RunEventBus(db)
    strong = FakeProvider(
        name="gemini",
        model="strong-m",
        raise_error=ProviderError("quota_exhausted", "429 quota", provider="gemini", status_code=429),
    )
    strong_fb = FakeProvider(
        name="nvidia",
        model="reason-m",
        raise_error=ProviderError("malformed_output", "Reasoning consumed completion budget", provider="nvidia"),
    )
    fast = FakeProvider(
        name="gemini",
        model="fast-m",
        responses=["Net reimbursement is 12495 INR."],
    )
    verifier = FakeProvider(
        name="nvidia",
        model="ver-m",
        responses=['{"verdict": "pass", "reason": "Matches summary", "supported_ids": []}'],
    )
    executor = RunExecutor(
        db=db,
        event_bus=bus,
        knowledge_store=KnowledgeStore(tmp_path / "knowledge"),
        providers=ProviderPool(fast=fast, strong=strong, verifier=verifier, strong_fallback=strong_fb),
    )
    req = RunRequest(
        prompt="Summarize result 12495.",
        mode=Mode.CAREFUL,
        budget=BudgetSpec(max_model_calls=4, max_output_tokens_total=1800, deadline_seconds=30),
    )
    db.create_run(run_id="run-fb", status="running", policy_version="rule-baseline-v1", configuration={})
    res = await executor.execute("run-fb", req)

    assert res.status == "completed"
    assert strong_fb.calls[0].max_output_tokens == 1200
    assert "12495" in (res.answer or "")


@pytest.mark.asyncio
async def test_tavily_web_search_component_and_planner() -> None:
    from neuroroute.components.web_search import prompt_needs_web_search, search_web_tavily
    from neuroroute.planning.planner import Planner
    from neuroroute.routing.rule_router import RuleRouter

    assert prompt_needs_web_search("What is the latest SpaceX news today?") is True
    assert prompt_needs_web_search("What is 2 + 2?") is False

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/search"
        body = json.loads(request.content.decode("utf-8"))
        assert body["api_key"] == "tvly-test-key"
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "title": "Latest AI Update",
                        "url": "https://example.com/ai-update",
                        "content": "New benchmark results were published today.",
                        "score": 0.94,
                    }
                ]
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        items = await search_web_tavily(
            query="latest AI update",
            api_key="tvly-test-key",
            client=client,
        )
    assert len(items) == 1
    assert items[0].evidence_id == "web:1"
    assert items[0].source_type == "web"
    assert items[0].source_location == "https://example.com/ai-update"

    router = RuleRouter()
    req = RunRequest(prompt="What is the latest AI news today?", web_search=None)
    decision = router.decide(req, available_capabilities=["retrieve", "calculator", "web_search"])
    assert decision.web_search is True

    plan = Planner().initial_plan(req, decision)
    comp_names = [n.component for n in plan.nodes]
    assert "web_search" in comp_names
    assert "generate" in comp_names
    assert "verify" in comp_names


@pytest.mark.asyncio
async def test_laya_router_web_search_does_not_raise_unbound_error() -> None:
    from neuroroute.routing.laya_router import LayaRouter

    class _FakeAgent:
        model_id = "fake-vega"
        device = "cpu"

        def predict(self, _state: dict[str, Any], _questions: dict[str, Any]) -> dict[str, Any]:
            return {
                "answers": {
                    "model_role": {"choice": "fast", "route": "auto", "abstain": False, "unbound": False},
                    "retrieval": {"choice": "none", "route": "auto", "abstain": False, "unbound": False},
                    "calculator": {"choice": "skip", "route": "auto", "abstain": False, "unbound": False},
                    "web_search": {"choice": "search", "route": "auto", "abstain": False, "unbound": False},
                }
            }

    router = LayaRouter(backend="vega")
    router._agent = _FakeAgent()
    router.status = "ready"
    router.loaded_model_id = "fake-vega"

    decision = await router.decide(
        RunRequest(prompt="show me nvidia stock today"),
        available_capabilities=["fast", "strong", "retrieve", "calculator", "web_search"],
    )
    assert decision.model_role == "fast"
    assert decision.web_search is True
    assert decision.needs_review is False


@pytest.mark.asyncio
async def test_citation_failure_repairs_fast_before_strong_and_verifier_unknown_does_not_escalate(
    tmp_path: Path,
) -> None:
    from neuroroute.components.generate import generate_answer
    from neuroroute.components.retrieve import KnowledgeStore
    from neuroroute.contracts import CheckResult, EvidenceItem
    from neuroroute.execution.budget import BudgetTracker
    from neuroroute.execution.executor import RunState, assess_checks, choose_escalation

    # 1. generate_answer prompt lists the actual web evidence ID instead of [doc:c001].
    fast = FakeProvider(
        name="gemini",
        model="fast-m",
        responses=["NVDA is $131.20 [web:1]."],
    )
    await generate_answer(
        prompt="show me nvidia stock",
        evidence=[EvidenceItem(evidence_id="web:1", source_type="web", text="NVDA $131.20")],
        provider=fast,
        max_output_tokens=700,
        timeout_seconds=10.0,
    )
    assert "[web:1]" in fast.calls[0].system
    assert "for example [web:1]" in fast.calls[0].system

    # 2. Citation-only failure repairs on fast instead of escalating to strong.
    db = Database(tmp_path / "esc.sqlite")
    state = RunState(
        run_id="r-cite",
        request=RunRequest(prompt="show me nvidia stock", web_search=True),
        policy_version="rule-baseline-v1",
        budget=BudgetTracker(BudgetSpec(max_model_calls=4, max_output_tokens_total=3000)),
        latest_answer="NVDA is $131.20 [doc:c001].",
        latest_answer_role="fast",
    )
    checks = [
        CheckResult(name="answer_present", outcome="pass", detail="ok"),
        CheckResult(name="citation_existence", outcome="fail", detail="unknown doc:c001"),
        CheckResult(name="evidence_grounding_lexical", outcome="pass", detail="ok"),
    ]
    action = choose_escalation(state, assess_checks(checks))
    assert action is not None
    assert action.action_type == "repair_format"
    assert action.parameters["role"] == "fast"

    # 3. Verifier timeout/error (outcome='unknown') must not escalate to strong.
    checks_ver_unknown = [
        CheckResult(name="answer_present", outcome="pass", detail="ok"),
        CheckResult(name="model_verification", outcome="unknown", detail="Verifier timed out"),
    ]
    assert choose_escalation(state, assess_checks(checks_ver_unknown)) is None

    # 4. Strong generation gets higher output-token headroom when total budget allows it.
    bus = RunEventBus(db)
    strong = FakeProvider(name="gemini", model="strong-m", responses=["Detailed answer."])
    verifier = FakeProvider(
        name="nvidia",
        model="ver-m",
        responses=['{"verdict": "pass", "reason": "ok", "supported_ids": []}'],
    )
    executor = RunExecutor(
        db=db,
        event_bus=bus,
        knowledge_store=KnowledgeStore(tmp_path / "knowledge"),
        providers=ProviderPool(fast=fast, strong=strong, verifier=verifier),
    )
    req = RunRequest(
        prompt="Summarize carefully.",
        mode=Mode.CAREFUL,
        budget=BudgetSpec(max_model_calls=4, max_output_tokens_total=3000, deadline_seconds=30),
    )
    db.create_run(run_id="run-headroom", status="running", policy_version="rule-baseline-v1", configuration={})
    res = await executor.execute("run-headroom", req)
    assert res.status == "completed"
    assert strong.calls[0].max_output_tokens == 2400
