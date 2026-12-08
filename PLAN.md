# NeuroRoute — Detailed Implementation Plan

Status: planning document; implementation and training have not started.

Project location: `C:\Users\sanke\Desktop\NeuroRoute`

Environment: Windows, RTX 5050 with 8 GB VRAM, free-tier hosted model APIs. Run the application locally. GitHub and public deployment are separate later tasks.

## 1. Objective and scope

Build an inference system that chooses computational components per request, executes a valid plan, checks the result, and selectively adds computation within a budget. Improve its routing policy from evaluated execution outcomes.

The first working version must demonstrate:

- At least three real computational components.
- Dynamic selection of models, retrieval, tools, and verification.
- Explicit routing uncertainty and answer-verification evidence.
- End-to-end latency, token usage, model calls, and cost accounting.
- Automatic escalation and bounded termination.
- Reproducible comparison with fixed pipelines.
- A trained/adapted routing artifact and an honest before/after comparison.

Text, local documents, calculation, and image inputs are the initial scope. Add a minimal audio transcription path after these work. Hosted answer models remain unchanged. We train routing heads first; full checkpoint fine-tuning is a separate experiment.

Do not present fixtures, cached replays, or hand-authored answers as live inference. Do not promise a percentage improvement before measuring the baseline.

## 2. Research-informed decisions

1. Combine routing before execution with checking and selective escalation afterward. Cascade routing supports this combination, but its gains depend on quality estimation. Its results do not establish optimality for our custom implementation. Reference: https://arxiv.org/html/2410.10347v3
2. Learn decisions from task outcomes and preferences. Compare against inexpensive classifiers and explicit rules. Reference: RouteLLM, https://arxiv.org/html/2406.18665v4
3. Use inexpensive initial paths when appropriate, while accounting for the cost of failed attempts and checking. Reference: FrugalGPT, https://arxiv.org/html/2305.05176
4. Learn retrieval requirements from execution results. A short question can require private knowledge. Reference: Adaptive-RAG, https://arxiv.org/html/2403.14403
5. Compose registered operations and optimize policies offline. Avoid searching arbitrary generated programs on every request. Reference: AFlow, https://arxiv.org/html/2410.10762
6. Allocate extra computation by expected benefit and include decision overhead. Reference: https://arxiv.org/html/2408.03314
7. Add evidence or a useful capability during recovery; unsupported repeated self-revision is not a reliable verifier. Reference: https://arxiv.org/html/2310.01798
8. Calibrate on separate data. Confidence is not automatically correctness. References: https://proceedings.mlr.press/v70/guo17a/guo17a.pdf and https://arxiv.org/pdf/2107.07511
9. Treat Laya as a candidate to evaluate. Its own preprint reports a supervised baseline competitive with its RL objective; reinforcement learning is not required for our initial routing task. Reference: https://www.preprints.org/manuscript/202611.0781

## 3. Technology choices

| Area | Choice | Reason |
|---|---|---|
| Backend | Python, FastAPI, Pydantic | Typed contracts and access to Laya/ML tooling |
| Frontend | React, TypeScript, Vite | Local interactive execution and comparison interface |
| Router | Explicitly selected Laya backend/checkpoint | Typed routing decisions and adaptation experiments |
| Hosted inference | Groq and Gemini first; NVIDIA when useful | Use available free-tier capabilities |
| Storage | SQLite | Local runs, events, policy versions, evaluations |
| Retrieval | Local lexical baseline; embeddings only if justified | Low overhead and measurable improvement |
| Tests | pytest; frontend interaction checks | Executor correctness and regression protection |
| Transport | REST and server-sent events | Submit runs and stream actual execution events |

Select exact provider model IDs from authenticated availability checks. Benchmark them before assigning fast/strong/verifier roles. A provider name alone is not a capability ranking.

Pin dependency versions only after a working environment is verified. Do not install unverified GPU packages into the global Python environment.

## 4. Proposed repository layout

```text
NeuroRoute/
  PLAN.md
  README.md
  .gitignore
  .env.example
  pyproject.toml
  launch.ps1
  backend/
    neuroroute/
      api.py
      settings.py
      contracts.py
      routing/
        questions.py
        laya_router.py
        rule_router.py
        policy.py
      planning/
        registry.py
        planner.py
        validation.py
      execution/
        executor.py
        budget.py
        events.py
      providers/
        base.py
        groq_provider.py
        gemini_provider.py
        nvidia_provider.py
      components/
        retrieve.py
        calculate.py
        extract_image.py
        transcribe.py
        generate.py
        verify.py
      storage/
        database.py
        migrations/
    tests/
  frontend/
    src/
      api/
      components/
      pages/
      types/
  experiments/
    collect_outcomes.py
    create_splits.py
    fit_router.py
    finetune_router.py
    calibrate.py
    evaluate.py
    compare.py
  data/
    knowledge/
    development/
    training/
    calibration/
    validation/
    test/
  artifacts/
    policies/
    reports/
  runtime/
    neuroroute.sqlite
    logs/
    uploads/
```

Ignore `.env`, `.venv`, `node_modules`, uploaded user files, runtime databases, model caches, and large downloaded weights in Git. Keep training manifests and evaluation configuration versioned. Decide separately which sanitized datasets and trained artifacts to publish.

## 5. Local setup milestone

Commands below are planned implementation commands, not evidence that they have run.

```powershell
Set-Location 'C:\Users\sanke\Desktop\NeuroRoute'
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
nvidia-smi
```

Choose a PyTorch build compatible with the installed driver and GPU using the current official installation guidance. Then verify:

```python
import torch

print('PyTorch:', torch.__version__)
print('CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0))
    print('VRAM bytes:', torch.cuda.get_device_properties(0).total_memory)
```

Install the selected Laya version into this environment, load an explicit backend, and run a real prediction. Measure loading time, warmed-up latency, and peak GPU memory separately. Keep inference models resident when practical. Do not assume full fine-tuning fits merely because inference does.

Acceptance: local prediction works, memory is recorded, exact dependencies/checkpoint are documented.

## 6. Core data contracts

These are proposed application contracts. Code samples are implementation scaffolds, not a completed runnable service.

```python
from enum import Enum
from typing import Any, Literal
from pydantic import BaseModel, Field

class Mode(str, Enum):
    FAST = 'fast'
    BALANCED = 'balanced'
    CAREFUL = 'careful'

class BudgetSpec(BaseModel):
    max_model_calls: int = Field(default=3, ge=1, le=10)
    max_output_tokens_total: int = Field(default=1600, ge=64)
    deadline_seconds: float = Field(default=45, gt=0, le=300)
    max_estimated_usd: float | None = Field(default=None, ge=0)

class RunRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=20000)
    attachment_ids: list[str] = Field(default_factory=list)
    collection_id: str | None = None
    mode: Mode = Mode.BALANCED
    budget: BudgetSpec = Field(default_factory=BudgetSpec)

class RouteDecision(BaseModel):
    model_role: Literal['fast', 'strong']
    retrieval: Literal['none', 'single', 'iterative']
    calculator: bool
    image_processing: bool
    audio_processing: bool
    verification: Literal['checks', 'checks_and_model']
    needs_review: bool
    routing_details: dict[str, Any] = Field(default_factory=dict)
    explanation: str

class PlanNode(BaseModel):
    id: str
    component: str
    depends_on: list[str] = Field(default_factory=list)
    parameters: dict[str, Any] = Field(default_factory=dict)

class Usage(BaseModel):
    input_tokens: int | None = None
    output_tokens: int | None = None
    elapsed_ms: float
    estimated_usd: float | None = None
    pricing_version: str | None = None

class CheckResult(BaseModel):
    name: str
    outcome: Literal['pass', 'fail', 'unknown']
    detail: str
    evidence_ids: list[str] = Field(default_factory=list)

class RunResult(BaseModel):
    status: Literal['completed', 'unresolved', 'budget_exhausted', 'failed', 'cancelled']
    answer: str | None = None
    checks: list[CheckResult] = Field(default_factory=list)
    policy_version: str
    escalation_count: int = 0
```

Unknown token counts and unknown prices remain null. Do not silently convert missing usage to zero. Budget defaults are starting configuration, to be tuned on validation data.

## 7. Provider abstraction

Use the same logical request/result structure while preserving provider-specific capabilities and usage fields.

```python
from dataclasses import dataclass
from typing import Protocol

@dataclass
class GenerationRequest:
    system: str
    user: str
    max_output_tokens: int
    timeout_seconds: float

@dataclass
class GenerationResult:
    text: str
    provider: str
    model: str
    input_tokens: int | None
    output_tokens: int | None
    elapsed_ms: float
    finish_reason: str | None

class Provider(Protocol):
    async def generate(self, request: GenerationRequest) -> GenerationResult:
        ...
```

Multimodal payloads should use separate typed attachment references instead of packing arbitrary file paths into text. Validate model capability before dispatch.

Handle authentication failure, quota exhaustion, rate limiting, timeout, malformed output, and unsupported modality distinctly. Read retry headers where supported. Every retry is recorded and bounded by the request budget. Do not silently substitute a different model in benchmarks.

Configuration example:

```dotenv
GROQ_API_KEY=
GEMINI_API_KEY=
NVIDIA_API_KEY=
GROQ_FAST_MODEL=
GEMINI_STRONG_MODEL=
NVIDIA_VERIFIER_MODEL=
LAYA_BACKEND=vega
LAYA_CHECKPOINT=
DATABASE_PATH=runtime/neuroroute.sqlite
HOST=127.0.0.1
PORT=8000
```

The actual settings implementation must validate missing required values and show actionable readiness states. Never send these keys to the browser or save them in traces.

## 8. Initial Laya integration

Use typed questions for capability decisions. Keep names and meanings stable between collection, training, and inference.

```python
QUESTIONS = {
    'model_role': {
        'type': 'choice',
        'instructions': 'Select the minimum answer-model capability needed.',
        'criteria': {
            'fast': 'Simple transformation or direct answer with sufficient evidence.',
            'strong': 'Difficult synthesis or reasoning likely to defeat the fast model.'
        }
    },
    'retrieval': {
        'type': 'choice',
        'instructions': 'Decide what external document evidence is required.',
        'criteria': {
            'none': 'The supplied input is sufficient; no external document facts are needed.',
            'single': 'A document lookup should supply the required evidence.',
            'iterative': 'Related facts must be gathered through dependent lookups.'
        }
    },
    'calculator': {
        'type': 'choice',
        'instructions': 'Does answering require numerical computation?',
        'criteria': {
            'use': 'Compute or check quantities, totals, ratios, or arithmetic.',
            'skip': 'No numerical computation is necessary.'
        }
    }
}
```

Add questions for verification and modality relevance after validating the initial schema. Attachment existence and MIME type come from application metadata, not model guesses.

Illustrative adapter for the documented Vega-backed interface:

```python
import laya

agent = laya.Agent(vegaml=True)
result = agent.predict(
    {'request': prompt, 'available_capabilities': capabilities},
    QUESTIONS,
)
answers = result['answers']
needs_review = any(
    answer.get('route') != 'auto'
    for answer in answers.values()
)
```

Validate this against the installed version before relying on it. Missing routing fields should lead to explicit uncertainty, not implicit acceptance. Classic checkpoint output must have a separate adapter because its calibration/gating contract differs.

A short explanation should be generated from selected capabilities and observed signals. It is a decision summary, not hidden model reasoning.

## 9. Planner and component registry

Each registered component declares its input schema, output schema, supported modalities, estimated cost, and whether it invokes a model.

The planner must:

- Select only registered components.
- Confirm input/output compatibility.
- Reject missing dependencies and cycles.
- Enforce attachment and provider capability constraints.
- Include required checks.
- Produce unique node IDs and a versioned plan.
- Allow a bounded revision after intermediate results.

Example serialized plan:

```json
{
  "version": 1,
  "nodes": [
    {"id": "evidence", "component": "retrieve", "depends_on": [], "parameters": {"top_k": 4}},
    {"id": "answer", "component": "generate", "depends_on": ["evidence"], "parameters": {"role": "fast"}},
    {"id": "check", "component": "verify", "depends_on": ["evidence", "answer"], "parameters": {"check_citations": true}}
  ]
}
```

This is one possible output, not the only allowed template. Other requests can add extraction/calculation, omit retrieval, or choose different generators. Replanning records new nodes without rewriting historical execution events.

## 10. Tools and evidence

### Retrieval

Index a small local collection. Return document ID, chunk ID, source location, text, and retrieval score. Measure retrieval recall separately from answer quality. Avoid passing every document to every request.

Document version must be part of the run metadata. Treat retrieved text as evidence rather than executable instructions.

### Calculator

Use an AST allowlist or restricted arithmetic library. Never use unrestricted `eval`. Bound expression size, numeric magnitude, and exponentiation. Return the normalized expression and result.

The extraction of an expression from a word problem is a separate source of error. A correct calculator result does not prove the model chose the correct formula or inputs.

### Images and audio

Store uploads under generated IDs. Validate MIME type, file size, and decodability. Do not accept arbitrary filesystem paths from browser requests.

Image extraction should return structured fields with the attachment ID. Audio transcription should return text and timing metadata when available. Model confidence fields are only exposed as probabilities when their meaning has been established.

## 11. Executor, budgets, and stopping

Implement the executor as an asynchronous state machine. A run owns its plan revisions, node results, evidence, checks, budget state, and event stream.

Conceptual control flow:

```python
async def execute_request(request, services):
    state = await services.create_state(request)
    decision = await services.router.decide(state)
    plan = services.planner.initial_plan(state, decision)

    while True:
        services.planner.validate(plan, state)
        await services.executor.run_ready_nodes(plan, state)
        assessment = await services.checker.assess(state)

        if assessment.acceptable:
            return services.finalize(state, status='completed')
        if state.cancelled:
            return services.finalize(state, status='cancelled')
        if not services.budget.can_continue(state):
            return services.finalize(state, status='budget_exhausted')

        action = services.escalation.choose(state, assessment)
        if action is None:
            return services.finalize(state, status='unresolved')
        plan = services.planner.extend(plan, state, action)
```

The real implementation must handle component exceptions, unavailable providers, and partial results. Its acceptance decision cannot be based solely on an answer model claiming confidence.

Reserve call/token allowance before dispatch so concurrent components cannot oversubscribe a shared budget. Reconcile reservations with actual usage afterward. Token reservations require provider-specific output limits and a documented input estimate.

Timeouts are enforced locally, but remote generation may continue after cancellation. Record this limitation and any resulting usage. Cap escalation depth and retries independently.

## 12. Verification and escalation policy

Use structured check outcomes: pass, fail, unknown.

| Observed issue | Candidate recovery |
|---|---|
| Missing relevant evidence | Retrieve again with a refined query |
| Arithmetic disagreement | Recompute and inspect operands |
| Unsupported synthesis | Stronger generation with the available evidence |
| Contradictory source documents | Retrieve authoritative/versioned evidence or return uncertainty |
| Unreadable image | Alternate extraction if justified, otherwise ask for clarification |
| Invalid structured response | One bounded format repair |
| Provider timeout or quota error | Compatible available provider, recorded as availability fallback |
| No evidence can resolve the request | Abstain or request missing information |

A citation check has two parts: the source exists, and it supports the claim. A source-ID match alone is not semantic verification.

Maintain separate fields for routing uncertainty, verification evidence, and calibrated answer-success estimate if one is later trained. Do not combine unrelated scores into an unexplained confidence percentage.

## 13. API and event contracts

| Endpoint | Purpose |
|---|---|
| `GET /api/health` | Backend health |
| `GET /api/readiness` | Router/provider readiness without secrets |
| `POST /api/attachments` | Validate and store an attachment |
| `POST /api/runs` | Create a run; return run ID |
| `GET /api/runs/{id}` | Retrieve state/result |
| `GET /api/runs/{id}/events` | Stream execution events |
| `POST /api/runs/{id}/cancel` | Request cancellation |
| `GET /api/history` | Paginated local run history |
| `GET /api/policies` | Policy versions and evaluation metadata |
| `POST /api/policies/{id}/activate` | Activate a validated local policy |

Example event:

```json
{
  "run_id": "generated-id",
  "sequence": 12,
  "type": "node.completed",
  "node_id": "evidence",
  "timestamp_utc": "recorded-at-runtime",
  "data": {"elapsed_ms": 24.6, "evidence_count": 4}
}
```

Event types include run.created, routing.completed, plan.created, node.started, node.completed, node.failed, check.completed, plan.revised, budget.updated, and run.finished.

Persist monotonically increasing sequence numbers. Support reconnection from the last event ID. Serve locally on loopback; restrict browser origins and protect state-changing endpoints from cross-origin requests.

## 14. SQLite persistence

Initial schema:

```sql
CREATE TABLE runs (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    status TEXT NOT NULL,
    policy_version TEXT NOT NULL,
    configuration_json TEXT NOT NULL,
    result_json TEXT
);
CREATE TABLE events (
    run_id TEXT NOT NULL REFERENCES runs(id),
    sequence INTEGER NOT NULL,
    event_json TEXT NOT NULL,
    PRIMARY KEY (run_id, sequence)
);
CREATE TABLE policies (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    artifact_path TEXT NOT NULL,
    manifest_json TEXT NOT NULL
);
CREATE TABLE evaluations (
    id TEXT PRIMARY KEY,
    policy_id TEXT,
    dataset_version TEXT NOT NULL,
    metrics_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
```

Enable foreign keys per connection. Use transactions for consistent event/result writes and a suitable local concurrency mode. Store large attachment bytes as files, referenced by IDs. Avoid storing secrets in configuration snapshots.

## 15. Dataset and training records

Pilot: 30–50 development tasks. Expand toward several hundred distinct tasks as quotas permit. Dataset size is a planning target, not proof of statistical reliability.

Task record:

```json
{
  "id": "expense-017",
  "group_id": "expense-policy-family-04",
  "category": "document_calculation",
  "prompt": "Using the supplied policy, calculate the reimbursable amount.",
  "collection_id": "fictional-company-v1",
  "reference": {"amount": 1250, "currency": "INR"},
  "required_evidence": ["policy-meals-v1"],
  "answerable": true
}
```

Outcome record:

```json
{
  "task_id": "expense-017",
  "path_id": "retrieval-calculator-fast",
  "configuration_version": "pilot-v1",
  "success": true,
  "score": 1.0,
  "elapsed_ms": 0,
  "input_tokens": null,
  "output_tokens": null,
  "estimated_usd": null,
  "run_id": "actual-run-id"
}
```

Numbers above are schema examples, not measured results. Actual records must use real timings.

Run multiple plausible paths on development tasks to obtain alternative outcomes. Do not infer that an untried path would fail. Keep all-fail examples and ties. Prefer successful paths under the chosen quality/budget constraints; retain an acceptable-action set when several are equivalent.

Separate splits by source document family, problem template, and paraphrase group. Training learns parameters; calibration fits uncertainty; validation selects policy/settings; final test measures the frozen choice. Do not repeatedly tune against final-test results.

## 16. Routing adaptation workflow

### Experiment A: baselines

Measure rules, a simple learned classifier, and unadapted Laya. Record decision accuracy, routing overhead, accepted-answer error, and end-to-end quality/cost.

### Experiment B: fitted heads

For the documented Vega-backed interface, fit per-question heads over frozen features. Verify exact behavior against the pinned package before running.

```python
import json
from pathlib import Path
import laya

rows = [json.loads(line) for line in Path('data/training/routing.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
agent = laya.Agent(vegaml=True)
report = agent.fit(rows, questions=QUESTIONS)
agent.save_calibration('artifacts/policies/laya-heads-v1')
```

Example label shape:

```json
{
  "state": {"request": "What is our travel reimbursement limit?"},
  "gold": {"model_role": "fast", "retrieval": "single", "calculator": "skip"}
}
```

Use actual validated labels. Check whether the library internally reserves calibration data; do not accidentally fit on the final test set. Validate the saved artifact by loading it into a fresh process and repeating a known prediction.

### Experiment C: optional classic-checkpoint fine-tuning

Run only after the pipeline and fitted-head experiment work. Start with a memory test, short sequence lengths where appropriate, small microbatches, and accumulation if supported. Encoder freezing is a distinct lighter experiment and must be reported accurately.

Consult the pinned `laya-train --help` before authoring the final command. The documented CLI supports labeled JSONL/CSV, a selected base checkpoint, output path, and training/calibration options. Preserve the exact command and environment in the manifest.

Compare a supervised objective with the supported default objective only if the experiment budget permits. Recalibrate after training. Keep the original checkpoint available for rollback.

### Promotion decision

Use validation results to decide which candidate serves requests. A candidate must maintain the selected quality requirement and improve cost, latency, or accepted coverage. If no candidate improves, retain the baseline and report the negative result.

## 17. Self-optimization implementation

The initial self-optimization mechanism is a batch update, not uncontrolled live weight changes:

1. Collect runs with verified or reviewed outcomes.
2. Select eligible training records and freeze a data manifest.
3. Fit a candidate routing policy.
4. Recalibrate and evaluate on reserved validation data.
5. Compare with the active policy.
6. Promote or reject; record the reason.
7. Keep rollback available.

Do not learn success labels from the answer model merely asserting that it was correct. Do not claim a trained prompt router has learned escalation without training/evaluating it on intermediate states.

Policy manifest example:

```json
{
  "id": "laya-heads-v1",
  "backend": "explicit-backend-name",
  "checkpoint": "explicit-checkpoint-or-revision",
  "questions_hash": "computed-hash",
  "training_dataset_hash": "computed-hash",
  "calibration_dataset_hash": "computed-hash",
  "validation_dataset_hash": "computed-hash",
  "provider_configuration_hash": "computed-hash",
  "random_seed": 42,
  "metrics": {},
  "promotion_decision": "pending"
}
```

## 18. Benchmark design

Compare:

- Fixed fast model with necessary tools/evidence available.
- Fixed stronger model with equivalent access.
- Simple cascade.
- Unadapted NeuroRoute.
- Adapted NeuroRoute.

Give baselines the information needed to solve their tasks. Compare equal workloads and document differing prompt/tool policies. Separate results for text-only and multimodal tasks.

Metrics:

- Overall task success, with abstentions counted explicitly.
- Error among accepted answers and accepted coverage.
- Mean, median, and p95 end-to-end latency.
- Input/output tokens and model calls.
- Estimated paid-equivalent cost where supported.
- Actual spend as a separate field.
- Routing and verification overhead.
- Escalation frequency and repair success.
- Provider failures and retry usage.

Interleave systems where practical and repeat a subset to characterize provider variability. Report cold and warm starts separately. Do not compare cached answers against uncached baselines without a separate labeled experiment.

Include ablations without adaptation, without escalation, and with always-on verification. Bootstrap paired task results or report other suitable uncertainty intervals; small differences on small samples are inconclusive.

## 19. Tests and acceptance checks

Priority tests:

```python
def test_plan_rejects_cycle():
    # A depends on B and B depends on A must fail validation.
    ...

def test_parallel_nodes_cannot_exceed_reserved_call_budget():
    # Concurrent starts must atomically reserve allowance.
    ...

def test_missing_price_remains_unknown():
    # Missing pricing cannot become zero cost.
    ...

def test_failed_arithmetic_selects_calculator_recovery():
    # Check failure should choose relevant recovery, not arbitrary retry.
    ...

def test_budget_exhaustion_returns_unresolved_status():
    # No extra model call after the limit is reached.
    ...

def test_training_and_test_groups_do_not_overlap():
    # Paraphrases and related templates stay in a single split.
    ...
```

These are test specifications; implement assertions against the actual modules. Add tests for unsupported modality, malformed model output, cancellation, SSE reconnection, source attribution, and policy artifact reload.

Use fake providers for deterministic executor tests, clearly isolated from real-model benchmarks. Run a small real-provider integration suite only when credentials and quotas allow.

## 20. Frontend behavior

Views:

- Workspace: prompt, attachments, collection, mode, run/cancel controls, answer and sources.
- Execution: actual node status, timing, selected model/tool, checks and escalation explanation.
- History: prior runs and sanitized trace export.
- Evaluation: comparable baseline metrics and workload filters.
- Policies: current version, candidate comparison, activation and rollback.

Show distinct states for initializing Laya, provider unavailable, waiting on quota, running, completed, unresolved, and failed. Disable duplicate submission while a run is being created. Preserve run identity after refresh.

All visible progress must come from backend events. Do not animate fictitious execution. Saved-run playback must be labeled as replay.

## 21. Implementation order and milestone gates

| Milestone | Deliverable | Gate |
|---|---|---|
| 1 | Local environment and Laya inference | Real prediction and GPU measurements |
| 2 | Provider adapters and core contracts | Real requests with recorded usage |
| 3 | Pilot tasks and tools | Retrieval/calculation/extraction can be scored |
| 4 | Planner and executor | Multiple valid paths execute with full traces |
| 5 | Verification, escalation, budgets | Recovery and termination tests pass |
| 6 | Initial baseline report | Measured quality and overhead |
| 7 | Routing dataset and fitted heads | Reproducible saved artifact and comparison |
| 8 | Optional fine-tuning | Memory feasibility and held-out benefit assessed |
| 9 | Local UI | Actual execution and comparisons visible |
| 10 | Final evaluation and demo | Frozen configuration and reproducible results |

Develop basic UI alongside the working backend when useful, but do not spend the early implementation budget on presentation polish. Do not make a third provider, full fine-tuning, or audio a dependency for validating the core routing experiment.

## 22. Demo and delivery

Prepare representative runs for a direct transformation, a document lookup, an invoice calculation, and a failure that triggers escalation or abstention. Demonstrate how the same budget controller governs all of them.

Show an original and adapted policy on unseen examples, followed by aggregate results. A single attractive example is not evidence of general improvement.

Deliver source code, dependency lock/configuration, Windows launcher, example environment file, dataset/split manifests, training instructions, policy artifact metadata, benchmark reports, and a recorded demo. Disclose Laya and hosted providers as third-party components.

The final claim must match the experiment: which parameters were trained, which decisions were learned, which tasks were held out, and what changed in quality, cost, and latency. If adaptation or fine-tuning does not improve the system, report that and serve the better validated policy.
