"""Evaluate fixed baselines and NeuroRoute policies on a held-out task split."""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from neuroroute.api import build_providers  # noqa: E402
from neuroroute.components.retrieve import KnowledgeStore  # noqa: E402
from neuroroute.contracts import BudgetSpec, Mode, RouteDecision, RunRequest  # noqa: E402
from neuroroute.evaluation.scoring import score_task_outcome  # noqa: E402
from neuroroute.execution.events import RunEventBus  # noqa: E402
from neuroroute.execution.executor import ProviderPool, RunExecutor  # noqa: E402
from neuroroute.providers.nvidia_provider import NvidiaProvider  # noqa: E402
from neuroroute.routing.laya_router import LayaRouter  # noqa: E402
from neuroroute.routing.rule_router import RuleRouter  # noqa: E402
from neuroroute.settings import Settings  # noqa: E402
from neuroroute.storage.database import Database  # noqa: E402


class FixedPolicyRouter:
    """Deterministic baseline router for fixed-fast, fixed-strong, or simple-cascade."""

    def __init__(self, system_name: str) -> None:
        self.system_name = system_name
        self.policy_id = system_name

    def decide(self, request: RunRequest, attachments: Any = None) -> RouteDecision:
        has_col = bool(request.collection_id)
        if self.system_name == "fixed-fast":
            return RouteDecision(
                model_role="fast",
                retrieval="single" if has_col else "none",
                calculator=True,
                image_processing=False,
                audio_processing=False,
                verification="checks",
                needs_review=False,
                routing_details={"router": "fixed-fast"},
                explanation="Fixed fast baseline with retrieval/calculator available.",
            )
        if self.system_name == "fixed-strong":
            return RouteDecision(
                model_role="strong",
                retrieval="iterative" if has_col else "none",
                calculator=True,
                image_processing=False,
                audio_processing=False,
                verification="checks_and_model",
                needs_review=False,
                routing_details={"router": "fixed-strong"},
                explanation="Fixed strong baseline with retrieval/calculator/model verification.",
            )
        # simple-cascade: always start fast + checks; escalation upgrades to strong if checks fail.
        return RouteDecision(
            model_role="fast",
            retrieval="single" if has_col else "none",
            calculator=True,
            image_processing=False,
            audio_processing=False,
            verification="checks",
            needs_review=True,
            routing_details={"router": "cascade"},
            explanation="Simple cascade starting with fast role.",
        )


def _percentile(sorted_vals: list[float], p: float) -> float | None:
    if not sorted_vals:
        return None
    idx = min(len(sorted_vals) - 1, max(0, int(round((p / 100.0) * (len(sorted_vals) - 1)))))
    return round(sorted_vals[idx], 2)


async def evaluate_system(
    *,
    system: str,
    split: str,
    policy_dir: Path | None = None,
    use_nvidia_strong: bool = True,
    limit: int | None = None,
) -> dict[str, Any]:
    tasks_path = ROOT / "data" / split / "tasks.jsonl"
    tasks = [json.loads(l) for l in tasks_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if limit:
        tasks = tasks[:limit]

    settings = Settings.from_env()
    db = Database(settings.database_path)
    bus = RunEventBus(db)
    store = KnowledgeStore(settings.data_dir / "knowledge")
    providers = build_providers(settings)
    if use_nvidia_strong and settings.nvidia_api_key and settings.nvidia_strong_model:
        providers = ProviderPool(
            fast=providers.fast,
            strong=NvidiaProvider(api_key=settings.nvidia_api_key, model=settings.nvidia_strong_model),
            verifier=providers.verifier,
            strong_fallback=providers.strong,
        )

    laya_router = None
    rule_router: Any = RuleRouter()
    policy_id = system

    if system in {"fixed-fast", "fixed-strong", "cascade"}:
        rule_router = FixedPolicyRouter(system)
        policy_id = f"rule-{system}"
    elif system == "rule-baseline-v1":
        policy_id = "rule-baseline-v1"
    elif system == "laya-unadapted":
        laya_router = LayaRouter(backend=settings.laya_backend, checkpoint=settings.laya_checkpoint)
        policy_id = "laya-unadapted"
    else:
        target_dir = policy_dir or (ROOT / "artifacts" / "policies" / system)
        laya_router = LayaRouter(
            backend=settings.laya_backend,
            checkpoint=settings.laya_checkpoint,
            calibration_path=target_dir,
        )
        policy_id = system

    executor = RunExecutor(
        db=db,
        event_bus=bus,
        knowledge_store=store,
        providers=providers,
        laya_router=laya_router,
        rule_router=rule_router,
    )

    per_task: list[dict[str, Any]] = []
    latencies: list[float] = []
    routing_ms_list: list[float] = []
    total_calls = 0
    total_escalations = 0
    total_provider_failures = 0
    known_in_tokens = 0
    known_out_tokens = 0
    any_unknown_tokens = False

    for task in tasks:
        run_id = f"eval-{system}-{task['id']}-{uuid.uuid4().hex[:6]}"
        req = RunRequest(
            prompt=task["prompt"],
            collection_id=task.get("collection_id"),
            mode=Mode.BALANCED,
            budget=BudgetSpec(max_model_calls=4, max_output_tokens_total=1600, deadline_seconds=60),
            policy_id=policy_id,
        )
        db.create_run(run_id=run_id, status="running", policy_version=policy_id, configuration={})
        res = await executor.execute(run_id, req)
        scored = score_task_outcome(task, res)

        elapsed_ms = res.usage.elapsed_ms if res.usage else 0.0
        latencies.append(elapsed_ms)
        if res.decision and "latency_ms" in res.decision.routing_details:
            routing_ms_list.append(float(res.decision.routing_details["latency_ms"]))
        calls = res.budget.model_calls_used if res.budget else 0
        total_calls += calls
        total_escalations += res.escalation_count

        if res.usage and res.usage.input_tokens is not None:
            known_in_tokens += res.usage.input_tokens
        else:
            any_unknown_tokens = True
        if res.usage and res.usage.output_tokens is not None:
            known_out_tokens += res.usage.output_tokens
        else:
            any_unknown_tokens = True

        per_task.append(
            {
                "task_id": task["id"],
                "group_id": task.get("group_id"),
                "category": task.get("category"),
                "status": res.status,
                "success": scored["success"],
                "abstained": scored["abstained"],
                "accepted": scored["accepted"],
                "retrieval_recall": scored["retrieval_recall"],
                "elapsed_ms": elapsed_ms,
                "model_calls": calls,
                "escalation_count": res.escalation_count,
                "detail": scored["detail"],
            }
        )
        print(f"[{system}] {task['id']}: success={scored['success']} status={res.status} calls={calls} ms={elapsed_ms:.0f}")

    n = len(per_task)
    successes = sum(1 for r in per_task if r["success"])
    abstentions = sum(1 for r in per_task if r["abstained"])
    accepted_rows = [r for r in per_task if r["accepted"]]
    accepted_errors = sum(1 for r in accepted_rows if not r["success"])
    recalls = [r["retrieval_recall"] for r in per_task if r["retrieval_recall"] is not None]
    sorted_lat = sorted(latencies)

    report = {
        "eval_id": f"{system}-{split}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}",
        "system": system,
        "policy_id": policy_id,
        "split": split,
        "task_count": n,
        "overall_success_rate": round(successes / n, 4) if n else 0.0,
        "abstention_rate": round(abstentions / n, 4) if n else 0.0,
        "accepted_coverage": round(len(accepted_rows) / n, 4) if n else 0.0,
        "accepted_answer_error": round(accepted_errors / len(accepted_rows), 4) if accepted_rows else None,
        "mean_retrieval_recall": round(sum(recalls) / len(recalls), 4) if recalls else None,
        "mean_latency_ms": round(statistics.mean(sorted_lat), 2) if sorted_lat else None,
        "median_latency_ms": round(statistics.median(sorted_lat), 2) if sorted_lat else None,
        "p95_latency_ms": _percentile(sorted_lat, 95),
        "mean_routing_ms": round(statistics.mean(routing_ms_list), 2) if routing_ms_list else None,
        "total_model_calls": total_calls,
        "mean_model_calls": round(total_calls / n, 3) if n else 0.0,
        "total_escalations": total_escalations,
        "provider_failures": total_provider_failures,
        "input_tokens_total": None if any_unknown_tokens else known_in_tokens,
        "output_tokens_total": None if any_unknown_tokens else known_out_tokens,
        "tasks": per_task,
    }

    reports_dir = ROOT / "artifacts" / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    out_file = reports_dir / f"{report['eval_id']}.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    db.save_evaluation(
        eval_id=report["eval_id"],
        policy_id=policy_id,
        dataset_version=split,
        metrics={k: v for k, v in report.items() if k != "tasks"},
    )
    print(f"Saved report -> {out_file}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a routing policy or fixed baseline.")
    parser.add_argument("--system", required=True, help="fixed-fast, fixed-strong, cascade, rule-baseline-v1, laya-unadapted, or policy ID")
    parser.add_argument("--split", default="validation", choices=["validation", "test", "development"])
    parser.add_argument("--policy-dir", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--use-gemini-strong", action="store_true")
    args = parser.parse_args()
    asyncio.run(
        evaluate_system(
            system=args.system,
            split=args.split,
            policy_dir=args.policy_dir,
            use_nvidia_strong=not args.use_gemini_strong,
            limit=args.limit,
        )
    )


if __name__ == "__main__":
    main()
