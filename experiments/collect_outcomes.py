"""Collect real multi-path execution outcomes and derive routing labels."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import uuid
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
from neuroroute.settings import Settings  # noqa: E402
from neuroroute.storage.database import Database  # noqa: E402


CANDIDATE_PATHS: list[dict[str, Any]] = [
    {"path_id": "fast-none-skip", "model_role": "fast", "retrieval": "none", "calculator": False, "cost_rank": 1},
    {"path_id": "fast-single-skip", "model_role": "fast", "retrieval": "single", "calculator": False, "cost_rank": 2},
    {"path_id": "fast-single-calc", "model_role": "fast", "retrieval": "single", "calculator": True, "cost_rank": 3},
    {"path_id": "fast-none-calc", "model_role": "fast", "retrieval": "none", "calculator": True, "cost_rank": 2},
    {"path_id": "strong-single-calc", "model_role": "strong", "retrieval": "single", "calculator": True, "cost_rank": 5},
    {"path_id": "strong-iterative-calc", "model_role": "strong", "retrieval": "iterative", "calculator": True, "cost_rank": 6},
]


class StaticPathRouter:
    """Forces a fixed candidate path during outcome collection."""

    def __init__(self, path_spec: dict[str, Any], has_collection: bool) -> None:
        self.path_spec = path_spec
        self.has_collection = has_collection
        self.policy_id = f"path-{path_spec['path_id']}"

    def decide(self, request: RunRequest, attachments: Any = None) -> RouteDecision:
        retrieval = self.path_spec["retrieval"] if (self.has_collection and request.collection_id) else "none"
        return RouteDecision(
            model_role=self.path_spec["model_role"],
            retrieval=retrieval,
            calculator=bool(self.path_spec["calculator"]),
            image_processing=False,
            audio_processing=False,
            verification="checks",
            needs_review=False,
            routing_details={"router": "static_path", "path_id": self.path_spec["path_id"]},
            explanation=f"Fixed path {self.path_spec['path_id']}.",
        )


def _routing_row(task: dict[str, Any], gold: dict[str, str]) -> dict[str, Any]:
    return {
        "state": {
            "request": task["prompt"],
            "available_capabilities": ["fast", "strong", "retrieve", "calculator"],
            "has_collection": bool(task.get("collection_id")),
            "has_images": False,
            "has_audio": False,
        },
        "gold": gold,
        "task_id": task["id"],
        "group_id": task.get("group_id"),
    }


async def collect_split(
    split_name: str,
    *,
    use_nvidia_strong: bool = True,
    limit: int | None = None,
    delay_seconds: float = 1.0,
) -> None:
    tasks_path = ROOT / "data" / split_name / "tasks.jsonl"
    tasks = [json.loads(line) for line in tasks_path.read_text(encoding="utf-8").splitlines() if line.strip()]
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

    outcomes_path = ROOT / "data" / split_name / "outcomes.jsonl"
    routing_path = ROOT / "data" / split_name / "routing.jsonl"
    outcome_rows: list[dict[str, Any]] = []
    routing_rows: list[dict[str, Any]] = []

    for task in tasks:
        task_outcomes: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for spec in CANDIDATE_PATHS:
            if spec["retrieval"] != "none" and not task.get("collection_id"):
                continue
            if spec["retrieval"] == "none" and task.get("collection_id") and spec["path_id"] != "fast-none-skip":
                continue

            run_id = f"collect-{task['id']}-{spec['path_id']}-{uuid.uuid4().hex[:6]}"
            req = RunRequest(
                prompt=task["prompt"],
                collection_id=task.get("collection_id"),
                mode=Mode.BALANCED,
                budget=BudgetSpec(max_model_calls=4, max_output_tokens_total=2400, deadline_seconds=60),
                policy_id=f"rule-{spec['path_id']}",
            )
            db.create_run(run_id=run_id, status="running", policy_version=req.policy_id or "static", configuration={})
            executor = RunExecutor(
                db=db,
                event_bus=bus,
                knowledge_store=store,
                providers=providers,
                laya_router=None,
                rule_router=StaticPathRouter(spec, bool(task.get("collection_id"))),  # type: ignore[arg-type]
            )
            res = await executor.execute(run_id, req)
            if delay_seconds > 0:
                await asyncio.sleep(delay_seconds)
            scored = score_task_outcome(task, res)
            rec = {
                "task_id": task["id"],
                "group_id": task.get("group_id"),
                "path_id": spec["path_id"],
                "configuration_version": "pilot-v1",
                "success": scored["success"],
                "score": scored["score"],
                "retrieval_recall": scored["retrieval_recall"],
                "elapsed_ms": res.usage.elapsed_ms if res.usage else None,
                "input_tokens": res.usage.input_tokens if res.usage else None,
                "output_tokens": res.usage.output_tokens if res.usage else None,
                "estimated_usd": res.usage.estimated_usd if res.usage else None,
                "run_id": run_id,
                "model_role": spec["model_role"],
                "retrieval": spec["retrieval"] if task.get("collection_id") else "none",
                "calculator": "use" if spec["calculator"] else "skip",
            }
            outcome_rows.append(rec)
            task_outcomes.append((spec, rec))

        winners = [pair for pair in task_outcomes if pair[1]["success"]]
        if winners:
            winners.sort(key=lambda pair: (pair[0]["cost_rank"], pair[1]["elapsed_ms"] or 1e9))
            best = winners[0][1]
            gold = {
                "model_role": best["model_role"],
                "retrieval": best["retrieval"],
                "calculator": best["calculator"],
            }
            routing_rows.append(_routing_row(task, gold))
            print(f"[{split_name}] {task['id']}: winner={best['path_id']} -> {gold}")
        else:
            print(f"[{split_name}] {task['id']}: all candidate paths failed (no winner)")

    outcomes_path.write_text(
        "\n".join(json.dumps(r) for r in outcome_rows) + ("\n" if outcome_rows else ""),
        encoding="utf-8",
    )
    routing_path.write_text(
        "\n".join(json.dumps(r) for r in routing_rows) + ("\n" if routing_rows else ""),
        encoding="utf-8",
    )
    print(f"Saved {len(outcome_rows)} outcomes -> {outcomes_path}")
    print(f"Saved {len(routing_rows)} routing labels -> {routing_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect multi-path execution outcomes.")
    parser.add_argument("--split", choices=["training", "calibration"], default="training")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--delay-seconds", type=float, default=1.0)
    parser.add_argument("--use-gemini-strong", action="store_true")
    args = parser.parse_args()
    asyncio.run(
        collect_split(
            args.split,
            use_nvidia_strong=not args.use_gemini_strong,
            limit=args.limit,
            delay_seconds=args.delay_seconds,
        )
    )


if __name__ == "__main__":
    main()
