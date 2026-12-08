"""Compare evaluation reports with paired bootstrap confidence intervals."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any


def paired_bootstrap_diff(
    a_vals: list[float],
    b_vals: list[float],
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    if len(a_vals) != len(b_vals) or not a_vals:
        raise ValueError("Paired bootstrap requires equal non-empty lists.")
    rng = random.Random(seed)
    n = len(a_vals)
    diffs: list[float] = []
    for _ in range(n_boot):
        idxs = [rng.randrange(n) for _ in range(n)]
        mean_a = sum(a_vals[i] for i in idxs) / n
        mean_b = sum(b_vals[i] for i in idxs) / n
        diffs.append(mean_b - mean_a)
    diffs.sort()
    observed = (sum(b_vals) / n) - (sum(a_vals) / n)
    return {
        "mean_diff_b_minus_a": round(observed, 4),
        "ci_95_low": round(diffs[int(0.025 * n_boot)], 4),
        "ci_95_high": round(diffs[int(0.975 * n_boot)], 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare two NeuroRoute evaluation reports.")
    parser.add_argument("baseline_report", type=Path)
    parser.add_argument("candidate_report", type=Path)
    parser.add_argument("--min-quality-delta", type=float, default=-0.02)
    args = parser.parse_args()

    rep_a: dict[str, Any] = json.loads(args.baseline_report.read_text(encoding="utf-8"))
    rep_b: dict[str, Any] = json.loads(args.candidate_report.read_text(encoding="utf-8"))

    tasks_a = {t["task_id"]: t for t in rep_a["tasks"]}
    tasks_b = {t["task_id"]: t for t in rep_b["tasks"]}
    shared_ids = sorted(set(tasks_a) & set(tasks_b))

    success_a = [1.0 if tasks_a[tid]["success"] else 0.0 for tid in shared_ids]
    success_b = [1.0 if tasks_b[tid]["success"] else 0.0 for tid in shared_ids]
    calls_a = [float(tasks_a[tid]["model_calls"]) for tid in shared_ids]
    calls_b = [float(tasks_b[tid]["model_calls"]) for tid in shared_ids]
    lat_a = [float(tasks_a[tid]["elapsed_ms"]) for tid in shared_ids]
    lat_b = [float(tasks_b[tid]["elapsed_ms"]) for tid in shared_ids]

    succ_ci = paired_bootstrap_diff(success_a, success_b)
    calls_ci = paired_bootstrap_diff(calls_a, calls_b)
    lat_ci = paired_bootstrap_diff(lat_a, lat_b)

    promote = (
        succ_ci["mean_diff_b_minus_a"] >= args.min_quality_delta
        and (calls_ci["mean_diff_b_minus_a"] < 0 or lat_ci["mean_diff_b_minus_a"] < 0)
    )

    summary = {
        "baseline": rep_a["system"],
        "candidate": rep_b["system"],
        "shared_tasks": len(shared_ids),
        "success_diff": succ_ci,
        "model_calls_diff": calls_ci,
        "latency_ms_diff": lat_ci,
        "promotion_recommendation": "promote" if promote else "reject",
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
