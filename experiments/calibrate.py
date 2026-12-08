"""Evaluate calibration coverage, abstention rate, and ECE on calibration rows."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import laya

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from neuroroute.routing.questions import INITIAL_QUESTIONS  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate router calibration metrics.")
    parser.add_argument("--policy-dir", type=Path, default=None)
    parser.add_argument(
        "--data",
        type=Path,
        default=ROOT / "data" / "calibration" / "routing.jsonl",
    )
    args = parser.parse_args()

    rows = [json.loads(l) for l in args.data.read_text(encoding="utf-8").splitlines() if l.strip()]
    agent = laya.Agent(vegaml=True)
    if args.policy_dir:
        agent.load_calibration(str(args.policy_dir))

    stats: dict[str, dict[str, Any]] = {
        q: {"total": 0, "correct": 0, "auto": 0, "auto_correct": 0, "set_covered": 0, "abstain": 0}
        for q in INITIAL_QUESTIONS
    }

    for row in rows:
        pred = agent.predict(row["state"], INITIAL_QUESTIONS)
        gold = row["gold"]
        for q, item in pred["answers"].items():
            if q not in stats or q not in gold:
                continue
            s = stats[q]
            s["total"] += 1
            hit = item["choice"] == gold[q]
            if hit:
                s["correct"] += 1
            if item.get("route") == "auto":
                s["auto"] += 1
                if hit:
                    s["auto_correct"] += 1
            if gold[q] in (item.get("prediction_set") or []):
                s["set_covered"] += 1
            if item.get("abstain"):
                s["abstain"] += 1

    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
