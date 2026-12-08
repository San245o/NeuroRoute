"""Fit per-question Laya/Vega heads, save policy artifact, and validate reload."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import laya

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from neuroroute.routing.policy import PolicyManifest, file_sha256, save_manifest  # noqa: E402
from neuroroute.routing.questions import INITIAL_QUESTIONS, questions_hash  # noqa: E402
from neuroroute.settings import Settings  # noqa: E402
from neuroroute.storage.database import Database  # noqa: E402


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit Laya Vega per-question routing heads.")
    parser.add_argument(
        "--train",
        type=Path,
        default=ROOT / "data" / "training" / "routing.jsonl",
    )
    parser.add_argument(
        "--calibration",
        type=Path,
        default=ROOT / "data" / "calibration" / "routing.jsonl",
    )
    parser.add_argument("--policy-id", default="laya-heads-v1")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_rows = _load_jsonl(args.train)
    cal_rows = _load_jsonl(args.calibration) if args.calibration.is_file() else None

    agent = laya.Agent(vegaml=True)
    if cal_rows and len(cal_rows) >= laya.VegaAgent.MIN_CALIBRATION_ROWS:
        report = agent.fit(
            train_rows,
            questions=INITIAL_QUESTIONS,
            folds=args.folds,
            calibrate=True,
            calibration_rows=cal_rows,
        )
    else:
        report = agent.fit(
            train_rows,
            questions=INITIAL_QUESTIONS,
            folds=args.folds,
            calibrate=True,
        )

    out_dir = ROOT / "artifacts" / "policies" / args.policy_id
    out_dir.mkdir(parents=True, exist_ok=True)
    save_info = agent.save_calibration(str(out_dir))
    print("Saved calibration:", save_info)
    print("Serving heads:", report.get("serving"), "Kept heads:", report.get("kept"))

    # Verify fresh reload & repeat prediction
    sample_state = train_rows[0]["state"]
    pred_before = agent.predict(sample_state, INITIAL_QUESTIONS)
    fresh = laya.Agent(vegaml=True)
    reload_info = fresh.load_calibration(str(out_dir))
    pred_after = fresh.predict(sample_state, INITIAL_QUESTIONS)
    print("Reload verified:", reload_info.get("verified"))

    for qid in INITIAL_QUESTIONS:
        c_before = pred_before["answers"][qid]["choice"]
        c_after = pred_after["answers"][qid]["choice"]
        if c_before != c_after:
            raise RuntimeError(f"Reload mismatch on {qid}: {c_before} != {c_after}")

    manifest = PolicyManifest(
        id=args.policy_id,
        backend="vega",
        checkpoint=str(getattr(agent, "model_id", "nandakishorm/vega-U")),
        questions_hash=questions_hash(INITIAL_QUESTIONS),
        training_dataset_hash=file_sha256(args.train),
        calibration_dataset_hash=file_sha256(args.calibration) if args.calibration.is_file() else None,
        random_seed=args.seed,
        metrics={"fit_report": report, "reload_verified": True},
        promotion_decision="candidate",
    )
    manifest_path = save_manifest(manifest, out_dir)
    print("Saved NeuroRoute manifest:", manifest_path)

    settings = Settings.from_env()
    db = Database(settings.database_path)
    db.upsert_policy(
        policy_id=args.policy_id,
        artifact_path=str(out_dir),
        manifest=manifest.model_dump(mode="json"),
        is_active=False,
    )
    print(f"Registered policy '{args.policy_id}' in {settings.database_path}")


if __name__ == "__main__":
    main()
