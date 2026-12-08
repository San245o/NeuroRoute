"""Create group-disjoint training, calibration, validation, and test splits."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from neuroroute.routing.splits import split_by_group  # noqa: E402


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Split pilot tasks by group_id.")
    parser.add_argument(
        "--input",
        type=Path,
        default=ROOT / "data" / "development" / "pilot_tasks.jsonl",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows = [
        json.loads(line)
        for line in args.input.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    splits = split_by_group(
        rows,
        group_key="group_id",
        ratios=(0.48, 0.24, 0.14, 0.14),
        seed=args.seed,
    )

    manifest: dict[str, object] = {
        "source": str(args.input.relative_to(ROOT).as_posix()),
        "source_sha256": _sha256_text(args.input.read_text(encoding="utf-8")),
        "seed": args.seed,
        "total_tasks": len(rows),
        "splits": {},
    }

    for split_name, split_rows in splits.items():
        out_dir = ROOT / "data" / split_name
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "tasks.jsonl"
        payload = "\n".join(json.dumps(r, ensure_ascii=False) for r in split_rows) + (
            "\n" if split_rows else ""
        )
        out_path.write_text(payload, encoding="utf-8")
        groups = sorted({str(r.get("group_id")) for r in split_rows})
        manifest["splits"][split_name] = {  # type: ignore[index]
            "count": len(split_rows),
            "groups": groups,
            "sha256": _sha256_text(payload),
            "path": str(out_path.relative_to(ROOT).as_posix()),
        }
        print(f"Wrote {split_name}: {len(split_rows)} tasks ({len(groups)} groups) -> {out_path}")

    manifest_path = ROOT / "data" / "splits_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote manifest -> {manifest_path}")


if __name__ == "__main__":
    main()
