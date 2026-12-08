"""Group-preserving dataset splitting to prevent paraphrase or template leakage."""

from __future__ import annotations

import random
from typing import Any


def split_by_group(
    records: list[dict[str, Any]],
    *,
    group_key: str = "group_id",
    ratios: tuple[float, float, float, float] = (0.5, 0.15, 0.15, 0.2),
    seed: int = 42,
) -> dict[str, list[dict[str, Any]]]:
    """Split records into train, calibration, validation, and test without splitting groups."""
    if len(ratios) != 4 or abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError("Ratios must be a 4-tuple summing to 1.0.")

    grouped: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        gid = str(rec.get(group_key) or rec.get("id"))
        grouped.setdefault(gid, []).append(rec)

    group_ids = sorted(grouped.keys())
    rng = random.Random(seed)
    rng.shuffle(group_ids)

    n = len(group_ids)
    n_train = max(1, round(n * ratios[0])) if n >= 4 else max(1, n)
    n_cal = max(1, round(n * ratios[1])) if n >= 4 else 0
    n_val = max(1, round(n * ratios[2])) if n >= 4 else 0

    train_ids = group_ids[:n_train]
    cal_ids = group_ids[n_train : n_train + n_cal]
    val_ids = group_ids[n_train + n_cal : n_train + n_cal + n_val]
    test_ids = group_ids[n_train + n_cal + n_val :]

    # Ensure test gets at least one group when >= 4 groups exist.
    if n >= 4 and not test_ids and len(train_ids) > 1:
        test_ids.append(train_ids.pop())

    def _collect(ids: list[str]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for gid in ids:
            out.extend(grouped[gid])
        return out

    return {
        "training": _collect(train_ids),
        "calibration": _collect(cal_ids),
        "validation": _collect(val_ids),
        "test": _collect(test_ids),
    }
