"""Policy manifest persistence, validation, and promotion helpers."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from neuroroute.routing.questions import questions_hash


class PolicyManifest(BaseModel):
    id: str
    backend: str
    checkpoint: str
    questions_hash: str = Field(default_factory=questions_hash)
    training_dataset_hash: str | None = None
    calibration_dataset_hash: str | None = None
    validation_dataset_hash: str | None = None
    provider_configuration_hash: str | None = None
    random_seed: int = 42
    metrics: dict[str, Any] = Field(default_factory=dict)
    promotion_decision: str = "pending"
    promotion_reason: str | None = None
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


def file_sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def save_manifest(manifest: PolicyManifest, policy_dir: Path) -> Path:
    policy_dir.mkdir(parents=True, exist_ok=True)
    target = policy_dir / "neuroroute_manifest.json"
    target.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return target


def load_manifest(policy_dir: Path) -> PolicyManifest:
    target = policy_dir / "neuroroute_manifest.json"
    return PolicyManifest.model_validate_json(target.read_text(encoding="utf-8"))
