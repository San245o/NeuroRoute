"""Core typed contracts for NeuroRoute requests, routing, planning, execution, and results."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


class Mode(str, Enum):
    FAST = "fast"
    BALANCED = "balanced"
    CAREFUL = "careful"


class BudgetSpec(BaseModel):
    max_model_calls: int = Field(default=3, ge=1, le=10)
    max_output_tokens_total: int = Field(default=1600, ge=64)
    deadline_seconds: float = Field(default=45.0, gt=0, le=300)
    max_estimated_usd: float | None = Field(default=None, ge=0)


class RunRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=20000)
    attachment_ids: list[str] = Field(default_factory=list)
    collection_id: str | None = None
    web_search: bool | None = None
    mode: Mode = Mode.BALANCED
    budget: BudgetSpec = Field(default_factory=BudgetSpec)
    policy_id: str | None = None


class AttachmentMetadata(BaseModel):
    id: str
    filename: str
    mime_type: str
    modality: Literal["image", "audio", "document", "unknown"]
    size_bytes: int = Field(ge=0)
    sha256: str
    decodable: bool = True
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class RouteDecision(BaseModel):
    model_role: Literal["fast", "strong"]
    retrieval: Literal["none", "single", "iterative"]
    calculator: bool
    web_search: bool = False
    image_processing: bool
    audio_processing: bool
    verification: Literal["checks", "checks_and_model"]
    needs_review: bool
    routing_details: dict[str, Any] = Field(default_factory=dict)
    explanation: str


class PlanNode(BaseModel):
    id: str
    component: str
    depends_on: list[str] = Field(default_factory=list)
    parameters: dict[str, Any] = Field(default_factory=dict)


class ExecutionPlan(BaseModel):
    version: int = Field(default=1, ge=1)
    nodes: list[PlanNode] = Field(default_factory=list)
    revision_reason: str | None = None


class Usage(BaseModel):
    input_tokens: int | None = None
    output_tokens: int | None = None
    elapsed_ms: float = Field(ge=0)
    estimated_usd: float | None = None
    pricing_version: str | None = None


class BudgetSnapshot(BaseModel):
    model_calls_used: int = 0
    model_calls_reserved: int = 0
    model_calls_limit: int
    output_tokens_used: int = 0
    output_tokens_reserved: int = 0
    output_tokens_limit: int
    input_tokens_total: int | None = None
    estimated_usd_total: float | None = None
    estimated_usd_limit: float | None = None
    elapsed_seconds: float = 0.0
    deadline_seconds: float


class EvidenceItem(BaseModel):
    evidence_id: str
    source_type: Literal["document", "calculation", "image_extraction", "audio_transcript", "web"]
    text: str
    document_id: str | None = None
    chunk_id: str | None = None
    source_location: str | None = None
    document_version: str | None = None
    score: float | None = None
    attachment_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class CheckResult(BaseModel):
    name: str
    outcome: Literal["pass", "fail", "unknown"]
    detail: str
    evidence_ids: list[str] = Field(default_factory=list)


class NodeExecutionRecord(BaseModel):
    node_id: str
    component: str
    status: Literal["completed", "failed", "skipped"]
    started_at: datetime
    finished_at: datetime
    usage: Usage
    provider: str | None = None
    model: str | None = None
    output_summary: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None


RunStatusLiteral = Literal[
    "completed",
    "unresolved",
    "budget_exhausted",
    "failed",
    "cancelled",
]


class RunResult(BaseModel):
    run_id: str
    status: RunStatusLiteral
    answer: str | None = None
    checks: list[CheckResult] = Field(default_factory=list)
    evidence: list[EvidenceItem] = Field(default_factory=list)
    decision: RouteDecision | None = None
    plans: list[ExecutionPlan] = Field(default_factory=list)
    node_records: list[NodeExecutionRecord] = Field(default_factory=list)
    usage: Usage | None = None
    budget: BudgetSnapshot | None = None
    policy_version: str
    escalation_count: int = 0
    error: str | None = None


class RunEvent(BaseModel):
    run_id: str
    sequence: int = Field(ge=1)
    type: str
    node_id: str | None = None
    timestamp_utc: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    data: dict[str, Any] = Field(default_factory=dict)
