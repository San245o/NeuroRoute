"""Provider abstraction, pricing lookup, and typed provider error taxonomy."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Protocol


ProviderErrorKind = Literal[
    "auth_error",
    "quota_exhausted",
    "rate_limited",
    "timeout",
    "malformed_output",
    "unsupported_modality",
    "unavailable",
]


class ProviderError(RuntimeError):
    """Structured error raised by hosted or local model providers."""

    def __init__(
        self,
        kind: ProviderErrorKind,
        message: str,
        *,
        provider: str,
        model: str | None = None,
        retry_after_seconds: float | None = None,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.kind = kind
        self.provider = provider
        self.model = model
        self.retry_after_seconds = retry_after_seconds
        self.status_code = status_code


@dataclass(frozen=True)
class ModelPricing:
    input_per_1m_usd: float
    output_per_1m_usd: float
    pricing_version: str


@dataclass(frozen=True)
class AttachmentPayload:
    attachment_id: str
    mime_type: str
    modality: Literal["image", "audio", "document", "unknown"]
    data: bytes


@dataclass
class GenerationRequest:
    system: str
    user: str
    max_output_tokens: int
    timeout_seconds: float
    temperature: float = 0.2
    attachments: list[AttachmentPayload] = field(default_factory=list)


@dataclass
class GenerationResult:
    text: str
    provider: str
    model: str
    input_tokens: int | None
    output_tokens: int | None
    elapsed_ms: float
    finish_reason: str | None
    estimated_usd: float | None = None
    pricing_version: str | None = None


class Provider(Protocol):
    name: str
    model: str
    supported_modalities: frozenset[str]

    async def generate(self, request: GenerationRequest) -> GenerationResult:
        ...


def compute_estimated_usd(
    input_tokens: int | None,
    output_tokens: int | None,
    pricing: ModelPricing | None,
) -> tuple[float | None, str | None]:
    """Return (estimated_usd, pricing_version), preserving None when data is missing."""
    if pricing is None or input_tokens is None or output_tokens is None:
        return None, (pricing.pricing_version if pricing else None)
    cost = (
        (input_tokens / 1_000_000.0) * pricing.input_per_1m_usd
        + (output_tokens / 1_000_000.0) * pricing.output_per_1m_usd
    )
    return round(cost, 8), pricing.pricing_version
