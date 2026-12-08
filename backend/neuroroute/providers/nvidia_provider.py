"""NVIDIA NIM hosted inference provider adapter."""

from __future__ import annotations

import time
from typing import Any

import httpx

from neuroroute.providers.base import (
    GenerationRequest,
    GenerationResult,
    ModelPricing,
    ProviderError,
    compute_estimated_usd,
)


def _parse_retry_after(headers: httpx.Headers) -> float | None:
    raw = headers.get("retry-after")
    if not raw:
        return None
    try:
        return max(0.0, float(raw))
    except ValueError:
        return None


class NvidiaProvider:
    name = "nvidia"

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        pricing: ModelPricing | None = None,
        supported_modalities: frozenset[str] | None = None,
        base_url: str = "https://integrate.api.nvidia.com/v1",
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.pricing = pricing
        self.supported_modalities = supported_modalities or frozenset({"text"})
        self.base_url = base_url.rstrip("/")
        self._client = client

    def _validate_request(self, request: GenerationRequest) -> None:
        if not self.api_key:
            raise ProviderError("auth_error", "NVIDIA_API_KEY is not configured.", provider=self.name, model=self.model)
        if not self.model:
            raise ProviderError("unavailable", "NVIDIA_VERIFIER_MODEL is not configured.", provider=self.name)
        for att in request.attachments:
            if att.modality not in self.supported_modalities:
                raise ProviderError(
                    "unsupported_modality",
                    f"Model '{self.model}' on provider '{self.name}' does not support modality '{att.modality}'.",
                    provider=self.name,
                    model=self.model,
                )

    async def generate(self, request: GenerationRequest) -> GenerationResult:
        self._validate_request(request)

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": request.system},
                {"role": "user", "content": request.user},
            ],
            "max_tokens": request.max_output_tokens,
            "temperature": request.temperature,
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        t0 = time.perf_counter()
        try:
            if self._client is not None:
                resp = await self._client.post(
                    f"{self.base_url}/chat/completions",
                    headers=headers,
                    json=payload,
                    timeout=request.timeout_seconds,
                )
            else:
                async with httpx.AsyncClient(timeout=request.timeout_seconds) as client:
                    resp = await client.post(
                        f"{self.base_url}/chat/completions",
                        headers=headers,
                        json=payload,
                    )
        except httpx.TimeoutException as exc:
            raise ProviderError(
                "timeout",
                f"NVIDIA request timed out after {request.timeout_seconds}s.",
                provider=self.name,
                model=self.model,
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderError(
                "unavailable",
                f"NVIDIA transport error: {exc}",
                provider=self.name,
                model=self.model,
            ) from exc

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        retry_after = _parse_retry_after(resp.headers)

        if resp.status_code in (401, 403):
            raise ProviderError("auth_error", "NVIDIA authentication failed.", provider=self.name, model=self.model, status_code=resp.status_code)
        if resp.status_code == 429:
            body_text = resp.text.lower()
            kind = "quota_exhausted" if "quota" in body_text else "rate_limited"
            raise ProviderError(
                kind,
                f"NVIDIA returned HTTP 429 ({kind}).",
                provider=self.name,
                model=self.model,
                retry_after_seconds=retry_after,
                status_code=429,
            )
        if resp.status_code >= 500:
            raise ProviderError(
                "unavailable",
                f"NVIDIA server error HTTP {resp.status_code}.",
                provider=self.name,
                model=self.model,
                status_code=resp.status_code,
            )
        if resp.status_code >= 400:
            raise ProviderError(
                "malformed_output",
                f"NVIDIA rejected request HTTP {resp.status_code}: {resp.text[:300]}",
                provider=self.name,
                model=self.model,
                status_code=resp.status_code,
            )

        try:
            data = resp.json()
            choice = data["choices"][0]
            msg = choice["message"]
            text = msg.get("content")
            if not isinstance(text, str) or not text.strip():
                if msg.get("reasoning_content"):
                    raise ValueError(
                        f"Reasoning consumed completion budget (finish_reason={choice.get('finish_reason')}); increase max_output_tokens."
                    )
                raise ValueError("Missing text content")
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise ProviderError(
                "malformed_output",
                f"Malformed NVIDIA response payload: {exc}",
                provider=self.name,
                model=self.model,
            ) from exc

        usage = data.get("usage") or {}
        in_tok = usage.get("prompt_tokens")
        out_tok = usage.get("completion_tokens")
        est_usd, pricing_ver = compute_estimated_usd(in_tok, out_tok, self.pricing)

        return GenerationResult(
            text=text,
            provider=self.name,
            model=str(data.get("model") or self.model),
            input_tokens=int(in_tok) if in_tok is not None else None,
            output_tokens=int(out_tok) if out_tok is not None else None,
            elapsed_ms=round(elapsed_ms, 2),
            finish_reason=choice.get("finish_reason"),
            estimated_usd=est_usd,
            pricing_version=pricing_ver,
        )
