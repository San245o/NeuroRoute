"""Google Gemini hosted inference provider adapter."""

from __future__ import annotations

import base64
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


class GeminiProvider:
    name = "gemini"

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        pricing: ModelPricing | None = None,
        supported_modalities: frozenset[str] | None = None,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.pricing = pricing
        self.supported_modalities = supported_modalities or frozenset({"text", "image", "audio"})
        self.base_url = base_url.rstrip("/")
        self._client = client

    def _validate_request(self, request: GenerationRequest) -> None:
        if not self.api_key:
            raise ProviderError("auth_error", "GEMINI_API_KEY is not configured.", provider=self.name, model=self.model)
        if not self.model:
            raise ProviderError("unavailable", "GEMINI_STRONG_MODEL is not configured.", provider=self.name)
        for att in request.attachments:
            if att.modality not in self.supported_modalities:
                raise ProviderError(
                    "unsupported_modality",
                    f"Model '{self.model}' on provider '{self.name}' does not support modality '{att.modality}'.",
                    provider=self.name,
                    model=self.model,
                )

    async def list_models(self, timeout_seconds: float = 10.0) -> list[str]:
        if not self.api_key:
            raise ProviderError("auth_error", "GEMINI_API_KEY is not configured.", provider=self.name)
        url = f"{self.base_url}/models"
        headers = {"x-goog-api-key": self.api_key}
        async with (self._client or httpx.AsyncClient(timeout=timeout_seconds)) as client:
            resp = await client.get(url, headers=headers, timeout=timeout_seconds)
        if resp.status_code in (401, 403):
            raise ProviderError("auth_error", "Gemini authentication failed.", provider=self.name, status_code=resp.status_code)
        resp.raise_for_status()
        data = resp.json()
        return sorted(
            str(m["name"]).removeprefix("models/")
            for m in data.get("models", [])
            if "name" in m
        )

    async def generate(self, request: GenerationRequest) -> GenerationResult:
        self._validate_request(request)

        parts: list[dict[str, Any]] = [{"text": request.user}]
        for att in request.attachments:
            parts.append(
                {
                    "inline_data": {
                        "mime_type": att.mime_type,
                        "data": base64.b64encode(att.data).decode("ascii"),
                    }
                }
            )

        payload: dict[str, Any] = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {
                "maxOutputTokens": request.max_output_tokens,
                "temperature": request.temperature,
            },
        }
        if request.system.strip():
            payload["system_instruction"] = {"parts": [{"text": request.system}]}

        model_name = self.model.removeprefix("models/")
        url = f"{self.base_url}/models/{model_name}:generateContent"
        headers = {
            "x-goog-api-key": self.api_key,
            "Content-Type": "application/json",
        }

        t0 = time.perf_counter()
        try:
            if self._client is not None:
                resp = await self._client.post(
                    url,
                    headers=headers,
                    json=payload,
                    timeout=request.timeout_seconds,
                )
            else:
                async with httpx.AsyncClient(timeout=request.timeout_seconds) as client:
                    resp = await client.post(url, headers=headers, json=payload)
        except httpx.TimeoutException as exc:
            raise ProviderError(
                "timeout",
                f"Gemini request timed out after {request.timeout_seconds}s.",
                provider=self.name,
                model=self.model,
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderError(
                "unavailable",
                f"Gemini transport error: {exc}",
                provider=self.name,
                model=self.model,
            ) from exc

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        retry_after = _parse_retry_after(resp.headers)

        if resp.status_code in (401, 403):
            raise ProviderError("auth_error", "Gemini authentication failed.", provider=self.name, model=self.model, status_code=resp.status_code)
        if resp.status_code == 429:
            body_text = resp.text.lower()
            kind = "quota_exhausted" if "quota" in body_text else "rate_limited"
            raise ProviderError(
                kind,
                f"Gemini returned HTTP 429 ({kind}).",
                provider=self.name,
                model=self.model,
                retry_after_seconds=retry_after,
                status_code=429,
            )
        if resp.status_code >= 500:
            raise ProviderError(
                "unavailable",
                f"Gemini server error HTTP {resp.status_code}.",
                provider=self.name,
                model=self.model,
                status_code=resp.status_code,
            )
        if resp.status_code >= 400:
            raise ProviderError(
                "malformed_output",
                f"Gemini rejected request HTTP {resp.status_code}: {resp.text[:300]}",
                provider=self.name,
                model=self.model,
                status_code=resp.status_code,
            )

        try:
            data = resp.json()
            candidate = data["candidates"][0]
            cand_parts = candidate["content"]["parts"]
            text = "".join(str(p.get("text", "")) for p in cand_parts)
            if not text:
                raise ValueError("Empty text in Gemini candidate")
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise ProviderError(
                "malformed_output",
                f"Malformed Gemini response payload: {exc}",
                provider=self.name,
                model=self.model,
            ) from exc

        usage = data.get("usageMetadata") or {}
        in_tok = usage.get("promptTokenCount")
        out_tok = usage.get("candidatesTokenCount")
        est_usd, pricing_ver = compute_estimated_usd(in_tok, out_tok, self.pricing)

        return GenerationResult(
            text=text,
            provider=self.name,
            model=model_name,
            input_tokens=int(in_tok) if in_tok is not None else None,
            output_tokens=int(out_tok) if out_tok is not None else None,
            elapsed_ms=round(elapsed_ms, 2),
            finish_reason=candidate.get("finishReason"),
            estimated_usd=est_usd,
            pricing_version=pricing_ver,
        )
