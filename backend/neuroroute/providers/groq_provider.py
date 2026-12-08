"""Groq hosted inference provider adapter."""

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


class GroqProvider:
    name = "groq"

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        pricing: ModelPricing | None = None,
        supported_modalities: frozenset[str] | None = None,
        base_url: str = "https://api.groq.com/openai/v1",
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
            raise ProviderError("auth_error", "GROQ_API_KEY is not configured.", provider=self.name, model=self.model)
        if not self.model:
            raise ProviderError("unavailable", "GROQ_FAST_MODEL is not configured.", provider=self.name)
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
            raise ProviderError("auth_error", "GROQ_API_KEY is not configured.", provider=self.name)
        headers = {"Authorization": f"Bearer {self.api_key}"}
        async with (self._client or httpx.AsyncClient(timeout=timeout_seconds)) as client:
            resp = await client.get(f"{self.base_url}/models", headers=headers, timeout=timeout_seconds)
        if resp.status_code in (401, 403):
            raise ProviderError("auth_error", "Groq authentication failed.", provider=self.name, status_code=resp.status_code)
        resp.raise_for_status()
        data = resp.json()
        return sorted(str(item["id"]) for item in data.get("data", []) if "id" in item)

    async def generate(self, request: GenerationRequest) -> GenerationResult:
        self._validate_request(request)

        user_content: str | list[dict[str, Any]]
        if not request.attachments:
            user_content = request.user
        else:
            parts: list[dict[str, Any]] = [{"type": "text", "text": request.user}]
            for att in request.attachments:
                b64 = base64.b64encode(att.data).decode("ascii")
                parts.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{att.mime_type};base64,{b64}"},
                    }
                )
            user_content = parts

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": request.system},
                {"role": "user", "content": user_content},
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
                f"Groq request timed out after {request.timeout_seconds}s.",
                provider=self.name,
                model=self.model,
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderError(
                "unavailable",
                f"Groq transport error: {exc}",
                provider=self.name,
                model=self.model,
            ) from exc

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        retry_after = _parse_retry_after(resp.headers)

        if resp.status_code in (401, 403):
            raise ProviderError("auth_error", "Groq authentication failed.", provider=self.name, model=self.model, status_code=resp.status_code)
        if resp.status_code == 429:
            body_text = resp.text.lower()
            kind = "quota_exhausted" if "quota" in body_text else "rate_limited"
            raise ProviderError(
                kind,
                f"Groq returned HTTP 429 ({kind}).",
                provider=self.name,
                model=self.model,
                retry_after_seconds=retry_after,
                status_code=429,
            )
        if resp.status_code >= 500:
            raise ProviderError(
                "unavailable",
                f"Groq server error HTTP {resp.status_code}.",
                provider=self.name,
                model=self.model,
                status_code=resp.status_code,
            )
        if resp.status_code >= 400:
            raise ProviderError(
                "malformed_output",
                f"Groq rejected request HTTP {resp.status_code}: {resp.text[:300]}",
                provider=self.name,
                model=self.model,
                status_code=resp.status_code,
            )

        try:
            data = resp.json()
            choice = data["choices"][0]
            text = choice["message"]["content"]
            if not isinstance(text, str):
                raise ValueError("Missing text content")
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise ProviderError(
                "malformed_output",
                f"Malformed Groq response payload: {exc}",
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
