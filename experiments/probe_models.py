"""Authenticated model discovery and live latency/format benchmark for Gemini & NVIDIA."""

from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from neuroroute.providers.base import GenerationRequest, ProviderError  # noqa: E402
from neuroroute.providers.gemini_provider import GeminiProvider  # noqa: E402
from neuroroute.settings import Settings  # noqa: E402


async def main() -> None:
    s = Settings.from_env()
    if s.nvidia_api_key:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(
                "https://integrate.api.nvidia.com/v1/models",
                headers={"Authorization": f"Bearer {s.nvidia_api_key}"},
            )
            if resp.status_code == 200:
                ids = [m["id"] for m in resp.json().get("data", [])]
                print(f"NVIDIA available ({len(ids)}):", ids)

    gemini_candidates = [
        "gemini-2.5-flash-lite",
        "gemini-3.5-flash-lite",
        "gemini-2.5-flash",
        "gemini-3-flash-preview",
        "gemini-3.8-flash",
    ]
    req = GenerationRequest(
        system='Return strict JSON with keys verdict and answer.',
        user="If daily meal cap is 450 INR for 3 days, total is 1350 INR. Verify and return JSON.",
        max_output_tokens=512,
        timeout_seconds=45.0,
        temperature=0.0,
    )

    if s.gemini_api_key:
        print("\n--- Gemini Candidate Benchmark (timeout=45s) ---")
        for model_id in gemini_candidates:
            prov = GeminiProvider(api_key=s.gemini_api_key, model=model_id)
            try:
                res = await prov.generate(req)
                print(
                    f"  {model_id}: {res.elapsed_ms:.0f}ms | in={res.input_tokens} out={res.output_tokens} | {res.text.strip()[:100]!r}"
                )
            except ProviderError as exc:
                print(f"  {model_id}: ERROR {exc.kind} ({exc.status_code}) -> {str(exc)[:140]}")

    nvidia_models = [
        "nvidia/nemotron-3.5-bolt-e4b",
        "nvidia/nemotron-3.5-lightning-30b-a3b",
        "nvidia/nemotron-3.5-super-vl-120b-a12b",
        "nvidia/nemotron-3-ultra-550b-a55b",
        "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
        "minimaxai/minimax-m3.1-flash",
        "moonshotai/kimi-k3.1-pro",
        "stepfun-ai/step-5-preview",
        "google/gemma-3-4b-it",
        "poolside/laguna-xs-2.1",
    ]

    if s.nvidia_api_key:
        print("\n--- NVIDIA Candidate Benchmark (max_tokens=1024, timeout=35s) ---")
        async with httpx.AsyncClient(timeout=35.0) as client:
            for model_id in nvidia_models:
                t0 = time.perf_counter()
                try:
                    resp = await client.post(
                        "https://integrate.api.nvidia.com/v1/chat/completions",
                        headers={
                            "Authorization": f"Bearer {s.nvidia_api_key}",
                            "Content-Type": "application/json",
                        },
                        json={
                            "model": model_id,
                            "messages": [
                                {
                                    "role": "system",
                                    "content": "Return strict JSON with keys verdict (pass/fail) and reason.",
                                },
                                {
                                    "role": "user",
                                    "content": "Evidence: cap is 1250 INR. Claim: cap is 2000 INR. Verify.",
                                },
                            ],
                            "max_tokens": 1024,
                            "temperature": 0.0,
                        },
                    )
                    ms = (time.perf_counter() - t0) * 1000.0
                    if resp.status_code != 200:
                        print(f"  {model_id}: HTTP {resp.status_code} ({ms:.0f}ms) -> {resp.text[:140]}")
                        continue
                    data = resp.json()
                    msg = data["choices"][0]["message"]
                    usage = data.get("usage") or {}
                    content = msg.get("content")
                    rc = msg.get("reasoning_content")
                    print(
                        f"  {model_id}: {ms:.0f}ms | in={usage.get('prompt_tokens')} out={usage.get('completion_tokens')} "
                        f"| content={(content or '')[:100]!r} | has_reasoning={bool(rc)}"
                    )
                except Exception as exc:
                    ms = (time.perf_counter() - t0) * 1000.0
                    print(f"  {model_id}: EXC ({ms:.0f}ms) -> {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    asyncio.run(main())
