"""Laya router adapter supporting Vega-backed and classic checkpoints."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any, Literal

from neuroroute.components.web_search import prompt_needs_web_search
from neuroroute.contracts import AttachmentMetadata, Mode, RouteDecision, RunRequest
from neuroroute.routing.questions import INITIAL_QUESTIONS, WEB_SEARCH_QUESTION


RouterState = Literal["uninitialized", "initializing", "ready", "error"]


class LayaRouter:
    """Thread-safe wrapper around laya.Agent with explicit readiness and uncertainty mapping."""

    def __init__(
        self,
        *,
        backend: str = "vega",
        checkpoint: str = "",
        calibration_path: Path | None = None,
        device: str | None = None,
    ) -> None:
        self.backend = backend
        self.checkpoint = checkpoint
        self.calibration_path = calibration_path
        self.device = device

        self.status: RouterState = "uninitialized"
        self.error: str | None = None
        self.load_seconds: float | None = None
        self.loaded_model_id: str | None = None
        self.loaded_device: str | None = None
        self.calibrated: bool = False
        self._agent: Any = None
        self._init_lock = asyncio.Lock()

    def readiness(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "backend": self.backend,
            "checkpoint": self.checkpoint or None,
            "loaded_model_id": self.loaded_model_id,
            "device": self.loaded_device,
            "calibrated": self.calibrated,
            "calibration_path": str(self.calibration_path) if self.calibration_path else None,
            "load_seconds": round(self.load_seconds, 3) if self.load_seconds is not None else None,
            "error": self.error,
        }

    def _load_sync(self) -> None:
        import laya

        t0 = time.perf_counter()
        if self.backend == "vega":
            vegaml_arg: bool | str = self.checkpoint if self.checkpoint else True
            agent = laya.Agent(vegaml=vegaml_arg, device=self.device)
        elif self.backend == "classic":
            model_arg = self.checkpoint or "convaiinnovations/laya"
            agent = laya.Agent(model_id_or_path=model_arg, device=self.device)
        else:
            raise ValueError(f"Unsupported LAYA_BACKEND: {self.backend!r}")

        calibrated = False
        if self.calibration_path and self.calibration_path.exists():
            agent.load_calibration(str(self.calibration_path))
            calibrated = True

        self._agent = agent
        self.load_seconds = time.perf_counter() - t0
        self.loaded_model_id = getattr(agent, "model_id", None)
        self.loaded_device = str(getattr(agent, "device", self.device or "unknown"))
        self.calibrated = calibrated
        self.status = "ready"
        self.error = None

    async def ensure_ready(self) -> None:
        if self.status == "ready" and self._agent is not None:
            return
        async with self._init_lock:
            if self.status == "ready" and self._agent is not None:
                return
            self.status = "initializing"
            self.error = None
            try:
                await asyncio.to_thread(self._load_sync)
            except Exception as exc:
                self.status = "error"
                self.error = str(exc)
                raise

    def load_calibration(self, calibration_path: Path) -> None:
        if self._agent is None:
            self.calibration_path = calibration_path
            return
        self._agent.load_calibration(str(calibration_path))
        self.calibration_path = calibration_path
        self.calibrated = True

    def _predict_sync(
        self,
        state: dict[str, Any],
        questions: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        if self._agent is None:
            raise RuntimeError("Laya agent is not initialized.")
        return self._agent.predict(state, questions)

    async def decide(
        self,
        request: RunRequest,
        attachments: list[AttachmentMetadata] | None = None,
        *,
        available_capabilities: list[str] | None = None,
        policy_id: str = "laya-unadapted",
    ) -> RouteDecision:
        await self.ensure_ready()
        att_list = attachments or []
        has_images = any(a.modality == "image" for a in att_list)
        has_audio = any(a.modality == "audio" for a in att_list)

        caps = available_capabilities or ["fast", "strong", "retrieve", "calculator"]
        state = {
            "request": request.prompt,
            "available_capabilities": caps,
            "has_collection": bool(request.collection_id),
            "has_images": has_images,
            "has_audio": has_audio,
        }

        questions = dict(INITIAL_QUESTIONS)
        if "web_search" in caps:
            questions["web_search"] = WEB_SEARCH_QUESTION

        t0 = time.perf_counter()
        raw = await asyncio.to_thread(self._predict_sync, state, questions)
        predict_ms = (time.perf_counter() - t0) * 1000.0

        answers = raw.get("answers") if isinstance(raw, dict) else None
        web_available = bool(available_capabilities and "web_search" in available_capabilities)

        if not isinstance(answers, dict):
            if request.web_search is True:
                web_search = True
            elif request.web_search is False:
                web_search = False
            else:
                web_search = web_available and prompt_needs_web_search(request.prompt)
            return RouteDecision(
                model_role="strong" if request.mode == Mode.CAREFUL else "fast",
                retrieval="single" if request.collection_id else "none",
                calculator=False,
                web_search=web_search,
                image_processing=has_images,
                audio_processing=has_audio,
                verification="checks_and_model",
                needs_review=True,
                routing_details={
                    "router": "laya",
                    "backend": self.backend,
                    "policy_id": policy_id,
                    "missing_fields": ["answers"],
                    "latency_ms": round(predict_ms, 2),
                },
                explanation="Laya returned an incomplete routing response; flagged for review.",
            )

        missing_fields: list[str] = []

        def _extract_choice(key: str, allowed: tuple[str, ...], default: str) -> tuple[str, dict[str, Any]]:
            item = answers.get(key)
            if not isinstance(item, dict) or item.get("choice") not in allowed:
                missing_fields.append(key)
                return default, {}
            return str(item["choice"]), item

        model_role, role_meta = _extract_choice("model_role", ("fast", "strong"), "fast")
        retrieval, ret_meta = _extract_choice("retrieval", ("none", "single", "iterative"), "none")
        calc_choice, calc_meta = _extract_choice("calculator", ("use", "skip"), "skip")
        web_choice, _web_meta = (
            _extract_choice("web_search", ("search", "skip"), "skip")
            if "web_search" in questions
            else ("skip", {})
        )
        if request.web_search is True:
            web_search = True
        elif request.web_search is False:
            web_search = False
        else:
            web_search = web_available and (
                web_choice == "search" or prompt_needs_web_search(request.prompt)
            )

        # Do not schedule retrieval without a target collection, while preserving raw decision.
        effective_retrieval: Literal["none", "single", "iterative"] = (
            retrieval if request.collection_id else "none"  # type: ignore[assignment]
        )

        if self.backend == "vega":
            review_flags = [
                meta.get("route") != "auto" or bool(meta.get("abstain")) or bool(meta.get("unbound"))
                for meta in (role_meta, ret_meta, calc_meta)
                if meta
            ]
        else:
            # Classic checkpoint gating contract may expose confidence / abstain / gate_state.
            review_flags = [
                bool(meta.get("abstain")) or (meta.get("route") not in (None, "auto"))
                for meta in (role_meta, ret_meta, calc_meta)
                if meta
            ]

        needs_review = bool(missing_fields) or any(review_flags)

        if request.mode == Mode.FAST:
            effective_role: Literal["fast", "strong"] = "fast"
            verification: Literal["checks", "checks_and_model"] = "checks"
        elif request.mode == Mode.CAREFUL:
            effective_role = "strong"
            verification = "checks_and_model"
        else:
            effective_role = model_role  # type: ignore[assignment]
            verification = "checks_and_model" if (needs_review or effective_role == "strong") else "checks"

        summary_bits = [
            f"model_role={effective_role}",
            f"retrieval={effective_retrieval}",
            f"calculator={calc_choice == 'use'}",
            f"web_search={web_search}",
            f"verification={verification}",
        ]
        if needs_review:
            summary_bits.append("needs_review=true")

        return RouteDecision(
            model_role=effective_role,
            retrieval=effective_retrieval,
            calculator=(calc_choice == "use"),
            web_search=web_search,
            image_processing=has_images,
            audio_processing=has_audio,
            verification=verification,
            needs_review=needs_review,
            routing_details={
                "router": "laya",
                "backend": self.backend,
                "model_id": self.loaded_model_id,
                "policy_id": policy_id,
                "calibrated": raw.get("calibrated", self.calibrated),
                "latency_ms": round(predict_ms, 2),
                "usage": raw.get("usage"),
                "raw_answers": answers,
                "missing_fields": missing_fields,
            },
            explanation="Laya routed " + ", ".join(summary_bits) + ".",
        )
