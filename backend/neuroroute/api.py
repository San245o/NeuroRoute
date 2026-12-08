"""FastAPI HTTP and SSE server for NeuroRoute."""

from __future__ import annotations

import asyncio
import hashlib
import json
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import FastAPI, File, HTTPException, Header, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from neuroroute.components.extract_image import ALLOWED_IMAGE_MIMES, validate_image_bytes
from neuroroute.components.retrieve import KnowledgeStore
from neuroroute.components.transcribe import ALLOWED_AUDIO_MIMES, validate_audio_bytes
from neuroroute.contracts import AttachmentMetadata, RunRequest
from neuroroute.execution.events import RunEventBus
from neuroroute.execution.executor import ProviderPool, RunExecutor
from neuroroute.providers.gemini_provider import GeminiProvider
from neuroroute.providers.groq_provider import GroqProvider
from neuroroute.providers.nvidia_provider import NvidiaProvider
from neuroroute.routing.laya_router import LayaRouter
from neuroroute.routing.rule_router import RuleRouter
from neuroroute.settings import Settings
from neuroroute.storage.database import Database


def build_providers(settings: Settings) -> ProviderPool:
    if settings.groq_api_key and settings.groq_fast_model:
        fast = GroqProvider(api_key=settings.groq_api_key, model=settings.groq_fast_model)
    elif settings.gemini_api_key and settings.gemini_fast_model:
        fast = GeminiProvider(api_key=settings.gemini_api_key, model=settings.gemini_fast_model)
    else:
        fast = None

    nvidia_strong = (
        NvidiaProvider(api_key=settings.nvidia_api_key, model=settings.nvidia_strong_model)
        if settings.nvidia_api_key and settings.nvidia_strong_model
        else None
    )
    if settings.gemini_api_key and settings.gemini_strong_model:
        strong = GeminiProvider(api_key=settings.gemini_api_key, model=settings.gemini_strong_model)
        strong_fallback = nvidia_strong
    elif nvidia_strong is not None:
        strong = nvidia_strong
        strong_fallback = None
    else:
        strong = None
        strong_fallback = None

    verifier = (
        NvidiaProvider(api_key=settings.nvidia_api_key, model=settings.nvidia_verifier_model)
        if settings.nvidia_api_key and settings.nvidia_verifier_model
        else None
    )
    return ProviderPool(fast=fast, strong=strong, verifier=verifier, strong_fallback=strong_fallback)


class AppContainer:
    """Dependency container holding database, router, providers, and active tasks."""

    def __init__(
        self,
        *,
        settings: Settings,
        db: Database | None = None,
        providers: ProviderPool | None = None,
        laya_router: LayaRouter | None = None,
        knowledge_store: KnowledgeStore | None = None,
    ) -> None:
        self.settings = settings
        self.db = db or Database(settings.database_path)
        self.event_bus = RunEventBus(self.db)
        self.knowledge_store = knowledge_store or KnowledgeStore(settings.data_dir / "knowledge")
        self.providers = providers or build_providers(settings)
        self.laya_router = laya_router or LayaRouter(
            backend=settings.laya_backend,
            checkpoint=settings.laya_checkpoint,
        )
        self.rule_router = RuleRouter()
        self.executor = RunExecutor(
            db=self.db,
            event_bus=self.event_bus,
            knowledge_store=self.knowledge_store,
            providers=self.providers,
            laya_router=self.laya_router,
            rule_router=self.rule_router,
            tavily_api_key=settings.tavily_api_key,
        )
        self.tasks: dict[str, asyncio.Task[Any]] = {}

        # Seed default policy entries if missing so policies list is always valid.
        self.db.upsert_policy(
            policy_id=self.rule_router.policy_id,
            artifact_path="builtin:rule_router",
            manifest={"id": self.rule_router.policy_id, "backend": "rule", "promotion_decision": "baseline"},
            is_active=False,
        )
        if self.db.get_active_policy() is None:
            self.db.upsert_policy(
                policy_id="laya-unadapted",
                artifact_path=f"laya:{settings.laya_backend}",
                manifest={
                    "id": "laya-unadapted",
                    "backend": settings.laya_backend,
                    "checkpoint": settings.laya_checkpoint or "default",
                    "promotion_decision": "active_baseline",
                },
                is_active=True,
            )


def create_app(
    *,
    settings: Settings | None = None,
    container: AppContainer | None = None,
    preload_laya: bool = False,
) -> FastAPI:
    cfg = settings or Settings.from_env()
    ctx = container or AppContainer(settings=cfg)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if preload_laya:
            asyncio.create_task(ctx.laya_router.ensure_ready())
        yield
        for task in list(ctx.tasks.values()):
            if not task.done():
                task.cancel()

    app = FastAPI(title="NeuroRoute API", version="0.1.0", lifespan=lifespan)
    app.state.container = ctx

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.allowed_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "Last-Event-ID"],
    )

    @app.middleware("http")
    async def check_origin_on_mutations(request: Request, call_next: Any) -> Any:
        if request.method in {"POST", "PUT", "PATCH", "DELETE"}:
            origin = request.headers.get("origin")
            if origin and origin not in cfg.allowed_origins:
                return JSONResponse(
                    status_code=403,
                    content={"detail": f"Cross-origin state-changing request from '{origin}' is not allowed."},
                )
        return await call_next(request)

    @app.get("/api/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "service": "neuroroute"}

    @app.get("/api/readiness")
    async def readiness() -> dict[str, Any]:
        active = ctx.db.get_active_policy()
        return {
            "laya": ctx.laya_router.readiness(),
            "providers": cfg.provider_readiness(),
            "active_policy": active["id"] if active else None,
            "collections": ctx.knowledge_store.list_collections(),
        }

    @app.get("/api/collections")
    async def list_collections() -> dict[str, list[str]]:
        return {"collections": ctx.knowledge_store.list_collections()}

    @app.post("/api/attachments", status_code=201)
    async def upload_attachment(file: UploadFile = File(...)) -> AttachmentMetadata:
        raw = await file.read()
        mime_type = (file.content_type or "application/octet-stream").lower()
        filename = Path(file.filename or "upload.bin").name

        if mime_type in ALLOWED_IMAGE_MIMES:
            modality = "image"
            decodable, info = validate_image_bytes(raw, mime_type)
        elif mime_type in ALLOWED_AUDIO_MIMES:
            modality = "audio"
            decodable, info = validate_audio_bytes(raw, mime_type)
        else:
            raise HTTPException(
                status_code=415,
                detail=f"Unsupported attachment MIME type: {mime_type}",
            )

        if not decodable:
            raise HTTPException(status_code=422, detail=info.get("reason", "Invalid attachment payload."))

        att_id = uuid.uuid4().hex
        cfg.uploads_dir.mkdir(parents=True, exist_ok=True)
        suffix = Path(filename).suffix[:12]
        storage_path = cfg.uploads_dir / f"{att_id}{suffix}"
        storage_path.write_bytes(raw)

        meta = AttachmentMetadata(
            id=att_id,
            filename=filename,
            mime_type=mime_type,
            modality=modality,  # type: ignore[arg-type]
            size_bytes=len(raw),
            sha256=hashlib.sha256(raw).hexdigest(),
            decodable=True,
            metadata=info,
        )
        ctx.db.save_attachment(meta, str(storage_path))
        return meta

    @app.post("/api/runs", status_code=202)
    async def create_run(request: RunRequest) -> dict[str, Any]:
        for att_id in request.attachment_ids:
            if ctx.db.get_attachment(att_id) is None:
                raise HTTPException(status_code=404, detail=f"Attachment '{att_id}' not found.")

        if request.collection_id and request.collection_id not in ctx.knowledge_store.list_collections():
            raise HTTPException(
                status_code=404,
                detail=f"Collection '{request.collection_id}' not found.",
            )

        active_policy = ctx.db.get_active_policy()
        policy_version = request.policy_id or (active_policy["id"] if active_policy else "laya-unadapted")
        run_id = uuid.uuid4().hex
        config_snapshot = request.model_dump(mode="json")
        config_snapshot["policy_version"] = policy_version

        ctx.db.create_run(
            run_id=run_id,
            status="running",
            policy_version=policy_version,
            configuration=config_snapshot,
        )

        async def _runner() -> None:
            try:
                await ctx.executor.execute(run_id, request)
            finally:
                ctx.tasks.pop(run_id, None)

        ctx.tasks[run_id] = asyncio.create_task(_runner())
        return {"run_id": run_id, "status": "running", "policy_version": policy_version}

    @app.get("/api/runs/{run_id}")
    async def get_run(run_id: str) -> dict[str, Any]:
        row = ctx.db.get_run(run_id)
        if row is None:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
        return row

    @app.get("/api/runs/{run_id}/events")
    async def stream_run_events(
        run_id: str,
        last_event_id: str | None = Header(default=None, alias="Last-Event-ID"),
        after_sequence: int = Query(default=0, ge=0),
    ) -> StreamingResponse:
        if ctx.db.get_run(run_id) is None:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")

        resume_from = after_sequence
        if last_event_id is not None:
            try:
                resume_from = max(resume_from, int(last_event_id))
            except ValueError:
                pass

        async def _sse() -> AsyncIterator[str]:
            async for event in ctx.event_bus.stream(run_id, last_event_id=resume_from):
                payload = json.dumps(event.model_dump(mode="json"))
                yield f"id: {event.sequence}\nevent: {event.type}\ndata: {payload}\n\n"

        return StreamingResponse(
            _sse(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.post("/api/runs/{run_id}/cancel")
    async def cancel_run(run_id: str) -> dict[str, str]:
        row = ctx.db.get_run(run_id)
        if row is None:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
        if row["status"] in {"completed", "unresolved", "budget_exhausted", "failed", "cancelled"}:
            return {"run_id": run_id, "status": row["status"]}
        ctx.executor.request_cancel(run_id)
        return {"run_id": run_id, "status": "cancelling"}

    @app.get("/api/history")
    async def history(
        limit: int = Query(default=25, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
    ) -> dict[str, Any]:
        items, total = ctx.db.list_runs(limit=limit, offset=offset)
        return {"items": items, "total": total, "limit": limit, "offset": offset}

    @app.get("/api/policies")
    async def list_policies() -> dict[str, Any]:
        return {
            "policies": ctx.db.list_policies(),
            "evaluations": ctx.db.list_evaluations(),
        }

    @app.post("/api/policies/{policy_id}/activate")
    async def activate_policy(policy_id: str) -> dict[str, Any]:
        policies = {p["id"]: p for p in ctx.db.list_policies()}
        policy = policies.get(policy_id)
        if policy is None:
            raise HTTPException(status_code=404, detail=f"Policy '{policy_id}' not found.")

        artifact = policy["artifact_path"]
        if not artifact.startswith(("builtin:", "laya:")):
            artifact_path = Path(artifact)
            if not artifact_path.exists():
                raise HTTPException(
                    status_code=400,
                    detail=f"Policy artifact path '{artifact}' does not exist.",
                )
            ctx.laya_router.load_calibration(artifact_path)

        ctx.db.activate_policy(policy_id)
        return {"activated": policy_id}

    return app


app = create_app()
