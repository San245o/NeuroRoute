"""Application configuration and secret-free readiness diagnostics."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _load_dotenv(env_path: Path) -> None:
    """Populate os.environ from a local .env file without overriding existing vars."""
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


class Settings(BaseModel):
    groq_api_key: str = ""
    gemini_api_key: str = ""
    nvidia_api_key: str = ""
    tavily_api_key: str = ""
    groq_fast_model: str = ""
    gemini_fast_model: str = ""
    gemini_strong_model: str = ""
    nvidia_strong_model: str = ""
    nvidia_verifier_model: str = ""
    laya_backend: str = "vega"
    laya_checkpoint: str = ""
    database_path: Path = Field(default=PROJECT_ROOT / "runtime" / "neuroroute.sqlite")
    uploads_dir: Path = Field(default=PROJECT_ROOT / "runtime" / "uploads")
    artifacts_dir: Path = Field(default=PROJECT_ROOT / "artifacts")
    data_dir: Path = Field(default=PROJECT_ROOT / "data")
    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)
    allowed_origins: list[str] = Field(
        default_factory=lambda: [
            "http://127.0.0.1:5173",
            "http://localhost:5173",
            "http://127.0.0.1:4173",
            "http://localhost:4173",
        ]
    )

    @classmethod
    def from_env(cls, env_file: Path | None = None) -> "Settings":
        target_env = env_file or (PROJECT_ROOT / ".env")
        _load_dotenv(target_env)

        def _resolve(raw: str | None, default: Path) -> Path:
            if not raw:
                return default
            p = Path(raw)
            return p if p.is_absolute() else (PROJECT_ROOT / p)

        port_raw = os.environ.get("PORT", "8000").strip()
        try:
            port = int(port_raw)
        except ValueError:
            port = 8000

        origins_raw = os.environ.get("ALLOWED_ORIGINS", "").strip()
        extra_kwargs: dict[str, Any] = {}
        if origins_raw:
            extra_kwargs["allowed_origins"] = [
                origin.strip() for origin in origins_raw.split(",") if origin.strip()
            ]

        return cls(
            groq_api_key=os.environ.get("GROQ_API_KEY", "").strip(),
            gemini_api_key=os.environ.get("GEMINI_API_KEY", "").strip(),
            nvidia_api_key=os.environ.get("NVIDIA_API_KEY", "").strip(),
            tavily_api_key=os.environ.get("TAVILY_API_KEY", "").strip(),
            groq_fast_model=os.environ.get("GROQ_FAST_MODEL", "").strip(),
            gemini_fast_model=os.environ.get("GEMINI_FAST_MODEL", "").strip(),
            gemini_strong_model=os.environ.get("GEMINI_STRONG_MODEL", "").strip(),
            nvidia_strong_model=os.environ.get("NVIDIA_STRONG_MODEL", "").strip(),
            nvidia_verifier_model=os.environ.get("NVIDIA_VERIFIER_MODEL", "").strip(),
            laya_backend=os.environ.get("LAYA_BACKEND", "vega").strip() or "vega",
            laya_checkpoint=os.environ.get("LAYA_CHECKPOINT", "").strip(),
            database_path=_resolve(
                os.environ.get("DATABASE_PATH"),
                PROJECT_ROOT / "runtime" / "neuroroute.sqlite",
            ),
            uploads_dir=_resolve(
                os.environ.get("UPLOADS_DIR"),
                PROJECT_ROOT / "runtime" / "uploads",
            ),
            artifacts_dir=_resolve(
                os.environ.get("ARTIFACTS_DIR"),
                PROJECT_ROOT / "artifacts",
            ),
            data_dir=_resolve(
                os.environ.get("DATA_DIR"),
                PROJECT_ROOT / "data",
            ),
            host=os.environ.get("HOST", "127.0.0.1").strip() or "127.0.0.1",
            port=port,
            **extra_kwargs,
        )

    def provider_readiness(self) -> dict[str, dict[str, Any]]:
        """Return actionable provider and role status without leaking secrets."""
        groq_ready = bool(self.groq_api_key and self.groq_fast_model)
        gemini_fast_ready = bool(self.gemini_api_key and self.gemini_fast_model)
        gemini_strong_ready = bool(self.gemini_api_key and self.gemini_strong_model)
        nvidia_strong_ready = bool(self.nvidia_api_key and self.nvidia_strong_model)
        nvidia_verifier_ready = bool(self.nvidia_api_key and self.nvidia_verifier_model)
        nvidia_ready = nvidia_strong_ready or nvidia_verifier_ready

        return {
            "groq": {
                "configured": groq_ready,
                "has_api_key": bool(self.groq_api_key),
                "model": self.groq_fast_model or None,
                "missing": [
                    name
                    for name, present in (
                        ("GROQ_API_KEY", bool(self.groq_api_key)),
                        ("GROQ_FAST_MODEL", bool(self.groq_fast_model)),
                    )
                    if not present
                ],
            },
            "gemini": {
                "configured": gemini_fast_ready or gemini_strong_ready,
                "has_api_key": bool(self.gemini_api_key),
                "fast_model": self.gemini_fast_model or None,
                "strong_model": self.gemini_strong_model or None,
                "missing": [
                    name
                    for name, present in (
                        ("GEMINI_API_KEY", bool(self.gemini_api_key)),
                        (
                            "GEMINI_FAST_MODEL or GEMINI_STRONG_MODEL",
                            bool(self.gemini_fast_model or self.gemini_strong_model),
                        ),
                    )
                    if not present
                ],
            },
            "nvidia": {
                "configured": nvidia_ready,
                "has_api_key": bool(self.nvidia_api_key),
                "strong_model": self.nvidia_strong_model or None,
                "model": self.nvidia_verifier_model or None,
                "missing": [
                    name
                    for name, present in (
                        ("NVIDIA_API_KEY", bool(self.nvidia_api_key)),
                        ("NVIDIA_VERIFIER_MODEL", bool(self.nvidia_verifier_model)),
                    )
                    if not present
                ],
            },
            "tavily": {
                "configured": bool(self.tavily_api_key),
                "has_api_key": bool(self.tavily_api_key),
                "missing": [] if self.tavily_api_key else ["TAVILY_API_KEY"],
            },
            "roles": {
                "fast": {
                    "configured": groq_ready or gemini_fast_ready,
                    "provider": "groq" if groq_ready else ("gemini" if gemini_fast_ready else None),
                    "model": self.groq_fast_model if groq_ready else (self.gemini_fast_model or None),
                },
                "strong": {
                    "configured": gemini_strong_ready or nvidia_strong_ready,
                    "provider": "gemini" if gemini_strong_ready else ("nvidia" if nvidia_strong_ready else None),
                    "model": self.gemini_strong_model if gemini_strong_ready else (self.nvidia_strong_model or None),
                },
                "verifier": {
                    "configured": nvidia_verifier_ready or gemini_strong_ready or gemini_fast_ready,
                    "provider": "nvidia" if nvidia_verifier_ready else ("gemini" if (gemini_strong_ready or gemini_fast_ready) else None),
                    "model": self.nvidia_verifier_model if nvidia_verifier_ready else (self.gemini_strong_model or self.gemini_fast_model or None),
                },
            },
        }
