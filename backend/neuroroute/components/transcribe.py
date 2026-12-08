"""Audio validation and transcription component."""

from __future__ import annotations

import wave
import io
from typing import Any

from neuroroute.contracts import AttachmentMetadata, EvidenceItem
from neuroroute.providers.base import AttachmentPayload, GenerationRequest, GenerationResult, Provider, ProviderError

ALLOWED_AUDIO_MIMES = frozenset(
    {"audio/wav", "audio/x-wav", "audio/mpeg", "audio/mp3", "audio/ogg", "audio/webm", "audio/flac"}
)
MAX_AUDIO_BYTES = 20 * 1024 * 1024


def validate_audio_bytes(data: bytes, mime_type: str) -> tuple[bool, dict[str, Any]]:
    """Validate audio size, MIME, and container header when WAV."""
    if mime_type not in ALLOWED_AUDIO_MIMES:
        return False, {"reason": f"Unsupported audio MIME type: {mime_type}"}
    if len(data) == 0 or len(data) > MAX_AUDIO_BYTES:
        return False, {"reason": f"Audio size {len(data)} bytes out of bounds (1..{MAX_AUDIO_BYTES})."}
    if mime_type in {"audio/wav", "audio/x-wav"}:
        try:
            with wave.open(io.BytesIO(data), "rb") as wf:
                frames = wf.getnframes()
                rate = wf.getframerate()
                duration = frames / float(rate) if rate else None
                return True, {"channels": wf.getnchannels(), "sample_rate": rate, "duration_seconds": duration}
        except wave.Error as exc:
            return False, {"reason": f"Undecodable WAV audio: {exc}"}
    return True, {"size_bytes": len(data)}


async def transcribe_audio_evidence(
    *,
    prompt: str,
    attachments: list[tuple[AttachmentMetadata, bytes]],
    provider: Provider,
    max_output_tokens: int,
    timeout_seconds: float,
) -> tuple[list[EvidenceItem], list[GenerationResult]]:
    """Transcribe audio attachments via an audio-capable provider."""
    items: list[EvidenceItem] = []
    results: list[GenerationResult] = []

    for meta, raw_bytes in attachments:
        if meta.modality != "audio" or not meta.decodable:
            raise ProviderError(
                "unsupported_modality",
                f"Attachment '{meta.id}' is not a decodable audio file.",
                provider=provider.name,
                model=provider.model,
            )

        req = GenerationRequest(
            system="Transcribe the attached audio accurately. Include timestamps if clearly audible.",
            user=f"Attachment ID: {meta.id}\nContext: {prompt}",
            max_output_tokens=max_output_tokens,
            timeout_seconds=timeout_seconds,
            temperature=0.0,
            attachments=[
                AttachmentPayload(
                    attachment_id=meta.id,
                    mime_type=meta.mime_type,
                    modality="audio",
                    data=raw_bytes,
                )
            ],
        )
        gen = await provider.generate(req)
        results.append(gen)

        items.append(
            EvidenceItem(
                evidence_id=f"audio:{meta.id}",
                source_type="audio_transcript",
                attachment_id=meta.id,
                source_location=meta.filename,
                text=gen.text.strip(),
                metadata={
                    "mime_type": meta.mime_type,
                    "provider": gen.provider,
                    "model": gen.model,
                    "audio_metadata": meta.metadata,
                },
            )
        )

    return items, results
