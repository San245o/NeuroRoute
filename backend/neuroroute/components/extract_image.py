"""Image validation and structured extraction component."""

from __future__ import annotations

import io
import json
from typing import Any

from PIL import Image, UnidentifiedImageError

from neuroroute.contracts import AttachmentMetadata, EvidenceItem
from neuroroute.providers.base import AttachmentPayload, GenerationRequest, GenerationResult, Provider, ProviderError

ALLOWED_IMAGE_MIMES = frozenset({"image/png", "image/jpeg", "image/webp", "image/gif"})
MAX_IMAGE_BYTES = 10 * 1024 * 1024


def validate_image_bytes(data: bytes, mime_type: str) -> tuple[bool, dict[str, Any]]:
    """Validate image size, MIME, and decodability via Pillow."""
    if mime_type not in ALLOWED_IMAGE_MIMES:
        return False, {"reason": f"Unsupported image MIME type: {mime_type}"}
    if len(data) == 0 or len(data) > MAX_IMAGE_BYTES:
        return False, {"reason": f"Image size {len(data)} bytes out of bounds (1..{MAX_IMAGE_BYTES})."}
    try:
        with Image.open(io.BytesIO(data)) as img:
            img.verify()
        with Image.open(io.BytesIO(data)) as img2:
            width, height = img2.size
            fmt = img2.format
        return True, {"width": width, "height": height, "format": fmt}
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return False, {"reason": f"Undecodable image: {exc}"}


async def extract_image_evidence(
    *,
    prompt: str,
    attachments: list[tuple[AttachmentMetadata, bytes]],
    provider: Provider,
    max_output_tokens: int,
    timeout_seconds: float,
) -> tuple[list[EvidenceItem], list[GenerationResult]]:
    """Run structured extraction for image attachments via a multimodal-capable provider."""
    items: list[EvidenceItem] = []
    results: list[GenerationResult] = []

    for meta, raw_bytes in attachments:
        if meta.modality != "image" or not meta.decodable:
            raise ProviderError(
                "unsupported_modality",
                f"Attachment '{meta.id}' is not a decodable image.",
                provider=provider.name,
                model=provider.model,
            )

        req = GenerationRequest(
            system=(
                "Extract factual observations, visible text, and numerical line items from the image. "
                "Respond with concise JSON containing keys: summary, extracted_text, key_values."
            ),
            user=f"Attachment ID: {meta.id}\nUser request context: {prompt}",
            max_output_tokens=max_output_tokens,
            timeout_seconds=timeout_seconds,
            temperature=0.0,
            attachments=[
                AttachmentPayload(
                    attachment_id=meta.id,
                    mime_type=meta.mime_type,
                    modality="image",
                    data=raw_bytes,
                )
            ],
        )
        gen = await provider.generate(req)
        results.append(gen)

        parsed: dict[str, Any]
        try:
            cleaned = gen.text.strip()
            if cleaned.startswith("```"):
                cleaned = cleaned.strip("`")
                if cleaned.startswith("json"):
                    cleaned = cleaned[4:].strip()
            loaded = json.loads(cleaned)
            parsed = loaded if isinstance(loaded, dict) else {"summary": gen.text}
        except Exception:
            parsed = {"summary": gen.text}

        items.append(
            EvidenceItem(
                evidence_id=f"image:{meta.id}",
                source_type="image_extraction",
                attachment_id=meta.id,
                source_location=meta.filename,
                text=json.dumps(parsed, ensure_ascii=False),
                metadata={
                    "mime_type": meta.mime_type,
                    "provider": gen.provider,
                    "model": gen.model,
                    "structured": parsed,
                },
            )
        )

    return items, results
