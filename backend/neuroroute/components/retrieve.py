"""Local lexical BM25 retrieval component with versioned document chunks."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from neuroroute.contracts import EvidenceItem

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


@dataclass(frozen=True)
class DocumentChunk:
    document_id: str
    chunk_id: str
    source_location: str
    document_version: str
    text: str
    title: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def chunk_text(text: str, *, max_chars: int = 700, overlap_chars: int = 100) -> list[str]:
    """Split document text cleanly on paragraph or sentence boundaries."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    while start < len(cleaned):
        end = min(len(cleaned), start + max_chars)
        if end < len(cleaned):
            split_at = cleaned.rfind("\n\n", start, end)
            if split_at <= start + max_chars // 3:
                split_at = cleaned.rfind(". ", start, end)
            if split_at <= start + max_chars // 3:
                split_at = cleaned.rfind(" ", start, end)
            if split_at > start:
                end = split_at + 1
        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(cleaned):
            break
        start = max(end - overlap_chars, start + 1)
    return chunks


class LexicalIndex:
    """In-memory BM25 index over versioned document chunks."""

    def __init__(self, chunks: list[DocumentChunk], *, collection_id: str = "default") -> None:
        self.collection_id = collection_id
        self.chunks = chunks
        self._doc_tokens: list[list[str]] = [tokenize(f"{c.title or ''} {c.text}") for c in chunks]
        self._doc_lengths: list[int] = [len(toks) for toks in self._doc_tokens]
        self._avg_dl = (sum(self._doc_lengths) / len(self._doc_lengths)) if self._doc_lengths else 1.0

        self._df: dict[str, int] = {}
        self._tf: list[dict[str, int]] = []
        for toks in self._doc_tokens:
            counts: dict[str, int] = {}
            for tok in toks:
                counts[tok] = counts.get(tok, 0) + 1
            self._tf.append(counts)
            for tok in counts:
                self._df[tok] = self._df.get(tok, 0) + 1

    def search(self, query: str, *, top_k: int = 4, k1: float = 1.5, b: float = 0.75) -> list[EvidenceItem]:
        q_tokens = tokenize(query)
        if not q_tokens or not self.chunks:
            return []

        n_docs = len(self.chunks)
        scored: list[tuple[float, int]] = []
        for idx, tf_map in enumerate(self._tf):
            dl = self._doc_lengths[idx] or 1
            score = 0.0
            for q_tok in q_tokens:
                tf = tf_map.get(q_tok, 0)
                if tf == 0:
                    continue
                df = self._df.get(q_tok, 0)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                denom = tf + k1 * (1.0 - b + b * (dl / self._avg_dl))
                score += idf * ((tf * (k1 + 1.0)) / denom)
            if score > 0.0:
                scored.append((score, idx))

        scored.sort(key=lambda pair: (-pair[0], self.chunks[pair[1]].chunk_id))
        results: list[EvidenceItem] = []
        for score, idx in scored[:top_k]:
            chunk = self.chunks[idx]
            results.append(
                EvidenceItem(
                    evidence_id=f"{chunk.document_id}:{chunk.chunk_id}",
                    source_type="document",
                    document_id=chunk.document_id,
                    chunk_id=chunk.chunk_id,
                    source_location=chunk.source_location,
                    document_version=chunk.document_version,
                    score=round(score, 4),
                    text=chunk.text,
                    metadata={"collection_id": self.collection_id, "title": chunk.title, **chunk.metadata},
                )
            )
        return results


class KnowledgeStore:
    """Loads and caches local knowledge collections from disk."""

    def __init__(self, base_dir: Path) -> None:
        self.base_dir = base_dir
        self._cache: dict[str, LexicalIndex] = {}

    def list_collections(self) -> list[str]:
        if not self.base_dir.is_dir():
            return []
        return sorted(p.name for p in self.base_dir.iterdir() if p.is_dir())

    def load_collection(self, collection_id: str) -> LexicalIndex:
        if collection_id in self._cache:
            return self._cache[collection_id]

        collection_dir = self.base_dir / collection_id
        if not collection_dir.is_dir():
            raise FileNotFoundError(f"Knowledge collection '{collection_id}' not found in {self.base_dir}.")

        chunks: list[DocumentChunk] = []
        for path in sorted(collection_dir.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(collection_dir).as_posix()
            suffix = path.suffix.lower()
            if suffix in {".md", ".txt"}:
                raw = path.read_text(encoding="utf-8")
                doc_id = path.stem
                doc_version = "v1"
                title = path.stem
                body = raw
                if raw.startswith("---"):
                    parts = raw.split("---", 2)
                    if len(parts) == 3:
                        header, body = parts[1], parts[2]
                        for line in header.splitlines():
                            if ":" in line:
                                k, _, v = line.partition(":")
                                k = k.strip().lower()
                                v = v.strip()
                                if k == "id":
                                    doc_id = v
                                elif k == "version":
                                    doc_version = v
                                elif k == "title":
                                    title = v
                for i, piece in enumerate(chunk_text(body), start=1):
                    chunks.append(
                        DocumentChunk(
                            document_id=doc_id,
                            chunk_id=f"c{i:03d}",
                            source_location=f"{rel}#chunk-{i}",
                            document_version=doc_version,
                            title=title,
                            text=piece,
                        )
                    )
            elif suffix == ".json":
                payload = json.loads(path.read_text(encoding="utf-8"))
                docs = payload if isinstance(payload, list) else [payload]
                for doc in docs:
                    doc_id = str(doc.get("document_id") or doc.get("id") or path.stem)
                    doc_version = str(doc.get("document_version") or doc.get("version") or "v1")
                    title = doc.get("title")
                    text = str(doc.get("text") or doc.get("content") or "")
                    for i, piece in enumerate(chunk_text(text), start=1):
                        chunks.append(
                            DocumentChunk(
                                document_id=doc_id,
                                chunk_id=f"c{i:03d}",
                                source_location=f"{rel}#chunk-{i}",
                                document_version=doc_version,
                                title=title,
                                text=piece,
                                metadata={
                                    k: v
                                    for k, v in doc.items()
                                    if k not in {"document_id", "id", "document_version", "version", "title", "text", "content"}
                                },
                            )
                        )
            elif suffix == ".jsonl":
                for line_no, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
                    if not raw_line.strip():
                        continue
                    doc = json.loads(raw_line)
                    doc_id = str(doc.get("document_id") or doc.get("id") or f"{path.stem}-{line_no}")
                    doc_version = str(doc.get("document_version") or doc.get("version") or "v1")
                    title = doc.get("title")
                    text = str(doc.get("text") or doc.get("content") or "")
                    for i, piece in enumerate(chunk_text(text), start=1):
                        chunks.append(
                            DocumentChunk(
                                document_id=doc_id,
                                chunk_id=f"c{i:03d}",
                                source_location=f"{rel}:L{line_no}#chunk-{i}",
                                document_version=doc_version,
                                title=title,
                                text=piece,
                            )
                        )

        index = LexicalIndex(chunks, collection_id=collection_id)
        self._cache[collection_id] = index
        return index
