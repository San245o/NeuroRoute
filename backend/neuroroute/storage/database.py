"""SQLite persistence for runs, ordered events, policies, evaluations, and attachments."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from neuroroute.contracts import AttachmentMetadata, RunEvent, RunResult


MIGRATIONS_DIR = Path(__file__).resolve().parent / "migrations"


class Database:
    """Thread-safe SQLite repository with WAL concurrency and foreign-key enforcement."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.apply_migrations()

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=30.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.execute("PRAGMA synchronous = NORMAL;")
            yield conn
        finally:
            conn.close()

    def apply_migrations(self) -> None:
        migration_files = sorted(MIGRATIONS_DIR.glob("*.sql"))
        with self.connection() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    filename TEXT PRIMARY KEY,
                    applied_at TEXT NOT NULL
                );
                """
            )
            applied = {
                row["filename"]
                for row in conn.execute("SELECT filename FROM schema_migrations").fetchall()
            }
            for mig in migration_files:
                if mig.name in applied:
                    continue
                sql = mig.read_text(encoding="utf-8")
                conn.executescript(sql)
                conn.execute("BEGIN")
                try:
                    conn.execute(
                        "INSERT INTO schema_migrations (filename, applied_at) VALUES (?, ?)",
                        (mig.name, datetime.now(timezone.utc).isoformat()),
                    )
                    conn.execute("COMMIT")
                except Exception:
                    if conn.in_transaction:
                        conn.execute("ROLLBACK")
                    raise

    def create_run(
        self,
        *,
        run_id: str,
        status: str,
        policy_version: str,
        configuration: dict[str, Any],
        created_at: str | None = None,
    ) -> None:
        ts = created_at or datetime.now(timezone.utc).isoformat()
        with self.connection() as conn:
            conn.execute("BEGIN")
            try:
                conn.execute(
                    """
                    INSERT INTO runs (id, created_at, status, policy_version, configuration_json, result_json)
                    VALUES (?, ?, ?, ?, ?, NULL)
                    """,
                    (run_id, ts, status, policy_version, json.dumps(configuration)),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def append_event(self, event: RunEvent) -> None:
        payload = event.model_dump(mode="json")
        with self.connection() as conn:
            conn.execute("BEGIN")
            try:
                conn.execute(
                    "INSERT INTO events (run_id, sequence, event_json) VALUES (?, ?, ?)",
                    (event.run_id, event.sequence, json.dumps(payload)),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def finish_run(self, result: RunResult) -> None:
        with self.connection() as conn:
            conn.execute("BEGIN")
            try:
                conn.execute(
                    "UPDATE runs SET status = ?, policy_version = ?, result_json = ? WHERE id = ?",
                    (
                        result.status,
                        result.policy_version,
                        json.dumps(result.model_dump(mode="json")),
                        result.run_id,
                    ),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def update_run_status(self, run_id: str, status: str) -> None:
        with self.connection() as conn:
            conn.execute("BEGIN")
            try:
                conn.execute("UPDATE runs SET status = ? WHERE id = ?", (status, run_id))
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        with self.connection() as conn:
            row = conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
            if row is None:
                return None
            return {
                "id": row["id"],
                "created_at": row["created_at"],
                "status": row["status"],
                "policy_version": row["policy_version"],
                "configuration": json.loads(row["configuration_json"]),
                "result": json.loads(row["result_json"]) if row["result_json"] else None,
            }

    def list_runs(self, *, limit: int = 25, offset: int = 0) -> tuple[list[dict[str, Any]], int]:
        with self.connection() as conn:
            total_row = conn.execute("SELECT COUNT(*) AS cnt FROM runs").fetchone()
            total = int(total_row["cnt"]) if total_row else 0
            rows = conn.execute(
                "SELECT * FROM runs ORDER BY created_at DESC LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
            items = [
                {
                    "id": row["id"],
                    "created_at": row["created_at"],
                    "status": row["status"],
                    "policy_version": row["policy_version"],
                    "configuration": json.loads(row["configuration_json"]),
                    "result": json.loads(row["result_json"]) if row["result_json"] else None,
                }
                for row in rows
            ]
            return items, total

    def get_events(self, run_id: str, *, after_sequence: int = 0) -> list[RunEvent]:
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT event_json FROM events WHERE run_id = ? AND sequence > ? ORDER BY sequence ASC",
                (run_id, after_sequence),
            ).fetchall()
            return [RunEvent.model_validate_json(row["event_json"]) for row in rows]

    def save_attachment(self, meta: AttachmentMetadata, storage_path: str) -> None:
        with self.connection() as conn:
            conn.execute("BEGIN")
            try:
                conn.execute(
                    """
                    INSERT INTO attachments (
                        id, filename, mime_type, modality, size_bytes, sha256,
                        decodable, storage_path, metadata_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        meta.id,
                        meta.filename,
                        meta.mime_type,
                        meta.modality,
                        meta.size_bytes,
                        meta.sha256,
                        1 if meta.decodable else 0,
                        storage_path,
                        json.dumps(meta.metadata),
                        meta.created_at.isoformat(),
                    ),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def get_attachment(self, attachment_id: str) -> tuple[AttachmentMetadata, Path] | None:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT * FROM attachments WHERE id = ?", (attachment_id,)
            ).fetchone()
            if row is None:
                return None
            meta = AttachmentMetadata(
                id=row["id"],
                filename=row["filename"],
                mime_type=row["mime_type"],
                modality=row["modality"],
                size_bytes=row["size_bytes"],
                sha256=row["sha256"],
                decodable=bool(row["decodable"]),
                metadata=json.loads(row["metadata_json"]),
                created_at=datetime.fromisoformat(row["created_at"]),
            )
            return meta, Path(row["storage_path"])

    def upsert_policy(
        self,
        *,
        policy_id: str,
        artifact_path: str,
        manifest: dict[str, Any],
        is_active: bool = False,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self.connection() as conn:
            conn.execute("BEGIN")
            try:
                if is_active:
                    conn.execute("UPDATE policies SET is_active = 0")
                conn.execute(
                    """
                    INSERT INTO policies (id, created_at, artifact_path, manifest_json, is_active)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(id) DO UPDATE SET
                        artifact_path = excluded.artifact_path,
                        manifest_json = excluded.manifest_json,
                        is_active = CASE WHEN excluded.is_active = 1 THEN 1 ELSE policies.is_active END
                    """,
                    (policy_id, now, artifact_path, json.dumps(manifest), 1 if is_active else 0),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def activate_policy(self, policy_id: str) -> bool:
        with self.connection() as conn:
            row = conn.execute("SELECT id FROM policies WHERE id = ?", (policy_id,)).fetchone()
            if row is None:
                return False
            conn.execute("BEGIN")
            try:
                conn.execute("UPDATE policies SET is_active = 0")
                conn.execute("UPDATE policies SET is_active = 1 WHERE id = ?", (policy_id,))
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
            return True

    def list_policies(self) -> list[dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute("SELECT * FROM policies ORDER BY created_at DESC").fetchall()
            return [
                {
                    "id": row["id"],
                    "created_at": row["created_at"],
                    "artifact_path": row["artifact_path"],
                    "manifest": json.loads(row["manifest_json"]),
                    "is_active": bool(row["is_active"]),
                }
                for row in rows
            ]

    def get_active_policy(self) -> dict[str, Any] | None:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT * FROM policies WHERE is_active = 1 LIMIT 1"
            ).fetchone()
            if row is None:
                return None
            return {
                "id": row["id"],
                "created_at": row["created_at"],
                "artifact_path": row["artifact_path"],
                "manifest": json.loads(row["manifest_json"]),
                "is_active": True,
            }

    def save_evaluation(
        self,
        *,
        eval_id: str,
        policy_id: str | None,
        dataset_version: str,
        metrics: dict[str, Any],
    ) -> None:
        with self.connection() as conn:
            conn.execute("BEGIN")
            try:
                conn.execute(
                    """
                    INSERT INTO evaluations (id, policy_id, dataset_version, metrics_json, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        eval_id,
                        policy_id,
                        dataset_version,
                        json.dumps(metrics),
                        datetime.now(timezone.utc).isoformat(),
                    ),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def list_evaluations(self) -> list[dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute("SELECT * FROM evaluations ORDER BY created_at DESC").fetchall()
            return [
                {
                    "id": row["id"],
                    "policy_id": row["policy_id"],
                    "dataset_version": row["dataset_version"],
                    "metrics": json.loads(row["metrics_json"]),
                    "created_at": row["created_at"],
                }
                for row in rows
            ]
