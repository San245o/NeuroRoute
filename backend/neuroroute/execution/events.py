"""Ordered event persistence and live SSE pub-sub stream per run."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from typing import Any, AsyncIterator

from neuroroute.contracts import RunEvent
from neuroroute.storage.database import Database


class RunEventBus:
    """Persists monotonically sequenced run events and broadcasts to live SSE subscribers."""

    def __init__(self, db: Database) -> None:
        self._db = db
        self._sequences: dict[str, int] = {}
        self._subscribers: dict[str, set[asyncio.Queue[RunEvent | None]]] = {}
        self._closed_runs: set[str] = set()
        self._lock = asyncio.Lock()

    async def emit(
        self,
        run_id: str,
        event_type: str,
        *,
        node_id: str | None = None,
        data: dict[str, Any] | None = None,
    ) -> RunEvent:
        async with self._lock:
            next_seq = self._sequences.get(run_id, 0) + 1
            self._sequences[run_id] = next_seq
            event = RunEvent(
                run_id=run_id,
                sequence=next_seq,
                type=event_type,
                node_id=node_id,
                timestamp_utc=datetime.now(timezone.utc),
                data=data or {},
            )
            self._db.append_event(event)
            for queue in list(self._subscribers.get(run_id, ())):
                await queue.put(event)
            return event

    async def close_run(self, run_id: str) -> None:
        async with self._lock:
            self._closed_runs.add(run_id)
            for queue in list(self._subscribers.get(run_id, ())):
                await queue.put(None)

    async def stream(self, run_id: str, *, last_event_id: int = 0) -> AsyncIterator[RunEvent]:
        """Replay persisted events after last_event_id, then yield live events until closed."""
        queue: asyncio.Queue[RunEvent | None] = asyncio.Queue()
        async with self._lock:
            backlog = self._db.get_events(run_id, after_sequence=last_event_id)
            last_sent = backlog[-1].sequence if backlog else last_event_id
            run_row = self._db.get_run(run_id)
            already_terminal = (
                run_id in self._closed_runs
                or (
                    run_row is not None
                    and run_row["status"] in {"completed", "unresolved", "budget_exhausted", "failed", "cancelled"}
                )
            )
            if not already_terminal:
                self._subscribers.setdefault(run_id, set()).add(queue)

        try:
            for ev in backlog:
                yield ev
            if already_terminal:
                return
            while True:
                item = await queue.get()
                if item is None:
                    break
                if item.sequence > last_sent:
                    last_sent = item.sequence
                    yield item
        finally:
            async with self._lock:
                subs = self._subscribers.get(run_id)
                if subs is not None:
                    subs.discard(queue)
                    if not subs:
                        self._subscribers.pop(run_id, None)
