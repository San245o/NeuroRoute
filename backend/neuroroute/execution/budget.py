"""Thread/async-safe budget reservation and usage accounting."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass

from neuroroute.contracts import BudgetSnapshot, BudgetSpec, Usage


class BudgetExhaustedError(RuntimeError):
    """Raised when a component attempts to reserve beyond the remaining budget."""


@dataclass(frozen=True)
class BudgetReservation:
    reservation_id: int
    model_calls: int
    output_tokens: int
    estimated_usd: float | None
    reconciled: bool = False


class BudgetTracker:
    """Atomic budget reservation and reconciliation controller."""

    def __init__(self, spec: BudgetSpec, start_monotonic: float | None = None) -> None:
        self.spec = spec
        self._start = start_monotonic if start_monotonic is not None else time.monotonic()
        self._lock = asyncio.Lock()
        self._next_reservation_id = 1
        self._active_reservations: dict[int, BudgetReservation] = {}

        self.model_calls_used = 0
        self.output_tokens_used = 0
        self._input_tokens_sum = 0
        self._has_known_input_tokens = False
        self._has_unknown_input_tokens = False
        self._output_tokens_known_sum = 0
        self._has_known_output_tokens = False
        self._has_unknown_output_tokens = False
        self._estimated_usd_sum = 0.0
        self._has_known_usd = False
        self._has_unknown_usd = False
        self._pricing_versions: set[str] = set()
        self.total_elapsed_ms = 0.0

    @property
    def elapsed_seconds(self) -> float:
        return max(0.0, time.monotonic() - self._start)

    @property
    def deadline_exceeded(self) -> bool:
        return self.elapsed_seconds >= self.spec.deadline_seconds

    @property
    def model_calls_reserved(self) -> int:
        return sum(r.model_calls for r in self._active_reservations.values())

    @property
    def output_tokens_reserved(self) -> int:
        return sum(r.output_tokens for r in self._active_reservations.values())

    def remaining_seconds(self) -> float:
        return max(0.0, self.spec.deadline_seconds - self.elapsed_seconds)

    def remaining_output_tokens(self) -> int:
        return max(
            0,
            self.spec.max_output_tokens_total - (self.output_tokens_used + self.output_tokens_reserved),
        )

    def can_continue(self) -> bool:
        if self.deadline_exceeded:
            return False
        if (self.model_calls_used + self.model_calls_reserved) >= self.spec.max_model_calls:
            return False
        if (self.output_tokens_used + self.output_tokens_reserved) >= self.spec.max_output_tokens_total:
            return False
        if (
            self.spec.max_estimated_usd is not None
            and self._has_known_usd
            and self._estimated_usd_sum >= self.spec.max_estimated_usd
        ):
            return False
        return True

    async def reserve(
        self,
        *,
        model_calls: int = 0,
        output_tokens: int = 0,
        estimated_usd: float | None = None,
    ) -> BudgetReservation:
        if model_calls < 0 or output_tokens < 0:
            raise ValueError("Budget reservations must be non-negative.")

        async with self._lock:
            if self.deadline_exceeded:
                raise BudgetExhaustedError("Request deadline exceeded before dispatch.")
            if (self.model_calls_used + self.model_calls_reserved + model_calls) > self.spec.max_model_calls:
                raise BudgetExhaustedError(
                    f"Model call budget exceeded ({self.model_calls_used + self.model_calls_reserved + model_calls} > {self.spec.max_model_calls})."
                )
            if (
                self.output_tokens_used + self.output_tokens_reserved + output_tokens
            ) > self.spec.max_output_tokens_total:
                raise BudgetExhaustedError(
                    f"Output token budget exceeded ({self.output_tokens_used + self.output_tokens_reserved + output_tokens} > {self.spec.max_output_tokens_total})."
                )

            reserved_usd = sum(
                r.estimated_usd for r in self._active_reservations.values() if r.estimated_usd is not None
            )
            projected_usd = self._estimated_usd_sum + reserved_usd + (estimated_usd or 0.0)
            if self.spec.max_estimated_usd is not None and projected_usd > self.spec.max_estimated_usd:
                raise BudgetExhaustedError(
                    f"Estimated USD budget exceeded ({projected_usd:.6f} > {self.spec.max_estimated_usd:.6f})."
                )

            res = BudgetReservation(
                reservation_id=self._next_reservation_id,
                model_calls=model_calls,
                output_tokens=output_tokens,
                estimated_usd=estimated_usd,
            )
            self._next_reservation_id += 1
            self._active_reservations[res.reservation_id] = res
            return res

    async def release(self, reservation: BudgetReservation) -> None:
        async with self._lock:
            self._active_reservations.pop(reservation.reservation_id, None)

    async def record_failed_attempt(
        self,
        reservation: BudgetReservation,
        *,
        output_tokens_spent: int = 0,
    ) -> None:
        """Charge the model call of a failed attempt while freeing unused output-token reservation."""
        async with self._lock:
            self._active_reservations.pop(reservation.reservation_id, None)
            self.model_calls_used += reservation.model_calls or 1
            if output_tokens_spent > 0:
                self.output_tokens_used += output_tokens_spent

    async def reconcile(
        self,
        reservation: BudgetReservation,
        actual: Usage,
        *,
        invoked_model: bool = True,
    ) -> None:
        async with self._lock:
            self._active_reservations.pop(reservation.reservation_id, None)
            self.total_elapsed_ms += actual.elapsed_ms

            if invoked_model:
                self.model_calls_used += reservation.model_calls or 1

            if actual.input_tokens is not None:
                self._has_known_input_tokens = True
                self._input_tokens_sum += actual.input_tokens
            elif invoked_model:
                self._has_unknown_input_tokens = True

            if actual.output_tokens is not None:
                self._has_known_output_tokens = True
                self._output_tokens_known_sum += actual.output_tokens
                self.output_tokens_used += actual.output_tokens
            elif invoked_model:
                self._has_unknown_output_tokens = True
                # Keep conservative budget tracking when provider omits output tokens.
                self.output_tokens_used += reservation.output_tokens

            if actual.estimated_usd is not None:
                self._has_known_usd = True
                self._estimated_usd_sum += actual.estimated_usd
            elif invoked_model:
                self._has_unknown_usd = True

            if actual.pricing_version:
                self._pricing_versions.add(actual.pricing_version)

    def aggregate_usage(self) -> Usage:
        input_tokens: int | None
        if self._has_known_input_tokens and not self._has_unknown_input_tokens:
            input_tokens = self._input_tokens_sum
        else:
            input_tokens = None

        output_tokens: int | None
        if self._has_known_output_tokens and not self._has_unknown_output_tokens:
            output_tokens = self._output_tokens_known_sum
        else:
            output_tokens = None

        estimated_usd: float | None
        if self._has_known_usd and not self._has_unknown_usd:
            estimated_usd = round(self._estimated_usd_sum, 8)
        else:
            estimated_usd = None

        pricing_version = (
            ",".join(sorted(self._pricing_versions)) if self._pricing_versions else None
        )
        return Usage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            elapsed_ms=round(self.total_elapsed_ms, 2),
            estimated_usd=estimated_usd,
            pricing_version=pricing_version,
        )

    def snapshot(self) -> BudgetSnapshot:
        usage = self.aggregate_usage()
        return BudgetSnapshot(
            model_calls_used=self.model_calls_used,
            model_calls_reserved=self.model_calls_reserved,
            model_calls_limit=self.spec.max_model_calls,
            output_tokens_used=self.output_tokens_used,
            output_tokens_reserved=self.output_tokens_reserved,
            output_tokens_limit=self.spec.max_output_tokens_total,
            input_tokens_total=usage.input_tokens,
            estimated_usd_total=usage.estimated_usd,
            estimated_usd_limit=self.spec.max_estimated_usd,
            elapsed_seconds=round(self.elapsed_seconds, 3),
            deadline_seconds=self.spec.deadline_seconds,
        )
