"""Data contracts for VLBI 5-mode parity verification, fault replay, and memory benchmarks."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ModeParitySnapshot:
    """Captured numerical outputs for a single execution mode in 5-mode parity replay."""

    mode_name: str
    mean_loss: float
    updated_weights: tuple[float, ...]
    updated_bias: float
    reduction_digest: str
    top_k_keys: tuple[tuple[str, str, int], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode_name": self.mode_name,
            "mean_loss": float(self.mean_loss),
            "updated_weights": [float(w) for w in self.updated_weights],
            "updated_bias": float(self.updated_bias),
            "reduction_digest": self.reduction_digest,
            "top_k_keys": [[k[0], k[1], k[2]] for k in self.top_k_keys],
        }


@dataclass(frozen=True)
class FiveModeParityReport:
    """Comparison of single-slot, micro-batch, full-window, shuffled, and station-sharded runs."""

    seed: int
    total_candidates: int
    active_candidates: int
    all_modes_bit_exact: bool
    max_weight_delta: float
    max_loss_delta: float
    top_k_order_identical: bool
    modes: tuple[ModeParitySnapshot, ...]

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["modes"] = [m.to_dict() for m in self.modes]
        return data


@dataclass(frozen=True)
class FaultReplayReport:
    """Outcome of optimistic-lock conflict, idempotency, anomalous hold, and rollback replay."""

    optimistic_lock_rejected: bool
    idempotent_replay_verified: bool
    anomalous_hold_verified: bool
    rollback_clean_state_verified: bool
    post_rollback_quarantine_count: int
    restored_digest_matches: bool
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class StreamingBenchReport:
    """Linear O(N) throughput and bounded-memory tracemalloc benchmark metrics."""

    total_items: int
    batch_count: int
    items_per_batch: int
    elapsed_ms: float
    slots_per_sec: float
    peak_memory_kib: float
    current_memory_kib: float
    final_version: str
    bounded_memory_ok: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_items": self.total_items,
            "batch_count": self.batch_count,
            "items_per_batch": self.items_per_batch,
            "elapsed_ms": round(float(self.elapsed_ms), 3),
            "slots_per_sec": round(float(self.slots_per_sec), 2),
            "peak_memory_kib": round(float(self.peak_memory_kib), 2),
            "current_memory_kib": round(float(self.current_memory_kib), 2),
            "final_version": self.final_version,
            "bounded_memory_ok": self.bounded_memory_ok,
        }


@dataclass(frozen=True)
class ConcurrentRollbackStressReport:
    """Concurrent commit/hold/re-claim/rollback stress metrics and guard verdicts.

    The stress run must preserve the vault invariants under rollback pressure
    (usable receipts always point at the live chain, holds follow the version in
    effect, revoked batches never re-activate) while staying within the existing
    elapsed-time and peak-memory envelopes.
    """

    workers: int
    rounds: int
    committed_count: int
    held_count: int
    revoked_commit_count: int
    rebased_hold_count: int
    rollback_count: int
    conflict_count: int
    reclaim_count: int
    error_count: int
    chain_integrity_ok: bool
    state_integrity_ok: bool
    revoked_reclaim_blocked: bool
    elapsed_ms: float
    peak_memory_kib: float
    memory_limit_kib: float
    elapsed_limit_ms: float
    within_limits: bool
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["elapsed_ms"] = round(float(self.elapsed_ms), 3)
        data["peak_memory_kib"] = round(float(self.peak_memory_kib), 2)
        return data
