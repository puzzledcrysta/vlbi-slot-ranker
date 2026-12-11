"""Data contracts for VLBI schedule reconciliation, drift metrics, and hold decisions."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from vlbi_slot_ranker.array_merge.contracts import ReducedArrayStats
from vlbi_slot_ranker.dish_ingest.contracts import IngestReport
from vlbi_slot_ranker.obs_vault.contracts import CommitReceipt
from vlbi_slot_ranker.rfi_gate.contracts import RfiAssessmentReport
from vlbi_slot_ranker.window_rank.contracts import (
    ProposalPrioritySummary,
    RankedSlotAllocation,
    WeightUpdateOutcome,
)


@dataclass(frozen=True)
class ReconcilePolicy:
    """Thresholds controlling parity verification and anomalous schedule batch hold."""

    max_parity_drift: float = 1e-11
    max_weight_jump: float = 1.5
    max_quarantine_ratio: float = 0.75
    min_active_slots: int = 1


@dataclass(frozen=True)
class ReconcileReport:
    """Pre/post-update reconciliation metrics and anomalous hold adjudication."""

    batch_id: str
    base_version: str
    execution_mode: str
    parity_ok: bool
    hold_triggered: bool
    hold_reasons: tuple[str, ...]
    max_weight_drift: float
    max_grad_drift: float
    loss_drift: float
    weight_jump_norm: float
    mean_pre_post_score_shift: float
    max_pre_post_score_shift: float
    quarantine_ratio: float
    active_slots: int
    stowed_slots: int
    future_truncated_slots: int
    reconcile_digest: str

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["hold_reasons"] = list(self.hold_reasons)
        return data


@dataclass(frozen=True)
class ScheduleExecutionResult:
    """End-to-end result of ingesting, reconciling, committing, and ranking a VLBI window."""

    batch_id: str
    ingest_report: IngestReport
    rfi_report: RfiAssessmentReport
    reduced_stats: ReducedArrayStats
    update_outcome: WeightUpdateOutcome
    reconcile_report: ReconcileReport
    commit_receipt: CommitReceipt | None
    top_k_allocations: tuple[RankedSlotAllocation, ...]
    proposal_priorities: tuple[ProposalPrioritySummary, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "ingest": self.ingest_report.to_dict(),
            "rfi": self.rfi_report.to_dict(),
            "reduced": self.reduced_stats.to_dict(),
            "update": self.update_outcome.to_dict(),
            "reconcile": self.reconcile_report.to_dict(),
            "commit": self.commit_receipt.to_dict() if self.commit_receipt is not None else None,
            "top_k_allocations": [a.to_dict() for a in self.top_k_allocations],
            "proposal_priorities": [p.to_dict() for p in self.proposal_priorities],
        }
