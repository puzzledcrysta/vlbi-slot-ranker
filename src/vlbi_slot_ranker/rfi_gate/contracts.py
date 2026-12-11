"""Data contracts for VLBI radio-frequency interference gating and quality arbitration."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class RfiGatePolicy:
    """Thresholds controlling RFI down-weighting, quarantine, and proposal quality gates."""

    soft_rfi_pct: float = 25.0
    hard_quarantine_rfi_pct: float = 65.0
    mild_tsys_mad_z: float = 3.5
    severe_tsys_mad_z: float = 7.0
    min_attenuation_floor: float = 0.15
    min_clean_stations_per_proposal: int = 2
    max_window_quarantine_ratio: float = 0.75


@dataclass(frozen=True)
class RfiSlotVerdict:
    """RFI gate adjudication for a single VLBI slot candidate."""

    canonical_key: tuple[str, str, int, int]
    proposal_id: str
    station_code: str
    rfi_occupancy_pct: float
    tsys_robust_z: float
    severity_score: float
    attenuation: float
    decision: str
    is_quarantined: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data.pop("canonical_key", None)
        return data


@dataclass(frozen=True)
class ProposalQualityStatus:
    """Arbitration result verifying whether a proposal meets clean-baseline station count."""

    proposal_id: str
    total_active_stations: int
    clean_stations: int
    downweighted_stations: int
    quarantined_stations: int
    meets_baseline_threshold: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RfiAssessmentReport:
    """Full RFI assessment across a scheduling window."""

    verdicts_by_key: dict[tuple[str, str, int, int], RfiSlotVerdict]
    quarantined_verdicts: tuple[RfiSlotVerdict, ...]
    proposal_statuses: tuple[ProposalQualityStatus, ...]
    active_evaluated: int
    clean_count: int
    downweighted_count: int
    quarantined_count: int
    stowed_skipped: int
    quarantine_ratio: float
    tsys_median_k: float
    tsys_mad_k: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "active_evaluated": self.active_evaluated,
            "clean_count": self.clean_count,
            "downweighted_count": self.downweighted_count,
            "quarantined_count": self.quarantined_count,
            "stowed_skipped": self.stowed_skipped,
            "quarantine_ratio": float(self.quarantine_ratio),
            "tsys_median_k": float(self.tsys_median_k),
            "tsys_mad_k": float(self.tsys_mad_k),
            "quarantined_slots": [v.to_dict() for v in self.quarantined_verdicts],
            "proposal_statuses": [p.to_dict() for p in self.proposal_statuses],
        }
