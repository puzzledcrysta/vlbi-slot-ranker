"""Data contracts for VLBI ranking weight updates and Top-K slot allocation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class RankingUpdateConfig:
    """Hyperparameters for clipped, decayed ranking gradient updates."""

    base_lr: float = 0.08
    lr_decay: float = 0.05
    l2_reg: float = 1e-3
    max_grad_norm: float = 2.0
    min_param_value: float = -5.0
    max_param_value: float = 5.0
    score_tie_precision: int = 12


@dataclass(frozen=True)
class WeightUpdateOutcome:
    """Result of one clipped, learning-rate-decayed ranking weight update."""

    base_version: str
    step_index: int
    effective_lr: float
    raw_grad_norm: float
    clipped_grad_norm: float
    was_clipped: bool
    previous_weights: tuple[float, ...]
    previous_bias: float
    updated_weights: tuple[float, ...]
    updated_bias: float
    weight_jump_norm: float

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["previous_weights"] = [float(w) for w in self.previous_weights]
        data["updated_weights"] = [float(w) for w in self.updated_weights]
        return data


@dataclass(frozen=True)
class RankedSlotAllocation:
    """Single observation slot assigned a rank in deterministic Top-K allocation."""

    rank: int
    proposal_id: str
    station_code: str
    window_ts: int
    raw_score: float
    attenuation: float
    priority_score: float
    science_merit_score: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ProposalPrioritySummary:
    """Exact weighted priority aggregation per VLBI observing proposal."""

    proposal_id: str
    station_count: int
    mean_priority_score: float
    max_slot_score: float
    meets_baseline_threshold: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
