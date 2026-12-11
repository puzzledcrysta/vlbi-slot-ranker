"""Data contracts for VLBI station observation slot micro-batch ingestion."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class AntennaSlotCandidate:
    """Single radio-dish observation time-slot candidate from a VLBI station."""

    proposal_id: str
    station_code: str
    elevation_deg: float
    uv_coverage_idx: float
    pwv_mm: float
    system_temp_k: float
    slew_seconds: float
    rfi_occupancy_pct: float
    science_merit_score: float
    station_weight: float
    is_stowed_slot: bool
    window_ts: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> AntennaSlotCandidate:
        return cls(
            proposal_id=str(payload["proposal_id"]),
            station_code=str(payload["station_code"]).upper(),
            elevation_deg=float(payload["elevation_deg"]),
            uv_coverage_idx=float(payload["uv_coverage_idx"]),
            pwv_mm=float(payload["pwv_mm"]),
            system_temp_k=float(payload["system_temp_k"]),
            slew_seconds=float(payload["slew_seconds"]),
            rfi_occupancy_pct=float(payload["rfi_occupancy_pct"]),
            science_merit_score=float(payload["science_merit_score"]),
            station_weight=float(payload.get("station_weight", 1.0)),
            is_stowed_slot=bool(payload.get("is_stowed_slot", False)),
            window_ts=int(payload["window_ts"]),
        )


@dataclass(frozen=True)
class TaggedSlotRecord:
    """Candidate record enriched with deterministic ingestion mask metadata."""

    slot: AntennaSlotCandidate
    canonical_key: tuple[str, str, int, int]
    mask_active: bool
    exclusion_reason: str | None = None


@dataclass(frozen=True)
class IngestPolicy:
    """Controls schedule-window cutoff, micro-batch slicing, and fixed-width padding."""

    cutoff_ts: int | None = None
    micro_batch_size: int = 8
    pad_to_fixed_width: bool = False
    allow_zero_weight_active: bool = False


@dataclass(frozen=True)
class IngestFrame:
    """Fixed or variable micro-batch slice ready for normalization and sharding."""

    frame_index: int
    station_shard: str
    records: tuple[TaggedSlotRecord, ...]
    active_count: int
    stowed_count: int


@dataclass(frozen=True)
class IngestReport:
    """Summary of slot ingestion, future-window truncation, and stowed masking."""

    total_received: int
    accepted_active: int
    stowed_masked: int
    future_truncated: int
    synthetic_padded: int
    frame_count: int
    cutoff_ts: int | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
