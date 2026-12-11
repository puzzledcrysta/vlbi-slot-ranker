"""Data contracts and exceptions for the VLBI schedule weight vault."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

FEATURE_NAMES: tuple[str, ...] = (
    "elevation_deg", "uv_coverage_idx", "neg_pwv_mm",
    "neg_system_temp_k", "neg_slew_seconds", "clean_spectrum_ratio",
)
DEFAULT_RANKING_WEIGHTS: tuple[float, ...] = (0.32, 0.28, 0.14, 0.12, 0.08, 0.06)
DEFAULT_CALIBRATION_MEANS: tuple[float, ...] = (45.0, 0.65, 3.5, 140.0, 90.0, 0.90)
DEFAULT_CALIBRATION_SCALES: tuple[float, ...] = (18.0, 0.20, 2.0, 45.0, 50.0, 0.12)


class OptimisticLockConflictError(RuntimeError):
    """Raised when a commit targets a stale active schedule weight version."""

    def __init__(self, expected_version: str, actual_version: str) -> None:
        self.expected_version = expected_version
        self.actual_version = actual_version
        super().__init__(
            f"Optimistic lock mismatch: expected '{expected_version}', found '{actual_version}'."
        )


class BatchPayloadMismatchError(RuntimeError):
    """Raised when a known batch_id is resubmitted with altered slot payload."""

    def __init__(self, batch_id: str) -> None:
        self.batch_id = batch_id
        super().__init__(
            f"Batch '{batch_id}' was already recorded with a different slot payload; "
            "same-number schedule changes are rejected, resubmit under a new batch_id."
        )


class VaultNotFoundError(KeyError):
    """Raised when a requested version or commit record does not exist."""


@dataclass(frozen=True)
class CalibrationAnchor:
    """Version-pinned fallback calibration profile for antenna telemetry features."""

    feature_names: tuple[str, ...] = FEATURE_NAMES
    fallback_means: tuple[float, ...] = DEFAULT_CALIBRATION_MEANS
    fallback_scales: tuple[float, ...] = DEFAULT_CALIBRATION_SCALES
    variance_floor: float = 1e-12

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_names": list(self.feature_names),
            "fallback_means": [float(v) for v in self.fallback_means],
            "fallback_scales": [float(v) for v in self.fallback_scales],
            "variance_floor": float(self.variance_floor),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> CalibrationAnchor:
        return cls(
            feature_names=tuple(payload.get("feature_names", FEATURE_NAMES)),
            fallback_means=tuple(float(v) for v in payload.get("fallback_means", DEFAULT_CALIBRATION_MEANS)),
            fallback_scales=tuple(float(v) for v in payload.get("fallback_scales", DEFAULT_CALIBRATION_SCALES)),
            variance_floor=float(payload.get("variance_floor", 1e-12)),
        )


@dataclass(frozen=True)
class WeightVersionRecord:
    """Persisted ranking weight version in schedule_weight_versions."""

    version_id: str
    parent_version: str | None
    is_active: bool
    weights: tuple[float, ...]
    bias: float
    calibration: CalibrationAnchor
    step_index: int
    created_ts: int
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["weights"] = [float(w) for w in self.weights]
        data["calibration"] = self.calibration.to_dict()
        return data


@dataclass(frozen=True)
class QuarantineRecord:
    """Persisted severe-RFI station quarantine entry bound to a version."""

    version_id: str
    batch_id: str
    proposal_id: str
    station_code: str
    rfi_occupancy_pct: float
    severity_score: float
    attenuation: float
    reason: str
    recorded_ts: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> QuarantineRecord:
        return cls(
            version_id=str(payload["version_id"]),
            batch_id=str(payload["batch_id"]),
            proposal_id=str(payload["proposal_id"]),
            station_code=str(payload["station_code"]),
            rfi_occupancy_pct=float(payload["rfi_occupancy_pct"]),
            severity_score=float(payload["severity_score"]),
            attenuation=float(payload["attenuation"]),
            reason=str(payload["reason"]),
            recorded_ts=int(payload["recorded_ts"]),
        )


@dataclass(frozen=True)
class RankerSnapshot:
    """Immutable full-state snapshot enabling clean rollback isolation."""

    snapshot_id: str
    version_id: str
    weights: tuple[float, ...]
    bias: float
    calibration: CalibrationAnchor
    quarantine_entries: tuple[QuarantineRecord, ...]
    digest_hex: str
    created_ts: int


@dataclass(frozen=True)
class CommitReceipt:
    """Outcome of a schedule update or held batch log operation.

    ``status`` is the system-adjudicated usability of the batch: ``COMMITTED``
    (schedule still in effect), ``HELD`` (blocked by reconciliation, governed
    by the current version), or ``ROLLED_BACK`` (revoked by a rollback and not
    re-activatable). ``active_version`` names the schedule version in effect at
    the moment the receipt was issued or re-claimed.
    """

    batch_id: str
    base_version: str
    result_version: str
    status: str
    idempotent_replay: bool
    slot_count: int
    valid_count: int
    stowed_count: int
    digest_hex: str
    reconcile_summary: dict[str, Any] = field(default_factory=dict)
    committed_ts: int = 0
    active_version: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RollbackReceipt:
    """Outcome of an atomic rollback to a previously snapshotted version."""

    previous_version: str
    restored_version: str
    restored_step_index: int
    purged_quarantine_count: int
    restored_quarantine_count: int
    snapshot_digest_hex: str
    rolled_back_ts: int
    revoked_commit_count: int = 0
    rebased_hold_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
