"""Data contracts for version-pinned shift-invariant VLBI feature normalization."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from vlbi_slot_ranker.dish_ingest.contracts import TaggedSlotRecord


@dataclass(frozen=True)
class FeatureMomentAccumulator:
    """Exact rational shifted-pivot first and second moment accumulator for one feature."""

    count: int = 0
    pivot: Fraction | None = None
    shifted_sum: Fraction = Fraction(0)
    shifted_sq_sum: Fraction = Fraction(0)

    def add_value(self, value: float) -> FeatureMomentAccumulator:
        exact = Fraction.from_float(float(value))
        if self.count == 0 or self.pivot is None:
            return FeatureMomentAccumulator(
                count=1,
                pivot=exact,
                shifted_sum=Fraction(0),
                shifted_sq_sum=Fraction(0),
            )
        delta = exact - self.pivot
        return FeatureMomentAccumulator(
            count=self.count + 1,
            pivot=self.pivot,
            shifted_sum=self.shifted_sum + delta,
            shifted_sq_sum=self.shifted_sq_sum + delta * delta,
        )

    def merge(self, other: FeatureMomentAccumulator) -> FeatureMomentAccumulator:
        if other.count == 0 or other.pivot is None:
            return self
        if self.count == 0 or self.pivot is None:
            return other
        # Deterministic pivot choice (minimum pivot) keeps internal representation canonical.
        if other.pivot < self.pivot:
            base, extra = other, self
        else:
            base, extra = self, other
        assert base.pivot is not None and extra.pivot is not None
        shift = extra.pivot - base.pivot
        new_count = base.count + extra.count
        new_sum = base.shifted_sum + extra.shifted_sum + extra.count * shift
        new_sq = (
            base.shifted_sq_sum
            + extra.shifted_sq_sum
            + 2 * shift * extra.shifted_sum
            + extra.count * shift * shift
        )
        return FeatureMomentAccumulator(
            count=new_count,
            pivot=base.pivot,
            shifted_sum=new_sum,
            shifted_sq_sum=new_sq,
        )

    def exact_mean(self, fallback: float) -> Fraction:
        if self.count == 0 or self.pivot is None:
            return Fraction.from_float(float(fallback))
        return self.pivot + (self.shifted_sum / self.count)

    def exact_variance(self) -> Fraction:
        if self.count <= 1 or self.pivot is None:
            return Fraction(0)
        mean_shift = self.shifted_sum / self.count
        var = (self.shifted_sq_sum / self.count) - (mean_shift * mean_shift)
        return var if var > 0 else Fraction(0)


@dataclass(frozen=True)
class FrameMomentSummary:
    """Per-frame feature moments across all 6 VLBI ranking telemetry channels."""

    version_id: str
    feature_accumulators: tuple[FeatureMomentAccumulator, ...]
    active_slot_count: int
    stowed_slot_count: int
    sentinel_isolation_count: int


@dataclass(frozen=True)
class WindowCalibrationStats:
    """Finalized window normalization statistics pinned to an obs_vault version."""

    version_id: str
    feature_names: tuple[str, ...]
    exact_means: tuple[Fraction, ...]
    means: tuple[float, ...]
    stds: tuple[float, ...]
    zero_variance_features: tuple[str, ...]
    active_slot_count: int
    stowed_slot_count: int
    sentinel_isolation_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "version_id": self.version_id,
            "feature_names": list(self.feature_names),
            "means": [float(v) for v in self.means],
            "stds": [float(v) for v in self.stds],
            "zero_variance_features": list(self.zero_variance_features),
            "active_slot_count": self.active_slot_count,
            "stowed_slot_count": self.stowed_slot_count,
            "sentinel_isolation_count": self.sentinel_isolation_count,
        }


@dataclass(frozen=True)
class NormalizedSlotFeature:
    """Normalized feature vector for a single tagged VLBI slot candidate."""

    record: TaggedSlotRecord
    version_id: str
    features: tuple[float, ...]
    sentinel_fields: tuple[str, ...]
    is_active: bool
