"""Version-pinned shift-invariant feature scaling with sentinel and zero-variance guards."""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Iterable, Sequence

from vlbi_slot_ranker.baseline_norm.contracts import (
    FeatureMomentAccumulator,
    FrameMomentSummary,
    NormalizedSlotFeature,
    WindowCalibrationStats,
)
from vlbi_slot_ranker.dish_ingest.contracts import AntennaSlotCandidate, IngestFrame, TaggedSlotRecord
from vlbi_slot_ranker.obs_vault.contracts import FEATURE_NAMES, CalibrationAnchor, WeightVersionRecord
from vlbi_slot_ranker.obs_vault.service import ObsVaultStore

TELEMETRY_SENTINEL_MAGNITUDE = 1e15


def _valid_range(value: float, low: float, high: float) -> bool:
    return math.isfinite(value) and low <= value <= high


def _valid_offset(value: float) -> bool:
    return math.isfinite(value) and abs(value) < TELEMETRY_SENTINEL_MAGNITUDE


def extract_raw_telemetry_features(
    slot: AntennaSlotCandidate,
) -> tuple[tuple[float | None, ...], tuple[str, ...]]:
    """Extract oriented raw features and isolate weather/receiver telemetry sentinels."""
    checks: tuple[tuple[str, bool, float], ...] = (
        ("elevation_deg", _valid_range(slot.elevation_deg, 0.0, 90.0), float(slot.elevation_deg)),
        ("uv_coverage_idx", _valid_range(slot.uv_coverage_idx, 0.0, 1.0), float(slot.uv_coverage_idx)),
        ("neg_pwv_mm", _valid_range(slot.pwv_mm, 0.0, 500.0), -float(slot.pwv_mm)),
        ("neg_system_temp_k", _valid_offset(slot.system_temp_k), -float(slot.system_temp_k)),
        ("neg_slew_seconds", _valid_offset(slot.slew_seconds), -float(slot.slew_seconds)),
        ("clean_spectrum_ratio", _valid_range(slot.rfi_occupancy_pct, 0.0, 100.0), 1.0 - float(slot.rfi_occupancy_pct) / 100.0),
    )
    values: list[float | None] = []
    sentinels: list[str] = []
    for name, ok, oriented in checks:
        if ok:
            values.append(oriented)
        else:
            values.append(None)
            sentinels.append(name)
    return tuple(values), tuple(sentinels)


def merge_frame_moments(summaries: Sequence[FrameMomentSummary], version_id: str) -> FrameMomentSummary:
    """Associatively and commutatively merge per-frame feature moments."""
    num_features = len(FEATURE_NAMES)
    acc_list = [FeatureMomentAccumulator() for _ in range(num_features)]
    active_total = stowed_total = sentinel_total = 0

    for summary in summaries:
        if summary.version_id != version_id:
            raise ValueError(f"Version mismatch while merging moments: '{version_id}' vs '{summary.version_id}'.")
        active_total += summary.active_slot_count
        stowed_total += summary.stowed_slot_count
        sentinel_total += summary.sentinel_isolation_count
        for idx in range(num_features):
            acc_list[idx] = acc_list[idx].merge(summary.feature_accumulators[idx])
    return FrameMomentSummary(version_id, tuple(acc_list), active_total, stowed_total, sentinel_total)


class BaselineNormalizer:
    """Normalizes VLBI observation slot telemetry bound to an obs_vault version."""

    def __init__(
        self, vault: ObsVaultStore | None = None, *, pinned_version: WeightVersionRecord | None = None,
    ) -> None:
        if pinned_version is not None:
            self._version = pinned_version
        elif vault is not None:
            self._version = vault.get_active_version()
        else:
            raise ValueError("BaselineNormalizer requires either vault or pinned_version.")

    @property
    def version_record(self) -> WeightVersionRecord:
        return self._version

    @property
    def calibration(self) -> CalibrationAnchor:
        return self._version.calibration

    def extract_frame_moments(self, frame: IngestFrame) -> FrameMomentSummary:
        """Compute exact shifted-pivot feature moments over active slots in one frame."""
        accumulators = [FeatureMomentAccumulator() for _ in range(len(FEATURE_NAMES))]
        active_count = stowed_count = sentinel_count = 0
        for rec in frame.records:
            if not rec.mask_active:
                stowed_count += 1
                continue
            active_count += 1
            raw_vals, sentinels = extract_raw_telemetry_features(rec.slot)
            sentinel_count += len(sentinels)
            for idx, val in enumerate(raw_vals):
                if val is not None:
                    accumulators[idx] = accumulators[idx].add_value(val)
        return FrameMomentSummary(
            self._version.version_id, tuple(accumulators), active_count, stowed_count, sentinel_count
        )

    def finalize_stats(self, summaries: Sequence[FrameMomentSummary]) -> WindowCalibrationStats:
        """Finalize exact shifted means and zero-variance-protected stds across frames."""
        merged = merge_frame_moments(summaries, self._version.version_id)
        calib = self._version.calibration
        var_floor = Fraction.from_float(max(float(calib.variance_floor), 0.0))

        exact_means: list[Fraction] = []
        float_means: list[float] = []
        stds: list[float] = []
        zero_var_names: list[str] = []

        for idx, name in enumerate(FEATURE_NAMES):
            acc = merged.feature_accumulators[idx]
            fb = calib.fallback_means[idx]
            if name in ("neg_pwv_mm", "neg_system_temp_k", "neg_slew_seconds"):
                fb = -fb
            exact_mu = acc.exact_mean(fb)
            exact_var = acc.exact_variance()
            exact_means.append(exact_mu)
            float_means.append(float(exact_mu))
            if acc.count <= 1 or exact_var <= var_floor:
                stds.append(0.0)
                zero_var_names.append(name)
            else:
                stds.append(math.sqrt(float(exact_var)))

        return WindowCalibrationStats(
            self._version.version_id, FEATURE_NAMES, tuple(exact_means), tuple(float_means),
            tuple(stds), tuple(zero_var_names), merged.active_slot_count,
            merged.stowed_slot_count, merged.sentinel_isolation_count,
        )

    def normalize_record(self, record: TaggedSlotRecord, stats: WindowCalibrationStats) -> NormalizedSlotFeature:
        """Normalize a single slot using exact shifted subtraction and zero-variance guard."""
        if stats.version_id != self._version.version_id:
            raise ValueError(f"Stats version '{stats.version_id}' mismatches '{self._version.version_id}'.")
        if not record.mask_active:
            return NormalizedSlotFeature(record, self._version.version_id, (0.0,) * len(FEATURE_NAMES), (), False)

        raw_vals, sentinels = extract_raw_telemetry_features(record.slot)
        scaled: list[float] = []
        for idx, val in enumerate(raw_vals):
            std = stats.stds[idx]
            if val is None or std <= 0.0:
                scaled.append(0.0)
                continue
            z_val = float(Fraction.from_float(val) - stats.exact_means[idx]) / std
            scaled.append(z_val if math.isfinite(z_val) else 0.0)
        return NormalizedSlotFeature(record, self._version.version_id, tuple(scaled), sentinels, True)

    def normalize_frames(
        self, frames: Sequence[IngestFrame], stats: WindowCalibrationStats | None = None,
    ) -> tuple[list[list[NormalizedSlotFeature]], WindowCalibrationStats]:
        """Normalize all frames with globally consistent window statistics."""
        resolved = stats if stats is not None else self.finalize_stats([self.extract_frame_moments(f) for f in frames])
        return [[self.normalize_record(rec, resolved) for rec in frame.records] for frame in frames], resolved

    def fit_and_normalize_records(
        self, records: Iterable[TaggedSlotRecord],
    ) -> tuple[list[NormalizedSlotFeature], WindowCalibrationStats]:
        """Convenience single-window helper for flat tagged record collections."""
        rec_tuple = tuple(records)
        active_cnt = sum(1 for r in rec_tuple if r.mask_active)
        frame = IngestFrame(0, "ALL", rec_tuple, active_cnt, len(rec_tuple) - active_cnt)
        nested, stats = self.normalize_frames([frame])
        return nested[0], stats
