"""Severe RFI outlier detection, smooth attenuation, and baseline quality arbitration."""

from __future__ import annotations

import math
from collections import defaultdict
from fractions import Fraction
from typing import Sequence

from vlbi_slot_ranker.baseline_norm.contracts import NormalizedSlotFeature
from vlbi_slot_ranker.rfi_gate.contracts import (
    ProposalQualityStatus,
    RfiAssessmentReport,
    RfiGatePolicy,
    RfiSlotVerdict,
)

MAD_CONSISTENCY_SCALE = 1.4826
MAD_FLOOR = 1e-6


def _exact_median(sorted_values: Sequence[Fraction]) -> Fraction:
    n = len(sorted_values)
    if n == 0:
        return Fraction(0)
    mid = n // 2
    if n % 2 == 1:
        return sorted_values[mid]
    return (sorted_values[mid - 1] + sorted_values[mid]) / 2


def compute_exact_median_and_mad(values: Sequence[float]) -> tuple[Fraction, Fraction]:
    """Compute order-invariant exact median and MAD over finite floating-point telemetry."""
    exact_vals = sorted(Fraction.from_float(float(v)) for v in values if math.isfinite(v))
    if not exact_vals:
        return Fraction(0), Fraction(0)
    med = _exact_median(exact_vals)
    abs_devs = sorted(abs(v - med) for v in exact_vals)
    mad = _exact_median(abs_devs)
    return med, mad


class RfiGateArbiter:
    """Evaluates VLBI station RFI occupancy and receiver temperature anomalies."""

    def __init__(self, policy: RfiGatePolicy | None = None) -> None:
        self._policy = policy or RfiGatePolicy()
        if self._policy.soft_rfi_pct >= self._policy.hard_quarantine_rfi_pct:
            raise ValueError("soft_rfi_pct must be strictly less than hard_quarantine_rfi_pct.")
        if self._policy.mild_tsys_mad_z >= self._policy.severe_tsys_mad_z:
            raise ValueError("mild_tsys_mad_z must be strictly less than severe_tsys_mad_z.")

    @property
    def policy(self) -> RfiGatePolicy:
        return self._policy

    def _compute_attenuation(self, rfi_pct: float, tsys_z: float) -> tuple[float, str, bool, str]:
        p = self._policy
        if not math.isfinite(rfi_pct) or rfi_pct < 0.0 or rfi_pct > 100.0:
            return 0.0, "QUARANTINED", True, "invalid_rfi_telemetry"

        if rfi_pct >= p.hard_quarantine_rfi_pct:
            return 0.0, "QUARANTINED", True, f"severe_rfi_occupancy_{rfi_pct:.1f}pct"

        if tsys_z >= p.severe_tsys_mad_z:
            return 0.0, "QUARANTINED", True, f"extreme_tsys_outlier_z_{tsys_z:.2f}"

        rfi_factor = 1.0
        reasons: list[str] = []
        if rfi_pct >= p.soft_rfi_pct:
            span = p.hard_quarantine_rfi_pct - p.soft_rfi_pct
            frac = min(max((rfi_pct - p.soft_rfi_pct) / span, 0.0), 1.0)
            rfi_factor = max(p.min_attenuation_floor, 1.0 - frac * (1.0 - p.min_attenuation_floor))
            reasons.append(f"elevated_rfi_{rfi_pct:.1f}pct")

        tsys_factor = 1.0
        if tsys_z >= p.mild_tsys_mad_z:
            span_z = p.severe_tsys_mad_z - p.mild_tsys_mad_z
            frac_z = min(max((tsys_z - p.mild_tsys_mad_z) / span_z, 0.0), 1.0)
            tsys_factor = max(p.min_attenuation_floor, 1.0 - frac_z * (1.0 - p.min_attenuation_floor))
            reasons.append(f"elevated_tsys_z_{tsys_z:.2f}")

        attenuation = min(rfi_factor, tsys_factor)
        if reasons:
            return attenuation, "DOWNWEIGHTED", False, "+".join(reasons)
        return 1.0, "CLEAN", False, "nominal_spectrum"

    def evaluate_window(
        self,
        normalized_frames: Sequence[Sequence[NormalizedSlotFeature]],
    ) -> RfiAssessmentReport:
        """Assess RFI and Tsys outliers deterministically across all frames in a window."""
        flat_items: list[NormalizedSlotFeature] = [
            item for frame in normalized_frames for item in frame
        ]
        active_tsys: list[float] = []
        for item in flat_items:
            if not item.is_active:
                continue
            if "neg_system_temp_k" in item.sentinel_fields:
                continue
            if math.isfinite(item.record.slot.system_temp_k):
                active_tsys.append(item.record.slot.system_temp_k)

        exact_med, exact_mad = compute_exact_median_and_mad(active_tsys)
        mad_float = float(exact_mad)
        robust_denom = mad_float * MAD_CONSISTENCY_SCALE if mad_float > MAD_FLOOR else 0.0

        verdicts_by_key: dict[tuple[str, str, int, int], RfiSlotVerdict] = {}
        quarantined_list: list[RfiSlotVerdict] = []
        proposal_buckets: dict[str, dict[str, int]] = defaultdict(
            lambda: {"total": 0, "clean": 0, "down": 0, "quar": 0}
        )

        active_evaluated = 0
        clean_count = 0
        downweighted_count = 0
        quarantined_count = 0
        stowed_skipped = 0

        # Canonical sorting guarantees identical verdict ordering regardless of arrival order.
        for item in sorted(flat_items, key=lambda x: x.record.canonical_key):
            slot = item.record.slot
            key = item.record.canonical_key
            if not item.is_active:
                stowed_skipped += 1
                verdicts_by_key[key] = RfiSlotVerdict(
                    canonical_key=key,
                    proposal_id=slot.proposal_id,
                    station_code=slot.station_code,
                    rfi_occupancy_pct=float(slot.rfi_occupancy_pct),
                    tsys_robust_z=0.0,
                    severity_score=0.0,
                    attenuation=0.0,
                    decision="STOWED_SKIP",
                    is_quarantined=False,
                    reason="stowed_dish_excluded",
                )
                continue

            active_evaluated += 1
            if robust_denom > 0.0 and "neg_system_temp_k" not in item.sentinel_fields:
                dev = abs(float(Fraction.from_float(float(slot.system_temp_k)) - exact_med))
                tsys_z = dev / robust_denom
            else:
                tsys_z = 0.0

            attenuation, decision, is_quarantined, reason = self._compute_attenuation(
                slot.rfi_occupancy_pct,
                tsys_z,
            )
            rfi_component = (
                min(max(slot.rfi_occupancy_pct / max(self._policy.hard_quarantine_rfi_pct, 1.0), 0.0), 2.0)
                if math.isfinite(slot.rfi_occupancy_pct)
                else 2.0
            )
            z_component = min(tsys_z / max(self._policy.severe_tsys_mad_z, 1.0), 2.0)
            severity = max(rfi_component, z_component)

            verdict = RfiSlotVerdict(
                canonical_key=key,
                proposal_id=slot.proposal_id,
                station_code=slot.station_code,
                rfi_occupancy_pct=float(slot.rfi_occupancy_pct) if math.isfinite(slot.rfi_occupancy_pct) else 100.0,
                tsys_robust_z=tsys_z,
                severity_score=severity,
                attenuation=attenuation,
                decision=decision,
                is_quarantined=is_quarantined,
                reason=reason,
            )
            verdicts_by_key[key] = verdict

            bucket = proposal_buckets[slot.proposal_id]
            bucket["total"] += 1
            if is_quarantined:
                quarantined_count += 1
                bucket["quar"] += 1
                quarantined_list.append(verdict)
            elif decision == "DOWNWEIGHTED":
                downweighted_count += 1
                bucket["down"] += 1
            else:
                clean_count += 1
                bucket["clean"] += 1

        proposal_statuses = tuple(
            ProposalQualityStatus(
                proposal_id=pid,
                total_active_stations=counts["total"],
                clean_stations=counts["clean"],
                downweighted_stations=counts["down"],
                quarantined_stations=counts["quar"],
                meets_baseline_threshold=(
                    (counts["clean"] + counts["down"]) >= self._policy.min_clean_stations_per_proposal
                ),
            )
            for pid, counts in sorted(proposal_buckets.items())
        )
        quarantine_ratio = (quarantined_count / active_evaluated) if active_evaluated > 0 else 0.0

        return RfiAssessmentReport(
            verdicts_by_key=verdicts_by_key,
            quarantined_verdicts=tuple(quarantined_list),
            proposal_statuses=proposal_statuses,
            active_evaluated=active_evaluated,
            clean_count=clean_count,
            downweighted_count=downweighted_count,
            quarantined_count=quarantined_count,
            stowed_skipped=stowed_skipped,
            quarantine_ratio=quarantine_ratio,
            tsys_median_k=float(exact_med),
            tsys_mad_k=mad_float,
        )
