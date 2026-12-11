"""Deterministic exact-precision multi-station candidate feature and gradient reducer."""

from __future__ import annotations

import hashlib
import json
import math
from fractions import Fraction
from typing import Iterable, Mapping, Sequence

from vlbi_slot_ranker.array_merge.contracts import (
    ReducedArrayStats,
    ShardGradientAccumulator,
)
from vlbi_slot_ranker.baseline_norm.contracts import NormalizedSlotFeature
from vlbi_slot_ranker.rfi_gate.contracts import RfiAssessmentReport, RfiSlotVerdict


def compute_reduction_digest(
    version_id: str,
    mean_loss: float,
    mean_bias_grad: float,
    mean_feature_grads: Sequence[float],
    canonical_keys: Sequence[tuple[str, str, int, int]],
) -> str:
    """Compute a bit-stable SHA-256 digest of finalized reduction outputs and keys."""
    payload = {
        "version_id": version_id,
        "mean_loss": repr(float(mean_loss)),
        "mean_bias_grad": repr(float(mean_bias_grad)),
        "mean_feature_grads": [repr(float(g)) for g in mean_feature_grads],
        "keys": [[k[0], k[1], k[2], k[3]] for k in sorted(canonical_keys)],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class ArrayMergeReducer:
    """Reduces normalized VLBI slots across frames or station shards with 5-mode parity."""

    def __init__(self, version_id: str, weights: Sequence[float], bias: float) -> None:
        if not weights:
            raise ValueError("weights must be non-empty.")
        self._version_id = version_id
        self._feature_dim = len(weights)
        self._exact_weights = tuple(Fraction.from_float(float(w)) for w in weights)
        self._exact_bias = Fraction.from_float(float(bias))

    @property
    def version_id(self) -> str:
        return self._version_id

    @property
    def feature_dim(self) -> int:
        return self._feature_dim

    def reduce_frame(
        self,
        normalized_records: Sequence[NormalizedSlotFeature],
        verdicts_by_key: Mapping[tuple[str, str, int, int], RfiSlotVerdict] | None = None,
    ) -> ShardGradientAccumulator:
        """Accumulate exact rational feature sums, loss, and ranking gradients for one frame."""
        active_count = 0
        stowed_count = 0
        quarantined_count = 0
        weight_sum = Fraction(0)
        weighted_loss_sum = Fraction(0)
        bias_grad_sum = Fraction(0)
        feat_grad_sums = [Fraction(0) for _ in range(self._feature_dim)]
        feat_val_sums = [Fraction(0) for _ in range(self._feature_dim)]
        keys: list[tuple[str, str, int, int]] = []

        # Sort records canonically inside each frame for deterministic traversal.
        ordered = sorted(normalized_records, key=lambda item: item.record.canonical_key)
        for item in ordered:
            if item.version_id != self._version_id:
                raise ValueError(
                    f"Normalized feature version '{item.version_id}' mismatches reducer "
                    f"version '{self._version_id}'."
                )
            if not item.is_active:
                stowed_count += 1
                continue

            key = item.record.canonical_key
            attenuation = 1.0
            if verdicts_by_key is not None and key in verdicts_by_key:
                verdict = verdicts_by_key[key]
                if verdict.is_quarantined or verdict.attenuation <= 0.0:
                    quarantined_count += 1
                    continue
                attenuation = verdict.attenuation

            slot = item.record.slot
            if not math.isfinite(slot.station_weight) or slot.station_weight <= 0.0:
                stowed_count += 1
                continue
            if not math.isfinite(slot.science_merit_score):
                stowed_count += 1
                continue

            eff_w = Fraction.from_float(float(slot.station_weight)) * Fraction.from_float(
                float(attenuation)
            )
            if eff_w <= 0:
                continue

            exact_feats = tuple(Fraction.from_float(float(v)) for v in item.features)
            if len(exact_feats) != self._feature_dim:
                raise ValueError(
                    f"Expected {self._feature_dim} features, got {len(exact_feats)}."
                )

            pred = self._exact_bias
            for w_j, x_j in zip(self._exact_weights, exact_feats):
                pred += w_j * x_j

            target = Fraction.from_float(float(slot.science_merit_score))
            residual = pred - target
            two_w_err = 2 * eff_w * residual

            active_count += 1
            keys.append(key)
            weight_sum += eff_w
            weighted_loss_sum += eff_w * residual * residual
            bias_grad_sum += two_w_err

            for j, x_j in enumerate(exact_feats):
                feat_grad_sums[j] += two_w_err * x_j
                feat_val_sums[j] += eff_w * x_j

        return ShardGradientAccumulator(
            version_id=self._version_id,
            feature_dim=self._feature_dim,
            active_count=active_count,
            stowed_count=stowed_count,
            quarantined_count=quarantined_count,
            weight_sum=weight_sum,
            weighted_loss_sum=weighted_loss_sum,
            bias_grad_sum=bias_grad_sum,
            feature_grad_sums=tuple(feat_grad_sums),
            feature_value_sums=tuple(feat_val_sums),
            canonical_keys=tuple(keys),
        )

    def merge_accumulators(
        self,
        accumulators: Iterable[ShardGradientAccumulator],
    ) -> ShardGradientAccumulator:
        """Fold multiple shard accumulators in exact binary-rational arithmetic."""
        acc = ShardGradientAccumulator.empty(self._version_id, self._feature_dim)
        for shard in accumulators:
            acc = acc.combine(shard)
        return acc

    def finalize(self, accumulator: ShardGradientAccumulator) -> ReducedArrayStats:
        """Convert exact rational accumulator into finalized floating-point reduction stats."""
        if accumulator.version_id != self._version_id:
            raise ValueError(
                f"Accumulator version '{accumulator.version_id}' mismatches reducer "
                f"version '{self._version_id}'."
            )
        if accumulator.weight_sum <= 0 or accumulator.active_count == 0:
            zeros = (0.0,) * self._feature_dim
            digest = compute_reduction_digest(
                self._version_id,
                0.0,
                0.0,
                zeros,
                accumulator.canonical_keys,
            )
            return ReducedArrayStats(
                version_id=self._version_id,
                active_count=0,
                stowed_count=accumulator.stowed_count,
                quarantined_count=accumulator.quarantined_count,
                total_effective_weight=0.0,
                mean_loss=0.0,
                mean_bias_grad=0.0,
                mean_feature_grads=zeros,
                mean_feature_values=zeros,
                canonical_key_count=len(accumulator.canonical_keys),
                reduction_digest=digest,
            )

        denom = accumulator.weight_sum
        mean_loss = float(accumulator.weighted_loss_sum / denom)
        mean_bias_grad = float(accumulator.bias_grad_sum / denom)
        mean_grads = tuple(float(g / denom) for g in accumulator.feature_grad_sums)
        mean_vals = tuple(float(v / denom) for v in accumulator.feature_value_sums)
        digest = compute_reduction_digest(
            self._version_id,
            mean_loss,
            mean_bias_grad,
            mean_grads,
            accumulator.canonical_keys,
        )
        return ReducedArrayStats(
            version_id=self._version_id,
            active_count=accumulator.active_count,
            stowed_count=accumulator.stowed_count,
            quarantined_count=accumulator.quarantined_count,
            total_effective_weight=float(denom),
            mean_loss=mean_loss,
            mean_bias_grad=mean_bias_grad,
            mean_feature_grads=mean_grads,
            mean_feature_values=mean_vals,
            canonical_key_count=len(accumulator.canonical_keys),
            reduction_digest=digest,
        )

    def reduce_all_frames(
        self,
        normalized_frames: Sequence[Sequence[NormalizedSlotFeature]],
        rfi_report: RfiAssessmentReport | None = None,
    ) -> ReducedArrayStats:
        """Reduce a sequence of normalized frames into finalized cross-station stats."""
        verdicts = rfi_report.verdicts_by_key if rfi_report is not None else None
        shards = [self.reduce_frame(frame, verdicts) for frame in normalized_frames]
        merged = self.merge_accumulators(shards)
        return self.finalize(merged)
