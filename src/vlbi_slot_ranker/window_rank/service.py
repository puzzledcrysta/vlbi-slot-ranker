"""Ranking gradient norm clipping, decay updates, and deterministic Top-K allocation."""

from __future__ import annotations

import math
from collections import defaultdict
from fractions import Fraction
from typing import Sequence

from vlbi_slot_ranker.array_merge.contracts import ReducedArrayStats
from vlbi_slot_ranker.baseline_norm.contracts import NormalizedSlotFeature
from vlbi_slot_ranker.obs_vault.contracts import WeightVersionRecord
from vlbi_slot_ranker.rfi_gate.contracts import RfiAssessmentReport
from vlbi_slot_ranker.window_rank.contracts import (
    ProposalPrioritySummary,
    RankedSlotAllocation,
    RankingUpdateConfig,
    WeightUpdateOutcome,
)


def _clamp(value: float, low: float, high: float) -> float:
    if value < low:
        return low
    if value > high:
        return high
    return value


class WindowRankEngine:
    """Applies bounded gradient updates and deterministic tie-broken Top-K slot ranking."""

    def __init__(self, config: RankingUpdateConfig | None = None) -> None:
        self._config = config or RankingUpdateConfig()
        if self._config.base_lr <= 0.0:
            raise ValueError("base_lr must be positive.")
        if self._config.max_grad_norm <= 0.0:
            raise ValueError("max_grad_norm must be positive.")
        if self._config.lr_decay < 0.0:
            raise ValueError("lr_decay must be non-negative.")

    @property
    def config(self) -> RankingUpdateConfig:
        return self._config

    def effective_learning_rate(self, step_index: int) -> float:
        """Inverse-time learning rate schedule: base_lr / (1 + lr_decay * step_index)."""
        return self._config.base_lr / (1.0 + self._config.lr_decay * max(int(step_index), 0))

    def compute_weight_update(
        self,
        version: WeightVersionRecord,
        reduced: ReducedArrayStats,
    ) -> WeightUpdateOutcome:
        """Compute regularized, norm-clipped, decayed ranking weight update."""
        if reduced.version_id != version.version_id:
            raise ValueError(
                f"Reduced stats version '{reduced.version_id}' mismatches active version "
                f"'{version.version_id}'."
            )
        if len(reduced.mean_feature_grads) != len(version.weights):
            raise ValueError(
                f"Gradient dim {len(reduced.mean_feature_grads)} mismatches weights dim "
                f"{len(version.weights)}."
            )

        effective_lr = self.effective_learning_rate(version.step_index)
        if reduced.active_count == 0 or reduced.total_effective_weight <= 0.0:
            return WeightUpdateOutcome(
                base_version=version.version_id,
                step_index=version.step_index,
                effective_lr=effective_lr,
                raw_grad_norm=0.0,
                clipped_grad_norm=0.0,
                was_clipped=False,
                previous_weights=version.weights,
                previous_bias=version.bias,
                updated_weights=version.weights,
                updated_bias=version.bias,
                weight_jump_norm=0.0,
            )

        reg_grads = [
            float(g) + self._config.l2_reg * float(w)
            for g, w in zip(reduced.mean_feature_grads, version.weights)
        ]
        bias_grad = float(reduced.mean_bias_grad)

        sq_sum = math.fsum(g * g for g in reg_grads) + bias_grad * bias_grad
        raw_norm = math.sqrt(sq_sum) if sq_sum > 0.0 else 0.0

        was_clipped = raw_norm > self._config.max_grad_norm
        scale = (self._config.max_grad_norm / raw_norm) if was_clipped and raw_norm > 0.0 else 1.0
        clipped_grads = [g * scale for g in reg_grads]
        clipped_bias_grad = bias_grad * scale
        clipped_sq = math.fsum(g * g for g in clipped_grads) + clipped_bias_grad * clipped_bias_grad
        clipped_norm = math.sqrt(clipped_sq) if clipped_sq > 0.0 else 0.0

        new_weights = tuple(
            _clamp(
                float(w) - effective_lr * cg,
                self._config.min_param_value,
                self._config.max_param_value,
            )
            for w, cg in zip(version.weights, clipped_grads)
        )
        new_bias = _clamp(
            float(version.bias) - effective_lr * clipped_bias_grad,
            self._config.min_param_value,
            self._config.max_param_value,
        )

        jump_sq = math.fsum(
            (nw - ow) * (nw - ow) for nw, ow in zip(new_weights, version.weights)
        ) + (new_bias - version.bias) ** 2
        jump_norm = math.sqrt(jump_sq) if jump_sq > 0.0 else 0.0

        return WeightUpdateOutcome(
            base_version=version.version_id,
            step_index=version.step_index,
            effective_lr=effective_lr,
            raw_grad_norm=raw_norm,
            clipped_grad_norm=clipped_norm,
            was_clipped=was_clipped,
            previous_weights=version.weights,
            previous_bias=version.bias,
            updated_weights=new_weights,
            updated_bias=new_bias,
            weight_jump_norm=jump_norm,
        )

    def score_slot(
        self,
        item: NormalizedSlotFeature,
        weights: Sequence[float],
        bias: float,
    ) -> float:
        """Compute exact-inner-product ranking score for one normalized slot."""
        if not item.is_active:
            return 0.0
        exact_total = Fraction.from_float(float(bias))
        for w_j, x_j in zip(weights, item.features):
            exact_total += Fraction.from_float(float(w_j)) * Fraction.from_float(float(x_j))
        return float(exact_total)

    def allocate_top_k(
        self,
        normalized_frames: Sequence[Sequence[NormalizedSlotFeature]],
        weights: Sequence[float],
        bias: float,
        *,
        rfi_report: RfiAssessmentReport | None = None,
        top_k: int = 10,
    ) -> tuple[list[RankedSlotAllocation], list[ProposalPrioritySummary]]:
        """Score eligible slots and produce deterministic tie-broken Top-K allocations."""
        if top_k < 0:
            raise ValueError("top_k must be non-negative.")
        verdicts = rfi_report.verdicts_by_key if rfi_report is not None else {}
        proposal_quality = (
            {ps.proposal_id: ps.meets_baseline_threshold for ps in rfi_report.proposal_statuses}
            if rfi_report is not None
            else {}
        )

        scored_rows: list[tuple[tuple[float, str, str, int, int], dict[str, object]]] = []
        proposal_scores: dict[str, list[tuple[Fraction, Fraction]]] = defaultdict(list)

        for frame in normalized_frames:
            for item in frame:
                if not item.is_active:
                    continue
                key = item.record.canonical_key
                attenuation = 1.0
                if key in verdicts:
                    verdict = verdicts[key]
                    if verdict.is_quarantined or verdict.attenuation <= 0.0:
                        continue
                    attenuation = verdict.attenuation

                slot = item.record.slot
                raw_score = self.score_slot(item, weights, bias)
                priority_score = float(
                    Fraction.from_float(raw_score) * Fraction.from_float(attenuation)
                )
                tie_score = round(priority_score, self._config.score_tie_precision)
                sort_key = (-tie_score, key[0], key[1], key[2], key[3])
                scored_rows.append(
                    (
                        sort_key,
                        {
                            "proposal_id": slot.proposal_id,
                            "station_code": slot.station_code,
                            "window_ts": slot.window_ts,
                            "raw_score": raw_score,
                            "attenuation": attenuation,
                            "priority_score": priority_score,
                            "science_merit_score": slot.science_merit_score,
                        },
                    )
                )
                eff_w = Fraction.from_float(float(slot.station_weight)) * Fraction.from_float(
                    float(attenuation)
                )
                proposal_scores[slot.proposal_id].append(
                    (eff_w, Fraction.from_float(priority_score))
                )

        scored_rows.sort(key=lambda pair: pair[0])
        allocations: list[RankedSlotAllocation] = []
        for idx, (_, row) in enumerate(scored_rows[:top_k], start=1):
            allocations.append(
                RankedSlotAllocation(
                    rank=idx,
                    proposal_id=str(row["proposal_id"]),
                    station_code=str(row["station_code"]),
                    window_ts=int(row["window_ts"]),
                    raw_score=float(row["raw_score"]),
                    attenuation=float(row["attenuation"]),
                    priority_score=float(row["priority_score"]),
                    science_merit_score=float(row["science_merit_score"]),
                )
            )

        summaries: list[ProposalPrioritySummary] = []
        for pid, pairs in proposal_scores.items():
            w_sum = sum((w for w, _ in pairs), Fraction(0))
            weighted_sum = sum((w * s for w, s in pairs), Fraction(0))
            mean_prio = float(weighted_sum / w_sum) if w_sum > 0 else 0.0
            max_prio = float(max(s for _, s in pairs))
            summaries.append(
                ProposalPrioritySummary(
                    proposal_id=pid,
                    station_count=len(pairs),
                    mean_priority_score=mean_prio,
                    max_slot_score=max_prio,
                    meets_baseline_threshold=proposal_quality.get(pid, True),
                )
            )
        summaries.sort(
            key=lambda p: (-round(p.mean_priority_score, self._config.score_tie_precision), p.proposal_id)
        )
        return allocations, summaries
