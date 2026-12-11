"""End-to-end VLBI schedule reconciliation, drift monitoring, and anomalous batch hold."""

from __future__ import annotations

import hashlib
import json
import math
import time
from typing import Sequence

from vlbi_slot_ranker.array_merge.contracts import ReducedArrayStats
from vlbi_slot_ranker.array_merge.service import ArrayMergeReducer
from vlbi_slot_ranker.baseline_norm.contracts import NormalizedSlotFeature
from vlbi_slot_ranker.baseline_norm.service import BaselineNormalizer
from vlbi_slot_ranker.dish_ingest.contracts import AntennaSlotCandidate, IngestPolicy
from vlbi_slot_ranker.dish_ingest.service import DishIngestPipeline, compute_slot_payload_digest
from vlbi_slot_ranker.obs_vault.contracts import CommitReceipt, QuarantineRecord, WeightVersionRecord
from vlbi_slot_ranker.obs_vault.service import ObsVaultStore
from vlbi_slot_ranker.rfi_gate.contracts import RfiGatePolicy
from vlbi_slot_ranker.rfi_gate.service import RfiGateArbiter
from vlbi_slot_ranker.slot_reconcile.contracts import (
    ReconcilePolicy,
    ReconcileReport,
    ScheduleExecutionResult,
)
from vlbi_slot_ranker.window_rank.contracts import RankingUpdateConfig, WeightUpdateOutcome
from vlbi_slot_ranker.window_rank.service import WindowRankEngine


def compute_reconcile_digest(
    *, batch_id: str, base_version: str, candidate_digest: str, reference_digest: str,
    updated_weights: Sequence[float], updated_bias: float, hold_triggered: bool,
) -> str:
    """Compute a deterministic SHA-256 reconciliation audit digest."""
    payload = {
        "batch_id": batch_id, "base_version": base_version,
        "candidate_digest": candidate_digest, "reference_digest": reference_digest,
        "updated_weights": [repr(float(w)) for w in updated_weights],
        "updated_bias": repr(float(updated_bias)), "hold_triggered": hold_triggered,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class SlotReconcileCoordinator:
    """Coordinates version-pinned VLBI reduction, reference reconciliation, and vault commit."""

    def __init__(
        self, vault: ObsVaultStore, *, reconcile_policy: ReconcilePolicy | None = None,
        rfi_policy: RfiGatePolicy | None = None, rank_config: RankingUpdateConfig | None = None,
    ) -> None:
        self._vault = vault
        self._reconcile_policy = reconcile_policy or ReconcilePolicy()
        self._rfi_arbiter = RfiGateArbiter(rfi_policy)
        self._rank_engine = WindowRankEngine(rank_config)

    @property
    def vault(self) -> ObsVaultStore:
        return self._vault

    @property
    def reconcile_policy(self) -> ReconcilePolicy:
        return self._reconcile_policy

    def _compute_score_shifts(
        self, normalized_frames: Sequence[Sequence[NormalizedSlotFeature]],
        old_w: Sequence[float], old_b: float, new_w: Sequence[float], new_b: float,
    ) -> tuple[float, float]:
        shifts = [
            abs(self._rank_engine.score_slot(it, new_w, new_b) - self._rank_engine.score_slot(it, old_w, old_b))
            for frame in normalized_frames for it in frame if it.is_active
        ]
        return (math.fsum(shifts) / len(shifts), max(shifts)) if shifts else (0.0, 0.0)

    def evaluate_reconcile(
        self, *, batch_id: str, version: WeightVersionRecord, execution_mode: str,
        candidate_reduced: ReducedArrayStats, reference_reduced: ReducedArrayStats,
        candidate_update: WeightUpdateOutcome, reference_update: WeightUpdateOutcome,
        normalized_frames: Sequence[Sequence[NormalizedSlotFeature]],
        quarantine_ratio: float, future_truncated_slots: int,
    ) -> ReconcileReport:
        """Compare candidate execution against canonical reference and adjudicate hold rules."""
        pol = self._reconcile_policy
        w_diffs = [abs(a - b) for a, b in zip(candidate_update.updated_weights, reference_update.updated_weights)]
        w_diffs.append(abs(candidate_update.updated_bias - reference_update.updated_bias))
        max_w_drift = max(w_diffs) if w_diffs else 0.0

        g_diffs = [abs(a - b) for a, b in zip(candidate_reduced.mean_feature_grads, reference_reduced.mean_feature_grads)]
        g_diffs.append(abs(candidate_reduced.mean_bias_grad - reference_reduced.mean_bias_grad))
        max_g_drift = max(g_diffs) if g_diffs else 0.0
        loss_drift = abs(candidate_reduced.mean_loss - reference_reduced.mean_loss)

        mean_shift, max_shift = self._compute_score_shifts(
            normalized_frames, version.weights, version.bias,
            candidate_update.updated_weights, candidate_update.updated_bias,
        )

        hold_reasons: list[str] = []
        finite_ok = (
            all(math.isfinite(w) for w in candidate_update.updated_weights)
            and math.isfinite(candidate_update.updated_bias)
            and math.isfinite(candidate_reduced.mean_loss)
        )
        if not finite_ok:
            hold_reasons.append("non_finite_parameters_detected")

        parity_ok = (
            finite_ok and max_w_drift <= pol.max_parity_drift
            and max_g_drift <= pol.max_parity_drift and loss_drift <= pol.max_parity_drift
        )
        if not parity_ok:
            hold_reasons.append(f"parity_drift_exceeded_tol(w={max_w_drift:.3e},g={max_g_drift:.3e})")
        if candidate_reduced.active_count < pol.min_active_slots:
            hold_reasons.append(f"insufficient_active_slots({candidate_reduced.active_count}<{pol.min_active_slots})")
        if candidate_update.weight_jump_norm > pol.max_weight_jump:
            hold_reasons.append(f"weight_jump_exceeded({candidate_update.weight_jump_norm:.4f}>{pol.max_weight_jump:.4f})")
        if quarantine_ratio > pol.max_quarantine_ratio:
            hold_reasons.append(f"rfi_quarantine_ratio_exceeded({quarantine_ratio:.3f}>{pol.max_quarantine_ratio:.3f})")

        hold_triggered = len(hold_reasons) > 0
        digest = compute_reconcile_digest(
            batch_id=batch_id, base_version=version.version_id,
            candidate_digest=candidate_reduced.reduction_digest, reference_digest=reference_reduced.reduction_digest,
            updated_weights=candidate_update.updated_weights, updated_bias=candidate_update.updated_bias,
            hold_triggered=hold_triggered,
        )
        return ReconcileReport(
            batch_id, version.version_id, execution_mode, parity_ok, hold_triggered, tuple(hold_reasons),
            max_w_drift, max_g_drift, loss_drift, candidate_update.weight_jump_norm, mean_shift, max_shift,
            quarantine_ratio, candidate_reduced.active_count, candidate_reduced.stowed_count,
            future_truncated_slots, digest,
        )

    def process_schedule_batch(
        self, *, batch_id: str, candidates: Sequence[AntennaSlotCandidate],
        cutoff_ts: int | None = None, micro_batch_size: int = 8, pad_to_fixed_width: bool = True,
        execution_mode: str = "micro_batch", expected_version: str | None = None,
        top_k: int = 10, commit: bool = True,
    ) -> ScheduleExecutionResult:
        """Run full version-pinned pipeline, reconcile against canonical reference, and commit."""
        active_ver = self._vault.get_active_version()
        pinned_exp = active_ver.version_id if expected_version is None else expected_version
        pipeline = DishIngestPipeline(
            IngestPolicy(cutoff_ts=cutoff_ts, micro_batch_size=max(1, int(micro_batch_size)), pad_to_fixed_width=pad_to_fixed_width)
        )
        if execution_mode == "station_sharded":
            sharded_map, ingest_report = pipeline.shard_by_station(candidates, cutoff_ts=cutoff_ts)
            cand_frames = [f for grp in sharded_map.values() for f in grp]
        elif execution_mode == "full_window":
            cand_frames, ingest_report = pipeline.slice_micro_batches(
                candidates, micro_batch_size=max(len(candidates), 1), cutoff_ts=cutoff_ts,
                pad_to_fixed_width=False, canonical_sort=True,
            )
        else:
            cand_frames, ingest_report = pipeline.slice_micro_batches(
                candidates, micro_batch_size=max(1, int(micro_batch_size)), cutoff_ts=cutoff_ts,
                pad_to_fixed_width=pad_to_fixed_width, canonical_sort=False,
            )

        normalizer = BaselineNormalizer(pinned_version=active_ver)
        cand_norm, _ = normalizer.normalize_frames(cand_frames)
        rfi_report = self._rfi_arbiter.evaluate_window(cand_norm)
        reducer = ArrayMergeReducer(active_ver.version_id, active_ver.weights, active_ver.bias)
        cand_reduced = reducer.reduce_all_frames(cand_norm, rfi_report)
        cand_update = self._rank_engine.compute_weight_update(active_ver, cand_reduced)

        ref_frames, _ = pipeline.slice_micro_batches(
            candidates, micro_batch_size=max(len(candidates), 1), cutoff_ts=cutoff_ts,
            pad_to_fixed_width=False, canonical_sort=True,
        )
        ref_norm, _ = normalizer.normalize_frames(ref_frames)
        ref_rfi = self._rfi_arbiter.evaluate_window(ref_norm)
        ref_reduced = reducer.reduce_all_frames(ref_norm, ref_rfi)
        ref_update = self._rank_engine.compute_weight_update(active_ver, ref_reduced)

        reconcile_report = self.evaluate_reconcile(
            batch_id=batch_id, version=active_ver, execution_mode=execution_mode,
            candidate_reduced=cand_reduced, reference_reduced=ref_reduced,
            candidate_update=cand_update, reference_update=ref_update,
            normalized_frames=cand_norm, quarantine_ratio=rfi_report.quarantine_ratio,
            future_truncated_slots=ingest_report.future_truncated,
        )

        commit_receipt: CommitReceipt | None = None
        rank_w, rank_b = active_ver.weights, active_ver.bias
        if commit:
            now_ts = int(time.time())
            payload_digest = compute_slot_payload_digest(candidates)
            if reconcile_report.hold_triggered:
                commit_receipt = self._vault.record_held_batch(
                    batch_id=batch_id, base_version=active_ver.version_id,
                    slot_count=ingest_report.total_received, valid_count=cand_reduced.active_count,
                    stowed_count=ingest_report.stowed_masked, digest_hex=reconcile_report.reconcile_digest,
                    reconcile_summary=reconcile_report.to_dict(), commit_ts=now_ts,
                    payload_digest=payload_digest,
                )
            else:
                q_rows = [
                    QuarantineRecord("", batch_id, v.proposal_id, v.station_code, v.rfi_occupancy_pct,
                                     v.severity_score, v.attenuation, v.reason, now_ts)
                    for v in rfi_report.quarantined_verdicts
                ]
                commit_receipt = self._vault.commit_schedule_update(
                    batch_id=batch_id, expected_version=pinned_exp,
                    new_weights=cand_update.updated_weights, new_bias=cand_update.updated_bias,
                    calibration=active_ver.calibration, new_quarantine=q_rows,
                    slot_count=ingest_report.total_received, valid_count=cand_reduced.active_count,
                    stowed_count=ingest_report.stowed_masked, reconcile_summary=reconcile_report.to_dict(),
                    note=f"{execution_mode} VLBI slot schedule update", commit_ts=now_ts,
                    payload_digest=payload_digest,
                )
            if commit_receipt.status == "COMMITTED" and not commit_receipt.idempotent_replay:
                rank_w, rank_b = cand_update.updated_weights, cand_update.updated_bias
            else:
                # Re-claimed, held, or rolled-back batches must not surface stale or
                # uncommitted schedules: rank the receipt against the version now in effect.
                current_ver = self._vault.get_active_version()
                rank_w, rank_b = current_ver.weights, current_ver.bias
        elif not reconcile_report.hold_triggered:
            rank_w, rank_b = cand_update.updated_weights, cand_update.updated_bias

        top_k_allocs, prop_prios = self._rank_engine.allocate_top_k(
            cand_norm, rank_w, rank_b, rfi_report=rfi_report, top_k=top_k
        )
        return ScheduleExecutionResult(
            batch_id, ingest_report, rfi_report, cand_reduced, cand_update,
            reconcile_report, commit_receipt, tuple(top_k_allocs), tuple(prop_prios),
        )
