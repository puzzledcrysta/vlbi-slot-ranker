"""Unit tests for VLBI slot_reconcile parity verification, drift metrics, and anomalous hold."""

from __future__ import annotations

import unittest

from vlbi_slot_ranker.array_bench import generate_vlbi_schedule_window
from vlbi_slot_ranker.array_merge import ReducedArrayStats
from vlbi_slot_ranker.baseline_norm import BaselineNormalizer
from vlbi_slot_ranker.dish_ingest import AntennaSlotCandidate, DishIngestPipeline, IngestPolicy
from vlbi_slot_ranker.obs_vault import BatchPayloadMismatchError, ObsVaultStore
from vlbi_slot_ranker.rfi_gate import RfiGateArbiter
from vlbi_slot_ranker.slot_reconcile import ReconcilePolicy, SlotReconcileCoordinator
from vlbi_slot_ranker.window_rank import WeightUpdateOutcome, WindowRankEngine


class TestSlotReconcile(unittest.TestCase):
    def setUp(self) -> None:
        self.vault = ObsVaultStore(":memory:")
        self.coord = SlotReconcileCoordinator(self.vault)

    def tearDown(self) -> None:
        self.vault.close()

    def test_nominal_micro_batch_passes_parity_and_commits_new_version(self) -> None:
        slots = generate_vlbi_schedule_window(count=36, seed=101, cutoff_ts=1760003600, tsys_offset=1e8)
        res = self.coord.process_schedule_batch(
            batch_id="rec-batch-001", candidates=slots, cutoff_ts=1760003600,
            micro_batch_size=5, execution_mode="micro_batch", top_k=6, commit=True,
        )
        self.assertTrue(res.reconcile_report.parity_ok)
        self.assertFalse(res.reconcile_report.hold_triggered)
        self.assertEqual((res.reconcile_report.max_weight_drift, res.reconcile_report.loss_drift), (0.0, 0.0))
        self.assertIsNotNone(res.commit_receipt)
        assert res.commit_receipt is not None
        self.assertEqual((res.commit_receipt.status, res.commit_receipt.result_version, len(res.top_k_allocations)), ("COMMITTED", "v0001", 6))

    def test_station_sharded_mode_matches_canonical_reference_bit_for_bit(self) -> None:
        slots = generate_vlbi_schedule_window(count=32, seed=202, cutoff_ts=1760003600)
        res = self.coord.process_schedule_batch(
            batch_id="rec-sharded-001", candidates=slots, cutoff_ts=1760003600,
            execution_mode="station_sharded", commit=True,
        )
        self.assertTrue(res.reconcile_report.parity_ok)
        self.assertEqual((res.reconcile_report.max_weight_drift, res.reconcile_report.max_grad_drift), (0.0, 0.0))
        self.assertEqual(self.vault.get_active_version().version_id, "v0001")

    def test_anomalous_batch_triggers_reconcile_hold_and_protects_vault(self) -> None:
        storm_slots = [
            AntennaSlotCandidate(f"VLBI-RFI-{i:02d}", ["ALMA", "IRAM", "JCMT", "SPT"][i % 4],
                                 45.0 + i, 0.72, 2.4, 140.0 + i, 45.0, 91.0, 0.80, 1.0, False, 1760001000 + i * 60)
            for i in range(6)
        ]
        res = self.coord.process_schedule_batch(batch_id="rec-hold-storm", candidates=storm_slots, cutoff_ts=1760003600, commit=True)
        self.assertTrue(res.reconcile_report.hold_triggered)
        self.assertTrue(any("rfi_quarantine_ratio_exceeded" in r for r in res.reconcile_report.hold_reasons))
        self.assertIsNotNone(res.commit_receipt)
        assert res.commit_receipt is not None
        self.assertEqual((res.commit_receipt.status, self.vault.get_active_version().version_id), ("HELD", "v0000"))
        self.assertEqual(self.vault.list_active_quarantine(), [])

    def test_injected_parity_drift_triggers_reconcile_hold(self) -> None:
        ver = self.vault.get_active_version()
        base_r = ReducedArrayStats(ver.version_id, 5, 0, 0, 5.0, 0.12, 0.05, (0.01, 0.02, 0.03, 0.04, 0.05, 0.06), (0.0,) * 6, 5, "ref")
        drift_r = ReducedArrayStats(ver.version_id, 5, 0, 0, 5.0, 0.125, 0.05, (0.02, 0.02, 0.03, 0.04, 0.05, 0.06), (0.0,) * 6, 5, "cand")
        ref_u = WeightUpdateOutcome(ver.version_id, 0, 0.08, 0.1, 0.1, False, ver.weights, ver.bias, ver.weights, ver.bias, 0.01)
        cand_u = WeightUpdateOutcome(ver.version_id, 0, 0.08, 0.1, 0.1, False, ver.weights, ver.bias, tuple(w + 1e-4 for w in ver.weights), ver.bias, 0.01)
        report = self.coord.evaluate_reconcile(
            batch_id="drift-check", version=ver, execution_mode="micro_batch",
            candidate_reduced=drift_r, reference_reduced=base_r, candidate_update=cand_u, reference_update=ref_u,
            normalized_frames=(), quarantine_ratio=0.0, future_truncated_slots=0,
        )
        self.assertFalse(report.parity_ok)
        self.assertTrue(report.hold_triggered)
        self.assertTrue(any("parity_drift_exceeded" in r for r in report.hold_reasons))

    def test_strict_weight_jump_threshold_blocks_excessive_step(self) -> None:
        strict_coord = SlotReconcileCoordinator(self.vault, reconcile_policy=ReconcilePolicy(max_weight_jump=1e-6))
        slots = generate_vlbi_schedule_window(count=20, seed=303, cutoff_ts=1760003600)
        res = strict_coord.process_schedule_batch(batch_id="rec-jump-hold", candidates=slots, cutoff_ts=1760003600, commit=True)
        self.assertTrue(res.reconcile_report.hold_triggered)
        self.assertTrue(any("weight_jump_exceeded" in r for r in res.reconcile_report.hold_reasons))
        self.assertEqual(self.vault.get_active_version().version_id, "v0000")

    def test_pre_post_score_shift_metrics_populated_and_digest_deterministic(self) -> None:
        slots = generate_vlbi_schedule_window(count=24, seed=404, cutoff_ts=1760003600)
        res1 = self.coord.process_schedule_batch(batch_id="dry-run-01", candidates=slots, cutoff_ts=1760003600, commit=False)
        res2 = self.coord.process_schedule_batch(batch_id="dry-run-01", candidates=slots, cutoff_ts=1760003600, commit=False)
        self.assertGreater(res1.reconcile_report.mean_pre_post_score_shift, 0.0)
        self.assertGreaterEqual(res1.reconcile_report.max_pre_post_score_shift, res1.reconcile_report.mean_pre_post_score_shift)
        self.assertEqual(res1.reconcile_report.reconcile_digest, res2.reconcile_report.reconcile_digest)

    def test_reclaim_after_rollback_returns_rolled_back_receipt_and_current_schedule(self) -> None:
        slots = generate_vlbi_schedule_window(count=24, seed=505, cutoff_ts=1760003600)
        res1 = self.coord.process_schedule_batch(
            batch_id="rb-win-1", candidates=slots, cutoff_ts=1760003600, commit=True,
        )
        assert res1.commit_receipt is not None
        self.assertEqual((res1.commit_receipt.status, res1.commit_receipt.result_version), ("COMMITTED", "v0001"))

        self.vault.rollback_to_version("v0000")
        # A disconnected station retransmits the old order after the rollback.
        res2 = self.coord.process_schedule_batch(
            batch_id="rb-win-1", candidates=slots, cutoff_ts=1760003600, commit=True,
        )
        assert res2.commit_receipt is not None
        self.assertEqual(res2.commit_receipt.status, "ROLLED_BACK")
        self.assertTrue(res2.commit_receipt.idempotent_replay)
        self.assertEqual(res2.commit_receipt.active_version, "v0000")
        # The revoked schedule does not re-activate.
        self.assertEqual(self.vault.get_active_version().version_id, "v0000")
        self.assertEqual(len(self.vault.list_versions()), 2)

        # The re-claimed receipt ranks against the version in effect (v0000), not the revoked one.
        v0 = self.vault.get_active_version()
        pipeline = DishIngestPipeline(IngestPolicy(cutoff_ts=1760003600, micro_batch_size=8, pad_to_fixed_width=True))
        frames, _ = pipeline.slice_micro_batches(slots, micro_batch_size=8, cutoff_ts=1760003600, pad_to_fixed_width=True)
        norm, _ = BaselineNormalizer(pinned_version=v0).normalize_frames(frames)
        rfi = RfiGateArbiter().evaluate_window(norm)
        expected_allocs, _ = WindowRankEngine().allocate_top_k(norm, v0.weights, v0.bias, rfi_report=rfi, top_k=10)
        self.assertEqual(
            [(a.proposal_id, a.station_code, a.window_ts, a.raw_score) for a in res2.top_k_allocations],
            [(a.proposal_id, a.station_code, a.window_ts, a.raw_score) for a in expected_allocs],
        )

    def test_same_number_changed_slots_rejected_end_to_end(self) -> None:
        slots = generate_vlbi_schedule_window(count=20, seed=606, cutoff_ts=1760003600)
        self.coord.process_schedule_batch(batch_id="rb-win-2", candidates=slots, cutoff_ts=1760003600, commit=True)
        changed = list(slots)
        changed[3] = AntennaSlotCandidate(**{**slots[3].to_dict(), "elevation_deg": 11.0})
        with self.assertRaises(BatchPayloadMismatchError):
            self.coord.process_schedule_batch(batch_id="rb-win-2", candidates=changed, cutoff_ts=1760003600, commit=True)
        # The original committed schedule is untouched by the rejected resubmission.
        self.assertEqual(self.vault.get_active_version().version_id, "v0001")
        # Identical retransmission still replays.
        again = self.coord.process_schedule_batch(batch_id="rb-win-2", candidates=slots, cutoff_ts=1760003600, commit=True)
        assert again.commit_receipt is not None
        self.assertEqual((again.commit_receipt.status, again.commit_receipt.idempotent_replay), ("COMMITTED", True))

    def test_revised_resubmission_sharded_matches_full_window(self) -> None:
        # A held storm batch is revised (RFI cleaned) and resubmitted under a NEW
        # batch number; the sharded schedule must match the whole-window result.
        storm = [
            AntennaSlotCandidate(f"VLBI-REV-{i:02d}", ["ALMA", "IRAM", "JCMT", "SPT"][i % 4],
                                 45.0 + i, 0.72, 2.4, 140.0 + i, 45.0, 91.0, 0.80, 1.0, False, 1760001000 + i * 60)
            for i in range(6)
        ]
        held = self.coord.process_schedule_batch(batch_id="rev-storm", candidates=storm, cutoff_ts=1760003600, commit=True)
        self.assertTrue(held.reconcile_report.hold_triggered)

        revised = [
            AntennaSlotCandidate(s.proposal_id, s.station_code, s.elevation_deg, s.uv_coverage_idx,
                                 s.pwv_mm, s.system_temp_k, s.slew_seconds, 8.0, s.science_merit_score,
                                 s.station_weight, s.is_stowed_slot, s.window_ts)
            for s in storm
        ] + generate_vlbi_schedule_window(count=18, seed=707, cutoff_ts=1760003600, include_rfi_burst=False)

        vault_sharded, vault_full = ObsVaultStore(":memory:"), ObsVaultStore(":memory:")
        try:
            res_sharded = SlotReconcileCoordinator(vault_sharded).process_schedule_batch(
                batch_id="rev-storm-v2", candidates=revised, cutoff_ts=1760003600,
                execution_mode="station_sharded", commit=True,
            )
            res_full = SlotReconcileCoordinator(vault_full).process_schedule_batch(
                batch_id="rev-storm-v2", candidates=revised, cutoff_ts=1760003600,
                execution_mode="full_window", commit=True,
            )
        finally:
            vault_sharded.close()
            vault_full.close()
        assert res_sharded.commit_receipt is not None and res_full.commit_receipt is not None
        self.assertEqual((res_sharded.commit_receipt.status, res_full.commit_receipt.status), ("COMMITTED", "COMMITTED"))
        self.assertTrue(res_sharded.reconcile_report.parity_ok)
        self.assertEqual(res_sharded.reconcile_report.max_weight_drift, 0.0)
        self.assertEqual(res_sharded.reduced_stats.reduction_digest, res_full.reduced_stats.reduction_digest)
        self.assertEqual(res_sharded.update_outcome.updated_weights, res_full.update_outcome.updated_weights)
        self.assertEqual(res_sharded.update_outcome.updated_bias, res_full.update_outcome.updated_bias)


if __name__ == "__main__":
    unittest.main()
