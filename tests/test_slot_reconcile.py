"""Unit tests for VLBI slot_reconcile parity verification, drift metrics, and anomalous hold."""

from __future__ import annotations

import unittest

from vlbi_slot_ranker.array_bench import generate_vlbi_schedule_window
from vlbi_slot_ranker.array_merge import ReducedArrayStats
from vlbi_slot_ranker.dish_ingest import AntennaSlotCandidate
from vlbi_slot_ranker.obs_vault import ObsVaultStore
from vlbi_slot_ranker.slot_reconcile import ReconcilePolicy, SlotReconcileCoordinator
from vlbi_slot_ranker.window_rank import WeightUpdateOutcome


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


if __name__ == "__main__":
    unittest.main()
