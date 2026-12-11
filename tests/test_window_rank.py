"""Unit tests for VLBI window_rank gradient clipping, LR decay, and deterministic Top-K."""

from __future__ import annotations

import math
import unittest

from vlbi_slot_ranker.array_merge import ReducedArrayStats
from vlbi_slot_ranker.baseline_norm import BaselineNormalizer
from vlbi_slot_ranker.dish_ingest import AntennaSlotCandidate, DishIngestPipeline
from vlbi_slot_ranker.obs_vault import ObsVaultStore
from vlbi_slot_ranker.rfi_gate import RfiGateArbiter
from vlbi_slot_ranker.window_rank import RankingUpdateConfig, WindowRankEngine


def _identical_slot(proposal: str, station: str, ts: int, rfi: float = 5.0) -> AntennaSlotCandidate:
    return AntennaSlotCandidate(
        proposal_id=proposal,
        station_code=station,
        elevation_deg=55.0,
        uv_coverage_idx=0.80,
        pwv_mm=2.0,
        system_temp_k=135.0,
        slew_seconds=40.0,
        rfi_occupancy_pct=rfi,
        science_merit_score=0.85,
        station_weight=1.0,
        is_stowed_slot=False,
        window_ts=ts,
    )


class TestWindowRank(unittest.TestCase):
    def setUp(self) -> None:
        self.vault = ObsVaultStore(":memory:")
        self.version = self.vault.get_active_version()

    def tearDown(self) -> None:
        self.vault.close()

    def test_gradient_clipping_and_lr_decay_bound_weight_update(self) -> None:
        engine = WindowRankEngine(
            RankingUpdateConfig(base_lr=0.10, lr_decay=0.25, max_grad_norm=1.5)
        )
        huge_reduced = ReducedArrayStats(
            version_id=self.version.version_id,
            active_count=10,
            stowed_count=0,
            quarantined_count=0,
            total_effective_weight=10.0,
            mean_loss=5000.0,
            mean_bias_grad=80.0,
            mean_feature_grads=(120.0, -95.0, 60.0, -45.0, 30.0, 25.0),
            mean_feature_values=(0.0,) * 6,
            canonical_key_count=10,
            reduction_digest="abc",
        )
        outcome = engine.compute_weight_update(self.version, huge_reduced)
        self.assertTrue(outcome.was_clipped)
        self.assertGreater(outcome.raw_grad_norm, 1.5)
        self.assertAlmostEqual(outcome.clipped_grad_norm, 1.5, places=10)
        self.assertLessEqual(outcome.weight_jump_norm, 0.10 * 1.5 + 1e-9)
        self.assertTrue(all(math.isfinite(w) for w in outcome.updated_weights))

    def test_inverse_time_learning_rate_decays_monotonically(self) -> None:
        engine = WindowRankEngine(RankingUpdateConfig(base_lr=0.1, lr_decay=0.1))
        lrs = [engine.effective_learning_rate(step) for step in range(5)]
        for prev, nxt in zip(lrs, lrs[1:]):
            self.assertGreater(prev, nxt)
        self.assertAlmostEqual(lrs[0], 0.1, places=12)
        self.assertAlmostEqual(lrs[4], 0.1 / 1.4, places=12)

    def test_deterministic_tie_breaking_in_top_k_allocation(self) -> None:
        slots = [
            _identical_slot("VLBI-B", "SPT", 1760002000),
            _identical_slot("VLBI-A", "IRAM", 1760001000),
            _identical_slot("VLBI-A", "ALMA", 1760001000),
            _identical_slot("VLBI-A", "ALMA", 1760000500),
        ]
        pipe = DishIngestPipeline()
        norm = BaselineNormalizer(pinned_version=self.version)
        engine = WindowRankEngine()

        f_orig, _ = pipe.slice_micro_batches(slots)
        f_rev, _ = pipe.slice_micro_batches(list(reversed(slots)))
        nf_orig, _ = norm.normalize_frames(f_orig)
        nf_rev, _ = norm.normalize_frames(f_rev)

        alloc_a, _ = engine.allocate_top_k(nf_orig, self.version.weights, self.version.bias, top_k=4)
        alloc_b, _ = engine.allocate_top_k(nf_rev, self.version.weights, self.version.bias, top_k=4)

        keys_a = [(a.proposal_id, a.station_code, a.window_ts) for a in alloc_a]
        keys_b = [(a.proposal_id, a.station_code, a.window_ts) for a in alloc_b]
        self.assertEqual(keys_a, keys_b)
        self.assertEqual(
            keys_a,
            [
                ("VLBI-A", "ALMA", 1760000500),
                ("VLBI-A", "ALMA", 1760001000),
                ("VLBI-A", "IRAM", 1760001000),
                ("VLBI-B", "SPT", 1760002000),
            ],
        )

    def test_quarantined_slots_excluded_and_downweighted_ranked_lower(self) -> None:
        slots = [
            _identical_slot("VLBI-CLEAN", "ALMA", 1760001000, rfi=5.0),
            _identical_slot("VLBI-MID", "IRAM", 1760001000, rfi=45.0),
            _identical_slot("VLBI-BAD", "JCMT", 1760001000, rfi=85.0),
        ]
        pipe = DishIngestPipeline()
        norm = BaselineNormalizer(pinned_version=self.version)
        arbiter = RfiGateArbiter()
        engine = WindowRankEngine()

        frames, _ = pipe.slice_micro_batches(slots)
        norm_frames, _ = norm.normalize_frames(frames)
        rfi_report = arbiter.evaluate_window(norm_frames)
        allocs, _ = engine.allocate_top_k(
            norm_frames,
            self.version.weights,
            self.version.bias,
            rfi_report=rfi_report,
            top_k=5,
        )
        ids = [a.proposal_id for a in allocs]
        self.assertEqual(ids, ["VLBI-CLEAN", "VLBI-MID"])
        self.assertGreater(allocs[0].priority_score, allocs[1].priority_score)

    def test_zero_active_reduction_preserves_weights_without_mutation(self) -> None:
        engine = WindowRankEngine()
        empty = ReducedArrayStats(
            version_id=self.version.version_id,
            active_count=0,
            stowed_count=4,
            quarantined_count=0,
            total_effective_weight=0.0,
            mean_loss=0.0,
            mean_bias_grad=0.0,
            mean_feature_grads=(0.0,) * 6,
            mean_feature_values=(0.0,) * 6,
            canonical_key_count=0,
            reduction_digest="empty",
        )
        outcome = engine.compute_weight_update(self.version, empty)
        self.assertEqual(outcome.updated_weights, self.version.weights)
        self.assertEqual(outcome.updated_bias, self.version.bias)
        self.assertEqual(outcome.weight_jump_norm, 0.0)

    def test_parameter_clamping_respects_configured_bounds(self) -> None:
        engine = WindowRankEngine(
            RankingUpdateConfig(
                base_lr=2.0,
                max_grad_norm=10.0,
                min_param_value=-1.0,
                max_param_value=1.0,
            )
        )
        reduced = ReducedArrayStats(
            version_id=self.version.version_id,
            active_count=5,
            stowed_count=0,
            quarantined_count=0,
            total_effective_weight=5.0,
            mean_loss=20.0,
            mean_bias_grad=-5.0,
            mean_feature_grads=(-5.0, 5.0, -5.0, 5.0, -5.0, 5.0),
            mean_feature_values=(0.0,) * 6,
            canonical_key_count=5,
            reduction_digest="clamp",
        )
        outcome = engine.compute_weight_update(self.version, reduced)
        self.assertTrue(all(-1.0 <= w <= 1.0 for w in outcome.updated_weights))
        self.assertTrue(-1.0 <= outcome.updated_bias <= 1.0)


if __name__ == "__main__":
    unittest.main()
