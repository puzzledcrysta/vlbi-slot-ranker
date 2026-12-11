"""Unit tests for VLBI array_merge exact-precision multi-station reduction and 5-mode parity."""

from __future__ import annotations

import random
import unittest

from vlbi_slot_ranker.array_bench import generate_vlbi_schedule_window
from vlbi_slot_ranker.array_merge import ArrayMergeReducer, ShardGradientAccumulator
from vlbi_slot_ranker.baseline_norm import BaselineNormalizer
from vlbi_slot_ranker.dish_ingest import DishIngestPipeline, IngestPolicy
from vlbi_slot_ranker.obs_vault import ObsVaultStore
from vlbi_slot_ranker.rfi_gate import RfiGateArbiter


class TestArrayMerge(unittest.TestCase):
    def setUp(self) -> None:
        self.vault = ObsVaultStore(":memory:")
        self.version = self.vault.get_active_version()
        self.normalizer = BaselineNormalizer(pinned_version=self.version)
        self.arbiter = RfiGateArbiter()
        self.reducer = ArrayMergeReducer(
            self.version.version_id, self.version.weights, self.version.bias
        )

    def tearDown(self) -> None:
        self.vault.close()

    def _run_reduction(self, frames):
        norm_frames, _ = self.normalizer.normalize_frames(frames)
        rfi_report = self.arbiter.evaluate_window(norm_frames)
        return self.reducer.reduce_all_frames(norm_frames, rfi_report)

    def test_five_mode_exact_aggregation_parity(self) -> None:
        cutoff_ts = 1760003600
        slots = generate_vlbi_schedule_window(
            count=45,
            seed=777,
            cutoff_ts=cutoff_ts,
            tsys_offset=1e8,
            slew_offset=1e7,
        )
        pipe = DishIngestPipeline(IngestPolicy(cutoff_ts=cutoff_ts))

        f_single, _ = pipe.slice_micro_batches(slots, micro_batch_size=1)
        f_micro, _ = pipe.slice_micro_batches(slots, micro_batch_size=5, pad_to_fixed_width=True)
        f_full, _ = pipe.slice_micro_batches(slots, micro_batch_size=len(slots), canonical_sort=True)

        shuffled = list(slots)
        random.Random(31415).shuffle(shuffled)
        f_shuffled, _ = pipe.slice_micro_batches(shuffled, micro_batch_size=4, pad_to_fixed_width=True)

        sharded_map, _ = pipe.shard_by_station(slots)
        f_sharded = [frame for group in sharded_map.values() for frame in group]

        results = [
            self._run_reduction(f_single),
            self._run_reduction(f_micro),
            self._run_reduction(f_full),
            self._run_reduction(f_shuffled),
            self._run_reduction(f_sharded),
        ]
        ref = results[0]
        for other in results[1:]:
            self.assertEqual(other.active_count, ref.active_count)
            self.assertEqual(other.total_effective_weight, ref.total_effective_weight)
            self.assertEqual(other.mean_loss, ref.mean_loss)
            self.assertEqual(other.mean_bias_grad, ref.mean_bias_grad)
            self.assertEqual(other.mean_feature_grads, ref.mean_feature_grads)
            self.assertEqual(other.reduction_digest, ref.reduction_digest)

    def test_shard_accumulator_combine_is_commutative_and_associative(self) -> None:
        slots = generate_vlbi_schedule_window(count=24, seed=19, include_future=False)
        pipe = DishIngestPipeline()
        frames, _ = pipe.slice_micro_batches(slots, micro_batch_size=6)
        norm_frames, _ = self.normalizer.normalize_frames(frames)
        shards = [self.reducer.reduce_frame(frame) for frame in norm_frames]

        left_fold = self.reducer.finalize(
            shards[0].combine(shards[1]).combine(shards[2]).combine(shards[3])
        )
        right_fold = self.reducer.finalize(
            shards[3].combine(shards[1].combine(shards[2])).combine(shards[0])
        )
        self.assertEqual(left_fold.mean_loss, right_fold.mean_loss)
        self.assertEqual(left_fold.mean_feature_grads, right_fold.mean_feature_grads)
        self.assertEqual(left_fold.reduction_digest, right_fold.reduction_digest)

    def test_stowed_padding_contributes_exact_zero_to_gradients(self) -> None:
        slots = generate_vlbi_schedule_window(
            count=14, seed=88, include_stowed=False, include_future=False
        )
        pipe = DishIngestPipeline()
        f_unpadded, _ = pipe.slice_micro_batches(slots, micro_batch_size=5, pad_to_fixed_width=False)
        f_padded, _ = pipe.slice_micro_batches(slots, micro_batch_size=5, pad_to_fixed_width=True)

        r_unpadded = self._run_reduction(f_unpadded)
        r_padded = self._run_reduction(f_padded)
        self.assertEqual(r_unpadded.mean_loss, r_padded.mean_loss)
        self.assertEqual(r_unpadded.mean_feature_grads, r_padded.mean_feature_grads)
        self.assertEqual(r_unpadded.reduction_digest, r_padded.reduction_digest)
        self.assertGreater(r_padded.stowed_count, r_unpadded.stowed_count)

    def test_empty_or_all_stowed_window_returns_zero_stats(self) -> None:
        empty = ShardGradientAccumulator.empty(self.version.version_id, len(self.version.weights))
        stats = self.reducer.finalize(empty)
        self.assertEqual(stats.active_count, 0)
        self.assertEqual(stats.mean_loss, 0.0)
        self.assertEqual(stats.mean_bias_grad, 0.0)
        self.assertEqual(stats.mean_feature_grads, (0.0,) * len(self.version.weights))

    def test_mismatched_version_accumulator_raises_value_error(self) -> None:
        a = ShardGradientAccumulator.empty("v0000", 6)
        b = ShardGradientAccumulator.empty("v0001", 6)
        with self.assertRaises(ValueError):
            a.combine(b)

    def test_quarantined_slots_excluded_from_gradient_and_loss(self) -> None:
        slots = generate_vlbi_schedule_window(
            count=20, seed=55, include_stowed=False, include_future=False, include_rfi_burst=True
        )
        pipe = DishIngestPipeline()
        frames, _ = pipe.slice_micro_batches(slots, micro_batch_size=10)
        norm_frames, _ = self.normalizer.normalize_frames(frames)
        rfi_report = self.arbiter.evaluate_window(norm_frames)
        reduced = self.reducer.reduce_all_frames(norm_frames, rfi_report)

        self.assertEqual(reduced.quarantined_count, rfi_report.quarantined_count)
        self.assertEqual(
            reduced.active_count + reduced.quarantined_count,
            rfi_report.active_evaluated,
        )


if __name__ == "__main__":
    unittest.main()
