"""Unit tests for VLBI array_bench 5-mode parity fuzzer, fault replay, and memory bench."""

from __future__ import annotations

import unittest

from vlbi_slot_ranker.array_bench import ArrayBenchSuite, generate_vlbi_schedule_window


class TestArrayBench(unittest.TestCase):
    def setUp(self) -> None:
        self.suite = ArrayBenchSuite()

    def test_five_mode_parity_replay_is_bit_exact_and_order_identical(self) -> None:
        report = self.suite.run_five_mode_parity_replay(count=48, seed=1113, top_k=6)
        self.assertTrue(report.all_modes_bit_exact)
        self.assertTrue(report.top_k_order_identical)
        self.assertEqual(report.max_weight_delta, 0.0)
        self.assertEqual(report.max_loss_delta, 0.0)
        self.assertEqual(len(report.modes), 5)

    def test_five_mode_parity_holds_across_multiple_random_seeds(self) -> None:
        for seed in (17, 42, 999):
            report = self.suite.run_five_mode_parity_replay(count=20, seed=seed, top_k=5)
            self.assertTrue(report.all_modes_bit_exact, f"seed {seed} drifted")
            self.assertTrue(report.top_k_order_identical, f"seed {seed} top-k diverged")

    def test_fault_and_rollback_dirty_state_replay_passes_all_guards(self) -> None:
        report = self.suite.run_fault_and_rollback_replay()
        self.assertTrue(report.optimistic_lock_rejected)
        self.assertTrue(report.idempotent_replay_verified)
        self.assertTrue(report.anomalous_hold_verified)
        self.assertTrue(report.rollback_clean_state_verified)
        self.assertEqual(report.post_rollback_quarantine_count, 0)
        self.assertTrue(report.restored_digest_matches)
        self.assertTrue(report.passed)

    def test_streaming_memory_benchmark_runs_bounded_linear_memory(self) -> None:
        report = self.suite.run_streaming_memory_bench(total_items=60, batches=6)
        self.assertEqual(report.total_items, 60)
        self.assertEqual(report.batch_count, 6)
        self.assertGreater(report.slots_per_sec, 0.0)
        self.assertTrue(report.bounded_memory_ok)
        self.assertEqual(report.final_version, "v0006")

    def test_synthetic_generator_is_deterministic_and_includes_edge_cases(self) -> None:
        a = generate_vlbi_schedule_window(count=40, seed=555, cutoff_ts=1760003600)
        b = generate_vlbi_schedule_window(count=40, seed=555, cutoff_ts=1760003600)
        self.assertEqual(a, b)
        self.assertTrue(any(s.is_stowed_slot for s in a))
        self.assertTrue(any(s.window_ts > 1760003600 for s in a))
        self.assertTrue(any(s.rfi_occupancy_pct >= 65.0 for s in a))
        self.assertTrue(any(s.pwv_mm < 0.0 for s in a))

    def test_streaming_bench_invalid_args_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            self.suite.run_streaming_memory_bench(total_items=0, batches=5)
        with self.assertRaises(ValueError):
            self.suite.run_streaming_memory_bench(total_items=10, batches=0)

    def test_concurrent_rollback_stress_preserves_invariants_within_limits(self) -> None:
        report = self.suite.run_concurrent_rollback_stress(workers=8, rounds=20)
        self.assertEqual(report.error_count, 0)
        self.assertTrue(report.chain_integrity_ok)
        self.assertTrue(report.state_integrity_ok)
        self.assertTrue(report.revoked_reclaim_blocked)
        self.assertGreater(report.rollback_count, 0)
        self.assertGreater(report.reclaim_count, 0)
        self.assertGreater(report.revoked_commit_count, 0)
        self.assertTrue(report.within_limits)
        self.assertLessEqual(report.peak_memory_kib, report.memory_limit_kib)
        self.assertLessEqual(report.elapsed_ms, report.elapsed_limit_ms)
        self.assertTrue(report.passed)

    def test_concurrent_rollback_stress_invalid_args_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            self.suite.run_concurrent_rollback_stress(workers=0, rounds=5)
        with self.assertRaises(ValueError):
            self.suite.run_concurrent_rollback_stress(workers=4, rounds=0)


if __name__ == "__main__":
    unittest.main()
