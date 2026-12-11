"""Unit tests for shift-invariant VLBI baseline_norm scaling, sentinels, and zero-variance guard."""

from __future__ import annotations

import math
import unittest

from vlbi_slot_ranker.baseline_norm import BaselineNormalizer
from vlbi_slot_ranker.dish_ingest import AntennaSlotCandidate, DishIngestPipeline, IngestPolicy
from vlbi_slot_ranker.obs_vault import ObsVaultStore


def _make_slot(
    proposal: str,
    station: str,
    *,
    elev: float = 48.0,
    uv: float = 0.72,
    pwv: float = 2.5,
    tsys: float = 130.0,
    slew: float = 45.0,
    rfi: float = 8.0,
    stowed: bool = False,
    ts: int = 1760001000,
) -> AntennaSlotCandidate:
    return AntennaSlotCandidate(
        proposal_id=proposal,
        station_code=station,
        elevation_deg=elev,
        uv_coverage_idx=uv,
        pwv_mm=pwv,
        system_temp_k=tsys,
        slew_seconds=slew,
        rfi_occupancy_pct=rfi,
        science_merit_score=0.75,
        station_weight=0.0 if stowed else 1.0,
        is_stowed_slot=stowed,
        window_ts=ts,
    )


class TestBaselineNorm(unittest.TestCase):
    def setUp(self) -> None:
        self.vault = ObsVaultStore(":memory:")
        self.normalizer = BaselineNormalizer(self.vault)

    def tearDown(self) -> None:
        self.vault.close()

    def test_large_offset_tsys_and_slew_shift_invariance(self) -> None:
        base_slots = [
            _make_slot("P1", "ALMA", elev=30.0, uv=0.50, pwv=1.5, tsys=110.25, slew=30.5, rfi=5.0),
            _make_slot("P1", "IRAM", elev=50.0, uv=0.70, pwv=3.0, tsys=145.50, slew=62.25, rfi=12.0),
            _make_slot("P2", "JCMT", elev=70.0, uv=0.90, pwv=4.5, tsys=182.75, slew=95.0, rfi=20.0),
            _make_slot("P2", "SPT", elev=60.0, uv=0.80, pwv=2.0, tsys=128.00, slew=48.75, rfi=9.0),
        ]
        shifted_slots = [
            _make_slot(
                s.proposal_id,
                s.station_code,
                elev=s.elevation_deg,
                uv=s.uv_coverage_idx,
                pwv=s.pwv_mm,
                tsys=s.system_temp_k + 1e8,
                slew=s.slew_seconds + 1e8,
                rfi=s.rfi_occupancy_pct,
            )
            for s in base_slots
        ]

        pipe = DishIngestPipeline()
        base_frames, _ = pipe.slice_micro_batches(base_slots, micro_batch_size=2)
        shift_frames, _ = pipe.slice_micro_batches(shifted_slots, micro_batch_size=2)

        base_norm, base_stats = self.normalizer.normalize_frames(base_frames)
        shift_norm, shift_stats = self.normalizer.normalize_frames(shift_frames)

        # Standard deviations and normalized vectors must match under +1e8 shift.
        for std_a, std_b in zip(base_stats.stds, shift_stats.stds):
            self.assertAlmostEqual(std_a, std_b, places=12)
        flat_base = [item for frame in base_norm for item in frame]
        flat_shift = [item for frame in shift_norm for item in frame]
        for a, b in zip(flat_base, flat_shift):
            for va, vb in zip(a.features, b.features):
                self.assertAlmostEqual(va, vb, places=12)

    def test_zero_variance_constant_feature_guard(self) -> None:
        slots = [
            _make_slot("P1", "ALMA", elev=45.0, uv=0.60, pwv=2.0, tsys=120.0, slew=40.0, rfi=10.0),
            _make_slot("P1", "IRAM", elev=45.0, uv=0.80, pwv=2.0, tsys=150.0, slew=40.0, rfi=10.0),
            _make_slot("P2", "JCMT", elev=45.0, uv=0.90, pwv=2.0, tsys=180.0, slew=40.0, rfi=10.0),
        ]
        pipe = DishIngestPipeline()
        tagged, _, _, _ = pipe.filter_and_tag(slots)
        normalized, stats = self.normalizer.fit_and_normalize_records(tagged)

        self.assertIn("elevation_deg", stats.zero_variance_features)
        self.assertIn("neg_pwv_mm", stats.zero_variance_features)
        self.assertIn("neg_slew_seconds", stats.zero_variance_features)
        self.assertIn("clean_spectrum_ratio", stats.zero_variance_features)
        for item in normalized:
            self.assertTrue(all(math.isfinite(v) for v in item.features))
            self.assertEqual(item.features[0], 0.0)
            self.assertEqual(item.features[2], 0.0)
            self.assertEqual(item.features[4], 0.0)
            self.assertEqual(item.features[5], 0.0)

    def test_weather_telemetry_sentinels_isolated_from_statistics(self) -> None:
        clean_slots = [
            _make_slot("P1", "ALMA", elev=30.0, pwv=2.0, tsys=120.0),
            _make_slot("P1", "IRAM", elev=60.0, pwv=4.0, tsys=160.0),
        ]
        with_sentinel = clean_slots + [
            _make_slot("P2", "JCMT", elev=45.0, pwv=-999.0, tsys=140.0),
            _make_slot("P2", "SPT", elev=135.0, pwv=math.inf, tsys=math.nan),
        ]
        pipe = DishIngestPipeline()
        t_clean, _, _, _ = pipe.filter_and_tag(clean_slots)
        t_sent, _, _, _ = pipe.filter_and_tag(with_sentinel)

        _, stats_clean = self.normalizer.fit_and_normalize_records(t_clean)
        norm_sent, stats_sent = self.normalizer.fit_and_normalize_records(t_sent)

        # PWV mean and std must remain identical to clean slots despite -999 and +inf sentinels.
        self.assertAlmostEqual(stats_sent.means[2], stats_clean.means[2], places=12)
        self.assertAlmostEqual(stats_sent.stds[2], stats_clean.stds[2], places=12)
        self.assertEqual(stats_sent.sentinel_isolation_count, 4)
        self.assertIn("neg_pwv_mm", norm_sent[2].sentinel_fields)
        self.assertEqual(norm_sent[2].features[2], 0.0)
        self.assertTrue(all(math.isfinite(v) for v in norm_sent[3].features))

    def test_stowed_slots_emit_exact_zero_and_do_not_shift_stats(self) -> None:
        active_only = [
            _make_slot("P1", "ALMA", elev=30.0, uv=0.5, pwv=1.0, tsys=110.0, slew=30.0, rfi=5.0),
            _make_slot("P1", "IRAM", elev=70.0, uv=0.9, pwv=5.0, tsys=190.0, slew=90.0, rfi=25.0),
        ]
        with_stowed = active_only + [
            _make_slot("PAD", "STOWED", elev=89.0, uv=0.99, pwv=490.0, tsys=9999.0, stowed=True),
        ]
        pipe = DishIngestPipeline(IngestPolicy(micro_batch_size=2, pad_to_fixed_width=True))
        f1, _ = pipe.slice_micro_batches(active_only, pad_to_fixed_width=False)
        f2, _ = pipe.slice_micro_batches(with_stowed, pad_to_fixed_width=True)

        _, s1 = self.normalizer.normalize_frames(f1)
        norm2, s2 = self.normalizer.normalize_frames(f2)

        self.assertEqual(s1.means, s2.means)
        self.assertEqual(s1.stds, s2.stds)
        stowed_items = [item for frame in norm2 for item in frame if not item.is_active]
        self.assertGreaterEqual(len(stowed_items), 2)
        for item in stowed_items:
            self.assertEqual(item.features, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0))

    def test_moment_merging_invariant_across_micro_batch_sizes(self) -> None:
        slots = [
            _make_slot(f"P{i % 3}", ["ALMA", "IRAM", "JCMT", "SPT"][i % 4],
                       elev=25.0 + i * 5.0, uv=0.4 + i * 0.05, pwv=1.0 + i * 0.4,
                       tsys=100.0 + i * 11.0, slew=20.0 + i * 7.0, rfi=4.0 + i * 2.0)
            for i in range(9)
        ]
        pipe = DishIngestPipeline()
        f_single, _ = pipe.slice_micro_batches(slots, micro_batch_size=1)
        f_micro, _ = pipe.slice_micro_batches(slots, micro_batch_size=4, pad_to_fixed_width=True)
        f_full, _ = pipe.slice_micro_batches(slots, micro_batch_size=9)

        _, st_single = self.normalizer.normalize_frames(f_single)
        _, st_micro = self.normalizer.normalize_frames(f_micro)
        _, st_full = self.normalizer.normalize_frames(f_full)

        self.assertEqual(st_single.means, st_full.means)
        self.assertEqual(st_micro.means, st_full.means)
        self.assertEqual(st_single.stds, st_full.stds)
        self.assertEqual(st_micro.stds, st_full.stds)

    def test_version_pinning_binds_to_vault_active_version(self) -> None:
        active = self.vault.get_active_version()
        self.assertEqual(self.normalizer.version_record.version_id, active.version_id)
        pipe = DishIngestPipeline()
        frames, _ = pipe.slice_micro_batches([_make_slot("P1", "ALMA")])
        norm_frames, stats = self.normalizer.normalize_frames(frames)
        self.assertEqual(stats.version_id, active.version_id)
        self.assertEqual(norm_frames[0][0].version_id, active.version_id)


if __name__ == "__main__":
    unittest.main()
