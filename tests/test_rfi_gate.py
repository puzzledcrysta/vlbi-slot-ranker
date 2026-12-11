"""Unit tests for VLBI rfi_gate outlier detection, attenuation, and quality arbitration."""

from __future__ import annotations

import unittest

from vlbi_slot_ranker.baseline_norm import BaselineNormalizer
from vlbi_slot_ranker.dish_ingest import AntennaSlotCandidate, DishIngestPipeline
from vlbi_slot_ranker.obs_vault import ObsVaultStore
from vlbi_slot_ranker.rfi_gate import RfiGateArbiter, RfiGatePolicy, compute_exact_median_and_mad


def _slot(
    proposal: str,
    station: str,
    *,
    rfi: float = 5.0,
    tsys: float = 135.0,
    stowed: bool = False,
) -> AntennaSlotCandidate:
    return AntennaSlotCandidate(
        proposal_id=proposal,
        station_code=station,
        elevation_deg=50.0,
        uv_coverage_idx=0.75,
        pwv_mm=2.2,
        system_temp_k=tsys,
        slew_seconds=45.0,
        rfi_occupancy_pct=rfi,
        science_merit_score=0.80,
        station_weight=0.0 if stowed else 1.0,
        is_stowed_slot=stowed,
        window_ts=1760001000,
    )


class TestRfiGate(unittest.TestCase):
    def setUp(self) -> None:
        self.vault = ObsVaultStore(":memory:")
        self.normalizer = BaselineNormalizer(self.vault)
        self.pipeline = DishIngestPipeline()
        self.arbiter = RfiGateArbiter(RfiGatePolicy(min_clean_stations_per_proposal=2))

    def tearDown(self) -> None:
        self.vault.close()

    def test_severe_rfi_station_is_quarantined_with_zero_attenuation(self) -> None:
        slots = [
            _slot("VLBI-01", "ALMA", rfi=5.0),
            _slot("VLBI-01", "IRAM", rfi=10.0),
            _slot("VLBI-01", "JCMT", rfi=82.5),
        ]
        frames, _ = self.pipeline.slice_micro_batches(slots)
        norm_frames, _ = self.normalizer.normalize_frames(frames)
        report = self.arbiter.evaluate_window(norm_frames)

        self.assertEqual(report.quarantined_count, 1)
        self.assertEqual(report.clean_count, 2)
        q = report.quarantined_verdicts[0]
        self.assertEqual(q.station_code, "JCMT")
        self.assertEqual(q.attenuation, 0.0)
        self.assertTrue(q.is_quarantined)
        self.assertEqual(q.decision, "QUARANTINED")

    def test_moderate_rfi_applies_smooth_attenuation_downweighting(self) -> None:
        slots = [
            _slot("VLBI-01", "ALMA", rfi=8.0),
            _slot("VLBI-01", "IRAM", rfi=35.0),
            _slot("VLBI-01", "JCMT", rfi=55.0),
        ]
        frames, _ = self.pipeline.slice_micro_batches(slots)
        norm_frames, _ = self.normalizer.normalize_frames(frames)
        report = self.arbiter.evaluate_window(norm_frames)

        by_station = {v.station_code: v for v in report.verdicts_by_key.values()}
        self.assertEqual(by_station["ALMA"].attenuation, 1.0)
        self.assertGreater(by_station["IRAM"].attenuation, by_station["JCMT"].attenuation)
        self.assertGreater(by_station["JCMT"].attenuation, 0.0)
        self.assertEqual(by_station["IRAM"].decision, "DOWNWEIGHTED")
        self.assertEqual(by_station["JCMT"].decision, "DOWNWEIGHTED")

    def test_extreme_tsys_mad_outlier_quarantined_even_with_low_rfi(self) -> None:
        slots = [
            _slot("VLBI-01", "ALMA", rfi=5.0, tsys=120.0),
            _slot("VLBI-01", "IRAM", rfi=6.0, tsys=125.0),
            _slot("VLBI-01", "JCMT", rfi=4.0, tsys=130.0),
            _slot("VLBI-01", "SPT", rfi=5.0, tsys=128.0),
            _slot("VLBI-01", "LMT", rfi=7.0, tsys=980.0),
        ]
        frames, _ = self.pipeline.slice_micro_batches(slots)
        norm_frames, _ = self.normalizer.normalize_frames(frames)
        report = self.arbiter.evaluate_window(norm_frames)

        by_station = {v.station_code: v for v in report.verdicts_by_key.values()}
        self.assertTrue(by_station["LMT"].is_quarantined)
        self.assertEqual(by_station["LMT"].attenuation, 0.0)
        self.assertIn("extreme_tsys_outlier", by_station["LMT"].reason)

    def test_stowed_slots_skipped_and_never_counted_as_quarantined(self) -> None:
        slots = [
            _slot("VLBI-01", "ALMA", rfi=5.0),
            _slot("VLBI-01", "STOWED", rfi=99.0, stowed=True),
        ]
        frames, _ = self.pipeline.slice_micro_batches(slots)
        norm_frames, _ = self.normalizer.normalize_frames(frames)
        report = self.arbiter.evaluate_window(norm_frames)

        self.assertEqual(report.active_evaluated, 1)
        self.assertEqual(report.stowed_skipped, 1)
        self.assertEqual(report.quarantined_count, 0)

    def test_proposal_baseline_quality_threshold_arbitration(self) -> None:
        slots = [
            _slot("PROP-GOOD", "ALMA", rfi=5.0),
            _slot("PROP-GOOD", "IRAM", rfi=12.0),
            _slot("PROP-GOOD", "JCMT", rfi=88.0),
            _slot("PROP-WEAK", "ALMA", rfi=6.0),
            _slot("PROP-WEAK", "SPT", rfi=90.0),
            _slot("PROP-WEAK", "LMT", rfi=85.0),
        ]
        frames, _ = self.pipeline.slice_micro_batches(slots)
        norm_frames, _ = self.normalizer.normalize_frames(frames)
        report = self.arbiter.evaluate_window(norm_frames)

        statuses = {ps.proposal_id: ps for ps in report.proposal_statuses}
        self.assertTrue(statuses["PROP-GOOD"].meets_baseline_threshold)
        self.assertFalse(statuses["PROP-WEAK"].meets_baseline_threshold)
        self.assertEqual(statuses["PROP-WEAK"].quarantined_stations, 2)

    def test_exact_median_and_mad_order_and_shift_invariant(self) -> None:
        base = [120.0, 126.0, 130.0, 134.0, 140.0]
        shifted_shuffled = [v + 1e8 for v in reversed(base)]
        med_a, mad_a = compute_exact_median_and_mad(base)
        med_b, mad_b = compute_exact_median_and_mad(shifted_shuffled)
        self.assertEqual(float(med_b - med_a), 1e8)
        self.assertEqual(mad_a, mad_b)


if __name__ == "__main__":
    unittest.main()
