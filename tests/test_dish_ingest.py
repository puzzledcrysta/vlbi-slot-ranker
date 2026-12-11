"""Unit tests for VLBI dish_ingest micro-batch slicing, stowed masking, and window cutoff."""

from __future__ import annotations

import math
import unittest

from vlbi_slot_ranker.dish_ingest import (
    AntennaSlotCandidate,
    DishIngestPipeline,
    IngestPolicy,
    canonical_slot_key,
)


def _slot(
    proposal: str = "VLBI-26B-001",
    station: str = "ALMA",
    window_ts: int = 1760001000,
    is_stowed: bool = False,
    weight: float = 1.2,
    merit: float = 0.82,
) -> AntennaSlotCandidate:
    return AntennaSlotCandidate(
        proposal_id=proposal,
        station_code=station,
        elevation_deg=52.0,
        uv_coverage_idx=0.78,
        pwv_mm=2.1,
        system_temp_k=135.0,
        slew_seconds=45.0,
        rfi_occupancy_pct=6.0,
        science_merit_score=merit,
        station_weight=weight,
        is_stowed_slot=is_stowed,
        window_ts=window_ts,
    )


class TestDishIngest(unittest.TestCase):
    def test_stowed_and_fixed_width_padding_slots_tagged_zero_contribution(self) -> None:
        pipeline = DishIngestPipeline(
            IngestPolicy(micro_batch_size=4, pad_to_fixed_width=True)
        )
        candidates = [
            _slot("VLBI-01", "ALMA"),
            _slot("VLBI-01", "IRAM", is_stowed=True),
            _slot("VLBI-02", "JCMT"),
            _slot("VLBI-02", "SPT"),
            _slot("VLBI-03", "LMT"),
        ]
        frames, report = pipeline.slice_micro_batches(candidates)
        self.assertEqual(len(frames), 2)
        self.assertEqual(len(frames[0].records), 4)
        self.assertEqual(len(frames[1].records), 4)
        self.assertEqual(report.accepted_active, 4)
        self.assertEqual(report.synthetic_padded, 3)
        self.assertEqual(report.stowed_masked, 4)

        padded = [r for r in frames[1].records if not r.mask_active]
        self.assertEqual(len(padded), 3)
        for rec in padded:
            self.assertTrue(rec.slot.is_stowed_slot)
            self.assertEqual(rec.slot.station_weight, 0.0)
            self.assertEqual(rec.exclusion_reason, "fixed_width_stowed_padding")

    def test_future_schedule_window_cutoff_isolation(self) -> None:
        cutoff = 1760002000
        pipeline = DishIngestPipeline(IngestPolicy(cutoff_ts=cutoff, micro_batch_size=8))
        candidates = [
            _slot("VLBI-01", "ALMA", window_ts=cutoff - 600),
            _slot("VLBI-01", "IRAM", window_ts=cutoff),
            _slot("VLBI-02", "JCMT", window_ts=cutoff + 1),
            _slot("VLBI-03", "SPT", window_ts=cutoff + 3600),
        ]
        frames, report = pipeline.slice_micro_batches(candidates)
        self.assertEqual(report.accepted_active, 2)
        self.assertEqual(report.future_truncated, 2)
        accepted_ts = [rec.slot.window_ts for f in frames for rec in f.records]
        self.assertTrue(all(ts <= cutoff for ts in accepted_ts))

    def test_station_sharding_preserves_canonical_key_order(self) -> None:
        pipeline = DishIngestPipeline(IngestPolicy(cutoff_ts=1760005000))
        candidates = [
            _slot("VLBI-02", "JCMT", window_ts=1760001800),
            _slot("VLBI-01", "ALMA", window_ts=1760001200),
            _slot("VLBI-01", "JCMT", window_ts=1760001000),
            _slot("VLBI-02", "ALMA", window_ts=1760001500),
        ]
        sharded, report = pipeline.shard_by_station(candidates)
        self.assertEqual(sorted(sharded.keys()), ["ALMA", "JCMT"])
        self.assertEqual(report.accepted_active, 4)
        jcmt_keys = [r.canonical_key for r in sharded["JCMT"][0].records]
        self.assertEqual(jcmt_keys, sorted(jcmt_keys))
        self.assertEqual(jcmt_keys[0][0], "VLBI-01")

    def test_non_positive_weight_and_non_finite_merit_are_masked(self) -> None:
        pipeline = DishIngestPipeline()
        candidates = [
            _slot("VLBI-01", "ALMA", weight=1.0),
            _slot("VLBI-01", "IRAM", weight=0.0),
            _slot("VLBI-01", "JCMT", weight=-0.5),
            _slot("VLBI-01", "SPT", merit=math.nan),
        ]
        tagged, active, stowed, truncated = pipeline.filter_and_tag(candidates)
        self.assertEqual(active, 1)
        self.assertEqual(stowed, 3)
        self.assertEqual(truncated, 0)
        reasons = {r.slot.station_code: r.exclusion_reason for r in tagged}
        self.assertIsNone(reasons["ALMA"])
        self.assertEqual(reasons["IRAM"], "non_positive_station_weight")
        self.assertEqual(reasons["JCMT"], "non_positive_station_weight")
        self.assertEqual(reasons["SPT"], "non_finite_science_merit")

    def test_duplicate_proposal_station_ts_receive_distinct_ordinals(self) -> None:
        pipeline = DishIngestPipeline()
        c1 = _slot("VLBI-01", "ALMA", window_ts=1760001000)
        c2 = _slot("VLBI-01", "ALMA", window_ts=1760001000)
        tagged, _, _, _ = pipeline.filter_and_tag([c1, c2])
        self.assertEqual(tagged[0].canonical_key, canonical_slot_key(c1, 0))
        self.assertEqual(tagged[1].canonical_key, canonical_slot_key(c2, 1))

    def test_invalid_micro_batch_size_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            DishIngestPipeline(IngestPolicy(micro_batch_size=0))
        pipeline = DishIngestPipeline()
        with self.assertRaises(ValueError):
            pipeline.slice_micro_batches([_slot()], micro_batch_size=0)


if __name__ == "__main__":
    unittest.main()
