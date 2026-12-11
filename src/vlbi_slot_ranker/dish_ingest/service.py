"""VLBI observation slot micro-batch slicing, stowed masking, and window cutoff."""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from typing import Iterable, Sequence

from vlbi_slot_ranker.dish_ingest.contracts import (
    AntennaSlotCandidate,
    IngestFrame,
    IngestPolicy,
    IngestReport,
    TaggedSlotRecord,
)


def canonical_slot_key(slot: AntennaSlotCandidate, ordinal: int = 0) -> tuple[str, str, int, int]:
    """Build deterministic canonical ordering key for a VLBI slot candidate."""
    return (slot.proposal_id, slot.station_code.upper(), int(slot.window_ts), int(ordinal))


def compute_slot_payload_digest(candidates: Sequence[AntennaSlotCandidate]) -> str:
    """Compute an order-independent SHA-256 fingerprint of a schedule batch payload.

    Every slot field contributes, so any altered observation slot under the same
    batch number is detected; arrival order does not affect the fingerprint,
    matching the order-invariant exact reduction semantics of the pipeline.
    """
    items = [
        (
            slot.proposal_id,
            slot.station_code.upper(),
            int(slot.window_ts),
            repr(float(slot.elevation_deg)),
            repr(float(slot.uv_coverage_idx)),
            repr(float(slot.pwv_mm)),
            repr(float(slot.system_temp_k)),
            repr(float(slot.slew_seconds)),
            repr(float(slot.rfi_occupancy_pct)),
            repr(float(slot.science_merit_score)),
            repr(float(slot.station_weight)),
            bool(slot.is_stowed_slot),
        )
        for slot in candidates
    ]
    encoded = json.dumps(sorted(items), separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def make_stowed_pad_slot(frame_index: int, pad_ordinal: int, window_ts: int) -> AntennaSlotCandidate:
    """Create a synthetic stowed-dish padding slot that contributes exact zero."""
    return AntennaSlotCandidate(
        f"__STOWED_PAD_F{frame_index:04d}_{pad_ordinal:02d}__", "STOWED",
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, True, window_ts,
    )


class DishIngestPipeline:
    """Ingests raw VLBI antenna slot candidates into masked, cutoff-safe frames."""

    def __init__(self, policy: IngestPolicy | None = None) -> None:
        self._policy = policy or IngestPolicy()
        if self._policy.micro_batch_size < 1:
            raise ValueError("micro_batch_size must be at least 1.")

    @property
    def policy(self) -> IngestPolicy:
        return self._policy

    def filter_and_tag(
        self, candidates: Iterable[AntennaSlotCandidate], *, cutoff_ts: int | None = None,
    ) -> tuple[list[TaggedSlotRecord], int, int, int]:
        """Filter future-window slots and tag stowed/zero-weight records."""
        effective_cutoff = self._policy.cutoff_ts if cutoff_ts is None else cutoff_ts
        tagged: list[TaggedSlotRecord] = []
        future_truncated = stowed_masked = accepted_active = 0
        occ: dict[tuple[str, str, int], int] = defaultdict(int)

        for raw in candidates:
            if effective_cutoff is not None and raw.window_ts > effective_cutoff:
                future_truncated += 1
                continue
            base_key = (raw.proposal_id, raw.station_code.upper(), int(raw.window_ts))
            key = canonical_slot_key(raw, occ[base_key])
            occ[base_key] += 1

            reason: str | None = None
            if raw.is_stowed_slot:
                reason = "stowed_dish_slot"
            elif not math.isfinite(raw.station_weight) or (
                raw.station_weight <= 0.0 and not self._policy.allow_zero_weight_active
            ):
                reason = "non_positive_station_weight"
            elif not math.isfinite(raw.science_merit_score):
                reason = "non_finite_science_merit"

            if reason is not None:
                stowed_masked += 1
                tagged.append(TaggedSlotRecord(raw, key, False, reason))
            else:
                accepted_active += 1
                tagged.append(TaggedSlotRecord(raw, key, True, None))
        return tagged, accepted_active, stowed_masked, future_truncated

    def slice_micro_batches(
        self,
        candidates: Sequence[AntennaSlotCandidate],
        *,
        micro_batch_size: int | None = None,
        cutoff_ts: int | None = None,
        pad_to_fixed_width: bool | None = None,
        canonical_sort: bool = False,
    ) -> tuple[list[IngestFrame], IngestReport]:
        """Slice accepted slots into micro-batches with optional fixed-width stowed padding."""
        batch_size = self._policy.micro_batch_size if micro_batch_size is None else micro_batch_size
        if batch_size < 1:
            raise ValueError("micro_batch_size must be at least 1.")
        do_pad = self._policy.pad_to_fixed_width if pad_to_fixed_width is None else pad_to_fixed_width
        effective_cutoff = self._policy.cutoff_ts if cutoff_ts is None else cutoff_ts

        tagged, accepted_active, stowed_masked, future_truncated = self.filter_and_tag(
            candidates, cutoff_ts=effective_cutoff
        )
        if canonical_sort:
            tagged.sort(key=lambda rec: rec.canonical_key)

        frames: list[IngestFrame] = []
        synthetic_padded = 0
        fallback_ts = effective_cutoff if effective_cutoff is not None else 0

        for start in range(0, len(tagged), batch_size):
            chunk = list(tagged[start : start + batch_size])
            frame_idx = len(frames)
            if do_pad and len(chunk) < batch_size:
                pad_ts = chunk[-1].slot.window_ts if chunk else fallback_ts
                for pad_i in range(batch_size - len(chunk)):
                    pad_slot = make_stowed_pad_slot(frame_idx, pad_i, pad_ts)
                    chunk.append(
                        TaggedSlotRecord(
                            pad_slot, canonical_slot_key(pad_slot, pad_i), False, "fixed_width_stowed_padding"
                        )
                    )
                    synthetic_padded += 1

            active_in = sum(1 for r in chunk if r.mask_active)
            frames.append(IngestFrame(frame_idx, "ALL", tuple(chunk), active_in, len(chunk) - active_in))

        report = IngestReport(
            len(candidates), accepted_active, stowed_masked + synthetic_padded,
            future_truncated, synthetic_padded, len(frames), effective_cutoff,
        )
        return frames, report

    def shard_by_station(
        self, candidates: Sequence[AntennaSlotCandidate], *, cutoff_ts: int | None = None,
    ) -> tuple[dict[str, list[IngestFrame]], IngestReport]:
        """Partition cutoff-filtered slots deterministically by VLBI station code."""
        effective_cutoff = self._policy.cutoff_ts if cutoff_ts is None else cutoff_ts
        tagged, accepted_active, stowed_masked, future_truncated = self.filter_and_tag(
            candidates, cutoff_ts=effective_cutoff
        )
        by_station: dict[str, list[TaggedSlotRecord]] = defaultdict(list)
        for rec in tagged:
            by_station[rec.slot.station_code.upper()].append(rec)

        sharded: dict[str, list[IngestFrame]] = {}
        total_frames = 0
        for station_code in sorted(by_station):
            recs = sorted(by_station[station_code], key=lambda r: r.canonical_key)
            active_in = sum(1 for r in recs if r.mask_active)
            sharded[station_code] = [
                IngestFrame(total_frames, station_code, tuple(recs), active_in, len(recs) - active_in)
            ]
            total_frames += 1

        report = IngestReport(
            len(candidates), accepted_active, stowed_masked, future_truncated, 0, total_frames, effective_cutoff
        )
        return sharded, report
