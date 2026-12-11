"""Five-mode parity replay fuzzer, rollback dirty-state replay, and streaming memory bench."""

from __future__ import annotations

import random
import time
import tracemalloc
from typing import Sequence

from vlbi_slot_ranker.array_bench.contracts import (
    FaultReplayReport,
    FiveModeParityReport,
    ModeParitySnapshot,
    StreamingBenchReport,
)
from vlbi_slot_ranker.array_merge.service import ArrayMergeReducer
from vlbi_slot_ranker.baseline_norm.service import BaselineNormalizer
from vlbi_slot_ranker.dish_ingest.contracts import AntennaSlotCandidate, IngestPolicy
from vlbi_slot_ranker.dish_ingest.service import DishIngestPipeline
from vlbi_slot_ranker.obs_vault.contracts import OptimisticLockConflictError
from vlbi_slot_ranker.obs_vault.service import ObsVaultStore
from vlbi_slot_ranker.rfi_gate.service import RfiGateArbiter
from vlbi_slot_ranker.slot_reconcile.service import SlotReconcileCoordinator
from vlbi_slot_ranker.window_rank.service import WindowRankEngine

VLBI_STATIONS: tuple[str, ...] = ("ALMA", "IRAM", "JCMT", "SPT", "NOEMA", "LMT", "APEX", "SMT")


def generate_vlbi_schedule_window(
    *, count: int = 48, seed: int = 202611, base_ts: int = 1760000000, cutoff_ts: int = 1760003600,
    tsys_offset: float = 0.0, slew_offset: float = 0.0, include_stowed: bool = True,
    include_future: bool = True, include_rfi_burst: bool = True, include_sentinels: bool = True,
) -> list[AntennaSlotCandidate]:
    """Generate deterministic realistic multi-station VLBI observation slot candidates."""
    rng = random.Random(seed)
    proposals = [f"VLBI-26B-{idx:03d}" for idx in range(1, max(4, count // 6) + 1)]
    slots: list[AntennaSlotCandidate] = []
    for i in range(count):
        is_stowed = include_stowed and (i % 9 == 4)
        is_future = include_future and (i % 13 == 11)
        window_ts = (cutoff_ts + 900 + i * 30) if is_future else (base_ts + (i % 12) * 180)
        elev, uv = rng.uniform(18.0, 84.0), rng.uniform(0.35, 0.98)
        pwv = -999.0 if (include_sentinels and not is_stowed and not is_future and i % 17 == 6) else rng.uniform(0.8, 7.5)
        tsys, slew = tsys_offset + rng.uniform(95.0, 210.0), slew_offset + rng.uniform(20.0, 165.0)
        if include_rfi_burst and not is_stowed and not is_future and i % 15 == 7:
            rfi_pct = rng.uniform(72.0, 96.0)
        elif include_rfi_burst and not is_stowed and not is_future and i % 10 == 5:
            rfi_pct = rng.uniform(30.0, 52.0)
        else:
            rfi_pct = rng.uniform(1.0, 18.0)
        merit = 0.35 * (elev / 90.0) + 0.35 * uv - 0.08 * (max(pwv, 0.0) / 10.0) + 0.25 * (1.0 - rfi_pct / 100.0) + rng.uniform(-0.04, 0.04)
        slots.append(
            AntennaSlotCandidate(
                proposals[i % len(proposals)], VLBI_STATIONS[i % len(VLBI_STATIONS)],
                elev, uv, pwv, tsys, slew, rfi_pct, merit,
                0.0 if is_stowed else rng.uniform(0.6, 2.2), is_stowed, window_ts,
            )
        )
    return slots


class ArrayBenchSuite:
    """Runs 5-mode parity verification, fault/rollback replay, and memory benchmarks."""

    def _run_mode(
        self, *, mode_name: str, candidates: Sequence[AntennaSlotCandidate],
        cutoff_ts: int, vault: ObsVaultStore, top_k: int,
    ) -> tuple[ModeParitySnapshot, int]:
        ver = vault.get_active_version()
        pipe = DishIngestPipeline(IngestPolicy(cutoff_ts=cutoff_ts))
        if mode_name == "single_slot":
            frames, _ = pipe.slice_micro_batches(candidates, micro_batch_size=1)
        elif mode_name == "micro_batch":
            frames, _ = pipe.slice_micro_batches(candidates, micro_batch_size=5, pad_to_fixed_width=True)
        elif mode_name == "full_window":
            frames, _ = pipe.slice_micro_batches(candidates, micro_batch_size=max(len(candidates), 1), canonical_sort=True)
        elif mode_name == "shuffled":
            shuffled = list(candidates)
            random.Random(99173).shuffle(shuffled)
            frames, _ = pipe.slice_micro_batches(shuffled, micro_batch_size=4, pad_to_fixed_width=True)
        elif mode_name == "station_sharded":
            sharded, _ = pipe.shard_by_station(candidates)
            frames = [f for grp in sharded.values() for f in grp]
        else:
            raise ValueError(f"Unsupported parity mode: {mode_name}")

        norm_frames, _ = BaselineNormalizer(pinned_version=ver).normalize_frames(frames)
        rfi_report = RfiGateArbiter().evaluate_window(norm_frames)
        reduced = ArrayMergeReducer(ver.version_id, ver.weights, ver.bias).reduce_all_frames(norm_frames, rfi_report)
        engine = WindowRankEngine()
        update = engine.compute_weight_update(ver, reduced)
        allocs, _ = engine.allocate_top_k(norm_frames, update.updated_weights, update.updated_bias, rfi_report=rfi_report, top_k=top_k)
        snap = ModeParitySnapshot(
            mode_name, reduced.mean_loss, update.updated_weights, update.updated_bias,
            reduced.reduction_digest, tuple((a.proposal_id, a.station_code, a.window_ts) for a in allocs),
        )
        return snap, reduced.active_count

    def run_five_mode_parity_replay(
        self, *, count: int = 64, seed: int = 202611, top_k: int = 8,
    ) -> FiveModeParityReport:
        """Execute all 5 modes over identical VLBI candidates and assert exact parity."""
        cutoff_ts = 1760003600
        candidates = generate_vlbi_schedule_window(count=count, seed=seed, cutoff_ts=cutoff_ts, tsys_offset=1e8, slew_offset=1e7)
        vault = ObsVaultStore(":memory:")
        try:
            snapshots, active_count = [], 0
            for mode in ("single_slot", "micro_batch", "full_window", "shuffled", "station_sharded"):
                snap, active_count = self._run_mode(mode_name=mode, candidates=candidates, cutoff_ts=cutoff_ts, vault=vault, top_k=top_k)
                snapshots.append(snap)
        finally:
            vault.close()

        ref = snapshots[0]
        max_w_delta = max_l_delta = 0.0
        all_bit_exact = top_k_same = True
        for snap in snapshots[1:]:
            diffs = [abs(a - b) for a, b in zip(ref.updated_weights, snap.updated_weights)]
            diffs.append(abs(ref.updated_bias - snap.updated_bias))
            max_w_delta = max(max_w_delta, max(diffs))
            max_l_delta = max(max_l_delta, abs(ref.mean_loss - snap.mean_loss))
            if (snap.updated_weights, snap.updated_bias, snap.mean_loss, snap.reduction_digest) != (
                ref.updated_weights, ref.updated_bias, ref.mean_loss, ref.reduction_digest
            ):
                all_bit_exact = False
            if snap.top_k_keys != ref.top_k_keys:
                top_k_same = False

        return FiveModeParityReport(
            seed, len(candidates), active_count, all_bit_exact, max_w_delta, max_l_delta, top_k_same, tuple(snapshots)
        )

    def run_fault_and_rollback_replay(self) -> FaultReplayReport:
        """Replay optimistic-lock conflicts, idempotent retries, holds, and rollback isolation."""
        vault = ObsVaultStore(":memory:")
        try:
            coord = SlotReconcileCoordinator(vault)
            v0 = vault.get_active_version()
            snap_v0 = vault.get_snapshot(v0.version_id)

            batch1 = generate_vlbi_schedule_window(count=32, seed=41, include_rfi_burst=True)
            res1 = coord.process_schedule_batch(batch_id="replay-batch-001", candidates=batch1, cutoff_ts=1760003600, expected_version=v0.version_id, commit=True)
            assert res1.commit_receipt is not None
            v1_id = res1.commit_receipt.result_version

            res1_retry = coord.process_schedule_batch(batch_id="replay-batch-001", candidates=batch1, cutoff_ts=1760003600, expected_version=v0.version_id, commit=True)
            idempotent_ok = bool(res1_retry.commit_receipt and res1_retry.commit_receipt.idempotent_replay and vault.get_active_version().version_id == v1_id)

            lock_rejected = False
            try:
                coord.process_schedule_batch(
                    batch_id="replay-batch-stale",
                    candidates=generate_vlbi_schedule_window(count=20, seed=42),
                    cutoff_ts=1760003600, expected_version=v0.version_id, commit=True,
                )
            except OptimisticLockConflictError:
                lock_rejected = True

            storm = [
                AntennaSlotCandidate(f"VLBI-STORM-{i:02d}", VLBI_STATIONS[i % 8], 40.0 + i, 0.7, 2.0, 140.0 + i, 50.0, 92.0, 0.8, 1.0, False, 1760001000 + i * 60)
                for i in range(8)
            ]
            storm_res = coord.process_schedule_batch(batch_id="replay-batch-storm", candidates=storm, cutoff_ts=1760003600, expected_version=v1_id, commit=True)
            hold_ok = bool(storm_res.reconcile_report.hold_triggered and storm_res.commit_receipt and storm_res.commit_receipt.status == "HELD" and vault.get_active_version().version_id == v1_id)

            rb = vault.rollback_to_version(v0.version_id)
            restored = vault.get_active_version()
            post_q = vault.list_active_quarantine()
            clean_rb = restored.version_id == v0.version_id and restored.weights == snap_v0.weights and restored.bias == snap_v0.bias and len(post_q) == 0
            digest_ok = rb.snapshot_digest_hex == snap_v0.digest_hex
        finally:
            vault.close()

        return FaultReplayReport(
            lock_rejected, idempotent_ok, hold_ok, clean_rb, len(post_q), digest_ok,
            all((lock_rejected, idempotent_ok, hold_ok, clean_rb, digest_ok)),
        )

    def run_streaming_memory_bench(
        self, *, total_items: int = 600, batches: int = 30, memory_limit_kib: float = 32768.0,
    ) -> StreamingBenchReport:
        """Stream bounded micro-batches through the full pipeline while profiling memory."""
        if total_items < 1 or batches < 1:
            raise ValueError("total_items and batches must be positive integers.")
        items_per_batch = max(1, total_items // batches)
        remainder = total_items - items_per_batch * batches
        vault = ObsVaultStore(":memory:")
        coord = SlotReconcileCoordinator(vault)

        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        else:
            tracemalloc.reset_peak()

        start = time.perf_counter()
        processed = 0
        try:
            for idx in range(batches):
                batch_len = items_per_batch + (1 if idx < remainder else 0)
                if batch_len <= 0:
                    continue
                window_slots = generate_vlbi_schedule_window(count=batch_len, seed=1000 + idx, cutoff_ts=1760003600, include_rfi_burst=(idx % 4 == 0))
                coord.process_schedule_batch(batch_id=f"bench-batch-{idx:04d}", candidates=window_slots, cutoff_ts=1760003600, micro_batch_size=min(8, batch_len), commit=True)
                processed += batch_len
            elapsed_sec = max(time.perf_counter() - start, 1e-6)
            cur_bytes, peak_bytes = tracemalloc.get_traced_memory()
            final_ver = vault.get_active_version().version_id
        finally:
            if not was_tracing:
                tracemalloc.stop()
            vault.close()

        peak_kib, cur_kib = peak_bytes / 1024.0, cur_bytes / 1024.0
        return StreamingBenchReport(
            processed, batches, items_per_batch, elapsed_sec * 1000.0,
            processed / elapsed_sec, peak_kib, cur_kib, final_ver, peak_kib <= memory_limit_kib,
        )
