"""Unit tests for SQLite WAL obs_vault optimistic lock, idempotency, and rollback isolation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from vlbi_slot_ranker.obs_vault import (
    BatchPayloadMismatchError,
    CalibrationAnchor,
    ObsVaultStore,
    OptimisticLockConflictError,
    QuarantineRecord,
    VaultNotFoundError,
)


def _q_entry(proposal: str, station: str, rfi: float = 88.0) -> QuarantineRecord:
    return QuarantineRecord("", "", proposal, station, rfi, 1.35, 0.0, "severe_rfi", 1760001000)


class TestObsVault(unittest.TestCase):
    def setUp(self) -> None:
        self.vault = ObsVaultStore(":memory:")

    def tearDown(self) -> None:
        self.vault.close()

    def test_initial_baseline_version_and_snapshot_seeded(self) -> None:
        active = self.vault.get_active_version()
        self.assertEqual((active.version_id, active.step_index, len(active.weights)), ("v0000", 0, 6))
        snap = self.vault.get_snapshot("v0000")
        self.assertEqual((snap.weights, snap.quarantine_entries), (active.weights, ()))

    def test_optimistic_lock_idempotency_and_rollback_isolation(self) -> None:
        v0 = self.vault.get_active_version()
        snap_v0 = self.vault.get_snapshot(v0.version_id)

        r1 = self.vault.commit_schedule_update(
            batch_id="batch-alpha", expected_version=v0.version_id,
            new_weights=(0.40, 0.25, 0.15, 0.10, 0.06, 0.04), new_bias=0.55,
            calibration=CalibrationAnchor(), new_quarantine=[_q_entry("VLBI-01", "JCMT")],
            slot_count=12, valid_count=10, stowed_count=1, reconcile_summary={"parity_ok": True},
        )
        self.assertEqual((r1.status, r1.idempotent_replay, r1.result_version), ("COMMITTED", False, "v0001"))
        self.assertEqual(len(self.vault.list_active_quarantine()), 1)

        r1_dup = self.vault.commit_schedule_update(
            batch_id="batch-alpha", expected_version=v0.version_id,
            new_weights=(0.99,) * 6, new_bias=0.99, calibration=CalibrationAnchor(),
            new_quarantine=[_q_entry("VLBI-99", "SPT")],
            slot_count=12, valid_count=10, stowed_count=1, reconcile_summary={"parity_ok": True},
        )
        self.assertTrue(r1_dup.idempotent_replay)
        self.assertEqual((r1_dup.result_version, len(self.vault.list_active_quarantine())), ("v0001", 1))

        with self.assertRaises(OptimisticLockConflictError) as ctx:
            self.vault.commit_schedule_update(
                batch_id="batch-stale", expected_version="v0000",
                new_weights=(0.35, 0.25, 0.15, 0.10, 0.08, 0.07), new_bias=0.52,
                calibration=CalibrationAnchor(), new_quarantine=[],
                slot_count=8, valid_count=8, stowed_count=0, reconcile_summary={"parity_ok": True},
            )
        self.assertEqual((ctx.exception.expected_version, ctx.exception.actual_version), ("v0000", "v0001"))

        rb = self.vault.rollback_to_version("v0000")
        self.assertEqual((rb.previous_version, rb.restored_version, rb.purged_quarantine_count, rb.restored_quarantine_count), ("v0001", "v0000", 1, 0))
        self.assertEqual(rb.snapshot_digest_hex, snap_v0.digest_hex)
        restored = self.vault.get_active_version()
        self.assertEqual((restored.version_id, restored.weights, self.vault.list_active_quarantine()), ("v0000", snap_v0.weights, []))

    def test_multi_version_rollback_restores_exact_intermediate_quarantine_state(self) -> None:
        self.vault.commit_schedule_update(
            batch_id="b1", expected_version="v0000", new_weights=(0.33, 0.27, 0.14, 0.12, 0.08, 0.06),
            new_bias=0.51, calibration=CalibrationAnchor(), new_quarantine=[_q_entry("VLBI-01", "IRAM")],
            slot_count=10, valid_count=9, stowed_count=0, reconcile_summary={"parity_ok": True},
        )
        self.vault.commit_schedule_update(
            batch_id="b2", expected_version="v0001", new_weights=(0.36, 0.24, 0.14, 0.12, 0.08, 0.06),
            new_bias=0.53, calibration=CalibrationAnchor(),
            new_quarantine=[_q_entry("VLBI-02", "SPT"), _q_entry("VLBI-03", "LMT")],
            slot_count=10, valid_count=8, stowed_count=0, reconcile_summary={"parity_ok": True},
        )
        self.assertEqual(len(self.vault.list_active_quarantine()), 3)
        rb = self.vault.rollback_to_version("v0001")
        self.assertEqual((rb.purged_quarantine_count, rb.restored_quarantine_count), (3, 1))
        remaining = self.vault.list_active_quarantine()
        self.assertEqual((len(remaining), remaining[0].station_code), (1, "IRAM"))

    def test_record_held_batch_does_not_mutate_active_version(self) -> None:
        before = self.vault.get_active_version()
        receipt = self.vault.record_held_batch(
            batch_id="held-batch-01", base_version=before.version_id, slot_count=10, valid_count=0,
            stowed_count=2, digest_hex="deadbeef", reconcile_summary={"hold_triggered": True},
        )
        self.assertEqual((receipt.status, receipt.result_version), ("HELD", before.version_id))
        self.assertEqual(self.vault.get_active_version().version_id, before.version_id)
        fetched = self.vault.get_commit_log("held-batch-01")
        self.assertIsNotNone(fetched)
        assert fetched is not None
        self.assertEqual(fetched.status, "HELD")

    def test_rollback_unknown_version_raises_not_found(self) -> None:
        with self.assertRaises(VaultNotFoundError):
            self.vault.rollback_to_version("v9999")

    def _commit(self, batch_id: str, expected: str, digest: str, weights=(0.4, 0.25, 0.15, 0.1, 0.06, 0.04)):
        return self.vault.commit_schedule_update(
            batch_id=batch_id, expected_version=expected, new_weights=weights, new_bias=0.55,
            calibration=CalibrationAnchor(), new_quarantine=[], slot_count=6, valid_count=6,
            stowed_count=0, reconcile_summary={"parity_ok": True}, payload_digest=digest,
        )

    def test_rollback_revokes_commits_and_rebases_held_batches(self) -> None:
        self._commit("b1", "v0000", "dg-b1")
        self._commit("b2", "v0001", "dg-b2")
        self.vault.record_held_batch(
            batch_id="h1", base_version="v0002", slot_count=4, valid_count=0, stowed_count=1,
            digest_hex="hold", reconcile_summary={"hold_triggered": True, "base_version": "v0002"},
            payload_digest="dg-h1",
        )
        rb = self.vault.rollback_to_version("v0000")
        self.assertEqual((rb.revoked_commit_count, rb.rebased_hold_count), (2, 1))

        logs = {r.batch_id: r for r in self.vault.list_commit_logs()}
        self.assertEqual(logs["b1"].status, "ROLLED_BACK")
        self.assertEqual(logs["b2"].status, "ROLLED_BACK")
        # Held batch follows the version now in effect, not the revoked one.
        self.assertEqual((logs["h1"].status, logs["h1"].base_version, logs["h1"].result_version), ("HELD", "v0000", "v0000"))
        self.assertEqual(logs["h1"].reconcile_summary["base_version"], "v0000")
        self.assertEqual(logs["h1"].reconcile_summary["rollback_rebased_from"], "v0002")
        self.assertEqual(self.vault.get_active_chain_version_ids(), ("v0000",))

        # A later commit creates a fresh version; revoked batches stay revoked.
        self._commit("b3", "v0000", "dg-b3")
        self.assertEqual(self.vault.get_active_version().version_id, "v0003")
        logs2 = {r.batch_id: r for r in self.vault.list_commit_logs()}
        self.assertEqual(logs2["b1"].status, "ROLLED_BACK")
        self.assertEqual(logs2["b3"].status, "COMMITTED")
        self.assertEqual(logs2["b3"].active_version, "v0003")

    def test_reclaimed_revoked_batch_never_reactivates(self) -> None:
        self._commit("b1", "v0000", "dg-b1")
        self.vault.rollback_to_version("v0000")
        receipt = self._commit("b1", "v0000", "dg-b1")
        self.assertEqual(receipt.status, "ROLLED_BACK")
        self.assertTrue(receipt.idempotent_replay)
        self.assertEqual(receipt.active_version, "v0000")
        # No new version was created and the active version is untouched.
        self.assertEqual(self.vault.get_active_version().version_id, "v0000")
        self.assertEqual(len(self.vault.list_versions()), 2)

    def test_same_number_changed_payload_rejected(self) -> None:
        self._commit("b1", "v0000", "dg-b1")
        with self.assertRaises(BatchPayloadMismatchError) as ctx:
            self._commit("b1", "v0001", "dg-b1-CHANGED")
        self.assertEqual(ctx.exception.batch_id, "b1")
        # Identical retransmission still replays idempotently.
        replay = self._commit("b1", "v0001", "dg-b1")
        self.assertTrue(replay.idempotent_replay)
        self.assertEqual(replay.status, "COMMITTED")

        self.vault.record_held_batch(
            batch_id="h1", base_version="v0001", slot_count=4, valid_count=0, stowed_count=1,
            digest_hex="hold", reconcile_summary={"hold_triggered": True}, payload_digest="dg-h1",
        )
        with self.assertRaises(BatchPayloadMismatchError):
            self.vault.record_held_batch(
                batch_id="h1", base_version="v0001", slot_count=4, valid_count=0, stowed_count=1,
                digest_hex="hold", reconcile_summary={"hold_triggered": True}, payload_digest="dg-h1-CHANGED",
            )

    def test_held_batch_follows_current_version_after_rollback(self) -> None:
        self._commit("b1", "v0000", "dg-b1")
        self.vault.record_held_batch(
            batch_id="h1", base_version="v0001", slot_count=4, valid_count=0, stowed_count=1,
            digest_hex="hold", reconcile_summary={"hold_triggered": True, "base_version": "v0001"},
            payload_digest="dg-h1",
        )
        self.vault.rollback_to_version("v0000")
        fetched = self.vault.get_commit_log("h1")
        self.assertIsNotNone(fetched)
        assert fetched is not None
        self.assertEqual((fetched.status, fetched.base_version, fetched.active_version), ("HELD", "v0000", "v0000"))
        # Re-claiming the held batch replays the hold against the current version.
        reclaim = self.vault.record_held_batch(
            batch_id="h1", base_version="v0000", slot_count=4, valid_count=0, stowed_count=1,
            digest_hex="hold", reconcile_summary={"hold_triggered": True}, payload_digest="dg-h1",
        )
        self.assertEqual((reclaim.status, reclaim.base_version, reclaim.active_version), ("HELD", "v0000", "v0000"))
        self.assertTrue(reclaim.idempotent_replay)

    def test_file_backed_sqlite_wal_persists_across_reopen(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = Path(tmpdir) / "vlbi_vault.sqlite3"
            store1 = ObsVaultStore(db_file)
            store1.commit_schedule_update(
                batch_id="wal-batch-01", expected_version="v0000",
                new_weights=(0.35, 0.25, 0.15, 0.11, 0.08, 0.06), new_bias=0.54,
                calibration=CalibrationAnchor(), new_quarantine=[],
                slot_count=6, valid_count=6, stowed_count=0, reconcile_summary={"parity_ok": True},
            )
            store1.close()
            store2 = ObsVaultStore(db_file)
            try:
                active = store2.get_active_version()
                self.assertEqual(active.version_id, "v0001")
                self.assertAlmostEqual(active.bias, 0.54, places=12)
                self.assertEqual(len(store2.list_versions()), 2)
            finally:
                store2.close()


if __name__ == "__main__":
    unittest.main()
