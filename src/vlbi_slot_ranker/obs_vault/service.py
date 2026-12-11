"""SQLite WAL persistence for VLBI ranking weight versions, snapshots, and RFI quarantine."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Sequence

from vlbi_slot_ranker.obs_vault.contracts import (
    DEFAULT_RANKING_WEIGHTS,
    BatchPayloadMismatchError,
    CalibrationAnchor,
    CommitReceipt,
    OptimisticLockConflictError,
    QuarantineRecord,
    RankerSnapshot,
    RollbackReceipt,
    VaultNotFoundError,
    WeightVersionRecord,
)

_SCHEMA_SQL = (
    "CREATE TABLE IF NOT EXISTS schedule_weight_versions ("
    "version_id TEXT PRIMARY KEY, parent_version TEXT, is_active INTEGER NOT NULL, "
    "weights_json TEXT NOT NULL, bias REAL NOT NULL, calib_json TEXT NOT NULL, "
    "step_index INTEGER NOT NULL, created_ts INTEGER NOT NULL, note TEXT NOT NULL DEFAULT '');"
    "CREATE TABLE IF NOT EXISTS ranker_snapshots ("
    "snapshot_id TEXT PRIMARY KEY, version_id TEXT NOT NULL UNIQUE, weights_json TEXT NOT NULL, "
    "bias REAL NOT NULL, calib_json TEXT NOT NULL, rfi_state_json TEXT NOT NULL, "
    "digest_hex TEXT NOT NULL, created_ts INTEGER NOT NULL, "
    "FOREIGN KEY (version_id) REFERENCES schedule_weight_versions(version_id));"
    "CREATE TABLE IF NOT EXISTS window_commit_log ("
    "batch_id TEXT PRIMARY KEY, base_version TEXT NOT NULL, result_version TEXT NOT NULL, "
    "slot_count INTEGER NOT NULL, valid_count INTEGER NOT NULL, stowed_count INTEGER NOT NULL, "
    "digest_hex TEXT NOT NULL, status TEXT NOT NULL, reconcile_json TEXT NOT NULL, "
    "committed_ts INTEGER NOT NULL, payload_digest TEXT NOT NULL DEFAULT '');"
    "CREATE TABLE IF NOT EXISTS rfi_quarantine ("
    "quarantine_id INTEGER PRIMARY KEY AUTOINCREMENT, version_id TEXT NOT NULL, batch_id TEXT NOT NULL, "
    "proposal_id TEXT NOT NULL, station_code TEXT NOT NULL, rfi_occupancy_pct REAL NOT NULL, "
    "severity_score REAL NOT NULL, attenuation REAL NOT NULL, reason TEXT NOT NULL, recorded_ts INTEGER NOT NULL);"
)


def compute_state_digest(
    weights: Sequence[float], bias: float, calibration: CalibrationAnchor,
    quarantine_entries: Sequence[QuarantineRecord],
) -> str:
    """Compute a deterministic SHA-256 hex digest over ranker state and quarantine rows."""
    sorted_q = sorted(
        (e.proposal_id, e.station_code, round(e.rfi_occupancy_pct, 6), round(e.severity_score, 6),
         round(e.attenuation, 6), e.reason)
        for e in quarantine_entries
    )
    canonical = {
        "weights": [repr(float(w)) for w in weights], "bias": repr(float(bias)),
        "calibration": calibration.to_dict(), "quarantine": sorted_q,
    }
    return hashlib.sha256(json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class ObsVaultStore:
    """Thread-safe SQLite WAL store with optimistic locking, idempotency, and rollback."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        self._lock = threading.RLock()
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._initialize_schema()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _initialize_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            if self._db_path != ":memory:":
                cur.execute("PRAGMA journal_mode=WAL;")
            cur.execute("PRAGMA foreign_keys=ON;")
            cur.execute("PRAGMA synchronous=NORMAL;")
            cur.executescript(_SCHEMA_SQL)
            self._migrate_schema(cur)
            if cur.execute("SELECT COUNT(*) FROM schedule_weight_versions").fetchone()[0] == 0:
                now_ts = int(time.time())
                calib, weights, bias = CalibrationAnchor(), DEFAULT_RANKING_WEIGHTS, 0.5
                calib_js, w_js = json.dumps(calib.to_dict(), sort_keys=True), json.dumps(list(weights))
                digest = compute_state_digest(weights, bias, calib, ())
                cur.execute("BEGIN IMMEDIATE")
                try:
                    cur.execute("INSERT INTO schedule_weight_versions VALUES ('v0000',NULL,1,?,?,?,0,?,'initial baseline VLBI weights')", (w_js, bias, calib_js, now_ts))
                    cur.execute("INSERT INTO ranker_snapshots VALUES ('snap-v0000','v0000',?,?,?,'[]',?,?)", (w_js, bias, calib_js, digest, now_ts))
                    cur.execute("COMMIT")
                except Exception:
                    cur.execute("ROLLBACK")
                    raise

    @staticmethod
    def _migrate_schema(cur: sqlite3.Cursor) -> None:
        """Additively migrate pre-existing window_commit_log tables."""
        cols = {str(r[1]) for r in cur.execute("PRAGMA table_info(window_commit_log)")}
        if "payload_digest" not in cols:
            cur.execute(
                "ALTER TABLE window_commit_log ADD COLUMN payload_digest TEXT NOT NULL DEFAULT ''"
            )

    @staticmethod
    def _check_payload_digest(existing: sqlite3.Row, payload_digest: str) -> None:
        """Reject same-number schedule changes: a recorded batch_id whose stored
        payload fingerprint differs from the resubmitted payload is refused.
        Legacy rows without a fingerprint ('') are tolerated."""
        stored = str(existing["payload_digest"]) if "payload_digest" in existing.keys() else ""
        if stored and payload_digest and stored != payload_digest:
            raise BatchPayloadMismatchError(str(existing["batch_id"]))

    @staticmethod
    def _row_to_version(row: sqlite3.Row) -> WeightVersionRecord:
        return WeightVersionRecord(
            str(row["version_id"]), str(row["parent_version"]) if row["parent_version"] is not None else None,
            bool(row["is_active"]), tuple(float(v) for v in json.loads(row["weights_json"])), float(row["bias"]),
            CalibrationAnchor.from_dict(json.loads(row["calib_json"])), int(row["step_index"]),
            int(row["created_ts"]), str(row["note"]),
        )

    @staticmethod
    def _row_to_quarantine(r: sqlite3.Row) -> QuarantineRecord:
        return QuarantineRecord(
            str(r["version_id"]), str(r["batch_id"]), str(r["proposal_id"]), str(r["station_code"]),
            float(r["rfi_occupancy_pct"]), float(r["severity_score"]), float(r["attenuation"]),
            str(r["reason"]), int(r["recorded_ts"]),
        )

    @staticmethod
    def _row_to_commit(row: sqlite3.Row, replay: bool, active_version: str = "") -> CommitReceipt:
        return CommitReceipt(
            str(row["batch_id"]), str(row["base_version"]), str(row["result_version"]), str(row["status"]),
            replay, int(row["slot_count"]), int(row["valid_count"]), int(row["stowed_count"]),
            str(row["digest_hex"]), json.loads(row["reconcile_json"]), int(row["committed_ts"]),
            active_version,
        )

    def _insert_quarantine_rows(self, cur: sqlite3.Cursor, rows: Sequence[QuarantineRecord]) -> None:
        cur.executemany(
            "INSERT INTO rfi_quarantine (version_id,batch_id,proposal_id,station_code,"
            "rfi_occupancy_pct,severity_score,attenuation,reason,recorded_ts) VALUES (?,?,?,?,?,?,?,?,?)",
            [(q.version_id, q.batch_id, q.proposal_id, q.station_code, q.rfi_occupancy_pct,
              q.severity_score, q.attenuation, q.reason, q.recorded_ts) for q in rows],
        )

    def get_active_version(self) -> WeightVersionRecord:
        with self._lock:
            row = self._conn.execute("SELECT * FROM schedule_weight_versions WHERE is_active = 1 LIMIT 1").fetchone()
            if row is None:
                raise VaultNotFoundError("No active schedule weight version found.")
            return self._row_to_version(row)

    def get_version(self, version_id: str) -> WeightVersionRecord:
        with self._lock:
            row = self._conn.execute("SELECT * FROM schedule_weight_versions WHERE version_id = ?", (version_id,)).fetchone()
            if row is None:
                raise VaultNotFoundError(f"Unknown schedule weight version '{version_id}'.")
            return self._row_to_version(row)

    def list_versions(self) -> list[WeightVersionRecord]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM schedule_weight_versions ORDER BY step_index ASC, created_ts ASC, version_id ASC").fetchall()
            return [self._row_to_version(r) for r in rows]

    def list_active_quarantine(self) -> list[QuarantineRecord]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM rfi_quarantine ORDER BY quarantine_id ASC").fetchall()
            return [self._row_to_quarantine(r) for r in rows]

    def get_snapshot(self, version_id: str) -> RankerSnapshot:
        with self._lock:
            row = self._conn.execute("SELECT * FROM ranker_snapshots WHERE version_id = ?", (version_id,)).fetchone()
            if row is None:
                raise VaultNotFoundError(f"No snapshot found for version '{version_id}'.")
            q_entries = tuple(QuarantineRecord.from_dict(item) for item in json.loads(row["rfi_state_json"]))
            return RankerSnapshot(
                str(row["snapshot_id"]), str(row["version_id"]),
                tuple(float(v) for v in json.loads(row["weights_json"])), float(row["bias"]),
                CalibrationAnchor.from_dict(json.loads(row["calib_json"])), q_entries,
                str(row["digest_hex"]), int(row["created_ts"]),
            )

    def _active_version_id_locked(self, cur: sqlite3.Cursor) -> str:
        row = cur.execute("SELECT version_id FROM schedule_weight_versions WHERE is_active = 1 LIMIT 1").fetchone()
        return str(row["version_id"]) if row is not None else ""

    def get_commit_log(self, batch_id: str | None = None) -> CommitReceipt | None:
        with self._lock:
            cur = self._conn.cursor()
            sql = "SELECT * FROM window_commit_log WHERE batch_id = ?" if batch_id is not None else "SELECT * FROM window_commit_log ORDER BY rowid DESC LIMIT 1"
            row = cur.execute(sql, (batch_id,) if batch_id is not None else ()).fetchone()
            if row is None:
                return None
            return self._row_to_commit(row, replay=False, active_version=self._active_version_id_locked(cur))

    def list_commit_logs(self) -> list[CommitReceipt]:
        """Return all recorded batch receipts in insertion order, stamped with the
        schedule version currently in effect (system-adjudicated usability)."""
        with self._lock:
            cur = self._conn.cursor()
            active_id = self._active_version_id_locked(cur)
            rows = cur.execute("SELECT * FROM window_commit_log ORDER BY rowid ASC").fetchall()
            return [self._row_to_commit(r, replay=False, active_version=active_id) for r in rows]

    def get_active_chain_version_ids(self) -> tuple[str, ...]:
        """Walk the active version's parent chain back to the root (active first)."""
        with self._lock:
            cur = self._conn.cursor()
            chain: list[str] = []
            seen: set[str] = set()
            current: str | None = self._active_version_id_locked(cur)
            while current and current not in seen:
                seen.add(current)
                chain.append(current)
                row = cur.execute(
                    "SELECT parent_version FROM schedule_weight_versions WHERE version_id = ?",
                    (current,),
                ).fetchone()
                current = str(row["parent_version"]) if row is not None and row["parent_version"] is not None else None
            return tuple(chain)

    def commit_schedule_update(
        self, *, batch_id: str, expected_version: str, new_weights: Sequence[float],
        new_bias: float, calibration: CalibrationAnchor, new_quarantine: Sequence[QuarantineRecord],
        slot_count: int, valid_count: int, stowed_count: int,
        reconcile_summary: dict[str, Any], note: str = "", commit_ts: int | None = None,
        payload_digest: str = "",
    ) -> CommitReceipt:
        """Atomically persist a new weight version with optimistic locking and idempotency.

        Re-claims of a known ``batch_id`` never mutate state: an identical payload
        replays the adjudicated receipt (which may be ``ROLLED_BACK`` after a
        rollback — revoked schedules never re-activate), while an altered payload
        under the same number is rejected with :class:`BatchPayloadMismatchError`.
        """
        now_ts = int(time.time()) if commit_ts is None else int(commit_ts)
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                existing = cur.execute("SELECT * FROM window_commit_log WHERE batch_id = ?", (batch_id,)).fetchone()
                if existing is not None:
                    self._check_payload_digest(existing, payload_digest)
                else:
                    active_row = cur.execute("SELECT * FROM schedule_weight_versions WHERE is_active = 1 LIMIT 1").fetchone()
                    if active_row is None:
                        raise VaultNotFoundError("Active version missing during commit.")
                    actual_ver = str(active_row["version_id"])
                    if actual_ver != expected_version:
                        raise OptimisticLockConflictError(expected_version, actual_ver)

                    next_step = int(active_row["step_index"]) + 1
                    total_vers = int(cur.execute("SELECT COUNT(*) FROM schedule_weight_versions").fetchone()[0])
                    new_ver = f"v{total_vers:04d}"
                    w_js, calib_js = json.dumps([float(w) for w in new_weights]), json.dumps(calibration.to_dict(), sort_keys=True)

                    cur.execute("UPDATE schedule_weight_versions SET is_active = 0 WHERE is_active = 1")
                    cur.execute(
                        "INSERT INTO schedule_weight_versions VALUES (?,?,1,?,?,?,?,?,?)",
                        (new_ver, actual_ver, w_js, float(new_bias), calib_js, next_step, now_ts, note or f"batch {batch_id}"),
                    )
                    stamped = [
                        QuarantineRecord(new_ver, batch_id, q.proposal_id, q.station_code, q.rfi_occupancy_pct,
                                         q.severity_score, q.attenuation, q.reason, now_ts)
                        for q in new_quarantine
                    ]
                    self._insert_quarantine_rows(cur, stamped)
                    all_q = [self._row_to_quarantine(r) for r in cur.execute("SELECT * FROM rfi_quarantine ORDER BY quarantine_id ASC")]
                    digest_hex = compute_state_digest(new_weights, new_bias, calibration, all_q)

                    cur.execute(
                        "INSERT INTO ranker_snapshots VALUES (?,?,?,?,?,?,?,?)",
                        (f"snap-{new_ver}", new_ver, w_js, float(new_bias), calib_js,
                         json.dumps([q.to_dict() for q in all_q], sort_keys=True), digest_hex, now_ts),
                    )
                    cur.execute(
                        "INSERT INTO window_commit_log VALUES (?,?,?,?,?,?,?,'COMMITTED',?,?,?)",
                        (batch_id, actual_ver, new_ver, int(slot_count), int(valid_count),
                         int(stowed_count), digest_hex, json.dumps(reconcile_summary, sort_keys=True), now_ts,
                         str(payload_digest)),
                    )
                active_id = self._active_version_id_locked(cur)
                cur.execute("COMMIT")
                if existing is not None:
                    return self._row_to_commit(existing, replay=True, active_version=active_id)
                return CommitReceipt(batch_id, actual_ver, new_ver, "COMMITTED", False, int(slot_count),
                                     int(valid_count), int(stowed_count), digest_hex, dict(reconcile_summary), now_ts,
                                     active_version=new_ver)
            except Exception:
                cur.execute("ROLLBACK")
                raise

    def record_held_batch(
        self, *, batch_id: str, base_version: str, slot_count: int, valid_count: int,
        stowed_count: int, digest_hex: str, reconcile_summary: dict[str, Any], commit_ts: int | None = None,
        payload_digest: str = "",
    ) -> CommitReceipt:
        """Record an anomalous batch blocked by reconciliation without mutating active weights.

        Interference holds are governed by the version in effect: if the caller's
        ``base_version`` is no longer active at insert time (e.g. a rollback or a
        concurrent commit intervened), the hold is rebound to the current version
        and the original evaluation version is kept as ``original_base_version``
        in the stored reconcile summary.
        """
        now_ts = int(time.time()) if commit_ts is None else int(commit_ts)
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                existing = cur.execute("SELECT * FROM window_commit_log WHERE batch_id = ?", (batch_id,)).fetchone()
                if existing is not None:
                    self._check_payload_digest(existing, payload_digest)
                    active_id = self._active_version_id_locked(cur)
                    cur.execute("COMMIT")
                    return self._row_to_commit(existing, replay=True, active_version=active_id)
                active_row = cur.execute("SELECT version_id FROM schedule_weight_versions WHERE is_active = 1 LIMIT 1").fetchone()
                if active_row is None:
                    raise VaultNotFoundError("Active version missing while recording held batch.")
                actual_base = str(active_row["version_id"])
                summary = reconcile_summary
                if actual_base != base_version:
                    summary = dict(reconcile_summary)
                    summary["base_version"] = actual_base
                    summary.setdefault("original_base_version", base_version)
                cur.execute(
                    "INSERT INTO window_commit_log VALUES (?,?,?,?,?,?,?,'HELD',?,?,?)",
                    (batch_id, actual_base, actual_base, int(slot_count), int(valid_count),
                     int(stowed_count), digest_hex, json.dumps(summary, sort_keys=True), now_ts,
                     str(payload_digest)),
                )
                cur.execute("COMMIT")
                return CommitReceipt(batch_id, actual_base, actual_base, "HELD", False, int(slot_count),
                                     int(valid_count), int(stowed_count), digest_hex, dict(summary), now_ts,
                                     active_version=actual_base)
            except Exception:
                cur.execute("ROLLBACK")
                raise

    def rollback_to_version(self, target_version: str, rollback_ts: int | None = None) -> RollbackReceipt:
        """Atomically restore active weights and quarantine table strictly to target_version's snapshot.

        Commit-log adjudication is persisted in the same transaction:
        ``COMMITTED`` batches whose result version falls off the restored active
        chain are marked ``ROLLED_BACK`` (revoked schedules never re-activate),
        and ``HELD`` batches are rebound to the version now in effect so that
        receipts and reconciliation follow the current version.
        """
        now_ts = int(time.time()) if rollback_ts is None else int(rollback_ts)
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                active_row = cur.execute("SELECT * FROM schedule_weight_versions WHERE is_active = 1 LIMIT 1").fetchone()
                if active_row is None:
                    raise VaultNotFoundError("Active version missing during rollback.")
                prev_ver = str(active_row["version_id"])
                target_row = cur.execute("SELECT * FROM schedule_weight_versions WHERE version_id = ?", (target_version,)).fetchone()
                snap_row = cur.execute("SELECT * FROM ranker_snapshots WHERE version_id = ?", (target_version,)).fetchone()
                if target_row is None or snap_row is None:
                    raise VaultNotFoundError(f"Cannot rollback to unknown version '{target_version}'.")

                purged = int(cur.execute("SELECT COUNT(*) FROM rfi_quarantine").fetchone()[0])
                cur.execute("DELETE FROM rfi_quarantine")
                restored = [QuarantineRecord.from_dict(item) for item in json.loads(snap_row["rfi_state_json"])]
                self._insert_quarantine_rows(cur, restored)

                cur.execute("UPDATE schedule_weight_versions SET is_active = 0 WHERE is_active = 1")
                cur.execute(
                    "UPDATE schedule_weight_versions SET is_active = 1, weights_json = ?, bias = ?, calib_json = ? WHERE version_id = ?",
                    (snap_row["weights_json"], float(snap_row["bias"]), snap_row["calib_json"], target_version),
                )

                valid_chain: set[str] = set()
                cursor_ver: str | None = target_version
                while cursor_ver is not None and cursor_ver not in valid_chain:
                    valid_chain.add(cursor_ver)
                    link_row = cur.execute(
                        "SELECT parent_version FROM schedule_weight_versions WHERE version_id = ?",
                        (cursor_ver,),
                    ).fetchone()
                    cursor_ver = str(link_row["parent_version"]) if link_row is not None and link_row["parent_version"] is not None else None

                revoked_count = 0
                for row in cur.execute("SELECT batch_id, result_version FROM window_commit_log WHERE status = 'COMMITTED'").fetchall():
                    if str(row["result_version"]) not in valid_chain:
                        cur.execute(
                            "UPDATE window_commit_log SET status = 'ROLLED_BACK' WHERE batch_id = ?",
                            (str(row["batch_id"]),),
                        )
                        revoked_count += 1

                rebased_count = 0
                for row in cur.execute("SELECT batch_id, base_version, reconcile_json FROM window_commit_log WHERE status = 'HELD'").fetchall():
                    old_base = str(row["base_version"])
                    if old_base != target_version:
                        summary = json.loads(str(row["reconcile_json"]))
                        if isinstance(summary, dict):
                            summary["base_version"] = target_version
                            summary.setdefault("rollback_rebased_from", old_base)
                            summary_js = json.dumps(summary, sort_keys=True)
                        else:
                            summary_js = str(row["reconcile_json"])
                        cur.execute(
                            "UPDATE window_commit_log SET base_version = ?, result_version = ?, reconcile_json = ? WHERE batch_id = ?",
                            (target_version, target_version, summary_js, str(row["batch_id"])),
                        )
                        rebased_count += 1

                cur.execute("COMMIT")
                return RollbackReceipt(prev_ver, target_version, int(target_row["step_index"]),
                                       purged, len(restored), str(snap_row["digest_hex"]), now_ts,
                                       revoked_commit_count=revoked_count, rebased_hold_count=rebased_count)
            except Exception:
                cur.execute("ROLLBACK")
                raise
