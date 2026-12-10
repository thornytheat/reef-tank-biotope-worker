"""SQLite WAL ledger with BEGIN IMMEDIATE optimistic concurrency, idempotency, and rollback."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from typing import Any, Iterable, Sequence

from reef_tank_biotope.aquarium_wal_store.contracts import (
    BleachHoldRecord,
    CommitBatchRecord,
    IdempotencyConflictError,
    OptimisticConflictError,
    RetractionReceipt,
    RevisionNotFoundError,
    RevisionSnapshot,
    RollbackReceipt,
)
from reef_tank_biotope.biotope_rank_step.contracts import RankModelState
from reef_tank_biotope.bleach_drift_gate.contracts import GatedGuildBundle

_SCHEMA: tuple[str, ...] = (
    "CREATE TABLE IF NOT EXISTS tank_fences (tank_id TEXT PRIMARY KEY, active_revision INTEGER NOT NULL, fence_epoch INTEGER NOT NULL, updated_at_ms INTEGER NOT NULL);",
    "CREATE TABLE IF NOT EXISTS aquarium_revisions (tank_id TEXT NOT NULL, revision_id INTEGER NOT NULL, parent_revision INTEGER, fence_epoch INTEGER NOT NULL, step_index INTEGER NOT NULL, weights_json TEXT NOT NULL, guild_digest TEXT NOT NULL, is_active INTEGER NOT NULL DEFAULT 1, created_at_ms INTEGER NOT NULL, PRIMARY KEY (tank_id, revision_id));",
    "CREATE TABLE IF NOT EXISTS biotope_commits (idempotency_key TEXT PRIMARY KEY, tank_id TEXT NOT NULL, revision_id INTEGER NOT NULL, fence_epoch INTEGER NOT NULL, payload_digest TEXT NOT NULL, guild_ids_json TEXT NOT NULL, shard_payload_json TEXT NOT NULL, status TEXT NOT NULL, created_at_ms INTEGER NOT NULL);",
    "CREATE TABLE IF NOT EXISTS bleach_holds (hold_id INTEGER PRIMARY KEY AUTOINCREMENT, tank_id TEXT NOT NULL, revision_id INTEGER NOT NULL, guild_id TEXT NOT NULL, reason TEXT NOT NULL, severity TEXT NOT NULL, active INTEGER NOT NULL DEFAULT 1, created_at_ms INTEGER NOT NULL);",
    "CREATE INDEX IF NOT EXISTS idx_biotope_commits_payload ON biotope_commits(tank_id, payload_digest, status);",
)


class AquariumWalStore:
    """Persistent WAL store coordinating aquarium_revisions, biotope_commits, and bleach_holds."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, timeout=5.0, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("PRAGMA foreign_keys = ON;")
            cur.execute("PRAGMA busy_timeout = 3000;")
            if self._db_path != ":memory:":
                cur.execute("PRAGMA journal_mode = WAL;")
                cur.execute("PRAGMA synchronous = NORMAL;")
            for stmt in _SCHEMA:
                cur.execute(stmt)

    @staticmethod
    def _now_ms() -> int:
        return int(time.time() * 1000)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def journal_mode(self) -> str:
        with self._lock:
            row = self._conn.execute("PRAGMA journal_mode;").fetchone()
            return str(row[0]) if row else "unknown"

    @staticmethod
    def _row_to_snapshot(row: sqlite3.Row, override_epoch: int | None = None) -> RevisionSnapshot:
        parent = None if row["parent_revision"] is None else int(row["parent_revision"])
        epoch = int(row["fence_epoch"]) if override_epoch is None else override_epoch
        weights = tuple(float(v) for v in json.loads(str(row["weights_json"])))
        return RevisionSnapshot(
            str(row["tank_id"]), int(row["revision_id"]), parent, epoch,
            int(row["step_index"]), weights, str(row["guild_digest"]), bool(row["is_active"]), int(row["created_at_ms"]),
        )

    def ensure_tank_initialized(self, tank_id: str, initial_weights: Sequence[float]) -> RevisionSnapshot:
        """Ensure revision 0 exists for a tank and return its active snapshot."""
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE;")
            try:
                row = cur.execute("SELECT active_revision, fence_epoch FROM tank_fences WHERE tank_id = ?;", (tank_id,)).fetchone()
                if row is not None:
                    snap_row = cur.execute("SELECT * FROM aquarium_revisions WHERE tank_id = ? AND revision_id = ?;", (tank_id, int(row["active_revision"]))).fetchone()
                    cur.execute("COMMIT;")
                    return self._row_to_snapshot(snap_row, override_epoch=int(row["fence_epoch"]))

                now_ms = self._now_ms()
                cur.execute("INSERT INTO tank_fences VALUES (?, 0, 0, ?);", (tank_id, now_ms))
                cur.execute(
                    "INSERT INTO aquarium_revisions VALUES (?, 0, NULL, 0, 0, ?, '', 1, ?);",
                    (tank_id, json.dumps([float(w) for w in initial_weights]), now_ms),
                )
                snap_row = cur.execute("SELECT * FROM aquarium_revisions WHERE tank_id = ? AND revision_id = 0;", (tank_id,)).fetchone()
                cur.execute("COMMIT;")
                return self._row_to_snapshot(snap_row, override_epoch=0)
            except Exception:
                cur.execute("ROLLBACK;")
                raise

    def get_active_snapshot(self, tank_id: str) -> RevisionSnapshot:
        with self._lock:
            fence = self._conn.execute("SELECT active_revision, fence_epoch FROM tank_fences WHERE tank_id = ?;", (tank_id,)).fetchone()
            if fence is None:
                raise RevisionNotFoundError(f"Unknown tank_id: {tank_id!r}")
            snap_row = self._conn.execute("SELECT * FROM aquarium_revisions WHERE tank_id = ? AND revision_id = ?;", (tank_id, int(fence["active_revision"]))).fetchone()
            if snap_row is None:
                raise RevisionNotFoundError(f"Missing active revision for {tank_id!r}")
            return self._row_to_snapshot(snap_row, override_epoch=int(fence["fence_epoch"]))

    def list_revisions(self, tank_id: str) -> list[RevisionSnapshot]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM aquarium_revisions WHERE tank_id = ? ORDER BY revision_id ASC;", (tank_id,)).fetchall()
            return [self._row_to_snapshot(r) for r in rows]

    def list_holds(self, tank_id: str, active_only: bool = False) -> list[BleachHoldRecord]:
        with self._lock:
            sql = "SELECT * FROM bleach_holds WHERE tank_id = ?" + (" AND active = 1 ORDER BY hold_id ASC;" if active_only else " ORDER BY hold_id ASC;")
            rows = self._conn.execute(sql, (tank_id,)).fetchall()
            return [
                BleachHoldRecord(int(r["hold_id"]), str(r["tank_id"]), int(r["revision_id"]), str(r["guild_id"]), str(r["reason"]), str(r["severity"]), bool(r["active"]), int(r["created_at_ms"]))
                for r in rows
            ]

    def list_active_commit_payloads(self, tank_id: str) -> list[tuple[str, list[dict[str, Any]]]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT idempotency_key, shard_payload_json FROM biotope_commits WHERE tank_id = ? AND status = 'committed' ORDER BY revision_id ASC, idempotency_key ASC;",
                (tank_id,),
            ).fetchall()
            return [(str(r["idempotency_key"]), list(json.loads(str(r["shard_payload_json"])))) for r in rows]

    def active_commit_signature(self, tank_id: str) -> tuple[int, int]:
        """Cheap fingerprint of the active shard set: (count, max committed revision)."""
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS n, COALESCE(MAX(revision_id), 0) AS m FROM biotope_commits "
                "WHERE tank_id = ? AND status = 'committed';",
                (tank_id,),
            ).fetchone()
            return (int(row["n"]), int(row["m"])) if row is not None else (0, 0)

    def find_active_payload(self, tank_id: str, payload_digest: str) -> CommitBatchRecord | None:
        """Return the oldest still-active commit carrying ``payload_digest``, if any."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM biotope_commits WHERE tank_id = ? AND payload_digest = ? AND status = 'committed' "
                "ORDER BY created_at_ms ASC, idempotency_key ASC LIMIT 1;",
                (tank_id, payload_digest),
            ).fetchone()
            if row is None:
                return None
            return CommitBatchRecord(
                str(row["idempotency_key"]),
                str(row["tank_id"]),
                int(row["revision_id"]),
                int(row["fence_epoch"]),
                str(row["payload_digest"]),
                tuple(json.loads(str(row["guild_ids_json"]))),
                str(row["status"]),
                False,
                int(row["created_at_ms"]),
                applied=True,
            )

    def commit_revision(
        self,
        tank_id: str,
        idempotency_key: str,
        expected_revision: int,
        expected_fence_epoch: int,
        payload_digest: str,
        guild_ids: Iterable[str],
        shard_payload: Sequence[dict[str, Any]],
        new_state: RankModelState,
        guild_digest: str,
        gated_bundle: GatedGuildBundle | None = None,
        applied: bool = True,
    ) -> tuple[CommitBatchRecord, RevisionSnapshot]:
        """Atomically persist a revision using BEGIN IMMEDIATE optimistic concurrency and idempotency.

        ``applied=False`` records a *noop* cycle: the idempotency key and payload are logged for
        audit but no revision row is created and the tank's active revision / fence epoch /
        weights / guild digest are left exactly as they were.
        """
        if not idempotency_key.strip():
            raise ValueError("idempotency_key must be non-empty")
        guild_tuple = tuple(sorted(set(guild_ids)))
        now_ms = self._now_ms()

        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE;")
            try:
                existing = cur.execute("SELECT * FROM biotope_commits WHERE idempotency_key = ?;", (idempotency_key,)).fetchone()
                if existing is not None:
                    if str(existing["tank_id"]) != tank_id or str(existing["payload_digest"]) != payload_digest:
                        raise IdempotencyConflictError(f"Idempotency key {idempotency_key!r} bound to conflicting payload")
                    status = str(existing["status"])
                    if status in ("retracted", "rolled_back") and applied:
                        raise OptimisticConflictError(
                            f"Idempotency key {idempotency_key!r} is bound to a {status} commit; submit a new key"
                        )
                    rev_id = int(existing["revision_id"])
                    snap_row = cur.execute("SELECT * FROM aquarium_revisions WHERE tank_id = ? AND revision_id = ?;", (tank_id, rev_id)).fetchone()
                    cur.execute("COMMIT;")
                    rec = CommitBatchRecord(
                        str(existing["idempotency_key"]), str(existing["tank_id"]), rev_id, int(existing["fence_epoch"]),
                        str(existing["payload_digest"]), tuple(json.loads(str(existing["guild_ids_json"]))), status, True, int(existing["created_at_ms"]),
                        applied=False,
                    )
                    return rec, self._row_to_snapshot(snap_row)

                fence = cur.execute("SELECT active_revision, fence_epoch FROM tank_fences WHERE tank_id = ?;", (tank_id,)).fetchone()
                if fence is None:
                    raise RevisionNotFoundError(f"Tank {tank_id!r} is not initialized")
                active_rev, active_epoch = int(fence["active_revision"]), int(fence["fence_epoch"])
                active_snap_row = cur.execute(
                    "SELECT * FROM aquarium_revisions WHERE tank_id = ? AND revision_id = ?;", (tank_id, active_rev)
                ).fetchone()

                if not applied:
                    # No-op cycles contribute no colonies: no revision row is written, so the
                    # version, fence epoch, weights and digest stay exactly as they were.  Because
                    # nothing moves, they are accepted regardless of the expected revision/epoch.
                    cur.execute(
                        "INSERT INTO biotope_commits VALUES (?, ?, ?, ?, ?, ?, ?, 'noop', ?);",
                        (idempotency_key, tank_id, active_rev, active_epoch, payload_digest, json.dumps(list(guild_tuple)), json.dumps([]), now_ms),
                    )
                    cur.execute("COMMIT;")
                    rec = CommitBatchRecord(idempotency_key, tank_id, active_rev, active_epoch, payload_digest, guild_tuple, "noop", False, now_ms, applied=False)
                    return rec, self._row_to_snapshot(active_snap_row, override_epoch=active_epoch)

                # A distinct idempotency key that replays the payload of a still-active commit is a
                # retry: arbitrate it as a deduplicated no-op instead of counting colonies twice.
                # It moves nothing, so it is accepted even if the caller's expected revision is
                # stale; only genuinely new payloads must satisfy the optimistic concurrency check.
                duplicate = cur.execute(
                    "SELECT * FROM biotope_commits WHERE tank_id = ? AND payload_digest = ? AND status = 'committed' ORDER BY created_at_ms ASC, idempotency_key ASC LIMIT 1;",
                    (tank_id, payload_digest),
                ).fetchone()
                if duplicate is not None:
                    cur.execute(
                        "INSERT INTO biotope_commits VALUES (?, ?, ?, ?, ?, ?, ?, 'noop', ?);",
                        (idempotency_key, tank_id, int(duplicate["revision_id"]), active_epoch, payload_digest, json.dumps(list(guild_tuple)), json.dumps([]), now_ms),
                    )
                    cur.execute("COMMIT;")
                    rec = CommitBatchRecord(idempotency_key, tank_id, int(duplicate["revision_id"]), active_epoch, payload_digest, guild_tuple, "noop", True, now_ms, applied=False)
                    return rec, self._row_to_snapshot(active_snap_row, override_epoch=active_epoch)

                if active_epoch != expected_fence_epoch:
                    raise OptimisticConflictError(f"Fence epoch mismatch: expected={expected_fence_epoch}, active={active_epoch}")
                if active_rev != expected_revision:
                    raise OptimisticConflictError(f"Revision conflict: expected={expected_revision}, active={active_rev}")

                max_rev = int(cur.execute("SELECT COALESCE(MAX(revision_id), 0) AS m FROM aquarium_revisions WHERE tank_id = ?;", (tank_id,)).fetchone()["m"])
                next_rev = max(max_rev + 1, active_rev + 1)
                cur.execute(
                    "INSERT INTO aquarium_revisions VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?);",
                    (tank_id, next_rev, active_rev, active_epoch, new_state.step_index, json.dumps([float(w) for w in new_state.weights]), guild_digest, now_ms),
                )
                cur.execute("UPDATE tank_fences SET active_revision = ?, updated_at_ms = ? WHERE tank_id = ?;", (next_rev, now_ms, tank_id))
                cur.execute(
                    "INSERT INTO biotope_commits VALUES (?, ?, ?, ?, ?, ?, ?, 'committed', ?);",
                    (idempotency_key, tank_id, next_rev, active_epoch, payload_digest, json.dumps(list(guild_tuple)), json.dumps(list(shard_payload)), now_ms),
                )
                if gated_bundle is not None:
                    for gid in gated_bundle.quarantined_guilds:
                        cur.execute(
                            "INSERT INTO bleach_holds (tank_id, revision_id, guild_id, reason, severity, active, created_at_ms) VALUES (?, ?, ?, ?, 'quarantine', 1, ?);",
                            (tank_id, next_rev, gid, gated_bundle.decisions[gid].reason, now_ms),
                        )
                snap_row = cur.execute("SELECT * FROM aquarium_revisions WHERE tank_id = ? AND revision_id = ?;", (tank_id, next_rev)).fetchone()
                cur.execute("COMMIT;")
                rec = CommitBatchRecord(idempotency_key, tank_id, next_rev, active_epoch, payload_digest, guild_tuple, "committed", False, now_ms, applied=True)
                return rec, self._row_to_snapshot(snap_row, override_epoch=active_epoch)
            except Exception:
                cur.execute("ROLLBACK;")
                raise

    def retract_commit(self, tank_id: str, idempotency_key: str, reason: str = "late_guild_retraction") -> RetractionReceipt:
        """Mark a committed batch retracted and return its stored shard payload for exact subtraction."""
        now_ms = self._now_ms()
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE;")
            try:
                row = cur.execute("SELECT * FROM biotope_commits WHERE idempotency_key = ? AND tank_id = ?;", (idempotency_key, tank_id)).fetchone()
                if row is None:
                    raise RevisionNotFoundError(f"Commit {idempotency_key!r} not found for tank {tank_id!r}")
                if str(row["status"]) != "committed":
                    raise OptimisticConflictError(f"Commit {idempotency_key!r} already in status {row['status']!r}")
                fence = cur.execute("SELECT fence_epoch FROM tank_fences WHERE tank_id = ?;", (tank_id,)).fetchone()
                rev_id = int(row["revision_id"])
                guild_ids = tuple(json.loads(str(row["guild_ids_json"])))
                payload = list(json.loads(str(row["shard_payload_json"])))
                cur.execute("UPDATE biotope_commits SET status = 'retracted' WHERE idempotency_key = ?;", (idempotency_key,))
                for gid in guild_ids or ("__all__",):
                    cur.execute(
                        "INSERT INTO bleach_holds (tank_id, revision_id, guild_id, reason, severity, active, created_at_ms) VALUES (?, ?, ?, ?, 'retraction', 1, ?);",
                        (tank_id, rev_id, gid, reason, now_ms),
                    )
                cur.execute("COMMIT;")
                return RetractionReceipt(tank_id, idempotency_key, rev_id, int(fence["fence_epoch"]) if fence else 0, guild_ids, payload, reason)
            except Exception:
                cur.execute("ROLLBACK;")
                raise

    def rollback_to_revision(self, tank_id: str, target_revision: int, reason: str = "operator_rollback") -> RollbackReceipt:
        """Roll back active pointer to target_revision and increment fence_epoch to isolate stale writers."""
        now_ms = self._now_ms()
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE;")
            try:
                fence = cur.execute("SELECT active_revision, fence_epoch FROM tank_fences WHERE tank_id = ?;", (tank_id,)).fetchone()
                if fence is None:
                    raise RevisionNotFoundError(f"Unknown tank_id: {tank_id!r}")
                current_rev, prev_epoch = int(fence["active_revision"]), int(fence["fence_epoch"])
                target_row = cur.execute("SELECT * FROM aquarium_revisions WHERE tank_id = ? AND revision_id = ?;", (tank_id, target_revision)).fetchone()
                if target_row is None:
                    raise RevisionNotFoundError(f"Target revision {target_revision} not found for tank {tank_id!r}")
                if target_revision > current_rev:
                    raise OptimisticConflictError(f"Cannot roll back forward from {current_rev} to {target_revision}")

                inv_revs = tuple(int(r["revision_id"]) for r in cur.execute("SELECT revision_id FROM aquarium_revisions WHERE tank_id = ? AND revision_id > ? AND is_active = 1 ORDER BY revision_id ASC;", (tank_id, target_revision)).fetchall())
                inv_commits = tuple(str(r["idempotency_key"]) for r in cur.execute("SELECT idempotency_key FROM biotope_commits WHERE tank_id = ? AND revision_id > ? AND status = 'committed' ORDER BY revision_id ASC;", (tank_id, target_revision)).fetchall())
                new_epoch = prev_epoch + 1
                cur.execute("UPDATE aquarium_revisions SET is_active = 0 WHERE tank_id = ? AND revision_id > ?;", (tank_id, target_revision))
                cur.execute("UPDATE aquarium_revisions SET is_active = 1 WHERE tank_id = ? AND revision_id = ?;", (tank_id, target_revision))
                cur.execute("UPDATE biotope_commits SET status = 'rolled_back' WHERE tank_id = ? AND revision_id > ? AND status = 'committed';", (tank_id, target_revision))
                cur.execute("UPDATE tank_fences SET active_revision = ?, fence_epoch = ?, updated_at_ms = ? WHERE tank_id = ?;", (target_revision, new_epoch, now_ms, tank_id))
                cur.execute(
                    "INSERT INTO bleach_holds (tank_id, revision_id, guild_id, reason, severity, active, created_at_ms) VALUES (?, ?, '__tank__', ?, 'rollback', 1, ?);",
                    (tank_id, target_revision, reason, now_ms),
                )
                cur.execute("COMMIT;")
                return RollbackReceipt(tank_id, current_rev, target_revision, prev_epoch, new_epoch, inv_revs, inv_commits, self._row_to_snapshot(target_row, override_epoch=new_epoch), reason)
            except Exception:
                cur.execute("ROLLBACK;")
                raise
