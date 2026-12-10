"""Unit tests for aquarium_wal_store WAL persistence, optimistic concurrency, idempotency, and rollback."""

from __future__ import annotations

import os
import tempfile
import unittest

from reef_tank_biotope.aquarium_wal_store import (
    AquariumWalStore,
    IdempotencyConflictError,
    OptimisticConflictError,
    RevisionNotFoundError,
)
from reef_tank_biotope.biotope_rank_step import (
    BiotopeRankStepper,
    RankModelState,
    RevisionFenceError,
)
from reef_tank_biotope.bleach_drift_gate import BleachDriftGate, StaleRevisionError
from reef_tank_biotope.pipeline import ReefBiotopePipeline
from reef_tank_biotope.reef_parity_probe import generate_synthetic_colonies


class TestAquariumWalStore(unittest.TestCase):
    def test_file_backed_wal_mode_enabled_and_persists_revisions(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "reef_ledger.sqlite3")
            store = AquariumWalStore(db_path=db_path)
            try:
                self.assertEqual(store.journal_mode().lower(), "wal")
                snap0 = store.ensure_tank_initialized("lagoon-1", (0.25, 0.25, 0.25, 0.25))
                self.assertEqual(snap0.revision_id, 0)
                state1 = RankModelState("lagoon-1", 1, 0, 1, (0.3, 0.2, 0.25, 0.25))
                rec, snap1 = store.commit_revision(
                    tank_id="lagoon-1",
                    idempotency_key="k-1",
                    expected_revision=0,
                    expected_fence_epoch=0,
                    payload_digest="dig-1",
                    guild_ids=["sps_acropora"],
                    shard_payload=[{"colony_id": "c1"}],
                    new_state=state1,
                    guild_digest="gd-1",
                )
                self.assertFalse(rec.deduplicated)
                self.assertEqual(snap1.revision_id, 1)
            finally:
                store.close()

            reopened = AquariumWalStore(db_path=db_path)
            try:
                active = reopened.get_active_snapshot("lagoon-1")
                self.assertEqual(active.revision_id, 1)
                self.assertEqual(active.weights, (0.3, 0.2, 0.25, 0.25))
            finally:
                reopened.close()

    def test_idempotent_commit_deduplicates_same_payload_and_rejects_conflict(self) -> None:
        store = AquariumWalStore(":memory:")
        try:
            store.ensure_tank_initialized("tank-idemp", (0.25, 0.25, 0.25, 0.25))
            state1 = RankModelState("tank-idemp", 1, 0, 1, (0.4, 0.3, 0.2, 0.1))
            rec1, snap1 = store.commit_revision(
                "tank-idemp", "key-alpha", 0, 0, "hash-a", ["sps_acropora"], [{"id": 1}], state1, "g-a"
            )
            rec2, snap2 = store.commit_revision(
                "tank-idemp", "key-alpha", 0, 0, "hash-a", ["sps_acropora"], [{"id": 1}], state1, "g-a"
            )
            self.assertFalse(rec1.deduplicated)
            self.assertTrue(rec2.deduplicated)
            self.assertEqual(snap1.revision_id, snap2.revision_id)

            with self.assertRaises(IdempotencyConflictError):
                store.commit_revision(
                    "tank-idemp", "key-alpha", 1, 0, "hash-different", ["sps_acropora"], [{"id": 2}], state1, "g-b"
                )
        finally:
            store.close()

    def test_optimistic_concurrency_rejects_stale_expected_revision(self) -> None:
        store = AquariumWalStore(":memory:")
        try:
            store.ensure_tank_initialized("tank-opt", (0.25, 0.25, 0.25, 0.25))
            s1 = RankModelState("tank-opt", 1, 0, 1, (0.3, 0.3, 0.2, 0.2))
            store.commit_revision("tank-opt", "k1", 0, 0, "h1", ["g1"], [], s1, "gd1")
            with self.assertRaises(OptimisticConflictError):
                store.commit_revision("tank-opt", "k2", 0, 0, "h2", ["g1"], [], s1, "gd2")
        finally:
            store.close()

    def test_rollback_increments_fence_and_isolates_downstream_accumulators(self) -> None:
        pipeline = ReefBiotopePipeline(db_path=":memory:")
        try:
            colonies = generate_synthetic_colonies(count=12, seed=77, cutoff_day=60)
            c1 = pipeline.commit_batch("tank-rb", "rb-k1", 0, 60, colonies[:6], microbatch_size=2)
            _c2 = pipeline.commit_batch("tank-rb", "rb-k2", c1["revision_id"], 60, colonies[6:], microbatch_size=2)

            # Capture stale downstream accumulator from pre-rollback epoch 0.
            stale_acc = pipeline._stepper.start_accumulator(pipeline._states["tank-rb"])
            rb = pipeline.rollback("tank-rb", target_revision=c1["revision_id"], reason="bleach_event")
            self.assertEqual(rb["restored_revision"], c1["revision_id"])
            self.assertEqual(rb["new_fence_epoch"], rb["previous_fence_epoch"] + 1)
            self.assertEqual(rb["restored_weights"], c1["weights"])

            # Module 1 (bleach_drift_gate) rejects stale fence epoch.
            active_digest = pipeline._reducer.finalize_digest("tank-rb", pipeline._guild_accs["tank-rb"])
            with self.assertRaises(StaleRevisionError):
                pipeline._gates["tank-rb"].evaluate_digest(
                    active_digest,
                    husbandry_revision=c1["revision_id"],
                    fence_epoch=rb["previous_fence_epoch"],
                )

            # Module 2 (biotope_rank_step) rejects stale pre-rollback accumulator.
            with self.assertRaises(RevisionFenceError):
                pipeline._stepper.apply_accumulated_step(pipeline._states["tank-rb"], stale_acc)

            # Module 3 (coral_guild_reduce) active accumulators match revision 1 cleanly.
            self.assertEqual(active_digest.canonical_digest, c1["guild_digest"])
        finally:
            pipeline.close()

    def test_late_retraction_records_hold_and_matches_clean_digest(self) -> None:
        pipeline = ReefBiotopePipeline(db_path=":memory:")
        try:
            colonies = generate_synthetic_colonies(count=10, seed=88, cutoff_day=60)
            c1 = pipeline.commit_batch("tank-ret", "ret-1", 0, 60, colonies[:5], microbatch_size=2)
            _c2 = pipeline.commit_batch("tank-ret", "ret-2", c1["revision_id"], 60, colonies[5:], microbatch_size=2)
            res = pipeline.retract_batch("tank-ret", "ret-2", reason="late_bleach_alert")
            self.assertEqual(res["post_retraction_digest"], c1["guild_digest"])
            holds = pipeline.store.list_holds("tank-ret", active_only=True)
            self.assertTrue(any(h.severity == "retraction" for h in holds))
        finally:
            pipeline.close()

    def test_retract_twice_or_unknown_commit_raises(self) -> None:
        store = AquariumWalStore(":memory:")
        try:
            store.ensure_tank_initialized("tank-r2", (0.25, 0.25, 0.25, 0.25))
            s1 = RankModelState("tank-r2", 1, 0, 1, (0.3, 0.3, 0.2, 0.2))
            store.commit_revision("tank-r2", "rk-1", 0, 0, "h1", ["g1"], [{"c": 1}], s1, "gd1")
            store.retract_commit("tank-r2", "rk-1", reason="bad_shard")
            with self.assertRaises(OptimisticConflictError):
                store.retract_commit("tank-r2", "rk-1", reason="dup_retract")
            with self.assertRaises(RevisionNotFoundError):
                store.retract_commit("tank-r2", "missing-key", reason="nope")
        finally:
            store.close()

    def test_unknown_tank_and_forward_rollback_rejected(self) -> None:
        store = AquariumWalStore(":memory:")
        try:
            with self.assertRaises(RevisionNotFoundError):
                store.get_active_snapshot("no-such-tank")
            store.ensure_tank_initialized("tank-fwd", (0.25, 0.25, 0.25, 0.25))
            s1 = RankModelState("tank-fwd", 1, 0, 1, (0.3, 0.3, 0.2, 0.2))
            store.commit_revision("tank-fwd", "kf1", 0, 0, "h1", ["g1"], [], s1, "gd1")
            store.rollback_to_revision("tank-fwd", target_revision=0, reason="back_to_zero")
            with self.assertRaises(OptimisticConflictError):
                store.rollback_to_revision("tank-fwd", target_revision=1, reason="forward_not_allowed")
        finally:
            store.close()


if __name__ == "__main__":
    unittest.main()
