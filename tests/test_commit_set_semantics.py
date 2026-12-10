"""Regression tests for set-semantics commits: noop empty cycles, split/whole parity, retries, rollback."""

from __future__ import annotations

import os
import tempfile
import unittest

from reef_tank_biotope.aquarium_wal_store import IdempotencyConflictError, OptimisticConflictError
from reef_tank_biotope.pipeline import ReefBiotopePipeline
from reef_tank_biotope.reef_parity_probe import generate_synthetic_colonies
from reef_tank_biotope.tank_spec_ingest import candidate_to_mapping

_MAX_PEAK_BYTES = 64 * 1024 * 1024


def _rows(count: int = 24, seed: int = 777) -> list[dict]:
    return [candidate_to_mapping(c) for c in generate_synthetic_colonies(count=count, seed=seed, cutoff_day=60)]


class TestCommitSetSemantics(unittest.TestCase):
    def setUp(self) -> None:
        self.rows = _rows()

    def _pipeline(self) -> ReefBiotopePipeline:
        pipeline = ReefBiotopePipeline(db_path=":memory:")
        self.addCleanup(pipeline.close)
        return pipeline

    def test_empty_masked_cycles_do_not_move_weights_or_version(self) -> None:
        pipeline = self._pipeline()
        first = pipeline.commit_batch("tank-empty", "k1", 0, 60, self.rows[:8], microbatch_size=3)
        empty_cycles = (
            [],
            [{**self.rows[8], "is_quarantined": True}],
            [{**self.rows[9], "is_padding": True}],
            [{**self.rows[10], "acclimation_day": 999}],
        )
        for idx, payload in enumerate(empty_cycles):
            result = pipeline.commit_batch("tank-empty", f"empty-{idx}", first["revision_id"], 60, payload)
            self.assertFalse(result["applied"])
            self.assertEqual(result["revision_id"], first["revision_id"])
            self.assertEqual(result["weights"], first["weights"])
            self.assertEqual(result["guild_digest"], first["guild_digest"])
            self.assertEqual(result["step_index"], first["step_index"])
            self.assertEqual(result["active_colonies"], first["active_colonies"])

        # Empty cycles must not break a concurrent writer that still expects the first revision.
        second = pipeline.commit_batch("tank-empty", "k2", first["revision_id"], 60, self.rows[8:], microbatch_size=2)
        self.assertEqual(second["revision_id"], first["revision_id"] + 1)

    def test_split_commits_match_single_batch_at_every_boundary(self) -> None:
        whole = self._pipeline().commit_batch("tank-split", "whole", 0, 60, self.rows, microbatch_size=4)
        for cut in (1, 5, 12, 23):
            pipeline = self._pipeline()
            part_a = pipeline.commit_batch("tank-split", "part-a", 0, 60, self.rows[:cut], microbatch_size=2)
            part_b = pipeline.commit_batch(
                "tank-split", "part-b", part_a["revision_id"], 60, self.rows[cut:], microbatch_size=5
            )
            self.assertEqual(part_b["guild_digest"], whole["guild_digest"], msg=f"cut={cut}")
            self.assertEqual(part_b["weights"], whole["weights"], msg=f"cut={cut}")
            self.assertEqual(part_b["active_colonies"], whole["active_colonies"])

    def test_microbatch_size_and_order_do_not_change_outcome(self) -> None:
        baseline = self._pipeline().commit_batch("tank-mb", "base", 0, 60, self.rows, microbatch_size=1)
        for size in (2, 3, 7, 100):
            result = self._pipeline().commit_batch("tank-mb", "mb", 0, 60, self.rows, microbatch_size=size)
            self.assertEqual(result["guild_digest"], baseline["guild_digest"])
            self.assertEqual(result["weights"], baseline["weights"])
        shuffled = list(reversed(self.rows))
        result = self._pipeline().commit_batch("tank-mb", "shuf", 0, 60, shuffled, microbatch_size=3)
        self.assertEqual(result["guild_digest"], baseline["guild_digest"])
        self.assertEqual(result["weights"], baseline["weights"])

    def test_retry_with_new_key_is_not_double_counted(self) -> None:
        pipeline = self._pipeline()
        first = pipeline.commit_batch("tank-retry", "key-1", 0, 60, self.rows[:6])
        for attempt in range(3):
            replay = pipeline.commit_batch("tank-retry", f"key-retry-{attempt}", first["revision_id"], 60, self.rows[:6])
            self.assertFalse(replay["applied"])
            self.assertTrue(replay["deduplicated"])
            self.assertEqual(replay["revision_id"], first["revision_id"])
            self.assertEqual(replay["guild_digest"], first["guild_digest"])
            self.assertEqual(replay["active_colonies"], first["active_colonies"])
        self.assertEqual(len(pipeline.list_revisions("tank-retry")["revisions"]), 2)

    def test_same_key_conflicting_payload_still_rejected(self) -> None:
        pipeline = self._pipeline()
        first = pipeline.commit_batch("tank-conflict", "same-key", 0, 60, self.rows[:5])
        with self.assertRaises(IdempotencyConflictError):
            pipeline.commit_batch("tank-conflict", "same-key", first["revision_id"], 60, self.rows[5:10])
        with self.assertRaises(OptimisticConflictError):
            pipeline.commit_batch("tank-conflict", "fresh-key", 0, 60, self.rows[10:15])

    def test_rollback_restores_exact_revision_and_recommit_reproduces(self) -> None:
        pipeline = self._pipeline()
        first = pipeline.commit_batch("tank-rb", "rb-1", 0, 60, self.rows[:9], microbatch_size=2)
        pipeline.commit_batch("tank-rb", "rb-empty", first["revision_id"], 60, [])
        second = pipeline.commit_batch("tank-rb", "rb-2", first["revision_id"], 60, self.rows[9:], microbatch_size=3)

        rollback = pipeline.rollback("tank-rb", target_revision=first["revision_id"], reason="bleach_event")
        self.assertEqual(rollback["restored_weights"], first["weights"])
        listed = pipeline.list_revisions("tank-rb")
        self.assertEqual(listed["active_weights"], first["weights"])
        restored = next(r for r in listed["revisions"] if r["revision_id"] == first["revision_id"])
        self.assertEqual(restored["guild_digest"], first["guild_digest"])

        recommit = pipeline.commit_batch("tank-rb", "rb-3", first["revision_id"], 60, self.rows[9:], microbatch_size=3)
        self.assertEqual(recommit["guild_digest"], second["guild_digest"])
        self.assertEqual(recommit["weights"], second["weights"])

    def test_retraction_matches_clean_recomputation(self) -> None:
        pipeline = self._pipeline()
        keep = pipeline.commit_batch("tank-ret", "keep", 0, 60, self.rows[:10], microbatch_size=2)
        pipeline.commit_batch("tank-ret", "late", keep["revision_id"], 60, self.rows[10:], microbatch_size=2)
        retraction = pipeline.retract_batch("tank-ret", "late", reason="late_quarantine_alert")
        self.assertEqual(retraction["post_retraction_digest"], keep["guild_digest"])
        self.assertEqual(retraction["remaining_colonies"], keep["active_colonies"])

    def test_file_backed_ledger_is_consistent_across_instances(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "reef.sqlite3")
            writer = ReefBiotopePipeline(db_path=db_path)
            try:
                first = writer.commit_batch("tank-file", "f1", 0, 60, self.rows[:8], microbatch_size=2)
                reader = ReefBiotopePipeline(db_path=db_path)
                try:
                    second = reader.commit_batch("tank-file", "f2", first["revision_id"], 60, self.rows[8:], microbatch_size=2)
                    reference = self._pipeline().commit_batch("tank-file", "whole", 0, 60, self.rows, microbatch_size=2)
                    self.assertEqual(second["guild_digest"], reference["guild_digest"])
                    self.assertEqual(second["weights"], reference["weights"])
                    self.assertEqual(
                        writer.list_revisions("tank-file")["active_revision"], second["revision_id"]
                    )
                finally:
                    reader.close()
            finally:
                writer.close()

    def test_thousand_colonies_commit_within_budget_and_memory_ceiling(self) -> None:
        import time
        import tracemalloc

        colonies = generate_synthetic_colonies(count=1000, seed=4242, cutoff_day=60)
        pipeline = self._pipeline()
        tracemalloc.start()
        try:
            start = time.perf_counter()
            result = pipeline.commit_batch("tank-budget", "budget", 0, 60, colonies, microbatch_size=8)
            elapsed = time.perf_counter() - start
            _current, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertEqual(result["active_colonies"], 1000)
        self.assertLess(elapsed, 3.0)
        self.assertLess(peak, _MAX_PEAK_BYTES)


if __name__ == "__main__":
    unittest.main()
