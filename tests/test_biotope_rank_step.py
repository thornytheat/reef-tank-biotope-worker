"""Unit tests for biotope_rank_step microbatch gradient accumulation, clipping, decay, and fencing."""

from __future__ import annotations

import math
import unittest

from reef_tank_biotope.biotope_rank_step import (
    BiotopeRankStepper,
    RankerPolicy,
    RevisionFenceError,
    clip_gradient_l2,
)
from reef_tank_biotope.bleach_drift_gate import BleachDriftGate
from reef_tank_biotope.coral_guild_reduce import (
    GuildCompatibilitySummary,
    ShardReductionDigest,
)


def _make_digest() -> ShardReductionDigest:
    summaries = {
        "sps_acropora": GuildCompatibilitySummary(
            guild_id="sps_acropora",
            active_count=3,
            total_weight=3.2,
            mean_aligned_score=0.88,
            mean_biotope_affinity=0.90,
            mean_thermal_stress=0.18,
            mean_allelopathy=0.12,
            mean_features=(0.82, 0.45, 0.61, 0.33),
            exact_score_num=88,
            exact_score_den=100,
        ),
        "lps_euphyllia": GuildCompatibilitySummary(
            guild_id="lps_euphyllia",
            active_count=2,
            total_weight=2.1,
            mean_aligned_score=0.76,
            mean_biotope_affinity=0.80,
            mean_thermal_stress=0.22,
            mean_allelopathy=0.24,
            mean_features=(0.51, 0.74, 0.48, 0.59),
            exact_score_num=76,
            exact_score_den=100,
        ),
        "soft_octocoral": GuildCompatibilitySummary(
            guild_id="soft_octocoral",
            active_count=2,
            total_weight=1.9,
            mean_aligned_score=0.71,
            mean_biotope_affinity=0.75,
            mean_thermal_stress=0.15,
            mean_allelopathy=0.31,
            mean_features=(0.42, 0.66, 0.79, 0.44),
            exact_score_num=71,
            exact_score_den=100,
        ),
    }
    return ShardReductionDigest(
        tank_id="tank-rank",
        total_active_colonies=7,
        guild_summaries=summaries,
        accumulators={},
        canonical_digest="rank-digest",
    )


class TestBiotopeRankStepper(unittest.TestCase):
    def setUp(self) -> None:
        self.stepper = BiotopeRankStepper(RankerPolicy(base_learning_rate=0.1, maturation_decay_rate=0.1))
        self.digest = _make_digest()
        self.bundle = BleachDriftGate().evaluate_digest(self.digest, husbandry_revision=0, fence_epoch=0)

    def test_microbatch_accumulation_matches_full_batch_step(self) -> None:
        state_full = self.stepper.init_state("tank-rank", feature_dim=4)
        acc_full = self.stepper.start_accumulator(state_full)
        self.stepper.accumulate_digest(state_full, acc_full, self.digest, self.bundle)
        next_full, rec_full = self.stepper.apply_accumulated_step(state_full, acc_full)

        state_micro = self.stepper.init_state("tank-rank", feature_dim=4)
        acc_micro = self.stepper.start_accumulator(state_micro)
        for gid in reversed(sorted(self.digest.guild_summaries)):
            self.stepper.accumulate_guild_subset(
                state_micro,
                acc_micro,
                {gid: self.digest.guild_summaries[gid]},
                self.bundle,
            )
        next_micro, rec_micro = self.stepper.apply_accumulated_step(state_micro, acc_micro)

        self.assertEqual(rec_micro.microbatches_merged, 3)
        self.assertEqual(rec_full.microbatches_merged, 1)
        self.assertEqual(next_full.weights, next_micro.weights)
        self.assertEqual(rec_full.raw_grad_norm, rec_micro.raw_grad_norm)

    def test_l2_norm_clipping_caps_huge_gradients_without_overflow(self) -> None:
        clipped, raw_norm, clipped_norm, was_clipped = clip_gradient_l2((3e150, 4e150), max_norm=2.0)
        self.assertTrue(was_clipped)
        self.assertAlmostEqual(clipped_norm, 2.0, places=12)
        self.assertGreater(raw_norm, 1e150)
        self.assertAlmostEqual(math.hypot(*clipped), 2.0, places=12)

        unclipped, r2, c2, flag2 = clip_gradient_l2((0.3, 0.4), max_norm=1.0)
        self.assertFalse(flag2)
        self.assertEqual(unclipped, (0.3, 0.4))
        self.assertAlmostEqual(r2, c2, places=12)

    def test_maturation_decay_schedule_decreases_monotonically(self) -> None:
        lr0 = self.stepper.maturation_learning_rate(0)
        lr1 = self.stepper.maturation_learning_rate(1)
        lr5 = self.stepper.maturation_learning_rate(5)
        self.assertGreater(lr0, lr1)
        self.assertGreater(lr1, lr5)
        self.assertAlmostEqual(lr0, 0.1, places=12)

    def test_revision_fence_rejects_stale_accumulator_and_bundle(self) -> None:
        state_v0 = self.stepper.init_state("tank-rank", feature_dim=4, husbandry_revision=0, fence_epoch=0)
        stale_acc = self.stepper.start_accumulator(state_v0)
        restored = self.stepper.restore_state_with_new_fence(state_v0, new_fence_epoch=1)

        with self.assertRaises(RevisionFenceError):
            self.stepper.accumulate_digest(restored, stale_acc, self.digest, self.bundle)
        with self.assertRaises(RevisionFenceError):
            self.stepper.apply_accumulated_step(restored, stale_acc)

        fresh_acc = self.stepper.start_accumulator(restored)
        with self.assertRaises(RevisionFenceError):
            self.stepper.accumulate_digest(restored, fresh_acc, self.digest, self.bundle)

    def test_empty_accumulator_step_preserves_weights_and_advances_revision(self) -> None:
        state = self.stepper.init_state("tank-rank", feature_dim=4)
        acc = self.stepper.start_accumulator(state)
        next_state, receipt = self.stepper.apply_accumulated_step(state, acc)
        self.assertEqual(next_state.weights, state.weights)
        self.assertEqual(next_state.husbandry_revision, 1)
        self.assertEqual(receipt.raw_grad_norm, 0.0)

    def test_non_increasing_next_revision_or_fence_rejected(self) -> None:
        state = self.stepper.init_state("tank-rank", feature_dim=4, husbandry_revision=2, fence_epoch=1)
        acc = self.stepper.start_accumulator(state)
        with self.assertRaises(RevisionFenceError):
            self.stepper.apply_accumulated_step(state, acc, next_revision=2)
        with self.assertRaises(RevisionFenceError):
            self.stepper.restore_state_with_new_fence(state, new_fence_epoch=1)

    def test_score_features_validates_dimension(self) -> None:
        state = self.stepper.init_state("tank-rank", feature_dim=4, initial_weights=(1.0, 2.0, 3.0, 4.0))
        self.assertAlmostEqual(self.stepper.score_features(state, (1.0, 0.5, 0.0, 0.25)), 3.0, places=12)
        with self.assertRaises(ValueError):
            self.stepper.score_features(state, (1.0, 2.0))


if __name__ == "__main__":
    unittest.main()
