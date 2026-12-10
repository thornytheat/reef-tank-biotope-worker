"""Unit tests for coral_guild_reduce exact Fraction reduction and late-guild retraction."""

from __future__ import annotations

import math
import random
import unittest

from reef_tank_biotope.coral_guild_reduce import (
    CoralGuildReducer,
    quantize_rational,
)
from reef_tank_biotope.salinity_par_norm import NormalizedColony


def _norm_colony(
    cid: str,
    guild: str,
    score: float,
    weight: float = 1.0,
    feats: tuple[float, ...] = (0.4, 0.5, 0.6, 0.7),
    thermal: float = 0.2,
    allelo: float = 0.15,
) -> NormalizedColony:
    return NormalizedColony(
        colony_id=cid,
        guild_id=guild,
        gallery_zone="north",
        acclimation_day=20,
        z_par=0.0,
        z_alkalinity=0.0,
        z_salinity=0.0,
        z_flow=0.0,
        thermal_stress=thermal,
        thermal_confidence=0.8,
        allelopathy_score=allelo,
        biotope_affinity=score,
        aligned_score=score,
        rank_features=feats,
        specimen_weight=weight,
    )


class TestCoralGuildReducer(unittest.TestCase):
    def setUp(self) -> None:
        self.reducer = CoralGuildReducer()

    def test_exact_invariance_across_single_micro_full_shuffled_shards(self) -> None:
        colonies = [
            _norm_colony(f"c-{i}", "sps_acropora" if i % 2 == 0 else "lps_euphyllia", 0.55 + 0.03 * i, 0.8 + 0.1 * (i % 4), (0.1 * i, 0.2, 0.3, 0.4))
            for i in range(1, 13)
        ]
        full = self.reducer.reduce_colonies("tank-inv", colonies)

        # Single-item merge
        single_maps = [self.reducer.reduce_to_accumulators([c]) for c in colonies]
        single_digest = self.reducer.finalize_digest("tank-inv", self.reducer.merge_accumulator_maps(*single_maps))

        # Microbatch size 3
        micro_maps = [self.reducer.reduce_to_accumulators(colonies[i : i + 3]) for i in range(0, len(colonies), 3)]
        micro_digest = self.reducer.finalize_digest("tank-inv", self.reducer.merge_accumulator_maps(*micro_maps))

        # Shuffled order
        shuffled = list(colonies)
        random.Random(42).shuffle(shuffled)
        shuf_digest = self.reducer.reduce_colonies("tank-inv", shuffled)

        # Sharded by guild then merged in reverse order
        g1 = self.reducer.reduce_to_accumulators([c for c in colonies if c.guild_id == "sps_acropora"])
        g2 = self.reducer.reduce_to_accumulators([c for c in colonies if c.guild_id == "lps_euphyllia"])
        shard_digest = self.reducer.finalize_digest("tank-inv", self.reducer.merge_accumulator_maps(g2, g1))

        for other in (single_digest, micro_digest, shuf_digest, shard_digest):
            self.assertEqual(full.canonical_digest, other.canonical_digest)
            self.assertEqual(full.guild_summaries, other.guild_summaries)

    def test_exact_late_guild_retraction_matches_clean_state(self) -> None:
        keep = [
            _norm_colony("k1", "sps_acropora", 0.91, 1.2),
            _norm_colony("k2", "lps_euphyllia", 0.77, 0.9),
        ]
        late_bad = [
            _norm_colony("b1", "sps_acropora", 0.11, 1.3),
            _norm_colony("b2", "bleach_zone", 0.05, 1.0),
        ]
        clean_digest = self.reducer.reduce_colonies("tank-ret", keep)
        combined_accs = self.reducer.reduce_to_accumulators(keep + late_bad)
        retracted_accs = self.reducer.reduce_to_accumulators(late_bad)

        delta = self.reducer.retract_accumulator_maps("tank-ret", combined_accs, retracted_accs)
        self.assertEqual(delta.retracted_colony_count, 2)
        self.assertEqual(delta.removed_empty_guilds, ("bleach_zone",))
        self.assertEqual(delta.post_retraction_digest.canonical_digest, clean_digest.canonical_digest)
        self.assertEqual(delta.post_retraction_digest.guild_summaries, clean_digest.guild_summaries)

    def test_retraction_underflow_and_unknown_guild_rejected(self) -> None:
        base = self.reducer.reduce_to_accumulators([_norm_colony("a1", "sps_acropora", 0.8, 1.0)])
        too_big = self.reducer.reduce_to_accumulators([_norm_colony("a2", "sps_acropora", 0.8, 2.5)])
        unknown = self.reducer.reduce_to_accumulators([_norm_colony("u1", "unknown_guild", 0.8, 1.0)])
        with self.assertRaises(ValueError):
            self.reducer.retract_accumulator_maps("tank-x", base, too_big)
        with self.assertRaises(ValueError):
            self.reducer.retract_accumulator_maps("tank-x", base, unknown)

    def test_zero_weight_colonies_are_ignored(self) -> None:
        cands = [
            _norm_colony("a1", "sps_acropora", 0.9, weight=1.0),
            _norm_colony("a-zero", "sps_acropora", 0.01, weight=0.0),
        ]
        digest = self.reducer.reduce_colonies("tank-z", cands)
        self.assertEqual(digest.total_active_colonies, 1)
        self.assertAlmostEqual(digest.guild_summaries["sps_acropora"].mean_aligned_score, 0.9, places=9)

    def test_empty_accumulator_is_merge_identity(self) -> None:
        empty = self.reducer.empty_accumulator("sps_acropora", 4)
        real = self.reducer.reduce_to_accumulators([_norm_colony("a1", "sps_acropora", 0.85, 1.5)])["sps_acropora"]
        self.assertEqual(self.reducer.merge_guild_pair(empty, real), real)
        self.assertEqual(self.reducer.merge_guild_pair(real, empty), real)
        summary = self.reducer.summarize_guild(empty)
        self.assertEqual(summary.active_count, 0)
        self.assertEqual(summary.exact_score_num, 0)

    def test_quantize_rational_rejects_non_finite(self) -> None:
        with self.assertRaises(ValueError):
            quantize_rational(math.inf)
        with self.assertRaises(ValueError):
            quantize_rational(math.nan)

    def test_feature_dim_mismatch_raises_on_merge(self) -> None:
        a = self.reducer.reduce_to_accumulators([_norm_colony("a1", "sps_acropora", 0.8, feats=(1.0, 2.0))])["sps_acropora"]
        b = self.reducer.reduce_to_accumulators([_norm_colony("a2", "sps_acropora", 0.8, feats=(1.0, 2.0, 3.0))])["sps_acropora"]
        with self.assertRaises(ValueError):
            self.reducer.merge_guild_pair(a, b)


if __name__ == "__main__":
    unittest.main()
