"""Unit tests for bleach_drift_gate outlier quarantine, attenuation, logit scaling, and fencing."""

from __future__ import annotations

import math
import unittest

from reef_tank_biotope.bleach_drift_gate import (
    BleachDriftGate,
    DriftGatePolicy,
    StaleRevisionError,
    stable_logit_weights,
)
from reef_tank_biotope.coral_guild_reduce import (
    GuildCompatibilitySummary,
    ShardReductionDigest,
)


def _summary(
    gid: str,
    score: float = 0.85,
    thermal: float = 0.2,
    allelo: float = 0.15,
    weight: float = 2.0,
) -> GuildCompatibilitySummary:
    return GuildCompatibilitySummary(
        guild_id=gid,
        active_count=2,
        total_weight=weight,
        mean_aligned_score=score,
        mean_biotope_affinity=score,
        mean_thermal_stress=thermal,
        mean_allelopathy=allelo,
        mean_features=(0.5, 0.5, 0.5, 0.5),
        exact_score_num=85,
        exact_score_den=100,
    )


def _digest(summaries: dict[str, GuildCompatibilitySummary]) -> ShardReductionDigest:
    return ShardReductionDigest(
        tank_id="tank-gate",
        total_active_colonies=sum(s.active_count for s in summaries.values()),
        guild_summaries=summaries,
        accumulators={},
        canonical_digest="dummy-digest",
    )


class TestBleachDriftGate(unittest.TestCase):
    def test_extreme_logits_normalize_without_overflow_or_underflow(self) -> None:
        high = stable_logit_weights({"a": 1200.0, "b": 1201.0, "c": 1199.0})
        self.assertAlmostEqual(sum(high.weights.values()), 1.0, places=12)
        self.assertGreater(high.weights["b"], high.weights["a"])
        self.assertGreater(high.weights["a"], high.weights["c"])

        low = stable_logit_weights({"x": -1500.0, "y": -1499.0})
        self.assertAlmostEqual(sum(low.weights.values()), 1.0, places=12)
        self.assertTrue(all(math.isfinite(v) for v in low.weights.values()))

        empty = stable_logit_weights({})
        self.assertEqual(empty.weights, {})

    def test_hard_thermal_and_allelopathy_guilds_are_quarantined(self) -> None:
        gate = BleachDriftGate()
        dig = _digest(
            {
                "sps_acropora": _summary("sps_acropora", thermal=0.2, allelo=0.1),
                "lps_euphyllia": _summary("lps_euphyllia", thermal=0.3, allelo=0.2),
                "bleach_hotspot": _summary("bleach_hotspot", thermal=4.5, allelo=0.3),
                "toxic_soft": _summary("toxic_soft", thermal=0.4, allelo=3.5),
            }
        )
        bundle = gate.evaluate_digest(dig, husbandry_revision=0, fence_epoch=0)
        self.assertEqual(bundle.quarantined_guilds, ("bleach_hotspot", "toxic_soft"))
        self.assertNotIn("bleach_hotspot", bundle.effective_weights)
        self.assertNotIn("toxic_soft", bundle.effective_weights)
        self.assertAlmostEqual(sum(bundle.effective_weights.values()), 1.0, places=12)

    def test_moderate_drift_guild_is_attenuated(self) -> None:
        gate = BleachDriftGate()
        dig = _digest(
            {
                "sps_acropora": _summary("sps_acropora", score=0.85, thermal=0.2),
                "warm_margin": _summary("warm_margin", score=0.85, thermal=2.4),
            }
        )
        bundle = gate.evaluate_digest(dig, husbandry_revision=0, fence_epoch=0)
        self.assertEqual(bundle.attenuated_guilds, ("warm_margin",))
        self.assertLess(bundle.decisions["warm_margin"].attenuation_factor, 1.0)
        self.assertLess(bundle.effective_weights["warm_margin"], bundle.effective_weights["sps_acropora"])

    def test_stale_revision_and_stale_fence_epoch_rejected(self) -> None:
        gate = BleachDriftGate()
        gate.advance_fence(new_min_revision=3, new_fence_epoch=1)
        dig = _digest({"sps_acropora": _summary("sps_acropora")})

        with self.assertRaises(StaleRevisionError):
            gate.evaluate_digest(dig, husbandry_revision=2, fence_epoch=1)
        with self.assertRaises(StaleRevisionError):
            gate.evaluate_digest(dig, husbandry_revision=3, fence_epoch=0)

        ok = gate.evaluate_digest(dig, husbandry_revision=3, fence_epoch=1)
        self.assertEqual(ok.fence_epoch, 1)

    def test_rollback_requires_strictly_increasing_fence_epoch(self) -> None:
        gate = BleachDriftGate()
        gate.advance_fence(new_min_revision=4, new_fence_epoch=2)
        with self.assertRaises(ValueError):
            gate.reset_for_rollback(restored_revision=2, new_fence_epoch=2)
        gate.reset_for_rollback(restored_revision=2, new_fence_epoch=3)
        self.assertEqual(gate.min_revision, 2)
        self.assertEqual(gate.fence_epoch, 3)

    def test_robust_mad_outlier_triggers_attenuation_or_quarantine(self) -> None:
        gate = BleachDriftGate(policy=DriftGatePolicy(soft_thermal_threshold=5.0, hard_thermal_threshold=6.0))
        dig = _digest(
            {
                "g1": _summary("g1", thermal=0.20),
                "g2": _summary("g2", thermal=0.22),
                "g3": _summary("g3", thermal=0.24),
                "g4": _summary("g4", thermal=0.21),
                "g_spike": _summary("g_spike", thermal=1.50),
            }
        )
        bundle = gate.evaluate_digest(dig, husbandry_revision=0, fence_epoch=0)
        self.assertIn("g_spike", bundle.quarantined_guilds)

    def test_non_finite_logit_or_bad_temperature_rejected(self) -> None:
        with self.assertRaises(ValueError):
            stable_logit_weights({"a": math.nan})
        with self.assertRaises(ValueError):
            stable_logit_weights({"a": 1.0}, temperature=0.0)


if __name__ == "__main__":
    unittest.main()
