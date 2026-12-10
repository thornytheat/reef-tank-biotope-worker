"""Unit tests for salinity_par_norm shifted moments, degeneracy guards, and thermal scaling."""

from __future__ import annotations

import math
import unittest

from reef_tank_biotope.salinity_par_norm import (
    SalinityParNormalizer,
    stable_thermal_confidence,
)
from reef_tank_biotope.tank_spec_ingest import ColonyCandidate


def _colony(
    cid: str,
    guild: str = "sps_acropora",
    par: float = 300.0,
    alk: float = 8.4,
    sal: float = 35.0,
    flow: float = 20.0,
    thermal: float = 0.2,
) -> ColonyCandidate:
    return ColonyCandidate(
        colony_id=cid,
        guild_id=guild,
        gallery_zone="north",
        acclimation_day=15,
        par_umol=par,
        alkalinity_dkh=alk,
        salinity_psu=sal,
        flow_cms=flow,
        thermal_stress=thermal,
        allelopathy_score=0.1,
        biotope_affinity=0.9,
        rank_features=(0.5, 0.5, 0.5, 0.5),
    )


class TestSalinityParNormalizer(unittest.TestCase):
    def setUp(self) -> None:
        self.norm = SalinityParNormalizer()

    def test_large_baseline_offset_shift_invariance_no_cancellation(self) -> None:
        base_vals = [1.0, 2.0, 3.0, 4.0, 5.0]
        shifted_vals = [1e9 + v for v in base_vals]
        m_base = self.norm.compute_channel_moment("salinity_psu", base_vals)
        m_shift = self.norm.compute_channel_moment("salinity_psu", shifted_vals)
        self.assertAlmostEqual(m_base.variance, 2.0, places=12)
        self.assertAlmostEqual(m_shift.variance, 2.0, places=12)
        self.assertAlmostEqual(m_shift.mean - 1e9, m_base.mean, places=12)
        self.assertAlmostEqual(
            self.norm.standardize_value(1e9 + 5.0, m_shift),
            self.norm.standardize_value(5.0, m_base),
            places=12,
        )

    def test_merge_channel_moments_is_order_and_partition_invariant(self) -> None:
        vals = [1e8 + 0.1, 1e8 + 0.4, 1e8 + 0.9, 1e8 + 1.6, 1e8 + 2.5, 1e8 + 3.6]
        full = self.norm.compute_channel_moment("par_umol", vals)
        left = self.norm.compute_channel_moment("par_umol", vals[:2])
        mid = self.norm.compute_channel_moment("par_umol", vals[2:4])
        right = self.norm.compute_channel_moment("par_umol", vals[4:])
        merged_a = self.norm.merge_channel_moments(self.norm.merge_channel_moments(left, mid), right)
        merged_b = self.norm.merge_channel_moments(right, self.norm.merge_channel_moments(mid, left))
        self.assertEqual(full.mean_exact, merged_a.mean_exact)
        self.assertEqual(full.variance_exact, merged_a.variance_exact)
        self.assertEqual(merged_a.mean_exact, merged_b.mean_exact)
        self.assertEqual(merged_a.variance_exact, merged_b.variance_exact)

    def test_zero_variance_and_empty_guild_guard(self) -> None:
        empty_m = self.norm.compute_channel_moment("salinity_psu", [])
        self.assertTrue(empty_m.is_degenerate)
        self.assertEqual(self.norm.standardize_value(35.0, empty_m), 0.0)

        const_cols = [_colony("c1", sal=35.0, par=250.0), _colony("c2", sal=35.0, par=250.0)]
        report = self.norm.normalize_candidates("tank-const", const_cols)
        self.assertIn("sps_acropora:salinity_psu", report.degenerate_channels)
        for nc in report.normalized_colonies:
            self.assertEqual(nc.z_salinity, 0.0)
            self.assertEqual(nc.z_par, 0.0)
            self.assertTrue(math.isfinite(nc.aligned_score))

    def test_extreme_thermal_stress_confidence_no_overflow(self) -> None:
        low = stable_thermal_confidence(-5000.0)
        high = stable_thermal_confidence(5000.0)
        mid = stable_thermal_confidence(1.5, scale=1.0, center=1.5)
        nan_val = stable_thermal_confidence(math.nan)
        self.assertEqual(low, 1.0)
        self.assertEqual(high, 0.0)
        self.assertAlmostEqual(mid, 0.5, places=12)
        self.assertEqual(nan_val, 0.0)

    def test_merge_profiles_matches_full_profile(self) -> None:
        cands = [
            _colony("a1", par=300.0, alk=8.2, sal=35.0, flow=20.0),
            _colony("a2", par=360.0, alk=8.8, sal=35.4, flow=28.0),
            _colony("a3", par=330.0, alk=8.5, sal=35.2, flow=24.0),
        ]
        full = self.norm.build_profile("sps_acropora", cands)
        p1 = self.norm.build_profile("sps_acropora", cands[:1])
        p2 = self.norm.build_profile("sps_acropora", cands[1:])
        merged = self.norm.merge_profiles(p1, p2)
        self.assertEqual(merged.sample_count, full.sample_count)
        for ch_name, ch_moment in full.channels.items():
            self.assertEqual(merged.channels[ch_name].mean_exact, ch_moment.mean_exact)
            self.assertEqual(merged.channels[ch_name].variance_exact, ch_moment.variance_exact)

    def test_z_clip_bounds_outlier_channel_deviation(self) -> None:
        norm_clip = SalinityParNormalizer(z_clip=2.0)
        vals = [10.0] * 30 + [1000.0]
        moment = norm_clip.compute_channel_moment("par_umol", vals)
        z = norm_clip.standardize_value(1000.0, moment)
        self.assertEqual(z, 2.0)

    def test_channel_and_profile_mismatch_raise_value_error(self) -> None:
        m1 = self.norm.compute_channel_moment("par_umol", [1.0, 2.0])
        m2 = self.norm.compute_channel_moment("flow_cms", [1.0, 2.0])
        with self.assertRaises(ValueError):
            self.norm.merge_channel_moments(m1, m2)
        p1 = self.norm.build_profile("guild_a", [_colony("x1", guild="guild_a")])
        p2 = self.norm.build_profile("guild_b", [_colony("x2", guild="guild_b")])
        with self.assertRaises(ValueError):
            self.norm.merge_profiles(p1, p2)


if __name__ == "__main__":
    unittest.main()
