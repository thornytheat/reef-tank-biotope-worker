"""Unit tests for reef_parity_probe 6-topology parity verification and O(N) memory scaling."""

from __future__ import annotations

import unittest

from reef_tank_biotope.reef_parity_probe import (
    ReefParityProbe,
    generate_synthetic_colonies,
)


class TestReefParityProbe(unittest.TestCase):
    def setUp(self) -> None:
        self.probe = ReefParityProbe(tolerance=1e-12)

    def test_six_topology_parity_exact_digest_and_weights(self) -> None:
        colonies = generate_synthetic_colonies(count=20, seed=9823, cutoff_day=60)
        report = self.probe.verify_parity("probe-tank-1", cutoff_day=60, candidates=colonies)
        self.assertTrue(report.passed)
        self.assertTrue(report.all_digests_exact_match)
        self.assertLessEqual(report.max_weight_drift, 1e-12)
        names = [s.scenario_name for s in report.scenarios]
        self.assertEqual(
            names,
            [
                "full_batch",
                "single_item",
                "microbatch_3",
                "shuffled_order",
                "multi_guild_sharded",
                "padded_quarantined",
            ],
        )

    def test_parity_with_bleach_outlier_guild_quarantined_identically(self) -> None:
        colonies = generate_synthetic_colonies(
            count=16,
            seed=303,
            cutoff_day=60,
            include_bleach_outlier=True,
        )
        report = self.probe.verify_parity("probe-bleach", cutoff_day=60, candidates=colonies)
        self.assertTrue(report.passed)
        for scenario in report.scenarios:
            self.assertEqual(scenario.quarantined_guilds, ("bleach_hotspot",))

    def test_linear_memory_scaling_with_tracemalloc(self) -> None:
        mem_report = self.probe.probe_linear_memory(sizes=(40, 120, 240), max_overhead_factor=2.5)
        self.assertEqual(len(mem_report.points), 3)
        self.assertTrue(mem_report.within_linear_bound)
        self.assertLessEqual(mem_report.linearity_overhead_factor, 2.5)
        for pt in mem_report.points:
            self.assertGreater(pt.peak_bytes, 0)
            self.assertGreater(pt.bytes_per_item, 0.0)

    def test_parity_handles_empty_candidate_stream_gracefully(self) -> None:
        report = self.probe.verify_parity("probe-empty", cutoff_day=30, candidates=())
        self.assertTrue(report.passed)
        self.assertTrue(report.all_digests_exact_match)
        for s in report.scenarios:
            self.assertEqual(s.active_colonies, 0)

    def test_synthetic_colony_generator_is_deterministic(self) -> None:
        a = generate_synthetic_colonies(count=12, seed=1234, cutoff_day=45)
        b = generate_synthetic_colonies(count=12, seed=1234, cutoff_day=45)
        self.assertEqual(a, b)

    def test_probe_linear_memory_validates_sizes_argument(self) -> None:
        with self.assertRaises(ValueError):
            self.probe.probe_linear_memory(sizes=(100,))
        with self.assertRaises(ValueError):
            self.probe.probe_linear_memory(sizes=(0, 50))


if __name__ == "__main__":
    unittest.main()
