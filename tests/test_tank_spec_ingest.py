"""Unit tests for tank_spec_ingest causal slicing, masking, and canonical ordering."""

from __future__ import annotations

import math
import unittest

from reef_tank_biotope.tank_spec_ingest import (
    ColonyCandidate,
    GallerySliceRequest,
    TankSpecIngestor,
    candidate_from_mapping,
    candidate_to_mapping,
)


def _make_colony(
    colony_id: str,
    guild_id: str = "sps_acropora",
    zone: str = "north_shelf",
    day: int = 15,
    par: float = 320.0,
    is_quarantined: bool = False,
    is_padding: bool = False,
    weight: float = 1.0,
) -> ColonyCandidate:
    return ColonyCandidate(
        colony_id=colony_id,
        guild_id=guild_id,
        gallery_zone=zone,
        acclimation_day=day,
        par_umol=par,
        alkalinity_dkh=8.4,
        salinity_psu=35.1,
        flow_cms=22.0,
        thermal_stress=0.2,
        allelopathy_score=0.1,
        biotope_affinity=0.9,
        rank_features=(0.7, 0.5, 0.6, 0.4),
        is_quarantined=is_quarantined,
        is_padding=is_padding,
        specimen_weight=weight,
    )


class TestTankSpecIngestor(unittest.TestCase):
    def setUp(self) -> None:
        self.ingestor = TankSpecIngestor()

    def test_causal_cutoff_excludes_future_acclimation_days(self) -> None:
        cands = (
            _make_colony("c-day10", day=10),
            _make_colony("c-day30", day=30),
            _make_colony("c-day31-future", day=31),
            _make_colony("c-day90-future", day=90),
        )
        res = self.ingestor.ingest_slice(GallerySliceRequest("tank-a", cutoff_day=30, candidates=cands))
        self.assertEqual([c.colony_id for c in res.active_candidates], ["c-day10", "c-day30"])
        self.assertEqual(res.audit.future_excluded_count, 2)
        self.assertEqual(res.audit.accepted_count, 2)

    def test_quarantine_and_padding_masks_zero_contribution(self) -> None:
        clean = (_make_colony("c-1", day=12), _make_colony("c-2", day=14, guild_id="lps_euphyllia"))
        masked = clean + (
            _make_colony("q-1", day=10, par=9999.0, is_quarantined=True, weight=10.0),
            _make_colony("p-1", day=10, par=8888.0, is_padding=True, weight=10.0),
        )
        res_clean = self.ingestor.ingest_slice(GallerySliceRequest("tank-a", cutoff_day=20, candidates=clean))
        res_masked = self.ingestor.ingest_slice(GallerySliceRequest("tank-a", cutoff_day=20, candidates=masked))
        self.assertEqual(res_clean.canonical_digest, res_masked.canonical_digest)
        self.assertEqual(res_clean.active_candidates, res_masked.active_candidates)
        self.assertEqual(res_masked.audit.quarantined_excluded_count, 1)
        self.assertEqual(res_masked.audit.padding_excluded_count, 1)

    def test_canonical_ordering_is_permutation_invariant(self) -> None:
        cands = (
            _make_colony("c-3", guild_id="soft_octocoral", zone="south_basin", day=20),
            _make_colony("c-1", guild_id="lps_euphyllia", zone="central_arch", day=12),
            _make_colony("c-2", guild_id="sps_acropora", zone="north_shelf", day=10),
        )
        rev = tuple(reversed(cands))
        r1 = self.ingestor.ingest_slice(GallerySliceRequest("tank-a", cutoff_day=30, candidates=cands))
        r2 = self.ingestor.ingest_slice(GallerySliceRequest("tank-a", cutoff_day=30, candidates=rev))
        self.assertEqual(r1.canonical_digest, r2.canonical_digest)
        self.assertEqual([c.colony_id for c in r1.active_candidates], ["c-1", "c-3", "c-2"])

    def test_invalid_nan_zero_weight_and_feature_dim_filtered(self) -> None:
        cands = (
            _make_colony("valid", day=10),
            _make_colony("nan-par", day=10, par=math.nan),
            _make_colony("zero-weight", day=10, weight=0.0),
            ColonyCandidate(
                colony_id="bad-dim",
                guild_id="sps_acropora",
                gallery_zone="north",
                acclimation_day=10,
                par_umol=300.0,
                alkalinity_dkh=8.5,
                salinity_psu=35.0,
                flow_cms=20.0,
                thermal_stress=0.1,
                allelopathy_score=0.1,
                biotope_affinity=0.8,
                rank_features=(0.1, 0.2),
            ),
        )
        res = self.ingestor.ingest_slice(
            GallerySliceRequest("tank-a", cutoff_day=20, candidates=cands, expected_feature_dim=4)
        )
        self.assertEqual([c.colony_id for c in res.active_candidates], ["valid"])
        self.assertEqual(res.audit.invalid_excluded_count, 3)

    def test_deduplication_and_allowed_guild_filter(self) -> None:
        cands = (
            _make_colony("dup-1", guild_id="sps_acropora", day=10),
            _make_colony("dup-1", guild_id="sps_acropora", day=12),
            _make_colony("other-1", guild_id="soft_octocoral", day=10),
        )
        res = self.ingestor.ingest_slice(
            GallerySliceRequest(
                tank_id="tank-a",
                cutoff_day=20,
                candidates=cands,
                allowed_guilds=frozenset({"sps_acropora"}),
                deduplicate_by_id=True,
            )
        )
        self.assertEqual([c.colony_id for c in res.active_candidates], ["dup-1"])
        self.assertEqual(res.audit.duplicate_excluded_count, 1)
        self.assertEqual(res.audit.guild_excluded_count, 1)

    def test_partition_microbatches_and_split_by_guild(self) -> None:
        cands = (
            _make_colony("a1", guild_id="sps_acropora", day=5),
            _make_colony("a2", guild_id="sps_acropora", day=6),
            _make_colony("b1", guild_id="lps_euphyllia", day=7),
            _make_colony("c1", guild_id="soft_octocoral", day=8),
            _make_colony("c2", guild_id="soft_octocoral", day=9),
        )
        ingested = self.ingestor.ingest_slice(GallerySliceRequest("tank-a", cutoff_day=20, candidates=cands))
        parts = self.ingestor.partition_microbatches(ingested, microbatch_size=2)
        self.assertEqual([len(p.active_candidates) for p in parts], [2, 2, 1])
        shards = self.ingestor.split_by_guild(ingested)
        self.assertEqual(sorted(shards.keys()), ["lps_euphyllia", "soft_octocoral", "sps_acropora"])
        with self.assertRaises(ValueError):
            self.ingestor.partition_microbatches(ingested, microbatch_size=0)

    def test_mapping_roundtrip_and_raw_ingest(self) -> None:
        orig = _make_colony("rt-1", guild_id="coralline_crust", day=18)
        payload = candidate_to_mapping(orig)
        restored = candidate_from_mapping(payload)
        self.assertEqual(orig, restored)
        res = self.ingestor.ingest_raw_mappings("tank-rt", cutoff_day=25, raw_items=[payload])
        self.assertEqual(res.audit.accepted_count, 1)
        self.assertEqual(res.guild_counts, {"coralline_crust": 1})


if __name__ == "__main__":
    unittest.main()
