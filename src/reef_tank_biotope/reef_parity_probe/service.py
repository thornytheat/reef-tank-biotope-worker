"""Multi-topology numerical invariance verification and tracemalloc O(N) memory probing."""

from __future__ import annotations

import gc
import random
import time
import tracemalloc
from typing import Iterable, Sequence

from reef_tank_biotope.biotope_rank_step import BiotopeRankStepper, RankerPolicy
from reef_tank_biotope.bleach_drift_gate import BleachDriftGate, DriftGatePolicy
from reef_tank_biotope.coral_guild_reduce import CoralGuildReducer
from reef_tank_biotope.reef_parity_probe.contracts import (
    MemoryProbeReport,
    MemoryScalingPoint,
    ParityScenarioResult,
    ParityVerificationReport,
)
from reef_tank_biotope.salinity_par_norm import GuildHabitatProfile, SalinityParNormalizer
from reef_tank_biotope.tank_spec_ingest import ColonyCandidate, GallerySliceRequest, TankSpecIngestor

_GUILDS = ("sps_acropora", "lps_euphyllia", "soft_octocoral", "coralline_crust")
_ZONES = ("north_shelf", "central_arch", "south_basin", "rim_ledge")


def generate_synthetic_colonies(
    count: int,
    seed: int = 2026,
    cutoff_day: int = 60,
    include_bleach_outlier: bool = False,
    id_offset: int = 0,
) -> tuple[ColonyCandidate, ...]:
    """Deterministically synthesize coral-colony candidates across four marine aquarium guilds.

    ``id_offset`` shifts the generated ``colony_id`` numbering so independently generated
    batches can be combined without colliding on specimen identifiers.
    """
    rng = random.Random(seed)
    items: list[ColonyCandidate] = []
    for idx in range(count):
        slot = idx % len(_GUILDS)
        items.append(
            ColonyCandidate(
                colony_id=f"col-{id_offset + idx:05d}",
                guild_id=_GUILDS[slot],
                gallery_zone=_ZONES[slot],
                acclimation_day=1 + (idx % max(1, cutoff_day)),
                par_umol=round(120.0 + 75.0 * slot + rng.uniform(-18.0, 18.0), 3),
                alkalinity_dkh=round(8.2 + rng.uniform(-0.4, 0.5), 3),
                salinity_psu=round(35.0 + rng.uniform(-0.25, 0.25), 3),
                flow_cms=round(14.0 + 4.0 * slot + rng.uniform(-2.0, 2.0), 3),
                thermal_stress=round(rng.uniform(0.08, 0.35), 4),
                allelopathy_score=round(rng.uniform(0.05, 0.40), 4),
                biotope_affinity=round(rng.uniform(0.72, 0.96), 4),
                rank_features=tuple(round(rng.uniform(0.2, 0.95), 4) for _ in range(4)),
                specimen_weight=round(rng.uniform(0.75, 1.45), 3),
            )
        )
    if include_bleach_outlier:
        for j in range(2):
            items.append(
                ColonyCandidate(
                    colony_id=f"bleach-out-{j:02d}",
                    guild_id="bleach_hotspot",
                    gallery_zone="lamp_focus",
                    acclimation_day=15 + j,
                    par_umol=640.0 + j * 10.0,
                    alkalinity_dkh=9.9,
                    salinity_psu=36.5,
                    flow_cms=7.0,
                    thermal_stress=4.9 + j * 0.2,
                    allelopathy_score=3.5 + j * 0.1,
                    biotope_affinity=0.22,
                    rank_features=(0.12, 0.91, 0.15, 0.89),
                )
            )
    return tuple(items)


class ReefParityProbe:
    """Verifies bit/sub-eps parity across six execution modes and O(N) memory scaling."""

    def __init__(
        self,
        tolerance: float = 1e-12,
        drift_policy: DriftGatePolicy | None = None,
        ranker_policy: RankerPolicy | None = None,
    ) -> None:
        self._tolerance = tolerance
        self._ingestor = TankSpecIngestor()
        self._normalizer = SalinityParNormalizer()
        self._reducer = CoralGuildReducer()
        self._drift_policy = drift_policy or DriftGatePolicy()
        self._ranker_policy = ranker_policy or RankerPolicy()

    def _run_topology(
        self,
        tank_id: str,
        cutoff_day: int,
        raw_candidates: Sequence[ColonyCandidate],
        scenario_name: str,
        microbatch_size: int | None,
        shard_by_guild: bool = False,
        initial_weights: tuple[float, ...] = (0.25, 0.25, 0.25, 0.25),
    ) -> ParityScenarioResult:
        """Execute full alignment flow under a specific chunking/sharding strategy."""
        ingested = self._ingestor.ingest_slice(
            GallerySliceRequest(tank_id, cutoff_day, tuple(raw_candidates), expected_feature_dim=len(initial_weights))
        )
        if shard_by_guild:
            sub_slices = list(self._ingestor.split_by_guild(ingested).values())
        elif microbatch_size is not None:
            sub_slices = self._ingestor.partition_microbatches(ingested, microbatch_size)
        else:
            sub_slices = [ingested] if ingested.active_candidates else []

        merged_profiles: dict[str, GuildHabitatProfile] = {}
        merged_global: GuildHabitatProfile | None = None
        for sub in sub_slices:
            sub_g = self._normalizer.build_profile("__global__", sub.active_candidates)
            merged_global = sub_g if merged_global is None else self._normalizer.merge_profiles(merged_global, sub_g)
            grouped: dict[str, list[ColonyCandidate]] = {}
            for cand in sub.active_candidates:
                grouped.setdefault(cand.guild_id, []).append(cand)
            for gid, rows in grouped.items():
                part = self._normalizer.build_profile(gid, rows)
                merged_profiles[gid] = part if gid not in merged_profiles else self._normalizer.merge_profiles(merged_profiles[gid], part)

        shard_accs = [
            self._reducer.reduce_to_accumulators(
                self._normalizer.normalize_slice(sub, reference_profiles=merged_profiles, global_reference=merged_global).normalized_colonies
            )
            for sub in sub_slices
        ]
        digest = self._reducer.finalize_digest(tank_id, self._reducer.merge_accumulator_maps(*shard_accs))
        bundle = BleachDriftGate(policy=self._drift_policy).evaluate_digest(digest, husbandry_revision=0, fence_epoch=0)

        stepper = BiotopeRankStepper(policy=self._ranker_policy)
        state = stepper.init_state(tank_id, len(initial_weights), initial_weights, husbandry_revision=0, fence_epoch=0)
        grad_acc = stepper.start_accumulator(state)
        if shard_by_guild or (microbatch_size is not None and microbatch_size < len(digest.guild_summaries)):
            guild_ids = sorted(digest.guild_summaries)
            step = 1 if (microbatch_size == 1 or shard_by_guild) else max(1, microbatch_size or 1)
            for idx in range(0, len(guild_ids), step):
                stepper.accumulate_guild_subset(state, grad_acc, {k: digest.guild_summaries[k] for k in guild_ids[idx : idx + step]}, bundle)
        else:
            stepper.accumulate_digest(state, grad_acc, digest, bundle)

        next_state, _ = stepper.apply_accumulated_step(state, grad_acc, next_revision=1)
        mean_par = {gid: prof.channels["par_umol"].mean for gid, prof in sorted(merged_profiles.items())}
        return ParityScenarioResult(
            scenario_name=scenario_name,
            active_colonies=digest.total_active_colonies,
            microbatch_count=len(sub_slices),
            guild_digest=digest.canonical_digest,
            updated_weights=next_state.weights,
            mean_par_by_guild=mean_par,
            quarantined_guilds=bundle.quarantined_guilds,
            max_weight_diff_from_baseline=0.0,
            digest_matches_baseline=True,
        )

    def verify_parity(
        self,
        tank_id: str,
        cutoff_day: int,
        candidates: Iterable[ColonyCandidate],
        shuffle_seed: int = 9823,
    ) -> ParityVerificationReport:
        """Verify exact parity across single, microbatch, full, shuffled, sharded, and padded modes."""
        base_list = list(candidates)
        shuffled_list = list(base_list)
        random.Random(shuffle_seed).shuffle(shuffled_list)

        padded_list = list(base_list) + [
            ColonyCandidate("pad-sentinel-a", "sps_acropora", "quarantine_bay", 5, 9999.0, 19.0, 48.0, 99.0, 9.5, 9.5, 0.0, (9.0, 9.0, 9.0, 9.0), False, True, 5.0),
            ColonyCandidate("quar-sentinel-b", "lps_euphyllia", "quarantine_bay", 8, 8888.0, 15.0, 44.0, 88.0, 8.8, 8.8, 0.0, (8.0, 8.0, 8.0, 8.0), True, False, 4.0),
            ColonyCandidate("future-sentinel-c", "soft_octocoral", "south_basin", cutoff_day + 12, 777.0, 11.0, 39.0, 45.0, 3.0, 2.5, 0.1, (5.0, 5.0, 5.0, 5.0), False, False, 2.0),
        ]
        configs = (
            ("full_batch", base_list, None, False),
            ("single_item", base_list, 1, False),
            ("microbatch_3", base_list, 3, False),
            ("shuffled_order", shuffled_list, 2, False),
            ("multi_guild_sharded", base_list, None, True),
            ("padded_quarantined", padded_list, 3, False),
        )

        raw_results = [
            self._run_topology(tank_id, cutoff_day, rows, name, mb_size, by_guild)
            for name, rows, mb_size, by_guild in configs
        ]
        baseline = raw_results[0]
        evaluated: list[ParityScenarioResult] = []
        max_drift, all_digests_ok = 0.0, True

        for res in raw_results:
            diff = max((abs(a - b) for a, b in zip(res.updated_weights, baseline.updated_weights)), default=0.0)
            digest_ok = res.guild_digest == baseline.guild_digest
            all_digests_ok = all_digests_ok and digest_ok
            max_drift = max(max_drift, diff)
            evaluated.append(
                ParityScenarioResult(
                    scenario_name=res.scenario_name,
                    active_colonies=res.active_colonies,
                    microbatch_count=res.microbatch_count,
                    guild_digest=res.guild_digest,
                    updated_weights=res.updated_weights,
                    mean_par_by_guild=res.mean_par_by_guild,
                    quarantined_guilds=res.quarantined_guilds,
                    max_weight_diff_from_baseline=diff,
                    digest_matches_baseline=digest_ok,
                )
            )
        return ParityVerificationReport(
            tank_id=tank_id,
            baseline_scenario=baseline.scenario_name,
            baseline_digest=baseline.guild_digest,
            scenarios=tuple(evaluated),
            all_digests_exact_match=all_digests_ok,
            max_weight_drift=max_drift,
            tolerance=self._tolerance,
            passed=all_digests_ok and (max_drift <= self._tolerance),
        )

    def probe_linear_memory(self, sizes: Sequence[int] = (40, 120, 240), max_overhead_factor: float = 2.5) -> MemoryProbeReport:
        """Measure peak tracemalloc allocation across candidate scales to verify O(N) growth."""
        if len(sizes) < 2 or any(s <= 0 for s in sizes):
            raise ValueError("sizes must contain at least two positive integers")

        points: list[MemoryScalingPoint] = []
        was_tracing = tracemalloc.is_tracing()
        for n in sorted(sizes):
            gc.collect()
            if not tracemalloc.is_tracing():
                tracemalloc.start()
            else:
                tracemalloc.reset_peak()
            t0 = time.perf_counter()
            self._run_topology(f"mem-probe-{n}", 60, generate_synthetic_colonies(n, seed=100 + n), "memory_probe", 16)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            current_b, peak_b = tracemalloc.get_traced_memory()
            if not was_tracing:
                tracemalloc.stop()
            points.append(MemoryScalingPoint(n, peak_b, current_b, peak_b / float(n), elapsed_ms))

        expected_ratio = points[-1].item_count / float(points[0].item_count)
        actual_ratio = points[-1].peak_bytes / float(max(1, points[0].peak_bytes))
        overhead = actual_ratio / max(expected_ratio, 1e-9)
        return MemoryProbeReport(tuple(points), actual_ratio, expected_ratio, overhead, overhead <= max_overhead_factor)
