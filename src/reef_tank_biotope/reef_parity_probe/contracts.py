"""Data contracts for cross-topology parity verification and tracemalloc memory baselines."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ParityScenarioResult:
    """Captured outputs of running the alignment pipeline under one batching topology."""

    scenario_name: str
    active_colonies: int
    microbatch_count: int
    guild_digest: str
    updated_weights: tuple[float, ...]
    mean_par_by_guild: dict[str, float]
    quarantined_guilds: tuple[str, ...]
    max_weight_diff_from_baseline: float
    digest_matches_baseline: bool


@dataclass(frozen=True)
class ParityVerificationReport:
    """Summary of numerical invariance checks across single/micro/full/shuffled/sharded/padded runs."""

    tank_id: str
    baseline_scenario: str
    baseline_digest: str
    scenarios: tuple[ParityScenarioResult, ...]
    all_digests_exact_match: bool
    max_weight_drift: float
    tolerance: float
    passed: bool


@dataclass(frozen=True)
class MemoryScalingPoint:
    """Single tracemalloc observation at a specific candidate count."""

    item_count: int
    peak_bytes: int
    current_bytes: int
    bytes_per_item: float
    elapsed_ms: float


@dataclass(frozen=True)
class MemoryProbeReport:
    """Linearity assessment over tracemalloc peak memory measurements."""

    points: tuple[MemoryScalingPoint, ...]
    peak_growth_ratio: float
    expected_linear_ratio: float
    linearity_overhead_factor: float
    within_linear_bound: bool
