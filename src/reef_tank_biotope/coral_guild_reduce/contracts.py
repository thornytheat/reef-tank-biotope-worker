"""Typed contracts for exact Fraction-backed coral guild aggregation and retraction."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

QUANT_SCALE: int = 1_000_000_000


@dataclass(frozen=True)
class QuantizedGuildAccumulator:
    """Exact commutative rational accumulator for a single coral ecological guild."""

    guild_id: str
    active_count: int
    total_weight: Fraction
    weighted_score_sum: Fraction
    weighted_affinity_sum: Fraction
    weighted_thermal_sum: Fraction
    weighted_allelopathy_sum: Fraction
    weighted_feature_sums: tuple[Fraction, ...]
    feature_dim: int


@dataclass(frozen=True)
class GuildCompatibilitySummary:
    """Materialized per-guild compatibility statistics from an exact accumulator."""

    guild_id: str
    active_count: int
    total_weight: float
    mean_aligned_score: float
    mean_biotope_affinity: float
    mean_thermal_stress: float
    mean_allelopathy: float
    mean_features: tuple[float, ...]
    exact_score_num: int
    exact_score_den: int


@dataclass(frozen=True)
class ShardReductionDigest:
    """Order- and partition-invariant reduction output across all active guilds."""

    tank_id: str
    total_active_colonies: int
    guild_summaries: dict[str, GuildCompatibilitySummary]
    accumulators: dict[str, QuantizedGuildAccumulator]
    canonical_digest: str


@dataclass(frozen=True)
class RetractionDelta:
    """Result of exact rational subtraction of a retracted shard."""

    retracted_guilds: tuple[str, ...]
    removed_empty_guilds: tuple[str, ...]
    retracted_colony_count: int
    post_retraction_digest: ShardReductionDigest
