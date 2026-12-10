"""Data contracts for thermal-bleaching outlier gating and extreme-logit normalization."""

from __future__ import annotations

from dataclasses import dataclass


class StaleRevisionError(ValueError):
    """Raised when a guild bundle arrives with a superseded husbandry revision or fence."""


@dataclass(frozen=True)
class DriftGatePolicy:
    """Thresholds controlling outlier guild attenuation and quarantine."""

    soft_thermal_threshold: float = 1.6
    hard_thermal_threshold: float = 3.2
    soft_allelopathy_threshold: float = 1.4
    hard_allelopathy_threshold: float = 2.8
    mad_z_soft_threshold: float = 2.5
    mad_z_hard_threshold: float = 4.5
    min_attenuation_factor: float = 0.15
    logit_temperature: float = 1.0


@dataclass(frozen=True)
class GuildGateDecision:
    """Per-guild gating outcome before ranking gradient accumulation."""

    guild_id: str
    status: str  # "accepted" | "attenuated" | "quarantined"
    attenuation_factor: float
    raw_logit: float
    normalized_weight: float
    thermal_stress: float
    allelopathy_score: float
    reason: str


@dataclass(frozen=True)
class NormalizedWeightMap:
    """Overflow/underflow-safe normalized probability map across active guilds."""

    weights: dict[str, float]
    max_shifted_logit: float
    log_normalizer: float


@dataclass(frozen=True)
class GatedGuildBundle:
    """Audited, revision-fenced guild weight allocation for downstream ranking steps."""

    tank_id: str
    husbandry_revision: int
    fence_epoch: int
    decisions: dict[str, GuildGateDecision]
    effective_weights: dict[str, float]
    quarantined_guilds: tuple[str, ...]
    attenuated_guilds: tuple[str, ...]
    weight_map: NormalizedWeightMap
