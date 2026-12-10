"""Data contracts for marine aquarium water-chemistry & PAR moment normalization."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

HABITAT_CHANNELS: tuple[str, ...] = (
    "par_umol",
    "alkalinity_dkh",
    "salinity_psu",
    "flow_cms",
)


@dataclass(frozen=True)
class ChannelMoment:
    """Exact shifted centered-moment accumulator for one physical habitat channel."""

    channel_name: str
    count: int
    anchor: Fraction
    shifted_sum: Fraction
    m2: Fraction
    variance_floor: float = 1e-12

    @property
    def mean_exact(self) -> Fraction:
        """Exact rational mean without baseline cancellation."""
        if self.count == 0:
            return Fraction(0)
        return self.anchor + (self.shifted_sum / self.count)

    @property
    def mean(self) -> float:
        """Floating-point mean for downstream telemetry inspection."""
        return float(self.mean_exact)

    @property
    def variance_exact(self) -> Fraction:
        """Exact population variance."""
        if self.count == 0:
            return Fraction(0)
        return self.m2 / self.count

    @property
    def variance(self) -> float:
        """Floating-point population variance."""
        return float(self.variance_exact)

    @property
    def is_degenerate(self) -> bool:
        """True when bucket is empty or variance collapses below floor."""
        return self.count == 0 or self.variance <= self.variance_floor


@dataclass(frozen=True)
class GuildHabitatProfile:
    """Per-guild channel moment summary across all four habitat telemetry axes."""

    guild_id: str
    sample_count: int
    channels: dict[str, ChannelMoment]


@dataclass(frozen=True)
class NormalizedColony:
    """Standardized coral-colony record ready for exact guild reduction."""

    colony_id: str
    guild_id: str
    gallery_zone: str
    acclimation_day: int
    z_par: float
    z_alkalinity: float
    z_salinity: float
    z_flow: float
    thermal_stress: float
    thermal_confidence: float
    allelopathy_score: float
    biotope_affinity: float
    aligned_score: float
    rank_features: tuple[float, ...]
    specimen_weight: float


@dataclass(frozen=True)
class NormalizationReport:
    """Complete standardization result including channel profiles and normalized colonies."""

    tank_id: str
    guild_profiles: dict[str, GuildHabitatProfile]
    global_profile: GuildHabitatProfile
    normalized_colonies: tuple[NormalizedColony, ...]
    degenerate_channels: tuple[str, ...]
