"""Typed data contracts for marine aquarium coral-colony candidate ingestion."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ColonyCandidate:
    """Single coral-colony telemetry candidate submitted for reef biotope planning."""

    colony_id: str
    guild_id: str
    gallery_zone: str
    acclimation_day: int
    par_umol: float
    alkalinity_dkh: float
    salinity_psu: float
    flow_cms: float
    thermal_stress: float
    allelopathy_score: float
    biotope_affinity: float
    rank_features: tuple[float, ...]
    is_quarantined: bool = False
    is_padding: bool = False
    specimen_weight: float = 1.0

    def canonical_sort_key(self) -> tuple[str, str, int, str]:
        """Deterministic key independent of upstream sensor arrival order."""
        return (self.guild_id, self.gallery_zone, self.acclimation_day, self.colony_id)


@dataclass(frozen=True)
class GallerySliceRequest:
    """Request specification for causal windowing and gallery slicing."""

    tank_id: str
    cutoff_day: int
    candidates: tuple[ColonyCandidate, ...]
    allowed_guilds: frozenset[str] = field(default_factory=frozenset)
    deduplicate_by_id: bool = True
    expected_feature_dim: int | None = None


@dataclass(frozen=True)
class SliceAuditStats:
    """Accounting breakdown of accepted vs filtered colony candidates."""

    raw_count: int
    accepted_count: int
    future_excluded_count: int
    quarantined_excluded_count: int
    padding_excluded_count: int
    invalid_excluded_count: int
    duplicate_excluded_count: int
    guild_excluded_count: int


@dataclass(frozen=True)
class IngestedBatchSlice:
    """Causally filtered, unmasked, canonically ordered coral-colony slice."""

    tank_id: str
    cutoff_day: int
    active_candidates: tuple[ColonyCandidate, ...]
    guild_counts: dict[str, int]
    audit: SliceAuditStats
    canonical_digest: str
