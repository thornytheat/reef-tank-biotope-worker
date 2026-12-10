"""Shift-invariant centered-moment standardization and overflow-safe thermal confidence."""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Any, Iterable, Mapping

from reef_tank_biotope.salinity_par_norm.contracts import (
    HABITAT_CHANNELS,
    ChannelMoment,
    GuildHabitatProfile,
    NormalizationReport,
    NormalizedColony,
)
from reef_tank_biotope.tank_spec_ingest.contracts import ColonyCandidate, IngestedBatchSlice


def stable_thermal_confidence(thermal_stress: float, scale: float = 1.0, center: float = 1.5) -> float:
    """Convert raw thermal stress into bounded confidence in (0, 1) without overflow."""
    if not math.isfinite(thermal_stress):
        return 0.0
    if scale <= 0.0:
        raise ValueError("scale must be positive")
    logit = -(thermal_stress - center) * scale
    if logit >= 0.0:
        if logit > 700.0:
            return 1.0
        return 1.0 / (1.0 + math.exp(-logit))
    if logit < -700.0:
        return 0.0
    exp_val = math.exp(logit)
    return exp_val / (1.0 + exp_val)


class SalinityParNormalizer:
    """Computes cancellation-safe mergeable moments across PAR, alkalinity, salinity, and flow."""

    def __init__(
        self,
        variance_floor: float = 1e-12,
        thermal_scale: float = 1.0,
        thermal_center: float = 1.5,
        z_clip: float = 6.0,
    ) -> None:
        if variance_floor < 0.0:
            raise ValueError("variance_floor must be non-negative")
        if z_clip <= 0.0:
            raise ValueError("z_clip must be positive")
        self._variance_floor = variance_floor
        self._thermal_scale = thermal_scale
        self._thermal_center = thermal_center
        self._z_clip = z_clip

    def empty_channel_moment(self, channel_name: str) -> ChannelMoment:
        """Create an empty identity moment accumulator for a habitat channel."""
        return ChannelMoment(
            channel_name=channel_name,
            count=0,
            anchor=Fraction(0),
            shifted_sum=Fraction(0),
            m2=Fraction(0),
            variance_floor=self._variance_floor,
        )

    def compute_channel_moment(self, channel_name: str, values: Iterable[float]) -> ChannelMoment:
        """Compute exact shifted centered moments resistant to large baseline offsets.

        All float operands share a power-of-two denominator, so shifted coordinates are summed as
        exact integers in one common fixed-point scale and only converted to ``Fraction`` at the
        end.  The result is bit-identical to per-value rational arithmetic while avoiding a
        ``Fraction`` object (and gcd normalization) per sample.
        """
        float_vals = [float(v) for v in values]
        count = len(float_vals)
        if count == 0:
            return self.empty_channel_moment(channel_name)

        # Float ordering is exact rational ordering, so the smallest float is the smallest value.
        anchor_num, anchor_den = min(float_vals).as_integer_ratio()
        ratios = [v.as_integer_ratio() for v in float_vals]
        scale_bits = max(
            max(d.bit_length() - 1 for _n, d in ratios),
            anchor_den.bit_length() - 1,
        )
        anchor_scaled = anchor_num << (scale_bits - (anchor_den.bit_length() - 1))
        shifted_sum_int = 0
        shifted_sq_sum_int = 0
        for num, den in ratios:
            shifted = (num << (scale_bits - (den.bit_length() - 1))) - anchor_scaled
            shifted_sum_int += shifted
            shifted_sq_sum_int += shifted * shifted
        scale = 1 << scale_bits
        shifted_sum = Fraction(shifted_sum_int, scale)
        shifted_sq_sum = Fraction(shifted_sq_sum_int, scale * scale)
        m2 = shifted_sq_sum - (shifted_sum * shifted_sum) / count
        return ChannelMoment(
            channel_name=channel_name,
            count=count,
            anchor=Fraction(anchor_num, anchor_den),
            shifted_sum=shifted_sum,
            m2=m2,
            variance_floor=self._variance_floor,
        )

    def merge_channel_moments(self, left: ChannelMoment, right: ChannelMoment) -> ChannelMoment:
        """Combine two disjoint shard moments with exact parallel variance reconciliation."""
        if left.channel_name != right.channel_name:
            raise ValueError(f"Channel mismatch: {left.channel_name} != {right.channel_name}")
        if left.count == 0:
            return right
        if right.count == 0:
            return left

        total_count = left.count + right.count
        new_anchor = left.anchor if left.anchor <= right.anchor else right.anchor
        left_reanchored_sum = left.shifted_sum + (left.anchor - new_anchor) * left.count
        right_reanchored_sum = right.shifted_sum + (right.anchor - new_anchor) * right.count
        total_shifted_sum = left_reanchored_sum + right_reanchored_sum

        mean_delta = right.mean_exact - left.mean_exact
        cross_term = (mean_delta * mean_delta) * Fraction(left.count * right.count, total_count)
        total_m2 = left.m2 + right.m2 + cross_term
        return ChannelMoment(
            channel_name=left.channel_name,
            count=total_count,
            anchor=new_anchor,
            shifted_sum=total_shifted_sum,
            m2=total_m2,
            variance_floor=min(left.variance_floor, right.variance_floor),
        )

    def build_profile(self, guild_id: str, candidates: Iterable[ColonyCandidate]) -> GuildHabitatProfile:
        """Aggregate habitat channel moments for a sequence of active colonies."""
        rows = tuple(candidates)
        channels: dict[str, ChannelMoment] = {}
        for channel in HABITAT_CHANNELS:
            vals = [float(getattr(item, channel)) for item in rows]
            channels[channel] = self.compute_channel_moment(channel, vals)
        return GuildHabitatProfile(
            guild_id=guild_id,
            sample_count=len(rows),
            channels=channels,
        )

    def merge_profiles(self, left: GuildHabitatProfile, right: GuildHabitatProfile) -> GuildHabitatProfile:
        """Merge two partial habitat profiles for the same guild or global scope."""
        if left.guild_id != right.guild_id:
            raise ValueError(f"Profile guild mismatch: {left.guild_id} != {right.guild_id}")
        merged_channels = {
            ch: self.merge_channel_moments(left.channels[ch], right.channels[ch])
            for ch in HABITAT_CHANNELS
        }
        return GuildHabitatProfile(
            guild_id=left.guild_id,
            sample_count=left.sample_count + right.sample_count,
            channels=merged_channels,
        )

    def standardize_value(self, value: float, moment: ChannelMoment) -> float:
        """Compute guarded z-score returning 0.0 on empty or zero-variance buckets."""
        if moment.is_degenerate:
            return 0.0
        center, std, _variance = moment._float_center_scale
        if std <= 0.0 or not math.isfinite(std):
            return 0.0
        z_val = (value - center) / std
        if z_val > self._z_clip:
            return self._z_clip
        if z_val < -self._z_clip:
            return -self._z_clip
        return z_val

    @staticmethod
    def _standardize_cached(value: float, moment: ChannelMoment, clip: float) -> float:
        """Hot-path z-score using the moment's cached center/variance/scale."""
        if moment.count == 0:
            return 0.0
        center, std, variance = moment._float_center_scale
        if variance <= moment.variance_floor or std <= 0.0 or not math.isfinite(std):
            return 0.0
        z_val = (value - center) / std
        if z_val > clip:
            return clip
        if z_val < -clip:
            return -clip
        return z_val

    def standardized_records(
        self,
        candidates: Iterable[ColonyCandidate],
        reference_profiles: Mapping[str, GuildHabitatProfile],
        global_reference: GuildHabitatProfile,
    ) -> Iterable[tuple[Any, ...]]:
        """Yield fixed-point reduction records without materializing ``NormalizedColony``.

        Records use the exact same standardization expressions as :meth:`normalize_candidates`
        (``(guild_id, specimen_weight, aligned_score, biotope_affinity, thermal_stress,
        allelopathy_score, rank_features)``), so downstream fixed-point reduction is identical.
        """
        clip = self._z_clip
        thermal_scale = self._thermal_scale
        thermal_center = self._thermal_center
        for row in candidates:
            profile = reference_profiles.get(row.guild_id, global_reference)
            z_par = self._standardize_cached(row.par_umol, profile.channels["par_umol"], clip)
            z_alk = self._standardize_cached(row.alkalinity_dkh, profile.channels["alkalinity_dkh"], clip)
            z_sal = self._standardize_cached(row.salinity_psu, profile.channels["salinity_psu"], clip)
            z_flow = self._standardize_cached(row.flow_cms, profile.channels["flow_cms"], clip)
            thermal_conf = stable_thermal_confidence(
                row.thermal_stress,
                scale=thermal_scale,
                center=thermal_center,
            )
            # Deviation penalty rewards habitat telemetry aligned with guild equilibrium.
            habitat_penalty = 0.04 * (abs(z_par) + abs(z_alk) + abs(z_sal) + abs(z_flow))
            aligned_score = max(0.0, (row.biotope_affinity * thermal_conf) - habitat_penalty)
            yield (
                row.guild_id,
                row.specimen_weight,
                aligned_score,
                row.biotope_affinity,
                row.thermal_stress,
                row.allelopathy_score,
                row.rank_features,
            )

    def normalize_candidates(
        self,
        tank_id: str,
        candidates: Iterable[ColonyCandidate],
        reference_profiles: Mapping[str, GuildHabitatProfile] | None = None,
        global_reference: GuildHabitatProfile | None = None,
    ) -> NormalizationReport:
        """Standardize colonies using per-guild profiles with guarded fallback to global profile."""
        rows = tuple(candidates)
        grouped: dict[str, list[ColonyCandidate]] = {}
        for row in rows:
            grouped.setdefault(row.guild_id, []).append(row)

        if reference_profiles is not None:
            guild_profiles = dict(sorted(reference_profiles.items()))
        else:
            guild_profiles = {
                gid: self.build_profile(gid, grouped[gid]) for gid in sorted(grouped)
            }

        global_profile = (
            global_reference
            if global_reference is not None
            else self.build_profile("__global__", rows)
        )

        degenerate: list[str] = []
        for gid, prof in guild_profiles.items():
            for ch_name, moment in prof.channels.items():
                if moment.is_degenerate:
                    degenerate.append(f"{gid}:{ch_name}")

        normalized: list[NormalizedColony] = []
        clip = self._z_clip
        thermal_scale = self._thermal_scale
        thermal_center = self._thermal_center
        for row in rows:
            profile = guild_profiles.get(row.guild_id, global_profile)
            z_par = self._standardize_cached(row.par_umol, profile.channels["par_umol"], clip)
            z_alk = self._standardize_cached(row.alkalinity_dkh, profile.channels["alkalinity_dkh"], clip)
            z_sal = self._standardize_cached(row.salinity_psu, profile.channels["salinity_psu"], clip)
            z_flow = self._standardize_cached(row.flow_cms, profile.channels["flow_cms"], clip)
            thermal_conf = stable_thermal_confidence(
                row.thermal_stress,
                scale=thermal_scale,
                center=thermal_center,
            )
            # Deviation penalty rewards habitat telemetry aligned with guild equilibrium.
            habitat_penalty = 0.04 * (abs(z_par) + abs(z_alk) + abs(z_sal) + abs(z_flow))
            aligned_score = max(0.0, (row.biotope_affinity * thermal_conf) - habitat_penalty)
            normalized.append(
                NormalizedColony(
                    colony_id=row.colony_id,
                    guild_id=row.guild_id,
                    gallery_zone=row.gallery_zone,
                    acclimation_day=row.acclimation_day,
                    z_par=z_par,
                    z_alkalinity=z_alk,
                    z_salinity=z_sal,
                    z_flow=z_flow,
                    thermal_stress=row.thermal_stress,
                    thermal_confidence=thermal_conf,
                    allelopathy_score=row.allelopathy_score,
                    biotope_affinity=row.biotope_affinity,
                    aligned_score=aligned_score,
                    rank_features=row.rank_features,
                    specimen_weight=row.specimen_weight,
                )
            )

        return NormalizationReport(
            tank_id=tank_id,
            guild_profiles=guild_profiles,
            global_profile=global_profile,
            normalized_colonies=tuple(normalized),
            degenerate_channels=tuple(sorted(degenerate)),
        )

    def normalize_slice(
        self,
        ingested: IngestedBatchSlice,
        reference_profiles: Mapping[str, GuildHabitatProfile] | None = None,
        global_reference: GuildHabitatProfile | None = None,
    ) -> NormalizationReport:
        """Standardize an already ingested causal slice."""
        return self.normalize_candidates(
            tank_id=ingested.tank_id,
            candidates=ingested.active_candidates,
            reference_profiles=reference_profiles,
            global_reference=global_reference,
        )
