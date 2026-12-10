"""Outlier coral-guild quarantine/attenuation gate and max-shifted logit normalization."""

from __future__ import annotations

import math
import statistics
from typing import Mapping

from reef_tank_biotope.bleach_drift_gate.contracts import (
    DriftGatePolicy,
    GatedGuildBundle,
    GuildGateDecision,
    NormalizedWeightMap,
    StaleRevisionError,
)
from reef_tank_biotope.coral_guild_reduce.contracts import (
    GuildCompatibilitySummary,
    ShardReductionDigest,
)


def stable_logit_weights(
    logits: Mapping[str, float],
    temperature: float = 1.0,
) -> NormalizedWeightMap:
    """Normalize arbitrary extreme logits via max-shift log-domain scaling without overflow."""
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise ValueError("temperature must be positive and finite")
    if not logits:
        return NormalizedWeightMap(weights={}, max_shifted_logit=0.0, log_normalizer=0.0)

    scaled: dict[str, float] = {}
    for key in sorted(logits):
        val = float(logits[key])
        if not math.isfinite(val):
            raise ValueError(f"Non-finite logit for {key!r}: {val!r}")
        scaled[key] = val / temperature

    max_val = max(scaled.values())
    shifted_exps: dict[str, float] = {}
    for key, s_val in scaled.items():
        diff = s_val - max_val
        shifted_exps[key] = 0.0 if diff < -745.0 else math.exp(diff)

    denom = math.fsum(shifted_exps.values())
    if denom <= 0.0 or not math.isfinite(denom):
        uniform = 1.0 / len(scaled)
        return NormalizedWeightMap(
            weights={k: uniform for k in scaled},
            max_shifted_logit=max_val,
            log_normalizer=max_val,
        )

    log_norm = max_val + math.log(denom)
    weights = {
        key: 0.0 if (s_val - log_norm) < -745.0 else math.exp(s_val - log_norm)
        for key, s_val in scaled.items()
    }
    total = math.fsum(weights.values())
    if total > 0.0:
        weights = {k: v / total for k, v in weights.items()}
    return NormalizedWeightMap(
        weights=weights,
        max_shifted_logit=max_val,
        log_normalizer=log_norm,
    )


class BleachDriftGate:
    """Quarantines/attenuates bleaching or allelopathy outlier guilds and fences revisions."""

    def __init__(self, policy: DriftGatePolicy | None = None) -> None:
        self._policy = policy or DriftGatePolicy()
        self._min_revision: int = 0
        self._fence_epoch: int = 0

    @property
    def min_revision(self) -> int:
        return self._min_revision

    @property
    def fence_epoch(self) -> int:
        return self._fence_epoch

    def advance_fence(self, new_min_revision: int, new_fence_epoch: int) -> None:
        """Update minimum accepted husbandry revision and epoch fence after commit or rollback."""
        if new_min_revision < 0 or new_fence_epoch < 0:
            raise ValueError("Revision and fence epoch must be non-negative")
        self._min_revision = new_min_revision
        self._fence_epoch = new_fence_epoch

    def reset_for_rollback(self, restored_revision: int, new_fence_epoch: int) -> None:
        """Install a fresh fence epoch after rollback so pre-rollback batches are rejected."""
        if new_fence_epoch <= self._fence_epoch:
            raise ValueError(
                f"Rollback fence epoch must strictly increase ({new_fence_epoch} <= {self._fence_epoch})"
            )
        self._min_revision = restored_revision
        self._fence_epoch = new_fence_epoch

    @staticmethod
    def _robust_spread(values: list[float]) -> tuple[float, float]:
        """Return (median, MAD) for robust cross-guild anomaly scaling."""
        if not values:
            return 0.0, 0.0
        med = statistics.median(values)
        deviations = [abs(v - med) for v in values]
        mad = statistics.median(deviations)
        return float(med), float(mad)

    def _compute_attenuation(
        self,
        summary: GuildCompatibilitySummary,
        thermal_med: float,
        thermal_mad: float,
        allelo_med: float,
        allelo_mad: float,
        guild_count: int,
    ) -> tuple[str, float, str]:
        """Classify a guild into accepted, attenuated, or quarantined."""
        p = self._policy
        t_val = summary.mean_thermal_stress
        a_val = summary.mean_allelopathy

        if t_val >= p.hard_thermal_threshold:
            return "quarantined", 0.0, f"thermal_stress={t_val:.3f}>={p.hard_thermal_threshold:.3f}"
        if a_val >= p.hard_allelopathy_threshold:
            return "quarantined", 0.0, f"allelopathy={a_val:.3f}>={p.hard_allelopathy_threshold:.3f}"

        robust_z = 0.0
        if guild_count >= 3:
            if thermal_mad > 1e-9:
                robust_z = max(robust_z, (t_val - thermal_med) / (1.4826 * thermal_mad))
            if allelo_mad > 1e-9:
                robust_z = max(robust_z, (a_val - allelo_med) / (1.4826 * allelo_mad))

        if robust_z >= p.mad_z_hard_threshold:
            return "quarantined", 0.0, f"robust_outlier_z={robust_z:.3f}>={p.mad_z_hard_threshold:.3f}"

        attenuation = 1.0
        reasons: list[str] = []
        if t_val > p.soft_thermal_threshold:
            span = max(p.hard_thermal_threshold - p.soft_thermal_threshold, 1e-6)
            frac = min(1.0, (t_val - p.soft_thermal_threshold) / span)
            attenuation = min(attenuation, max(p.min_attenuation_factor, 1.0 - 0.85 * frac))
            reasons.append(f"thermal_drift={t_val:.3f}")
        if a_val > p.soft_allelopathy_threshold:
            span = max(p.hard_allelopathy_threshold - p.soft_allelopathy_threshold, 1e-6)
            frac = min(1.0, (a_val - p.soft_allelopathy_threshold) / span)
            attenuation = min(attenuation, max(p.min_attenuation_factor, 1.0 - 0.85 * frac))
            reasons.append(f"allelopathy_drift={a_val:.3f}")
        if robust_z > p.mad_z_soft_threshold:
            span = max(p.mad_z_hard_threshold - p.mad_z_soft_threshold, 1e-6)
            frac = min(1.0, (robust_z - p.mad_z_soft_threshold) / span)
            attenuation = min(attenuation, max(p.min_attenuation_factor, 1.0 - 0.75 * frac))
            reasons.append(f"robust_z={robust_z:.3f}")

        if reasons:
            return "attenuated", attenuation, ";".join(reasons)
        return "accepted", 1.0, "nominal"

    def evaluate_digest(
        self,
        digest: ShardReductionDigest,
        husbandry_revision: int,
        fence_epoch: int,
        logit_overrides: Mapping[str, float] | None = None,
    ) -> GatedGuildBundle:
        """Gate guilds against bleaching/allelopathy drift and normalize priority logits."""
        if fence_epoch != self._fence_epoch:
            raise StaleRevisionError(
                f"Stale fence epoch {fence_epoch}; active fence is {self._fence_epoch}"
            )
        if husbandry_revision < self._min_revision:
            raise StaleRevisionError(
                f"Stale husbandry revision {husbandry_revision} < minimum {self._min_revision}"
            )

        summaries = digest.guild_summaries
        guild_ids = sorted(summaries.keys())
        thermal_vals = [summaries[g].mean_thermal_stress for g in guild_ids]
        allelo_vals = [summaries[g].mean_allelopathy for g in guild_ids]
        t_med, t_mad = self._robust_spread(thermal_vals)
        a_med, a_mad = self._robust_spread(allelo_vals)

        prelim: dict[str, tuple[str, float, float, str]] = {}
        active_logits: dict[str, float] = {}
        quarantined: list[str] = []
        attenuated: list[str] = []

        for gid in guild_ids:
            summary = summaries[gid]
            status, factor, reason = self._compute_attenuation(
                summary=summary,
                thermal_med=t_med,
                thermal_mad=t_mad,
                allelo_med=a_med,
                allelo_mad=a_mad,
                guild_count=len(guild_ids),
            )
            if logit_overrides is not None and gid in logit_overrides:
                raw_logit = float(logit_overrides[gid])
            else:
                raw_logit = (
                    2.0 * summary.mean_aligned_score
                    + math.log1p(max(0.0, summary.total_weight))
                    - 0.4 * summary.mean_thermal_stress
                )
            prelim[gid] = (status, factor, raw_logit, reason)
            if status == "quarantined":
                quarantined.append(gid)
            else:
                if status == "attenuated":
                    attenuated.append(gid)
                active_logits[gid] = raw_logit + math.log(max(factor, 1e-12))

        weight_map = stable_logit_weights(active_logits, temperature=self._policy.logit_temperature)

        decisions: dict[str, GuildGateDecision] = {}
        effective_weights: dict[str, float] = {}
        for gid in guild_ids:
            status, factor, raw_logit, reason = prelim[gid]
            norm_w = weight_map.weights.get(gid, 0.0) if status != "quarantined" else 0.0
            summary = summaries[gid]
            decisions[gid] = GuildGateDecision(
                guild_id=gid,
                status=status,
                attenuation_factor=factor,
                raw_logit=raw_logit,
                normalized_weight=norm_w,
                thermal_stress=summary.mean_thermal_stress,
                allelopathy_score=summary.mean_allelopathy,
                reason=reason,
            )
            if status != "quarantined" and norm_w > 0.0:
                effective_weights[gid] = norm_w

        return GatedGuildBundle(
            tank_id=digest.tank_id,
            husbandry_revision=husbandry_revision,
            fence_epoch=fence_epoch,
            decisions=decisions,
            effective_weights=effective_weights,
            quarantined_guilds=tuple(sorted(quarantined)),
            attenuated_guilds=tuple(sorted(attenuated)),
            weight_map=weight_map,
        )
