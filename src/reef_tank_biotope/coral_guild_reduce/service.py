"""Quantized Fraction reducer guaranteeing exact invariance and exact late-guild retraction."""

from __future__ import annotations

import hashlib
import json
import math
from fractions import Fraction
from typing import Iterable, Mapping

from reef_tank_biotope.coral_guild_reduce.contracts import (
    QUANT_SCALE,
    GuildCompatibilitySummary,
    QuantizedGuildAccumulator,
    RetractionDelta,
    ShardReductionDigest,
)
from reef_tank_biotope.salinity_par_norm.contracts import NormalizedColony


def quantize_rational(value: float, scale: int = QUANT_SCALE) -> Fraction:
    """Convert a finite float to a bounded-denominator rational for exact associative sums."""
    if not math.isfinite(value):
        raise ValueError(f"Cannot quantize non-finite value: {value!r}")
    return Fraction(round(value * scale), scale)


class CoralGuildReducer:
    """Exact Fraction-backed reducer invariant to ordering, sharding, and microbatch size."""

    def __init__(self, scale: int = QUANT_SCALE) -> None:
        if scale <= 0:
            raise ValueError("scale must be a positive integer")
        self._scale = scale

    def empty_accumulator(self, guild_id: str, feature_dim: int) -> QuantizedGuildAccumulator:
        z = Fraction(0)
        return QuantizedGuildAccumulator(guild_id, 0, z, z, z, z, z, tuple(z for _ in range(feature_dim)), feature_dim)

    def _from_single(self, colony: NormalizedColony) -> QuantizedGuildAccumulator:
        w = quantize_rational(colony.specimen_weight, self._scale)
        feats = tuple(quantize_rational(f, self._scale) * w for f in colony.rank_features)
        return QuantizedGuildAccumulator(
            guild_id=colony.guild_id,
            active_count=1,
            total_weight=w,
            weighted_score_sum=quantize_rational(colony.aligned_score, self._scale) * w,
            weighted_affinity_sum=quantize_rational(colony.biotope_affinity, self._scale) * w,
            weighted_thermal_sum=quantize_rational(colony.thermal_stress, self._scale) * w,
            weighted_allelopathy_sum=quantize_rational(colony.allelopathy_score, self._scale) * w,
            weighted_feature_sums=feats,
            feature_dim=len(feats),
        )

    def merge_guild_pair(self, left: QuantizedGuildAccumulator, right: QuantizedGuildAccumulator) -> QuantizedGuildAccumulator:
        """Commutatively and associatively merge two accumulators for the same guild."""
        if left.guild_id != right.guild_id:
            raise ValueError(f"Guild mismatch: {left.guild_id} != {right.guild_id}")
        if left.active_count == 0:
            return right
        if right.active_count == 0:
            return left
        if left.feature_dim != right.feature_dim:
            raise ValueError(f"Feature dim mismatch for {left.guild_id}: {left.feature_dim} != {right.feature_dim}")
        return QuantizedGuildAccumulator(
            guild_id=left.guild_id,
            active_count=left.active_count + right.active_count,
            total_weight=left.total_weight + right.total_weight,
            weighted_score_sum=left.weighted_score_sum + right.weighted_score_sum,
            weighted_affinity_sum=left.weighted_affinity_sum + right.weighted_affinity_sum,
            weighted_thermal_sum=left.weighted_thermal_sum + right.weighted_thermal_sum,
            weighted_allelopathy_sum=left.weighted_allelopathy_sum + right.weighted_allelopathy_sum,
            weighted_feature_sums=tuple(a + b for a, b in zip(left.weighted_feature_sums, right.weighted_feature_sums)),
            feature_dim=left.feature_dim,
        )

    def reduce_to_accumulators(self, colonies: Iterable[NormalizedColony]) -> dict[str, QuantizedGuildAccumulator]:
        accumulators: dict[str, QuantizedGuildAccumulator] = {}
        for colony in colonies:
            if colony.specimen_weight <= 0.0:
                continue
            item = self._from_single(colony)
            prev = accumulators.get(colony.guild_id)
            accumulators[colony.guild_id] = item if prev is None else self.merge_guild_pair(prev, item)
        return dict(sorted(accumulators.items()))

    def merge_accumulator_maps(self, *maps: Mapping[str, QuantizedGuildAccumulator]) -> dict[str, QuantizedGuildAccumulator]:
        merged: dict[str, QuantizedGuildAccumulator] = {}
        for shard_map in maps:
            for gid, acc in shard_map.items():
                if acc.active_count > 0:
                    merged[gid] = acc if gid not in merged else self.merge_guild_pair(merged[gid], acc)
        return dict(sorted(merged.items()))

    def retract_accumulator_maps(
        self,
        tank_id: str,
        base_map: Mapping[str, QuantizedGuildAccumulator],
        retracted_map: Mapping[str, QuantizedGuildAccumulator],
    ) -> RetractionDelta:
        """Perform exact rational subtraction of a late-retracted shard from a base state."""
        updated = dict(base_map)
        retracted_guilds: list[str] = []
        removed_empty: list[str] = []
        retracted_count = 0

        for gid, delta in sorted(retracted_map.items()):
            if delta.active_count == 0:
                continue
            base = updated.get(gid)
            if base is None:
                raise ValueError(f"Cannot retract unknown guild {gid!r} from state")
            if base.feature_dim != delta.feature_dim:
                raise ValueError(f"Feature dim mismatch during retraction for {gid!r}")
            new_count = base.active_count - delta.active_count
            new_weight = base.total_weight - delta.total_weight
            if new_count < 0 or new_weight < 0:
                raise ValueError(f"Retraction underflow for guild {gid!r}: count={new_count}, weight={new_weight}")
            retracted_guilds.append(gid)
            retracted_count += delta.active_count
            if new_count == 0 or new_weight == 0:
                del updated[gid]
                removed_empty.append(gid)
            else:
                updated[gid] = QuantizedGuildAccumulator(
                    guild_id=gid,
                    active_count=new_count,
                    total_weight=new_weight,
                    weighted_score_sum=base.weighted_score_sum - delta.weighted_score_sum,
                    weighted_affinity_sum=base.weighted_affinity_sum - delta.weighted_affinity_sum,
                    weighted_thermal_sum=base.weighted_thermal_sum - delta.weighted_thermal_sum,
                    weighted_allelopathy_sum=base.weighted_allelopathy_sum - delta.weighted_allelopathy_sum,
                    weighted_feature_sums=tuple(a - b for a, b in zip(base.weighted_feature_sums, delta.weighted_feature_sums)),
                    feature_dim=base.feature_dim,
                )

        digest = self.finalize_digest(tank_id=tank_id, accumulators=updated)
        return RetractionDelta(tuple(sorted(retracted_guilds)), tuple(sorted(removed_empty)), retracted_count, digest)

    def summarize_guild(self, acc: QuantizedGuildAccumulator) -> GuildCompatibilitySummary:
        if acc.active_count == 0 or acc.total_weight == 0:
            return GuildCompatibilitySummary(acc.guild_id, 0, 0.0, 0.0, 0.0, 0.0, 0.0, tuple(0.0 for _ in range(acc.feature_dim)), 0, 1)
        exact_score = acc.weighted_score_sum / acc.total_weight
        return GuildCompatibilitySummary(
            guild_id=acc.guild_id,
            active_count=acc.active_count,
            total_weight=float(acc.total_weight),
            mean_aligned_score=float(exact_score),
            mean_biotope_affinity=float(acc.weighted_affinity_sum / acc.total_weight),
            mean_thermal_stress=float(acc.weighted_thermal_sum / acc.total_weight),
            mean_allelopathy=float(acc.weighted_allelopathy_sum / acc.total_weight),
            mean_features=tuple(float(f / acc.total_weight) for f in acc.weighted_feature_sums),
            exact_score_num=exact_score.numerator,
            exact_score_den=exact_score.denominator,
        )

    @staticmethod
    def _compute_digest(tank_id: str, accumulators: Mapping[str, QuantizedGuildAccumulator]) -> str:
        payload = [
            {
                "guild_id": gid,
                "active_count": acc.active_count,
                "total_weight": [acc.total_weight.numerator, acc.total_weight.denominator],
                "score": [acc.weighted_score_sum.numerator, acc.weighted_score_sum.denominator],
                "affinity": [acc.weighted_affinity_sum.numerator, acc.weighted_affinity_sum.denominator],
                "thermal": [acc.weighted_thermal_sum.numerator, acc.weighted_thermal_sum.denominator],
                "allelopathy": [acc.weighted_allelopathy_sum.numerator, acc.weighted_allelopathy_sum.denominator],
                "features": [[f.numerator, f.denominator] for f in acc.weighted_feature_sums],
            }
            for gid, acc in sorted(accumulators.items())
            if acc.active_count > 0
        ]
        encoded = json.dumps({"tank_id": tank_id, "guilds": payload}, separators=(",", ":"), sort_keys=True)
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    def finalize_digest(self, tank_id: str, accumulators: Mapping[str, QuantizedGuildAccumulator]) -> ShardReductionDigest:
        active_map = {gid: acc for gid, acc in sorted(accumulators.items()) if acc.active_count > 0}
        summaries = {gid: self.summarize_guild(acc) for gid, acc in active_map.items()}
        total = sum(acc.active_count for acc in active_map.values())
        return ShardReductionDigest(tank_id, total, summaries, active_map, self._compute_digest(tank_id, active_map))

    def reduce_colonies(self, tank_id: str, colonies: Iterable[NormalizedColony]) -> ShardReductionDigest:
        return self.finalize_digest(tank_id, self.reduce_to_accumulators(colonies))
