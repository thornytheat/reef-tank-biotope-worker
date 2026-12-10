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
        """Reduce normalized colonies with integer fixed-point sums converted once per guild.

        Quantized values all share ``self._scale`` as denominator, so per-colony accumulation can
        be done in plain integers (weight at scale 1, weighted products at scale 2) and converted
        to exact ``Fraction`` values only once per guild.  The result is bit-identical to
        ``_from_single``/``merge_guild_pair`` arithmetic while avoiding a gcd per sample.
        """
        # guild_id -> [count, weight_int, score_int, affinity_int, thermal_int, allelo_int, [feat_ints], dim]
        totals = self.accumulate_records(            (
                c.guild_id,
                c.specimen_weight,
                c.aligned_score,
                c.biotope_affinity,
                c.thermal_stress,
                c.allelopathy_score,
                c.rank_features,
            )
            for c in colonies
        )
        return self.materialize_totals(totals)

    def materialize_records(self, records: Iterable[tuple[Any, ...]]) -> dict[str, QuantizedGuildAccumulator]:
        """Reduce pre-standardized records (see ``standardized_records``) to exact accumulators."""
        return self.materialize_totals(self.accumulate_records(records))

    def accumulate_records(self, records: Iterable[tuple[Any, ...]]) -> dict[str, list[Any]]:
        """Accumulate quantized fixed-point integers per guild from normalized records.

        Each record is ``(guild_id, weight, score, affinity, thermal, allelo, features)`` as
        produced by :meth:`salinity_par_norm.SalinityParNormalizer.standardized_records`; zero or
        negative weights are ignored exactly like masked colonies.
        """
        scale = self._scale
        totals: dict[str, list[Any]] = {}
        for guild_id, weight, score, affinity, thermal, allelo, features in records:
            if weight <= 0.0:
                continue
            w_int = round(weight * scale)
            bucket = totals.get(guild_id)
            if bucket is None:
                bucket = [0, 0, 0, 0, 0, 0, [0] * len(features), len(features)]
                totals[guild_id] = bucket
            elif bucket[7] != len(features):
                raise ValueError(f"Feature dim mismatch for {guild_id}: {bucket[7]} != {len(features)}")
            bucket[0] += 1
            bucket[1] += w_int
            bucket[2] += round(score * scale) * w_int
            bucket[3] += round(affinity * scale) * w_int
            bucket[4] += round(thermal * scale) * w_int
            bucket[5] += round(allelo * scale) * w_int
            feats = bucket[6]
            for idx, value in enumerate(features):
                feats[idx] += round(value * scale) * w_int
        return totals

    def materialize_totals(self, totals: Mapping[str, list[Any]]) -> dict[str, QuantizedGuildAccumulator]:
        """Convert accumulated per-guild integer totals into exact ``Fraction`` accumulators."""
        scale = self._scale
        scale_sq = scale * scale
        accumulators: dict[str, QuantizedGuildAccumulator] = {}
        for gid in sorted(totals):
            count, w_int, score_int, affinity_int, thermal_int, allelo_int, feat_ints, dim = totals[gid]
            accumulators[gid] = QuantizedGuildAccumulator(
                guild_id=gid,
                active_count=count,
                total_weight=Fraction(w_int, scale),
                weighted_score_sum=Fraction(score_int, scale_sq),
                weighted_affinity_sum=Fraction(affinity_int, scale_sq),
                weighted_thermal_sum=Fraction(thermal_int, scale_sq),
                weighted_allelopathy_sum=Fraction(allelo_int, scale_sq),
                weighted_feature_sums=tuple(Fraction(v, scale_sq) for v in feat_ints),
                feature_dim=dim,
            )
        return accumulators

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
