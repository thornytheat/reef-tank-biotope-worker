"""Causal acclimation-day slicing, quarantine/padding isolation, and canonical ordering."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Iterable, Mapping

from reef_tank_biotope.tank_spec_ingest.contracts import (
    ColonyCandidate,
    GallerySliceRequest,
    IngestedBatchSlice,
    SliceAuditStats,
)


def candidate_from_mapping(payload: Mapping[str, Any]) -> ColonyCandidate:
    """Parse a JSON-compatible dictionary into a typed ColonyCandidate."""
    features = tuple(float(val) for val in payload.get("rank_features", (0.0, 0.0, 0.0, 0.0)))
    return ColonyCandidate(
        colony_id=str(payload["colony_id"]),
        guild_id=str(payload["guild_id"]),
        gallery_zone=str(payload.get("gallery_zone", "main_reef")),
        acclimation_day=int(payload["acclimation_day"]),
        par_umol=float(payload["par_umol"]),
        alkalinity_dkh=float(payload["alkalinity_dkh"]),
        salinity_psu=float(payload["salinity_psu"]),
        flow_cms=float(payload["flow_cms"]),
        thermal_stress=float(payload.get("thermal_stress", 0.0)),
        allelopathy_score=float(payload.get("allelopathy_score", 0.0)),
        biotope_affinity=float(payload.get("biotope_affinity", 0.5)),
        rank_features=features,
        is_quarantined=bool(payload.get("is_quarantined", False)),
        is_padding=bool(payload.get("is_padding", False)),
        specimen_weight=float(payload.get("specimen_weight", 1.0)),
    )


def candidate_to_mapping(c: ColonyCandidate) -> dict[str, Any]:
    """Serialize a ColonyCandidate back into a JSON-safe dictionary."""
    return {
        "colony_id": c.colony_id,
        "guild_id": c.guild_id,
        "gallery_zone": c.gallery_zone,
        "acclimation_day": c.acclimation_day,
        "par_umol": c.par_umol,
        "alkalinity_dkh": c.alkalinity_dkh,
        "salinity_psu": c.salinity_psu,
        "flow_cms": c.flow_cms,
        "thermal_stress": c.thermal_stress,
        "allelopathy_score": c.allelopathy_score,
        "biotope_affinity": c.biotope_affinity,
        "rank_features": list(c.rank_features),
        "is_quarantined": c.is_quarantined,
        "is_padding": c.is_padding,
        "specimen_weight": c.specimen_weight,
    }


class TankSpecIngestor:
    """Enforces causal acclimation cutoff, mask isolation, and canonical gallery ordering."""

    def __init__(self, min_acclimation_day: int = 0) -> None:
        self._min_acclimation_day = min_acclimation_day

    @staticmethod
    def _is_numerically_valid(c: ColonyCandidate, expected_feature_dim: int | None) -> bool:
        if not c.colony_id.strip() or not c.guild_id.strip() or not c.rank_features:
            return False
        if expected_feature_dim is not None and len(c.rank_features) != expected_feature_dim:
            return False
        scalars = (
            c.par_umol, c.alkalinity_dkh, c.salinity_psu, c.flow_cms,
            c.thermal_stress, c.allelopathy_score, c.biotope_affinity, c.specimen_weight,
        )
        if any(not math.isfinite(val) for val in scalars) or any(not math.isfinite(val) for val in c.rank_features):
            return False
        return c.specimen_weight > 0.0

    @staticmethod
    def compute_canonical_digest(tank_id: str, cutoff_day: int, ordered: tuple[ColonyCandidate, ...]) -> str:
        """Build a stable SHA-256 fingerprint over canonically ordered active colonies."""
        rows = [
            [
                c.colony_id, c.guild_id, c.gallery_zone, c.acclimation_day,
                repr(c.par_umol), repr(c.alkalinity_dkh), repr(c.salinity_psu), repr(c.flow_cms),
                repr(c.thermal_stress), repr(c.allelopathy_score), repr(c.biotope_affinity),
                repr(c.specimen_weight), [repr(v) for v in c.rank_features],
            ]
            for c in ordered
        ]
        encoded = json.dumps({"tank_id": tank_id, "cutoff_day": cutoff_day, "rows": rows}, separators=(",", ":"), sort_keys=True)
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    def _build_sub_slice(self, tank_id: str, cutoff_day: int, chunk: tuple[ColonyCandidate, ...]) -> IngestedBatchSlice:
        guild_counts: dict[str, int] = {}
        for item in chunk:
            guild_counts[item.guild_id] = guild_counts.get(item.guild_id, 0) + 1
        audit = SliceAuditStats(len(chunk), len(chunk), 0, 0, 0, 0, 0, 0)
        return IngestedBatchSlice(
            tank_id=tank_id,
            cutoff_day=cutoff_day,
            active_candidates=chunk,
            guild_counts=dict(sorted(guild_counts.items())),
            audit=audit,
            canonical_digest=self.compute_canonical_digest(tank_id, cutoff_day, chunk),
        )

    def ingest_slice(self, request: GallerySliceRequest) -> IngestedBatchSlice:
        """Filter candidates causally, isolate masked rows, and sort canonically."""
        future_ex = quar_ex = pad_ex = inv_ex = dup_ex = guild_ex = 0
        eligible: list[ColonyCandidate] = []
        for cand in request.candidates:
            if cand.is_padding:
                pad_ex += 1
            elif cand.is_quarantined:
                quar_ex += 1
            elif cand.acclimation_day > request.cutoff_day:
                future_ex += 1
            elif cand.acclimation_day < self._min_acclimation_day:
                inv_ex += 1
            elif request.allowed_guilds and cand.guild_id not in request.allowed_guilds:
                guild_ex += 1
            elif not self._is_numerically_valid(cand, request.expected_feature_dim):
                inv_ex += 1
            else:
                eligible.append(cand)

        eligible.sort(key=lambda item: item.canonical_sort_key())
        deduped: list[ColonyCandidate] = []
        if request.deduplicate_by_id:
            seen: set[str] = set()
            for cand in eligible:
                if cand.colony_id in seen:
                    dup_ex += 1
                    continue
                seen.add(cand.colony_id)
                deduped.append(cand)
        else:
            deduped = eligible

        guild_counts: dict[str, int] = {}
        for cand in deduped:
            guild_counts[cand.guild_id] = guild_counts.get(cand.guild_id, 0) + 1
        ordered = tuple(deduped)
        audit = SliceAuditStats(len(request.candidates), len(ordered), future_ex, quar_ex, pad_ex, inv_ex, dup_ex, guild_ex)
        return IngestedBatchSlice(
            tank_id=request.tank_id,
            cutoff_day=request.cutoff_day,
            active_candidates=ordered,
            guild_counts=dict(sorted(guild_counts.items())),
            audit=audit,
            canonical_digest=self.compute_canonical_digest(request.tank_id, request.cutoff_day, ordered),
        )

    def partition_microbatches(self, ingested: IngestedBatchSlice, microbatch_size: int) -> list[IngestedBatchSlice]:
        """Split a canonically ingested slice into deterministic microbatch sub-slices."""
        if microbatch_size <= 0:
            raise ValueError("microbatch_size must be a positive integer")
        if not ingested.active_candidates:
            return []
        return [
            self._build_sub_slice(ingested.tank_id, ingested.cutoff_day, ingested.active_candidates[i : i + microbatch_size])
            for i in range(0, len(ingested.active_candidates), microbatch_size)
        ]

    def split_by_guild(self, ingested: IngestedBatchSlice) -> dict[str, IngestedBatchSlice]:
        """Partition an ingested slice into one sub-slice per coral guild."""
        grouped: dict[str, list[ColonyCandidate]] = {}
        for item in ingested.active_candidates:
            grouped.setdefault(item.guild_id, []).append(item)
        return {gid: self._build_sub_slice(ingested.tank_id, ingested.cutoff_day, tuple(grouped[gid])) for gid in sorted(grouped)}

    def ingest_raw_mappings(
        self,
        tank_id: str,
        cutoff_day: int,
        raw_items: Iterable[Mapping[str, Any]],
        expected_feature_dim: int | None = None,
    ) -> IngestedBatchSlice:
        """Parse raw dicts and execute causal slice ingestion."""
        parsed = tuple(candidate_from_mapping(row) for row in raw_items)
        return self.ingest_slice(GallerySliceRequest(tank_id, cutoff_day, parsed, expected_feature_dim=expected_feature_dim))
