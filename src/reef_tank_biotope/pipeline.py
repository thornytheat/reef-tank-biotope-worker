"""End-to-end stateful reef biotope alignment pipeline coordinating all domain modules."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping, Sequence

from reef_tank_biotope.aquarium_wal_store import AquariumWalStore, OptimisticConflictError, RevisionSnapshot
from reef_tank_biotope.biotope_rank_step import (
    BiotopeRankStepper,
    RankerPolicy,
    RankGradientAccumulator,
    RankModelState,
    RevisionFenceError,
)
from reef_tank_biotope.bleach_drift_gate import BleachDriftGate, DriftGatePolicy, StaleRevisionError
from reef_tank_biotope.coral_guild_reduce import CoralGuildReducer, QuantizedGuildAccumulator
from reef_tank_biotope.reef_parity_probe import ReefParityProbe, generate_synthetic_colonies
from reef_tank_biotope.salinity_par_norm import GuildHabitatProfile, SalinityParNormalizer
from reef_tank_biotope.tank_spec_ingest import (
    ColonyCandidate,
    GallerySliceRequest,
    TankSpecIngestor,
    candidate_from_mapping,
    candidate_to_mapping,
)


class ReefBiotopePipeline:
    """Stateful coordinator combining ingestion, normalization, exact reduction, gating, ranking, and WAL."""

    def __init__(
        self,
        db_path: str = ":memory:",
        feature_dim: int = 4,
        drift_policy: DriftGatePolicy | None = None,
        ranker_policy: RankerPolicy | None = None,
    ) -> None:
        self._feature_dim = feature_dim
        self._store = AquariumWalStore(db_path=db_path)
        self._ingestor = TankSpecIngestor()
        self._normalizer = SalinityParNormalizer()
        self._reducer = CoralGuildReducer()
        self._drift_policy = drift_policy or DriftGatePolicy()
        self._stepper = BiotopeRankStepper(policy=ranker_policy or RankerPolicy())
        self._gates: dict[str, BleachDriftGate] = {}
        self._states: dict[str, RankModelState] = {}
        self._guild_accs: dict[str, dict[str, QuantizedGuildAccumulator]] = {}
        self._inflight_grad_accs: dict[str, RankGradientAccumulator] = {}

    @property
    def store(self) -> AquariumWalStore:
        return self._store

    def close(self) -> None:
        self._store.close()

    def _sync_tank_runtime(self, tank_id: str) -> RevisionSnapshot:
        snap = self._store.ensure_tank_initialized(tank_id, tuple(0.25 for _ in range(self._feature_dim)))
        if tank_id not in self._gates:
            gate = BleachDriftGate(policy=self._drift_policy)
            gate.advance_fence(snap.revision_id, snap.fence_epoch)
            self._gates[tank_id] = gate
        if tank_id not in self._states:
            self._states[tank_id] = RankModelState(
                tank_id=tank_id,
                husbandry_revision=snap.revision_id,
                fence_epoch=snap.fence_epoch,
                step_index=snap.step_index,
                weights=snap.weights,
            )
        self._guild_accs.setdefault(tank_id, {})
        return snap

    def _reduce_candidates(
        self,
        tank_id: str,
        cutoff_day: int,
        candidates: Sequence[ColonyCandidate],
        microbatch_size: int = 4,
    ) -> tuple[dict[str, QuantizedGuildAccumulator], int, list[dict[str, Any]]]:
        ingested = self._ingestor.ingest_slice(
            GallerySliceRequest(
                tank_id=tank_id,
                cutoff_day=cutoff_day,
                candidates=tuple(candidates),
                expected_feature_dim=self._feature_dim,
            )
        )
        sub_slices = self._ingestor.partition_microbatches(ingested, microbatch_size) if ingested.active_candidates else []

        merged_profiles: dict[str, GuildHabitatProfile] = {}
        merged_global: GuildHabitatProfile | None = None
        for sub in sub_slices:
            sub_g = self._normalizer.build_profile("__global__", sub.active_candidates)
            merged_global = sub_g if merged_global is None else self._normalizer.merge_profiles(merged_global, sub_g)
            grouped: dict[str, list[ColonyCandidate]] = {}
            for row in sub.active_candidates:
                grouped.setdefault(row.guild_id, []).append(row)
            for gid, rows in grouped.items():
                part = self._normalizer.build_profile(gid, rows)
                merged_profiles[gid] = part if gid not in merged_profiles else self._normalizer.merge_profiles(merged_profiles[gid], part)

        shard_maps = [
            self._reducer.reduce_to_accumulators(
                self._normalizer.normalize_slice(sub, reference_profiles=merged_profiles, global_reference=merged_global).normalized_colonies
            )
            for sub in sub_slices
        ]
        accs = self._reducer.merge_accumulator_maps(*shard_maps)
        return accs, len(sub_slices), [candidate_to_mapping(c) for c in ingested.active_candidates]

    @staticmethod
    def _compute_payload_digest(tank_id: str, cutoff_day: int, rows: Sequence[Mapping[str, Any]]) -> str:
        encoded = json.dumps({"tank_id": tank_id, "cutoff_day": cutoff_day, "candidates": list(rows)}, separators=(",", ":"), sort_keys=True)
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    def commit_batch(
        self,
        tank_id: str,
        idempotency_key: str,
        expected_revision: int,
        cutoff_day: int,
        raw_candidates: Sequence[Mapping[str, Any] | ColonyCandidate],
        microbatch_size: int = 4,
    ) -> dict[str, Any]:
        """Commit one sharded microbatch cycle atomically with exact alignment and WAL fencing."""
        snap = self._sync_tank_runtime(tank_id)
        candidates = [c if isinstance(c, ColonyCandidate) else candidate_from_mapping(c) for c in raw_candidates]
        batch_accs, mb_count, serialized = self._reduce_candidates(tank_id, cutoff_day, candidates, microbatch_size)
        payload_digest = self._compute_payload_digest(tank_id, cutoff_day, serialized)

        merged_accs = self._reducer.merge_accumulator_maps(self._guild_accs[tank_id], batch_accs)
        digest = self._reducer.finalize_digest(tank_id=tank_id, accumulators=merged_accs)

        gate, state = self._gates[tank_id], self._states[tank_id]
        bundle = gate.evaluate_digest(digest, husbandry_revision=state.husbandry_revision, fence_epoch=state.fence_epoch)

        grad_acc = self._stepper.start_accumulator(state)
        self._inflight_grad_accs[tank_id] = grad_acc
        for gid in sorted(digest.guild_summaries):
            self._stepper.accumulate_guild_subset(state, grad_acc, {gid: digest.guild_summaries[gid]}, bundle)
        next_state, step_receipt = self._stepper.apply_accumulated_step(state, grad_acc, next_revision=snap.revision_id + 1)

        commit_record, new_snap = self._store.commit_revision(
            tank_id=tank_id,
            idempotency_key=idempotency_key,
            expected_revision=expected_revision,
            expected_fence_epoch=snap.fence_epoch,
            payload_digest=payload_digest,
            guild_ids=sorted(batch_accs.keys()),
            shard_payload=serialized,
            new_state=next_state,
            guild_digest=digest.canonical_digest,
            gated_bundle=bundle,
        )
        if not commit_record.deduplicated:
            self._guild_accs[tank_id] = merged_accs
            self._states[tank_id] = RankModelState(
                tank_id=tank_id,
                husbandry_revision=new_snap.revision_id,
                fence_epoch=new_snap.fence_epoch,
                step_index=new_snap.step_index,
                weights=new_snap.weights,
                last_grad_norm=step_receipt.clipped_grad_norm,
                last_effective_lr=step_receipt.effective_lr,
            )
            gate.advance_fence(new_snap.revision_id, new_snap.fence_epoch)

        return {
            "tank_id": tank_id,
            "idempotency_key": commit_record.idempotency_key,
            "deduplicated": commit_record.deduplicated,
            "revision_id": new_snap.revision_id,
            "fence_epoch": new_snap.fence_epoch,
            "step_index": new_snap.step_index,
            "microbatches_processed": mb_count,
            "active_colonies": digest.total_active_colonies,
            "guild_digest": new_snap.guild_digest,
            "weights": list(new_snap.weights),
            "quarantined_guilds": list(bundle.quarantined_guilds),
            "attenuated_guilds": list(bundle.attenuated_guilds),
            "effective_weights": dict(bundle.effective_weights),
        }

    def list_revisions(self, tank_id: str) -> dict[str, Any]:
        snap = self._sync_tank_runtime(tank_id)
        return {
            "tank_id": tank_id,
            "active_revision": snap.revision_id,
            "fence_epoch": snap.fence_epoch,
            "active_weights": list(snap.weights),
            "revisions": [
                {
                    "revision_id": r.revision_id,
                    "parent_revision": r.parent_revision,
                    "fence_epoch": r.fence_epoch,
                    "step_index": r.step_index,
                    "weights": list(r.weights),
                    "guild_digest": r.guild_digest,
                    "is_active": r.is_active,
                }
                for r in self._store.list_revisions(tank_id)
            ],
            "holds": [
                {
                    "hold_id": h.hold_id,
                    "revision_id": h.revision_id,
                    "guild_id": h.guild_id,
                    "reason": h.reason,
                    "severity": h.severity,
                    "active": h.active,
                }
                for h in self._store.list_holds(tank_id)
            ],
        }

    def rollback(self, tank_id: str, target_revision: int, reason: str = "operator_rollback") -> dict[str, Any]:
        """Roll back to target_revision and fence all downstream accumulators across modules."""
        self._sync_tank_runtime(tank_id)
        receipt = self._store.rollback_to_revision(tank_id=tank_id, target_revision=target_revision, reason=reason)
        self._gates[tank_id].reset_for_rollback(receipt.restored_revision, receipt.new_fence_epoch)

        ckpt = RankModelState(
            tank_id=tank_id,
            husbandry_revision=receipt.restored_snapshot.revision_id,
            fence_epoch=receipt.previous_fence_epoch,
            step_index=receipt.restored_snapshot.step_index,
            weights=receipt.restored_snapshot.weights,
        )
        self._states[tank_id] = self._stepper.restore_state_with_new_fence(ckpt, receipt.new_fence_epoch)
        self._inflight_grad_accs.pop(tank_id, None)

        rebuilt: dict[str, QuantizedGuildAccumulator] = {}
        for _key, raw_rows in self._store.list_active_commit_payloads(tank_id):
            part_accs, _, _ = self._reduce_candidates(tank_id, 10_000, [candidate_from_mapping(r) for r in raw_rows])
            rebuilt = self._reducer.merge_accumulator_maps(rebuilt, part_accs)
        self._guild_accs[tank_id] = rebuilt

        return {
            "tank_id": tank_id,
            "from_revision": receipt.from_revision,
            "restored_revision": receipt.restored_revision,
            "previous_fence_epoch": receipt.previous_fence_epoch,
            "new_fence_epoch": receipt.new_fence_epoch,
            "invalidated_revisions": list(receipt.invalidated_revisions),
            "invalidated_commits": list(receipt.invalidated_commits),
            "restored_weights": list(receipt.restored_snapshot.weights),
            "reason": receipt.reason,
        }

    def retract_batch(self, tank_id: str, idempotency_key: str, reason: str = "late_guild_retraction") -> dict[str, Any]:
        """Retract a committed shard using exact Fraction subtraction and update active digest."""
        self._sync_tank_runtime(tank_id)
        receipt = self._store.retract_commit(tank_id=tank_id, idempotency_key=idempotency_key, reason=reason)
        retracted_accs, _, _ = self._reduce_candidates(tank_id, 10_000, [candidate_from_mapping(r) for r in receipt.retracted_payload])
        delta = self._reducer.retract_accumulator_maps(tank_id, self._guild_accs[tank_id], retracted_accs)
        self._guild_accs[tank_id] = dict(delta.post_retraction_digest.accumulators)
        return {
            "tank_id": tank_id,
            "idempotency_key": idempotency_key,
            "retracted_revision_id": receipt.retracted_revision_id,
            "retracted_guilds": list(delta.retracted_guilds),
            "removed_empty_guilds": list(delta.removed_empty_guilds),
            "retracted_colony_count": delta.retracted_colony_count,
            "remaining_colonies": delta.post_retraction_digest.total_active_colonies,
            "post_retraction_digest": delta.post_retraction_digest.canonical_digest,
            "reason": reason,
        }

    def run_fault_replay(self, candidates: Sequence[ColonyCandidate] | None = None, cutoff_day: int = 60) -> dict[str, Any]:
        """Execute multi-mode parity plus stale-version, rollback-fence, and retraction fault replays."""
        dataset = (
            tuple(candidates)
            if candidates is not None
            else generate_synthetic_colonies(count=24, seed=9823, cutoff_day=cutoff_day, include_bleach_outlier=True)
        )
        parity = ReefParityProbe().verify_parity("fault-replay-parity", cutoff_day, dataset)
        sim = ReefBiotopePipeline(db_path=":memory:", feature_dim=self._feature_dim)
        try:
            half = max(1, len(dataset) // 2)
            first_half, second_half = dataset[:half], dataset[half:]
            c1 = sim.commit_batch("replay-tank", "k-1", 0, cutoff_day, first_half, microbatch_size=3)
            c2 = sim.commit_batch("replay-tank", "k-2", c1["revision_id"], cutoff_day, second_half, microbatch_size=3)
            c2_dup = sim.commit_batch("replay-tank", "k-2", c1["revision_id"], cutoff_day, second_half, microbatch_size=3)

            optimistic_rejected = False
            try:
                sim.commit_batch("replay-tank", "k-stale-rev", 0, cutoff_day, second_half)
            except OptimisticConflictError:
                optimistic_rejected = True

            stale_acc = sim._stepper.start_accumulator(sim._states["replay-tank"])
            rb = sim.rollback("replay-tank", target_revision=c1["revision_id"], reason="bleach_surge_replay")

            gate_rejected_stale = False
            try:
                dig = sim._reducer.finalize_digest("replay-tank", sim._guild_accs["replay-tank"])
                sim._gates["replay-tank"].evaluate_digest(dig, c1["revision_id"], rb["previous_fence_epoch"])
            except StaleRevisionError:
                gate_rejected_stale = True

            ranker_rejected_stale = False
            try:
                sim._stepper.apply_accumulated_step(sim._states["replay-tank"], stale_acc)
            except RevisionFenceError:
                ranker_rejected_stale = True

            ret_a = sim.commit_batch("retract-tank", "rk-1", 0, cutoff_day, first_half, microbatch_size=2)
            sim.commit_batch("retract-tank", "rk-2", ret_a["revision_id"], cutoff_day, second_half, microbatch_size=2)
            retraction = sim.retract_batch("retract-tank", "rk-2", reason="late_quarantine_alert")
            exact_retraction_match = retraction["post_retraction_digest"] == ret_a["guild_digest"]

            checks = {
                "idempotent_dedupe_ok": bool(c2_dup["deduplicated"] and c2_dup["revision_id"] == c2["revision_id"]),
                "optimistic_conflict_rejected": optimistic_rejected,
                "rollback_fence_incremented": rb["new_fence_epoch"] > rb["previous_fence_epoch"],
                "drift_gate_rejected_stale_epoch": gate_rejected_stale,
                "rank_stepper_rejected_stale_accumulator": ranker_rejected_stale,
                "exact_late_retraction_matches_clean_state": exact_retraction_match,
            }
            return {
                "parity": {
                    "passed": parity.passed,
                    "all_digests_exact_match": parity.all_digests_exact_match,
                    "max_weight_drift": parity.max_weight_drift,
                    "baseline_digest": parity.baseline_digest,
                    "scenarios": [
                        {
                            "name": s.scenario_name,
                            "active_colonies": s.active_colonies,
                            "microbatch_count": s.microbatch_count,
                            "digest_match": s.digest_matches_baseline,
                            "max_weight_diff": s.max_weight_diff_from_baseline,
                            "quarantined_guilds": list(s.quarantined_guilds),
                        }
                        for s in parity.scenarios
                    ],
                },
                "fault_checks": checks,
                "all_checks_passed": bool(parity.passed and all(checks.values())),
            }
        finally:
            sim.close()
