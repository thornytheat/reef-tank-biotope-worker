"""End-to-end stateful reef biotope alignment pipeline coordinating all domain modules."""

from __future__ import annotations

import hashlib
import heapq
import json
import math
import threading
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
from reef_tank_biotope.salinity_par_norm import HABITAT_CHANNELS, GuildHabitatProfile, SalinityParNormalizer
from reef_tank_biotope.tank_spec_ingest import (
    ColonyCandidate,
    GallerySliceRequest,
    TankSpecIngestor,
    candidate_from_mapping,
    candidate_to_mapping,
)


class ReefBiotopePipeline:
    """Stateful coordinator combining ingestion, normalization, exact reduction, gating, ranking, and WAL.

    Every applied commit re-derives the canonical active colony set from the union of the
    currently committed shards and recomputes normalization, exact reduction, gating and a
    single ranker step from the tank's base weights.  Consequently the committed digest and
    weights are a pure function of the *set* of active colonies: single-item, microbatch,
    full-batch, shuffled, guild-sharded, split-across-commits and post-rollback histories all
    converge to the same result.  Cycles that contribute no new colony (e.g. batches fully
    rejected by quarantine/padding masks, or repeated payloads) are recorded as ``noop`` and
    never advance the revision, fence epoch, weights or digest.
    """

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
        self._active_candidates: dict[str, tuple[ColonyCandidate, ...]] = {}
        self._guild_profiles: dict[str, dict[str, GuildHabitatProfile]] = {}
        self._guild_records: dict[str, dict[str, tuple[Any, ...]]] = {}
        self._guild_totals: dict[str, dict[str, list[Any]]] = {}
        self._base_weights: dict[str, tuple[float, ...]] = {}
        self._active_signatures: dict[str, tuple[int, int]] = {}
        # The HTTP server is threaded: serialize the read-modify-write of a cycle so the
        # in-memory runtime and the WAL atomic commit stay in lock-step.
        self._commit_lock = threading.RLock()

    @property
    def store(self) -> AquariumWalStore:
        return self._store

    def close(self) -> None:
        self._store.close()

    # ------------------------------------------------------------------ runtime sync

    def _sync_tank_runtime(self, tank_id: str) -> RevisionSnapshot:
        snap = self._store.ensure_tank_initialized(tank_id, tuple(0.25 for _ in range(self._feature_dim)))
        if tank_id not in self._gates:
            gate = BleachDriftGate(policy=self._drift_policy)
            gate.advance_fence(snap.revision_id, snap.fence_epoch)
            self._gates[tank_id] = gate
        if tank_id not in self._base_weights:
            revisions = self._store.list_revisions(tank_id)
            self._base_weights[tank_id] = revisions[0].weights if revisions else snap.weights

        known = self._states.get(tank_id)
        if known is None:
            self._states[tank_id] = RankModelState(
                tank_id=tank_id,
                husbandry_revision=snap.revision_id,
                fence_epoch=snap.fence_epoch,
                step_index=snap.step_index,
                weights=snap.weights,
            )
            self._active_candidates.pop(tank_id, None)
        elif known.husbandry_revision != snap.revision_id or known.fence_epoch != snap.fence_epoch:
            # Another writer (or a restart against the same ledger) advanced the tank: adopt the
            # persisted checkpoint and rebuild the active set so no stale state is reused.
            self._states[tank_id] = RankModelState(
                tank_id=tank_id,
                husbandry_revision=snap.revision_id,
                fence_epoch=snap.fence_epoch,
                step_index=snap.step_index,
                weights=snap.weights,
            )
            self._gates[tank_id].advance_fence(snap.revision_id, snap.fence_epoch)
            self._active_candidates.pop(tank_id, None)

        if tank_id not in self._active_candidates:
            self._reload_active(tank_id)
        else:
            signature = self._store.active_commit_signature(tank_id)
            if signature != self._active_signatures.get(tank_id):
                # Another writer changed the active shard set; rebuild rather than reuse stale rows.
                self._reload_active(tank_id)
        self._guild_accs.setdefault(tank_id, {})
        return snap

    @staticmethod
    def _canonical_active(
        candidates: Sequence[ColonyCandidate],
    ) -> tuple[ColonyCandidate, ...]:
        """Canonically order (and de-duplicate by colony id) an already causally-filtered union.

        This is a lightweight canonicalization path: callers pass rows that already survived the
        causal/mask/validity filters, so no digest or re-validation is needed here.
        """
        if not candidates:
            return ()
        ordered = sorted(candidates, key=ColonyCandidate.canonical_sort_key)
        seen: set[str] = set()
        deduped: list[ColonyCandidate] = []
        for row in ordered:
            if row.colony_id in seen:
                continue
            seen.add(row.colony_id)
            deduped.append(row)
        return tuple(deduped)

    @staticmethod
    def _merge_canonical(
        current: Sequence[ColonyCandidate],
        incoming: Sequence[ColonyCandidate],
    ) -> tuple[tuple[ColonyCandidate, ...], tuple[ColonyCandidate, ...]]:
        """Merge canonically ordered ``current`` with ``incoming``; first committed id wins.

        Returns ``(merged, fresh)`` where ``fresh`` are the rows that were not already active.
        Equivalent to canonically ordering ``current + incoming`` then de-duplicating by
        ``colony_id`` while treating ``current`` as authoritative (so re-submitting an already
        active colony id — e.g. a retry — can never replace or double count it), but linear in
        the size of ``incoming`` because both inputs are already sorted.
        """
        if not incoming:
            return tuple(current), ()
        active_ids = {row.colony_id for row in current}
        fresh = [row for row in incoming if row.colony_id not in active_ids]
        if not fresh:
            return tuple(current), ()
        seen: set[str] = set()
        merged: list[ColonyCandidate] = []
        for row in heapq.merge(current, fresh, key=ColonyCandidate.canonical_sort_key):
            if row.colony_id in seen:
                continue
            seen.add(row.colony_id)
            merged.append(row)
        return tuple(merged), tuple(fresh)

    def _reduce_active_set(
        self,
        tank_id: str,
        active: Sequence[ColonyCandidate],
        fresh: Sequence[ColonyCandidate] | None = None,
    ) -> dict[str, QuantizedGuildAccumulator]:
        """Normalize and exactly reduce one canonical active colony set (no microbatch dependence).

        Profiles, per-guild standardized records and per-guild fixed-point totals are cached per
        tank.  A commit that introduces ``fresh`` rows only recomputes the guilds those rows
        belong to; all other guilds are reused verbatim.  Because normalization depends only on
        the owning guild's exact profile and fixed-point sums are associative, the result is
        bit-identical to a from-scratch recomputation.
        """
        if not active:
            self._guild_profiles[tank_id] = {}
            self._guild_records[tank_id] = {}
            self._guild_totals[tank_id] = {}
            return {}

        grouped: dict[str, list[ColonyCandidate]] = {}
        for row in active:
            grouped.setdefault(row.guild_id, []).append(row)

        cached_profiles = self._guild_profiles.get(tank_id)
        if fresh is not None and cached_profiles is not None:
            profiles = dict(cached_profiles)
            fresh_grouped: dict[str, list[ColonyCandidate]] = {}
            for row in fresh:
                fresh_grouped.setdefault(row.guild_id, []).append(row)
            for gid, rows in fresh_grouped.items():
                part = self._normalizer.build_profile(gid, rows)
                profiles[gid] = (
                    part if gid not in profiles else self._normalizer.merge_profiles(profiles[gid], part)
                )
        else:
            profiles = {gid: self._normalizer.build_profile(gid, rows) for gid, rows in sorted(grouped.items())}
        self._guild_profiles[tank_id] = profiles

        rec_cache = self._guild_records.get(tank_id)
        tot_cache = self._guild_totals.get(tank_id)
        reusable = (
            fresh is not None
            and rec_cache is not None
            and tot_cache is not None
            and set(rec_cache) == set(grouped)
        )
        touched = {row.guild_id for row in fresh} if reusable else set(grouped)
        if not reusable:
            rec_cache = {}
            tot_cache = {}
        # The global reference is the exact merge of the guild profiles, so every colony's
        # channel moments are computed exactly once per commit instead of twice.
        global_profile = self._merge_profiles_global(profiles)
        for gid in touched:
            records = tuple(self._normalizer.standardized_records(grouped[gid], profiles, global_profile))
            rec_cache[gid] = records
            guild_totals = self._reducer.accumulate_records(records)
            tot_cache[gid] = guild_totals.get(
                gid, [0, 0, 0, 0, 0, 0, [0] * self._feature_dim, self._feature_dim]
            )
        self._guild_records[tank_id] = rec_cache
        self._guild_totals[tank_id] = tot_cache
        return self._reducer.materialize_totals(tot_cache)

    def _merge_profiles_global(
        self,
        profiles: Mapping[str, GuildHabitatProfile],
    ) -> GuildHabitatProfile:
        """Merge per-guild habitat profiles into the ``__global__`` reference profile exactly."""
        channels: dict[str, Any] = {}
        sample_count = 0
        for gid in sorted(profiles):
            profile = profiles[gid]
            sample_count += profile.sample_count
            for channel in HABITAT_CHANNELS:
                moment = profile.channels[channel]
                channels[channel] = (
                    moment if channel not in channels else self._normalizer.merge_channel_moments(channels[channel], moment)
                )
        if not channels:
            return self._normalizer.build_profile("__global__", ())
        return GuildHabitatProfile(guild_id="__global__", sample_count=sample_count, channels=channels)

    def _reload_active(self, tank_id: str) -> tuple[ColonyCandidate, ...]:
        """Rebuild the in-memory active set from committed WAL payloads and re-reduce it."""
        payloads = self._store.list_active_commit_payloads(tank_id)
        parsed = tuple(candidate_from_mapping(row) for _key, rows in payloads for row in rows)
        active = self._canonical_active(parsed)
        self._active_candidates[tank_id] = active
        self._active_signatures[tank_id] = self._store.active_commit_signature(tank_id)
        self._guild_profiles.pop(tank_id, None)
        self._guild_records.pop(tank_id, None)
        self._guild_totals.pop(tank_id, None)
        self._guild_accs[tank_id] = self._reduce_active_set(tank_id, active)
        return active

    @staticmethod
    def _compute_payload_digest(tank_id: str, cutoff_day: int, rows: Sequence[Mapping[str, Any]]) -> str:
        """Canonical payload fingerprint independent of arrival order, padding or microbatch size."""
        encoded = json.dumps(
            {"tank_id": tank_id, "cutoff_day": cutoff_day, "candidates": list(rows)},
            separators=(",", ":"),
            sort_keys=True,
        )
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    def _derive_rank_state(
        self,
        tank_id: str,
        snap: RevisionSnapshot,
        digest: Any,
        bundle: Any,
    ) -> tuple[RankModelState, Any]:
        """Derive one deterministic ranker step from the tank's base weights and the full digest."""
        base_state = RankModelState(
            tank_id=tank_id,
            husbandry_revision=snap.revision_id,
            fence_epoch=snap.fence_epoch,
            step_index=0,
            weights=self._base_weights[tank_id],
        )
        grad_acc = self._stepper.start_accumulator(base_state)
        for gid in sorted(digest.guild_summaries):
            self._stepper.accumulate_guild_subset(base_state, grad_acc, {gid: digest.guild_summaries[gid]}, bundle)
        self._inflight_grad_accs[tank_id] = grad_acc
        stepped, receipt = self._stepper.apply_accumulated_step(
            base_state, grad_acc, next_revision=snap.revision_id + 1
        )
        return (
            RankModelState(
                tank_id=tank_id,
                husbandry_revision=stepped.husbandry_revision,
                fence_epoch=stepped.fence_epoch,
                step_index=snap.step_index + 1,
                weights=stepped.weights,
                last_grad_norm=receipt.clipped_grad_norm,
                last_effective_lr=receipt.effective_lr,
            ),
            receipt,
        )

    # ------------------------------------------------------------------ commit entry point

    def commit_batch(
        self,
        tank_id: str,
        idempotency_key: str,
        expected_revision: int,
        cutoff_day: int,
        raw_candidates: Sequence[Mapping[str, Any] | ColonyCandidate],
        microbatch_size: int = 4,
    ) -> dict[str, Any]:
        """Commit one sharded microbatch cycle atomically with exact alignment and WAL fencing.

        A cycle whose causally-filtered, unmasked candidate set is empty — or whose colonies are
        already present in the tank's active set — is recorded as ``noop``: weights, guild digest,
        step index, revision and fence epoch are left untouched so concurrent commits expecting
        the previous revision are not rejected.
        """
        if microbatch_size <= 0:
            raise ValueError("microbatch_size must be a positive integer")
        with self._commit_lock:
            return self._commit_batch_locked(
                tank_id, idempotency_key, expected_revision, cutoff_day, raw_candidates, microbatch_size
            )

    def _commit_batch_locked(
        self,
        tank_id: str,
        idempotency_key: str,
        expected_revision: int,
        cutoff_day: int,
        raw_candidates: Sequence[Mapping[str, Any] | ColonyCandidate],
        microbatch_size: int,
    ) -> dict[str, Any]:
        snap = self._sync_tank_runtime(tank_id)
        candidates = [c if isinstance(c, ColonyCandidate) else candidate_from_mapping(c) for c in raw_candidates]
        ingested = self._ingestor.ingest_slice(
            GallerySliceRequest(
                tank_id=tank_id,
                cutoff_day=cutoff_day,
                candidates=tuple(candidates),
                expected_feature_dim=self._feature_dim,
            )
        )
        incoming = ingested.active_candidates
        serialized = [candidate_to_mapping(c) for c in incoming]
        payload_digest = self._compute_payload_digest(tank_id, cutoff_day, serialized)
        mb_count = math.ceil(len(incoming) / microbatch_size) if incoming else 0

        current_active = self._active_candidates[tank_id]
        union, fresh = self._merge_canonical(current_active, incoming) if incoming else (current_active, ())
        added = bool(fresh)

        if not added:
            # Already-present payload: let the ledger log it as a deduplicated no-op.
            dedupe = self._store.find_active_payload(tank_id, payload_digest) is not None
            commit_record, active_snap = self._store.commit_revision(
                tank_id=tank_id,
                idempotency_key=idempotency_key,
                expected_revision=expected_revision,
                expected_fence_epoch=snap.fence_epoch,
                payload_digest=payload_digest,
                guild_ids=(),
                shard_payload=(),
                new_state=self._states[tank_id],
                guild_digest=snap.guild_digest,
                gated_bundle=None,
                applied=False,
            )
            return {
                "tank_id": tank_id,
                "idempotency_key": commit_record.idempotency_key,
                "deduplicated": bool(dedupe or commit_record.deduplicated),
                "applied": False,
                "revision_id": active_snap.revision_id,
                "fence_epoch": active_snap.fence_epoch,
                "step_index": active_snap.step_index,
                "microbatches_processed": 0,
                "active_colonies": len(current_active),
                "guild_digest": active_snap.guild_digest,
                "weights": list(active_snap.weights),
                "quarantined_guilds": [],
                "attenuated_guilds": [],
                "effective_weights": {},
            }

        union_accs = self._reduce_active_set(tank_id, union, fresh=fresh)
        digest = self._reducer.finalize_digest(tank_id=tank_id, accumulators=union_accs)
        gate = self._gates[tank_id]
        bundle = gate.evaluate_digest(
            digest,
            husbandry_revision=snap.revision_id,
            fence_epoch=snap.fence_epoch,
        )
        next_state, step_receipt = self._derive_rank_state(tank_id, snap, digest, bundle)

        commit_record, new_snap = self._store.commit_revision(
            tank_id=tank_id,
            idempotency_key=idempotency_key,
            expected_revision=expected_revision,
            expected_fence_epoch=snap.fence_epoch,
            payload_digest=payload_digest,
            guild_ids=sorted({c.guild_id for c in incoming}),
            shard_payload=serialized,
            new_state=next_state,
            guild_digest=digest.canonical_digest,
            gated_bundle=bundle,
        )
        if not commit_record.deduplicated:
            self._active_candidates[tank_id] = union
            self._active_signatures[tank_id] = self._store.active_commit_signature(tank_id)
            self._guild_accs[tank_id] = union_accs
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
        else:
            # The store arbitrated this payload as already applied; keep runtime state untouched.
            self._reload_active(tank_id)

        return {
            "tank_id": tank_id,
            "idempotency_key": commit_record.idempotency_key,
            "deduplicated": commit_record.deduplicated,
            "applied": bool(commit_record.applied and not commit_record.deduplicated),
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

    # ------------------------------------------------------------------ inspection / recovery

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
        with self._commit_lock:
            return self._rollback_locked(tank_id, target_revision, reason)

    def _rollback_locked(self, tank_id: str, target_revision: int, reason: str) -> dict[str, Any]:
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

        # Rebuild the exact active reduction from the WAL so rollback restores the same
        # digest/weights that the target revision originally recorded.
        self._reload_active(tank_id)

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
        """Retract a committed shard and recompute the active digest from the remaining shards."""
        with self._commit_lock:
            return self._retract_batch_locked(tank_id, idempotency_key, reason)

    def _retract_batch_locked(self, tank_id: str, idempotency_key: str, reason: str) -> dict[str, Any]:
        self._sync_tank_runtime(tank_id)
        before_guilds = set(self._guild_accs[tank_id])
        receipt = self._store.retract_commit(tank_id=tank_id, idempotency_key=idempotency_key, reason=reason)
        retracted_payload = [candidate_from_mapping(row) for row in receipt.retracted_payload]

        self._reload_active(tank_id)
        remaining = self._reducer.finalize_digest(tank_id=tank_id, accumulators=self._guild_accs[tank_id])
        removed_empty = sorted(before_guilds - set(remaining.accumulators))

        return {
            "tank_id": tank_id,
            "idempotency_key": idempotency_key,
            "retracted_revision_id": receipt.retracted_revision_id,
            "retracted_guilds": list(receipt.guild_ids),
            "removed_empty_guilds": removed_empty,
            "retracted_colony_count": len(retracted_payload),
            "remaining_colonies": remaining.total_active_colonies,
            "post_retraction_digest": remaining.canonical_digest,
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
                # A genuinely new payload submitted against a superseded revision must be rejected.
                stale_rows = generate_synthetic_colonies(
                    count=4, seed=4242, cutoff_day=cutoff_day, id_offset=len(dataset) * 10
                )
                sim.commit_batch("replay-tank", "k-stale-rev", 0, cutoff_day, stale_rows)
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
