"""Microbatch biotope-matching gradient accumulation, L2 norm capping, and revision fencing."""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Iterable, Mapping

from reef_tank_biotope.biotope_rank_step.contracts import (
    RankerPolicy,
    RankGradientAccumulator,
    RankModelState,
    RankStepReceipt,
    RevisionFenceError,
)
from reef_tank_biotope.bleach_drift_gate.contracts import GatedGuildBundle
from reef_tank_biotope.coral_guild_reduce.contracts import (
    GuildCompatibilitySummary,
    ShardReductionDigest,
)


def clip_gradient_l2(gradient: Iterable[float], max_norm: float) -> tuple[tuple[float, ...], float, float, bool]:
    """Apply overflow-safe L2 norm cap using math.hypot and return clipping telemetry."""
    if max_norm <= 0.0 or not math.isfinite(max_norm):
        raise ValueError("max_norm must be positive and finite")
    vec = tuple(float(v) for v in gradient)
    if any(not math.isfinite(v) for v in vec):
        raise ValueError("Gradient contains non-finite entries")
    raw_norm = math.hypot(*vec) if vec else 0.0
    if raw_norm <= max_norm or raw_norm == 0.0:
        return vec, raw_norm, raw_norm, False
    scale = max_norm / raw_norm
    clipped = tuple(v * scale for v in vec)
    return clipped, raw_norm, math.hypot(*clipped), True


class BiotopeRankStepper:
    """Executes batch-size-invariant microbatch gradient steps with maturation decay and fencing."""

    def __init__(self, policy: RankerPolicy | None = None) -> None:
        self._policy = policy or RankerPolicy()
        if self._policy.base_learning_rate <= 0.0 or self._policy.max_grad_norm <= 0.0 or self._policy.maturation_decay_rate < 0.0:
            raise ValueError("Invalid RankerPolicy hyperparameters")

    def _quant(self, value: float) -> Fraction:
        return Fraction(round(value * self._policy.quant_scale), self._policy.quant_scale)

    def init_state(
        self,
        tank_id: str,
        feature_dim: int,
        initial_weights: Iterable[float] | None = None,
        husbandry_revision: int = 0,
        fence_epoch: int = 0,
    ) -> RankModelState:
        if feature_dim <= 0:
            raise ValueError("feature_dim must be positive")
        weights = tuple(0.25 for _ in range(feature_dim)) if initial_weights is None else tuple(float(v) for v in initial_weights)
        if len(weights) != feature_dim:
            raise ValueError(f"Expected {feature_dim} weights, got {len(weights)}")
        return RankModelState(tank_id, husbandry_revision, fence_epoch, 0, weights)

    def start_accumulator(self, state: RankModelState) -> RankGradientAccumulator:
        return RankGradientAccumulator(state.tank_id, state.husbandry_revision, state.fence_epoch, len(state.weights))

    def maturation_learning_rate(self, step_index: int) -> float:
        if step_index < 0:
            raise ValueError("step_index must be non-negative")
        return self._policy.base_learning_rate / (1.0 + self._policy.maturation_decay_rate * float(step_index))

    @staticmethod
    def _assert_fence_match(
        state: RankModelState,
        accumulator: RankGradientAccumulator,
        bundle: GatedGuildBundle | None = None,
    ) -> None:
        if accumulator.tank_id != state.tank_id:
            raise RevisionFenceError(f"Tank mismatch: {accumulator.tank_id!r} != {state.tank_id!r}")
        if accumulator.fence_epoch != state.fence_epoch or accumulator.husbandry_revision != state.husbandry_revision:
            raise RevisionFenceError(
                f"Stale accumulator (rev={accumulator.husbandry_revision}, epoch={accumulator.fence_epoch}) "
                f"vs state (rev={state.husbandry_revision}, epoch={state.fence_epoch})"
            )
        if bundle is not None and (bundle.fence_epoch != state.fence_epoch or bundle.husbandry_revision != state.husbandry_revision):
            raise RevisionFenceError(
                f"Stale gated bundle (rev={bundle.husbandry_revision}, epoch={bundle.fence_epoch}) "
                f"vs state (rev={state.husbandry_revision}, epoch={state.fence_epoch})"
            )

    def _guild_gradient_exact(
        self,
        weights: tuple[float, ...],
        summary: GuildCompatibilitySummary,
        effective_weight: float,
    ) -> tuple[list[Fraction], Fraction]:
        if len(summary.mean_features) != len(weights):
            raise ValueError(f"Feature dim mismatch for guild {summary.guild_id}")
        w_q = [self._quant(v) for v in weights]
        x_q = [self._quant(v) for v in summary.mean_features]
        g_weight = self._quant(effective_weight)
        err_q = sum((wi * xi for wi, xi in zip(w_q, x_q)), Fraction(0)) - self._quant(summary.mean_aligned_score)
        return [Fraction(2) * g_weight * err_q * xi for xi in x_q], g_weight

    def accumulate_guild_subset(
        self,
        state: RankModelState,
        accumulator: RankGradientAccumulator,
        summaries: Mapping[str, GuildCompatibilitySummary],
        gated_bundle: GatedGuildBundle,
    ) -> RankGradientAccumulator:
        """Accumulate exact rational gradients for a subset of guilds in a microbatch."""
        self._assert_fence_match(state, accumulator, gated_bundle)
        contributed = False
        for gid in sorted(summaries):
            eff_w = gated_bundle.effective_weights.get(gid, 0.0)
            summary = summaries[gid]
            if eff_w <= 0.0 or summary.active_count <= 0:
                continue
            grad_q, weight_q = self._guild_gradient_exact(state.weights, summary, eff_w)
            for idx in range(accumulator.feature_dim):
                accumulator.grad_sums[idx] += grad_q[idx]
            accumulator.accumulated_weight += weight_q
            accumulator.guild_ids_seen.add(gid)
            contributed = True
        if contributed:
            accumulator.microbatch_count += 1
        return accumulator

    def accumulate_digest(
        self,
        state: RankModelState,
        accumulator: RankGradientAccumulator,
        digest: ShardReductionDigest,
        gated_bundle: GatedGuildBundle,
    ) -> RankGradientAccumulator:
        return self.accumulate_guild_subset(state, accumulator, digest.guild_summaries, gated_bundle)

    def apply_accumulated_step(
        self,
        state: RankModelState,
        accumulator: RankGradientAccumulator,
        next_revision: int | None = None,
    ) -> tuple[RankModelState, RankStepReceipt]:
        """Finalize accumulated microbatch gradients into one revision-fenced optimizer step."""
        self._assert_fence_match(state, accumulator)
        target_rev = (state.husbandry_revision + 1) if next_revision is None else next_revision
        if target_rev <= state.husbandry_revision:
            raise RevisionFenceError(f"next_revision ({target_rev}) must exceed {state.husbandry_revision}")

        lr = self.maturation_learning_rate(state.step_index)
        guilds = tuple(sorted(accumulator.guild_ids_seen))
        if accumulator.accumulated_weight <= 0:
            new_state = RankModelState(state.tank_id, target_rev, state.fence_epoch, state.step_index + 1, state.weights, 0.0, lr)
            receipt = RankStepReceipt(
                state.tank_id, state.husbandry_revision, target_rev, state.fence_epoch,
                new_state.step_index, accumulator.microbatch_count, 0.0, 0.0, False, lr, state.weights, state.weights, guilds,
            )
            return new_state, receipt

        mean_grad = [float(g_sum / accumulator.accumulated_weight) for g_sum in accumulator.grad_sums]
        clipped_grad, raw_norm, clipped_norm, was_clipped = clip_gradient_l2(mean_grad, self._policy.max_grad_norm)
        decay_coeff = 1.0 - lr * self._policy.weight_decay
        updated = tuple((w * decay_coeff) - (lr * g) for w, g in zip(state.weights, clipped_grad))
        new_state = RankModelState(state.tank_id, target_rev, state.fence_epoch, state.step_index + 1, updated, clipped_norm, lr)
        receipt = RankStepReceipt(
            state.tank_id, state.husbandry_revision, target_rev, state.fence_epoch, new_state.step_index,
            accumulator.microbatch_count, raw_norm, clipped_norm, was_clipped, lr, state.weights, updated, guilds,
        )
        return new_state, receipt

    def score_features(self, state: RankModelState, features: Iterable[float]) -> float:
        feat_tuple = tuple(float(v) for v in features)
        if len(feat_tuple) != len(state.weights):
            raise ValueError(f"Expected {len(state.weights)} features, got {len(feat_tuple)}")
        return math.fsum(w * x for w, x in zip(state.weights, feat_tuple))

    def restore_state_with_new_fence(self, checkpoint_state: RankModelState, new_fence_epoch: int) -> RankModelState:
        if new_fence_epoch <= checkpoint_state.fence_epoch:
            raise RevisionFenceError(f"Restored fence epoch {new_fence_epoch} must exceed {checkpoint_state.fence_epoch}")
        return RankModelState(
            checkpoint_state.tank_id,
            checkpoint_state.husbandry_revision,
            new_fence_epoch,
            checkpoint_state.step_index,
            checkpoint_state.weights,
            checkpoint_state.last_grad_norm,
            checkpoint_state.last_effective_lr,
        )
