"""Data contracts for microbatch biotope-ranking accumulation and revision fencing."""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction


class RevisionFenceError(ValueError):
    """Raised when an update or microbatch references a stale husbandry revision or epoch."""


@dataclass(frozen=True)
class RankerPolicy:
    """Hyperparameters for microbatch biotope-matching ranker updates."""

    base_learning_rate: float = 0.08
    maturation_decay_rate: float = 0.05
    weight_decay: float = 0.002
    max_grad_norm: float = 1.5
    quant_scale: int = 1_000_000_000


@dataclass(frozen=True)
class RankModelState:
    """Version-fenced ranking weights and maturation schedule counter."""

    tank_id: str
    husbandry_revision: int
    fence_epoch: int
    step_index: int
    weights: tuple[float, ...]
    last_grad_norm: float = 0.0
    last_effective_lr: float = 0.0


@dataclass
class RankGradientAccumulator:
    """Exact Fraction-backed microbatch gradient accumulator fenced by revision and epoch."""

    tank_id: str
    husbandry_revision: int
    fence_epoch: int
    feature_dim: int
    microbatch_count: int = 0
    accumulated_weight: Fraction = field(default_factory=lambda: Fraction(0))
    grad_sums: list[Fraction] = field(default_factory=list)
    guild_ids_seen: set[str] = field(default_factory=set)

    def __post_init__(self) -> None:
        if not self.grad_sums:
            self.grad_sums = [Fraction(0) for _ in range(self.feature_dim)]


@dataclass(frozen=True)
class RankStepReceipt:
    """Audit record produced when accumulated microbatch gradients update ranker weights."""

    tank_id: str
    from_revision: int
    to_revision: int
    fence_epoch: int
    step_index: int
    microbatches_merged: int
    raw_grad_norm: float
    clipped_grad_norm: float
    was_clipped: bool
    effective_lr: float
    previous_weights: tuple[float, ...]
    updated_weights: tuple[float, ...]
    contributing_guilds: tuple[str, ...]
