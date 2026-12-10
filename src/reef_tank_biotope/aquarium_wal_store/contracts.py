"""Data contracts and concurrency exceptions for SQLite WAL aquarium revision storage."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class OptimisticConflictError(RuntimeError):
    """Raised when BEGIN IMMEDIATE detects a concurrent revision or fence mismatch."""


class IdempotencyConflictError(ValueError):
    """Raised when an idempotency key is reused with a conflicting payload digest."""


class RevisionNotFoundError(KeyError):
    """Raised when a requested tank revision or commit record does not exist."""


@dataclass(frozen=True)
class RevisionSnapshot:
    """Persisted checkpoint of ranker weights, guild digest, and fence epoch."""

    tank_id: str
    revision_id: int
    parent_revision: int | None
    fence_epoch: int
    step_index: int
    weights: tuple[float, ...]
    guild_digest: str
    is_active: bool
    created_at_ms: int


@dataclass(frozen=True)
class CommitBatchRecord:
    """Idempotent commit audit record for a microbatch cycle."""

    idempotency_key: str
    tank_id: str
    revision_id: int
    fence_epoch: int
    payload_digest: str
    guild_ids: tuple[str, ...]
    status: str  # "committed" | "noop" | "retracted" | "rolled_back"
    deduplicated: bool
    created_at_ms: int
    applied: bool = True


@dataclass(frozen=True)
class BleachHoldRecord:
    """Quarantine or retraction audit hold recorded in bleach_holds."""

    hold_id: int
    tank_id: str
    revision_id: int
    guild_id: str
    reason: str
    severity: str
    active: bool
    created_at_ms: int


@dataclass(frozen=True)
class RetractionReceipt:
    """Result of retracting a committed shard from the WAL ledger."""

    tank_id: str
    idempotency_key: str
    retracted_revision_id: int
    active_fence_epoch: int
    guild_ids: tuple[str, ...]
    retracted_payload: list[dict[str, Any]]
    reason: str


@dataclass(frozen=True)
class RollbackReceipt:
    """Result of rolling back a tank to an earlier checkpoint under a fresh fence epoch."""

    tank_id: str
    from_revision: int
    restored_revision: int
    previous_fence_epoch: int
    new_fence_epoch: int
    invalidated_revisions: tuple[int, ...]
    invalidated_commits: tuple[str, ...]
    restored_snapshot: RevisionSnapshot
    reason: str
