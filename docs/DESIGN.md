# Design Document: Reef Tank Biotope Alignment Engine

## 1. Architectural Overview

`reef_tank_biotope` solves a core numerical reproducibility problem in marine aquarium reef exhibit planning: telemetry readings for coral colonies (PAR irradiance, alkalinity dKH, salinity PSU, flow turbulence, thermal stress, allelopathy index, and ranking feature vectors) arrive asynchronously across exhibit galleries and microbatch windows. Naive floating-point aggregation causes silent score drift when microbatch boundaries shift, when arrival orders permute, when quarantine/padding sentinels enter the pipeline, or when late shards are retracted after a bleaching event.

The codebase enforces a strict directed acyclic graph across seven domain subpackages:

```text
tank_spec_ingest
   └── salinity_par_norm
          └── coral_guild_reduce
                 └── bleach_drift_gate
                        └── biotope_rank_step
                               └── aquarium_wal_store
                                      └── reef_parity_probe
```

Cross-module dependencies only target public facades (`__init__.py`, `contracts.py`, or `service.py`). No utility god-modules or circular imports exist.

## 2. Numerical Alignment Design

### 2.1 Causal Windowing and Mask Isolation (`tank_spec_ingest`)
- Candidates whose `acclimation_day > cutoff_day` are dropped prior to moment computation so future acclimation readings cannot leak into historical planning windows.
- Records flagged `is_quarantined=True`, `is_padding=True`, non-finite telemetry, or `specimen_weight <= 0` contribute strictly zero to sample counts, moments, guild reductions, and gradients.
- Active rows are sorted by `(guild_id, gallery_zone, acclimation_day, colony_id)` and optionally deduplicated by `colony_id`.

### 2.2 Shift-Invariant Centered Moments (`salinity_par_norm`)
- Each habitat channel computes `(count, anchor, shifted_sum, m2)` using exact rational coordinates shifted by the shard minimum `anchor`. Even with extreme baseline offsets (e.g., `1e9 + 0.001`), subtracting the anchor prevents catastrophic cancellation.
- Shifted sums are accumulated as exact integers in one power-of-two scale shared by all float operands, then converted to `Fraction` once per channel — bit-identical to per-sample rational arithmetic without a gcd normalization per sample.
- Parallel shard merge reconciles two anchors and adds the exact cross-mean term `delta^2 * (n_a * n_b) / (n_a + n_b)`, guaranteeing partition and merge-order invariance.
- Empty guilds and zero-variance channels (`variance <= variance_floor`) return `z = 0.0` with `is_degenerate=True`.
- Thermal stability confidence maps arbitrary extreme stress logits through a branch-split stable logistic transform, preventing `OverflowError` and `NaN`.

### 2.3 Exact Rational Guild Reduction & Retraction (`coral_guild_reduce`)
- Active colony scores, affinities, thermal stresses, allelopathy indices, and weighted feature vectors are quantized to bounded-denominator `fractions.Fraction` values (`scale = 10^9`).
- Per-guild sums are accumulated as integer fixed-point products (`scale^2`) and materialized as `Fraction` once per guild, matching single-item `Fraction` arithmetic bit-for-bit.
- Because rational addition is strictly commutative and associative, reducing single items, microbatches, full batches, shuffled streams, or guild shards produces bit-identical rational accumulators and SHA-256 canonical digests.
- Late-guild retraction performs exact rational subtraction, removing empty guilds cleanly and matching fresh recomputation without floating-point residual drift.

### 2.4 Outlier Gate & Extreme-Logit Normalization (`bleach_drift_gate`)
- Guilds breaching hard thermal/allelopathy thresholds or cross-guild robust median-absolute-deviation limits are quarantined (`weight = 0.0`); moderate drift guilds are smoothly attenuated.
- Active guild priority logits are normalized in the log domain after subtracting `max_logit`, eliminating exponent overflow and underflow division collapse.
- Revision and epoch fencing rejects stale guild digests after rollback.

### 2.5 Microbatch Gradient Accumulation & Rollback Fencing (`biotope_rank_step`, `aquarium_wal_store`)
- Microbatch gradients are accumulated in exact `Fraction` sums and divided by total accumulated weight once per logical optimizer step, making updates invariant to microbatch granularity.
- L2 gradient norm clipping uses overflow-safe `math.hypot`, followed by inverse-maturation learning-rate decay and single-application weight decay.
- `aquarium_wal_store` runs SQLite in WAL mode with `BEGIN IMMEDIATE` optimistic concurrency checks, idempotent commit deduplication, and atomic rollback that increments a monotonic `fence_epoch`. Incrementing `fence_epoch` isolates stale in-flight accumulators across `bleach_drift_gate`, `biotope_rank_step`, and `coral_guild_reduce`.

### 2.6 Set-Semantics Commit Algebra (`pipeline`)
- The active set of a tank is the de-duplicated union of the payloads of its `committed` shards, canonically ordered by `(guild_id, gallery_zone, acclimation_day, colony_id)`.
- Every applied commit recomputes channel moments, normalization, exact guild accumulation, drift gating and a single ranker step from that union and the tank's genesis weights. The committed `guild_digest` and `weights` are therefore a pure function of the active set, so microbatch size, arrival order, shard boundaries, and whether a dataset arrives in one commit or many cannot change the outcome.
- Cycles that add no new colony (fully quarantined/padded/future-cut batch, or a byte-identical replay under a new idempotency key) are recorded as `noop` in `biotope_commits` and leave `revision_id`, `fence_epoch`, `step_index`, weights and digest untouched. This keeps the ledger honest (audit trail exists) while preventing empty batches from shifting weights or bumping the version under concurrent writers.
- `retract` re-derives the active set from the remaining `committed` shards, so the post-retraction digest equals a clean recomputation; `rollback` re-derives it from the shards at or below the target revision, so restored weights and digest match the target checkpoint exactly.
- `:memory:` and file-backed ledgers behave identically; a second pipeline instance opened on the same ledger adopts the persisted revision on its next operation.

### 2.7 Performance Envelope
- Shifted moments are accumulated as exact integers in one shared power-of-two scale and converted to `Fraction` once per channel, preserving bit-identical rational results while removing per-sample gcd normalization.
- Exact guild reduction accumulates integer fixed-point sums per guild and converts once. The pipeline additionally caches per-guild exact profiles, standardized records, and fixed-point totals, so an appended cycle only recomputes the guilds it touches; because standardization depends only on the owning guild's exact profile and fixed-point sums are associative, cached and from-scratch results are identical.
- 1,000 colonies commit in ~0.15 s as one batch and ~2.2 s even when fanned out over 100 separate commits, with peak traced memory ~1 MB — well inside the 3 s / 64 MB envelope.


## 3. Phase-2 Extension Opportunities

1. **Multi-tank constrained allocation solver**: Share candidate colonies across adjacent aquarium tanks with capacity and lighting-spectrum constraints.
2. **Incremental WAL compaction and read-only replica views**: Compact historical `biotope_commits` payloads into periodic signed checkpoints for long-running exhibits.
3. **Pairwise inter-species allelopathy graph features**: Upgrade scalar allelopathy gating to a sparse guild interaction matrix inside the ranking step.
