# API & Data Contract Specification

## 1. Core Candidate Record (`ColonyCandidate`)

| Field | Type | Constraints | Description |
| --- | --- | --- | --- |
| `colony_id` | `str` | non-empty | Unique coral specimen identifier |
| `guild_id` | `str` | non-empty | Taxonomic/functional guild key (e.g., `sps_acropora`) |
| `gallery_zone` | `str` | default `"main_reef"` | Exhibit sub-zone label |
| `acclimation_day` | `int` | `>= 0` | Acclimation day index checked against `cutoff_day` |
| `par_umol` | `float` | finite | Photosynthetically active radiation (umol/m^2/s) |
| `alkalinity_dkh` | `float` | finite | Carbonate alkalinity in dKH |
| `salinity_psu` | `float` | finite | Salinity in PSU |
| `flow_cms` | `float` | finite | Local flow velocity in cm/s |
| `thermal_stress` | `float` | finite | Thermal stress index |
| `allelopathy_score` | `float` | finite | Chemical competition index |
| `biotope_affinity` | `float` | finite | Baseline habitat compatibility score |
| `rank_features` | `list[float]` | finite, fixed dim (default 4) | Feature vector for linear biotope ranker |
| `is_quarantined` | `bool` | default `false` | Quarantine hold flag (zero contribution when true) |
| `is_padding` | `bool` | default `false` | Alignment padding flag (zero contribution when true) |
| `specimen_weight` | `float` | `> 0` | Positive colony biomass/size weight |

## 2. HTTP Endpoints

All responses use `application/json; charset=utf-8`.

### `GET /healthz`
Returns `200 OK` with `{"status": "ok", "service": "reef-tank-biotope", "journal_mode": "..."}`.

### `GET /routes`
Returns `200 OK` with `{"routes": [...]}` listing every registered method, path, and summary.

### `POST /api/v1/reef/commit`
Request JSON:
```json
{
  "tank_id": "atoll-lagoon-01",
  "idempotency_key": "cycle-2026-001",
  "expected_revision": 0,
  "cutoff_day": 45,
  "microbatch_size": 3,
  "candidates": []
}
```
Responses:
- `200 OK`: Commit metadata (`revision_id`, `fence_epoch`, `deduplicated`, `guild_digest`, `weights`, `quarantined_guilds`, `effective_weights`).
- `400 Bad Request`: Malformed JSON or missing/invalid fields.
- `409 Conflict`: Optimistic concurrency mismatch, stale revision/fence, or idempotency key reused with conflicting payload digest.

### `GET /api/v1/reef/revisions?tank_id=<tank_id>`
Returns `200 OK` with `active_revision`, `fence_epoch`, `active_weights`, `revisions[]`, and `holds[]`.

### `POST /api/v1/reef/rollback`
Request JSON: `{"tank_id": "...", "target_revision": 1, "reason": "..."}`.
Returns `200 OK` with `from_revision`, `restored_revision`, `previous_fence_epoch`, `new_fence_epoch`, `invalidated_revisions`, `invalidated_commits`, and `restored_weights`. Returns `404` if revision does not exist or `409` on invalid forward rollback.

### `POST /api/v1/reef/retract`
Request JSON: `{"tank_id": "...", "idempotency_key": "...", "reason": "..."}`.
Returns `200 OK` with `retracted_guilds`, `removed_empty_guilds`, `retracted_colony_count`, `remaining_colonies`, and `post_retraction_digest`. Returns `404` if commit key is unknown or `409` if already retracted/rolled back.

## 3. SQLite WAL Tables (`aquarium_wal_store`)

- `tank_fences`: Tracks active revision pointer and monotonic `fence_epoch` per `tank_id`.
- `aquarium_revisions`: Immutable version checkpoints with parent pointer, step index, serialized weights, and canonical guild digest.
- `biotope_commits`: Idempotent commit log storing payload digest, guild IDs, canonical candidate payload, and lifecycle status (`committed` / `retracted` / `rolled_back`).
- `bleach_holds`: Audit ledger for quarantined guilds, late retractions, and operator rollbacks.

## 4. CLI Subcommands

- `python3 -m reef_tank_biotope.cli demo`
- `python3 -m reef_tank_biotope.cli bench --items 240 --batches 12`
- `python3 -m reef_tank_biotope.cli fault-replay`
- `python3 -m reef_tank_biotope.cli serve --host 127.0.0.1 --port 8080 --db :memory:`

## 5. Future Contract Extensions

1. Versioned pagination cursor for `GET /api/v1/reef/revisions` when revision history exceeds thousands of cycles.
2. Optional `POST /api/v1/reef/parity` endpoint exposing on-demand parity verification across uploaded gallery manifests.
