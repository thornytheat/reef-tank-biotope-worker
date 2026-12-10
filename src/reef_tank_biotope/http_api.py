"""Stdlib ThreadingHTTPServer and testable router for reef biotope alignment operations."""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from reef_tank_biotope.aquarium_wal_store import (
    IdempotencyConflictError,
    OptimisticConflictError,
    RevisionNotFoundError,
)
from reef_tank_biotope.biotope_rank_step import RevisionFenceError
from reef_tank_biotope.bleach_drift_gate import StaleRevisionError
from reef_tank_biotope.pipeline import ReefBiotopePipeline

API_ROUTES: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Liveness and WAL store status"},
    {"method": "GET", "path": "/routes", "summary": "List registered HTTP endpoints"},
    {"method": "POST", "path": "/api/v1/reef/commit", "summary": "Commit sharded coral-colony microbatch"},
    {"method": "GET", "path": "/api/v1/reef/revisions", "summary": "Inspect tank revisions and holds"},
    {"method": "POST", "path": "/api/v1/reef/rollback", "summary": "Roll back tank revision with fresh fence"},
    {"method": "POST", "path": "/api/v1/reef/retract", "summary": "Retract committed shard via exact subtraction"},
)


class ReefApiRouter:
    """Framework-free JSON request dispatcher testable directly or via ThreadingHTTPServer."""

    def __init__(self, pipeline: ReefBiotopePipeline) -> None:
        self._pipeline = pipeline

    @property
    def pipeline(self) -> ReefBiotopePipeline:
        return self._pipeline

    def dispatch(
        self,
        method: str,
        raw_path: str,
        body: dict[str, Any] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        """Route an HTTP method + path + decoded JSON body to a (status_code, payload) pair."""
        parsed = urlparse(raw_path)
        path = parsed.path.rstrip("/") or "/"
        query = parse_qs(parsed.query)
        upper_method = method.upper()
        payload = body or {}

        try:
            if upper_method == "GET" and path == "/healthz":
                return int(HTTPStatus.OK), {
                    "status": "ok",
                    "service": "reef-tank-biotope",
                    "journal_mode": self._pipeline.store.journal_mode(),
                }

            if upper_method == "GET" and path == "/routes":
                return int(HTTPStatus.OK), {"routes": list(API_ROUTES)}

            if upper_method == "GET" and path == "/api/v1/reef/revisions":
                tank_id = query.get("tank_id", ["atoll-lagoon-01"])[0]
                if not tank_id.strip():
                    return int(HTTPStatus.BAD_REQUEST), {"error": "tank_id must be non-empty"}
                return int(HTTPStatus.OK), self._pipeline.list_revisions(tank_id)

            if upper_method == "POST" and path == "/api/v1/reef/commit":
                tank_id = str(payload["tank_id"])
                idempotency_key = str(payload["idempotency_key"])
                expected_revision = int(payload.get("expected_revision", 0))
                cutoff_day = int(payload.get("cutoff_day", 60))
                microbatch_size = int(payload.get("microbatch_size", 4))
                candidates = payload.get("candidates", [])
                if not isinstance(candidates, list):
                    return int(HTTPStatus.BAD_REQUEST), {"error": "candidates must be a list"}
                result = self._pipeline.commit_batch(
                    tank_id=tank_id,
                    idempotency_key=idempotency_key,
                    expected_revision=expected_revision,
                    cutoff_day=cutoff_day,
                    raw_candidates=candidates,
                    microbatch_size=microbatch_size,
                )
                return int(HTTPStatus.OK), result

            if upper_method == "POST" and path == "/api/v1/reef/rollback":
                tank_id = str(payload["tank_id"])
                target_revision = int(payload["target_revision"])
                reason = str(payload.get("reason", "api_rollback"))
                result = self._pipeline.rollback(
                    tank_id=tank_id,
                    target_revision=target_revision,
                    reason=reason,
                )
                return int(HTTPStatus.OK), result

            if upper_method == "POST" and path == "/api/v1/reef/retract":
                tank_id = str(payload["tank_id"])
                idempotency_key = str(payload["idempotency_key"])
                reason = str(payload.get("reason", "api_retraction"))
                result = self._pipeline.retract_batch(
                    tank_id=tank_id,
                    idempotency_key=idempotency_key,
                    reason=reason,
                )
                return int(HTTPStatus.OK), result

            return int(HTTPStatus.NOT_FOUND), {"error": f"Unknown route: {upper_method} {path}"}
        except (OptimisticConflictError, IdempotencyConflictError, StaleRevisionError, RevisionFenceError) as exc:
            return int(HTTPStatus.CONFLICT), {"error": str(exc), "error_type": type(exc).__name__}
        except RevisionNotFoundError as exc:
            return int(HTTPStatus.NOT_FOUND), {"error": str(exc), "error_type": type(exc).__name__}
        except (KeyError, TypeError, ValueError) as exc:
            return int(HTTPStatus.BAD_REQUEST), {"error": str(exc), "error_type": type(exc).__name__}


def create_http_server(
    host: str,
    port: int,
    pipeline: ReefBiotopePipeline,
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer bound to a ReefApiRouter instance."""
    router = ReefApiRouter(pipeline=pipeline)

    class ReefRequestHandler(BaseHTTPRequestHandler):
        def _send_json(self, status_code: int, data: dict[str, Any]) -> None:
            encoded = json.dumps(data, ensure_ascii=False, sort_keys=True).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def _read_json_body(self) -> tuple[dict[str, Any] | None, str | None]:
            length_hdr = self.headers.get("Content-Length", "0")
            try:
                length = int(length_hdr)
            except ValueError:
                return None, "Invalid Content-Length header"
            if length <= 0:
                return {}, None
            raw = self.rfile.read(length)
            try:
                parsed = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                return None, f"Invalid JSON body: {exc}"
            if not isinstance(parsed, dict):
                return None, "JSON request body must be an object"
            return parsed, None

        def do_GET(self) -> None:  # noqa: N802
            status, data = router.dispatch("GET", self.path, None)
            self._send_json(status, data)

        def do_POST(self) -> None:  # noqa: N802
            body, err = self._read_json_body()
            if err is not None:
                self._send_json(int(HTTPStatus.BAD_REQUEST), {"error": err})
                return
            status, data = router.dispatch("POST", self.path, body)
            self._send_json(status, data)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return None

    return ThreadingHTTPServer((host, port), ReefRequestHandler)
