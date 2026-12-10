"""Unit tests for HTTP API routing, ephemeral-port HTTP smoke test, and CLI subcommands."""

from __future__ import annotations

import io
import json
import threading
import unittest
import urllib.request
from contextlib import redirect_stdout

from reef_tank_biotope.cli import main as cli_main
from reef_tank_biotope.http_api import ReefApiRouter, create_http_server
from reef_tank_biotope.pipeline import ReefBiotopePipeline
from reef_tank_biotope.reef_parity_probe import generate_synthetic_colonies
from reef_tank_biotope.tank_spec_ingest import candidate_to_mapping


class TestHttpApiAndCli(unittest.TestCase):
    def setUp(self) -> None:
        self.pipeline = ReefBiotopePipeline(db_path=":memory:")
        self.router = ReefApiRouter(self.pipeline)
        self.sample_rows = [
            candidate_to_mapping(c)
            for c in generate_synthetic_colonies(count=8, seed=9823, cutoff_day=60)
        ]

    def tearDown(self) -> None:
        self.pipeline.close()

    def test_healthz_and_routes_endpoints(self) -> None:
        st_h, body_h = self.router.dispatch("GET", "/healthz")
        self.assertEqual(st_h, 200)
        self.assertEqual(body_h["status"], "ok")

        st_r, body_r = self.router.dispatch("GET", "/routes")
        self.assertEqual(st_r, 200)
        paths = {r["path"] for r in body_r["routes"]}
        self.assertIn("/api/v1/reef/commit", paths)
        self.assertIn("/api/v1/reef/revisions", paths)
        self.assertIn("/api/v1/reef/rollback", paths)
        self.assertIn("/api/v1/reef/retract", paths)

    def test_commit_revisions_retract_and_rollback_via_router(self) -> None:
        st1, c1 = self.router.dispatch(
            "POST",
            "/api/v1/reef/commit",
            {
                "tank_id": "api-tank-1",
                "idempotency_key": "api-k1",
                "expected_revision": 0,
                "cutoff_day": 60,
                "candidates": self.sample_rows[:4],
            },
        )
        self.assertEqual(st1, 200)
        self.assertEqual(c1["revision_id"], 1)

        st2, c2 = self.router.dispatch(
            "POST",
            "/api/v1/reef/commit",
            {
                "tank_id": "api-tank-1",
                "idempotency_key": "api-k2",
                "expected_revision": 1,
                "cutoff_day": 60,
                "candidates": self.sample_rows[4:],
            },
        )
        self.assertEqual(st2, 200)
        self.assertEqual(c2["revision_id"], 2)

        st_ret, ret_body = self.router.dispatch(
            "POST",
            "/api/v1/reef/retract",
            {"tank_id": "api-tank-1", "idempotency_key": "api-k2", "reason": "late_drift"},
        )
        self.assertEqual(st_ret, 200)
        self.assertEqual(ret_body["post_retraction_digest"], c1["guild_digest"])

        st_rb, rb_body = self.router.dispatch(
            "POST",
            "/api/v1/reef/rollback",
            {"tank_id": "api-tank-1", "target_revision": 1, "reason": "reset_after_retract"},
        )
        self.assertEqual(st_rb, 200)
        self.assertEqual(rb_body["new_fence_epoch"], 1)

        st_rev, rev_body = self.router.dispatch("GET", "/api/v1/reef/revisions?tank_id=api-tank-1")
        self.assertEqual(st_rev, 200)
        self.assertEqual(rev_body["active_revision"], 1)
        self.assertEqual(rev_body["fence_epoch"], 1)

    def test_router_conflict_and_error_status_codes(self) -> None:
        self.router.dispatch(
            "POST",
            "/api/v1/reef/commit",
            {
                "tank_id": "api-err",
                "idempotency_key": "ek1",
                "expected_revision": 0,
                "cutoff_day": 60,
                "candidates": self.sample_rows[:2],
            },
        )
        st_conflict, _ = self.router.dispatch(
            "POST",
            "/api/v1/reef/commit",
            {
                "tank_id": "api-err",
                "idempotency_key": "ek2",
                "expected_revision": 0,
                "cutoff_day": 60,
                "candidates": self.sample_rows[2:4],
            },
        )
        self.assertEqual(st_conflict, 409)

        st_404, _ = self.router.dispatch("GET", "/api/v1/unknown")
        self.assertEqual(st_404, 404)

        st_400, _ = self.router.dispatch("POST", "/api/v1/reef/commit", {"tank_id": "api-err"})
        self.assertEqual(st_400, 400)

    def test_ephemeral_port_http_server_smoke(self) -> None:
        server = create_http_server("127.0.0.1", 0, self.pipeline)
        port = server.server_address[1]
        thread = threading.Thread(
            target=server.serve_forever,
            kwargs={"poll_interval": 0.01},
            daemon=True,
        )
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2.0) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)

    def test_cli_demo_and_bench_json_output(self) -> None:
        buf_demo = io.StringIO()
        with redirect_stdout(buf_demo):
            rc_demo = cli_main(["demo"])
        self.assertEqual(rc_demo, 0)
        demo_data = json.loads(buf_demo.getvalue())
        self.assertEqual(demo_data["mode"], "demo")
        self.assertTrue(demo_data["parity_summary"]["passed"])

        buf_bench = io.StringIO()
        with redirect_stdout(buf_bench):
            rc_bench = cli_main(["bench", "--items", "60", "--batches", "5"])
        self.assertEqual(rc_bench, 0)
        bench_data = json.loads(buf_bench.getvalue())
        self.assertEqual(bench_data["mode"], "bench")
        self.assertEqual(bench_data["items_processed"], 60)
        self.assertIn("p95_ms", bench_data)
        self.assertIn("peak_memory_kb", bench_data)

    def test_cli_fault_replay_passes_all_checks(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["fault-replay"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["mode"], "fault-replay")
        self.assertTrue(data["all_checks_passed"])
        self.assertTrue(data["parity"]["passed"])
        self.assertTrue(all(data["fault_checks"].values()))


if __name__ == "__main__":
    unittest.main()
