"""Unit tests for VLBI CLI subcommands and ThreadingHTTPServer JSON API."""

from __future__ import annotations

import io
import json
import threading
import unittest
import urllib.request
from contextlib import redirect_stdout

from vlbi_slot_ranker.array_bench import generate_vlbi_schedule_window
from vlbi_slot_ranker.cli import main as cli_main
from vlbi_slot_ranker.http_api import VlbiApiApplication, create_http_server
from vlbi_slot_ranker.obs_vault import ObsVaultStore


class TestCliAndHttpApi(unittest.TestCase):
    def setUp(self) -> None:
        self.vault = ObsVaultStore(":memory:")
        self.app = VlbiApiApplication(self.vault)

    def tearDown(self) -> None:
        self.vault.close()

    def test_healthz_and_routes_dispatch(self) -> None:
        status_h, body_h = self.app.dispatch("GET", "/healthz")
        self.assertEqual(status_h, 200)
        self.assertEqual(body_h["status"], "ok")
        self.assertEqual(body_h["active_version"], "v0000")

        status_r, body_r = self.app.dispatch("GET", "/routes")
        self.assertEqual(status_r, 200)
        paths = {route["path"] for route in body_r["routes"]}
        self.assertTrue(
            {
                "/healthz",
                "/routes",
                "/api/vlbi/slots",
                "/api/vlbi/versions",
                "/api/vlbi/rollback",
                "/api/vlbi/reconcile",
            }.issubset(paths)
        )

    def test_post_slots_reconcile_versions_and_rollback_lifecycle(self) -> None:
        slots = [
            s.to_dict()
            for s in generate_vlbi_schedule_window(count=24, seed=1113, cutoff_ts=1760003600)
        ]
        status, payload = self.app.dispatch(
            "POST",
            "/api/vlbi/slots",
            body={
                "batch_id": "api-batch-001",
                "expected_version": "v0000",
                "cutoff_ts": 1760003600,
                "micro_batch_size": 6,
                "top_k": 5,
                "slots": slots,
            },
        )
        self.assertEqual(status, 200)
        self.assertEqual(payload["commit"]["result_version"], "v0001")
        self.assertEqual(len(payload["top_k_allocations"]), 5)

        rec_status, rec_body = self.app.dispatch(
            "GET", "/api/vlbi/reconcile?batch_id=api-batch-001"
        )
        self.assertEqual(rec_status, 200)
        self.assertTrue(rec_body["reconcile"]["parity_ok"])

        ver_status, ver_body = self.app.dispatch("GET", "/api/vlbi/versions")
        self.assertEqual(ver_status, 200)
        self.assertEqual(ver_body["active_version"], "v0001")
        self.assertEqual(len(ver_body["versions"]), 2)

        rb_status, rb_body = self.app.dispatch(
            "POST", "/api/vlbi/rollback", body={"target_version": "v0000"}
        )
        self.assertEqual(rb_status, 200)
        self.assertEqual(rb_body["rollback"]["restored_version"], "v0000")
        self.assertEqual(self.vault.get_active_version().version_id, "v0000")

    def test_post_slots_optimistic_lock_conflict_returns_409(self) -> None:
        slots = [s.to_dict() for s in generate_vlbi_schedule_window(count=16, seed=12)]
        self.app.dispatch(
            "POST",
            "/api/vlbi/slots",
            body={"batch_id": "api-b1", "expected_version": "v0000", "slots": slots},
        )
        status, body = self.app.dispatch(
            "POST",
            "/api/vlbi/slots",
            body={"batch_id": "api-b2-stale", "expected_version": "v0000", "slots": slots},
        )
        self.assertEqual(status, 409)
        self.assertEqual(body["error"], "optimistic_lock_conflict")
        self.assertEqual(body["actual_version"], "v0001")

    def test_reclaim_after_rollback_returns_rolled_back_receipt(self) -> None:
        slots = [s.to_dict() for s in generate_vlbi_schedule_window(count=20, seed=88, cutoff_ts=1760003600)]
        s1, b1 = self.app.dispatch(
            "POST", "/api/vlbi/slots",
            body={"batch_id": "api-rb-1", "cutoff_ts": 1760003600, "slots": slots},
        )
        self.assertEqual((s1, b1["commit"]["status"]), (200, "COMMITTED"))
        rb_status, _ = self.app.dispatch("POST", "/api/vlbi/rollback", body={"target_version": "v0000"})
        self.assertEqual(rb_status, 200)

        # Disconnected station retransmits the old order after the rollback.
        s2, b2 = self.app.dispatch(
            "POST", "/api/vlbi/slots",
            body={"batch_id": "api-rb-1", "cutoff_ts": 1760003600, "slots": slots},
        )
        self.assertEqual(s2, 200)
        self.assertEqual(b2["commit"]["status"], "ROLLED_BACK")
        self.assertTrue(b2["commit"]["idempotent_replay"])
        self.assertEqual(b2["commit"]["active_version"], "v0000")
        self.assertEqual(self.vault.get_active_version().version_id, "v0000")

        rec_status, rec_body = self.app.dispatch("GET", "/api/vlbi/reconcile?batch_id=api-rb-1")
        self.assertEqual(rec_status, 200)
        self.assertEqual(rec_body["status"], "ROLLED_BACK")
        self.assertEqual(rec_body["active_version"], "v0000")

    def test_same_number_changed_slots_returns_409(self) -> None:
        slots = [s.to_dict() for s in generate_vlbi_schedule_window(count=16, seed=99, cutoff_ts=1760003600)]
        s1, _ = self.app.dispatch(
            "POST", "/api/vlbi/slots",
            body={"batch_id": "api-same-1", "cutoff_ts": 1760003600, "slots": slots},
        )
        self.assertEqual(s1, 200)
        changed = [dict(s) for s in slots]
        changed[0]["elevation_deg"] = 12.5
        s2, b2 = self.app.dispatch(
            "POST", "/api/vlbi/slots",
            body={"batch_id": "api-same-1", "cutoff_ts": 1760003600, "slots": changed},
        )
        self.assertEqual(s2, 409)
        self.assertEqual(b2["error"], "batch_payload_mismatch")
        self.assertEqual(b2["batch_id"], "api-same-1")

    def test_reconcile_reflects_held_rebase_after_rollback(self) -> None:
        ok_slots = [s.to_dict() for s in generate_vlbi_schedule_window(count=16, seed=55, cutoff_ts=1760003600)]
        self.app.dispatch(
            "POST", "/api/vlbi/slots",
            body={"batch_id": "api-normal", "cutoff_ts": 1760003600, "slots": ok_slots},
        )
        storm = [
            {
                "proposal_id": f"VLBI-STORM-{i:02d}", "station_code": ["ALMA", "IRAM", "JCMT", "SPT"][i % 4],
                "elevation_deg": 45.0 + i, "uv_coverage_idx": 0.72, "pwv_mm": 2.4,
                "system_temp_k": 140.0 + i, "slew_seconds": 45.0, "rfi_occupancy_pct": 91.0,
                "science_merit_score": 0.8, "station_weight": 1.0, "is_stowed_slot": False,
                "window_ts": 1760001000 + i * 60,
            }
            for i in range(6)
        ]
        s_held, b_held = self.app.dispatch(
            "POST", "/api/vlbi/slots",
            body={"batch_id": "api-storm", "cutoff_ts": 1760003600, "slots": storm},
        )
        self.assertEqual((s_held, b_held["commit"]["status"]), (200, "HELD"))
        self.assertEqual(b_held["commit"]["base_version"], "v0001")

        self.app.dispatch("POST", "/api/vlbi/rollback", body={"target_version": "v0000"})
        rec_status, rec_body = self.app.dispatch("GET", "/api/vlbi/reconcile?batch_id=api-storm")
        self.assertEqual(rec_status, 200)
        # The interference hold follows the version now in effect, not the revoked one.
        self.assertEqual(rec_body["status"], "HELD")
        self.assertEqual(rec_body["base_version"], "v0000")
        self.assertEqual(rec_body["active_version"], "v0000")
        self.assertEqual(rec_body["reconcile"]["base_version"], "v0000")
        self.assertEqual(rec_body["reconcile"]["rollback_rebased_from"], "v0001")

    def test_validation_and_not_found_error_responses(self) -> None:
        s1, _ = self.app.dispatch("POST", "/api/vlbi/slots", body={"batch_id": "", "slots": []})
        self.assertEqual(s1, 400)
        s2, _ = self.app.dispatch("POST", "/api/vlbi/rollback", body={"target_version": "v9999"})
        self.assertEqual(s2, 404)
        s3, _ = self.app.dispatch("GET", "/api/vlbi/reconcile?batch_id=missing")
        self.assertEqual(s3, 404)
        s4, _ = self.app.dispatch("GET", "/unknown/endpoint")
        self.assertEqual(s4, 404)

    def test_cli_demo_bench_and_fault_replay_exit_zero(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code_demo = cli_main(["demo"])
        self.assertEqual(code_demo, 0)
        demo_json = json.loads(buf.getvalue())
        self.assertEqual(demo_json["command"], "demo")
        self.assertTrue(demo_json["reconcile"]["parity_ok"])

        buf_bench = io.StringIO()
        with redirect_stdout(buf_bench):
            code_bench = cli_main(["bench", "--items", "30", "--batches", "3"])
        self.assertEqual(code_bench, 0)
        bench_json = json.loads(buf_bench.getvalue())
        self.assertEqual(bench_json["metrics"]["total_items"], 30)

        buf_fault = io.StringIO()
        with redirect_stdout(buf_fault):
            code_fault = cli_main(["fault-replay"])
        self.assertEqual(code_fault, 0)
        fault_json = json.loads(buf_fault.getvalue())
        self.assertTrue(fault_json["overall_passed"])

    def test_ephemeral_port_http_server_smoke(self) -> None:
        server, srv_vault = create_http_server("127.0.0.1", 0, db_path=":memory:")
        thread = threading.Thread(target=lambda: server.serve_forever(poll_interval=0.01), daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}/healthz"
            with urllib.request.urlopen(url, timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["status"], "ok")
                self.assertEqual(data["active_version"], "v0000")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
            srv_vault.close()


if __name__ == "__main__":
    unittest.main()
