"""Standard-library ThreadingHTTPServer JSON API for VLBI slot scheduling and ranking."""

from __future__ import annotations

import json
import os
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from vlbi_slot_ranker.dish_ingest.contracts import AntennaSlotCandidate
from vlbi_slot_ranker.obs_vault.contracts import (
    BatchPayloadMismatchError,
    OptimisticLockConflictError,
    VaultNotFoundError,
)
from vlbi_slot_ranker.obs_vault.service import ObsVaultStore
from vlbi_slot_ranker.slot_reconcile.service import SlotReconcileCoordinator

ROUTE_TABLE: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Liveness probe and active version status"},
    {"method": "GET", "path": "/routes", "summary": "List registered HTTP API routes"},
    {"method": "POST", "path": "/api/vlbi/slots", "summary": "Submit VLBI slot candidates for aligned update and Top-K ranking"},
    {"method": "GET", "path": "/api/vlbi/versions", "summary": "List schedule weight versions and active RFI quarantine"},
    {"method": "POST", "path": "/api/vlbi/rollback", "summary": "Atomically rollback active weights and RFI quarantine"},
    {"method": "GET", "path": "/api/vlbi/reconcile", "summary": "Retrieve reconciliation summary for latest or named batch_id"},
)


class VlbiApiApplication:
    """Transport-agnostic JSON request dispatcher backing the HTTP server and direct tests."""

    def __init__(self, vault: ObsVaultStore) -> None:
        self._vault = vault
        self._coordinator = SlotReconcileCoordinator(vault)

    @property
    def vault(self) -> ObsVaultStore:
        return self._vault

    @property
    def coordinator(self) -> SlotReconcileCoordinator:
        return self._coordinator

    def dispatch(
        self, method: str, path: str, *, body: dict[str, Any] | None = None, query: dict[str, list[str]] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        """Dispatch an API call and return (http_status_code, json_payload)."""
        norm_method = method.upper()
        parsed = urlparse(path)
        route_path = parsed.path.rstrip("/") or "/"
        query_params = query if query is not None else parse_qs(parsed.query)

        if norm_method == "GET" and route_path == "/healthz":
            return self._handle_healthz()
        if norm_method == "GET" and route_path == "/routes":
            return HTTPStatus.OK.value, {"routes": list(ROUTE_TABLE)}
        if norm_method == "POST" and route_path == "/api/vlbi/slots":
            return self._handle_post_slots(body or {})
        if norm_method == "GET" and route_path == "/api/vlbi/versions":
            return self._handle_get_versions()
        if norm_method == "POST" and route_path == "/api/vlbi/rollback":
            return self._handle_post_rollback(body or {})
        if norm_method == "GET" and route_path == "/api/vlbi/reconcile":
            batch_vals = query_params.get("batch_id")
            return self._handle_get_reconcile(batch_vals[0] if batch_vals else None)
        return HTTPStatus.NOT_FOUND.value, {"error": "route_not_found", "method": norm_method, "path": route_path}

    def _handle_healthz(self) -> tuple[int, dict[str, Any]]:
        active = self._vault.get_active_version()
        return HTTPStatus.OK.value, {
            "status": "ok", "service": "vlbi_slot_ranker", "active_version": active.version_id,
            "step_index": active.step_index, "active_quarantine_count": len(self._vault.list_active_quarantine()),
        }

    def _handle_post_slots(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        batch_id = str(payload.get("batch_id", "")).strip()
        raw_slots = payload.get("slots")
        if not batch_id:
            return HTTPStatus.BAD_REQUEST.value, {"error": "batch_id is required"}
        if not isinstance(raw_slots, list) or not raw_slots:
            return HTTPStatus.BAD_REQUEST.value, {"error": "slots must be a non-empty list"}
        try:
            candidates = [AntennaSlotCandidate.from_dict(item) for item in raw_slots]
        except (KeyError, TypeError, ValueError) as exc:
            return HTTPStatus.BAD_REQUEST.value, {"error": f"invalid slot payload: {exc}"}

        try:
            result = self._coordinator.process_schedule_batch(
                batch_id=batch_id,
                candidates=candidates,
                cutoff_ts=int(payload["cutoff_ts"]) if payload.get("cutoff_ts") is not None else None,
                micro_batch_size=int(payload.get("micro_batch_size", 8)),
                execution_mode=str(payload.get("execution_mode", "micro_batch")),
                expected_version=str(payload["expected_version"]) if payload.get("expected_version") is not None else None,
                top_k=int(payload.get("top_k", 10)),
                commit=bool(payload.get("commit", True)),
            )
        except OptimisticLockConflictError as exc:
            return HTTPStatus.CONFLICT.value, {
                "error": "optimistic_lock_conflict", "expected_version": exc.expected_version,
                "actual_version": exc.actual_version, "message": str(exc),
            }
        except BatchPayloadMismatchError as exc:
            return HTTPStatus.CONFLICT.value, {
                "error": "batch_payload_mismatch", "batch_id": exc.batch_id, "message": str(exc),
            }
        except ValueError as exc:
            return HTTPStatus.BAD_REQUEST.value, {"error": str(exc)}
        return HTTPStatus.OK.value, result.to_dict()

    def _handle_get_versions(self) -> tuple[int, dict[str, Any]]:
        active = self._vault.get_active_version()
        return HTTPStatus.OK.value, {
            "active_version": active.version_id,
            "versions": [v.to_dict() for v in self._vault.list_versions()],
            "active_quarantine": [q.to_dict() for q in self._vault.list_active_quarantine()],
        }

    def _handle_post_rollback(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        target_version = str(payload.get("target_version", "")).strip()
        if not target_version:
            return HTTPStatus.BAD_REQUEST.value, {"error": "target_version is required"}
        try:
            receipt = self._vault.rollback_to_version(target_version)
        except VaultNotFoundError as exc:
            return HTTPStatus.NOT_FOUND.value, {"error": str(exc)}
        return HTTPStatus.OK.value, {"rollback": receipt.to_dict()}

    def _handle_get_reconcile(self, batch_id: str | None) -> tuple[int, dict[str, Any]]:
        receipt = self._vault.get_commit_log(batch_id)
        if receipt is None:
            return HTTPStatus.NOT_FOUND.value, {"error": "reconcile_record_not_found", "batch_id": batch_id}
        return HTTPStatus.OK.value, {
            "batch_id": receipt.batch_id, "status": receipt.status, "base_version": receipt.base_version,
            "result_version": receipt.result_version, "active_version": receipt.active_version,
            "reconcile": receipt.reconcile_summary,
        }


class VlbiThreadingHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer carrying the VlbiApiApplication instance."""

    allow_reuse_address = True

    def __init__(self, server_address: tuple[str, int], app: VlbiApiApplication) -> None:
        self.api_app = app
        super().__init__(server_address, _VlbiRequestHandler)


class _VlbiRequestHandler(BaseHTTPRequestHandler):
    """JSON HTTP request handler delegating directly to VlbiApiApplication."""

    server: VlbiThreadingHTTPServer

    def log_message(self, format: str, *args: object) -> None:
        return

    def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _read_json_body(self) -> tuple[dict[str, Any] | None, str | None]:
        try:
            length = int(self.headers.get("Content-Length", "0").strip())
        except ValueError:
            return None, "invalid Content-Length header"
        if length <= 0:
            return {}, None
        try:
            parsed = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            return None, f"malformed JSON body: {exc}"
        return (parsed, None) if isinstance(parsed, dict) else (None, "JSON request body must be an object")

    def do_GET(self) -> None:
        code, payload = self.server.api_app.dispatch("GET", self.path)
        self._send_json(code, payload)

    def do_POST(self) -> None:
        body, err = self._read_json_body()
        if err is not None:
            self._send_json(HTTPStatus.BAD_REQUEST.value, {"error": err})
            return
        code, payload = self.server.api_app.dispatch("POST", self.path, body=body)
        self._send_json(code, payload)


def create_http_server(
    host: str = "127.0.0.1", port: int = 18492, *, db_path: str | Path | None = None,
) -> tuple[VlbiThreadingHTTPServer, ObsVaultStore]:
    """Instantiate a ThreadingHTTPServer bound to host:port and backed by SQLite WAL."""
    resolved_db = db_path if db_path is not None else os.environ.get("VLBI_DB_PATH", ":memory:")
    vault = ObsVaultStore(resolved_db)
    return VlbiThreadingHTTPServer((host, int(port)), VlbiApiApplication(vault)), vault


def serve_forever(host: str = "0.0.0.0", port: int = 18492, db_path: str | Path | None = None) -> None:
    """Run the VLBI slot ranker HTTP API until interrupted."""
    server, vault = create_http_server(host, port, db_path=db_path)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        vault.close()
