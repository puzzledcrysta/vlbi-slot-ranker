"""Command-line interface for VLBI observation slot ranking demos, benchmarks, and API server."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Sequence

from vlbi_slot_ranker.array_bench.service import ArrayBenchSuite, generate_vlbi_schedule_window
from vlbi_slot_ranker.http_api import serve_forever
from vlbi_slot_ranker.obs_vault.service import ObsVaultStore
from vlbi_slot_ranker.slot_reconcile.service import SlotReconcileCoordinator


def run_demo_payload() -> dict[str, object]:
    """Execute an end-to-end VLBI scheduling window demo and return structured metrics."""
    vault = ObsVaultStore(":memory:")
    try:
        coordinator = SlotReconcileCoordinator(vault)
        candidates = generate_vlbi_schedule_window(
            count=40,
            seed=1113,
            cutoff_ts=1760003600,
            tsys_offset=1e8,
            slew_offset=1e7,
            include_stowed=True,
            include_future=True,
            include_rfi_burst=True,
            include_sentinels=True,
        )
        result = coordinator.process_schedule_batch(
            batch_id="vlbi-demo-window-001",
            candidates=candidates,
            cutoff_ts=1760003600,
            micro_batch_size=6,
            pad_to_fixed_width=True,
            execution_mode="micro_batch",
            top_k=5,
            commit=True,
        )
        active = vault.get_active_version()
        return {
            "command": "demo",
            "active_version": active.version_id,
            "step_index": active.step_index,
            "ingest": result.ingest_report.to_dict(),
            "reconcile": result.reconcile_report.to_dict(),
            "commit": result.commit_receipt.to_dict() if result.commit_receipt else None,
            "top_k_allocations": [a.to_dict() for a in result.top_k_allocations],
            "proposal_priorities": [p.to_dict() for p in result.proposal_priorities[:5]],
        }
    finally:
        vault.close()


def run_bench_payload(items: int, batches: int) -> dict[str, object]:
    """Execute linear streaming memory benchmark and return metrics."""
    suite = ArrayBenchSuite()
    report = suite.run_streaming_memory_bench(total_items=items, batches=batches)
    return {
        "command": "bench",
        "metrics": report.to_dict(),
    }


def run_fault_replay_payload() -> tuple[int, dict[str, object]]:
    """Execute 5-mode parity replay, rollback dirty-state replay, and concurrency stress."""
    suite = ArrayBenchSuite()
    parity = suite.run_five_mode_parity_replay(count=64, seed=1113, top_k=8)
    fault = suite.run_fault_and_rollback_replay()
    stress = suite.run_concurrent_rollback_stress(workers=6, rounds=12)
    ok = parity.all_modes_bit_exact and parity.top_k_order_identical and fault.passed and stress.passed
    payload: dict[str, object] = {
        "command": "fault-replay",
        "overall_passed": ok,
        "five_mode_parity": parity.to_dict(),
        "fault_and_rollback": fault.to_dict(),
        "concurrent_rollback_stress": stress.to_dict(),
    }
    return (0 if ok else 1), payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m vlbi_slot_ranker.cli",
        description="VLBI radio interferometer antenna observation slot micro-batch ranking CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="Run end-to-end VLBI observation slot ranking demo")

    bench_p = sub.add_parser("bench", help="Run O(N) bounded-memory streaming throughput benchmark")
    bench_p.add_argument("--items", type=int, default=600, help="Total candidate slots to stream")
    bench_p.add_argument("--batches", type=int, default=30, help="Number of micro-batch commits")

    sub.add_parser(
        "fault-replay",
        help="Run 5-mode parity fuzzer and optimistic-lock/rollback dirty-state replay",
    )

    serve_p = sub.add_parser("serve", help="Start built-in ThreadingHTTPServer JSON API")
    serve_p.add_argument(
        "--host",
        default=os.environ.get("VLBI_HOST", "0.0.0.0"),
        help="Bind host address",
    )
    serve_p.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("VLBI_PORT", "18492")),
        help="Bind TCP port",
    )
    serve_p.add_argument(
        "--db",
        default=os.environ.get("VLBI_DB_PATH", ":memory:"),
        help="SQLite WAL vault database path",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        print(json.dumps(run_demo_payload(), ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    if args.command == "bench":
        print(
            json.dumps(
                run_bench_payload(args.items, args.batches),
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )
        )
        return 0
    if args.command == "fault-replay":
        code, payload = run_fault_replay_payload()
        print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
        return code
    if args.command == "serve":
        serve_forever(host=args.host, port=args.port, db_path=args.db)
        return 0

    parser.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
