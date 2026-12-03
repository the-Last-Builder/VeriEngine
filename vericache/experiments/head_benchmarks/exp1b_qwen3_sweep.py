#!/usr/bin/env python3
"""Exp 1B (Calibrated): Focused Live 2-Node vLLM v1 + Qwen3-8B High-Churn Conversation Replay.

Instead of spending 3.5h sweeping a flat plateau on toolagent, runs a focused tight-DRAM
comparison on `conversation_trace.jsonl` (multi-turn chat where admission failures directly
destroy Turn 2+ hits) comparing:
  - baseline (pure GPU prefix caching)
  - vericache (0s TTL overhang, 98% usable DRAM)
  - mooncake_native (2026 HEAD, official 10s lease TTL + real `batch_is_exist`)
  - lmcache_mp (2026 HEAD MP gRPC server, default 0.80 watermark)
"""

from __future__ import annotations

import argparse
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
RUN_E2E = ROOT / "experiments" / "e2e_vllm" / "run_e2e.py"


def main() -> None:
    ap = argparse.ArgumentParser(description="Exp 1B: Qwen3-8B Focused Tight-DRAM Conversation E2E")
    ap.add_argument("--model-path", default="/data/nvme2/lvjf/models/Qwen3-8B")
    ap.add_argument("--dram-points", nargs="+", type=float, default=[16.0])
    ap.add_argument("--nvme-gb-per-node", type=float, default=0.0, help="0.0 isolates pure DRAM+RDMA pressure; set >0 for 4-tier")
    ap.add_argument("--gpu-kv-gb-per-node", type=float, default=16.0)
    ap.add_argument("--max-requests", type=int, default=1500)
    ap.add_argument("--systems", nargs="+", default=["baseline", "vericache", "mooncake_native", "lmcache_mp"])
    ap.add_argument("--qps", type=float, default=0.0, help="0.0 = closed-loop concurrency 64")
    ap.add_argument("--rdma-dev-node0", default="mlx5_1")
    ap.add_argument("--rdma-dev-node1", default="mlx5_4")
    ap.add_argument("--rdma-ip-node0", default="127.0.0.1")
    ap.add_argument("--rdma-ip-node1", default="127.0.0.1")
    ap.add_argument("--nvme-dir-node0", default="/data/nvme0/lvjf/exp1b-nvme-n0")
    ap.add_argument("--nvme-dir-node1", default="/data/nvme2/lvjf/exp1b-nvme-n1")
    ap.add_argument("--mooncake-lease-ttl-ms", type=int, default=10000)
    ap.add_argument("--run-prefix", default="exp1b_qwen3_8b_conv")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    for dram_gb in args.dram_points:
        run_id = f"{args.run_prefix}_dram{int(dram_gb)}g_nvme{int(args.nvme_gb_per_node)}g"
        cmd = [
            sys.executable,
            str(RUN_E2E),
            "--systems",
            *args.systems,
            "--traces",
            "conversation",
            "--start-index",
            "0",
            "--max-requests",
            str(args.max_requests),
            "--qps-list",
            str(args.qps),
            "--model-path",
            args.model_path,
            "--served-model-name",
            "qwen3-8b",
            "--max-input-tokens",
            "32256",
            "--max-model-len",
            "32768",
            "--max-num-seqs",
            "64",
            "--max-concurrency",
            "64",
            "--gpu-kv-gb-per-node",
            str(args.gpu_kv_gb_per_node),
            "--vericache-hbm-gb-per-node",
            "0.5",
            "--dram-gb-per-node",
            str(dram_gb),
            "--nvme-gb-per-node",
            str(args.nvme_gb_per_node),
            "--mooncake-lease-ttl-ms",
            str(args.mooncake_lease_ttl_ms),
            "--rdma-dev-node0",
            args.rdma_dev_node0,
            "--rdma-dev-node1",
            args.rdma_dev_node1,
            "--rdma-ip-node0",
            args.rdma_ip_node0,
            "--rdma-ip-node1",
            args.rdma_ip_node1,
            "--nvme-dir-node0",
            args.nvme_dir_node0,
            "--nvme-dir-node1",
            args.nvme_dir_node1,
            "--run-id",
            run_id,
            "--resume",
        ]
        print("[exp1b] CMD:", " ".join(cmd), flush=True)
        if not args.dry_run:
            subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
