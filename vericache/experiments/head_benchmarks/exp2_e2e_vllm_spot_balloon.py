#!/usr/bin/env python3
"""Exp 2-E2E: Live 2-Node Dual-NUMA vLLM v1 + Qwen3-8B Spot SIGKILL & Live Serving Continuity.

Launches two real vLLM 0.34.0 + Qwen3-8B servers (Node 0 on GPU 0/NUMA 0/mlx5_1, Node 1 on
GPU 6/NUMA 1/mlx5_4) via `ClusterContext`, replays real FAST'25 requests continuously, and at
`kill_at_s` sends `SIGKILL` to Node 1's vLLM + KV daemon (simulating Spot preemption).

Captures per-request timestamped TTFT, E2E latency, HTTP errors, and 1-second binned time-series
for surviving Node 0 before, during, and after the Spot kill across:
  - vericache (microsecond QP-reset recovery, zero Node 0 stall/error cascade)
  - mooncake_native (2026 HEAD: 10s lease + 30s ClientLivenessRecord offline window)
  - lmcache_mp (2026 HEAD MP gRPC server)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import pathlib
import signal
import sys
import time
from types import SimpleNamespace
from typing import Any

import aiohttp
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "e2e_vllm"))

from replayer import scrape_vllm_metrics, send_streaming_completion  # noqa: E402
from run_e2e import ClusterContext  # noqa: E402
from trace_tokens import build_safe_vocab, prepare_trace_requests  # noqa: E402


async def run_spot_e2e_for_system(
    *,
    system: str,
    cluster: ClusterContext,
    reqs: list[dict[str, Any]],
    served_model: str,
    concurrency: int,
    kill_at_s: float,
    total_s: float,
    out_dir: pathlib.Path,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    req_log = out_dir / f"{system}_requests.jsonl"
    ts_log = out_dir / f"{system}_timeseries_1s.jsonl"

    t0 = time.perf_counter()
    node1_killed = False
    kill_wall_s: float | None = None
    next_idx = 0
    records: list[dict[str, Any]] = []
    sem = asyncio.Semaphore(concurrency)

    def kill_node1_spot() -> None:
        nonlocal node1_killed, kill_wall_s
        if node1_killed:
            return
        node1_killed = True
        kill_wall_s = time.perf_counter() - t0
        print(f"[e2e_spot] t={kill_wall_s:.2f}s SIGKILL Node 1 ({system})!", flush=True)
        # Kill Node 1 vLLM process immediately with SIGKILL (no graceful shutdown!)
        if len(cluster.vllm_procs) > 1 and cluster.vllm_procs[1].poll() is None:
            try:
                os.killpg(os.getpgid(cluster.vllm_procs[1].pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
        # For mooncake_native / lmcache_mp, also SIGKILL Node 1's local KV daemon (last spawned aux proc for node1)
        for p in list(cluster.aux_procs):
            if p.poll() is not None:
                continue
            try:
                cmdline = " ".join(pathlib.Path(f"/proc/{p.pid}/cmdline").read_text().split("\x00"))
            except OSError:
                cmdline = ""
            if "node1" in cmdline or (cluster.args.rdma_dev_node1 in cmdline and cluster.args.rdma_dev_node0 not in cmdline):
                try:
                    os.killpg(os.getpgid(p.pid), signal.SIGKILL)
                except ProcessLookupError:
                    pass

    async def fire_one(session: aiohttp.ClientSession, req_idx: int) -> None:
        req = reqs[req_idx % len(reqs)]
        # Before kill: 50/50 load across Node 0 & Node 1 so cross-node peer traffic is active;
        # After kill: failover all new traffic to surviving Node 0!
        target_nid = 0 if node1_killed else (req_idx & 1)
        url = cluster.url0 if target_nid == 0 else cluster.url1
        t_rel = time.perf_counter() - t0
        async with sem:
            res = await send_streaming_completion(
                session,
                url,
                served_model,
                req,
                target_nid,
                temperature=0.0,
                ignore_eos=True,
                timeout_s=60.0,
            )
        t_done = time.perf_counter() - t0
        rec = {
            "req_idx": req_idx,
            "node_id": target_nid,
            "t_start_s": round(t_rel, 3),
            "t_done_s": round(t_done, 3),
            "post_kill": node1_killed and (t_rel >= (kill_wall_s or 1e9)),
            "ttft_ms": res.get("ttft_ms"),
            "e2e_ms": res.get("e2e_ms"),
            "error": res.get("error"),
        }
        records.append(rec)

    connector = aiohttp.TCPConnector(limit=concurrency * 2)
    async with aiohttp.ClientSession(connector=connector) as session:
        m_before = await scrape_vllm_metrics(session, cluster.url0)
        tasks: set[asyncio.Task[None]] = set()
        while (time.perf_counter() - t0) < total_s:
            elapsed = time.perf_counter() - t0
            if not node1_killed and elapsed >= kill_at_s:
                kill_node1_spot()
            while len(tasks) < concurrency and (time.perf_counter() - t0) < total_s:
                t = asyncio.create_task(fire_one(session, next_idx))
                tasks.add(t)
                t.add_done_callback(tasks.discard)
                next_idx += 1
            await asyncio.sleep(0.05)
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        m_after = await scrape_vllm_metrics(session, cluster.url0)

    with req_log.open("w", encoding="utf-8") as f:
        for r in sorted(records, key=lambda x: x["t_start_s"]):
            f.write(json.dumps(r) + "\n")

    # Aggregate 1s time-series on surviving Node 0
    max_sec = int(total_s) + 5
    with ts_log.open("w", encoding="utf-8") as f:
        for sec in range(max_sec):
            bucket = [r for r in records if r["node_id"] == 0 and sec <= r["t_done_s"] < sec + 1]
            ok = [r for r in bucket if not r["error"] and r["ttft_ms"] is not None]
            errs = [r for r in bucket if r["error"]]
            p50 = float(np.percentile([r["ttft_ms"] for r in ok], 50)) if ok else 0.0
            p99 = float(np.percentile([r["ttft_ms"] for r in ok], 99)) if ok else 0.0
            f.write(
                json.dumps(
                    {
                        "t_s": sec,
                        "node0_ok": len(ok),
                        "node0_err": len(errs),
                        "node0_ttft_p50_ms": round(p50, 1),
                        "node0_ttft_p99_ms": round(p99, 1),
                    }
                )
                + "\n"
            )

    n0_pre = [r for r in records if r["node_id"] == 0 and not r["post_kill"] and not r["error"] and r["ttft_ms"]]
    n0_post = [r for r in records if r["node_id"] == 0 and r["post_kill"] and not r["error"] and r["ttft_ms"]]
    n0_post_err = [r for r in records if r["node_id"] == 0 and r["post_kill"] and r["error"]]

    return {
        "system": system,
        "suite": "exp2_e2e_vllm_spot",
        "kill_at_s": kill_wall_s,
        "total_s": total_s,
        "node0_pre_ok": len(n0_pre),
        "node0_pre_ttft_p50_ms": float(np.percentile([r["ttft_ms"] for r in n0_pre], 50)) if n0_pre else 0.0,
        "node0_pre_ttft_p99_ms": float(np.percentile([r["ttft_ms"] for r in n0_pre], 99)) if n0_pre else 0.0,
        "node0_post_ok": len(n0_post),
        "node0_post_err": len(n0_post_err),
        "node0_post_ttft_p50_ms": float(np.percentile([r["ttft_ms"] for r in n0_post], 50)) if n0_post else 0.0,
        "node0_post_ttft_p99_ms": float(np.percentile([r["ttft_ms"] for r in n0_post], 99)) if n0_post else 0.0,
        "node0_metrics_before": m_before,
        "node0_metrics_after": m_after,
        "requests_log": str(req_log),
        "timeseries_log": str(ts_log),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Exp 2-E2E: Live vLLM Qwen3-8B Spot SIGKILL Continuity")
    ap.add_argument("--systems", nargs="+", default=["vericache", "mooncake_native", "lmcache_mp"])
    ap.add_argument("--model-path", default="/data/nvme2/lvjf/models/Qwen3-8B")
    ap.add_argument("--trace-path", type=pathlib.Path, default=pathlib.Path("/data/nvme2/lvjf/data/toolagent_high_density_4k.jsonl"))
    ap.add_argument("--dram-gb-per-node", type=float, default=16.0)
    ap.add_argument("--nvme-gb-per-node", type=float, default=0.0)
    ap.add_argument("--gpu-kv-gb-per-node", type=float, default=16.0)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--kill-at-s", type=float, default=45.0)
    ap.add_argument("--total-s", type=float, default=120.0)
    ap.add_argument("--rdma-dev-node0", default="mlx5_1")
    ap.add_argument("--rdma-dev-node1", default="mlx5_4")
    ap.add_argument("--rdma-ip-node0", default="127.0.0.1")
    ap.add_argument("--rdma-ip-node1", default="127.0.0.1")
    ap.add_argument("--nvme-dir-node0", default="/data/nvme0/lvjf/exp2e2e-nvme-n0")
    ap.add_argument("--nvme-dir-node1", default="/data/nvme2/lvjf/exp2e2e-nvme-n1")
    ap.add_argument("--out-dir", type=pathlib.Path, default=ROOT / "experiments/results/exp2_e2e_vllm_spot")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    vocab = build_safe_vocab(args.model_path)
    reqs, _stats = prepare_trace_requests(
        args.trace_path,
        vocab,
        max_requests=600,
        tokens_per_hash_id=512,
        max_input_tokens=32256,
        min_output_tokens=16,
        max_output_tokens=64,
    )
    print(f"[e2e_spot] Prepared {len(reqs)} Qwen3-8B requests from {args.trace_path}", flush=True)

    summary_jsonl = args.out_dir / "results.jsonl"
    for system in args.systems:
        cluster_args = SimpleNamespace(
            model_path=args.model_path,
            served_model_name="qwen3-8b",
            block_size=16,
            max_model_len=32768,
            max_num_seqs=64,
            enforce_eager=False,
            gpu_kv_gb_per_node=args.gpu_kv_gb_per_node,
            vericache_hbm_gb_per_node=0.5,
            vericache_lazy_offload=False,
            vericache_store_chunk_size=64,
            vericache_store_direct_dram=True,
            dram_gb_per_node=args.dram_gb_per_node,
            nvme_gb_per_node=args.nvme_gb_per_node,
            lmcache_chunk_size=256,
            lmcache_evict_watermark=0.80,
            lmcache_p2p=True,
            mooncake_lease_ttl_ms=10000,
            numa_node0=0,
            numa_node1=1,
            cuda_dev_node0=0,
            cuda_dev_node1=1,
            rdma_dev_node0=args.rdma_dev_node0,
            rdma_dev_node1=args.rdma_dev_node1,
            rdma_ip_node0=args.rdma_ip_node0,
            rdma_ip_node1=args.rdma_ip_node1,
            rdma_gid_index=3,
            nvme_dir_node0=args.nvme_dir_node0,
            nvme_dir_node1=args.nvme_dir_node1,
            startup_timeout_s=240.0,
        )
        cluster = ClusterContext(system, cluster_args, args.out_dir / f"logs_{system}")
        try:
            cluster.start()
            res = asyncio.run(
                run_spot_e2e_for_system(
                    system=system,
                    cluster=cluster,
                    reqs=reqs,
                    served_model="qwen3-8b",
                    concurrency=args.concurrency,
                    kill_at_s=args.kill_at_s,
                    total_s=args.total_s,
                    out_dir=args.out_dir,
                )
            )
            print(json.dumps(res, indent=2), flush=True)
            with summary_jsonl.open("a") as f:
                f.write(json.dumps(res) + "\n")
        finally:
            cluster.stop()


if __name__ == "__main__":
    main()
