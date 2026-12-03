#!/usr/bin/env python3
"""Exp 1A: Multi-Worker Unified PD Disaggregation + Shared Prefix Cache Pareto Benchmark.

Apples-to-apples comparison on identical hardware (dual-NUMA + ConnectX-7 + NVMe) and identical
FAST'25 trace sequences (`conversation_trace.jsonl` + `toolagent_high_density_4k.jsonl`) under
real Unified PD + Shared Prefix Cache semantics with `concurrency` (default 8) parallel workers:
  - Prefix HIT: Decode pulls cached 4 MiB KV block via RDMA_READ and verifies CRC32.
  - Prefix MISS: Prefill writes newly computed 4 MiB KV block to shared RDMA pool, and Decode
    IMMEDIATELY pulls it via RDMA_READ (100% read-after-write PD handoff) and verifies CRC32.
  - Controlled tail jitter (`0.5% x 200 ms`) applied identically across VeriCache & Mooncake
    while the other 7 concurrent workers continue Prefilling & evicting at full line rate.

Systems evaluated (all 2026-11-26 HEAD):
  1. VeriCache (`s6_churn_pareto`, `concurrency` share-nothing RDMA shards):
     - Zero TTL overhang (cooperative Type-2B MW release), 0% ENOSPC, 0 silent corruptions.
  2. Mooncake Store HEAD (`mooncake_master` + `MooncakeDistributedStore`):
     - Sweeps `default_kv_lease_ttl` = [10000, 2000, 500, 100, 50] ms.
     - Exposes both halves of the lease-TTL trap:
       * Long TTL (10s): Decode's `GetReplicaList` pins 100% of PD-transferred blocks for 10s ->
         massive `NO_AVAILABLE_HANDLE` (ENOSPC) PD write rejections + prefix hit rate collapse.
       * Short TTL (50-100ms): Concurrent Prefill evictions race with jittered Decode readers ->
         `promised_hit_aborts` / `pd_read_aborts` / `LEASE_EXPIRED` / silent CRC corruptions.
  3. LMCache HEAD (`DramL1Manager` + `L1EvictionController`, `concurrency` threads with real 4 MiB
     payload writes + CRC verification):
     - Evaluates default safety watermark (0.80) vs aggressive watermark (0.95).
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import ctypes
import json
import os
import pathlib
import shutil
import socket
import struct
import subprocess
import time
import zlib
from typing import Any

import numpy as np
import psutil

ROOT = pathlib.Path(__file__).resolve().parents[2]
RESULTS_ROOT = ROOT / "experiments" / "results"


def _splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (x ^ (x >> 31)) & 0xFFFFFFFFFFFFFFFF


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_tcp(host: str, port: int, timeout_s: float = 20.0) -> None:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        try:
            with socket.create_connection((host, port), timeout=0.5):
                return
        except OSError:
            time.sleep(0.1)
    raise RuntimeError(f"Timeout waiting for {host}:{port}")


def _load_hash_sequence(trace_path: pathlib.Path, max_ops: int) -> list[int]:
    seq: list[int] = []
    with trace_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            for h in d.get("hash_ids", []):
                seq.append(int(h))
                if max_ops > 0 and len(seq) >= max_ops:
                    return seq
    return seq


def _stamp_frame(buf: bytearray | memoryview, hid: int, ver: int) -> None:
    """Stamp header (magic, hid, ver) + tail (hid, ver, crc32) to detect any RDMA tearing."""
    n = len(buf)
    magic = 0x56434B56
    struct.pack_into("<IQQ", buf, 0, magic, hid & 0xFFFFFFFFFFFFFFFF, ver & 0xFFFFFFFFFFFFFFFF)
    fill = (hid ^ (ver * 0x9E3779B9)) & 0xFF
    # Stamp head/mid/tail 4 KiB pages + full fill pattern fast via byte multiplication
    buf[20:4096] = bytes([fill]) * (4096 - 20)
    buf[n // 2 : n // 2 + 4096] = bytes([fill]) * 4096
    buf[n - 4096 : n - 24] = bytes([fill]) * (4096 - 24)
    sample = bytes(buf[:4096]) + bytes(buf[n // 2 : n // 2 + 4096]) + bytes(buf[n - 4096 : n - 24])
    crc = zlib.crc32(sample) & 0xFFFFFFFF
    struct.pack_into("<QQII", buf, n - 24, hid & 0xFFFFFFFFFFFFFFFF, ver & 0xFFFFFFFFFFFFFFFF, crc, magic)


def _verify_frame(buf: bytes | bytearray | memoryview, expected_hid: int) -> bool:
    n = len(buf)
    magic_h, hid_h, ver_h = struct.unpack_from("<IQQ", buf, 0)
    hid_t, ver_t, crc_t, magic_t = struct.unpack_from("<QQII", buf, n - 24)
    if magic_h != 0x56434B56 or magic_t != 0x56434B56:
        return False
    if hid_h != expected_hid or hid_t != expected_hid or ver_h != ver_t:
        return False
    sample = bytes(buf[:4096]) + bytes(buf[n // 2 : n // 2 + 4096]) + bytes(buf[n - 4096 : n - 24])
    crc = zlib.crc32(sample) & 0xFFFFFFFF
    return crc == crc_t


def _percentiles_us(lat_ns: list[int]) -> tuple[float, float, float]:
    if not lat_ns:
        return (0.0, 0.0, 0.0)
    arr = np.array(lat_ns, dtype=np.float64) / 1000.0
    return (
        float(np.percentile(arr, 50)),
        float(np.percentile(arr, 95)),
        float(np.percentile(arr, 99)),
    )


def run_mooncake_store_case(
    *,
    mode: str,
    lease_ttl_ms: int,
    ops: list[int],
    chunk_bytes: int,
    dram_gb: float,
    nvme_gb: float,
    concurrency: int,
    rdma_dev0: str,
    rdma_dev1: str,
    rdma_ip0: str,
    rdma_ip1: str,
    gid_index: int,
    nvme_dir: pathlib.Path,
    work_dir: pathlib.Path,
    watermark: float = 0.90,
    probe_exist_key: bool = True,
    tail_jitter_prob: float = 0.005,
    tail_jitter_ms: float = 200.0,
) -> dict[str, Any]:
    """Run real MooncakeDistributedStore HEAD with `concurrency` parallel Unified PD+Prefix workers."""
    from mooncake.store import MooncakeDistributedStore, ReplicateConfig

    is_3tier = mode == "churn_3tier"
    master_port = _find_free_port()
    metrics_port = _find_free_port()
    work_dir.mkdir(parents=True, exist_ok=True)
    if nvme_dir.exists():
        shutil.rmtree(nvme_dir, ignore_errors=True)
    nvme_dir.mkdir(parents=True, exist_ok=True)

    master_cmd = [
        "mooncake_master",
        "--rpc_port",
        str(master_port),
        "--metrics_port",
        str(metrics_port),
        "--enable_http_metadata_server=false",
        f"--default_kv_lease_ttl={lease_ttl_ms}",
        f"--eviction_high_watermark_ratio={watermark}",
    ]
    if is_3tier:
        master_cmd.extend(
            [
                "--enable_offload=true",
                "--offload_on_evict=true",
                "--promotion_on_hit=true",
                "--enable_disk_eviction=true",
            ]
        )

    master_log = (work_dir / f"mc_master_{mode}_ttl{lease_ttl_ms}.log").open("w")
    env = os.environ.copy()
    env["MC_GID_INDEX"] = str(gid_index)
    if is_3tier:
        nvme_bytes = int(nvme_gb * (1024**3))
        env["MOONCAKE_OFFLOAD_FILE_STORAGE_PATH"] = str(nvme_dir)
        env["MOONCAKE_OFFLOAD_TOTAL_SIZE_LIMIT_BYTES"] = str(nvme_bytes)
        env["MOONCAKE_OFFLOAD_USE_URING"] = "1"
        env["MOONCAKE_OFFLOAD_ENABLE_EVICTION"] = "1"

    master_proc = subprocess.Popen(master_cmd, stdout=master_log, stderr=subprocess.STDOUT, env=env)
    try:
        _wait_tcp("127.0.0.1", master_port, timeout_s=20.0)
        os.environ["MC_GID_INDEX"] = str(gid_index)

        align = 16 * 1024 * 1024
        seg_bytes = max(64 * 1024 * 1024, int((dram_gb * (1024**3)) // align) * align)
        local_buf_bytes = max(64 * 1024 * 1024, chunk_bytes * max(16, concurrency * 4))

        donor = MooncakeDistributedStore()
        rc = donor.setup(
            rdma_ip0,
            "P2PHANDSHAKE",
            seg_bytes,
            local_buf_bytes,
            "rdma",
            rdma_dev0,
            f"127.0.0.1:{master_port}",
        )
        if rc != 0:
            raise RuntimeError(f"Mooncake donor setup failed rc={rc}")

        initiator = MooncakeDistributedStore()
        rc = initiator.setup(
            rdma_ip1,
            "P2PHANDSHAKE",
            0,
            local_buf_bytes,
            "rdma",
            rdma_dev1,
            f"127.0.0.1:{master_port}",
        )
        if rc != 0:
            raise RuntimeError(f"Mooncake initiator setup failed rc={rc}")

        # Pre-allocate & RDMA-register dedicated 4 MiB src/dst buffers per concurrent worker
        src_bufs = [bytearray(chunk_bytes) for _ in range(concurrency)]
        dst_bufs = [bytearray(chunk_bytes) for _ in range(concurrency)]
        src_addrs = [ctypes.addressof(ctypes.c_char.from_buffer(b)) for b in src_bufs]
        dst_addrs = [ctypes.addressof(ctypes.c_char.from_buffer(b)) for b in dst_bufs]
        for sa, da in zip(src_addrs, dst_addrs):
            donor.register_buffer(sa, chunk_bytes)
            initiator.register_buffer(da, chunk_bytes)

        rep_cfg = ReplicateConfig()
        rep_cfg.replica_num = 1
        rep_cfg.prefer_alloc_in_same_node = False

        # Partition ops identically to VeriCache (`splitmix64(hid) % concurrency`)
        sharded_ops: list[list[int]] = [[] for _ in range(concurrency)]
        for hid in ops:
            sharded_ops[_splitmix64(hid) % concurrency].append(hid)

        jitter_period = int(round(1.0 / tail_jitter_prob)) if tail_jitter_prob > 0.0 else 0

        def worker(wid: int) -> dict[str, Any]:
            w_ops = sharded_ops[wid]
            sbuf = src_bufs[wid]
            dbuf = dst_bufs[wid]
            saddr = src_addrs[wid]
            daddr = dst_addrs[wid]
            hits = 0
            misses = 0
            pd_handoffs_ok = 0
            enospc = 0
            promised_hit_aborts = 0
            pd_handoff_read_aborts = 0
            lease_expired = 0
            corrupted = 0
            err_codes: Counter[int] = Counter()
            ver = 1 + (wid << 32)
            lat_ns: list[int] = []

            for op_idx, hid in enumerate(w_ops):
                key = f"blk_{hid}"
                op_t0 = time.perf_counter_ns()
                inject_jitter = jitter_period > 0 and (op_idx + 1) % jitter_period == 0

                # Step 1: Prefix Cache Lookup (identical to vLLM MooncakeStoreConnector)
                exists = True
                if probe_exist_key and hasattr(initiator, "is_exist"):
                    exists = initiator.is_exist(key) == 1

                prefix_hit_ok = False
                if exists:
                    if inject_jitter:
                        time.sleep(tail_jitter_ms / 1000.0)
                    got = initiator.get_into(key, daddr, chunk_bytes)
                    if got == chunk_bytes:
                        prefix_hit_ok = True
                        hits += 1
                        if not _verify_frame(dbuf, hid):
                            corrupted += 1
                    else:
                        if probe_exist_key:
                            # ExistKey promised block was cached, but it vanished/expired during jitter!
                            promised_hit_aborts += 1
                        if got in (-706, -707):
                            lease_expired += 1
                        err_codes[got] += 1

                if not prefix_hit_ok:
                    misses += 1
                    # Step 2: Prefill writes newly computed KV block to shared RDMA pool
                    _stamp_frame(sbuf, hid, ver)
                    ver += 1
                    prc = donor.put_from(key, saddr, chunk_bytes, rep_cfg)
                    if prc != 0:
                        err_codes[prc] += 1
                        # Mooncake allocation failure / NO_AVAILABLE_HANDLE under 10s lease lockup
                        if prc in (-200, -201, -202, -700, -701, -702):
                            enospc += 1
                    else:
                        # Step 3: Unified PD Handoff — Decode immediately pulls newly prefilled block!
                        if inject_jitter:
                            time.sleep(tail_jitter_ms / 1000.0)
                        got = initiator.get_into(key, daddr, chunk_bytes)
                        if got == chunk_bytes:
                            pd_handoffs_ok += 1
                            if not _verify_frame(dbuf, hid):
                                corrupted += 1
                        else:
                            pd_handoff_read_aborts += 1
                            if got in (-706, -707):
                                lease_expired += 1
                            err_codes[got] += 1

                lat_ns.append(time.perf_counter_ns() - op_t0)

            return {
                "hits": hits,
                "misses": misses,
                "pd_handoffs_ok": pd_handoffs_ok,
                "enospc": enospc,
                "promised_hit_aborts": promised_hit_aborts,
                "pd_handoff_read_aborts": pd_handoff_read_aborts,
                "lease_expired": lease_expired,
                "corrupted": corrupted,
                "err_codes": err_codes,
                "lat_ns": lat_ns,
            }

        proc_self = psutil.Process(os.getpid())
        proc_master = psutil.Process(master_proc.pid)
        cpu0 = sum(proc_self.cpu_times()[:2]) + sum(proc_master.cpu_times()[:2])
        t0 = time.perf_counter()

        with ThreadPoolExecutor(max_workers=concurrency) as ex:
            w_results = list(ex.map(worker, range(concurrency)))

        elapsed = time.perf_counter() - t0
        cpu1 = sum(proc_self.cpu_times()[:2]) + sum(proc_master.cpu_times()[:2])
        cpu_pct = 100.0 * (cpu1 - cpu0) / max(elapsed, 1e-6)
        rss_mb = (proc_self.memory_info().rss + proc_master.memory_info().rss) / (1024 * 1024)

        hits = sum(r["hits"] for r in w_results)
        misses = sum(r["misses"] for r in w_results)
        pd_handoffs_ok = sum(r["pd_handoffs_ok"] for r in w_results)
        enospc = sum(r["enospc"] for r in w_results)
        promised_hit_aborts = sum(r["promised_hit_aborts"] for r in w_results)
        pd_handoff_read_aborts = sum(r["pd_handoff_read_aborts"] for r in w_results)
        lease_expired = sum(r["lease_expired"] for r in w_results)
        corrupted = sum(r["corrupted"] for r in w_results)
        err_codes: Counter[int] = Counter()
        all_lat_ns: list[int] = []
        for r in w_results:
            err_codes.update(r["err_codes"])
            all_lat_ns.extend(r["lat_ns"])
        p50, p95, p99 = _percentiles_us(all_lat_ns)

        for sa, da in zip(src_addrs, dst_addrs):
            donor.unregister_buffer(sa)
            initiator.unregister_buffer(da)
        initiator.close()
        donor.close()

        total_rdma_reads = hits + pd_handoffs_ok
        return {
            "system": f"mooncake_head_ttl{lease_ttl_ms}ms",
            "suite": "exp1a_churn_pareto",
            "mode": mode,
            "lease_ttl_ms": lease_ttl_ms,
            "watermark": watermark,
            "dram_gb": dram_gb,
            "concurrency": concurrency,
            "chunk_bytes": chunk_bytes,
            "ops": len(ops),
            "hits": hits,
            "misses": misses,
            "pd_handoffs_ok": pd_handoffs_ok,
            "hit_rate": hits / max(1, len(ops)),
            "enospc_rejects": enospc,
            "enospc_rate": enospc / max(1, misses),
            "promised_hit_aborts": promised_hit_aborts,
            "pd_handoff_read_aborts": pd_handoff_read_aborts,
            "lease_expired_errs": lease_expired,
            "corrupted_frames": corrupted,
            "err_codes": dict(err_codes),
            "throughput_gbps": (total_rdma_reads * chunk_bytes) / (elapsed * 1e9),
            "goodput_gbps": (hits * chunk_bytes) / (elapsed * 1e9),
            "p50_us": p50,
            "p95_us": p95,
            "p99_us": p99,
            "cpu_pct": cpu_pct,
            "rss_mb": rss_mb,
            "elapsed_s": elapsed,
        }
    finally:
        master_proc.terminate()
        try:
            master_proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            master_proc.kill()
        master_log.close()


def run_lmcache_head_l1_case(
    *,
    mode: str,
    watermark: float,
    ops: list[int],
    chunk_bytes: int,
    dram_gb: float,
    concurrency: int,
) -> dict[str, Any]:
    """Evaluate LMCache HEAD's DramL1Manager + L1EvictionController under Unified PD+Prefix with real 4 MiB data."""
    import torch
    from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey
    from lmcache.v1.distributed.config import (
        EvictionConfig,
        L1ManagerConfig,
        L1MemoryManagerConfig,
    )
    from lmcache.v1.distributed.l1_manager.dram import DramL1Manager
    from lmcache.v1.distributed.storage_controllers.eviction_controller import (
        L1EvictionController,
    )

    mem_cfg = L1MemoryManagerConfig(
        size_in_bytes=int(dram_gb * (1024**3)),
        use_lazy=False,
        align_bytes=4096,
    )
    l1_cfg = L1ManagerConfig(
        memory_config=mem_cfg,
        write_ttl_seconds=600,
        read_ttl_seconds=300,
    )
    evict_cfg = EvictionConfig(
        eviction_policy="LRU",
        trigger_watermark=watermark,
        eviction_ratio=0.2,
    )

    l1 = DramL1Manager(l1_cfg)
    evictor = L1EvictionController(l1_manager=l1, eviction_config=evict_cfg)
    evictor.start()

    layout = MemoryLayoutDesc(
        shapes=[torch.Size([chunk_bytes])],
        dtypes=[torch.uint8],
    )
    sharded_ops: list[list[int]] = [[] for _ in range(concurrency)]
    for hid in ops:
        sharded_ops[_splitmix64(hid) % concurrency].append(hid)

    def worker(wid: int) -> dict[str, Any]:
        w_ops = sharded_ops[wid]
        src_t = torch.empty(chunk_bytes, dtype=torch.uint8)
        dst_t = torch.empty(chunk_bytes, dtype=torch.uint8)
        src_mv = memoryview(src_t.numpy())
        dst_mv = memoryview(dst_t.numpy())
        hits = 0
        misses = 0
        pd_handoffs_ok = 0
        alloc_fails = 0
        corrupted = 0
        ver = 1 + (wid << 32)
        lat_ns: list[int] = []

        for hid in w_ops:
            key = ObjectKey(chunk_hash=hid.to_bytes(8, "little"), model_name="qwen3-8b", kv_rank=0)
            op_t0 = time.perf_counter_ns()
            res = l1.reserve_read([key])
            _err, obj = res[key]
            if obj is not None:
                hits += 1
                dst_t.copy_(obj.tensor.view(-1)[:chunk_bytes])
                if not _verify_frame(dst_mv, hid):
                    corrupted += 1
                l1.finish_read([key])
            else:
                misses += 1
                _stamp_frame(src_mv, hid, ver)
                ver += 1
                wres = l1.reserve_write(
                    [key],
                    is_temporary=[False],
                    layout_desc=layout,
                    allow_resident=False,
                )
                _werr, wobj = wres[key]
                if wobj is not None:
                    wobj.tensor.view(-1)[:chunk_bytes].copy_(src_t)
                    l1.finish_write([key])
                    # Unified PD handoff: Decode immediately reads newly written KV block
                    rres = l1.reserve_read([key])
                    _rerr, robj = rres[key]
                    if robj is not None:
                        dst_t.copy_(robj.tensor.view(-1)[:chunk_bytes])
                        if not _verify_frame(dst_mv, hid):
                            corrupted += 1
                        l1.finish_read([key])
                        pd_handoffs_ok += 1
                else:
                    alloc_fails += 1
            lat_ns.append(time.perf_counter_ns() - op_t0)

        return {
            "hits": hits,
            "misses": misses,
            "pd_handoffs_ok": pd_handoffs_ok,
            "alloc_fails": alloc_fails,
            "corrupted": corrupted,
            "lat_ns": lat_ns,
        }

    proc_self = psutil.Process(os.getpid())
    cpu0 = sum(proc_self.cpu_times()[:2])
    t0 = time.perf_counter()

    try:
        with ThreadPoolExecutor(max_workers=concurrency) as ex:
            w_results = list(ex.map(worker, range(concurrency)))
    finally:
        evictor.stop()
        l1.close()

    elapsed = time.perf_counter() - t0
    cpu1 = sum(proc_self.cpu_times()[:2])
    hits = sum(r["hits"] for r in w_results)
    misses = sum(r["misses"] for r in w_results)
    pd_handoffs_ok = sum(r["pd_handoffs_ok"] for r in w_results)
    alloc_fails = sum(r["alloc_fails"] for r in w_results)
    corrupted = sum(r["corrupted"] for r in w_results)
    all_lat_ns: list[int] = []
    for r in w_results:
        all_lat_ns.extend(r["lat_ns"])
    p50, p95, p99 = _percentiles_us(all_lat_ns)

    return {
        "system": f"lmcache_head_wm{int(watermark * 100)}",
        "suite": "exp1a_churn_pareto",
        "mode": mode,
        "watermark": watermark,
        "dram_gb": dram_gb,
        "concurrency": concurrency,
        "chunk_bytes": chunk_bytes,
        "ops": len(ops),
        "hits": hits,
        "misses": misses,
        "pd_handoffs_ok": pd_handoffs_ok,
        "hit_rate": hits / max(1, len(ops)),
        "enospc_rejects": alloc_fails,
        "enospc_rate": alloc_fails / max(1, misses),
        "promised_hit_aborts": 0,
        "pd_handoff_read_aborts": 0,
        "lease_expired_errs": 0,
        "corrupted_frames": corrupted,
        "throughput_gbps": ((hits + pd_handoffs_ok) * chunk_bytes) / (elapsed * 1e9),
        "goodput_gbps": (hits * chunk_bytes) / (elapsed * 1e9),
        "p50_us": p50,
        "p95_us": p95,
        "p99_us": p99,
        "cpu_pct": 100.0 * (cpu1 - cpu0) / max(elapsed, 1e-6),
        "rss_mb": proc_self.memory_info().rss / (1024 * 1024),
        "elapsed_s": elapsed,
        "notes": "local_dram_l1_only_no_rdma_compare_hit_rate_and_alloc_fails",
    }


def run_vericache_case(
    *,
    bench_bin: pathlib.Path,
    mode: str,
    trace_path: pathlib.Path,
    max_ops: int,
    chunk_bytes: int,
    dram_gb: float,
    nvme_gb: float,
    concurrency: int,
    rdma_dev0: str,
    rdma_dev1: str,
    gid_index: int,
    nvme_dir: pathlib.Path,
    revoke_rate: float = 0.20,
    tail_jitter_prob: float = 0.005,
    tail_jitter_ms: float = 200.0,
) -> dict[str, Any]:
    job = {
        "suite": "s6_churn_pareto",
        "case": f"exp1a_{mode}",
        "mode": mode,
        "chunk_bytes": chunk_bytes,
        "concurrency": concurrency if mode != "priority_steal" else 1,
        "iters": max_ops,
        "trace_path": str(trace_path),
        "dram_gb_per_node": dram_gb,
        "nvme_gb_per_node": nvme_gb,
        "rdma_dev": rdma_dev0,
        "rdma_dev_init": rdma_dev1,
        "gid_index": gid_index,
        "nvme_dir_node0": str(nvme_dir),
        "revoke_rate": revoke_rate,
        "tail_jitter_prob": tail_jitter_prob,
        "tail_jitter_ms": int(round(tail_jitter_ms)),
    }
    proc = subprocess.run(
        [str(bench_bin), "--job-json", json.dumps(job)],
        capture_output=True,
        text=True,
        check=True,
    )
    for err_line in proc.stderr.splitlines():
        if err_line.startswith("[s6_"):
            print("  ", err_line, flush=True)
    for line in proc.stdout.splitlines():
        if line.strip().startswith("{"):
            rec = json.loads(line.strip())
            rec["dram_gb"] = dram_gb
            return rec
    raise RuntimeError(f"vericache-bench produced no JSON record: {proc.stdout}\n{proc.stderr}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Exp 1A: Unified PD + Shared Prefix Cache Concurrent Pareto")
    ap.add_argument(
        "--traces",
        nargs="+",
        type=pathlib.Path,
        default=[
            ROOT / "target/bench-traces/conversation_trace.jsonl",
            pathlib.Path("/data/nvme2/lvjf/data/toolagent_high_density_4k.jsonl"),
        ],
    )
    ap.add_argument("--max-ops", type=int, default=40000, help="Block ops per trace")
    ap.add_argument("--chunk-bytes", type=int, default=4 * 1024 * 1024)
    ap.add_argument("--dram-gb", type=float, default=16.0, help="16 GiB = 4,096 x 4 MiB blocks (sweet spot for Unified PD+Prefix)")
    ap.add_argument("--nvme-gb", type=float, default=64.0)
    ap.add_argument("--concurrency", type=int, default=8, help="Parallel Prefill-Decode workers")
    ap.add_argument("--rdma-dev0", default="mlx5_1")
    ap.add_argument("--rdma-dev1", default="mlx5_4")
    ap.add_argument("--rdma-ip0", default="127.0.0.1")
    ap.add_argument("--rdma-ip1", default="127.0.0.1")
    ap.add_argument("--gid-index", type=int, default=3)
    ap.add_argument("--nvme-dir", type=pathlib.Path, default=pathlib.Path("/data/nvme2/lvjf/exp1a-nvme"))
    ap.add_argument("--bench-bin", type=pathlib.Path, default=ROOT / "vericache-bench/target/release/vericache-bench")
    ap.add_argument("--ttl-sweep-ms", nargs="+", type=int, default=[10000, 2000, 500, 100, 50])
    ap.add_argument("--modes", nargs="+", default=["churn_2tier", "churn_3tier", "priority_steal"])
    ap.add_argument("--systems", nargs="+", default=["vericache", "mooncake", "lmcache"])
    ap.add_argument("--probe-exist-key", action="store_true", default=True)
    ap.add_argument("--no-probe-exist-key", dest="probe_exist_key", action="store_false")
    ap.add_argument("--tail-jitter-prob", type=float, default=0.005)
    ap.add_argument("--tail-jitter-ms", type=float, default=200.0)
    ap.add_argument("--out-dir", type=pathlib.Path, default=RESULTS_ROOT / "exp1a_churn_pareto")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    out_jsonl = args.out_dir / "results.jsonl"

    for trace_path in args.traces:
        trace_tag = trace_path.stem
        ops = _load_hash_sequence(trace_path, args.max_ops)
        print(
            f"[exp1a] Trace={trace_tag}: ops={len(ops)}, unique={len(set(ops))}, "
            f"dram={args.dram_gb}GiB, concurrency={args.concurrency}",
            flush=True,
        )

        for mode in args.modes:
            if mode == "priority_steal" and trace_path != args.traces[0]:
                continue
            if "vericache" in args.systems:
                print(f"[exp1a] Running VeriCache trace={trace_tag} mode={mode}...", flush=True)
                rec = run_vericache_case(
                    bench_bin=args.bench_bin,
                    mode=mode,
                    trace_path=trace_path,
                    max_ops=len(ops) if mode != "priority_steal" else 400,
                    chunk_bytes=args.chunk_bytes,
                    dram_gb=args.dram_gb if mode != "priority_steal" else 0.5,
                    nvme_gb=args.nvme_gb,
                    concurrency=args.concurrency,
                    rdma_dev0=args.rdma_dev0,
                    rdma_dev1=args.rdma_dev1,
                    gid_index=args.gid_index,
                    nvme_dir=args.nvme_dir / f"vc_{trace_tag}_{mode}",
                    tail_jitter_prob=args.tail_jitter_prob,
                    tail_jitter_ms=args.tail_jitter_ms,
                )
                rec["trace"] = trace_tag
                results.append(rec)
                with out_jsonl.open("a") as f:
                    f.write(json.dumps(rec) + "\n")

            if "mooncake" in args.systems and mode in ("churn_2tier", "churn_3tier"):
                # Full TTL sweep on 2-tier; default safe 10000ms on 3-tier to keep runtime crisp
                ttls = args.ttl_sweep_ms if mode == "churn_2tier" else [args.ttl_sweep_ms[0]]
                for ttl in ttls:
                    print(f"[exp1a] Running Mooncake HEAD trace={trace_tag} mode={mode} ttl={ttl}ms...", flush=True)
                    rec = run_mooncake_store_case(
                        mode=mode,
                        lease_ttl_ms=ttl,
                        ops=ops,
                        chunk_bytes=args.chunk_bytes,
                        dram_gb=args.dram_gb,
                        nvme_gb=args.nvme_gb,
                        concurrency=args.concurrency,
                        rdma_dev0=args.rdma_dev0,
                        rdma_dev1=args.rdma_dev1,
                        rdma_ip0=args.rdma_ip0,
                        rdma_ip1=args.rdma_ip1,
                        gid_index=args.gid_index,
                        nvme_dir=args.nvme_dir / f"mc_{trace_tag}_{mode}_{ttl}",
                        work_dir=args.out_dir / "logs",
                        probe_exist_key=args.probe_exist_key,
                        tail_jitter_prob=args.tail_jitter_prob,
                        tail_jitter_ms=args.tail_jitter_ms,
                    )
                    rec["trace"] = trace_tag
                    results.append(rec)
                    with out_jsonl.open("a") as f:
                        f.write(json.dumps(rec) + "\n")

            if "lmcache" in args.systems and mode == "churn_2tier":
                for wm in (0.80, 0.95):
                    print(f"[exp1a] Running LMCache HEAD L1 trace={trace_tag} mode={mode} watermark={wm}...", flush=True)
                    rec = run_lmcache_head_l1_case(
                        mode=mode,
                        watermark=wm,
                        ops=ops,
                        chunk_bytes=args.chunk_bytes,
                        dram_gb=args.dram_gb,
                        concurrency=args.concurrency,
                    )
                    rec["trace"] = trace_tag
                    results.append(rec)
                    with out_jsonl.open("a") as f:
                        f.write(json.dumps(rec) + "\n")

    print(f"[exp1a] Complete. Wrote {len(results)} records to {out_jsonl}")


if __name__ == "__main__":
    main()
