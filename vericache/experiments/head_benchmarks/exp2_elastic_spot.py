#!/usr/bin/env python3
"""Exp 2A (Elastic Slab Ballooning) & Exp 2B (Spot SIGKILL Instant Zero-Leak Recovery).

Compares VeriCache (`s7_elastic_recovery`) head-to-head against 2026-11-26 HEAD implementations of:
  - Mooncake HEAD (`896da98`):
      * `mc_balloon_safe` (`GracefulUnmountSegment`, grace_period=10s):
          measures end-to-end 50% memory release time (grace_period + 10s + poll) AND
          concurrent surviving-segment latency spikes from global `master_state_mutex_`
      * `mc_balloon_fast` (`UnmountSegment`, grace_period=0):
          measures fast teardown vs. in-flight RDMA reader error burst on revoked segment
      * `mc_spot_read`: `SIGKILL` of peer holding active read leases (10s default lease lock)
      * `mc_spot_putstart`: `SIGKILL` of writer mid-`batch_put_session_start` (reproduces
          `put_start_discard_timeout=30s` + `put_start_release_timeout=600s` slab lockup!)
  - NIXL (UCX):
      * `nixl_elastic`: `deregisterMem` + shrink/expand re-`registerMem` at same VA ->
          reproduces `nixlRemoteSection::addDescList` returning `NIXL_ERR_NOT_ALLOWED` +
          forced full peer teardown (`invalidateRemoteMDLocked`)
  - LMCache HEAD (`5404167`):
      * `lmcache_spot`: crashed P2P reader leaves L1 read lock pinned until `read_ttl_seconds=300s`
"""

from __future__ import annotations

import argparse
import ctypes
import json
import multiprocessing as mp
import os
import pathlib
import signal
import socket
import subprocess
import sys
import threading
import time
from typing import Any

import numpy as np
import psutil

_MP = mp.get_context("spawn")

ROOT = pathlib.Path(__file__).resolve().parents[2]
RESULTS_ROOT = ROOT / "experiments" / "results"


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


# =========================================================================
# 1. VeriCache (`s7_elastic_recovery`: elastic_balloon & spot_kill)
# =========================================================================
def run_vericache_exp2(
    *,
    bench_bin: pathlib.Path,
    mode: str,
    chunk_bytes: int,
    dram_gb: float,
    rdma_dev: str,
    gid_index: int,
    out_dir: pathlib.Path,
) -> dict[str, Any]:
    ts_path = out_dir / f"vericache_{mode}_timeseries.jsonl"
    job = {
        "suite": "s7_elastic_recovery",
        "case": f"exp2_{mode}",
        "mode": mode,
        "chunk_bytes": chunk_bytes,
        "concurrency": 8,
        "dram_gb_per_node": dram_gb,
        "shards_per_node": 8,
        "rdma_dev": rdma_dev,
        "gid_index": gid_index,
        "shrink_after_s": 5.0,
        "expand_after_s": 10.0,
        "duration_s": 15.0,
        "timeseries_path": str(ts_path),
    }
    proc = subprocess.run(
        [str(bench_bin), "--job-json", json.dumps(job)],
        capture_output=True,
        text=True,
        check=True,
    )
    for line in proc.stdout.splitlines():
        if line.strip().startswith("{"):
            rec = json.loads(line.strip())
            rec["timeseries_path"] = str(ts_path) if mode == "elastic_balloon" else None
            return rec
    raise RuntimeError(f"vericache s7 produced no record: {proc.stdout}\n{proc.stderr}")


# =========================================================================
# 2. Mooncake HEAD Exp 2A: GracefulUnmountSegment (Safe) vs UnmountSegment (Fast)
# =========================================================================
def _mc_balloon_reader_loop(
    master_port: int,
    rdma_ip: str,
    rdma_dev: str,
    gid_index: int,
    chunk_bytes: int,
    surviving_keys: list[str],
    balloon_keys: list[str],
    stop_evt,
    stats_queue,
    ts_path: str,
) -> None:
    """Continuously issue RDMA reads against both surviving & balloon segments, recording 50ms TS."""
    from mooncake.store import MooncakeDistributedStore

    os.environ["MC_GID_INDEX"] = str(gid_index)
    cli = MooncakeDistributedStore()
    rc = cli.setup(
        rdma_ip,
        "P2PHANDSHAKE",
        0,
        max(64 * 1024 * 1024, chunk_bytes * 8),
        "rdma",
        rdma_dev,
        f"127.0.0.1:{master_port}",
    )
    if rc != 0:
        stats_queue.put({"error": f"reader setup rc={rc}"})
        return
    dst = bytearray(chunk_bytes)
    dst_addr = ctypes.addressof(ctypes.c_char.from_buffer(dst))
    cli.register_buffer(dst_addr, chunk_bytes)

    t0 = time.perf_counter()
    last_ts = t0
    surv_ok = 0
    surv_err = 0
    bal_ok = 0
    bal_err = 0
    win_ok = 0
    win_err = 0
    surv_lats_us: list[float] = []
    win_lats_us: list[float] = []

    idx = 0
    with open(ts_path, "w", encoding="utf-8") as ts_fp:
        while not stop_evt.is_set():
            # Alternate surviving segment read + balloon segment read so both global lock stalls
            # and mid-flight unmount errors are observed simultaneously!
            sk = surviving_keys[idx % len(surviving_keys)]
            st0 = time.perf_counter_ns()
            got = cli.get_into(sk, dst_addr, chunk_bytes)
            dt_us = (time.perf_counter_ns() - st0) / 1000.0
            if got == chunk_bytes:
                surv_ok += 1
                win_ok += 1
                surv_lats_us.append(dt_us)
                win_lats_us.append(dt_us)
            else:
                surv_err += 1
                win_err += 1

            bk = balloon_keys[idx % len(balloon_keys)]
            bgot = cli.get_into(bk, dst_addr, chunk_bytes)
            if bgot == chunk_bytes:
                bal_ok += 1
            else:
                bal_err += 1

            idx += 1
            now = time.perf_counter()
            if now - last_ts >= 0.05:
                dt = now - last_ts
                gbps = (win_ok * chunk_bytes) / (dt * 1e9)
                p99 = float(np.percentile(win_lats_us, 99)) if win_lats_us else 0.0
                ts_fp.write(
                    json.dumps(
                        {
                            "t_s": round(now - t0, 3),
                            "surv_gbps": round(gbps, 2),
                            "surv_p99_us": round(p99, 1),
                            "win_err": win_err,
                            "bal_err_cum": bal_err,
                        }
                    )
                    + "\n"
                )
                win_ok = 0
                win_err = 0
                win_lats_us.clear()
                last_ts = now

    cli.unregister_buffer(dst_addr)
    cli.close()
    stats_queue.put(
        {
            "surv_ok": surv_ok,
            "surv_err": surv_err,
            "bal_ok": bal_ok,
            "bal_err": bal_err,
            "surv_p50_us": float(np.percentile(surv_lats_us, 50)) if surv_lats_us else 0.0,
            "surv_p99_us": float(np.percentile(surv_lats_us, 99)) if surv_lats_us else 0.0,
            "surv_max_us": float(max(surv_lats_us)) if surv_lats_us else 0.0,
        }
    )


def run_mooncake_balloon(
    *,
    grace_period_s: int,
    rdma_dev0: str,
    rdma_dev1: str,
    rdma_ip0: str,
    rdma_ip1: str,
    gid_index: int,
    chunk_bytes: int,
    dram_gb: float,
    lease_ttl_ms: int,
    out_dir: pathlib.Path,
) -> dict[str, Any]:
    """Run Mooncake HEAD 50% Elastic Shrink via `allocate_and_mount_segment` + `unmount_and_free_segment`."""
    from mooncake.store import MooncakeDistributedStore, ReplicateConfig

    tag = f"grace{grace_period_s}s" if grace_period_s > 0 else "force0s"
    master_port = _find_free_port()
    metrics_port = _find_free_port()
    logs_dir = out_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_fp = (logs_dir / f"mc_balloon_{tag}_master.log").open("w")
    env = os.environ.copy()
    env["MC_GID_INDEX"] = str(gid_index)

    master_proc = subprocess.Popen(
        [
            "mooncake_master",
            "--rpc_port",
            str(master_port),
            "--metrics_port",
            str(metrics_port),
            "--enable_http_metadata_server=false",
            f"--default_kv_lease_ttl={lease_ttl_ms}",
        ],
        stdout=log_fp,
        stderr=subprocess.STDOUT,
        env=env,
    )
    try:
        _wait_tcp("127.0.0.1", master_port, timeout_s=20.0)
        os.environ["MC_GID_INDEX"] = str(gid_index)

        align = 16 * 1024 * 1024
        half_bytes = max(64 * 1024 * 1024, int(((dram_gb / 2.0) * (1024**3)) // align) * align)
        local_buf = max(64 * 1024 * 1024, chunk_bytes * 8)

        # Mount surviving 50% as base segment, then dynamically mount detachable 50% balloon segment!
        donor = MooncakeDistributedStore()
        rc = donor.setup(
            rdma_ip0,
            "P2PHANDSHAKE",
            half_bytes,
            local_buf,
            "rdma",
            rdma_dev0,
            f"127.0.0.1:{master_port}",
        )
        if rc != 0:
            raise RuntimeError(f"mc_balloon donor setup rc={rc}")

        src = bytearray(chunk_bytes)
        src_addr = ctypes.addressof(ctypes.c_char.from_buffer(src))
        donor.register_buffer(src_addr, chunk_bytes)
        rep_cfg = ReplicateConfig()
        rep_cfg.replica_num = 1

        # Fill surviving segment first
        n_surv = min(16, half_bytes // chunk_bytes)
        surv_keys = [f"surv_{i}" for i in range(n_surv)]
        for k in surv_keys:
            assert donor.put_from(k, src_addr, chunk_bytes, rep_cfg) == 0

        # Dynamically mount detachable 50% balloon segment
        mnt = donor.allocate_and_mount_segment(half_bytes, protocol="rdma", location="cpu:0")
        if int(mnt.get("ret", -1)) != 0 or not mnt.get("segment_ids"):
            raise RuntimeError(f"allocate_and_mount_segment failed: {mnt}")
        balloon_seg_ids = list(mnt["segment_ids"])

        # Populate keys targeting the newly mounted segment (use preferred_segment when available)
        n_bal = min(16, half_bytes // chunk_bytes)
        bal_keys = [f"bal_{i}" for i in range(n_bal)]
        bal_rep = ReplicateConfig()
        bal_rep.replica_num = 1
        if hasattr(bal_rep, "preferred_segment") and balloon_seg_ids:
            bal_rep.preferred_segment = balloon_seg_ids[0]
        for k in bal_keys:
            assert donor.put_from(k, src_addr, chunk_bytes, bal_rep) == 0

        ts_path = str(out_dir / f"mooncake_balloon_{tag}_timeseries.jsonl")
        stop_evt = _MP.Event()
        stats_q = _MP.Queue()
        reader = _MP.Process(
            target=_mc_balloon_reader_loop,
            args=(
                master_port,
                rdma_ip1,
                rdma_dev1,
                gid_index,
                chunk_bytes,
                surv_keys,
                bal_keys,
                stop_evt,
                stats_q,
                ts_path,
            ),
        )
        reader.start()
        time.sleep(3.0)  # Steady-state live RDMA load

        # Trigger 50% Shrink via official `unmount_and_free_segment(segment_ids, grace_period_seconds)`
        proc_self = psutil.Process(os.getpid())
        rss_before = proc_self.memory_info().rss
        t_shrink = time.perf_counter()
        urc = donor.unmount_and_free_segment(balloon_seg_ids, grace_period_seconds=grace_period_s)
        rpc_return_s = time.perf_counter() - t_shrink

        # Poll process RSS until the 50% physical DRAM is ACTUALLY unmapped and returned to OS!
        dram_freed = False
        while (time.perf_counter() - t_shrink) < 35.0:
            rss_now = proc_self.memory_info().rss
            if (rss_before - rss_now) >= int(half_bytes * 0.70):
                dram_freed = True
                break
            time.sleep(0.01)
        shrink_s = time.perf_counter() - t_shrink

        # Simulate co-located consumer immediately grabbing freed 50% memory
        t_tr = time.perf_counter()
        trainer_buf = bytearray(half_bytes)
        trainer_buf[0] = 0xA5
        trainer_buf[-1] = 0x5A
        trainer_grab_ms = (time.perf_counter() - t_tr) * 1000.0
        del trainer_buf

        time.sleep(2.0)
        stop_evt.set()
        reader.join(timeout=15)
        rstats = stats_q.get(timeout=5) if not stats_q.empty() else {}

        donor.unregister_buffer(src_addr)
        donor.close()

        return {
            "system": f"mooncake_head_balloon_{tag}",
            "suite": "exp2a_elastic_balloon",
            "grace_period_s": grace_period_s,
            "lease_ttl_ms": lease_ttl_ms,
            "shrink_bytes": half_bytes,
            "unmount_rc": urc,
            "rpc_return_us": rpc_return_s * 1e6,
            "dram_actually_freed": dram_freed,
            "rss_before_mb": rss_before / (1024 * 1024),
            "rss_after_mb": proc_self.memory_info().rss / (1024 * 1024),
            "shrink_us": shrink_s * 1e6,
            "shrink_s": shrink_s,
            "trainer_grab_ms": trainer_grab_ms,
            "reader_stats": rstats,
            "timeseries_path": ts_path,
        }
    finally:
        master_proc.terminate()
        try:
            master_proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            master_proc.kill()
        log_fp.close()


# =========================================================================
# 3. Mooncake HEAD Exp 2B-Read & Exp 2B-Write (Mid-PutStart 600s Lockup!)
# =========================================================================
def _mc_spot_victim_read(
    master_port: int,
    rdma_ip: str,
    rdma_dev: str,
    gid_index: int,
    chunk_bytes: int,
    keys: list[str],
    ready_pipe,
) -> None:
    from mooncake.store import MooncakeDistributedStore

    os.environ["MC_GID_INDEX"] = str(gid_index)
    cli = MooncakeDistributedStore()
    rc = cli.setup(
        rdma_ip,
        "P2PHANDSHAKE",
        0,
        max(64 * 1024 * 1024, chunk_bytes * 4),
        "rdma",
        rdma_dev,
        f"127.0.0.1:{master_port}",
    )
    if rc != 0:
        raise RuntimeError(f"victim_read setup rc={rc}")
    buf = bytearray(chunk_bytes)
    addr = ctypes.addressof(ctypes.c_char.from_buffer(buf))
    cli.register_buffer(addr, chunk_bytes)
    for k in keys:
        cli.get_into(k, addr, chunk_bytes)
    ready_pipe.send("leases_acquired")
    while True:
        time.sleep(60)


def _mc_spot_victim_putstart(
    master_port: int,
    rdma_ip: str,
    rdma_dev: str,
    gid_index: int,
    chunk_bytes: int,
    keys: list[str],
    ready_pipe,
) -> None:
    """Call `batch_put_session_start` to allocate donor slab replicas, then stall for SIGKILL!"""
    from mooncake.store import MooncakeDistributedStore, ReplicateConfig

    os.environ["MC_GID_INDEX"] = str(gid_index)
    cli = MooncakeDistributedStore()
    rc = cli.setup(
        rdma_ip,
        "P2PHANDSHAKE",
        0,
        max(64 * 1024 * 1024, chunk_bytes * 4),
        "rdma",
        rdma_dev,
        f"127.0.0.1:{master_port}",
    )
    if rc != 0:
        raise RuntimeError(f"victim_putstart setup rc={rc}")
    rep_cfg = ReplicateConfig()
    rep_cfg.replica_num = 1
    rcs = cli.batch_put_session_start(keys, [chunk_bytes] * len(keys), rep_cfg)
    ready_pipe.send({"started": True, "rcs": list(rcs)})
    # Intentionally never call batch_put_session_end — simulates Spot SIGKILL mid-KV-write!
    while True:
        time.sleep(60)


def run_mooncake_spot_kill(
    *,
    kind: str,  # "read" or "putstart"
    rdma_dev0: str,
    rdma_dev1: str,
    rdma_ip0: str,
    rdma_ip1: str,
    gid_index: int,
    chunk_bytes: int,
    lease_ttl_ms: int,
    putstart_release_timeout_s: int,
    max_wait_s: float,
    work_dir: pathlib.Path,
) -> dict[str, Any]:
    from mooncake.store import MooncakeDistributedStore, ReplicateConfig

    master_port = _find_free_port()
    metrics_port = _find_free_port()
    work_dir.mkdir(parents=True, exist_ok=True)
    log_fp = (work_dir / f"mc_spot_{kind}_master.log").open("w")
    env = os.environ.copy()
    env["MC_GID_INDEX"] = str(gid_index)

    master_cmd = [
        "mooncake_master",
        "--rpc_port",
        str(master_port),
        "--metrics_port",
        str(metrics_port),
        "--enable_http_metadata_server=false",
        f"--default_kv_lease_ttl={lease_ttl_ms}",
    ]
    if kind == "putstart" and putstart_release_timeout_s > 0:
        master_cmd.append(f"--put_start_release_timeout_sec={putstart_release_timeout_s}")

    master_proc = subprocess.Popen(master_cmd, stdout=log_fp, stderr=subprocess.STDOUT, env=env)
    try:
        _wait_tcp("127.0.0.1", master_port, timeout_s=20.0)
        os.environ["MC_GID_INDEX"] = str(gid_index)

        n_frames = 16
        # For `read`, use 32-frame slab so 16 keys stay below Mooncake's 0.90 watermark before victim reads.
        # For `putstart`, use exact 16-frame slab so 16 uncompleted PutStarts occupy 100% of donor slab!
        seg_bytes = (n_frames * 2 if kind == "read" else n_frames) * chunk_bytes
        donor = MooncakeDistributedStore()
        rc = donor.setup(
            rdma_ip0,
            "P2PHANDSHAKE",
            seg_bytes,
            max(64 * 1024 * 1024, chunk_bytes * 4),
            "rdma",
            rdma_dev0,
            f"127.0.0.1:{master_port}",
        )
        if rc != 0:
            raise RuntimeError(f"donor setup rc={rc}")
        buf = bytearray(chunk_bytes)
        addr = ctypes.addressof(ctypes.c_char.from_buffer(buf))
        donor.register_buffer(addr, chunk_bytes)
        rep_cfg = ReplicateConfig()
        rep_cfg.replica_num = 1

        keys = [f"spot_{kind}_{i}" for i in range(n_frames)]
        parent_conn, child_conn = _MP.Pipe()

        if kind == "read":
            for k in keys:
                assert donor.put_from(k, addr, chunk_bytes, rep_cfg) == 0
            victim = _MP.Process(
                target=_mc_spot_victim_read,
                args=(master_port, rdma_ip1, rdma_dev1, gid_index, chunk_bytes, keys, child_conn),
            )
            victim.start()
            assert parent_conn.recv() == "leases_acquired"
        else:
            # Donor slab is empty; victim allocates 100% of donor slab via batch_put_session_start
            # and is SIGKILLed before batch_put_session_end!
            victim = _MP.Process(
                target=_mc_spot_victim_putstart,
                args=(master_port, rdma_ip1, rdma_dev1, gid_index, chunk_bytes, keys, child_conn),
            )
            victim.start()
            msg = parent_conn.recv()
            assert msg.get("started") and all(r == 0 for r in msg.get("rcs", [])), f"putstart failed: {msg}"

        t_kill = time.perf_counter()
        os.kill(victim.pid, signal.SIGKILL)
        victim.join(timeout=5)

        reclaimed = False
        reclaim_attempts = 0
        probe_idx = 0
        while True:
            reclaim_attempts += 1
            if kind == "read":
                rrc = donor.remove(keys[0])  # safe non-force remove respects active lease!
                if rrc == 0:
                    reclaimed = True
                    break
            else:
                # Try allocating a brand-new 4 MiB object on donor's 100%-occupied slab!
                # Succeeds ONLY once Master finally releases `discarded_replicas_`!
                probe_idx += 1
                prc = donor.put_from(f"fresh_after_kill_{probe_idx}", addr, chunk_bytes, rep_cfg)
                if prc == 0:
                    reclaimed = True
                    break
            if time.perf_counter() - t_kill >= max_wait_s:
                break
            time.sleep(0.2 if kind == "putstart" else 0.05)

        recovery_s = time.perf_counter() - t_kill
        donor.unregister_buffer(addr)
        donor.close()
        return {
            "system": f"mooncake_head_spot_{kind}",
            "suite": "exp2b_spot_kill",
            "kind": kind,
            "lease_ttl_ms": lease_ttl_ms,
            "putstart_release_timeout_s": putstart_release_timeout_s if kind == "putstart" else None,
            "reclaimed_within_cap": reclaimed,
            "max_wait_s": max_wait_s,
            "recovery_us": recovery_s * 1e6,
            "recovery_s": recovery_s,
            "reclaim_attempts": reclaim_attempts,
        }
    finally:
        master_proc.terminate()
        try:
            master_proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            master_proc.kill()
        log_fp.close()


# =========================================================================
# 4. LMCache HEAD Exp 2B: Crashed P2P Reader Leaves L1 Locked Until read_ttl=300s
# =========================================================================
def run_lmcache_spot_read_ttl(
    *,
    chunk_bytes: int,
    read_ttl_s: int,
    probe_cap_s: float,
) -> dict[str, Any]:
    """Verify LMCache HEAD DramL1Manager cannot evict/delete a crashed P2P peer's read lock until TTL."""
    import torch
    from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey
    from lmcache.v1.distributed.config import L1ManagerConfig, L1MemoryManagerConfig
    from lmcache.v1.distributed.l1_manager.dram import DramL1Manager

    l1 = DramL1Manager(
        L1ManagerConfig(
            memory_config=L1MemoryManagerConfig(
                size_in_bytes=max(64 * 1024 * 1024, chunk_bytes * 8),
                use_lazy=False,
                align_bytes=4096,
            ),
            write_ttl_seconds=600,
            read_ttl_seconds=read_ttl_s,
        )
    )
    layout = MemoryLayoutDesc(shapes=[torch.Size([chunk_bytes // 2])], dtypes=[torch.bfloat16])
    key = ObjectKey(chunk_hash=(42).to_bytes(8, "little"), model_name="qwen3-8b", kv_rank=0)
    try:
        l1.reserve_write([key], is_temporary=[False], layout_desc=layout, allow_resident=False)
        l1.finish_write([key])
        # Simulate P2P serving peer acquiring L1 read lock on behalf of remote reader (`p2p_lookup_and_lock`),
        # then remote reader is SIGKILLed and never sends `p2p_unlock_objects`!
        l1.reserve_read([key])
        t_kill = time.perf_counter()
        reclaimed = False
        while True:
            if l1.is_key_evictable(key):
                l1.delete([key])
                reclaimed = True
                break
            if time.perf_counter() - t_kill >= probe_cap_s:
                break
            time.sleep(0.25)
        elapsed_s = time.perf_counter() - t_kill
        return {
            "system": f"lmcache_head_p2p_ttl{read_ttl_s}s",
            "suite": "exp2b_spot_kill",
            "configured_read_ttl_s": read_ttl_s,
            "reclaimed_within_cap": reclaimed,
            "probe_cap_s": probe_cap_s,
            "recovery_s": elapsed_s,
            "recovery_us": elapsed_s * 1e6,
        }
    finally:
        l1.close()


# =========================================================================
# 5. NIXL Exp 2A: Same-VA Shrink->Expand Re-Registration Failure
# =========================================================================
def run_nixl_elastic_va_repro() -> dict[str, Any]:
    import torch
    from nixl._api import nixl_agent, nixl_agent_config

    cfg = nixl_agent_config(backends=["UCX"])
    donor = nixl_agent("donor_elastic", cfg)
    peer = nixl_agent("peer_elastic", cfg)

    buf = torch.empty((64 * 1024 * 1024,), dtype=torch.uint8)
    addr = int(buf.data_ptr())
    reg1 = donor.register_memory([(addr, 64 * 1024 * 1024, 0, "slab0")], mem_type="DRAM")
    md1 = donor.get_agent_metadata()
    peer_name = peer.add_remote_agent(md1)

    t0 = time.perf_counter()
    donor.deregister_memory(reg1)
    dereg_us = (time.perf_counter() - t0) * 1e6

    t1 = time.perf_counter()
    reg2 = donor.register_memory([(addr, 64 * 1024 * 1024, 0, "slab0")], mem_type="DRAM")
    md2 = donor.get_agent_metadata()
    incremental_update_err: str | None = None
    try:
        peer.add_remote_agent(md2)
    except Exception as exc:
        incremental_update_err = f"{type(exc).__name__}: {exc}"

    peer.remove_remote_agent(peer_name)
    peer.add_remote_agent(md2)
    full_reconnect_us = (time.perf_counter() - t1) * 1e6
    donor.deregister_memory(reg2)

    return {
        "system": "nixl_ucx",
        "suite": "exp2a_elastic_balloon",
        "dereg_us": dereg_us,
        "incremental_update_error": incremental_update_err,
        "full_teardown_reconnect_us": full_reconnect_us,
        "same_va_incremental_update_supported": incremental_update_err is None,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Exp 2A (Elastic Ballooning) & Exp 2B (Spot SIGKILL)")
    ap.add_argument("--chunk-bytes", type=int, default=4 * 1024 * 1024)
    ap.add_argument("--dram-gb", type=float, default=4.0)
    ap.add_argument("--rdma-dev0", default="mlx5_1")
    ap.add_argument("--rdma-dev1", default="mlx5_4")
    ap.add_argument("--rdma-ip0", default="127.0.0.1")
    ap.add_argument("--rdma-ip1", default="127.0.0.1")
    ap.add_argument("--gid-index", type=int, default=3)
    ap.add_argument("--bench-bin", type=pathlib.Path, default=ROOT / "vericache-bench/target/release/vericache-bench")
    ap.add_argument("--out-dir", type=pathlib.Path, default=RESULTS_ROOT / "exp2_elastic_spot")
    ap.add_argument(
        "--putstart-release-timeout-s",
        type=int,
        default=600,
        help="Mooncake --put_start_release_timeout_sec (official default: 600s)",
    )
    ap.add_argument(
        "--putstart-max-wait-s",
        type=float,
        default=635.0,
        help="Max wall seconds to wait for Mooncake mid-PutStart SIGKILL reclaim (default 635s for full 600s proof)",
    )
    ap.add_argument(
        "--lmcache-read-ttl-s",
        type=int,
        default=300,
        help="LMCache read_ttl_seconds (official default: 300s)",
    )
    ap.add_argument(
        "--lmcache-probe-cap-s",
        type=float,
        default=310.0,
        help="Max wall seconds to wait for LMCache P2P crash TTL expiry (default 310s for full 300s proof)",
    )
    ap.add_argument(
        "--tests",
        nargs="+",
        default=[
            "vc_balloon",
            "vc_spot",
            "mc_balloon_safe",
            "mc_balloon_fast",
            "mc_spot_read",
            "mc_spot_putstart",
            "lmcache_spot",
            "nixl_elastic",
        ],
    )
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = args.out_dir / "results.jsonl"

    def emit(rec: dict[str, Any]) -> None:
        print(json.dumps(rec, indent=2), flush=True)
        with out_jsonl.open("a") as f:
            f.write(json.dumps(rec) + "\n")

    if "vc_balloon" in args.tests:
        emit(
            run_vericache_exp2(
                bench_bin=args.bench_bin,
                mode="elastic_balloon",
                chunk_bytes=args.chunk_bytes,
                dram_gb=args.dram_gb,
                rdma_dev=args.rdma_dev0,
                gid_index=args.gid_index,
                out_dir=args.out_dir,
            )
        )
    if "vc_spot" in args.tests:
        emit(
            run_vericache_exp2(
                bench_bin=args.bench_bin,
                mode="spot_kill",
                chunk_bytes=args.chunk_bytes,
                dram_gb=args.dram_gb,
                rdma_dev=args.rdma_dev0,
                gid_index=args.gid_index,
                out_dir=args.out_dir,
            )
        )
    if "mc_balloon_safe" in args.tests:
        emit(
            run_mooncake_balloon(
                grace_period_s=10,
                rdma_dev0=args.rdma_dev0,
                rdma_dev1=args.rdma_dev1,
                rdma_ip0=args.rdma_ip0,
                rdma_ip1=args.rdma_ip1,
                gid_index=args.gid_index,
                chunk_bytes=args.chunk_bytes,
                dram_gb=args.dram_gb,
                lease_ttl_ms=10000,
                out_dir=args.out_dir,
            )
        )
    if "mc_balloon_fast" in args.tests:
        emit(
            run_mooncake_balloon(
                grace_period_s=0,
                rdma_dev0=args.rdma_dev0,
                rdma_dev1=args.rdma_dev1,
                rdma_ip0=args.rdma_ip0,
                rdma_ip1=args.rdma_ip1,
                gid_index=args.gid_index,
                chunk_bytes=args.chunk_bytes,
                dram_gb=args.dram_gb,
                lease_ttl_ms=10000,
                out_dir=args.out_dir,
            )
        )
    if "mc_spot_read" in args.tests:
        emit(
            run_mooncake_spot_kill(
                kind="read",
                rdma_dev0=args.rdma_dev0,
                rdma_dev1=args.rdma_dev1,
                rdma_ip0=args.rdma_ip0,
                rdma_ip1=args.rdma_ip1,
                gid_index=args.gid_index,
                chunk_bytes=args.chunk_bytes,
                lease_ttl_ms=10000,
                putstart_release_timeout_s=args.putstart_release_timeout_s,
                max_wait_s=35.0,
                work_dir=args.out_dir / "logs",
            )
        )
    if "mc_spot_putstart" in args.tests:
        emit(
            run_mooncake_spot_kill(
                kind="putstart",
                rdma_dev0=args.rdma_dev0,
                rdma_dev1=args.rdma_dev1,
                rdma_ip0=args.rdma_ip0,
                rdma_ip1=args.rdma_ip1,
                gid_index=args.gid_index,
                chunk_bytes=args.chunk_bytes,
                lease_ttl_ms=10000,
                putstart_release_timeout_s=args.putstart_release_timeout_s,
                max_wait_s=args.putstart_max_wait_s,
                work_dir=args.out_dir / "logs",
            )
        )
    if "lmcache_spot" in args.tests:
        emit(
            run_lmcache_spot_read_ttl(
                chunk_bytes=args.chunk_bytes,
                read_ttl_s=args.lmcache_read_ttl_s,
                probe_cap_s=args.lmcache_probe_cap_s,
            )
        )
    if "nixl_elastic" in args.tests:
        emit(run_nixl_elastic_va_repro())


if __name__ == "__main__":
    main()
