//! Container ABI offset verification against `/usr/include/infiniband/verbs.h` and
//! `/usr/include/linux/io_uring.h`, plus functional FFI and dynamic-linkage tests.
use std::collections::BTreeMap;
use std::io::Write;
use std::mem::{align_of, offset_of, size_of};
use std::net::{TcpListener, TcpStream};
use std::os::fd::AsRawFd;
use std::process::Command;
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use vericache_drivers::sys::bootstrap_ffi::{
    is_node_registered, try_bootstrap_node, try_bootstrap_process, DmaKeepAlive,
};
use vericache_drivers::sys::cuda_ffi::{
    self, DeviceAddr, ExternalDeviceSlab, ExternalStream,
};
use vericache_drivers::sys::host_ffi::{
    gather_rows_host, memcpy_host, ExternalHostSlab, HostAddr, HostSlab, HOST_PAGE_ALIGN,
};
#[cfg(feature = "nvme")]
use vericache_drivers::sys::nvme_ffi::{self, DIRECT_IO_ALIGNMENT};
use vericache_drivers::sys::nvme_ffi::{
    IoCqringOffsets, IoSqringOffsets, IoUringCqe, IoUringParams, IoUringSqe, Statx, UringHandle,
    BLKGETSIZE64, IORING_ENTER_GETEVENTS, IORING_OFF_CQ_RING, IORING_OFF_SQES, IORING_OFF_SQ_RING,
    IORING_OP_READ, IORING_OP_WRITE, STATX_DIOALIGN,
};
use vericache_drivers::sys::rdma_ffi::{
    self, crc32_ieee, pack_wr_cookie, unpack_wr_cookie, ControlFrame, GrantCapFrame, IbvAhAttr,
    IbvContext, IbvContextOps, IbvCq, IbvDeviceAttr, IbvGidEntry, IbvGlobalRoute, IbvMr, IbvMw,
    IbvMwBind, IbvMwBindInfo, IbvPd, IbvPortAttr, IbvQp, IbvQpAttr, IbvQpCap, IbvQpInitAttr,
    IbvSendWr, IbvSendWrBindMw, IbvSendWrRdma, IbvSge, IbvWc, QpEndpointFrame, ReleaseCapFrame,
    RevokeFenceFrame, TcpChannel, WrKind, IBV_ACCESS_LOCAL_WRITE, IBV_ACCESS_MW_BIND,
    IBV_ACCESS_REMOTE_READ, IBV_ACCESS_REMOTE_WRITE, IBV_DEVICE_MEM_WINDOW_TYPE_2B,
    IBV_GID_TYPE_ROCE_V2, IBV_LINK_LAYER_ETHERNET, IBV_MW_TYPE_2, IBV_PORT_ACTIVE, IBV_QPS_ERR,
    IBV_QPS_INIT, IBV_QPS_RESET, IBV_QPS_RTR, IBV_QPS_RTS, IBV_QPT_RC, IBV_QP_ACCESS_FLAGS,
    IBV_QP_AV, IBV_QP_DEST_QPN, IBV_QP_MAX_DEST_RD_ATOMIC, IBV_QP_MAX_QP_RD_ATOMIC,
    IBV_QP_MIN_RNR_TIMER, IBV_QP_PATH_MTU, IBV_QP_PKEY_INDEX, IBV_QP_PORT, IBV_QP_RETRY_CNT,
    IBV_QP_RNR_RETRY, IBV_QP_RQ_PSN, IBV_QP_SQ_PSN, IBV_QP_STATE, IBV_QP_TIMEOUT, IBV_SEND_FENCE,
    IBV_SEND_SIGNALED, IBV_WC_SUCCESS, IBV_WR_BIND_MW, IBV_WR_LOCAL_INV, IBV_WR_RDMA_READ,
    IBV_WR_RDMA_WRITE, MAX_INLINE_WR_COOKIE,
};
use vericache_drivers::DriverError;

const C_ABI_PROBE: &str = r#"
#define _GNU_SOURCE
#include <stdio.h>
#include <stddef.h>
#include <stdint.h>
#include <infiniband/verbs.h>
#include <linux/io_uring.h>
#include <linux/fs.h>
#include <sys/stat.h>
#include <sys/syscall.h>

#define S(n, t) printf("sizeof.%s=%zu\nalignof.%s=%zu\n", n, sizeof(t), n, _Alignof(t))
#define F(n, t, f) printf("off.%s.%s=%zu\n", n, #f, offsetof(t, f))
#define C(n, v) printf("const.%s=%llu\n", n, (unsigned long long)(v))

int main(void) {
    S("io_uring_sqe", struct io_uring_sqe);
    F("io_uring_sqe", struct io_uring_sqe, opcode);
    F("io_uring_sqe", struct io_uring_sqe, flags);
    F("io_uring_sqe", struct io_uring_sqe, ioprio);
    F("io_uring_sqe", struct io_uring_sqe, fd);
    F("io_uring_sqe", struct io_uring_sqe, off);
    F("io_uring_sqe", struct io_uring_sqe, addr);
    F("io_uring_sqe", struct io_uring_sqe, len);
    F("io_uring_sqe", struct io_uring_sqe, rw_flags);
    F("io_uring_sqe", struct io_uring_sqe, user_data);
    F("io_uring_sqe", struct io_uring_sqe, buf_index);
    F("io_uring_sqe", struct io_uring_sqe, personality);
    F("io_uring_sqe", struct io_uring_sqe, splice_fd_in);
    F("io_uring_sqe", struct io_uring_sqe, addr3);

    S("io_uring_cqe", struct io_uring_cqe);
    F("io_uring_cqe", struct io_uring_cqe, user_data);
    F("io_uring_cqe", struct io_uring_cqe, res);
    F("io_uring_cqe", struct io_uring_cqe, flags);

    S("io_sqring_offsets", struct io_sqring_offsets);
    F("io_sqring_offsets", struct io_sqring_offsets, head);
    F("io_sqring_offsets", struct io_sqring_offsets, tail);
    F("io_sqring_offsets", struct io_sqring_offsets, ring_mask);
    F("io_sqring_offsets", struct io_sqring_offsets, ring_entries);
    F("io_sqring_offsets", struct io_sqring_offsets, flags);
    F("io_sqring_offsets", struct io_sqring_offsets, dropped);
    F("io_sqring_offsets", struct io_sqring_offsets, array);
    F("io_sqring_offsets", struct io_sqring_offsets, resv1);
    F("io_sqring_offsets", struct io_sqring_offsets, user_addr);

    S("io_cqring_offsets", struct io_cqring_offsets);
    F("io_cqring_offsets", struct io_cqring_offsets, head);
    F("io_cqring_offsets", struct io_cqring_offsets, tail);
    F("io_cqring_offsets", struct io_cqring_offsets, ring_mask);
    F("io_cqring_offsets", struct io_cqring_offsets, ring_entries);
    F("io_cqring_offsets", struct io_cqring_offsets, overflow);
    F("io_cqring_offsets", struct io_cqring_offsets, cqes);
    F("io_cqring_offsets", struct io_cqring_offsets, flags);
    F("io_cqring_offsets", struct io_cqring_offsets, resv1);
    F("io_cqring_offsets", struct io_cqring_offsets, user_addr);

    S("io_uring_params", struct io_uring_params);
    F("io_uring_params", struct io_uring_params, sq_entries);
    F("io_uring_params", struct io_uring_params, cq_entries);
    F("io_uring_params", struct io_uring_params, flags);
    F("io_uring_params", struct io_uring_params, sq_thread_cpu);
    F("io_uring_params", struct io_uring_params, sq_thread_idle);
    F("io_uring_params", struct io_uring_params, features);
    F("io_uring_params", struct io_uring_params, wq_fd);
    F("io_uring_params", struct io_uring_params, resv);
    F("io_uring_params", struct io_uring_params, sq_off);
    F("io_uring_params", struct io_uring_params, cq_off);

    S("statx", struct statx);
    F("statx", struct statx, stx_mask);
    F("statx", struct statx, stx_dio_mem_align);
    F("statx", struct statx, stx_dio_offset_align);

    C("IORING_OFF_SQ_RING", IORING_OFF_SQ_RING);
    C("IORING_OFF_CQ_RING", IORING_OFF_CQ_RING);
    C("IORING_OFF_SQES", IORING_OFF_SQES);
    C("IORING_OP_READ", IORING_OP_READ);
    C("IORING_OP_WRITE", IORING_OP_WRITE);
    C("IORING_ENTER_GETEVENTS", IORING_ENTER_GETEVENTS);
    C("BLKGETSIZE64", BLKGETSIZE64);
    C("STATX_DIOALIGN", STATX_DIOALIGN);

    S("ibv_pd", struct ibv_pd);
    F("ibv_pd", struct ibv_pd, context);
    F("ibv_pd", struct ibv_pd, handle);

    S("ibv_context", struct ibv_context);
    F("ibv_context", struct ibv_context, device);
    F("ibv_context", struct ibv_context, ops);
    F("ibv_context", struct ibv_context, cmd_fd);
    F("ibv_context", struct ibv_context, async_fd);
    F("ibv_context", struct ibv_context, num_comp_vectors);
    F("ibv_context", struct ibv_context, mutex);
    F("ibv_context", struct ibv_context, abi_compat);

    S("ibv_context_ops", struct ibv_context_ops);
    F("ibv_context_ops", struct ibv_context_ops, alloc_mw);
    F("ibv_context_ops", struct ibv_context_ops, bind_mw);
    F("ibv_context_ops", struct ibv_context_ops, dealloc_mw);
    F("ibv_context_ops", struct ibv_context_ops, poll_cq);
    F("ibv_context_ops", struct ibv_context_ops, post_send);
    F("ibv_context_ops", struct ibv_context_ops, post_recv);

    S("ibv_qp", struct ibv_qp);
    F("ibv_qp", struct ibv_qp, context);
    F("ibv_qp", struct ibv_qp, pd);
    F("ibv_qp", struct ibv_qp, send_cq);
    F("ibv_qp", struct ibv_qp, recv_cq);
    F("ibv_qp", struct ibv_qp, handle);
    F("ibv_qp", struct ibv_qp, qp_num);
    F("ibv_qp", struct ibv_qp, state);
    F("ibv_qp", struct ibv_qp, qp_type);

    S("ibv_cq", struct ibv_cq);
    F("ibv_cq", struct ibv_cq, context);
    F("ibv_cq", struct ibv_cq, cq_context);
    F("ibv_cq", struct ibv_cq, handle);
    F("ibv_cq", struct ibv_cq, cqe);

    S("ibv_mr", struct ibv_mr);
    F("ibv_mr", struct ibv_mr, context);
    F("ibv_mr", struct ibv_mr, pd);
    F("ibv_mr", struct ibv_mr, addr);
    F("ibv_mr", struct ibv_mr, length);
    F("ibv_mr", struct ibv_mr, handle);
    F("ibv_mr", struct ibv_mr, lkey);
    F("ibv_mr", struct ibv_mr, rkey);

    S("ibv_mw", struct ibv_mw);
    F("ibv_mw", struct ibv_mw, context);
    F("ibv_mw", struct ibv_mw, pd);
    F("ibv_mw", struct ibv_mw, rkey);
    F("ibv_mw", struct ibv_mw, handle);
    F("ibv_mw", struct ibv_mw, type);

    S("ibv_sge", struct ibv_sge);
    F("ibv_sge", struct ibv_sge, addr);
    F("ibv_sge", struct ibv_sge, length);
    F("ibv_sge", struct ibv_sge, lkey);

    S("ibv_mw_bind_info", struct ibv_mw_bind_info);
    F("ibv_mw_bind_info", struct ibv_mw_bind_info, mr);
    F("ibv_mw_bind_info", struct ibv_mw_bind_info, addr);
    F("ibv_mw_bind_info", struct ibv_mw_bind_info, length);
    F("ibv_mw_bind_info", struct ibv_mw_bind_info, mw_access_flags);

    S("ibv_mw_bind", struct ibv_mw_bind);
    F("ibv_mw_bind", struct ibv_mw_bind, wr_id);
    F("ibv_mw_bind", struct ibv_mw_bind, send_flags);
    F("ibv_mw_bind", struct ibv_mw_bind, bind_info);

    S("ibv_send_wr", struct ibv_send_wr);
    F("ibv_send_wr", struct ibv_send_wr, wr_id);
    F("ibv_send_wr", struct ibv_send_wr, next);
    F("ibv_send_wr", struct ibv_send_wr, sg_list);
    F("ibv_send_wr", struct ibv_send_wr, num_sge);
    F("ibv_send_wr", struct ibv_send_wr, opcode);
    F("ibv_send_wr", struct ibv_send_wr, send_flags);
    F("ibv_send_wr", struct ibv_send_wr, invalidate_rkey);
    F("ibv_send_wr", struct ibv_send_wr, wr);
    F("ibv_send_wr", struct ibv_send_wr, wr.rdma.remote_addr);
    F("ibv_send_wr", struct ibv_send_wr, wr.rdma.rkey);
    F("ibv_send_wr", struct ibv_send_wr, bind_mw);
    F("ibv_send_wr", struct ibv_send_wr, bind_mw.mw);
    F("ibv_send_wr", struct ibv_send_wr, bind_mw.rkey);
    F("ibv_send_wr", struct ibv_send_wr, bind_mw.bind_info);

    S("ibv_wc", struct ibv_wc);
    F("ibv_wc", struct ibv_wc, wr_id);
    F("ibv_wc", struct ibv_wc, status);
    F("ibv_wc", struct ibv_wc, opcode);
    F("ibv_wc", struct ibv_wc, vendor_err);
    F("ibv_wc", struct ibv_wc, byte_len);

    S("ibv_gid_entry", struct ibv_gid_entry);
    F("ibv_gid_entry", struct ibv_gid_entry, gid);
    F("ibv_gid_entry", struct ibv_gid_entry, gid_index);
    F("ibv_gid_entry", struct ibv_gid_entry, port_num);
    F("ibv_gid_entry", struct ibv_gid_entry, gid_type);
    F("ibv_gid_entry", struct ibv_gid_entry, ndev_ifindex);

    S("ibv_device_attr", struct ibv_device_attr);
    F("ibv_device_attr", struct ibv_device_attr, fw_ver);
    F("ibv_device_attr", struct ibv_device_attr, node_guid);
    F("ibv_device_attr", struct ibv_device_attr, max_qp_wr);
    F("ibv_device_attr", struct ibv_device_attr, device_cap_flags);
    F("ibv_device_attr", struct ibv_device_attr, max_sge);
    F("ibv_device_attr", struct ibv_device_attr, max_sge_rd);
    F("ibv_device_attr", struct ibv_device_attr, max_qp_rd_atom);
    F("ibv_device_attr", struct ibv_device_attr, max_qp_init_rd_atom);
    F("ibv_device_attr", struct ibv_device_attr, phys_port_cnt);

    S("ibv_port_attr", struct ibv_port_attr);
    F("ibv_port_attr", struct ibv_port_attr, state);
    F("ibv_port_attr", struct ibv_port_attr, max_mtu);
    F("ibv_port_attr", struct ibv_port_attr, active_mtu);
    F("ibv_port_attr", struct ibv_port_attr, gid_tbl_len);
    F("ibv_port_attr", struct ibv_port_attr, lid);
    F("ibv_port_attr", struct ibv_port_attr, phys_state);
    F("ibv_port_attr", struct ibv_port_attr, link_layer);
    F("ibv_port_attr", struct ibv_port_attr, flags);
    F("ibv_port_attr", struct ibv_port_attr, port_cap_flags2);

    S("ibv_qp_cap", struct ibv_qp_cap);
    F("ibv_qp_cap", struct ibv_qp_cap, max_send_wr);
    F("ibv_qp_cap", struct ibv_qp_cap, max_recv_wr);
    F("ibv_qp_cap", struct ibv_qp_cap, max_send_sge);
    F("ibv_qp_cap", struct ibv_qp_cap, max_recv_sge);
    F("ibv_qp_cap", struct ibv_qp_cap, max_inline_data);

    S("ibv_qp_init_attr", struct ibv_qp_init_attr);
    F("ibv_qp_init_attr", struct ibv_qp_init_attr, qp_context);
    F("ibv_qp_init_attr", struct ibv_qp_init_attr, send_cq);
    F("ibv_qp_init_attr", struct ibv_qp_init_attr, recv_cq);
    F("ibv_qp_init_attr", struct ibv_qp_init_attr, srq);
    F("ibv_qp_init_attr", struct ibv_qp_init_attr, cap);
    F("ibv_qp_init_attr", struct ibv_qp_init_attr, qp_type);
    F("ibv_qp_init_attr", struct ibv_qp_init_attr, sq_sig_all);

    S("ibv_global_route", struct ibv_global_route);
    F("ibv_global_route", struct ibv_global_route, dgid);
    F("ibv_global_route", struct ibv_global_route, flow_label);
    F("ibv_global_route", struct ibv_global_route, sgid_index);
    F("ibv_global_route", struct ibv_global_route, hop_limit);
    F("ibv_global_route", struct ibv_global_route, traffic_class);

    S("ibv_ah_attr", struct ibv_ah_attr);
    F("ibv_ah_attr", struct ibv_ah_attr, grh);
    F("ibv_ah_attr", struct ibv_ah_attr, dlid);
    F("ibv_ah_attr", struct ibv_ah_attr, sl);
    F("ibv_ah_attr", struct ibv_ah_attr, src_path_bits);
    F("ibv_ah_attr", struct ibv_ah_attr, static_rate);
    F("ibv_ah_attr", struct ibv_ah_attr, is_global);
    F("ibv_ah_attr", struct ibv_ah_attr, port_num);

    S("ibv_qp_attr", struct ibv_qp_attr);
    F("ibv_qp_attr", struct ibv_qp_attr, qp_state);
    F("ibv_qp_attr", struct ibv_qp_attr, path_mtu);
    F("ibv_qp_attr", struct ibv_qp_attr, rq_psn);
    F("ibv_qp_attr", struct ibv_qp_attr, sq_psn);
    F("ibv_qp_attr", struct ibv_qp_attr, dest_qp_num);
    F("ibv_qp_attr", struct ibv_qp_attr, qp_access_flags);
    F("ibv_qp_attr", struct ibv_qp_attr, cap);
    F("ibv_qp_attr", struct ibv_qp_attr, ah_attr);
    F("ibv_qp_attr", struct ibv_qp_attr, alt_ah_attr);
    F("ibv_qp_attr", struct ibv_qp_attr, pkey_index);
    F("ibv_qp_attr", struct ibv_qp_attr, max_rd_atomic);
    F("ibv_qp_attr", struct ibv_qp_attr, max_dest_rd_atomic);
    F("ibv_qp_attr", struct ibv_qp_attr, min_rnr_timer);
    F("ibv_qp_attr", struct ibv_qp_attr, port_num);
    F("ibv_qp_attr", struct ibv_qp_attr, timeout);
    F("ibv_qp_attr", struct ibv_qp_attr, retry_cnt);
    F("ibv_qp_attr", struct ibv_qp_attr, rnr_retry);
    F("ibv_qp_attr", struct ibv_qp_attr, rate_limit);

    C("IBV_DEVICE_MEM_WINDOW_TYPE_2B", IBV_DEVICE_MEM_WINDOW_TYPE_2B);
    C("IBV_LINK_LAYER_ETHERNET", IBV_LINK_LAYER_ETHERNET);
    C("IBV_PORT_ACTIVE", IBV_PORT_ACTIVE);
    C("IBV_GID_TYPE_ROCE_V2", IBV_GID_TYPE_ROCE_V2);
    C("IBV_ACCESS_LOCAL_WRITE", IBV_ACCESS_LOCAL_WRITE);
    C("IBV_ACCESS_REMOTE_WRITE", IBV_ACCESS_REMOTE_WRITE);
    C("IBV_ACCESS_REMOTE_READ", IBV_ACCESS_REMOTE_READ);
    C("IBV_ACCESS_MW_BIND", IBV_ACCESS_MW_BIND);
    C("IBV_MW_TYPE_2", IBV_MW_TYPE_2);
    C("IBV_QPT_RC", IBV_QPT_RC);
    C("IBV_QPS_RESET", IBV_QPS_RESET);
    C("IBV_QPS_INIT", IBV_QPS_INIT);
    C("IBV_QPS_RTR", IBV_QPS_RTR);
    C("IBV_QPS_RTS", IBV_QPS_RTS);
    C("IBV_QPS_ERR", IBV_QPS_ERR);
    C("IBV_QP_STATE", IBV_QP_STATE);
    C("IBV_QP_ACCESS_FLAGS", IBV_QP_ACCESS_FLAGS);
    C("IBV_QP_PKEY_INDEX", IBV_QP_PKEY_INDEX);
    C("IBV_QP_PORT", IBV_QP_PORT);
    C("IBV_QP_AV", IBV_QP_AV);
    C("IBV_QP_PATH_MTU", IBV_QP_PATH_MTU);
    C("IBV_QP_TIMEOUT", IBV_QP_TIMEOUT);
    C("IBV_QP_RETRY_CNT", IBV_QP_RETRY_CNT);
    C("IBV_QP_RNR_RETRY", IBV_QP_RNR_RETRY);
    C("IBV_QP_RQ_PSN", IBV_QP_RQ_PSN);
    C("IBV_QP_MAX_QP_RD_ATOMIC", IBV_QP_MAX_QP_RD_ATOMIC);
    C("IBV_QP_MIN_RNR_TIMER", IBV_QP_MIN_RNR_TIMER);
    C("IBV_QP_SQ_PSN", IBV_QP_SQ_PSN);
    C("IBV_QP_MAX_DEST_RD_ATOMIC", IBV_QP_MAX_DEST_RD_ATOMIC);
    C("IBV_QP_DEST_QPN", IBV_QP_DEST_QPN);
    C("IBV_WR_RDMA_WRITE", IBV_WR_RDMA_WRITE);
    C("IBV_WR_RDMA_READ", IBV_WR_RDMA_READ);
    C("IBV_WR_LOCAL_INV", IBV_WR_LOCAL_INV);
    C("IBV_WR_BIND_MW", IBV_WR_BIND_MW);
    C("IBV_SEND_FENCE", IBV_SEND_FENCE);
    C("IBV_SEND_SIGNALED", IBV_SEND_SIGNALED);
    C("IBV_WC_SUCCESS", IBV_WC_SUCCESS);
    return 0;
}
"#;

#[test]
fn verify_linux_io_uring_and_ibverbs_abi_layout() {
    let dir = std::env::temp_dir().join(format!("vc-abi-probe-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("create probe dir");
    let src = dir.join("abi_probe.c");
    let bin = dir.join("abi_probe");
    std::fs::write(&src, C_ABI_PROBE).expect("write C ABI probe");

    let cc = Command::new("gcc")
        .args(["-O2", "-Wall", "-Werror"])
        .arg(&src)
        .arg("-o")
        .arg(&bin)
        .output()
        .expect("invoke gcc for ABI verification");
    assert!(
        cc.status.success(),
        "gcc failed: {}",
        String::from_utf8_lossy(&cc.stderr)
    );

    let out = Command::new(&bin).output().expect("run C ABI probe");
    assert!(out.status.success(), "C ABI probe exited non-zero");
    let _ = std::fs::remove_dir_all(&dir);

    let mut c_vals: BTreeMap<String, u64> = BTreeMap::new();
    for line in String::from_utf8_lossy(&out.stdout).lines() {
        let (k, v) = line.split_once('=').expect("key=value line");
        c_vals.insert(k.to_string(), v.parse::<u64>().expect("numeric value"));
    }

    let expected: &[(&str, u64)] = &[
        // io_uring & statx
        ("sizeof.io_uring_sqe", size_of::<IoUringSqe>() as u64),
        ("alignof.io_uring_sqe", align_of::<IoUringSqe>() as u64),
        ("off.io_uring_sqe.opcode", offset_of!(IoUringSqe, opcode) as u64),
        ("off.io_uring_sqe.flags", offset_of!(IoUringSqe, flags) as u64),
        ("off.io_uring_sqe.ioprio", offset_of!(IoUringSqe, ioprio) as u64),
        ("off.io_uring_sqe.fd", offset_of!(IoUringSqe, fd) as u64),
        ("off.io_uring_sqe.off", offset_of!(IoUringSqe, off) as u64),
        ("off.io_uring_sqe.addr", offset_of!(IoUringSqe, addr) as u64),
        ("off.io_uring_sqe.len", offset_of!(IoUringSqe, len) as u64),
        ("off.io_uring_sqe.rw_flags", offset_of!(IoUringSqe, rw_flags) as u64),
        ("off.io_uring_sqe.user_data", offset_of!(IoUringSqe, user_data) as u64),
        ("off.io_uring_sqe.buf_index", offset_of!(IoUringSqe, buf_index) as u64),
        ("off.io_uring_sqe.personality", offset_of!(IoUringSqe, personality) as u64),
        ("off.io_uring_sqe.splice_fd_in", offset_of!(IoUringSqe, splice_fd_in) as u64),
        ("off.io_uring_sqe.addr3", offset_of!(IoUringSqe, addr3) as u64),
        ("sizeof.io_uring_cqe", size_of::<IoUringCqe>() as u64),
        ("alignof.io_uring_cqe", align_of::<IoUringCqe>() as u64),
        ("off.io_uring_cqe.user_data", offset_of!(IoUringCqe, user_data) as u64),
        ("off.io_uring_cqe.res", offset_of!(IoUringCqe, res) as u64),
        ("off.io_uring_cqe.flags", offset_of!(IoUringCqe, flags) as u64),
        ("sizeof.io_sqring_offsets", size_of::<IoSqringOffsets>() as u64),
        ("alignof.io_sqring_offsets", align_of::<IoSqringOffsets>() as u64),
        ("off.io_sqring_offsets.head", offset_of!(IoSqringOffsets, head) as u64),
        ("off.io_sqring_offsets.tail", offset_of!(IoSqringOffsets, tail) as u64),
        ("off.io_sqring_offsets.ring_mask", offset_of!(IoSqringOffsets, ring_mask) as u64),
        ("off.io_sqring_offsets.ring_entries", offset_of!(IoSqringOffsets, ring_entries) as u64),
        ("off.io_sqring_offsets.flags", offset_of!(IoSqringOffsets, flags) as u64),
        ("off.io_sqring_offsets.dropped", offset_of!(IoSqringOffsets, dropped) as u64),
        ("off.io_sqring_offsets.array", offset_of!(IoSqringOffsets, array) as u64),
        ("off.io_sqring_offsets.resv1", offset_of!(IoSqringOffsets, resv1) as u64),
        ("off.io_sqring_offsets.user_addr", offset_of!(IoSqringOffsets, user_addr) as u64),
        ("sizeof.io_cqring_offsets", size_of::<IoCqringOffsets>() as u64),
        ("alignof.io_cqring_offsets", align_of::<IoCqringOffsets>() as u64),
        ("off.io_cqring_offsets.head", offset_of!(IoCqringOffsets, head) as u64),
        ("off.io_cqring_offsets.tail", offset_of!(IoCqringOffsets, tail) as u64),
        ("off.io_cqring_offsets.ring_mask", offset_of!(IoCqringOffsets, ring_mask) as u64),
        ("off.io_cqring_offsets.ring_entries", offset_of!(IoCqringOffsets, ring_entries) as u64),
        ("off.io_cqring_offsets.overflow", offset_of!(IoCqringOffsets, overflow) as u64),
        ("off.io_cqring_offsets.cqes", offset_of!(IoCqringOffsets, cqes) as u64),
        ("off.io_cqring_offsets.flags", offset_of!(IoCqringOffsets, flags) as u64),
        ("off.io_cqring_offsets.resv1", offset_of!(IoCqringOffsets, resv1) as u64),
        ("off.io_cqring_offsets.user_addr", offset_of!(IoCqringOffsets, user_addr) as u64),
        ("sizeof.io_uring_params", size_of::<IoUringParams>() as u64),
        ("alignof.io_uring_params", align_of::<IoUringParams>() as u64),
        ("off.io_uring_params.sq_entries", offset_of!(IoUringParams, sq_entries) as u64),
        ("off.io_uring_params.cq_entries", offset_of!(IoUringParams, cq_entries) as u64),
        ("off.io_uring_params.flags", offset_of!(IoUringParams, flags) as u64),
        ("off.io_uring_params.sq_thread_cpu", offset_of!(IoUringParams, sq_thread_cpu) as u64),
        ("off.io_uring_params.sq_thread_idle", offset_of!(IoUringParams, sq_thread_idle) as u64),
        ("off.io_uring_params.features", offset_of!(IoUringParams, features) as u64),
        ("off.io_uring_params.wq_fd", offset_of!(IoUringParams, wq_fd) as u64),
        ("off.io_uring_params.resv", offset_of!(IoUringParams, resv) as u64),
        ("off.io_uring_params.sq_off", offset_of!(IoUringParams, sq_off) as u64),
        ("off.io_uring_params.cq_off", offset_of!(IoUringParams, cq_off) as u64),
        ("sizeof.statx", size_of::<Statx>() as u64),
        ("alignof.statx", align_of::<Statx>() as u64),
        ("off.statx.stx_mask", offset_of!(Statx, stx_mask) as u64),
        ("off.statx.stx_dio_mem_align", offset_of!(Statx, stx_dio_mem_align) as u64),
        ("off.statx.stx_dio_offset_align", offset_of!(Statx, stx_dio_offset_align) as u64),
        ("const.IORING_OFF_SQ_RING", IORING_OFF_SQ_RING as u64),
        ("const.IORING_OFF_CQ_RING", IORING_OFF_CQ_RING as u64),
        ("const.IORING_OFF_SQES", IORING_OFF_SQES as u64),
        ("const.IORING_OP_READ", IORING_OP_READ as u64),
        ("const.IORING_OP_WRITE", IORING_OP_WRITE as u64),
        ("const.IORING_ENTER_GETEVENTS", IORING_ENTER_GETEVENTS as u64),
        ("const.BLKGETSIZE64", BLKGETSIZE64),
        ("const.STATX_DIOALIGN", STATX_DIOALIGN as u64),
        // libibverbs structs
        ("sizeof.ibv_pd", size_of::<IbvPd>() as u64),
        ("alignof.ibv_pd", align_of::<IbvPd>() as u64),
        ("off.ibv_pd.context", offset_of!(IbvPd, context) as u64),
        ("off.ibv_pd.handle", offset_of!(IbvPd, handle) as u64),
        ("sizeof.ibv_context", size_of::<IbvContext>() as u64),
        ("alignof.ibv_context", align_of::<IbvContext>() as u64),
        ("off.ibv_context.device", offset_of!(IbvContext, device) as u64),
        ("off.ibv_context.ops", offset_of!(IbvContext, ops) as u64),
        ("off.ibv_context.cmd_fd", offset_of!(IbvContext, cmd_fd) as u64),
        ("off.ibv_context.async_fd", offset_of!(IbvContext, async_fd) as u64),
        ("off.ibv_context.num_comp_vectors", offset_of!(IbvContext, num_comp_vectors) as u64),
        ("off.ibv_context.mutex", offset_of!(IbvContext, mutex) as u64),
        ("off.ibv_context.abi_compat", offset_of!(IbvContext, abi_compat) as u64),
        ("sizeof.ibv_context_ops", size_of::<IbvContextOps>() as u64),
        ("alignof.ibv_context_ops", align_of::<IbvContextOps>() as u64),
        ("off.ibv_context_ops.alloc_mw", offset_of!(IbvContextOps, alloc_mw) as u64),
        ("off.ibv_context_ops.bind_mw", offset_of!(IbvContextOps, bind_mw) as u64),
        ("off.ibv_context_ops.dealloc_mw", offset_of!(IbvContextOps, dealloc_mw) as u64),
        ("off.ibv_context_ops.poll_cq", offset_of!(IbvContextOps, poll_cq) as u64),
        ("off.ibv_context_ops.post_send", offset_of!(IbvContextOps, post_send) as u64),
        ("off.ibv_context_ops.post_recv", offset_of!(IbvContextOps, post_recv) as u64),
        ("sizeof.ibv_qp", size_of::<IbvQp>() as u64),
        ("alignof.ibv_qp", align_of::<IbvQp>() as u64),
        ("off.ibv_qp.context", offset_of!(IbvQp, context) as u64),
        ("off.ibv_qp.pd", offset_of!(IbvQp, pd) as u64),
        ("off.ibv_qp.send_cq", offset_of!(IbvQp, send_cq) as u64),
        ("off.ibv_qp.recv_cq", offset_of!(IbvQp, recv_cq) as u64),
        ("off.ibv_qp.handle", offset_of!(IbvQp, handle) as u64),
        ("off.ibv_qp.qp_num", offset_of!(IbvQp, qp_num) as u64),
        ("off.ibv_qp.state", offset_of!(IbvQp, state) as u64),
        ("off.ibv_qp.qp_type", offset_of!(IbvQp, qp_type) as u64),
        ("sizeof.ibv_cq", size_of::<IbvCq>() as u64),
        ("alignof.ibv_cq", align_of::<IbvCq>() as u64),
        ("off.ibv_cq.context", offset_of!(IbvCq, context) as u64),
        ("off.ibv_cq.cq_context", offset_of!(IbvCq, cq_context) as u64),
        ("off.ibv_cq.handle", offset_of!(IbvCq, handle) as u64),
        ("off.ibv_cq.cqe", offset_of!(IbvCq, cqe) as u64),
        ("sizeof.ibv_mr", size_of::<IbvMr>() as u64),
        ("alignof.ibv_mr", align_of::<IbvMr>() as u64),
        ("off.ibv_mr.context", offset_of!(IbvMr, context) as u64),
        ("off.ibv_mr.pd", offset_of!(IbvMr, pd) as u64),
        ("off.ibv_mr.addr", offset_of!(IbvMr, addr) as u64),
        ("off.ibv_mr.length", offset_of!(IbvMr, length) as u64),
        ("off.ibv_mr.handle", offset_of!(IbvMr, handle) as u64),
        ("off.ibv_mr.lkey", offset_of!(IbvMr, lkey) as u64),
        ("off.ibv_mr.rkey", offset_of!(IbvMr, rkey) as u64),
        ("sizeof.ibv_mw", size_of::<IbvMw>() as u64),
        ("alignof.ibv_mw", align_of::<IbvMw>() as u64),
        ("off.ibv_mw.context", offset_of!(IbvMw, context) as u64),
        ("off.ibv_mw.pd", offset_of!(IbvMw, pd) as u64),
        ("off.ibv_mw.rkey", offset_of!(IbvMw, rkey) as u64),
        ("off.ibv_mw.handle", offset_of!(IbvMw, handle) as u64),
        ("off.ibv_mw.type", offset_of!(IbvMw, mw_type) as u64),
        ("sizeof.ibv_sge", size_of::<IbvSge>() as u64),
        ("alignof.ibv_sge", align_of::<IbvSge>() as u64),
        ("off.ibv_sge.addr", offset_of!(IbvSge, addr) as u64),
        ("off.ibv_sge.length", offset_of!(IbvSge, length) as u64),
        ("off.ibv_sge.lkey", offset_of!(IbvSge, lkey) as u64),
        ("sizeof.ibv_mw_bind_info", size_of::<IbvMwBindInfo>() as u64),
        ("alignof.ibv_mw_bind_info", align_of::<IbvMwBindInfo>() as u64),
        ("off.ibv_mw_bind_info.mr", offset_of!(IbvMwBindInfo, mr) as u64),
        ("off.ibv_mw_bind_info.addr", offset_of!(IbvMwBindInfo, addr) as u64),
        ("off.ibv_mw_bind_info.length", offset_of!(IbvMwBindInfo, length) as u64),
        ("off.ibv_mw_bind_info.mw_access_flags", offset_of!(IbvMwBindInfo, mw_access_flags) as u64),
        ("sizeof.ibv_mw_bind", size_of::<IbvMwBind>() as u64),
        ("alignof.ibv_mw_bind", align_of::<IbvMwBind>() as u64),
        ("off.ibv_mw_bind.wr_id", offset_of!(IbvMwBind, wr_id) as u64),
        ("off.ibv_mw_bind.send_flags", offset_of!(IbvMwBind, send_flags) as u64),
        ("off.ibv_mw_bind.bind_info", offset_of!(IbvMwBind, bind_info) as u64),
        ("sizeof.ibv_send_wr", size_of::<IbvSendWr>() as u64),
        ("alignof.ibv_send_wr", align_of::<IbvSendWr>() as u64),
        ("off.ibv_send_wr.wr_id", offset_of!(IbvSendWr, wr_id) as u64),
        ("off.ibv_send_wr.next", offset_of!(IbvSendWr, next) as u64),
        ("off.ibv_send_wr.sg_list", offset_of!(IbvSendWr, sg_list) as u64),
        ("off.ibv_send_wr.num_sge", offset_of!(IbvSendWr, num_sge) as u64),
        ("off.ibv_send_wr.opcode", offset_of!(IbvSendWr, opcode) as u64),
        ("off.ibv_send_wr.send_flags", offset_of!(IbvSendWr, send_flags) as u64),
        ("off.ibv_send_wr.invalidate_rkey", offset_of!(IbvSendWr, invalidate_rkey) as u64),
        ("off.ibv_send_wr.wr", offset_of!(IbvSendWr, wr) as u64),
        (
            "off.ibv_send_wr.wr.rdma.remote_addr",
            (offset_of!(IbvSendWr, wr) + offset_of!(IbvSendWrRdma, remote_addr)) as u64,
        ),
        (
            "off.ibv_send_wr.wr.rdma.rkey",
            (offset_of!(IbvSendWr, wr) + offset_of!(IbvSendWrRdma, rkey)) as u64,
        ),
        ("off.ibv_send_wr.bind_mw", offset_of!(IbvSendWr, bind_mw) as u64),
        (
            "off.ibv_send_wr.bind_mw.mw",
            (offset_of!(IbvSendWr, bind_mw) + offset_of!(IbvSendWrBindMw, mw)) as u64,
        ),
        (
            "off.ibv_send_wr.bind_mw.rkey",
            (offset_of!(IbvSendWr, bind_mw) + offset_of!(IbvSendWrBindMw, rkey)) as u64,
        ),
        (
            "off.ibv_send_wr.bind_mw.bind_info",
            (offset_of!(IbvSendWr, bind_mw) + offset_of!(IbvSendWrBindMw, bind_info)) as u64,
        ),
        ("sizeof.ibv_wc", size_of::<IbvWc>() as u64),
        ("alignof.ibv_wc", align_of::<IbvWc>() as u64),
        ("off.ibv_wc.wr_id", offset_of!(IbvWc, wr_id) as u64),
        ("off.ibv_wc.status", offset_of!(IbvWc, status) as u64),
        ("off.ibv_wc.opcode", offset_of!(IbvWc, opcode) as u64),
        ("off.ibv_wc.vendor_err", offset_of!(IbvWc, vendor_err) as u64),
        ("off.ibv_wc.byte_len", offset_of!(IbvWc, byte_len) as u64),
        ("sizeof.ibv_gid_entry", size_of::<IbvGidEntry>() as u64),
        ("alignof.ibv_gid_entry", align_of::<IbvGidEntry>() as u64),
        ("off.ibv_gid_entry.gid", offset_of!(IbvGidEntry, gid) as u64),
        ("off.ibv_gid_entry.gid_index", offset_of!(IbvGidEntry, gid_index) as u64),
        ("off.ibv_gid_entry.port_num", offset_of!(IbvGidEntry, port_num) as u64),
        ("off.ibv_gid_entry.gid_type", offset_of!(IbvGidEntry, gid_type) as u64),
        ("off.ibv_gid_entry.ndev_ifindex", offset_of!(IbvGidEntry, ndev_ifindex) as u64),
        ("sizeof.ibv_device_attr", size_of::<IbvDeviceAttr>() as u64),
        ("alignof.ibv_device_attr", align_of::<IbvDeviceAttr>() as u64),
        ("off.ibv_device_attr.fw_ver", offset_of!(IbvDeviceAttr, fw_ver) as u64),
        ("off.ibv_device_attr.node_guid", offset_of!(IbvDeviceAttr, node_guid) as u64),
        ("off.ibv_device_attr.max_qp_wr", offset_of!(IbvDeviceAttr, max_qp_wr) as u64),
        ("off.ibv_device_attr.device_cap_flags", offset_of!(IbvDeviceAttr, device_cap_flags) as u64),
        ("off.ibv_device_attr.max_sge", offset_of!(IbvDeviceAttr, max_sge) as u64),
        ("off.ibv_device_attr.max_sge_rd", offset_of!(IbvDeviceAttr, max_sge_rd) as u64),
        ("off.ibv_device_attr.max_qp_rd_atom", offset_of!(IbvDeviceAttr, max_qp_rd_atom) as u64),
        (
            "off.ibv_device_attr.max_qp_init_rd_atom",
            offset_of!(IbvDeviceAttr, max_qp_init_rd_atom) as u64,
        ),
        ("off.ibv_device_attr.phys_port_cnt", offset_of!(IbvDeviceAttr, phys_port_cnt) as u64),
        ("sizeof.ibv_port_attr", size_of::<IbvPortAttr>() as u64),
        ("alignof.ibv_port_attr", align_of::<IbvPortAttr>() as u64),
        ("off.ibv_port_attr.state", offset_of!(IbvPortAttr, state) as u64),
        ("off.ibv_port_attr.max_mtu", offset_of!(IbvPortAttr, max_mtu) as u64),
        ("off.ibv_port_attr.active_mtu", offset_of!(IbvPortAttr, active_mtu) as u64),
        ("off.ibv_port_attr.gid_tbl_len", offset_of!(IbvPortAttr, gid_tbl_len) as u64),
        ("off.ibv_port_attr.lid", offset_of!(IbvPortAttr, lid) as u64),
        ("off.ibv_port_attr.phys_state", offset_of!(IbvPortAttr, phys_state) as u64),
        ("off.ibv_port_attr.link_layer", offset_of!(IbvPortAttr, link_layer) as u64),
        ("off.ibv_port_attr.flags", offset_of!(IbvPortAttr, flags) as u64),
        ("off.ibv_port_attr.port_cap_flags2", offset_of!(IbvPortAttr, port_cap_flags2) as u64),
        ("sizeof.ibv_qp_cap", size_of::<IbvQpCap>() as u64),
        ("alignof.ibv_qp_cap", align_of::<IbvQpCap>() as u64),
        ("off.ibv_qp_cap.max_send_wr", offset_of!(IbvQpCap, max_send_wr) as u64),
        ("off.ibv_qp_cap.max_recv_wr", offset_of!(IbvQpCap, max_recv_wr) as u64),
        ("off.ibv_qp_cap.max_send_sge", offset_of!(IbvQpCap, max_send_sge) as u64),
        ("off.ibv_qp_cap.max_recv_sge", offset_of!(IbvQpCap, max_recv_sge) as u64),
        ("off.ibv_qp_cap.max_inline_data", offset_of!(IbvQpCap, max_inline_data) as u64),
        ("sizeof.ibv_qp_init_attr", size_of::<IbvQpInitAttr>() as u64),
        ("alignof.ibv_qp_init_attr", align_of::<IbvQpInitAttr>() as u64),
        ("off.ibv_qp_init_attr.qp_context", offset_of!(IbvQpInitAttr, qp_context) as u64),
        ("off.ibv_qp_init_attr.send_cq", offset_of!(IbvQpInitAttr, send_cq) as u64),
        ("off.ibv_qp_init_attr.recv_cq", offset_of!(IbvQpInitAttr, recv_cq) as u64),
        ("off.ibv_qp_init_attr.srq", offset_of!(IbvQpInitAttr, srq) as u64),
        ("off.ibv_qp_init_attr.cap", offset_of!(IbvQpInitAttr, cap) as u64),
        ("off.ibv_qp_init_attr.qp_type", offset_of!(IbvQpInitAttr, qp_type) as u64),
        ("off.ibv_qp_init_attr.sq_sig_all", offset_of!(IbvQpInitAttr, sq_sig_all) as u64),
        ("sizeof.ibv_global_route", size_of::<IbvGlobalRoute>() as u64),
        ("alignof.ibv_global_route", align_of::<IbvGlobalRoute>() as u64),
        ("off.ibv_global_route.dgid", offset_of!(IbvGlobalRoute, dgid) as u64),
        ("off.ibv_global_route.flow_label", offset_of!(IbvGlobalRoute, flow_label) as u64),
        ("off.ibv_global_route.sgid_index", offset_of!(IbvGlobalRoute, sgid_index) as u64),
        ("off.ibv_global_route.hop_limit", offset_of!(IbvGlobalRoute, hop_limit) as u64),
        ("off.ibv_global_route.traffic_class", offset_of!(IbvGlobalRoute, traffic_class) as u64),
        ("sizeof.ibv_ah_attr", size_of::<IbvAhAttr>() as u64),
        ("alignof.ibv_ah_attr", align_of::<IbvAhAttr>() as u64),
        ("off.ibv_ah_attr.grh", offset_of!(IbvAhAttr, grh) as u64),
        ("off.ibv_ah_attr.dlid", offset_of!(IbvAhAttr, dlid) as u64),
        ("off.ibv_ah_attr.sl", offset_of!(IbvAhAttr, sl) as u64),
        ("off.ibv_ah_attr.src_path_bits", offset_of!(IbvAhAttr, src_path_bits) as u64),
        ("off.ibv_ah_attr.static_rate", offset_of!(IbvAhAttr, static_rate) as u64),
        ("off.ibv_ah_attr.is_global", offset_of!(IbvAhAttr, is_global) as u64),
        ("off.ibv_ah_attr.port_num", offset_of!(IbvAhAttr, port_num) as u64),
        ("sizeof.ibv_qp_attr", size_of::<IbvQpAttr>() as u64),
        ("alignof.ibv_qp_attr", align_of::<IbvQpAttr>() as u64),
        ("off.ibv_qp_attr.qp_state", offset_of!(IbvQpAttr, qp_state) as u64),
        ("off.ibv_qp_attr.path_mtu", offset_of!(IbvQpAttr, path_mtu) as u64),
        ("off.ibv_qp_attr.rq_psn", offset_of!(IbvQpAttr, rq_psn) as u64),
        ("off.ibv_qp_attr.sq_psn", offset_of!(IbvQpAttr, sq_psn) as u64),
        ("off.ibv_qp_attr.dest_qp_num", offset_of!(IbvQpAttr, dest_qp_num) as u64),
        ("off.ibv_qp_attr.qp_access_flags", offset_of!(IbvQpAttr, qp_access_flags) as u64),
        ("off.ibv_qp_attr.cap", offset_of!(IbvQpAttr, cap) as u64),
        ("off.ibv_qp_attr.ah_attr", offset_of!(IbvQpAttr, ah_attr) as u64),
        ("off.ibv_qp_attr.alt_ah_attr", offset_of!(IbvQpAttr, alt_ah_attr) as u64),
        ("off.ibv_qp_attr.pkey_index", offset_of!(IbvQpAttr, pkey_index) as u64),
        ("off.ibv_qp_attr.max_rd_atomic", offset_of!(IbvQpAttr, max_rd_atomic) as u64),
        ("off.ibv_qp_attr.max_dest_rd_atomic", offset_of!(IbvQpAttr, max_dest_rd_atomic) as u64),
        ("off.ibv_qp_attr.min_rnr_timer", offset_of!(IbvQpAttr, min_rnr_timer) as u64),
        ("off.ibv_qp_attr.port_num", offset_of!(IbvQpAttr, port_num) as u64),
        ("off.ibv_qp_attr.timeout", offset_of!(IbvQpAttr, timeout) as u64),
        ("off.ibv_qp_attr.retry_cnt", offset_of!(IbvQpAttr, retry_cnt) as u64),
        ("off.ibv_qp_attr.rnr_retry", offset_of!(IbvQpAttr, rnr_retry) as u64),
        ("off.ibv_qp_attr.rate_limit", offset_of!(IbvQpAttr, rate_limit) as u64),
        // libibverbs constants
        ("const.IBV_DEVICE_MEM_WINDOW_TYPE_2B", IBV_DEVICE_MEM_WINDOW_TYPE_2B as u64),
        ("const.IBV_LINK_LAYER_ETHERNET", IBV_LINK_LAYER_ETHERNET as u64),
        ("const.IBV_PORT_ACTIVE", IBV_PORT_ACTIVE as u64),
        ("const.IBV_GID_TYPE_ROCE_V2", IBV_GID_TYPE_ROCE_V2 as u64),
        ("const.IBV_ACCESS_LOCAL_WRITE", IBV_ACCESS_LOCAL_WRITE as u64),
        ("const.IBV_ACCESS_REMOTE_WRITE", IBV_ACCESS_REMOTE_WRITE as u64),
        ("const.IBV_ACCESS_REMOTE_READ", IBV_ACCESS_REMOTE_READ as u64),
        ("const.IBV_ACCESS_MW_BIND", IBV_ACCESS_MW_BIND as u64),
        ("const.IBV_MW_TYPE_2", IBV_MW_TYPE_2 as u64),
        ("const.IBV_QPT_RC", IBV_QPT_RC as u64),
        ("const.IBV_QPS_RESET", IBV_QPS_RESET as u64),
        ("const.IBV_QPS_INIT", IBV_QPS_INIT as u64),
        ("const.IBV_QPS_RTR", IBV_QPS_RTR as u64),
        ("const.IBV_QPS_RTS", IBV_QPS_RTS as u64),
        ("const.IBV_QPS_ERR", IBV_QPS_ERR as u64),
        ("const.IBV_QP_STATE", IBV_QP_STATE as u64),
        ("const.IBV_QP_ACCESS_FLAGS", IBV_QP_ACCESS_FLAGS as u64),
        ("const.IBV_QP_PKEY_INDEX", IBV_QP_PKEY_INDEX as u64),
        ("const.IBV_QP_PORT", IBV_QP_PORT as u64),
        ("const.IBV_QP_AV", IBV_QP_AV as u64),
        ("const.IBV_QP_PATH_MTU", IBV_QP_PATH_MTU as u64),
        ("const.IBV_QP_TIMEOUT", IBV_QP_TIMEOUT as u64),
        ("const.IBV_QP_RETRY_CNT", IBV_QP_RETRY_CNT as u64),
        ("const.IBV_QP_RNR_RETRY", IBV_QP_RNR_RETRY as u64),
        ("const.IBV_QP_RQ_PSN", IBV_QP_RQ_PSN as u64),
        ("const.IBV_QP_MAX_QP_RD_ATOMIC", IBV_QP_MAX_QP_RD_ATOMIC as u64),
        ("const.IBV_QP_MIN_RNR_TIMER", IBV_QP_MIN_RNR_TIMER as u64),
        ("const.IBV_QP_SQ_PSN", IBV_QP_SQ_PSN as u64),
        ("const.IBV_QP_MAX_DEST_RD_ATOMIC", IBV_QP_MAX_DEST_RD_ATOMIC as u64),
        ("const.IBV_QP_DEST_QPN", IBV_QP_DEST_QPN as u64),
        ("const.IBV_WR_RDMA_WRITE", IBV_WR_RDMA_WRITE as u64),
        ("const.IBV_WR_RDMA_READ", IBV_WR_RDMA_READ as u64),
        ("const.IBV_WR_LOCAL_INV", IBV_WR_LOCAL_INV as u64),
        ("const.IBV_WR_BIND_MW", IBV_WR_BIND_MW as u64),
        ("const.IBV_SEND_FENCE", IBV_SEND_FENCE as u64),
        ("const.IBV_SEND_SIGNALED", IBV_SEND_SIGNALED as u64),
        ("const.IBV_WC_SUCCESS", IBV_WC_SUCCESS as u64),
    ];

    assert_eq!(
        c_vals.len(),
        expected.len(),
        "every C probe key must be checked in Rust"
    );
    let mut mismatches = Vec::new();
    for &(key, rust_val) in expected {
        let c_val = c_vals
            .get(key)
            .copied()
            .unwrap_or_else(|| panic!("missing C probe key: {key}"));
        if c_val != rust_val {
            mismatches.push(format!("{key}: C={c_val} != Rust={rust_val}"));
        }
    }
    assert!(mismatches.is_empty(), "ABI mismatches:\n{}", mismatches.join("\n"));
    println!(
        "ABI layout verified: {} exact sizeof/alignof/offsetof/const checks matched",
        expected.len()
    );
}

#[test]
fn host_slab_alloc_copy_external_and_gather_rows() {
    let src = HostSlab::alloc(16 * 4096).expect("alloc src slab");
    let dst = HostSlab::alloc(16 * 4096).expect("alloc dst slab");
    assert_eq!(src.base_addr().get() % HOST_PAGE_ALIGN, 0);
    assert_eq!(dst.base_addr().get() % HOST_PAGE_ALIGN, 0);
    assert!(src.is_owned());
    assert!(!src.is_read_only());

    let mut zeroes = vec![0xffu8; 4096];
    src.read_slice(0, &mut zeroes).expect("read zeroed");
    assert!(zeroes.iter().all(|&b| b == 0));

    let pattern: Vec<u8> = (0..4096).map(|i| ((i * 31 + 7) & 0xff) as u8).collect();
    src.write_slice(4096, &pattern).expect("write slot");
    dst.copy_slot_from(8192, &src, 4096, 4096).expect("copy slot");
    let mut readback = vec![0u8; 4096];
    dst.read_slice(8192, &mut readback).expect("readback");
    assert_eq!(readback, pattern);

    // Overlapping self-copy (`memmove` semantics)
    dst.copy_slot_from(8192 + 512, &dst, 8192, 4096).expect("overlap copy");
    let mut moved = vec![0u8; 4096];
    dst.read_slice(8192 + 512, &mut moved).expect("read moved");
    assert_eq!(moved, pattern);

    // Raw `memcpy_host` helper
    // SAFETY: Both slabs are live 64 KiB allocations.
    unsafe {
        memcpy_host(dst.as_mut_ptr().unwrap(), src.as_ptr().add(4096), 4096).expect("memcpy_host");
    }
    dst.read_slice(0, &mut readback).expect("readback raw");
    assert_eq!(readback, pattern);

    // Populate 64 rows x 256 bytes and test `gather_rows_host` (scattered + contiguous + duplicate)
    let row_bytes = 256usize;
    let num_rows = 64usize;
    for r in 0..num_rows {
        let row: Vec<u8> = (0..row_bytes).map(|j| ((r * 17 + j * 3) & 0xff) as u8).collect();
        src.write_slice(r * row_bytes, &row).expect("write row");
    }
    let row_ids = [10u32, 11, 12, 0, 63, 11, 5, 6];
    let written = src
        .gather_rows_into(row_bytes, num_rows, &row_ids, &dst, 4096)
        .expect("gather rows");
    assert_eq!(written, row_ids.len() * row_bytes);
    for (out_idx, &rid) in row_ids.iter().enumerate() {
        let mut got = vec![0u8; row_bytes];
        let mut want = vec![0u8; row_bytes];
        dst.read_slice(4096 + out_idx * row_bytes, &mut got).expect("read gathered");
        src.read_slice((rid as usize) * row_bytes, &mut want).expect("read source row");
        assert_eq!(got, want, "row mismatch at output index {out_idx}");
    }

    // Out-of-bounds row_id rejected cleanly with zero partial writes
    let bad_ids = [1u32, 64];
    assert_eq!(
        unsafe { gather_rows_host(src.as_ptr(), row_bytes, num_rows, &bad_ids, dst.as_mut_ptr().unwrap()) },
        Err(DriverError::InvalidArgument)
    );

    // External read-only host slab with keep-alive ref-count check
    struct DropTracker {
        _buf: Vec<u8>,
        drops: Arc<AtomicUsize>,
    }
    impl Drop for DropTracker {
        fn drop(&mut self) {
            self.drops.fetch_add(1, Ordering::SeqCst);
        }
    }
    let drops = Arc::new(AtomicUsize::new(0));
    let mut backing = vec![0x5au8; 8192 + 4096];
    let aligned = (backing.as_mut_ptr().addr() + 4095) & !4095;
    let addr = HostAddr::new(aligned).unwrap();
    let ka = DmaKeepAlive::from_arc(Arc::new(DropTracker {
        _buf: backing,
        drops: Arc::clone(&drops),
    }));
    // SAFETY: `aligned..aligned+8192` lies inside `_buf` retained by `ka`.
    let ext = unsafe { ExternalHostSlab::from_raw_parts(addr, 8192, 4096, true, ka) }.unwrap();
    let ro_slab = HostSlab::from_external(ext);
    assert!(!ro_slab.is_owned());
    assert!(ro_slab.is_read_only());
    assert_eq!(ro_slab.as_mut_ptr(), Err(DriverError::InvalidArgument));
    assert_eq!(ro_slab.write_slice(0, &[1, 2, 3]), Err(DriverError::InvalidArgument));
    let mut ro_bytes = [0u8; 64];
    ro_slab.read_slice(0, &mut ro_bytes).expect("read ro slab");
    assert!(ro_bytes.iter().all(|&b| b == 0x5a));
    let held = ro_slab.keep_alive();
    drop(ro_slab);
    assert_eq!(drops.load(Ordering::SeqCst), 0);
    drop(held);
    assert_eq!(drops.load(Ordering::SeqCst), 1);
}

#[test]
fn bootstrap_node_uniqueness_and_cuda_external_types() {
    let b1 = try_bootstrap_node(101).expect("first bootstrap for node 101");
    assert_eq!(b1.node, 101);
    assert!(is_node_registered(101));
    assert_eq!(try_bootstrap_node(101).err(), Some(DriverError::Busy));

    let p1 = try_bootstrap_process(202).expect("first process bootstrap");
    assert_eq!(p1.node, 202);
    assert_eq!(try_bootstrap_process(203).err(), Some(DriverError::Busy));

    // ExternalDeviceSlab & ExternalStream validation
    let valid_addr = DeviceAddr::new(0x1000_0000).unwrap();
    assert!(DeviceAddr::new(0).is_none());
    assert_eq!(
        unsafe { ExternalDeviceSlab::from_raw_parts(valid_addr, 0, None) }.err(),
        Some(DriverError::InvalidArgument)
    );
    let near_max = DeviceAddr::new(u64::MAX - 1023).unwrap();
    assert_eq!(
        unsafe { ExternalDeviceSlab::from_raw_parts(near_max, 4096, None) }.err(),
        Some(DriverError::InvalidArgument)
    );
    let ext_dev = unsafe { ExternalDeviceSlab::from_raw_parts(valid_addr, 4096, None) }.unwrap();
    assert_eq!(ext_dev.base_addr(), valid_addr);
    assert_eq!(ext_dev.byte_len(), 4096);
    assert_eq!(
        unsafe { ExternalStream::from_raw_ptr(ptr::null_mut()) }.err(),
        Some(DriverError::InvalidArgument)
    );

    #[cfg(not(feature = "cuda"))]
    {
        assert_eq!(cuda_ffi::device_count(), Err(DriverError::FeatureDisabled));
        assert_eq!(cuda_ffi::flush_gdr_writes(0), Err(DriverError::FeatureDisabled));
    }
    #[cfg(feature = "cuda")]
    {
        // On CPU-only container without NVIDIA driver, dlopen returns DriverUnavailable cleanly.
        match cuda_ffi::device_count() {
            Ok(n) => println!("CUDA devices detected: {n}"),
            Err(DriverError::DriverUnavailable) | Err(DriverError::Cuda(_)) => {
                println!("CUDA driver unavailable in CPU container (expected)");
            }
            Err(other) => panic!("unexpected CUDA error: {other:?}"),
        }
    }

    // 62-bit inline WR cookie roundtrip + overflow rejection
    for &(id, kind) in &[
        (0u64, WrKind::Data),
        (42, WrKind::BindMw),
        (MAX_INLINE_WR_COOKIE, WrKind::LocalInv),
    ] {
        let packed = pack_wr_cookie(id, kind).expect("pack cookie");
        assert_eq!(unpack_wr_cookie(packed), (id, kind));
    }
    assert_eq!(
        pack_wr_cookie(MAX_INLINE_WR_COOKIE + 1, WrKind::Data),
        Err(DriverError::InvalidArgument)
    );
    #[cfg(not(feature = "rdma"))]
    assert_eq!(rdma_ffi::open_device(None).err(), Some(DriverError::FeatureDisabled));
    #[cfg(feature = "rdma")]
    match rdma_ffi::open_device(None) {
        Ok(dev) => {
            let caps = rdma_ffi::query_device_caps(&dev).expect("query RDMA device caps");
            println!("RDMA device opened via dlopen/dlvsym: caps={caps:?}");
        }
        Err(DriverError::NotFound) => {
            println!("libibverbs.so.1 dlopen + IBVERBS_1.1/1.11 dlvsym verified (0 HCAs in CPU container)");
        }
        Err(other) => panic!("unexpected libibverbs dlopen/dlvsym error: {other:?}"),
    }
}

#[test]
fn uring_direct_io_write_and_read_roundtrip() {
    #[cfg(not(feature = "nvme"))]
    {
        assert_eq!(UringHandle::new(8).err(), Some(DriverError::FeatureDisabled));
    }

    #[cfg(feature = "nvme")]
    {
        let scratch = std::path::PathBuf::from("/data/nvme2/lvjf/workspace8/target/slice3-ffi");
        let dir = if scratch.exists() || std::fs::create_dir_all(&scratch).is_ok() {
            scratch
        } else {
            std::env::temp_dir()
        };
        let file_bytes = 4 * DIRECT_IO_ALIGNMENT;
        let tmp = nvme_ffi::create_temp_direct(dir.to_str().unwrap(), file_bytes)
            .expect("create O_DIRECT temp file");
        assert_eq!(tmp.byte_len(), file_bytes);
        assert!(!tmp.is_read_only());

        // Also test persistent open_path_direct + read-only coexistence + overlap rejection
        let path = dir.join(format!("direct-test-{}.bin", std::process::id()));
        let path_str = path.to_str().unwrap();
        let rw_file = nvme_ffi::open_path_direct(path_str, 0, file_bytes, false, true)
            .expect("open_path_direct rw");
        assert_eq!(
            nvme_ffi::open_path_direct(path_str, 0, file_bytes, false, false).err(),
            Some(DriverError::Busy)
        );
        drop(rw_file);
        let ro1 = nvme_ffi::open_path_direct(path_str, 0, file_bytes, true, false)
            .expect("open_path_direct ro #1");
        let ro2 = nvme_ffi::open_path_direct(path_str, 0, file_bytes, true, false)
            .expect("open_path_direct ro #2");
        assert!(ro1.is_read_only() && ro2.is_read_only());
        drop(ro2);
        drop(ro1);
        let _ = std::fs::remove_file(&path);

        let wbuf = HostSlab::alloc(file_bytes as usize).expect("alloc write slab");
        let rbuf = HostSlab::alloc(file_bytes as usize).expect("alloc read slab");
        let mut expected = vec![0u8; file_bytes as usize];
        for (i, b) in expected.iter_mut().enumerate() {
            *b = ((i.wrapping_mul(131) ^ (i >> 7) ^ 0xa5) & 0xff) as u8;
        }
        wbuf.write_slice(0, &expected).expect("fill write slab");

        match UringHandle::new(16) {
            Err(DriverError::Io(1)) | Err(DriverError::NotSupported) => {
                println!(
                    "io_uring_setup blocked by container seccomp (EPERM/ENOSYS); verifying O_DIRECT pread/pwrite fallback"
                );
                // SAFETY: `wbuf` and `rbuf` are 4 KiB-aligned `file_bytes` slabs.
                let nw = unsafe {
                    libc::pwrite(tmp.fd(), wbuf.as_ptr().cast(), file_bytes as usize, 0)
                };
                assert_eq!(nw, file_bytes as isize);
                let nr = unsafe {
                    libc::pread(tmp.fd(), rbuf.as_mut_ptr().unwrap().cast(), file_bytes as usize, 0)
                };
                assert_eq!(nr, file_bytes as isize);
                let mut got = vec![0u8; file_bytes as usize];
                rbuf.read_slice(0, &mut got).expect("readback");
                assert_eq!(got, expected);
            }
            Err(e) => panic!("unexpected UringHandle::new error: {e:?}"),
            Ok(mut ring) => {
                assert!(ring.sq_capacity() >= 16);
                assert!(ring.cq_capacity() >= ring.sq_capacity());
                // Write 4 x 4 KiB blocks with distinct cookies
                for blk in 0u64..4 {
                    let off = blk * DIRECT_IO_ALIGNMENT;
                    // SAFETY: `wbuf` stays live and 4 KiB-aligned until all CQEs are reaped.
                    unsafe {
                        ring.stage_io(
                            tmp.fd(),
                            off,
                            wbuf.as_mut_ptr().unwrap().add(off as usize),
                            DIRECT_IO_ALIGNMENT as u32,
                            1000 + blk,
                            true,
                        )
                        .expect("stage write");
                    }
                }
                assert_eq!(ring.submit(4).expect("submit writes"), 4);
                let mut reaped = BTreeMap::new();
                let mut cqes = [(0u64, 0i32); 8];
                while reaped.len() < 4 {
                    ring.wait_one().expect("wait write cqe");
                    let n = ring.poll_cqes(&mut cqes);
                    for &(id, res) in &cqes[..n] {
                        reaped.insert(id, res);
                    }
                }
                for blk in 0u64..4 {
                    assert_eq!(reaped.get(&(1000 + blk)), Some(&(DIRECT_IO_ALIGNMENT as i32)));
                }

                // Read back all 4 blocks via io_uring
                for blk in 0u64..4 {
                    let off = blk * DIRECT_IO_ALIGNMENT;
                    // SAFETY: `rbuf` stays live and 4 KiB-aligned until all CQEs are reaped.
                    unsafe {
                        ring.stage_io(
                            tmp.fd(),
                            off,
                            rbuf.as_mut_ptr().unwrap().add(off as usize),
                            DIRECT_IO_ALIGNMENT as u32,
                            2000 + blk,
                            false,
                        )
                        .expect("stage read");
                    }
                }
                assert_eq!(ring.submit(4).expect("submit reads"), 4);
                reaped.clear();
                while reaped.len() < 4 {
                    ring.wait_one().expect("wait read cqe");
                    let n = ring.poll_cqes(&mut cqes);
                    for &(id, res) in &cqes[..n] {
                        reaped.insert(id, res);
                    }
                }
                for blk in 0u64..4 {
                    assert_eq!(reaped.get(&(2000 + blk)), Some(&(DIRECT_IO_ALIGNMENT as i32)));
                }
                let mut got = vec![0u8; file_bytes as usize];
                rbuf.read_slice(0, &mut got).expect("readback uring");
                assert_eq!(got, expected, "io_uring O_DIRECT roundtrip data corruption");
                println!("io_uring O_DIRECT 4x4KiB write+read roundtrip PASSED with zero corruption");
            }
        }
    }
}

fn poll_fd(fd: i32, events: i16, timeout_ms: i32) {
    let mut pfd = libc::pollfd {
        fd,
        events,
        revents: 0,
    };
    // SAFETY: `pfd` is a valid single-element `pollfd` slice.
    let rc = unsafe { libc::poll(&mut pfd, 1, timeout_ms) };
    assert!(rc >= 0, "libc::poll failed");
}

#[test]
fn tcp_channel_nonblocking_loopback_crc32_and_control_frames() {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let addr = listener.local_addr().expect("local addr");
    let client_stream = TcpStream::connect(addr).expect("connect");
    let (server_stream, _) = listener.accept().expect("accept");
    let tx_fd = client_stream.as_raw_fd();
    let rx_fd = server_stream.as_raw_fd();

    let mut tx = TcpChannel::new(client_stream).expect("tx channel");
    let mut rx = TcpChannel::new(server_stream).expect("rx channel");
    assert_eq!(rx.try_recv_frame(), Ok(None));

    // Verify all 4 control frame variants over loopback
    let controls = [
        ControlFrame::QpEndpoint(QpEndpointFrame {
            node_id: 7,
            qpn: 0x1234,
            psn: 0x5678,
            lid: 42,
            mtu: 5,
            max_rd_atomic: 16,
            is_global: true,
            gid: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
        }),
        ControlFrame::GrantCap(GrantCapFrame {
            grant_tag: 99,
            slot_id: 12,
            remote_addr: 0x7f00_0000_1000,
            byte_len: 65536,
            rkey: 0xdead_beef,
            writable: true,
        }),
        ControlFrame::ReleaseCap(ReleaseCapFrame {
            grant_tag: 99,
            slot_id: 12,
        }),
        ControlFrame::RevokeFence(RevokeFenceFrame {
            grant_tag: 99,
            fence_seq: 555,
            rkey: 0xdead_beef,
        }),
    ];
    for frame in &controls {
        tx.send_control(frame).expect("send control");
        while tx.has_pending_tx() {
            poll_fd(tx_fd, libc::POLLOUT, 1000);
            tx.flush_tx().expect("flush control");
        }
    }
    for expected in &controls {
        let got = loop {
            if let Some(f) = rx.try_recv_control().expect("recv control") {
                break f;
            }
            poll_fd(rx_fd, libc::POLLIN, 1000);
        };
        assert_eq!(got, *expected);
    }

    // Large 256 KiB frame exercising non-blocking partial TX/RX ring buffers
    let big: Vec<u8> = (0..256 * 1024).map(|i| (i % 251) as u8).collect();
    tx.enqueue_frame(&big).expect("enqueue big");
    let got_big = loop {
        if tx.has_pending_tx() {
            tx.flush_tx().expect("flush big");
        }
        if let Some(frame) = rx.try_recv_frame().expect("recv big") {
            break frame;
        }
        poll_fd(rx_fd, libc::POLLIN, 50);
    };
    assert_eq!(got_big, big);

    // CRC32 corruption rejection test
    let mut raw_client = TcpStream::connect(addr).expect("connect corrupt");
    let (raw_server, _) = listener.accept().expect("accept corrupt");
    let rx2_fd = raw_server.as_raw_fd();
    let mut rx2 = TcpChannel::new(raw_server).expect("rx2 channel");
    let payload = b"integrity-protected-payload";
    let bad_crc = crc32_ieee(payload) ^ 0x0000_0001;
    let mut wire = Vec::new();
    wire.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    wire.extend_from_slice(payload);
    wire.extend_from_slice(&bad_crc.to_le_bytes());
    raw_client.write_all(&wire).expect("write corrupt frame");
    let err = loop {
        match rx2.try_recv_frame() {
            Ok(None) => poll_fd(rx2_fd, libc::POLLIN, 1000),
            Ok(Some(_)) => panic!("corrupted CRC32 frame was accepted"),
            Err(e) => break e,
        }
    };
    assert_eq!(err, DriverError::Protocol);
}

#[test]
fn binary_has_zero_driver_dt_needed() {
    let exe = std::env::current_exe().expect("current_exe");
    let out = Command::new("readelf")
        .args(["-d"])
        .arg(&exe)
        .output()
        .expect("run readelf -d");
    assert!(out.status.success(), "readelf failed");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let needed: Vec<&str> = stdout.lines().filter(|l| l.contains("(NEEDED)")).collect();
    println!("DT_NEEDED entries:\n{}", needed.join("\n"));
    for forbidden in ["libcuda", "libcudart", "libibverbs", "liburing"] {
        assert!(
            !needed.iter().any(|l| l.contains(forbidden)),
            "forbidden DT_NEEDED dependency {forbidden} found in {:?}",
            needed
        );
    }
}
