//! Four SOTA Hopper (`sm_90a`, `8×H20` NV18 NVSwitch) multi-GPU collective kernels authored
//! via `verikernel-dsl`, byte-synced under `verikernel/corpus/sota_multigpu_sm90a/`, certified
//! across all 5 domains in Dual-SMT (`Z3 ∧ CVC5`), verified 0-spill by `ptxas -arch=sm_90a`,
//! SASS-checked for P2P multicast isolation, and validated in `W = 8` multi-step rollover
//! lockstep simulation against `eval_op_spec`.

#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use verikernel::hw_numerics::{bf16_to_f32, f32_to_bf16_rn};
use verikernel::ptx::parse_ptx;
use verikernel::sim::{MultiGpuSimConfig, MultiGpuSimState, simulate_multigpu_with_spec};
use verikernel::smt::SolverMode;
use verikernel::spec::{
    BufferAccess, BufferElemInvariant, ConcreteInputs, DimBound, ErrorTolerance, LaunchBinding,
    MultiGpuBinding, NumericsMode, NumericsPolicy, OpSpec, ParamSpec, PointwiseOp, ReduceKind,
    ScatterMode, SpecDType, SymmetricBufferView, SyncChannelDecl, SyncChannelKind, TensorNode,
    ToleranceScale, ValueRange, eval_op_spec,
};
use verikernel::verify::{Domain, DomainStatus, Verdict, VerifyConfig, verify_ptx};
use verikernel_dsl::{AtomicScope, KernelBuilder, Reg32, Reg64};

const WORLD_SIZE: u32 = 8;

struct MultiGpuKernelArtifact {
    name: &'static str,
    uses_multimem: bool,
    ptx: String,
    spec: OpSpec,
    launch: LaunchBinding,
}

fn verikernel_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("verikernel/verifier parent")
        .to_path_buf()
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut hex = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{b:02x}");
    }
    hex
}

// ============================================================================
// Shared DSL Sync Building Blocks (Wraparound-Safe `.sys` Barriers)
// ============================================================================

/// Emits a warp-parallel `PeerMailbox` `.sys` release-acquire barrier across `WORLD_SIZE` ranks
/// (`tid.x < WORLD_SIZE` lanes exchange signals in parallel, framed by CTA `bar.sync 0`).
fn emit_peer_mailbox_barrier(
    kb: &mut KernelBuilder,
    ctaid: Reg32,
    tid: Reg32,
    rank: Reg32,
    mb_peers: Reg64,
    mb_local: Reg64,
    target_epoch: Reg32,
) {
    kb.bar_sync();
    let p_lane = kb.setp_lt_u32_imm(tid, WORLD_SIZE);
    kb.if_then(p_lane, |kb| {
        let peer_ptr_addr = kb.global_addr_1d(mb_peers, tid, 8);
        let peer_mb_base = kb.ld_global_u64(peer_ptr_addr, 0);
        let remote_slot = kb.mad_lo_u32_imm(ctaid, WORLD_SIZE, rank);
        let remote_addr = kb.global_addr_1d(peer_mb_base, remote_slot, 4);
        kb.st_release_global_u32(AtomicScope::Sys, remote_addr, target_epoch);

        let local_slot = kb.mad_lo_u32_imm(ctaid, WORLD_SIZE, tid);
        let local_addr = kb.global_addr_1d(mb_local, local_slot, 4);
        kb.spin_acquire_u32_at_least(AtomicScope::Sys, local_addr, target_epoch);
    });
    kb.bar_sync();
}

/// Commits the final persistent per-CTA step epoch from thread 0 (`st.global.b32 [p_epoch + cta*4], epoch`).
fn emit_epoch_commit(kb: &mut KernelBuilder, tid: Reg32, epoch_addr: Reg64, final_epoch: Reg32) {
    let p0 = kb.setp_eq_u32_imm(tid, 0);
    kb.if_then(p0, |kb| {
        kb.st_global_b32(epoch_addr, final_epoch);
    });
}

// ============================================================================
// Kernel 1: `nvls_allreduce_bf16_multimem` (Hopper `sm_90a` NVSwitch NVLS)
// ============================================================================

fn emit_nvls_allreduce_bf16_multimem() -> MultiGpuKernelArtifact {
    // 256 threads/CTA * 8 unrolled 16B transactions * 8 bf16/tx = 16,384 bf16/rank/CTA.
    // Across 8 ranks: 131,072 bf16 (256 KB) per CTA -> 128 CTAs covers 32 MB/rank with
    // 100% simultaneous SM residency on 78-SM H20 and 4-wide pipelined NVSwitch ILP.
    const ELEMS_PER_RANK_CTA: u32 = 16_384;
    const ELEMS_PER_CTA: u32 = ELEMS_PER_RANK_CTA * WORLD_SIZE; // 131_072
    const MAX_CTAS: u32 = 256;

    let mut kb = KernelBuilder::new_sm90a("k_nvls_allreduce_bf16_multimem");
    let p_x_mc = kb.param_ptr("p_x_mc");
    let p_out_mc = kb.param_ptr("p_out_mc");
    let _p_n = kb.param_u32("n");
    let rank = kb.param_u32("p_rank");
    let p_epoch = kb.param_ptr("p_epoch");
    let p_mc_cnt = kb.param_ptr("p_mc_cnt");
    let p_cnt_local = kb.param_ptr("p_cnt_local");

    let ctaid = kb.ctaid_x();
    let tid = kb.tid_x();

    let epoch_addr = kb.global_addr_1d(p_epoch, ctaid, 4);
    let mc_cnt_addr = kb.global_addr_1d(p_mc_cnt, ctaid, 4);
    let local_cnt_addr = kb.global_addr_1d(p_cnt_local, ctaid, 4);

    let ep0 = kb.ld_global_u32(epoch_addr);
    let ep1 = kb.add_u32_imm(ep0, 1);
    let ep2 = kb.add_u32_imm(ep0, 2);
    let target1 = kb.mul_lo_u32_imm(ep1, WORLD_SIZE);
    let target2 = kb.mul_lo_u32_imm(ep2, WORLD_SIZE);

    // Entry NVSwitch MulticastCounter .sys barrier (step +1).
    kb.bar_sync();
    let p0 = kb.setp_eq_u32_imm(tid, 0);
    kb.if_then(p0, |kb| {
        kb.multimem_red_release_add_u32(AtomicScope::Sys, mc_cnt_addr, 1);
        kb.spin_acquire_u32_at_least(AtomicScope::Sys, local_cnt_addr, target1);
    });
    kb.bar_sync();

    // Disjoint 1/W SPMD slice: rank `r` reduces and multicasts `[ctaid*131072 + r*16384 .. +16384)`.
    // Two 4-wide ILP batches hide NVSwitch round-trip latency with 0 register spills.
    let cta_base = kb.mul_lo_u32_imm(ctaid, ELEMS_PER_CTA);
    let rank_base = kb.mad_lo_u32_imm(rank, ELEMS_PER_RANK_CTA, cta_base);
    let th_base = kb.mad_lo_u32_imm(tid, 8, rank_base);
    let byte_off = kb.mul_wide_u32_imm(th_base, 2);
    let x_base = kb.add_u64(p_x_mc, byte_off);
    let out_base = kb.add_u64(p_out_mc, byte_off);

    // Stride between consecutive unrolled chunks = 256 threads * 16 bytes = 4096 bytes.
    for batch in 0..2u64 {
        let mut x_addrs = [x_base; 4];
        let mut out_addrs = [out_base; 4];
        let mut vals = [[tid; 4]; 4];
        for u in 0..4u64 {
            let off = (batch * 4 + u) * 4096;
            x_addrs[u as usize] = if off == 0 {
                x_base
            } else {
                kb.add_u64_imm(x_base, off)
            };
            out_addrs[u as usize] = if off == 0 {
                out_base
            } else {
                kb.add_u64_imm(out_base, off)
            };
            vals[u as usize] =
                kb.multimem_ld_reduce_add_v4_bf16x2_acc_f32(AtomicScope::Sys, x_addrs[u as usize]);
        }
        for u in 0..4usize {
            kb.multimem_st_v4_bf16x2(AtomicScope::Sys, out_addrs[u], vals[u]);
        }
    }

    // Exit NVSwitch MulticastCounter .sys barrier (step +2) + commit epoch + alias proxy fence.
    kb.bar_sync();
    kb.if_then(p0, |kb| {
        kb.multimem_red_release_add_u32(AtomicScope::Sys, mc_cnt_addr, 1);
        kb.spin_acquire_u32_at_least(AtomicScope::Sys, local_cnt_addr, target2);
        kb.st_global_b32(epoch_addr, ep2);
    });
    kb.bar_sync();
    kb.fence_proxy_alias();

    let (ptx, static_smem_bytes) = kb.finish();

    let mut dims = BTreeMap::new();
    dims.insert(
        "W".into(),
        DimBound {
            eq: Some(u64::from(WORLD_SIZE)),
            ..Default::default()
        },
    );
    dims.insert(
        "N".into(),
        DimBound {
            min: Some(u64::from(ELEMS_PER_CTA)),
            max: Some(u64::from(ELEMS_PER_CTA) * u64::from(MAX_CTAS)),
            multiple_of: Some(u64::from(ELEMS_PER_CTA)),
            ..Default::default()
        },
    );
    let spec = OpSpec {
        op_name: "nvls_allreduce_bf16_multimem".into(),
        dims,
        params: vec![
            ParamSpec::Buffer {
                name: "x".into(),
                dtype: SpecDType::Bf16,
                shape: vec!["W".into(), "N".into()],
                access: BufferAccess::In,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: Some(ValueRange {
                    min: -4.0,
                    max: 4.0,
                }),
                tolerance: None,
            },
            ParamSpec::Buffer {
                name: "out".into(),
                dtype: SpecDType::Bf16,
                shape: vec!["W".into(), "N".into()],
                access: BufferAccess::Out,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: None,
                tolerance: None,
            },
            ParamSpec::Scalar {
                name: "n".into(),
                dtype: SpecDType::U32,
                positive: true,
                binds_dim: Some("N".into()),
                value_range: None,
            },
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: Some(ErrorTolerance {
                abs_tol: 0.25,
                rel_tol: 0.02,
                scale: ToleranceScale::Magnitude,
            }),
        },
        math: vec![TensorNode::Reduce {
            out: "out".into(),
            input: "x".into(),
            axis: Some(0),
            kind: ReduceKind::Sum,
            keepdims: true,
            eps: None,
        }],
    };

    let mut buffer_views = BTreeMap::new();
    buffer_views.insert(
        "p_x_mc".into(),
        SymmetricBufferView::Multicast { buffer: "x".into() },
    );
    buffer_views.insert(
        "p_out_mc".into(),
        SymmetricBufferView::Multicast {
            buffer: "out".into(),
        },
    );
    let mut sync_channels = BTreeMap::new();
    sync_channels.insert(
        "mc_bar".into(),
        SyncChannelDecl {
            max_ctas: MAX_CTAS,
            epoch_param: "p_epoch".into(),
            kind: SyncChannelKind::MulticastCounter {
                mc_param: "p_mc_cnt".into(),
                local_buf_param: "p_cnt_local".into(),
            },
        },
    );
    let launch = LaunchBinding {
        entry: "k_nvls_allreduce_bf16_multimem".into(),
        target_sm: "sm_90a".into(),
        cuda_minor_version: 0,
        block: [256, 1, 1],
        grid: [format!("N / {ELEMS_PER_CTA}"), "1".into(), "1".into()],
        static_smem_bytes,
        dynamic_smem_bytes: 0,
        max_smem_limit: 98_304,
        cluster_ctas: 1,
        non_portable_cluster_optin: false,
        pdl: false,
        pdl_dependent: Vec::new(),
        arg_map: Vec::new(),
        tensor_maps: BTreeMap::new(),
        multi_gpu: Some(MultiGpuBinding {
            world_dim: "W".into(),
            rank_param: "p_rank".into(),
            buffer_views,
            sync_channels,
        }),
    };
    MultiGpuKernelArtifact {
        name: "nvls_allreduce_bf16_multimem",
        uses_multimem: true,
        ptx,
        spec,
        launch,
    }
}

// ============================================================================
// Kernel 2: `p2p_allreduce_bf16_oneshot` (Low-Latency Direct VMM P2P 1-Shot)
// ============================================================================

fn emit_p2p_allreduce_bf16_oneshot() -> MultiGpuKernelArtifact {
    // 256 threads/CTA * 8 bf16/thread (16B) = 2048 bf16 (4 KB) per CTA.
    // Zero `multimem` SASS; direct NVLink peer reads + FP32 register accumulation.
    const ELEMS_PER_CTA: u32 = 2048;
    const MAX_CTAS: u32 = 128;

    let mut kb = KernelBuilder::new_sm90a("k_p2p_allreduce_bf16_oneshot");
    let p_x_peers = kb.param_ptr("p_x_peers");
    let p_out = kb.param_ptr("p_out");
    let _p_n = kb.param_u32("n");
    let rank = kb.param_u32("p_rank");
    let p_epoch = kb.param_ptr("p_epoch");
    let p_mb_peers = kb.param_ptr("p_mb_peers");
    let p_mb_local = kb.param_ptr("p_mb_local");

    let ctaid = kb.ctaid_x();
    let tid = kb.tid_x();

    let epoch_addr = kb.global_addr_1d(p_epoch, ctaid, 4);
    let ep0 = kb.ld_global_u32(epoch_addr);
    let ep1 = kb.add_u32_imm(ep0, 1);
    let ep2 = kb.add_u32_imm(ep0, 2);

    // Entry PeerMailbox .sys barrier (step +1).
    emit_peer_mailbox_barrier(&mut kb, ctaid, tid, rank, p_mb_peers, p_mb_local, ep1);

    // Preload all 8 peer base pointers and compute 16-byte aligned element byte offset.
    let cta_base = kb.mul_lo_u32_imm(ctaid, ELEMS_PER_CTA);
    let elem_idx = kb.mad_lo_u32_imm(tid, 8, cta_base);
    let byte_off = kb.mul_wide_u32_imm(elem_idx, 2);

    let mut peer_ptrs = [p_out; 8];
    for (p, slot) in peer_ptrs.iter_mut().enumerate() {
        let base = kb.ld_global_u64(p_x_peers, (p * 8) as i32);
        *slot = kb.add_u64(base, byte_off);
    }

    // Issue peer 0 load and initialize 8 FP32 accumulators.
    let v0 = kb.ld_global_v4_b32(peer_ptrs[0], 0);
    let mut acc = [kb.const_f32(0.0); 8];
    for word in 0..4usize {
        let (lo, hi) = kb.unpack_bf16x2_to_f32(v0[word]);
        acc[2 * word] = lo;
        acc[2 * word + 1] = hi;
    }

    // Accumulate peers 1..7 in FP32.
    for &peer_ptr in peer_ptrs.iter().skip(1) {
        let vp = kb.ld_global_v4_b32(peer_ptr, 0);
        for word in 0..4usize {
            let (lo, hi) = kb.unpack_bf16x2_to_f32(vp[word]);
            acc[2 * word] = kb.add_f32(acc[2 * word], lo);
            acc[2 * word + 1] = kb.add_f32(acc[2 * word + 1], hi);
        }
    }

    // Pack 8 FP32 sums back to 4 bf16x2 words and store locally (16B coalesced).
    let out_words = [
        kb.cvt_rn_bf16x2_f32(acc[1], acc[0]),
        kb.cvt_rn_bf16x2_f32(acc[3], acc[2]),
        kb.cvt_rn_bf16x2_f32(acc[5], acc[4]),
        kb.cvt_rn_bf16x2_f32(acc[7], acc[6]),
    ];
    let out_addr = kb.add_u64(p_out, byte_off);
    kb.st_global_v4_b32(out_addr, 0, out_words);

    // Exit PeerMailbox .sys barrier (step +2) + persistent epoch commit.
    emit_peer_mailbox_barrier(&mut kb, ctaid, tid, rank, p_mb_peers, p_mb_local, ep2);
    emit_epoch_commit(&mut kb, tid, epoch_addr, ep2);

    let (ptx, static_smem_bytes) = kb.finish();

    let mut dims = BTreeMap::new();
    dims.insert(
        "W".into(),
        DimBound {
            eq: Some(u64::from(WORLD_SIZE)),
            ..Default::default()
        },
    );
    dims.insert(
        "N".into(),
        DimBound {
            min: Some(u64::from(ELEMS_PER_CTA)),
            max: Some(u64::from(ELEMS_PER_CTA) * u64::from(MAX_CTAS)),
            multiple_of: Some(u64::from(ELEMS_PER_CTA)),
            ..Default::default()
        },
    );
    let spec = OpSpec {
        op_name: "p2p_allreduce_bf16_oneshot".into(),
        dims,
        params: vec![
            ParamSpec::Buffer {
                name: "x".into(),
                dtype: SpecDType::Bf16,
                shape: vec!["W".into(), "N".into()],
                access: BufferAccess::In,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: Some(ValueRange {
                    min: -4.0,
                    max: 4.0,
                }),
                tolerance: None,
            },
            ParamSpec::Buffer {
                name: "out".into(),
                dtype: SpecDType::Bf16,
                shape: vec!["W".into(), "N".into()],
                access: BufferAccess::Out,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: None,
                tolerance: None,
            },
            ParamSpec::Scalar {
                name: "n".into(),
                dtype: SpecDType::U32,
                positive: true,
                binds_dim: Some("N".into()),
                value_range: None,
            },
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: Some(ErrorTolerance {
                abs_tol: 0.25,
                rel_tol: 0.02,
                scale: ToleranceScale::Magnitude,
            }),
        },
        math: vec![TensorNode::Reduce {
            out: "out".into(),
            input: "x".into(),
            axis: Some(0),
            kind: ReduceKind::Sum,
            keepdims: true,
            eps: None,
        }],
    };

    let mut buffer_views = BTreeMap::new();
    buffer_views.insert(
        "p_x_peers".into(),
        SymmetricBufferView::PeerTable { buffer: "x".into() },
    );
    buffer_views.insert(
        "p_out".into(),
        SymmetricBufferView::LocalSlice {
            buffer: "out".into(),
        },
    );
    let mut sync_channels = BTreeMap::new();
    sync_channels.insert(
        "bar".into(),
        SyncChannelDecl {
            max_ctas: MAX_CTAS,
            epoch_param: "p_epoch".into(),
            kind: SyncChannelKind::PeerMailbox {
                peer_table_param: "p_mb_peers".into(),
                local_buf_param: "p_mb_local".into(),
            },
        },
    );
    let launch = LaunchBinding {
        entry: "k_p2p_allreduce_bf16_oneshot".into(),
        target_sm: "sm_90a".into(),
        cuda_minor_version: 0,
        block: [256, 1, 1],
        grid: [format!("N / {ELEMS_PER_CTA}"), "1".into(), "1".into()],
        static_smem_bytes,
        dynamic_smem_bytes: 0,
        max_smem_limit: 98_304,
        cluster_ctas: 1,
        non_portable_cluster_optin: false,
        pdl: false,
        pdl_dependent: Vec::new(),
        arg_map: Vec::new(),
        tensor_maps: BTreeMap::new(),
        multi_gpu: Some(MultiGpuBinding {
            world_dim: "W".into(),
            rank_param: "p_rank".into(),
            buffer_views,
            sync_channels,
        }),
    };
    MultiGpuKernelArtifact {
        name: "p2p_allreduce_bf16_oneshot",
        uses_multimem: false,
        ptx,
        spec,
        launch,
    }
}

// ============================================================================
// Kernel 3: `moe_nvlink_dispatch_bf16` (Token-to-Expert Direct P2P Scatter)
// ============================================================================

fn emit_moe_nvlink_dispatch_bf16() -> MultiGpuKernelArtifact {
    // 256 threads/CTA * 8 bf16/thread (16B) = 2048 hidden elems (4 KB/token).
    // Each CTA dispatches token `ctaid.x` to `K = 2` global expert-token slots in `0..4096`
    // (`dst_rank = slot >> 9`, `local_slot = slot & 511`, null-slot `< 0` suppressed).
    const H: u32 = 2048;
    const K_TOPK: u32 = 2;
    const SLOTS_PER_RANK: u32 = 512;
    const TOTAL_SLOTS: u32 = SLOTS_PER_RANK * WORLD_SIZE; // 4096
    const MAX_TOKENS: u32 = 128;

    let mut kb = KernelBuilder::new_sm90a("k_moe_nvlink_dispatch_bf16");
    let p_x = kb.param_ptr("p_x");
    let p_dst_slot = kb.param_ptr("p_dst_slot");
    let p_recv_peers = kb.param_ptr("p_recv_peers");
    let _p_t = kb.param_u32("t_tokens");
    let rank = kb.param_u32("p_rank");
    let p_epoch = kb.param_ptr("p_epoch");
    let p_mb_peers = kb.param_ptr("p_mb_peers");
    let p_mb_local = kb.param_ptr("p_mb_local");

    let tok = kb.ctaid_x();
    let tid = kb.tid_x();

    let epoch_addr = kb.global_addr_1d(p_epoch, tok, 4);
    let ep0 = kb.ld_global_u32(epoch_addr);
    let ep1 = kb.add_u32_imm(ep0, 1);
    let ep2 = kb.add_u32_imm(ep0, 2);

    // Entry PeerMailbox .sys barrier (step +1): ensure all peers' receive buffers are ready.
    emit_peer_mailbox_barrier(&mut kb, tok, tid, rank, p_mb_peers, p_mb_local, ep1);

    // Load local token row once in 16-byte coalesced vector (8 bf16/thread).
    let x_addr = kb.global_addr_2d(p_x, tok, H * 2, tid, 16);
    let tok_vec = kb.ld_global_v4_b32(x_addr, 0);

    // Scatter token row directly over NVLink P2P to each active routed slot `k in 0..K_TOPK`.
    let slot_row_addr = kb.global_addr_1d(p_dst_slot, tok, K_TOPK * 4);
    for k in 0..K_TOPK {
        let slot = kb.ld_global_s32(slot_row_addr, (k * 4) as i32);
        let p_valid = kb.setp_ge_s32_imm(slot, 0);
        kb.if_then(p_valid, |kb| {
            let dst_rank = kb.shr_u32_imm(slot, 9);
            let local_slot = kb.and_b32_imm(slot, SLOTS_PER_RANK - 1);
            let peer_ptr_addr = kb.global_addr_1d(p_recv_peers, dst_rank, 8);
            let peer_base = kb.ld_global_u64(peer_ptr_addr, 0);
            let dst_addr = kb.global_addr_2d(peer_base, local_slot, H * 2, tid, 16);
            kb.st_global_v4_b32(dst_addr, 0, tok_vec);
        });
    }

    // Exit PeerMailbox .sys barrier (step +2): guarantee all remote P2P writes visible to experts.
    emit_peer_mailbox_barrier(&mut kb, tok, tid, rank, p_mb_peers, p_mb_local, ep2);
    emit_epoch_commit(&mut kb, tid, epoch_addr, ep2);

    let (ptx, static_smem_bytes) = kb.finish();

    let mut dims = BTreeMap::new();
    dims.insert(
        "W".into(),
        DimBound {
            eq: Some(u64::from(WORLD_SIZE)),
            ..Default::default()
        },
    );
    dims.insert(
        "T".into(),
        DimBound {
            min: Some(1),
            max: Some(u64::from(MAX_TOKENS)),
            ..Default::default()
        },
    );
    dims.insert(
        "K".into(),
        DimBound {
            eq: Some(u64::from(K_TOPK)),
            ..Default::default()
        },
    );
    dims.insert(
        "H".into(),
        DimBound {
            eq: Some(u64::from(H)),
            ..Default::default()
        },
    );
    dims.insert(
        "S".into(),
        DimBound {
            eq: Some(u64::from(TOTAL_SLOTS)),
            ..Default::default()
        },
    );
    let spec = OpSpec {
        op_name: "moe_nvlink_dispatch_bf16".into(),
        dims,
        params: vec![
            ParamSpec::Buffer {
                name: "x".into(),
                dtype: SpecDType::Bf16,
                shape: vec!["W".into(), "T".into(), "H".into()],
                access: BufferAccess::In,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: Some(ValueRange {
                    min: -4.0,
                    max: 4.0,
                }),
                tolerance: None,
            },
            ParamSpec::Buffer {
                name: "dst_slot".into(),
                dtype: SpecDType::I32,
                shape: vec!["W".into(), "T".into(), "K".into()],
                access: BufferAccess::In,
                null_slot_protected: false,
                elem_invariant: Some(BufferElemInvariant::UniqueExcept { value: -1 }),
                value_range: Some(ValueRange {
                    min: -1.0,
                    max: f64::from(TOTAL_SLOTS - 1),
                }),
                tolerance: None,
            },
            ParamSpec::Buffer {
                name: "recv_buf".into(),
                dtype: SpecDType::Bf16,
                shape: vec!["S".into(), "H".into()],
                access: BufferAccess::InOut,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: Some(ValueRange {
                    min: -4.0,
                    max: 4.0,
                }),
                tolerance: None,
            },
            ParamSpec::Scalar {
                name: "t_tokens".into(),
                dtype: SpecDType::U32,
                positive: true,
                binds_dim: Some("T".into()),
                value_range: None,
            },
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactBitwise,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: None,
        },
        math: vec![
            TensorNode::Reshape {
                out: "x_exp".into(),
                input: "x".into(),
                shape: vec!["W".into(), "T".into(), "1".into(), "H".into()],
            },
            TensorNode::Scatter {
                out: "recv_buf".into(),
                base: "recv_buf".into(),
                indices: "dst_slot".into(),
                values: "x_exp".into(),
                axis: 0,
                batch_dims: 0,
                mode: ScatterMode::Write,
                null_index: Some(-1),
            },
        ],
    };

    let mut buffer_views = BTreeMap::new();
    buffer_views.insert(
        "p_x".into(),
        SymmetricBufferView::LocalSlice { buffer: "x".into() },
    );
    buffer_views.insert(
        "p_dst_slot".into(),
        SymmetricBufferView::LocalSlice {
            buffer: "dst_slot".into(),
        },
    );
    buffer_views.insert(
        "p_recv_peers".into(),
        SymmetricBufferView::PeerTable {
            buffer: "recv_buf".into(),
        },
    );
    let mut sync_channels = BTreeMap::new();
    sync_channels.insert(
        "bar".into(),
        SyncChannelDecl {
            max_ctas: MAX_TOKENS,
            epoch_param: "p_epoch".into(),
            kind: SyncChannelKind::PeerMailbox {
                peer_table_param: "p_mb_peers".into(),
                local_buf_param: "p_mb_local".into(),
            },
        },
    );
    let launch = LaunchBinding {
        entry: "k_moe_nvlink_dispatch_bf16".into(),
        target_sm: "sm_90a".into(),
        cuda_minor_version: 0,
        block: [256, 1, 1],
        grid: ["T".into(), "1".into(), "1".into()],
        static_smem_bytes,
        dynamic_smem_bytes: 0,
        max_smem_limit: 98_304,
        cluster_ctas: 1,
        non_portable_cluster_optin: false,
        pdl: false,
        pdl_dependent: Vec::new(),
        arg_map: Vec::new(),
        tensor_maps: BTreeMap::new(),
        multi_gpu: Some(MultiGpuBinding {
            world_dim: "W".into(),
            rank_param: "p_rank".into(),
            buffer_views,
            sync_channels,
        }),
    };
    MultiGpuKernelArtifact {
        name: "moe_nvlink_dispatch_bf16",
        uses_multimem: false,
        ptx,
        spec,
        launch,
    }
}

// ============================================================================
// Kernel 4: `moe_nvlink_combine_bf16` (Expert-to-Token Direct P2P Gather-Reduce)
// ============================================================================

fn emit_moe_nvlink_combine_bf16() -> MultiGpuKernelArtifact {
    const H: u32 = 2048;
    const K_TOPK: u32 = 2;
    const SLOTS_PER_RANK: u32 = 512;
    const TOTAL_SLOTS: u32 = SLOTS_PER_RANK * WORLD_SIZE; // 4096
    const MAX_TOKENS: u32 = 128;

    let mut kb = KernelBuilder::new_sm90a("k_moe_nvlink_combine_bf16");
    let p_expert_peers = kb.param_ptr("p_expert_peers");
    let p_src_slot = kb.param_ptr("p_src_slot");
    let p_weights = kb.param_ptr("p_weights");
    let p_out = kb.param_ptr("p_out");
    let _p_t = kb.param_u32("t_tokens");
    let rank = kb.param_u32("p_rank");
    let p_epoch = kb.param_ptr("p_epoch");
    let p_mb_peers = kb.param_ptr("p_mb_peers");
    let p_mb_local = kb.param_ptr("p_mb_local");

    let tok = kb.ctaid_x();
    let tid = kb.tid_x();

    let epoch_addr = kb.global_addr_1d(p_epoch, tok, 4);
    let ep0 = kb.ld_global_u32(epoch_addr);
    let ep1 = kb.add_u32_imm(ep0, 1);
    let ep2 = kb.add_u32_imm(ep0, 2);

    // Entry PeerMailbox .sys barrier (step +1): ensure all peers' expert outputs are ready.
    emit_peer_mailbox_barrier(&mut kb, tok, tid, rank, p_mb_peers, p_mb_local, ep1);

    let slot_row_addr = kb.global_addr_1d(p_src_slot, tok, K_TOPK * 4);
    let w_row_addr = kb.global_addr_1d(p_weights, tok, K_TOPK * 4);

    // k = 0: direct P2P 16-byte load + FP32 weighted initialization.
    let slot0 = kb.ld_global_s32(slot_row_addr, 0);
    let w0 = kb.ld_global_f32(w_row_addr);
    let r0 = kb.shr_u32_imm(slot0, 9);
    let l0 = kb.and_b32_imm(slot0, SLOTS_PER_RANK - 1);
    let peer0_ptr_addr = kb.global_addr_1d(p_expert_peers, r0, 8);
    let peer0_base = kb.ld_global_u64(peer0_ptr_addr, 0);
    let src0_addr = kb.global_addr_2d(peer0_base, l0, H * 2, tid, 16);
    let v0 = kb.ld_global_v4_b32(src0_addr, 0);

    let mut acc = [kb.const_f32(0.0); 8];
    for word in 0..4usize {
        let (lo, hi) = kb.unpack_bf16x2_to_f32(v0[word]);
        acc[2 * word] = kb.mul_f32(lo, w0);
        acc[2 * word + 1] = kb.mul_f32(hi, w0);
    }

    // k = 1: direct P2P 16-byte load + FP32 weighted FMA accumulation.
    let slot1 = kb.ld_global_s32(slot_row_addr, 4);
    let w1_addr = kb.add_u64_imm(w_row_addr, 4);
    let w1 = kb.ld_global_f32(w1_addr);
    let r1 = kb.shr_u32_imm(slot1, 9);
    let l1 = kb.and_b32_imm(slot1, SLOTS_PER_RANK - 1);
    let peer1_ptr_addr = kb.global_addr_1d(p_expert_peers, r1, 8);
    let peer1_base = kb.ld_global_u64(peer1_ptr_addr, 0);
    let src1_addr = kb.global_addr_2d(peer1_base, l1, H * 2, tid, 16);
    let v1 = kb.ld_global_v4_b32(src1_addr, 0);

    for word in 0..4usize {
        let (lo, hi) = kb.unpack_bf16x2_to_f32(v1[word]);
        acc[2 * word] = kb.fma_f32(lo, w1, acc[2 * word]);
        acc[2 * word + 1] = kb.fma_f32(hi, w1, acc[2 * word + 1]);
    }

    // Pack FP32 results to bf16x2 and store to local token output (16B coalesced).
    let out_words = [
        kb.cvt_rn_bf16x2_f32(acc[1], acc[0]),
        kb.cvt_rn_bf16x2_f32(acc[3], acc[2]),
        kb.cvt_rn_bf16x2_f32(acc[5], acc[4]),
        kb.cvt_rn_bf16x2_f32(acc[7], acc[6]),
    ];
    let out_addr = kb.global_addr_2d(p_out, tok, H * 2, tid, 16);
    kb.st_global_v4_b32(out_addr, 0, out_words);

    // Exit PeerMailbox .sys barrier (step +2) + commit epoch (prevents WAR on `expert_out`).
    emit_peer_mailbox_barrier(&mut kb, tok, tid, rank, p_mb_peers, p_mb_local, ep2);
    emit_epoch_commit(&mut kb, tid, epoch_addr, ep2);

    let (ptx, static_smem_bytes) = kb.finish();

    let mut dims = BTreeMap::new();
    dims.insert(
        "W".into(),
        DimBound {
            eq: Some(u64::from(WORLD_SIZE)),
            ..Default::default()
        },
    );
    dims.insert(
        "T".into(),
        DimBound {
            min: Some(1),
            max: Some(u64::from(MAX_TOKENS)),
            ..Default::default()
        },
    );
    dims.insert(
        "K".into(),
        DimBound {
            eq: Some(u64::from(K_TOPK)),
            ..Default::default()
        },
    );
    dims.insert(
        "H".into(),
        DimBound {
            eq: Some(u64::from(H)),
            ..Default::default()
        },
    );
    dims.insert(
        "S".into(),
        DimBound {
            eq: Some(u64::from(TOTAL_SLOTS)),
            ..Default::default()
        },
    );
    let spec = OpSpec {
        op_name: "moe_nvlink_combine_bf16".into(),
        dims,
        params: vec![
            ParamSpec::Buffer {
                name: "expert_out".into(),
                dtype: SpecDType::Bf16,
                shape: vec!["S".into(), "H".into()],
                access: BufferAccess::In,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: Some(ValueRange {
                    min: -4.0,
                    max: 4.0,
                }),
                tolerance: None,
            },
            ParamSpec::Buffer {
                name: "src_slot".into(),
                dtype: SpecDType::I32,
                shape: vec!["W".into(), "T".into(), "K".into()],
                access: BufferAccess::In,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: Some(ValueRange {
                    min: 0.0,
                    max: f64::from(TOTAL_SLOTS - 1),
                }),
                tolerance: None,
            },
            ParamSpec::Buffer {
                name: "weights".into(),
                dtype: SpecDType::F32,
                shape: vec!["W".into(), "T".into(), "K".into()],
                access: BufferAccess::In,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: Some(ValueRange { min: 0.0, max: 1.0 }),
                tolerance: None,
            },
            ParamSpec::Buffer {
                name: "out".into(),
                dtype: SpecDType::Bf16,
                shape: vec!["W".into(), "T".into(), "H".into()],
                access: BufferAccess::Out,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: None,
                tolerance: None,
            },
            ParamSpec::Scalar {
                name: "t_tokens".into(),
                dtype: SpecDType::U32,
                positive: true,
                binds_dim: Some("T".into()),
                value_range: None,
            },
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: Some(ErrorTolerance {
                abs_tol: 0.125,
                rel_tol: 0.02,
                scale: ToleranceScale::Magnitude,
            }),
        },
        math: vec![
            TensorNode::Gather {
                out: "gathered".into(),
                table: "expert_out".into(),
                indices: "src_slot".into(),
                axis: Some(0),
                batch_dims: 0,
            },
            TensorNode::Reshape {
                out: "w_4d".into(),
                input: "weights".into(),
                shape: vec!["W".into(), "T".into(), "K".into(), "1".into()],
            },
            TensorNode::Pointwise {
                out: "weighted".into(),
                func: PointwiseOp::Mul,
                inputs: vec!["gathered".into(), "w_4d".into()],
                const_f64: None,
            },
            TensorNode::Reduce {
                out: "out".into(),
                input: "weighted".into(),
                axis: Some(2),
                kind: ReduceKind::Sum,
                keepdims: false,
                eps: None,
            },
        ],
    };

    let mut buffer_views = BTreeMap::new();
    buffer_views.insert(
        "p_expert_peers".into(),
        SymmetricBufferView::PeerTable {
            buffer: "expert_out".into(),
        },
    );
    buffer_views.insert(
        "p_src_slot".into(),
        SymmetricBufferView::LocalSlice {
            buffer: "src_slot".into(),
        },
    );
    buffer_views.insert(
        "p_weights".into(),
        SymmetricBufferView::LocalSlice {
            buffer: "weights".into(),
        },
    );
    buffer_views.insert(
        "p_out".into(),
        SymmetricBufferView::LocalSlice {
            buffer: "out".into(),
        },
    );
    let mut sync_channels = BTreeMap::new();
    sync_channels.insert(
        "bar".into(),
        SyncChannelDecl {
            max_ctas: MAX_TOKENS,
            epoch_param: "p_epoch".into(),
            kind: SyncChannelKind::PeerMailbox {
                peer_table_param: "p_mb_peers".into(),
                local_buf_param: "p_mb_local".into(),
            },
        },
    );
    let launch = LaunchBinding {
        entry: "k_moe_nvlink_combine_bf16".into(),
        target_sm: "sm_90a".into(),
        cuda_minor_version: 0,
        block: [256, 1, 1],
        grid: ["T".into(), "1".into(), "1".into()],
        static_smem_bytes,
        dynamic_smem_bytes: 0,
        max_smem_limit: 98_304,
        cluster_ctas: 1,
        non_portable_cluster_optin: false,
        pdl: false,
        pdl_dependent: Vec::new(),
        arg_map: Vec::new(),
        tensor_maps: BTreeMap::new(),
        multi_gpu: Some(MultiGpuBinding {
            world_dim: "W".into(),
            rank_param: "p_rank".into(),
            buffer_views,
            sync_channels,
        }),
    };
    MultiGpuKernelArtifact {
        name: "moe_nvlink_combine_bf16",
        uses_multimem: false,
        ptx,
        spec,
        launch,
    }
}

fn all_multigpu_kernels() -> Vec<MultiGpuKernelArtifact> {
    vec![
        emit_nvls_allreduce_bf16_multimem(),
        emit_p2p_allreduce_bf16_oneshot(),
        emit_moe_nvlink_dispatch_bf16(),
        emit_moe_nvlink_combine_bf16(),
    ]
}

fn assert_dual_smt_and_ptxas_zero_spill(art: &MultiGpuKernelArtifact) {
    art.spec
        .validate()
        .unwrap_or_else(|e| panic!("OpSpec invalid for `{}`: {e:?}", art.name));
    let rep = verify_ptx(
        &art.ptx,
        &art.spec,
        &art.launch,
        &VerifyConfig::all_domains(SolverMode::Dual),
    );
    assert_eq!(
        rep.verdict,
        Verdict::Pass,
        "`{}` failed 5-domain Dual-SMT verification:\ndomains={:#?}\nfailures={:#?}",
        art.name,
        rep.domains,
        rep.failures
    );
    for d in [
        Domain::Contract,
        Domain::Sync,
        Domain::Memory,
        Domain::Functional,
        Domain::Numerics,
    ] {
        assert_eq!(
            rep.domains.get(&d),
            Some(&DomainStatus::Pass),
            "`{}` domain {d:?} did not pass",
            art.name
        );
    }

    let tmp_dir = std::env::temp_dir().join(format!(
        "vk_multigpu_ptxas_{}_{}",
        std::process::id(),
        art.name
    ));
    std::fs::create_dir_all(&tmp_dir).expect("mkdir temp ptxas dir");
    let ptx_path = tmp_dir.join(format!("{}.ptx", art.name));
    let cubin_path = tmp_dir.join(format!("{}.cubin", art.name));
    std::fs::write(&ptx_path, &art.ptx).expect("write temp ptx");

    let out = Command::new("ptxas")
        .args(["-O3", "-arch=sm_90a", "-v", "--warn-on-spills", "-o"])
        .arg(&cubin_path)
        .arg(&ptx_path)
        .output()
        .expect("spawn ptxas");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "ptxas -arch=sm_90a failed for `{}`:\n{stderr}",
        art.name
    );
    assert!(
        stderr.contains("0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads"),
        "ptxas reported stack frame or spills for `{}`:\n{stderr}",
        art.name
    );

    if !art.uses_multimem {
        let sass_out = Command::new("cuobjdump")
            .args(["--dump-sass"])
            .arg(&cubin_path)
            .output()
            .expect("spawn cuobjdump");
        assert!(
            sass_out.status.success(),
            "cuobjdump failed for {}",
            art.name
        );
        let sass = String::from_utf8_lossy(&sass_out.stdout);
        for forbidden in ["LDGMC", "STGMC", "REDGMC", "ATOMGMC"] {
            assert!(
                !sass.contains(forbidden),
                "P2P collective `{}` emitted forbidden multicast SASS `{forbidden}`",
                art.name
            );
        }
    }
    let _ = std::fs::remove_dir_all(&tmp_dir);
}

fn synth_bf16(len: usize, seed: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(len * 2);
    for i in 0..len {
        let v = (((i.wrapping_mul(7).wrapping_add(seed * 13)) % 17) as f32 - 8.0) * 0.125;
        out.extend_from_slice(&f32_to_bf16_rn(v).to_le_bytes());
    }
    out
}

fn bf16_to_f32_vec(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| bf16_to_f32(u16::from_le_bytes(c)))
        .collect()
}

// ============================================================================
// Verification, Byte-Sync Corpus & W=8 Multi-Step Rollover Simulation Tests
// ============================================================================

#[test]
fn sota_multigpu_corpora_byte_synced_and_dual_smt_certified() {
    let root = verikernel_root();
    let export = std::env::var("VERIKERNEL_EXPORT_SOTA_CORPORA").as_deref() == Ok("1");
    let kernels = all_multigpu_kernels();
    assert_eq!(kernels.len(), 4);

    for art in &kernels {
        assert_dual_smt_and_ptxas_zero_spill(art);

        let dir = root.join("corpus/sota_multigpu_sm90a").join(art.name);
        let mut exp_spec = serde_json::to_string_pretty(&art.spec).expect("serialize spec");
        exp_spec.push('\n');
        let mut exp_launch = serde_json::to_string_pretty(&art.launch).expect("serialize launch");
        exp_launch.push('\n');

        if export {
            std::fs::create_dir_all(&dir).expect("mkdir corpus entry");
            std::fs::write(dir.join("kernel.ptx"), &art.ptx).expect("write kernel.ptx");
            std::fs::write(dir.join("spec.json"), &exp_spec).expect("write spec.json");
            std::fs::write(dir.join("launch.json"), &exp_launch).expect("write launch.json");
        }

        let got_ptx = std::fs::read_to_string(dir.join("kernel.ptx")).unwrap_or_else(|e| {
            panic!(
                "missing corpus/sota_multigpu_sm90a/{}/kernel.ptx: {e}",
                art.name
            )
        });
        let got_spec = std::fs::read_to_string(dir.join("spec.json")).unwrap_or_else(|e| {
            panic!(
                "missing corpus/sota_multigpu_sm90a/{}/spec.json: {e}",
                art.name
            )
        });
        let got_launch = std::fs::read_to_string(dir.join("launch.json")).unwrap_or_else(|e| {
            panic!(
                "missing corpus/sota_multigpu_sm90a/{}/launch.json: {e}",
                art.name
            )
        });
        assert_eq!(got_ptx, art.ptx, "{} kernel.ptx out of sync", art.name);
        assert_eq!(got_spec, exp_spec, "{} spec.json out of sync", art.name);
        assert_eq!(
            got_launch, exp_launch,
            "{} launch.json out of sync",
            art.name
        );
        let _ = sha256_hex(got_ptx.as_bytes());
    }
}

#[test]
fn sota_multigpu_w8_rollover_lockstep_simulation_parity() {
    // 1. `nvls_allreduce_bf16_multimem`: W = 8, N = 131_072 (1 CTA/rank), 3 steps across u32 rollover.
    {
        let art = emit_nvls_allreduce_bf16_multimem();
        let module = parse_ptx(&art.ptx).expect("parse nvls");
        let mut state = MultiGpuSimState::new();
        state.set_channel_epoch("mc_bar", 8, 256, true, u32::MAX - 1);
        let mut dims = BTreeMap::new();
        dims.insert("W".into(), 8);
        dims.insert("N".into(), 131_072);

        for step in 0..3usize {
            let x_bytes = synth_bf16(8 * 131_072, step + 1);
            let mut cfg = MultiGpuSimConfig::default();
            cfg.buffers.insert("x".into(), x_bytes.clone());
            cfg.buffers.insert("out".into(), vec![0u8; 8 * 131_072 * 2]);
            cfg.scalars.insert("n".into(), 131_072);
            let out = simulate_multigpu_with_spec(
                &module,
                &art.spec,
                &art.launch,
                &dims,
                &cfg,
                &mut state,
            )
            .expect("nvls W=8 sim");

            let mut rin = ConcreteInputs {
                dims: dims.clone(),
                ..Default::default()
            };
            rin.raw_buffers.insert("x".into(), x_bytes);
            rin.scalars_u64.insert("n".into(), 131_072);
            let exp = &eval_op_spec(&art.spec, &rin).expect("eval nvls")["out"];
            let got = bf16_to_f32_vec(&out.buffers["out"]);
            assert_eq!(got.len(), exp.len());
            for (i, (&g, &e)) in got.iter().zip(exp.iter()).enumerate() {
                assert!(
                    (f64::from(g) - e).abs() <= 0.125,
                    "nvls step {step} idx {i}: got {g}, exp {e}"
                );
            }
        }
    }

    // 2. `p2p_allreduce_bf16_oneshot`: W = 8, N = 4096 (2 CTAs/rank), 3 steps across u32 rollover.
    {
        let art = emit_p2p_allreduce_bf16_oneshot();
        let module = parse_ptx(&art.ptx).expect("parse p2p");
        let mut state = MultiGpuSimState::new();
        state.set_channel_epoch("bar", 8, 128, false, u32::MAX - 1);
        let mut dims = BTreeMap::new();
        dims.insert("W".into(), 8);
        dims.insert("N".into(), 4096);

        for step in 0..3usize {
            let x_bytes = synth_bf16(8 * 4096, step + 10);
            let mut cfg = MultiGpuSimConfig::default();
            cfg.buffers.insert("x".into(), x_bytes.clone());
            cfg.buffers.insert("out".into(), vec![0u8; 8 * 4096 * 2]);
            cfg.scalars.insert("n".into(), 4096);
            let out = simulate_multigpu_with_spec(
                &module,
                &art.spec,
                &art.launch,
                &dims,
                &cfg,
                &mut state,
            )
            .expect("p2p W=8 sim");

            let mut rin = ConcreteInputs {
                dims: dims.clone(),
                ..Default::default()
            };
            rin.raw_buffers.insert("x".into(), x_bytes);
            rin.scalars_u64.insert("n".into(), 4096);
            let exp = &eval_op_spec(&art.spec, &rin).expect("eval p2p")["out"];
            let got = bf16_to_f32_vec(&out.buffers["out"]);
            assert_eq!(got.len(), exp.len());
            for (i, (&g, &e)) in got.iter().zip(exp.iter()).enumerate() {
                assert!(
                    (f64::from(g) - e).abs() <= 0.125,
                    "p2p step {step} idx {i}: got {g}, exp {e}"
                );
            }
        }
    }

    // 3. `moe_nvlink_dispatch_bf16`: W = 8, T = 2, K = 2, H = 2048, 3 steps across u32 rollover.
    {
        let art = emit_moe_nvlink_dispatch_bf16();
        let module = parse_ptx(&art.ptx).expect("parse dispatch");
        let mut state = MultiGpuSimState::new();
        state.set_channel_epoch("bar", 8, 128, false, u32::MAX - 1);
        let mut dims = BTreeMap::new();
        dims.insert("W".into(), 8);
        dims.insert("T".into(), 2);
        dims.insert("K".into(), 2);
        dims.insert("H".into(), 2048);
        dims.insert("S".into(), 4096);

        for step in 0..3usize {
            let x_bytes = synth_bf16(8 * 2 * 2048, step + 20);
            let recv_init = synth_bf16(4096 * 2048, step + 30);
            let mut dst_slot_bytes = Vec::with_capacity(8 * 2 * 2 * 4);
            for r in 0..8usize {
                for t in 0..2usize {
                    for k in 0..2usize {
                        // Mix active cross-rank slots (`((r + 3 + k) % 8) * 512 + ...`) and `-1` null slots.
                        let slot: i32 = if (r + t + k + step) % 5 == 0 {
                            -1
                        } else {
                            let target_rank = (r + 3 + k * 2) % 8;
                            let local_slot = (r * 4 + t * 2 + k + step * 32) % 512;
                            (target_rank * 512 + local_slot) as i32
                        };
                        dst_slot_bytes.extend_from_slice(&slot.to_le_bytes());
                    }
                }
            }
            let mut cfg = MultiGpuSimConfig::default();
            cfg.buffers.insert("x".into(), x_bytes.clone());
            cfg.buffers
                .insert("dst_slot".into(), dst_slot_bytes.clone());
            cfg.buffers.insert("recv_buf".into(), recv_init.clone());
            cfg.scalars.insert("t_tokens".into(), 2);
            let out = simulate_multigpu_with_spec(
                &module,
                &art.spec,
                &art.launch,
                &dims,
                &cfg,
                &mut state,
            )
            .expect("dispatch W=8 sim");

            let mut rin = ConcreteInputs {
                dims: dims.clone(),
                ..Default::default()
            };
            rin.raw_buffers.insert("x".into(), x_bytes);
            rin.raw_buffers.insert("dst_slot".into(), dst_slot_bytes);
            rin.raw_buffers.insert("recv_buf".into(), recv_init);
            rin.scalars_u64.insert("t_tokens".into(), 2);
            let exp = &eval_op_spec(&art.spec, &rin).expect("eval dispatch")["recv_buf"];
            let got = bf16_to_f32_vec(&out.buffers["recv_buf"]);
            assert_eq!(got.len(), exp.len());
            for (i, (&g, &e)) in got.iter().zip(exp.iter()).enumerate() {
                assert_eq!(
                    f64::from(g),
                    e,
                    "dispatch step {step} idx {i} must be bit-exact"
                );
            }
        }
    }

    // 4. `moe_nvlink_combine_bf16`: W = 8, T = 2, K = 2, H = 2048, 3 steps across u32 rollover.
    {
        let art = emit_moe_nvlink_combine_bf16();
        let module = parse_ptx(&art.ptx).expect("parse combine");
        let mut state = MultiGpuSimState::new();
        state.set_channel_epoch("bar", 8, 128, false, u32::MAX - 1);
        let mut dims = BTreeMap::new();
        dims.insert("W".into(), 8);
        dims.insert("T".into(), 2);
        dims.insert("K".into(), 2);
        dims.insert("H".into(), 2048);
        dims.insert("S".into(), 4096);

        for step in 0..3usize {
            let exp_bytes = synth_bf16(4096 * 2048, step + 40);
            let mut src_slot_bytes = Vec::with_capacity(8 * 2 * 2 * 4);
            let mut weight_bytes = Vec::with_capacity(8 * 2 * 2 * 4);
            for r in 0..8usize {
                for t in 0..2usize {
                    let w0: f32 = 0.625;
                    let w1: f32 = 0.375;
                    let s0 = (((r + 1) % 8) * 512 + (r * 7 + t * 3 + step) % 512) as i32;
                    let s1 = (((r + 5) % 8) * 512 + (r * 11 + t * 5 + step) % 512) as i32;
                    src_slot_bytes.extend_from_slice(&s0.to_le_bytes());
                    src_slot_bytes.extend_from_slice(&s1.to_le_bytes());
                    weight_bytes.extend_from_slice(&w0.to_le_bytes());
                    weight_bytes.extend_from_slice(&w1.to_le_bytes());
                }
            }
            let mut cfg = MultiGpuSimConfig::default();
            cfg.buffers.insert("expert_out".into(), exp_bytes.clone());
            cfg.buffers
                .insert("src_slot".into(), src_slot_bytes.clone());
            cfg.buffers.insert("weights".into(), weight_bytes.clone());
            cfg.buffers
                .insert("out".into(), vec![0u8; 8 * 2 * 2048 * 2]);
            cfg.scalars.insert("t_tokens".into(), 2);
            let out = simulate_multigpu_with_spec(
                &module,
                &art.spec,
                &art.launch,
                &dims,
                &cfg,
                &mut state,
            )
            .expect("combine W=8 sim");

            let mut rin = ConcreteInputs {
                dims: dims.clone(),
                ..Default::default()
            };
            rin.raw_buffers.insert("expert_out".into(), exp_bytes);
            rin.raw_buffers.insert("src_slot".into(), src_slot_bytes);
            rin.raw_buffers.insert("weights".into(), weight_bytes);
            rin.scalars_u64.insert("t_tokens".into(), 2);
            let exp = &eval_op_spec(&art.spec, &rin).expect("eval combine")["out"];
            let got = bf16_to_f32_vec(&out.buffers["out"]);
            assert_eq!(got.len(), exp.len());
            for (i, (&g, &e)) in got.iter().zip(exp.iter()).enumerate() {
                assert!(
                    (f64::from(g) - e).abs() <= 0.0625,
                    "combine step {step} idx {i}: got {g}, exp {e}"
                );
            }
        }
    }
}

#[test]
fn scatter_dispatch_requires_both_routes_even_when_values_broadcast() {
    let art = emit_moe_nvlink_dispatch_bf16();
    let mut lines: Vec<_> = art.ptx.lines().collect();
    let last = lines
        .iter()
        .rposition(|line| line.trim_start().starts_with("st.global.v4."))
        .unwrap();
    lines.remove(last);
    let report = verify_ptx(
        &lines.join("\n"),
        &art.spec,
        &art.launch,
        &VerifyConfig::all_domains(SolverMode::Dual),
    );
    assert_eq!(
        report.domain_status(Domain::Functional),
        DomainStatus::Fail,
        "{report:#?}"
    );
    assert!(
        report
            .failures
            .iter()
            .any(|d| d.code == "IncompleteOutputCoverage" && d.message.contains("recv_buf")),
        "{report:#?}"
    );
}

#[test]
fn nvls_incomplete_block_strided_unroll_rejected_for_coverage() {
    let art = emit_nvls_allreduce_bf16_multimem();
    // Drop the last of the 8 unrolled `multimem.st` chunks to confirm the generalized
    // block-strided mixed-radix inverse soundly rejects incomplete coverage.
    let mut lines: Vec<&str> = art.ptx.lines().collect();
    let last_st_idx = lines
        .iter()
        .rposition(|l| l.trim_start().starts_with("multimem.st."))
        .expect("nvls ptx contains multimem.st");
    lines.remove(last_st_idx);
    let mut broken_ptx = lines.join("\n");
    broken_ptx.push('\n');

    let rep = verify_ptx(
        &broken_ptx,
        &art.spec,
        &art.launch,
        &VerifyConfig::all_domains(SolverMode::Dual),
    );
    assert_eq!(
        rep.verdict,
        Verdict::Fail,
        "incomplete unroll must fail: {rep:#?}"
    );
    assert_eq!(
        rep.domains.get(&Domain::Functional),
        Some(&DomainStatus::Fail),
        "Functional domain must fail on missing unrolled chunk: {rep:#?}"
    );
    assert!(
        rep.failures
            .iter()
            .any(|f| f.domain == Domain::Functional && f.code == "IncompleteOutputCoverage"),
        "expected IncompleteOutputCoverage diagnostic, got: {:#?}",
        rep.failures
    );
}

#[test]
fn sota_multigpu_silicon_report_verified() {
    let root = verikernel_root();
    let report_path = root.join("verifier/tests/data/sm90a_multigpu_sota_hw_report.json");
    let raw = std::fs::read_to_string(&report_path)
        .unwrap_or_else(|e| panic!("missing silicon report {}: {e}", report_path.display()));
    let doc: serde_json::Value = serde_json::from_str(&raw)
        .unwrap_or_else(|e| panic!("invalid JSON in {}: {e}", report_path.display()));
    assert_eq!(doc["arch"].as_str(), Some("sm_90a"));
    assert_eq!(doc["world_size"].as_u64(), Some(u64::from(WORLD_SIZE)));
    let kernels = doc["kernels"]
        .as_array()
        .unwrap_or_else(|| panic!("missing `kernels` array in {}", report_path.display()));
    let expected = all_multigpu_kernels();
    assert_eq!(
        kernels.len(),
        expected.len(),
        "sm90a_multigpu_sota_hw_report.json must report all {} multi-GPU kernels",
        expected.len()
    );

    let mut by_name = BTreeMap::new();
    for entry in kernels {
        let kname = entry["name"]
            .as_str()
            .expect("missing kernel name in sm90a_multigpu_sota_hw_report.json");
        by_name.insert(kname.to_string(), entry);
    }

    for art in &expected {
        let entry = by_name
            .get(art.name)
            .unwrap_or_else(|| panic!("silicon report missing `{}`", art.name));
        let kdir = root.join("corpus/sota_multigpu_sm90a").join(art.name);
        for (field, file) in [
            ("ptx_sha256", "kernel.ptx"),
            ("spec_sha256", "spec.json"),
            ("launch_sha256", "launch.json"),
        ] {
            let bytes = std::fs::read(kdir.join(file))
                .unwrap_or_else(|e| panic!("failed to read {}/{file}: {e}", kdir.display()));
            let want = sha256_hex(&bytes);
            assert_eq!(
                entry[field].as_str(),
                Some(want.as_str()),
                "silicon report `{}` {field} mismatch against checked-in corpus",
                art.name
            );
        }
        assert_eq!(
            entry["spill_bytes"].as_u64(),
            Some(0),
            "silicon report `{}` must have 0 spill bytes",
            art.name
        );
        assert_eq!(
            entry["parity_ok"].as_bool(),
            Some(true),
            "silicon report `{}` must pass 8-rank numerical parity",
            art.name
        );
        assert_eq!(
            entry["graph_1000_ok"].as_bool(),
            Some(true),
            "silicon report `{}` must pass 1,000-step CUDA Graph replay",
            art.name
        );
        assert_eq!(
            entry["rollover_ok"].as_bool(),
            Some(true),
            "silicon report `{}` must pass u32 epoch rollover stress test",
            art.name
        );
        let ratio = entry["sota_ratio"]
            .as_f64()
            .unwrap_or_else(|| panic!("silicon report `{}` missing numeric sota_ratio", art.name));
        assert!(
            ratio >= 0.95,
            "silicon report `{}` sota_ratio {ratio:.4} below 0.95 target",
            art.name
        );
    }
}
