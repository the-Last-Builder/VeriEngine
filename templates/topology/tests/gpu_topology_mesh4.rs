#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

//! Explicit live 4-GPU 2D orthogonal mesh (`TP=2 x EP=2`) hardware verification test for
//! `veriengine-topology-template`.
//!
//! Verifies that `DistributedTopology::from_group_specs(vec![0, 1, 2, 3], &["tp=2@1", "ep=2@2"])`
//! bootstraps 4 independent subgroup NCCL communicators (`tp`, `tp__sub1`, `ep`, `ep__sub1`)
//! without socket collision or deadlock, slices 2D multi-axis sharded weights cleanly, and
//! executes non-commutative orthogonal reductions `(1+2)^2 + (3+4)^2 = 58.0` (distinct from
//! swapped axes `52.0` or collapsed global reduction `400.0`).

use std::collections::BTreeMap;
use std::fs;
use std::process::Command;
use std::time::Duration;

use veriengine::app::{DistributedTopology, ModelRuntimeBundle};
use veriengine::model::{
    BatchRole, Capabilities, InputRole, ModelPackage, OutputRole, ServingBindings, StepBatch,
    StepDispatch, StepInputs,
};
use veriengine::step::{
    Access, CollectiveOp, DType, DimExpr, KernelArg, ModuleKind, ResourceSlice, StepBuilder,
    StepGraph, sha256_hex,
};
use veriengine::weights::{WeightBind, WeightBindings, write_safetensors};
use veriengine_testing::gpu::ClusterRunner;

const MESH_4GPU_CU: &str = r#"
#include <stdint.h>

extern "C" __global__ void broadcast_scalar_f32(
    const float* w_rank,
    const uint32_t* tokens,
    const uint32_t* positions,
    const uint32_t* query_lens,
    const uint32_t* page_table,
    float* kv_pool,
    float* out_vec,
    uint32_t n
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        if (i == 0u) {
            uint32_t phys = page_table[0];
            kv_pool[phys * 1024u] = w_rank[0];
        }
        // Touch serving metadata inputs so all declared StepGraph inputs are referenced cleanly.
        float zero_guard = (float)((tokens[0] ^ tokens[0]) + (positions[0] ^ positions[0]) + (query_lens[0] ^ query_lens[0]));
        out_vec[i] = w_rank[0] + zero_guard;
    }
}

extern "C" __global__ void square_f32(
    const float* src,
    float* dst,
    uint32_t n
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = src[i];
        dst[i] = v * v;
    }
}
"#;

fn detect_target_sm() -> String {
    if let Ok(sm) = std::env::var("VERIENGINE_TARGET_ARCH")
        && !sm.trim().is_empty()
    {
        return sm.trim().to_owned();
    }
    let out = Command::new("nvidia-smi")
        .args(["--query-gpu=compute_cap", "--format=csv,noheader"])
        .output()
        .expect("nvidia-smi must be available for live 4-GPU mesh test");
    assert!(out.status.success(), "nvidia-smi failed");
    let first = String::from_utf8_lossy(&out.stdout)
        .lines()
        .next()
        .unwrap_or("")
        .trim()
        .replace('.', "");
    assert!(!first.is_empty(), "empty compute_cap");
    format!("sm_{first}")
}

struct Mesh2dModelPackage {
    cubin_sha: String,
    target_sm: String,
}

impl ModelPackage for Mesh2dModelPackage {
    fn package_id(&self) -> &str {
        "mesh-2d-tp2-ep2"
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            supports_sampling: false,
            supports_logprobs: false,
            supports_logit_mask: false,
            max_context_tokens: 32,
            tool_parser_hint: None,
            requires_turn_boundaries: false,
            max_speculative_tokens: 0,
            supported_modalities: Vec::new(),
            batch_invariant: false,
        }
    }

    fn serving_bindings(&self) -> ServingBindings {
        ServingBindings::new()
            .input(InputRole::TokenIds, "in_tokens")
            .input(InputRole::Positions, "in_positions")
            .input(InputRole::QueryLens, "in_query_lens")
            .input(
                InputRole::PageTable {
                    state: "kv".to_owned(),
                },
                "in_page_table",
            )
            .output(OutputRole::Logits, "out_logits")
            .program_batch("step", BatchRole::tokens_and_seqs("tokens", "seqs"))
    }

    fn weight_bindings(&self) -> WeightBindings {
        WeightBindings::new().bind(
            "w_rank",
            WeightBind::tensor("w_rank").shard("tp", 0).shard("ep", 1),
        )
    }

    fn reference_graph(&self) -> StepGraph {
        let mut b = StepBuilder::new();
        let v_tok = b.var("tokens", 16);
        let v_seq = b.var("seqs", 4);
        let tp = b.group("tp", 2);
        let ep = b.group("ep", 2);
        let in_tok = b.input("in_tokens", DType::U32, [v_tok]);
        let in_pos = b.input("in_positions", DType::U32, [v_tok]);
        let in_ql = b.input("in_query_lens", DType::U32, [v_seq]);
        let in_pt = b.input("in_page_table", DType::U32, [DimExpr::var(v_seq) * 8]);
        let st_kv = b.paged_state("kv", 16, 4);
        let w_rank = b.weight("w_rank", DType::F32, [1, 1]);
        let ws_init = b.workspace(
            "ws_init",
            DType::F32,
            [DimExpr::var(v_tok), DimExpr::Const(8)],
        );
        let ws_tp = b.workspace(
            "ws_tp",
            DType::F32,
            [DimExpr::var(v_tok), DimExpr::Const(8)],
        );
        let ws_sq = b.workspace(
            "ws_sq",
            DType::F32,
            [DimExpr::var(v_tok), DimExpr::Const(8)],
        );
        let out_logits = b.output(
            "out_logits",
            DType::F32,
            [DimExpr::var(v_tok), DimExpr::Const(8)],
        );
        let m = b.module(
            "mesh_mod",
            &self.cubin_sha,
            "mesh_4gpu.cubin",
            ModuleKind::Cubin,
            &self.target_sm,
        );
        let bcast = b.op("bcast", |o| {
            let w = o.buf("w", DType::F32, Access::In);
            let tok = o.buf("tok", DType::U32, Access::In);
            let pos = o.buf("pos", DType::U32, Access::In);
            let ql = o.buf("ql", DType::U32, Access::In);
            let pt = o.buf("pt", DType::U32, Access::In);
            let kv = o.state("kv", Access::InOut);
            let dst = o.buf("dst", DType::F32, Access::Out);
            let n = o.dim("n");
            o.kernel_1d(
                m,
                "broadcast_scalar_f32",
                DimExpr::ceil_div(DimExpr::param(n), 32),
                32,
                vec![
                    KernelArg::param(w),
                    KernelArg::param(tok),
                    KernelArg::param(pos),
                    KernelArg::param(ql),
                    KernelArg::param(pt),
                    KernelArg::param(kv),
                    KernelArg::param(dst),
                    KernelArg::dim_u32(n),
                ],
            );
        });
        let reduce_tp = b.op("reduce_tp", |o| {
            let src = o.buf("src", DType::F32, Access::In);
            let dst = o.buf("dst", DType::F32, Access::Out);
            let count = o.dim("count");
            o.collective(
                CollectiveOp::AllReduce,
                tp,
                ResourceSlice::param(src),
                ResourceSlice::param(dst),
                count,
            );
        });
        let sq = b.op("sq", |o| {
            let src = o.buf("src", DType::F32, Access::In);
            let dst = o.buf("dst", DType::F32, Access::Out);
            let n = o.dim("n");
            o.kernel_1d(
                m,
                "square_f32",
                DimExpr::ceil_div(DimExpr::param(n), 32),
                32,
                vec![
                    KernelArg::param(src),
                    KernelArg::param(dst),
                    KernelArg::dim_u32(n),
                ],
            );
        });
        let reduce_ep = b.op("reduce_ep", |o| {
            let src = o.buf("src", DType::F32, Access::In);
            let dst = o.buf("dst", DType::F32, Access::Out);
            let count = o.dim("count");
            o.collective(
                CollectiveOp::AllReduce,
                ep,
                ResourceSlice::param(src),
                ResourceSlice::param(dst),
                count,
            );
        });
        b.step_program("step", true, |p| {
            let elems = DimExpr::var(v_tok) * 8;
            p.call(bcast, |c| {
                c.buf(w_rank)
                    .buf(in_tok)
                    .buf(in_pos)
                    .buf(in_ql)
                    .buf(in_pt)
                    .state(st_kv)
                    .buf(ws_init)
                    .dim(elems.clone());
            });
            p.call(reduce_tp, |c| {
                c.buf(ws_init).buf(ws_tp).dim(elems.clone()).lane(0);
            });
            p.call(sq, |c| {
                c.buf(ws_tp).buf(ws_sq).dim(elems.clone());
            });
            p.call(reduce_ep, |c| {
                c.buf(ws_sq).buf(out_logits).dim(elems).lane(0);
            });
        });
        b.build()
    }

    fn plan_step(&self, batch: &StepBatch, out: &mut StepInputs) -> StepDispatch {
        out.set_var("tokens", batch.tokens.len() as u64);
        out.set_var("seqs", batch.seq_lens.len() as u64);
        out.set_u32_slice("in_tokens", &batch.tokens);
        out.set_u32_slice("in_positions", &batch.positions);
        out.set_u32_slice("in_query_lens", &batch.query_lens);
        if let Some(pt) = batch.page_tables.get("kv") {
            out.set_u32_slice("in_page_table", pt);
        }
        StepDispatch::program("step")
    }
}

#[test]
fn mesh_2d_orthogonal_tp2_ep2_subgroup_bootstrap_and_parity() {
    let target_sm = detect_target_sm();
    let dir = std::env::temp_dir().join(format!("veriengine-topo-mesh4-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");

    let cu_path = dir.join("mesh_4gpu.cu");
    let cubin_path = dir.join("mesh_4gpu.cubin");
    fs::write(&cu_path, MESH_4GPU_CU).expect("write cu");
    let nvcc_out = Command::new("nvcc")
        .args([
            "-cubin",
            "-arch",
            &target_sm,
            cu_path.to_str().unwrap(),
            "-o",
            cubin_path.to_str().unwrap(),
        ])
        .output()
        .expect("nvcc");
    assert!(
        nvcc_out.status.success(),
        "nvcc failed:\n{}",
        String::from_utf8_lossy(&nvcc_out.stderr)
    );
    let cubin_sha = sha256_hex(&fs::read(&cubin_path).expect("read cubin"));

    // Shape [2, 2] sharded by (tp: dim 0, ep: dim 1):
    //   (tp=0, ep=0) -> 1.0, (tp=0, ep=1) -> 3.0
    //   (tp=1, ep=0) -> 2.0, (tp=1, ep=1) -> 4.0
    // AllReduce(tp) -> 3.0 on sub 0 {0,1} and 7.0 on sub 1 {2,3}
    // square        -> 9.0 on sub 0 {0,1} and 49.0 on sub 1 {2,3}
    // AllReduce(ep) -> 9.0 + 49.0 = 58.0 on all 4 ranks (swapped axes = 52.0, global = 400.0).
    let w_vals: [f32; 4] = [1.0, 3.0, 2.0, 4.0];
    let w_bytes: Vec<u8> = w_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let wt_path = dir.join("mesh.safetensors");
    write_safetensors(
        &wt_path,
        &BTreeMap::from([("w_rank".to_owned(), (DType::F32, vec![2, 2], w_bytes))]),
    )
    .expect("write mesh safetensors");

    let sock_dir = dir.join("socks");
    let topo = DistributedTopology::from_group_specs(
        vec![0, 1, 2, 3],
        &["tp=2@1".to_owned(), "ep=2@2".to_owned()],
    )
    .expect("parse 2D orthogonal tp=2@1 ep=2@2 topology")
    .with_step_timeout(Duration::from_secs(10))
    .expect("timeout")
    .with_socket_dir(&sock_dir);

    let bundle = ModelRuntimeBundle::new(
        Box::new(Mesh2dModelPackage {
            cubin_sha,
            target_sm,
        }),
        &wt_path,
        8,
    )
    .with_artifact_roots(vec![dir.clone()])
    .with_batch_limits(16, 4)
    .with_state_capacity(16, 0)
    .with_topology(topo);

    let mut cluster = ClusterRunner::load(&bundle, None, false).expect("load 4-GPU 2D mesh");
    assert_eq!(cluster.world_size(), 4);
    let lease = cluster.lease_cold(4).expect("lease");
    let rows = cluster
        .exec_multi_prompt_logits(&[&lease], &[(&[1u32, 2, 3], 0)])
        .expect("exec 4-GPU 2D orthogonal mesh step");
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].len(), 8);
    for (i, &val) in rows[0].iter().enumerate() {
        assert!(
            (val - 58.0).abs() < 1e-4,
            "expected orthogonal (1+2)^2 + (3+4)^2 = 58.0 at col {i}, got {val}"
        );
    }
    cluster.release_lease(lease).expect("release");
    cluster.shutdown();
    let _ = fs::remove_dir_all(&dir);
}
