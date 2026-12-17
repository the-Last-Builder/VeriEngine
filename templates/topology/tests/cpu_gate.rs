#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

//! Pure-CPU static verification gate for multi-GPU parallelism (`TP`, `EP`, heterogeneous `PP`),
//! weight sharding, topology validation, and P/D handoff token framing.

use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::time::Duration;

use veriengine::app::DistributedTopology;
use veriengine::model::{History, ModelPackage};
use veriengine::step::verify;
use veriengine::weights::RankAssignment;
use veriengine_testing::opt::{GraphRoleBindings, StageRoleRequirements};
use veriengine_testing::sim::{SafetensorsDir, resolve_weight_bind};
use veriengine_topology_template::{
    TopologyKernelArtifact, TopologyModelConfig, TopologyModelPackage, TopologyWeights,
    build_ep_step_graph, build_pd_pair, build_pp2_stage_specs, build_pp2_topology,
    build_spmd_step_graph, build_tp_topology, decode_pd_handoff_for_consumer,
    spmd_serving_bindings, spmd_weight_bindings,
};

#[test]
fn static_verification_passes_for_tp2_pure_paged_ep2_and_heterogeneous_pp2() {
    let kernel = TopologyKernelArtifact::cpu_placeholder("sm_90");

    // 1. TP=2 hybrid Paged + PerSeq.
    let tp2_cfg = TopologyModelConfig {
        tp_world: 2,
        include_per_seq: true,
        ..TopologyModelConfig::default()
    };
    let tp2_graph = build_spmd_step_graph(&tp2_cfg, &kernel).expect("build tp2 graph");
    let tp2_verified = verify(tp2_graph).expect("verify tp2 graph");
    let tp2_roles = GraphRoleBindings::project(
        &tp2_verified,
        &spmd_serving_bindings(true),
        tp2_cfg.max_context_tokens,
        None,
    )
    .expect("project tp2 roles");
    assert_eq!(tp2_roles.step_programs.len(), 1);

    // 2. TP=2 pure Paged (!has_per_seq).
    let pure_paged_cfg = TopologyModelConfig {
        tp_world: 2,
        include_per_seq: false,
        ..TopologyModelConfig::default()
    };
    let ppaged_graph =
        build_spmd_step_graph(&pure_paged_cfg, &kernel).expect("build pure-paged tp2 graph");
    let ppaged_verified = verify(ppaged_graph).expect("verify pure-paged tp2 graph");
    GraphRoleBindings::project(
        &ppaged_verified,
        &spmd_serving_bindings(false),
        pure_paged_cfg.max_context_tokens,
        None,
    )
    .expect("project pure-paged roles");

    // 3. EP=2 fixed AllToAll collective chain on lane 0.
    let ep_graph =
        build_ep_step_graph(&TopologyModelConfig::default(), &kernel).expect("build ep2 graph");
    let _ep_verified = verify(ep_graph).expect("verify ep2 graph");

    // 4. Heterogeneous PP=2 stages with stage-specific role requirements.
    let stages = build_pp2_stage_specs(&TopologyModelConfig::default(), &kernel)
        .expect("build pp2 stage specs");
    assert_eq!(stages.len(), 2);

    let s0_verified = verify(stages[0].graph.clone()).expect("verify pp2 stage 0");
    GraphRoleBindings::project_for_stage(
        &s0_verified,
        &stages[0].serving_bindings,
        64,
        None,
        StageRoleRequirements {
            require_token_ids: true,
            require_output_logits: false,
        },
    )
    .expect("stage 0 projects without OutputRole::Logits");

    let s1_verified = verify(stages[1].graph.clone()).expect("verify pp2 stage 1");
    GraphRoleBindings::project_for_stage(
        &s1_verified,
        &stages[1].serving_bindings,
        64,
        None,
        StageRoleRequirements {
            require_token_ids: false,
            require_output_logits: true,
        },
    )
    .expect("stage 1 projects without InputRole::TokenIds");
}

#[test]
fn tp2_weight_sharding_partitions_qkv_and_o_deterministically_across_ranks() {
    let cfg = TopologyModelConfig {
        tp_world: 2,
        include_per_seq: true,
        ..TopologyModelConfig::default()
    };
    let dir = std::env::temp_dir().join(format!("veriengine-topo-cpu-gate-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    let wt_path = dir.join("model.safetensors");

    let weights = TopologyWeights::deterministic(&cfg);
    weights
        .write_safetensors_file(&wt_path)
        .expect("write safetensors");

    let store = SafetensorsDir::open(&wt_path).expect("open safetensors");
    let wb = spmd_weight_bindings(2, true);
    let r0 = RankAssignment::single_gpu()
        .with_group("tp", 0, 2)
        .expect("rank 0");
    let r1 = RankAssignment::single_gpu()
        .with_group("tp", 1, 2)
        .expect("rank 1");

    let d = cfg.hidden_size() as usize;
    let d_local = cfg.d_local() as usize;
    let expected_bytes = (d * d_local * 4) as u64;
    for name in ["w_q", "w_k", "w_v", "w_o"] {
        let bind = wb.get(name).expect("binding present");
        let plan0 = resolve_weight_bind(
            name,
            bind,
            veriengine::step::DType::F32,
            expected_bytes,
            &store,
            &r0,
        )
        .expect("resolve rank 0");
        let plan1 = resolve_weight_bind(
            name,
            bind,
            veriengine::step::DType::F32,
            expected_bytes,
            &store,
            &r1,
        )
        .expect("resolve rank 1");
        assert_eq!(plan0.total_bytes, expected_bytes as usize);
        assert_eq!(plan1.total_bytes, expected_bytes as usize);
        assert_ne!(plan0.segments, plan1.segments);
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn distributed_topology_validation_and_pd_controller_helpers_work_on_cpu() {
    let kernel = TopologyKernelArtifact::cpu_placeholder("sm_90");
    let cfg = TopologyModelConfig::default();

    // Valid TP=2 and PP=2 topologies.
    let tp2 = build_tp_topology(vec![0, 1], Some(Duration::from_millis(800))).expect("tp2 topo");
    assert_eq!(tp2.world_size(), 2);
    assert_eq!(tp2.devices(), &[0, 1]);
    assert_eq!(tp2.logits_rank(), 0);
    assert_eq!(tp2.step_timeout(), Duration::from_millis(800));

    let pp2 = build_pp2_topology([0, 1], &cfg, &kernel).expect("pp2 topo");
    assert_eq!(pp2.world_size(), 2);
    assert_eq!(pp2.logits_rank(), 1);
    assert_eq!(pp2.rank_stages().map(<[_]>::len), Some(2));

    // Valid 2D orthogonal mesh via `DistributedTopology::from_group_specs` + `RankAssignment::with_subgroup`.
    let mesh = DistributedTopology::from_group_specs(
        vec![0, 1, 2, 3],
        &["tp=2@1".to_owned(), "ep=2@2".to_owned()],
    )
    .expect("2x2 mesh");
    assert_eq!(mesh.world_size(), 4);
    assert_eq!(mesh.rank_assignments()[3].subgroup_id("tp"), 1);
    assert_eq!(mesh.rank_assignments()[3].subgroup_id("ep"), 1);
    let custom_sub = RankAssignment::single_gpu()
        .with_subgroup("tp", 0, 2, 1)
        .expect("with_subgroup");
    assert_eq!(custom_sub.subgroup_id("tp"), 1);

    // Reject invalid topologies (empty, duplicate GPU, zero timeout, out-of-bounds logits_rank).
    assert!(DistributedTopology::spmd(vec![], vec![]).is_err());
    let dup_ranks = vec![RankAssignment::single_gpu(), RankAssignment::single_gpu()];
    assert!(DistributedTopology::spmd(vec![0, 0], dup_ranks).is_err());
    assert!(tp2.clone().with_step_timeout(Duration::ZERO).is_err());
    assert!(tp2.with_logits_rank(2).is_err());

    // Exercise PdEndpointConfig, PdController, and PdHandoffToken helpers on CPU.
    let addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0);
    let (ep, ctrl) = build_pd_pair(101, addr, Some("mlx5_1".to_owned()), 3);
    assert_eq!(ep.node_id, 101);
    assert_eq!(ep.rdma_device.as_deref(), Some("mlx5_1"));
    assert_eq!(ep.rdma_gid_index, 3);
    assert!(ctrl.bound_addr().is_none());
    assert!(ctrl.node_id().is_none());

    // Malformed PdHandoffToken JSON fails cleanly with Diagnostic.
    assert!(decode_pd_handoff_for_consumer("{bad", true).is_err());

    // Pure-CPU exact oracle is deterministic and package exposes expected metadata.
    let pkg = TopologyModelPackage::try_new(cfg.clone(), &kernel).expect("pkg");
    assert_eq!(
        pkg.capabilities().max_context_tokens,
        cfg.max_context_tokens
    );
    let weights = TopologyWeights::deterministic(&cfg);
    let gen1 = weights.oracle_generate(&cfg, &[1, 2, 3, 4, 5], 4);
    let gen2 = weights.oracle_generate(&cfg, &[1, 2, 3, 4, 5], 4);
    assert_eq!(gen1, gen2);
    assert_eq!(gen1.len(), 4);
    let _ = History::Flat;
}
