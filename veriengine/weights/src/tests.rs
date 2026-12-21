use std::fs;

use crate::WeightBind;
use crate::test_util::TestTempDir;
use veriengine_step::ErrorCategory;

use super::*;

fn u32_bytes(vals: &[u32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

#[test]
fn sha256_hex_matches_known_digest() {
    assert_eq!(
        sha256_hex(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
}

#[test]
fn safetensors_pread_supports_row_col_shard_concat_interleave_and_by_group() {
    let dir = TestTempDir::new("st-bind-all");
    let st_path = dir.join("model.safetensors");

    // Matrix A: [4, 4] u32 = 0..16
    let a_vals: Vec<u32> = (0..16).collect();
    // Matrix B: [4, 4] u32 = 100..116
    let b_vals: Vec<u32> = (100..116).collect();
    let mut map = BTreeMap::new();
    map.insert("a".to_owned(), (DType::U32, vec![4, 4], u32_bytes(&a_vals)));
    map.insert("b".to_owned(), (DType::U32, vec![4, 4], u32_bytes(&b_vals)));
    write_safetensors(&st_path, &map).unwrap();

    let store = SafetensorsDir::open(&dir.path).unwrap();
    assert_eq!(store.tensor_names(), vec!["a", "b"]);
    assert_eq!(store.bytes_read_from_disk(), 0);

    let ranks = RankAssignment::single_gpu()
        .with_group("tp", 1, 2)
        .unwrap()
        .with_group("ep", 0, 2)
        .unwrap();

    // 1. Row shard (axis 0) rank 1 of 2 on A[4, 4] -> rows 2..4 = 8..16.
    let row_bind = WeightBind::tensor("a").shard("tp", 0);
    let plan = resolve_weight_bind("w_row", &row_bind, DType::U32, 32, &store, &ranks).unwrap();
    let mut buf = vec![0u8; plan.total_bytes];
    materialize_plan_to_host(&plan, &store, &mut buf).unwrap();
    assert_eq!(buf, u32_bytes(&[8, 9, 10, 11, 12, 13, 14, 15]));
    assert_eq!(store.bytes_read_from_disk(), 32);

    // 2. Col shard (axis 1) rank 1 of 2 on A[4, 4] -> cols 2..4 of each row.
    let col_bind = WeightBind::tensor("a").shard("tp", 1);
    let plan = resolve_weight_bind("w_col", &col_bind, DType::U32, 32, &store, &ranks).unwrap();
    let mut buf = vec![0u8; plan.total_bytes];
    materialize_plan_to_host(&plan, &store, &mut buf).unwrap();
    assert_eq!(buf, u32_bytes(&[2, 3, 6, 7, 10, 11, 14, 15]));

    // 3. Concat along axis 1 of col-sharded A and col-sharded B -> [4, 4].
    let concat_bind = WeightBind::concat(
        1,
        vec![col_bind.clone(), WeightBind::tensor("b").shard("tp", 1)],
    );
    let plan = resolve_weight_bind("w_cat", &concat_bind, DType::U32, 64, &store, &ranks).unwrap();
    let mut buf = vec![0u8; plan.total_bytes];
    materialize_plan_to_host(&plan, &store, &mut buf).unwrap();
    assert_eq!(
        buf,
        u32_bytes(&[
            2, 3, 102, 103, 6, 7, 106, 107, 10, 11, 110, 111, 14, 15, 114, 115
        ])
    );

    // 4. Interleave with group_size = 2 on A[4, 4] and B[4, 4] -> [8, 4]:
    //    rows: A[0..2], B[0..2], A[2..4], B[2..4].
    let inter_bind = WeightBind::Interleave {
        sources: vec![WeightBind::tensor("a"), WeightBind::tensor("b")],
        group_size: 2,
    };
    let plan = resolve_weight_bind("w_int", &inter_bind, DType::U32, 128, &store, &ranks).unwrap();
    let mut buf = vec![0u8; plan.total_bytes];
    materialize_plan_to_host(&plan, &store, &mut buf).unwrap();
    let mut expected = Vec::new();
    expected.extend_from_slice(&a_vals[0..8]);
    expected.extend_from_slice(&b_vals[0..8]);
    expected.extend_from_slice(&a_vals[8..16]);
    expected.extend_from_slice(&b_vals[8..16]);
    assert_eq!(buf, u32_bytes(&expected));

    // 5. ByGroup selects rank 0 ("a") for ep group.
    let by_group = WeightBind::ByGroup {
        group: "ep".to_owned(),
        per_rank: vec![WeightBind::tensor("a"), WeightBind::tensor("b")],
    };
    let plan = resolve_weight_bind("w_ep", &by_group, DType::U32, 64, &store, &ranks).unwrap();
    let mut buf = vec![0u8; plan.total_bytes];
    materialize_plan_to_host(&plan, &store, &mut buf).unwrap();
    assert_eq!(buf, u32_bytes(&a_vals));

    // 6. Wrong expected size fails with WeightArtifact.
    let err = resolve_weight_bind("w_bad", &by_group, DType::U32, 128, &store, &ranks).unwrap_err();
    assert_eq!(err.category, ErrorCategory::WeightArtifact);
}

#[test]
fn zero_dim_concat_and_interleave_do_not_panic_on_zero_stride() {
    struct EmptyStore;
    impl HostTensors for EmptyStore {
        fn meta(&self, name: &str) -> Result<TensorMeta, Diagnostic> {
            match name {
                "empty_a" | "empty_b" => Ok(TensorMeta {
                    dtype: DType::F32,
                    shape: vec![2, 0],
                    byte_len: 0,
                }),
                _ => Err(Diagnostic::weight_artifact(
                    name, "present", "missing", "missing",
                )),
            }
        }
        fn read_into_host(&self, _: &str, _: u64, _: &mut [u8]) -> Result<(), Diagnostic> {
            Ok(())
        }
        fn bytes_read_from_disk(&self) -> u64 {
            0
        }
    }

    let ranks = RankAssignment::single_gpu();
    let cat = WeightBind::concat(
        1,
        vec![WeightBind::tensor("empty_a"), WeightBind::tensor("empty_b")],
    );
    let plan = resolve_weight_bind("cat0", &cat, DType::F32, 0, &EmptyStore, &ranks).unwrap();
    assert_eq!(plan.total_bytes, 0);
    assert!(plan.segments.is_empty());

    let inter = WeightBind::Interleave {
        sources: vec![WeightBind::tensor("empty_a"), WeightBind::tensor("empty_b")],
        group_size: 1,
    };
    let plan = resolve_weight_bind("int0", &inter, DType::F32, 0, &EmptyStore, &ranks).unwrap();
    assert_eq!(plan.total_bytes, 0);
    assert!(plan.segments.is_empty());
}

#[test]
fn safetensors_allows_unused_f64_i16_bool_and_parallelizes_large_multi_segment_concat() {
    let dir = TestTempDir::new("st-aux-and-parallel");
    let st_path = dir.join("model.safetensors");

    // Build a raw safetensors file containing an unused F64 tensor, an unused BOOL tensor,
    // and two 256 KiB U32 tensors (concatenated >= 512 KiB -> triggers parallel multi-segment pread).
    let n_u32 = 65_536usize; // 256 KiB each
    let a_vals: Vec<u32> = (0..n_u32 as u32).collect();
    let b_vals: Vec<u32> = (0..n_u32 as u32).map(|v| v + 1_000_000).collect();
    let a_bytes = u32_bytes(&a_vals);
    let b_bytes = u32_bytes(&b_vals);
    let f64_bytes = 3.25f64.to_le_bytes();
    let bool_bytes = [1u8, 0u8];

    let mut payload = Vec::new();
    let f64_start = payload.len() as u64;
    payload.extend_from_slice(&f64_bytes);
    let f64_end = payload.len() as u64;

    let bool_start = payload.len() as u64;
    payload.extend_from_slice(&bool_bytes);
    let bool_end = payload.len() as u64;

    let a_start = payload.len() as u64;
    payload.extend_from_slice(&a_bytes);
    let a_end = payload.len() as u64;

    let b_start = payload.len() as u64;
    payload.extend_from_slice(&b_bytes);
    let b_end = payload.len() as u64;

    let header = serde_json::json!({
        "aux.inv_freq": { "dtype": "F64", "shape": [1], "data_offsets": [f64_start, f64_end] },
        "aux.mask": { "dtype": "BOOL", "shape": [2], "data_offsets": [bool_start, bool_end] },
        "part_a": { "dtype": "U32", "shape": [256, 256], "data_offsets": [a_start, a_end] },
        "part_b": { "dtype": "U32", "shape": [256, 256], "data_offsets": [b_start, b_end] }
    });
    let header_bytes = serde_json::to_vec(&header).unwrap();
    let mut raw = Vec::new();
    raw.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    raw.extend_from_slice(&header_bytes);
    raw.extend_from_slice(&payload);
    fs::write(&st_path, raw).unwrap();

    let store = SafetensorsDir::open(&st_path).expect("checkpoint with F64/BOOL must open");
    // Binding an unsupported BOOL tensor fails lazily with WeightArtifact.
    assert_eq!(
        store.meta("aux.mask").unwrap_err().category,
        ErrorCategory::WeightArtifact
    );

    // Large axis-1 concat triggers parallel multi-segment pread cleanly.
    let cat = WeightBind::concat(
        1,
        vec![WeightBind::tensor("part_a"), WeightBind::tensor("part_b")],
    );
    let total = (a_bytes.len() + b_bytes.len()) as u64;
    let plan = resolve_weight_bind(
        "cat_big",
        &cat,
        DType::U32,
        total,
        &store,
        &RankAssignment::single_gpu(),
    )
    .unwrap();
    assert!(plan.segments.len() >= 256);
    let mut out = vec![0u8; plan.total_bytes];
    materialize_plan_to_host(&plan, &store, &mut out).unwrap();
    // Verify row 0: [part_a[0..256], part_b[0..256]].
    let row_bytes = 256 * 4;
    assert_eq!(&out[..row_bytes], &a_bytes[..row_bytes]);
    assert_eq!(&out[row_bytes..2 * row_bytes], &b_bytes[..row_bytes]);
}

#[test]
fn rank_assignment_single_gpu_defaults_and_topology_validation() {
    let single = RankAssignment::single_gpu();
    assert_eq!(single.resolve("tp").unwrap(), (0, 1));

    let groups_single = vec![GroupDecl {
        name: "tp".to_owned(),
        size: 1,
    }];
    let resolved_single = resolve_ranks_for_groups(&single, &groups_single).unwrap();
    assert_eq!(resolved_single.resolve("tp").unwrap(), (0, 1));

    // Multi-device topology group (> 1) MUST NOT silently default to (0, 1).
    let groups_multi = vec![GroupDecl {
        name: "tp".to_owned(),
        size: 2,
    }];
    assert_eq!(
        resolve_ranks_for_groups(&single, &groups_multi)
            .unwrap_err()
            .category,
        ErrorCategory::CallerApi
    );

    // Mismatched world_size must be rejected cleanly.
    let wrong_world = RankAssignment::single_gpu().with_group("tp", 0, 4).unwrap();
    assert_eq!(
        resolve_ranks_for_groups(&wrong_world, &groups_multi)
            .unwrap_err()
            .category,
        ErrorCategory::CallerApi
    );

    // Exact explicit multi-device assignment succeeds, while an unassigned group fails `resolve`.
    let exact = RankAssignment::single_gpu().with_group("tp", 1, 2).unwrap();
    assert_eq!(
        resolve_ranks_for_groups(&exact, &groups_multi)
            .unwrap()
            .resolve("tp")
            .unwrap(),
        (1, 2)
    );
    assert_eq!(
        exact.resolve("ep").unwrap_err().category,
        ErrorCategory::CallerApi
    );

    // F8_E8M0 block scales bind natively via WeightBind and round-trip through
    // write_safetensors; BOOL and C64 auxiliary tensors open cleanly and fail lazily only if
    // bound.
    let dir = TestTempDir::new("st-aux-e8m0");
    let st_path = dir.join("model.safetensors");
    let e8m0_vals: [u8; 4] = [0x7f, 0x80, 0x81, 0x7e];
    let header = serde_json::json!({
        "scale.e8m0": { "dtype": "F8_E8M0", "shape": [2, 2], "data_offsets": [0, 4] },
        "aux.bool": { "dtype": "BOOL", "shape": [2], "data_offsets": [4, 6] },
        "aux.c64": { "dtype": "C64", "shape": [1], "data_offsets": [6, 14] }
    });
    let header_bytes = serde_json::to_vec(&header).unwrap();
    let mut raw = Vec::new();
    raw.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    raw.extend_from_slice(&header_bytes);
    raw.extend_from_slice(&e8m0_vals);
    raw.extend_from_slice(&[1u8, 0u8]);
    raw.extend_from_slice(&[0u8; 8]);
    fs::write(&st_path, raw).unwrap();
    let store = SafetensorsDir::open(&st_path).expect("F8_E8M0/BOOL/C64 checkpoint must open");
    let e8m0_meta = store
        .meta("scale.e8m0")
        .expect("F8_E8M0 must be bindable as DType::FP8E8M0");
    assert_eq!(e8m0_meta.dtype, DType::FP8E8M0);
    assert_eq!(e8m0_meta.shape, vec![2, 2]);
    assert_eq!(e8m0_meta.byte_len, 4);
    let e8m0_bind = WeightBind::tensor("scale.e8m0");
    let e8m0_plan = resolve_weight_bind(
        "w_scale_e8m0",
        &e8m0_bind,
        DType::FP8E8M0,
        4,
        &store,
        &RankAssignment::single_gpu(),
    )
    .expect("WeightBind must resolve F8_E8M0 tensor");
    let mut read_back = vec![0u8; 4];
    materialize_plan_to_host(&e8m0_plan, &store, &mut read_back).unwrap();
    assert_eq!(read_back, e8m0_vals);

    let rt_path = dir.join("roundtrip_e8m0.safetensors");
    let mut rt_tensors = BTreeMap::new();
    rt_tensors.insert(
        "scale.e8m0".to_owned(),
        (DType::FP8E8M0, vec![2, 2], e8m0_vals.to_vec()),
    );
    write_safetensors(&rt_path, &rt_tensors).unwrap();
    let rt_store = SafetensorsDir::open(&rt_path).unwrap();
    assert_eq!(rt_store.meta("scale.e8m0").unwrap().dtype, DType::FP8E8M0);
    let mut rt_bytes = vec![0u8; 4];
    rt_store
        .read_into_host("scale.e8m0", 0, &mut rt_bytes)
        .unwrap();
    assert_eq!(rt_bytes, e8m0_vals);

    assert_eq!(
        store.meta("aux.bool").unwrap_err().category,
        ErrorCategory::WeightArtifact
    );
    assert_eq!(
        store.meta("aux.c64").unwrap_err().category,
        ErrorCategory::WeightArtifact
    );
}

#[test]
fn composable_multiaxis_shard_concat_validation_and_rank_serde() {
    let dir = TestTempDir::new("st-multiaxis-shard");
    let st_path = dir.join("moe.safetensors");

    // 3D MoE tensor [E=4, N=6, K=2] where element (e, n, k) = e*100 + n*10 + k.
    let mut moe_vals = Vec::with_capacity(4 * 6 * 2);
    for e in 0u32..4 {
        for n in 0u32..6 {
            for k in 0u32..2 {
                moe_vals.push(e * 100 + n * 10 + k);
            }
        }
    }
    let a_vals: Vec<u32> = (0..8).collect();
    let b_vals: Vec<u32> = (100..108).collect();
    let mut map = BTreeMap::new();
    map.insert(
        "moe.w".to_owned(),
        (DType::U32, vec![4, 6, 2], u32_bytes(&moe_vals)),
    );
    map.insert("a".to_owned(), (DType::U32, vec![2, 4], u32_bytes(&a_vals)));
    map.insert("b".to_owned(), (DType::U32, vec![2, 4], u32_bytes(&b_vals)));
    write_safetensors(&st_path, &map).unwrap();
    let store = SafetensorsDir::open(&dir.path).unwrap();

    // 1. 3D EP(axis 0, world=2) x TP(axis 1, world=3) -> [2, 2, 2] per rank pair.
    let ep_tp_bind = WeightBind::tensor("moe.w").shard("ep", 0).shard("tp", 1);
    for ep_rank in 0u32..2 {
        for tp_rank in 0u32..3 {
            let ranks = RankAssignment::single_gpu()
                .with_group("ep", ep_rank, 2)
                .unwrap()
                .with_group("tp", tp_rank, 3)
                .unwrap();
            let roundtrip: RankAssignment =
                serde_json::from_str(&serde_json::to_string(&ranks).unwrap()).unwrap();
            assert_eq!(roundtrip, ranks);
            assert_eq!(roundtrip.groups().get("ep"), Some(&(ep_rank, 2)));
            assert_eq!(roundtrip.groups().get("tp"), Some(&(tp_rank, 3)));

            let plan =
                resolve_weight_bind("moe_w", &ep_tp_bind, DType::U32, 32, &store, &ranks).unwrap();
            assert_eq!(plan.shape, vec![2, 2, 2]);
            let mut dst = vec![0u8; plan.total_bytes];
            materialize_plan_to_host(&plan, &store, &mut dst).unwrap();
            let mut expected = Vec::new();
            for e in (ep_rank * 2)..((ep_rank + 1) * 2) {
                for n in (tp_rank * 2)..((tp_rank + 1) * 2) {
                    for k in 0..2 {
                        expected.push(e * 100 + n * 10 + k);
                    }
                }
            }
            assert_eq!(dst, u32_bytes(&expected));
        }
    }

    // 2. Concat-then-Shard (`Concat([a, b], axis=0).shard("tp", 1)` on [4, 4] -> [4, 2]).
    let ranks_tp1 = RankAssignment::single_gpu().with_group("tp", 1, 2).unwrap();
    let cat_then_shard =
        WeightBind::concat(0, vec![WeightBind::tensor("a"), WeightBind::tensor("b")])
            .shard("tp", 1);
    let plan =
        resolve_weight_bind("cat_s", &cat_then_shard, DType::U32, 32, &store, &ranks_tp1).unwrap();
    assert_eq!(plan.shape, vec![4, 2]);
    let mut dst = vec![0u8; plan.total_bytes];
    materialize_plan_to_host(&plan, &store, &mut dst).unwrap();
    assert_eq!(dst, u32_bytes(&[2, 3, 6, 7, 102, 103, 106, 107]));

    // 3. Static validation: reject duplicate ancestor Shard on same group, accept sibling Shards.
    let mut sb = veriengine_step::StepBuilder::new();
    let _tp = sb.group("tp", 2);
    let _ep = sb.group("ep", 2);
    let w_sib = sb.weight("w_sib", DType::U32, [2, 4]);
    let w_dup = sb.weight("w_dup", DType::U32, [2, 2]);
    let out = sb.output("out", DType::U32, [1]);
    let m0 = sb.module(
        "m0",
        "a".repeat(64),
        "m0.cubin",
        veriengine_step::ModuleKind::Cubin,
        "sm_90a",
    );
    let op = sb.op("use_w", |op| {
        let p0 = op.buf("p0", DType::U32, veriengine_step::Access::In);
        let p1 = op.buf("p1", DType::U32, veriengine_step::Access::In);
        let po = op.buf("po", DType::U32, veriengine_step::Access::Out);
        op.kernel_1d(
            m0,
            "k",
            1u64,
            32,
            vec![
                veriengine_step::KernelArg::param(p0),
                veriengine_step::KernelArg::param(p1),
                veriengine_step::KernelArg::param(po),
            ],
        );
    });
    sb.step_program("step", true, |p| {
        p.call(op, |c| {
            c.buf(w_sib).buf(w_dup).buf(out);
        });
    });
    let verified = sb.verify().unwrap();

    let good_bindings = WeightBindings::new()
        .bind(
            "w_sib",
            WeightBind::concat(
                0,
                vec![
                    WeightBind::tensor("a").shard("tp", 0),
                    WeightBind::tensor("b").shard("tp", 0),
                ],
            ),
        )
        .bind(
            "w_dup",
            WeightBind::tensor("a").shard("ep", 0).shard("tp", 1),
        );
    good_bindings.validate_against_graph(&verified).unwrap();

    let bad_bindings = WeightBindings::new()
        .bind("w_sib", WeightBind::tensor("a").shard("unknown_grp", 0))
        .bind(
            "w_dup",
            WeightBind::tensor("a").shard("tp", 0).shard("tp", 1),
        );
    let errs = bad_bindings.validate_against_graph(&verified).unwrap_err();
    assert!(
        errs.diagnostics
            .iter()
            .any(|d| d.message.contains("undeclared topology group"))
    );
    assert!(errs.diagnostics.iter().any(|d| {
        d.message
            .contains("cannot shard the same topology group twice")
    }));

    // 4. Runtime resolution rejects axis >= rank and non-divisible axis length.
    let bad_axis = WeightBind::tensor("a").shard("tp", 3);
    assert_eq!(
        resolve_weight_bind("bad_a", &bad_axis, DType::U32, 32, &store, &ranks_tp1)
            .unwrap_err()
            .category,
        ErrorCategory::WeightArtifact
    );
    let ranks_tp3 = RankAssignment::single_gpu().with_group("tp", 0, 3).unwrap();
    let bad_div = WeightBind::tensor("a").shard("tp", 0);
    assert_eq!(
        resolve_weight_bind("bad_d", &bad_div, DType::U32, 32, &store, &ranks_tp3)
            .unwrap_err()
            .category,
        ErrorCategory::WeightArtifact
    );
}
