use std::fs;
use std::path::PathBuf;

use crate::ir::{ErrorCategory, ShardAxis, WeightBind, WeightShard};

use super::*;

fn temp_safetensors_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("makos-step-st-{}-{tag}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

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
    let dir = temp_safetensors_dir("bind_all");
    let st_path = dir.join("model.safetensors");

    // Matrix A: [4, 4] u32 = 0..16
    let a_vals: Vec<u32> = (0..16).collect();
    // Matrix B: [4, 4] u32 = 100..116
    let b_vals: Vec<u32> = (100..116).collect();
    let mut map = BTreeMap::new();
    map.insert("a".to_owned(), (DType::U32, vec![4, 4], u32_bytes(&a_vals)));
    map.insert("b".to_owned(), (DType::U32, vec![4, 4], u32_bytes(&b_vals)));
    write_safetensors(&st_path, &map).unwrap();

    let store = SafetensorsDir::open(&dir).unwrap();
    assert_eq!(store.tensor_names(), vec!["a", "b"]);
    assert_eq!(store.bytes_read_from_disk(), 0);

    let ranks = RankAssignment::single_gpu()
        .with_group("tp", 1, 2)
        .unwrap()
        .with_group("ep", 0, 2)
        .unwrap();

    // 1. Row shard rank 1 of 2 on A[4, 4] -> rows 2..4 = 8..16.
    let row_bind = WeightBind::Tensor {
        source_name: "a".to_owned(),
        shard: Some(WeightShard {
            group: "tp".to_owned(),
            axis: ShardAxis::Row,
        }),
    };
    let plan = resolve_weight_bind("w_row", &row_bind, DType::U32, 32, &store, &ranks).unwrap();
    let mut buf = vec![0u8; plan.total_bytes];
    materialize_plan_to_host(&plan, &store, &mut buf).unwrap();
    assert_eq!(buf, u32_bytes(&[8, 9, 10, 11, 12, 13, 14, 15]));
    assert_eq!(store.bytes_read_from_disk(), 32);

    // 2. Col shard rank 1 of 2 on A[4, 4] -> cols 2..4 of each row.
    let col_bind = WeightBind::Tensor {
        source_name: "a".to_owned(),
        shard: Some(WeightShard {
            group: "tp".to_owned(),
            axis: ShardAxis::Col,
        }),
    };
    let plan = resolve_weight_bind("w_col", &col_bind, DType::U32, 32, &store, &ranks).unwrap();
    let mut buf = vec![0u8; plan.total_bytes];
    materialize_plan_to_host(&plan, &store, &mut buf).unwrap();
    assert_eq!(buf, u32_bytes(&[2, 3, 6, 7, 10, 11, 14, 15]));

    // 3. Concat along axis 1 of col-sharded A and col-sharded B -> [4, 4].
    let concat_bind = WeightBind::Concat {
        sources: vec![
            col_bind.clone(),
            WeightBind::Tensor {
                source_name: "b".to_owned(),
                shard: Some(WeightShard {
                    group: "tp".to_owned(),
                    axis: ShardAxis::Col,
                }),
            },
        ],
        axis: 1,
    };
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
        sources: vec![
            WeightBind::Tensor {
                source_name: "a".to_owned(),
                shard: None,
            },
            WeightBind::Tensor {
                source_name: "b".to_owned(),
                shard: None,
            },
        ],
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
        per_rank: vec![
            WeightBind::Tensor {
                source_name: "a".to_owned(),
                shard: None,
            },
            WeightBind::Tensor {
                source_name: "b".to_owned(),
                shard: None,
            },
        ],
    };
    let plan = resolve_weight_bind("w_ep", &by_group, DType::U32, 64, &store, &ranks).unwrap();
    let mut buf = vec![0u8; plan.total_bytes];
    materialize_plan_to_host(&plan, &store, &mut buf).unwrap();
    assert_eq!(buf, u32_bytes(&a_vals));

    // 6. Wrong expected size fails with WeightArtifact.
    let err = resolve_weight_bind("w_bad", &by_group, DType::U32, 128, &store, &ranks).unwrap_err();
    assert_eq!(err.category, ErrorCategory::WeightArtifact);

    let _ = fs::remove_dir_all(&dir);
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
    let cat = WeightBind::Concat {
        sources: vec![
            WeightBind::Tensor {
                source_name: "empty_a".to_owned(),
                shard: None,
            },
            WeightBind::Tensor {
                source_name: "empty_b".to_owned(),
                shard: None,
            },
        ],
        axis: 1,
    };
    let plan = resolve_weight_bind("cat0", &cat, DType::F32, 0, &EmptyStore, &ranks).unwrap();
    assert_eq!(plan.total_bytes, 0);
    assert!(plan.segments.is_empty());

    let inter = WeightBind::Interleave {
        sources: vec![
            WeightBind::Tensor {
                source_name: "empty_a".to_owned(),
                shard: None,
            },
            WeightBind::Tensor {
                source_name: "empty_b".to_owned(),
                shard: None,
            },
        ],
        group_size: 1,
    };
    let plan = resolve_weight_bind("int0", &inter, DType::F32, 0, &EmptyStore, &ranks).unwrap();
    assert_eq!(plan.total_bytes, 0);
    assert!(plan.segments.is_empty());
}

#[test]
fn safetensors_allows_unused_f64_i16_bool_and_parallelizes_large_multi_segment_concat() {
    let dir = temp_safetensors_dir("aux_and_parallel");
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
    let cat = WeightBind::Concat {
        sources: vec![
            WeightBind::Tensor {
                source_name: "part_a".to_owned(),
                shard: None,
            },
            WeightBind::Tensor {
                source_name: "part_b".to_owned(),
                shard: None,
            },
        ],
        axis: 1,
    };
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

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn rank_assignment_single_gpu_defaults_and_topology_validation() {
    let single = RankAssignment::single_gpu();
    assert_eq!(single.resolve("tp").unwrap(), (0, 1));

    let mut topo_single = TopologyDecl::default();
    topo_single.groups.insert("tp".to_owned(), 1);
    let resolved_single = single.for_topology(&topo_single).unwrap();
    assert_eq!(resolved_single.resolve("tp").unwrap(), (0, 1));

    // Multi-device topology group (> 1) MUST NOT silently default to (0, 1).
    let mut topo_multi = TopologyDecl::default();
    topo_multi.groups.insert("tp".to_owned(), 2);
    assert_eq!(
        single.for_topology(&topo_multi).unwrap_err().category,
        ErrorCategory::CallerApi
    );

    // Mismatched world_size must be rejected cleanly.
    let wrong_world = RankAssignment::single_gpu().with_group("tp", 0, 4).unwrap();
    assert_eq!(
        wrong_world.for_topology(&topo_multi).unwrap_err().category,
        ErrorCategory::CallerApi
    );

    // Exact explicit multi-device assignment succeeds, while an unassigned group fails `resolve`.
    let exact = RankAssignment::single_gpu().with_group("tp", 1, 2).unwrap();
    assert_eq!(
        exact
            .for_topology(&topo_multi)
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
    let dir = temp_safetensors_dir("aux_e8m0");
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
    let e8m0_bind = WeightBind::Tensor {
        source_name: "scale.e8m0".to_owned(),
        shard: None,
    };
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
    let _ = fs::remove_dir_all(&dir);
}
