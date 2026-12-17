use std::collections::BTreeMap;

use veriengine_step::{
    Access, DType, DimExpr, ErrorCategory, KernelArg, LaunchAction, LaunchSpec, ModuleId, OpDecl,
    OpParam, OpResource, PackField, PackStruct, ParamIdx, ParamKind, SwizzleMode, TensorMapDecl,
    VarDecl, VarId, WhenRange,
};

use super::abi::{ExpectedParamSpec, check_param_abi_match, expected_kernel_param_layout};
use super::compile::{effective_launch_shared_mem_bound, requires_non_portable_cluster_optin};
use super::compiled::{
    AlignedPackBuf, ArgStorage, BasePtrSource, CompiledArg, CompiledGemmArg, CompiledGemmLaunch,
    CompiledLaunch, CompiledLaunchKind, CompiledPackField, CompiledScalarExpr, LaunchErrCtx,
    LaunchEvalCtx, PointerBacking, ResolvedSpan, SpanCollector, SpanGeom,
    kernel_args_all_spans_const, resolve_gemm_launch, resolve_pointer_and_span,
    validate_compiled_launch_const_spans,
};
use super::*;
use crate::cache::CacheSession;
use crate::state_pool::StatePools;
use crate::sys::CUtensorMap;

#[test]
fn abi_layout_checker_reports_exact_param_count_width_and_alignment_mismatches() {
    let expected = vec![
        ExpectedParamSpec {
            size_bytes: 8,
            require_align: 8,
        },
        ExpectedParamSpec {
            size_bytes: 4,
            require_align: 4,
        },
        ExpectedParamSpec {
            size_bytes: 128,
            require_align: 64,
        },
    ];

    // Exact match succeeds on sm_120 (cbank base 0x380, 128-byte aligned).
    assert!(check_param_abi_match("m::k", &expected, &[(0, 8), (8, 4), (64, 128)], 12).is_ok());
    // Hopper sm_90 (cbank base 0x210): TensorMap lives at offset 0x70 (0x210 + 0x70 = 0x280).
    assert!(check_param_abi_match("m::k", &expected, &[(0, 8), (8, 4), (0x70, 128)], 9).is_ok());
    // Hopper sm_90 rejects unaligned 128B struct at offset 0x0 or 0x10 (cbank 0x210 / 0x220).
    let err_hopper_align =
        check_param_abi_match("m::k", &expected, &[(0, 8), (8, 4), (0x10, 128)], 9).unwrap_err();
    assert_eq!(err_hopper_align.category, ErrorCategory::KernelArtifact);
    assert!(err_hopper_align.subject.contains("param[2]"));
    // Ampere sm_80 (cbank base 0x160): over-aligned param lives at offset 0x20 (0x180).
    assert!(check_param_abi_match("m::k", &expected, &[(0, 8), (8, 4), (0x20, 128)], 8).is_ok());
    // Future unknown SM falls back to 16-byte cbank alignment without false positives.
    assert!(check_param_abi_match("m::k", &expected, &[(0, 8), (8, 4), (0x70, 128)], 99).is_ok());
    assert_eq!(
        check_param_abi_match("m::k", &expected, &[(0, 8), (8, 4), (0x18, 128)], 99)
            .unwrap_err()
            .category,
        ErrorCategory::KernelArtifact
    );

    // Wrong count fails with KernelArtifact.
    let err_cnt = check_param_abi_match("m::k", &expected, &[(0, 8), (8, 4)], 12).unwrap_err();
    assert_eq!(err_cnt.category, ErrorCategory::KernelArtifact);
    assert!(err_cnt.to_string().contains("3 parameters"));

    // Wrong scalar width (8 bytes instead of 4 bytes) fails naming param[1].
    let err_width =
        check_param_abi_match("m::k", &expected, &[(0, 8), (8, 8), (64, 128)], 12).unwrap_err();
    assert_eq!(err_width.category, ErrorCategory::KernelArtifact);
    assert!(err_width.subject.contains("param[1]"));
    assert!(err_width.expected.contains("4 bytes"));
    assert!(err_width.actual.contains("8 bytes"));

    // Misaligned 4-byte scalar offset (offset 9) fails naming param[1].
    let err_scalar_align =
        check_param_abi_match("m::k", &expected, &[(0, 8), (9, 4), (64, 128)], 12).unwrap_err();
    assert_eq!(err_scalar_align.category, ErrorCategory::KernelArtifact);
    assert!(err_scalar_align.subject.contains("param[1]"));

    // Misaligned TensorMap offset (16 instead of 64-byte aligned on sm_120) fails naming param[2].
    let err_align =
        check_param_abi_match("m::k", &expected, &[(0, 8), (8, 4), (16, 128)], 12).unwrap_err();
    assert_eq!(err_align.category, ErrorCategory::KernelArtifact);
    assert!(err_align.subject.contains("param[2]"));
}

#[test]
fn packed_struct_with_tensormap_enforces_64b_abi_align_and_128b_host_storage() {
    let op = OpDecl {
        name: "op_tm".to_owned(),
        params: vec![OpParam {
            name: "x".to_owned(),
            kind: ParamKind::Buffer { dtype: DType::F32 },
            access: Access::In,
        }],
        locals: Vec::new(),
        launches: Vec::new(),
    };

    let pack_with_tm = PackStruct {
        total_bytes: 192,
        fields: vec![
            PackField {
                byte_offset: 0,
                width_bytes: 8,
                value: Box::new(KernelArg::param(ParamIdx(0))),
            },
            PackField {
                byte_offset: 64,
                width_bytes: 128,
                value: Box::new(KernelArg::TensorMap(TensorMapDecl {
                    base: OpResource::Param(ParamIdx(0)),
                    dtype: DType::F32,
                    dims: vec![DimExpr::Const(16), DimExpr::Const(16)],
                    strides: vec![DimExpr::Const(64)],
                    box_dims: vec![16, 16],
                    swizzle: SwizzleMode::None,
                })),
            },
        ],
    };
    let args = vec![KernelArg::Pack(pack_with_tm)];
    let expected = expected_kernel_param_layout(&op, 0, &args).unwrap();
    assert_eq!(expected.len(), 1);
    assert_eq!(expected[0].size_bytes, 192);
    assert_eq!(expected[0].require_align, 64);

    // 16-byte offset must be rejected on sm_120 while 64-byte aligned (sm_120) and 0x70
    // (Hopper sm_90, cbank 0x210 + 0x70 = 0x280) offsets succeed.
    assert_eq!(
        check_param_abi_match("m0::k_tm", &expected, &[(16, 192)], 12)
            .unwrap_err()
            .category,
        ErrorCategory::KernelArtifact
    );
    assert!(check_param_abi_match("m0::k_tm", &expected, &[(64, 192)], 12).is_ok());
    assert!(check_param_abi_match("m0::k_tm", &expected, &[(0x70, 192)], 9).is_ok());
    assert_eq!(
        check_param_abi_match("m0::k_tm", &expected, &[(0, 192)], 9)
            .unwrap_err()
            .category,
        ErrorCategory::KernelArtifact
    );

    // Host packed storage is guaranteed 128-byte aligned and preserves bytes across slot boundaries.
    let mut pack_buf = AlignedPackBuf::new(192);
    let addr = pack_buf.as_mut_void_ptr() as usize;
    assert_eq!(addr % 128, 0);
    pack_buf
        .write_at(0, &0x1122_3344_5566_7788u64.to_le_bytes())
        .unwrap();
    let tm_bytes: Vec<u8> = (0..128u8).collect();
    pack_buf.write_at(64, &tm_bytes).unwrap();
    assert_eq!(
        pack_buf.slots[0].0[0..8],
        0x1122_3344_5566_7788u64.to_le_bytes()
    );
    assert_eq!(pack_buf.slots[0].0[64..128], tm_bytes[0..64]);
    assert_eq!(pack_buf.slots[1].0[0..64], tm_bytes[64..128]);
}

#[test]
fn engine_and_state_pools_satisfy_thread_transfer_bounds() {
    fn assert_send<T: Send>() {}
    fn assert_send_sync<T: Send + Sync>() {}

    assert_send::<Engine>();
    assert_send::<CacheSession>();
    assert_send_sync::<StatePools>();
    assert_send_sync::<PendingStep>();
}

#[test]
fn effective_launch_shared_mem_bound_respects_when_range_and_cluster_optin_threshold() {
    let vars = vec![VarDecl {
        name: "tokens".to_owned(),
        min: 1,
        max: 2048,
    }];
    let tok_expr = DimExpr::var(VarId(0));
    let dim_bindings = [Some(&tok_expr)];
    let base_launch = LaunchSpec {
        when: Some(WhenRange {
            param: ParamIdx(0),
            min: 1,
            max: 16,
        }),
        action: LaunchAction::Kernel {
            module: ModuleId(0),
            entry: "k_smem".to_owned(),
            grid: [DimExpr::Const(16), DimExpr::Const(1), DimExpr::Const(1)],
            block: [256, 1, 1],
            shared_mem: ParamIdx(0) * 4096,
            cluster: Some([16, 1, 1]),
            pdl: false,
            args: Vec::new(),
        },
    };

    // Clamped by `when` (`1..=16`): 16 * 4096 = 65536 (NOT 2048 * 4096 = 8 MiB).
    assert_eq!(
        effective_launch_shared_mem_bound(&base_launch, &dim_bindings, &vars, &[]).unwrap(),
        65_536
    );

    // Unconstrained launch inherits global `tokens.max = 2048`.
    let mut unconstrained = base_launch.clone();
    unconstrained.when = None;
    assert_eq!(
        effective_launch_shared_mem_bound(&unconstrained, &dim_bindings, &vars, &[]).unwrap(),
        2048 * 4096
    );

    // Non-portable cluster opt-in triggers strictly above 8 CTAs per cluster.
    assert!(!requires_non_portable_cluster_optin(None));
    assert!(!requires_non_portable_cluster_optin(Some([1, 1, 1])));
    assert!(!requires_non_portable_cluster_optin(Some([8, 1, 1])));
    assert!(!requires_non_portable_cluster_optin(Some([2, 2, 2])));
    assert!(requires_non_portable_cluster_optin(Some([16, 1, 1])));
    assert!(requires_non_portable_cluster_optin(Some([4, 4, 1])));
    assert!(requires_non_portable_cluster_optin(Some([3, 3, 1])));
}

#[test]
fn resolved_span_detects_contiguous_and_strided_plane_conflicts_accurately() {
    // 1. Contiguous vs Contiguous: overlapping writable fails (even for identical arg_idx/same
    //    underlying writable resource), disjoint passes, (In, In) sharing passes.
    let c_read = ResolvedSpan {
        arg_idx: 0,
        is_write: false,
        geom: SpanGeom::Contiguous {
            start: 0x1000,
            end: 0x1400,
        },
    };
    let c_read_same = ResolvedSpan {
        arg_idx: 1,
        is_write: false,
        geom: SpanGeom::Contiguous {
            start: 0x1000,
            end: 0x1400,
        },
    };
    let c_write_overlap = ResolvedSpan {
        arg_idx: 1,
        is_write: true,
        geom: SpanGeom::Contiguous {
            start: 0x1200,
            end: 0x1600,
        },
    };
    let c_write_disjoint = ResolvedSpan {
        arg_idx: 1,
        is_write: true,
        geom: SpanGeom::Contiguous {
            start: 0x1400,
            end: 0x1800,
        },
    };
    let c_write_dup = ResolvedSpan {
        arg_idx: 0,
        is_write: true,
        geom: SpanGeom::Contiguous {
            start: 0x1000,
            end: 0x1400,
        },
    };

    assert!(!c_read.conflicts_with(&c_read_same));
    assert!(c_read.conflicts_with(&c_write_overlap));
    assert!(c_write_overlap.conflicts_with(&c_read));
    assert!(!c_read.conflicts_with(&c_write_disjoint));
    // No param_slot exemption: duplicate writable spans on the same range MUST conflict.
    assert!(c_write_dup.conflicts_with(&c_write_dup));
    assert!(c_read.conflicts_with(&c_write_dup));

    // 2. StridedPlane vs StridedPlane in the SAME merged VMM pool:
    //    distinct intra-frame planes ([0, 128) vs [128, 320)) are disjoint even when both write!
    let plane_a = ResolvedSpan {
        arg_idx: 0,
        is_write: true,
        geom: SpanGeom::StridedPlane {
            pool_base: 0x10_0000,
            pool_end: 0x10_4000,
            plane_start: 0,
            plane_end: 128,
        },
    };
    let plane_b = ResolvedSpan {
        arg_idx: 1,
        is_write: true,
        geom: SpanGeom::StridedPlane {
            pool_base: 0x10_0000,
            pool_end: 0x10_4000,
            plane_start: 128,
            plane_end: 320,
        },
    };
    let plane_b_sub_overlap = ResolvedSpan {
        arg_idx: 2,
        is_write: false,
        geom: SpanGeom::StridedPlane {
            pool_base: 0x10_0000,
            pool_end: 0x10_4000,
            plane_start: 192,
            plane_end: 320,
        },
    };
    let plane_a_ro_0 = ResolvedSpan {
        arg_idx: 0,
        is_write: false,
        geom: SpanGeom::StridedPlane {
            pool_base: 0x10_0000,
            pool_end: 0x10_4000,
            plane_start: 0,
            plane_end: 128,
        },
    };
    let plane_a_ro_1 = ResolvedSpan {
        arg_idx: 1,
        is_write: false,
        geom: SpanGeom::StridedPlane {
            pool_base: 0x10_0000,
            pool_end: 0x10_4000,
            plane_start: 0,
            plane_end: 128,
        },
    };
    let other_pool = ResolvedSpan {
        arg_idx: 1,
        is_write: true,
        geom: SpanGeom::StridedPlane {
            pool_base: 0x20_0000,
            pool_end: 0x20_4000,
            plane_start: 0,
            plane_end: 128,
        },
    };

    assert!(!plane_a.conflicts_with(&plane_b));
    assert!(plane_b.conflicts_with(&plane_b_sub_overlap));
    assert!(!plane_a_ro_0.conflicts_with(&plane_a_ro_1));
    assert!(!plane_a.conflicts_with(&other_pool));

    // 3. Contiguous vs StridedPlane checks against pool_base..pool_end.
    let buf_inside_pool = ResolvedSpan {
        arg_idx: 3,
        is_write: false,
        geom: SpanGeom::Contiguous {
            start: 0x10_2000,
            end: 0x10_2100,
        },
    };
    let buf_outside_pool = ResolvedSpan {
        arg_idx: 3,
        is_write: true,
        geom: SpanGeom::Contiguous {
            start: 0x30_0000,
            end: 0x30_1000,
        },
    };
    assert!(plane_a.conflicts_with(&buf_inside_pool));
    assert!(buf_inside_pool.conflicts_with(&plane_a));
    assert!(!plane_a.conflicts_with(&buf_outside_pool));

    // 4. SpanCollector handles >16 inline spans via overflow spill without dropping checks.
    let mut collector = SpanCollector::new();
    for i in 0u16..24 {
        let base = 0x40_0000 + u64::from(i) * 0x100;
        collector
            .push_checked(ResolvedSpan {
                arg_idx: i,
                is_write: true,
                geom: SpanGeom::Contiguous {
                    start: base,
                    end: base + 0x100,
                },
            })
            .unwrap();
    }
    let conflict = collector.push_checked(ResolvedSpan {
        arg_idx: 99,
        is_write: false,
        geom: SpanGeom::Contiguous {
            start: 0x40_0000 + 22 * 0x100 + 0x40,
            end: 0x40_0000 + 23 * 0x100,
        },
    });
    assert!(conflict.is_err());
}

#[test]
fn pointer_resolution_and_arg_storage_enforce_bounds_and_disjointness() {
    let err_ctx = LaunchErrCtx {
        prog_name: "forward",
        call_idx: 0,
        op_name: "test_op",
    };
    let empty_sources = BTreeMap::new();
    let eval = LaunchEvalCtx {
        ctx: None,
        var_vals: &[],
        derive_sources: &empty_sources,
        err_ctx,
    };

    // 1. Contiguous backing-range overrun and u64 wraparound rejected as CallerApi.
    let buf_backing = PointerBacking::Contiguous {
        base: BasePtrSource::Fixed(0x10_0000),
        size_bytes: 256,
    };
    let ok = resolve_pointer_and_span(
        &buf_backing,
        &CompiledScalarExpr::Const(128),
        &CompiledScalarExpr::Const(64),
        None,
        0,
        true,
        eval,
    )
    .unwrap();
    assert_eq!(ok.0, 0x10_0000 + 192);
    assert_eq!(
        ok.1,
        ResolvedSpan {
            arg_idx: 0,
            is_write: true,
            geom: SpanGeom::Contiguous {
                start: 0x10_0000 + 192,
                end: 0x10_0000 + 256,
            },
        }
    );

    let overrun = resolve_pointer_and_span(
        &buf_backing,
        &CompiledScalarExpr::Const(256),
        &CompiledScalarExpr::Const(0),
        None,
        0,
        true,
        eval,
    )
    .unwrap_err();
    assert_eq!(overrun.category, ErrorCategory::CallerApi);

    let wraparound = resolve_pointer_and_span(
        &PointerBacking::Contiguous {
            base: BasePtrSource::Fixed(u64::MAX - 32),
            size_bytes: 16,
        },
        &CompiledScalarExpr::Const(64),
        &CompiledScalarExpr::Const(0),
        None,
        0,
        false,
        eval,
    )
    .unwrap_err();
    assert_eq!(wraparound.category, ErrorCategory::CallerApi);

    // 2. StridedPlane sub-plane offset within logical_bytes succeeds; escaping plane fails as CallerApi.
    let plane_b_backing = PointerBacking::StridedPlane {
        pool_base: 0x20_0000,
        pool_end: 0x20_4000,
        plane_offset: 128,
        plane_logical_bytes: 192,
    };
    let (st_ptr, st_span) = resolve_pointer_and_span(
        &plane_b_backing,
        &CompiledScalarExpr::Const(64),
        &CompiledScalarExpr::Const(0),
        None,
        1,
        true,
        eval,
    )
    .unwrap();
    assert_eq!(st_ptr, 0x20_0000 + 192);
    assert_eq!(
        st_span,
        ResolvedSpan {
            arg_idx: 1,
            is_write: true,
            geom: SpanGeom::StridedPlane {
                pool_base: 0x20_0000,
                pool_end: 0x20_4000,
                plane_start: 192,
                plane_end: 320,
            },
        }
    );
    let st_overrun = resolve_pointer_and_span(
        &plane_b_backing,
        &CompiledScalarExpr::Const(192),
        &CompiledScalarExpr::Const(0),
        None,
        1,
        true,
        eval,
    )
    .unwrap_err();
    assert_eq!(st_overrun.category, ErrorCategory::CallerApi);

    // Multi-page TMA footprint on a StridedPlane stays valid when contained in pool_end,
    // and fails as CallerApi when exceeding pool_end.
    let (tma_ptr, tma_span) = resolve_pointer_and_span(
        &plane_b_backing,
        &CompiledScalarExpr::Const(0),
        &CompiledScalarExpr::Const(0),
        Some(4096 + 192),
        2,
        false,
        eval,
    )
    .unwrap();
    assert_eq!(tma_ptr, 0x20_0000 + 128);
    assert_eq!(
        tma_span.geom,
        SpanGeom::StridedPlane {
            pool_base: 0x20_0000,
            pool_end: 0x20_4000,
            plane_start: 128,
            plane_end: 320,
        }
    );
    let tma_pool_overrun = resolve_pointer_and_span(
        &plane_b_backing,
        &CompiledScalarExpr::Const(0),
        &CompiledScalarExpr::Const(0),
        Some(0x4000),
        2,
        false,
        eval,
    )
    .unwrap_err();
    assert_eq!(tma_pool_overrun.category, ErrorCategory::CallerApi);

    // 3. ArgStorage::build catches writable conflicts across Pointer, Pack, and TensorMap,
    //    rejects duplicate writable pointers `[p0, p0]`, and allows `[in_p, in_p]` + distinct merged StridedPlanes.
    let plane_a_backing = PointerBacking::StridedPlane {
        pool_base: 0x20_0000,
        pool_end: 0x20_4000,
        plane_offset: 0,
        plane_logical_bytes: 128,
    };
    let valid_args = vec![
        CompiledArg::Pointer {
            backing: plane_a_backing,
            call_offset: CompiledScalarExpr::Const(0),
            launch_offset: CompiledScalarExpr::Const(0),
            arg_idx: 0,
            is_write: true,
        },
        CompiledArg::Pointer {
            backing: plane_b_backing,
            call_offset: CompiledScalarExpr::Const(0),
            launch_offset: CompiledScalarExpr::Const(0),
            arg_idx: 1,
            is_write: true,
        },
        CompiledArg::Pointer {
            backing: buf_backing.clone(),
            call_offset: CompiledScalarExpr::Const(0),
            launch_offset: CompiledScalarExpr::Const(0),
            arg_idx: 2,
            is_write: false,
        },
        CompiledArg::Pointer {
            backing: buf_backing.clone(),
            call_offset: CompiledScalarExpr::Const(0),
            launch_offset: CompiledScalarExpr::Const(0),
            arg_idx: 3,
            is_write: false,
        },
    ];
    assert!(kernel_args_all_spans_const(&valid_args));
    assert!(ArgStorage::build(&valid_args, eval, true).is_ok());
    assert!(ArgStorage::build(&valid_args, eval, false).is_ok());

    // Duplicate writable pointers `[p0, p0]` MUST be rejected at launch time as CallerApi.
    let dup_writable_args = vec![
        CompiledArg::Pointer {
            backing: buf_backing.clone(),
            call_offset: CompiledScalarExpr::Const(0),
            launch_offset: CompiledScalarExpr::Const(0),
            arg_idx: 0,
            is_write: true,
        },
        CompiledArg::Pointer {
            backing: buf_backing.clone(),
            call_offset: CompiledScalarExpr::Const(0),
            launch_offset: CompiledScalarExpr::Const(0),
            arg_idx: 1,
            is_write: true,
        },
    ];
    let dup_err = ArgStorage::build(&dup_writable_args, eval, true)
        .err()
        .expect("duplicate writable pointers [p0, p0] must fail");
    assert_eq!(dup_err.category, ErrorCategory::CallerApi);

    // Dynamic var offset makes `kernel_args_all_spans_const` return false so runtime check runs.
    let dynamic_args = vec![CompiledArg::Pointer {
        backing: buf_backing.clone(),
        call_offset: CompiledScalarExpr::Var(0),
        launch_offset: CompiledScalarExpr::Const(0),
        arg_idx: 0,
        is_write: true,
    }];
    assert!(!kernel_args_all_spans_const(&dynamic_args));

    // Packed pointer overlapping a top-level writable TensorMap is caught as CallerApi.
    let pack_vs_tm_args = vec![
        CompiledArg::TensorMap {
            map: Box::new(CUtensorMap { opaque: [0u64; 16] }),
            span: ResolvedSpan {
                arg_idx: 0,
                is_write: true,
                geom: SpanGeom::Contiguous {
                    start: 0x10_0000,
                    end: 0x10_0080,
                },
            },
        },
        CompiledArg::Pack {
            total_bytes: 8,
            fields: vec![CompiledPackField {
                byte_offset: 0,
                width_bytes: 8,
                value: Box::new(CompiledArg::Pointer {
                    backing: buf_backing,
                    call_offset: CompiledScalarExpr::Const(64),
                    launch_offset: CompiledScalarExpr::Const(0),
                    arg_idx: 1,
                    is_write: false,
                }),
            }],
        },
    ];
    let pack_err = ArgStorage::build(&pack_vs_tm_args, eval, true)
        .err()
        .expect("packed pointer overlapping writable TensorMap must fail");
    assert_eq!(pack_err.category, ErrorCategory::CallerApi);

    // 4. GEMM launch validation: disjoint slices & (In, In) pass; overlapping d or overrun fail
    //    both dynamically and via compile-time constant eager validation.
    let shared_buf = PointerBacking::Contiguous {
        base: BasePtrSource::Fixed(0x50_0000),
        size_bytes: 128,
    };
    let gemm_a = CompiledGemmArg {
        backing: shared_buf.clone(),
        call_offset: CompiledScalarExpr::Const(0),
        launch_offset: CompiledScalarExpr::Const(0),
        dtype: DType::F32,
    };
    let gemm_b = CompiledGemmArg {
        backing: shared_buf.clone(),
        call_offset: CompiledScalarExpr::Const(0),
        launch_offset: CompiledScalarExpr::Const(0),
        dtype: DType::F32,
    };
    let gemm_d_disjoint = CompiledGemmArg {
        backing: shared_buf.clone(),
        call_offset: CompiledScalarExpr::Const(64),
        launch_offset: CompiledScalarExpr::Const(0),
        dtype: DType::F32,
    };
    let gemm_d_overlap = CompiledGemmArg {
        backing: shared_buf.clone(),
        call_offset: CompiledScalarExpr::Const(32),
        launch_offset: CompiledScalarExpr::Const(0),
        dtype: DType::F32,
    };
    let gemm_d_overrun = CompiledGemmArg {
        backing: shared_buf,
        call_offset: CompiledScalarExpr::Const(96),
        launch_offset: CompiledScalarExpr::Const(0),
        dtype: DType::F32,
    };

    let disjoint_gemm = CompiledGemmLaunch {
        trans_a: false,
        trans_b: false,
        accumulate: false,
        fast_accum: false,
        a: gemm_a.clone(),
        b: gemm_b.clone(),
        d: gemm_d_disjoint,
        scale_a: None,
        scale_b: None,
        m: CompiledScalarExpr::Const(4),
        n: CompiledScalarExpr::Const(4),
        k: CompiledScalarExpr::Const(4),
    };
    let resolved = resolve_gemm_launch(&disjoint_gemm, eval).unwrap();
    assert_eq!(resolved.a_ptr, 0x50_0000);
    assert_eq!(resolved.b_ptr, 0x50_0000);
    assert_eq!(resolved.d_ptr, 0x50_0040);

    let overlap_launch = CompiledLaunch {
        when: None,
        kind: CompiledLaunchKind::CublasLtGemm(Box::new(CompiledGemmLaunch {
            trans_a: false,
            trans_b: false,
            accumulate: false,
            fast_accum: false,
            a: gemm_a.clone(),
            b: gemm_b.clone(),
            d: gemm_d_overlap,
            scale_a: None,
            scale_b: None,
            m: CompiledScalarExpr::Const(4),
            n: CompiledScalarExpr::Const(4),
            k: CompiledScalarExpr::Const(4),
        })),
    };
    let eager_overlap_err =
        validate_compiled_launch_const_spans(&overlap_launch, err_ctx).unwrap_err();
    assert_eq!(eager_overlap_err.category, ErrorCategory::CallerApi);

    let overrun_launch = CompiledLaunch {
        when: None,
        kind: CompiledLaunchKind::CublasLtGemm(Box::new(CompiledGemmLaunch {
            trans_a: false,
            trans_b: false,
            accumulate: false,
            fast_accum: false,
            a: gemm_a,
            b: gemm_b,
            d: gemm_d_overrun,
            scale_a: None,
            scale_b: None,
            m: CompiledScalarExpr::Const(4),
            n: CompiledScalarExpr::Const(4),
            k: CompiledScalarExpr::Const(4),
        })),
    };
    let eager_overrun_err =
        validate_compiled_launch_const_spans(&overrun_launch, err_ctx).unwrap_err();
    assert_eq!(eager_overrun_err.category, ErrorCategory::CallerApi);
}
