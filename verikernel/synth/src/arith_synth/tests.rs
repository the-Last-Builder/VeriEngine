use super::*;
use verikernel_certified::general::{
    GeneralCheckErr, check_arith_obligation_cert, check_general_program_with_certs,
};

fn prove_obligation(ob: ArithObligation) -> Cert {
    prove_obligation_ref(&ob)
}

#[cfg(test)]
fn prove_obligation_ref(ob: &ArithObligation) -> Cert {
    let cert = synthesize_arith_cert(ob).unwrap();
    assert!(
        check_arith_obligation_cert(ob, &cert),
        "replay failed: {ob:?} {cert:?}"
    );
    cert
}

fn bound(var_id: u32, hi: i64) -> VarIntervalBound {
    VarIntervalBound {
        var_id,
        scope: VarScope::ThreadLocal,
        lo: 0,
        hi,
    }
}

#[cfg(test)]
#[test]
fn farkas_projects_multiple_premises_with_exact_multipliers() {
    let ctx = ArithContext {
        bounds: vec![bound(3, 4)],
        ..empty_context()
    };
    let cert = prove_obligation(ArithObligation::Formula {
        context: ctx,
        premises: vec![
            cmp(scale(&variable(1), 3).unwrap(), CmpOp::Le, variable(2)),
            cmp(variable(2), CmpOp::Le, variable(3)),
        ],
        conclusion: vec![cmp(variable(1), CmpOp::Le, constant(1))],
    });
    let Cert::Farkas {
        premise_weights,
        concl_weight,
        var_ub_weights,
        ..
    } = cert
    else {
        panic!("expected Farkas certificate");
    };
    assert_eq!(premise_weights, [(0, 1), (1, 1)]);
    assert_eq!(concl_weight, 3);
    assert_eq!(var_ub_weights, [(3, 1)]);
}

#[cfg(test)]
#[test]
fn case_split_refutes_a_fractional_only_solution() {
    let x = scale(&variable(2), 2).unwrap();
    let cert = prove_obligation(ArithObligation::Formula {
        context: empty_context(),
        premises: vec![
            cmp(x.duplicate(), CmpOp::Le, constant(1)),
            cmp(x, CmpOp::Ge, constant(1)),
        ],
        conclusion: vec![cmp(constant(0), CmpOp::Lt, constant(0))],
    });
    assert!(matches!(cert, Cert::CaseSplit { .. }));
}

#[cfg(test)]
#[test]
fn euclidean_def_proves_quotient_and_remainder_bounds() {
    let context = ArithContext {
        bounds: vec![bound(1, 63)],
        definitions: vec![EuclideanBinding {
            dividend: variable(1),
            divisor: 8,
            q_var: 2,
            r_var: 3,
        }],
        disjunctions: vec![],
    };
    let ob = ArithObligation::Formula {
        context,
        premises: vec![],
        conclusion: vec![
            cmp(variable(2), CmpOp::Le, constant(7)),
            cmp(variable(3), CmpOp::Ge, constant(0)),
        ],
    };
    let mut cert = prove_obligation_ref(&ob);
    let Cert::EuclideanDef { divisor, .. } = &mut cert else {
        panic!("missing definition")
    };
    *divisor = 7;
    assert!(!check_arith_obligation_cert(&ob, &cert));
}

#[cfg(test)]
#[test]
fn disjunction_elimination_and_equality_require_both_directions() {
    let context = ArithContext {
        bounds: vec![bound(0, 7)],
        definitions: vec![],
        disjunctions: vec![vec![
            cmp(variable(0), CmpOp::Le, constant(0)),
            cmp(variable(0), CmpOp::Ge, constant(7)),
        ]],
    };
    let cert = prove_obligation(ArithObligation::Formula {
        context,
        premises: vec![],
        conclusion: vec![cmp(variable(0), CmpOp::Ne, constant(4))],
    });
    assert!(matches!(cert, Cert::DisjElim { .. }));
    let cert = prove_obligation(ArithObligation::Formula {
        context: empty_context(),
        premises: vec![
            cmp(variable(1), CmpOp::Le, constant(2)),
            cmp(variable(1), CmpOp::Ge, constant(2)),
        ],
        conclusion: vec![cmp(variable(1), CmpOp::Eq, constant(2))],
    });
    assert!(matches!(cert, Cert::Conjunction { .. }));
}

#[cfg(test)]
#[test]
fn affine_writer_witnesses_dense_and_reversed_scatter() {
    for reverse in [false, true] {
        let write = if reverse {
            verikernel_certified::linear::expr_sub_checked(&constant(7), &variable(1)).unwrap()
        } else {
            variable(1)
        };
        let ob = ArithObligation::OutputCoverage {
            context: ArithContext {
                bounds: vec![bound(0, 7)],
                ..empty_context()
            },
            premises: vec![],
            vars: vec![bound(1, 7)],
            guards: vec![],
            write_coords: vec![write],
            target_coords: vec![variable(0)],
        };
        let mut cert = prove_obligation_ref(&ob);
        let Cert::WitnessInst { subst, .. } = &mut cert else {
            panic!("missing substitution")
        };
        subst[0].1 = constant(8);
        assert!(!check_arith_obligation_cert(&ob, &cert));
    }
    prove_obligation(ArithObligation::Exists {
        context: empty_context(),
        premises: vec![],
        vars: vec![bound(1, 7)],
        body: vec![cmp(variable(1), CmpOp::Eq, constant(4))],
    });
}

#[cfg(test)]
fn fixture(body: &str) -> (String, OpSpec, LaunchBinding) {
    let spec = OpSpec::from_json_str(r#"{
        "op_name":"scale", "params":[{"kind":"buffer","name":"src","dtype":"f32","shape":["32"],"access":"in"},
        {"kind":"buffer","name":"dst","dtype":"f32","shape":["32"],"access":"out"}],
        "numerics":{"mode":"exact_algebraic","min_acc_dtype":"f32"},
        "math":[{"op":"pointwise","out":"dst","func":"scale","inputs":["src"],"const_f64":2.0}]
    }"#).unwrap();
    let launch=LaunchBinding::from_json_str(r#"{"entry":"run","target_sm":"sm_120a","block":[32,1,1],"grid":["1","1","1"],"static_smem_bytes":128}"#).unwrap();
    let ptx = format!(
        r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry run(.param .u64 src, .param .u64 dst) {{
    .reg .b32 %r<8>;
    .reg .b64 %rd<4>;
    .reg .pred %p<2>;
    .shared .align 16 .b8 tile[128];
    ld.param.u64 %rd0, [src];
    ld.param.u64 %rd1, [dst];
    mov.u32 %r0, %tid.x;
    mov.u32 %r1, tile;
    mad.lo.u32 %r2, %r0, 4, %r1;
    {body}
    ret;
}}"#
    );
    (ptx, spec, launch)
}

const SHARED: &str = "st.shared.u32 [%r2], %r0;\n    bar.sync 0;\n    ld.shared.u32 %r3, [%r2];";

#[cfg(test)]
#[test]
fn shared_writer_replay_accepts_same_and_different_threads() {
    for address in ["%r2", "%r1 + 12"] {
        let (ptx, spec, launch) =
            fixture(&SHARED.replace("%r3, [%r2]", &format!("%r3, [{address}]")));
        let (p, certs) = synthesize_general_safety_certs(&ptx, &spec, &launch).unwrap();
        assert_eq!(check_general_program_with_certs(&p, &certs), Ok(4));
        assert!(matches!(certs[1], Cert::DisjElim { .. }));
        let Cert::WitnessInst { subst, .. } = &certs[3] else {
            panic!("missing writer")
        };
        if address != "%r2" {
            assert_eq!(subst, &[(THREAD_ID, constant(3))]);
        }
    }
}

#[cfg(test)]
#[test]
fn missing_barrier_and_conflicting_shared_store_fail_replay() {
    let (ptx, spec, launch) = fixture(SHARED);
    let (program, good) = synthesize_general_safety_certs(&ptx, &spec, &launch).unwrap();
    assert_eq!(check_general_program_with_certs(&program, &good), Ok(4));
    for (mutation, index) in [
        (ptx.replace("bar.sync 0;", ""), 3),
        (ptx.replace("[%r2], %r0", "[%r1], %r0"), 1),
    ] {
        let p = lift_ptx_to_general_program(&mutation, &spec, &launch).unwrap();
        let ctx = program_context(&p);
        let certs = emit_verified_obligations(&p.body, &p.launch)
            .unwrap()
            .iter()
            .map(|ob| candidate(ob, &ctx).unwrap_or(Cert::FastProve))
            .collect();
        assert_eq!(
            check_general_program_with_certs(&p, &certs),
            Err(GeneralCheckErr::Unproved { index })
        );
        assert!(synthesize_general_safety_certs(&mutation, &spec, &launch).is_err());
    }
}

#[cfg(test)]
#[test]
fn oob_store_is_rejected_before_self_disjointness() {
    let (ptx, spec, launch) =
        fixture("mad.wide.u32 %rd2, %r0, 4, %rd1;\n    st.global.u32 [%rd2], %r0;");
    let valid = lift_ptx_to_general_program(&ptx, &spec, &launch).unwrap();
    let certs = vec![Cert::FastProve, Cert::FastProve];
    assert_eq!(
        check_general_program_with_certs(&valid, &certs),
        Err(GeneralCheckErr::Unproved { index: 1 })
    );
    let out_of_bounds =
        lift_ptx_to_general_program(&ptx.replace("[%rd2]", "[%rd2 + 4]"), &spec, &launch).unwrap();
    assert_eq!(
        check_general_program_with_certs(&out_of_bounds, &certs),
        Err(GeneralCheckErr::Unproved { index: 0 })
    );
}

#[cfg(test)]
#[test]
fn pretested_loop_emits_induction_and_guarded_load_proofs() {
    let (ptx, spec, launch) = fixture(
        r#"mov.u32 %r4, 0;
header:
    setp.lt.u32 %p0, %r4, 32;
    @!%p0 bra done;
    mad.wide.u32 %rd2, %r4, 4, %rd0;
    ld.global.u32 %r5, [%rd2];
    add.u32 %r4, %r4, 1;
    bra header;
done:"#,
    );
    let (program, certs) = synthesize_general_safety_certs(&ptx, &spec, &launch).unwrap();
    assert_eq!(check_general_program_with_certs(&program, &certs), Ok(2));
    assert!(
        lift_ptx_to_general_program(&ptx.replace("%r4, %r4, 1", "%r4, %r4, 0"), &spec, &launch)
            .is_err()
    );
}

#[cfg(test)]
#[test]
fn no_synthetic_guards_for_unconditional_loads_or_unsupported_opcodes() {
    let (ptx, spec, mut launch) = fixture(
        "mov.u32 %r4, %ctaid.x;\n    shr.u32 %r5, %r4, 1;\n    mad.wide.u32 %rd2, %r5, 4, %rd0;\n    ld.global.u32 %r6, [%rd2];",
    );
    launch.grid[0] = "64".into();
    let (p, context) = lift_ptx_with_context(&ptx, &spec, &launch).unwrap();
    assert_eq!(context.arithmetic.definitions.len(), 1);
    assert_eq!(context.loaded_indices.len(), 1);
    assert!(matches!(
        p.body[0],
        CoreStmt::Inst {
            inst: CoreInst::GlobalLoad { .. },
            ..
        }
    ));
    assert!(synthesize_general_safety_certs(&ptx, &spec, &launch).is_err());
    assert!(
        lift_ptx_to_general_program(
            &ptx.replace("ld.global.u32", "ld.local.u32"),
            &spec,
            &launch
        )
        .is_err()
    );
}

#[cfg(test)]
#[test]
fn async_copy_wait_and_barrier_publish_a_shared_writer() {
    let (ptx, spec, launch) = fixture(
        r#"mad.wide.u32 %rd2, %r0, 4, %rd0;
    cp.async.ca.shared.global [%r2], [%rd2], 4;
    cp.async.commit_group;
    cp.async.wait_group 0;
    bar.sync 0;
    ld.shared.u32 %r3, [%r2];"#,
    );
    let (p, certs) = synthesize_general_safety_certs(&ptx, &spec, &launch).unwrap();
    assert_eq!(check_general_program_with_certs(&p, &certs), Ok(5));
    let unbalanced =
        lift_ptx_to_general_program(&ptx.replace("cp.async.wait_group 0;", ""), &spec, &launch)
            .unwrap();
    assert!(matches!(
        check_general_program_with_certs(&unbalanced, &certs),
        Err(GeneralCheckErr::Structural(Violation {
            kind: ViolationKind::CpAsyncUnbalancedOnExit,
            ..
        }))
    ));
}

#[cfg(test)]
#[test]
fn divergent_barrier_is_a_structural_replay_error() {
    let (ptx, spec, launch) = fixture("setp.eq.u32 %p0, %r0, 0;\n    @%p0 bar.sync 0;");
    let p = lift_ptx_to_general_program(&ptx, &spec, &launch).unwrap();
    assert!(matches!(
        check_general_program_with_certs(&p, &vec![]),
        Err(GeneralCheckErr::Structural(Violation {
            kind: ViolationKind::BarrierDivergence,
            ..
        }))
    ));
}

#[cfg(test)]
#[test]
fn invalid_integer_width_and_noncanonical_memory_forms_fail_closed() {
    for instruction in [
        "mul.hi.u32 %r3, %r0, 16;",
        "ld.global.v8.b32 %r3, [%rd0];",
        "ld.param.u32 %r3, [src];",
    ] {
        let (ptx, spec, launch) = fixture(instruction);
        assert!(lift_ptx_to_general_program(&ptx, &spec, &launch).is_err());
    }
}

#[cfg(test)]
#[test]
fn warp_matrix_and_shuffle_operations_preserve_collective_masks() {
    let (ptx, spec, mut launch) = fixture(
        r#"mad.lo.u32 %r4, %r0, 16, %r1;
    st.shared.v4.b32 [%r4], {%r0, %r0, %r0, %r0};
    bar.sync 0;
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r0, %r1, %r2, %r3}, [%r4];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%r4, %r5, %r6, %r7}, {%r0, %r1, %r2, %r3}, {%r0, %r1}, {%r0, %r1, %r2, %r3};
    shfl.sync.bfly.b32 %r0, %r4, 16, 31, 0xffffffff;"#,
    );
    let ptx = ptx.replace("tile[128]", "tile[512]");
    launch.static_smem_bytes = 512;
    let (program, certs) = synthesize_general_safety_certs(&ptx, &spec, &launch).unwrap();
    assert_eq!(check_general_program_with_certs(&program, &certs), Ok(4));
    assert!(program.body.iter().any(|s| matches!(
        s,
        CoreStmt::Inst {
            inst: CoreInst::MmaSync {
                kind: MmaKind::M16N8K16Bf16,
                ..
            },
            ..
        }
    )));
    let invalid =
        lift_ptx_to_general_program(&ptx.replace("0xffffffff", "0xfffffffe"), &spec, &launch)
            .unwrap();
    assert!(matches!(
        check_general_program_with_certs(&invalid, &certs),
        Err(GeneralCheckErr::Structural(Violation {
            kind: ViolationKind::ShuffleMaskMismatch,
            ..
        }))
    ));
}

#[cfg(test)]
#[test]
fn contextual_global_store_separates_ctas_and_rejects_overlap_and_oob() {
    use verikernel_certified::general::check_general_program_with_context_and_certs as replay;
    let (ptx, mut spec, mut launch) = fixture(
        "mov.u32 %r4, %ctaid.x;\n    mad.lo.u32 %r5, %r4, 32, %r0;\n    mad.wide.u32 %rd2, %r5, 4, %rd1;\n    st.global.u32 [%rd2], %r0;",
    );
    launch.grid[0] = "2".into();
    for param in &mut spec.params {
        if let verikernel_spec_io::ParamSpec::Buffer { shape, .. } = param {
            shape[0] = "64".into();
        }
    }
    let (prog, certs, lifted) =
        synthesize_general_safety_certs_with_context(&ptx, &spec, &launch).unwrap();
    let ctx = lifted.program_arith_context().unwrap();
    assert_eq!(replay(&prog, &ctx, &certs), Ok(2));
    assert!(check_general_program_with_certs(&prog, &certs).is_err());
    for (mutation, index) in [
        (ptx.replace("%r4, 32, %r0", "%r4, 31, %r0"), 1),
        (ptx.replace("[%rd2]", "[%rd2 + 4]"), 0),
    ] {
        let (prog, lifted) = lift_ptx_with_context(&mutation, &spec, &launch).unwrap();
        let ctx = lifted.program_arith_context().unwrap();
        assert_eq!(
            replay(&prog, &ctx, &certs),
            Err(GeneralCheckErr::Unproved { index })
        );
        assert!(synthesize_general_safety_certs_with_context(&mutation, &spec, &launch).is_err());
    }
}

#[cfg(test)]
#[test]
fn context_rejects_invalid_bindings_and_reserved_ids() {
    use verikernel_certified::general::context::SHADOW;
    let thread = || ProgramArithContext {
        thread_local_vars: vec![THREAD_ID],
        ..Default::default()
    };
    for p in [
        ProgramArithContext {
            var_bounds: vec![(1, 2, 1)],
            ..thread()
        },
        ProgramArithContext {
            var_bounds: vec![(0, 0, 3)],
            ..thread()
        },
        ProgramArithContext {
            var_bounds: vec![(SHADOW, 0, 1)],
            ..thread()
        },
        ProgramArithContext {
            cta_coord_vars: vec![1],
            var_bounds: vec![(1, 0, 3)],
            ..thread()
        },
        ProgramArithContext {
            euclidean_defs: vec![(1, 2, variable(0), 0)],
            ..thread()
        },
        ProgramArithContext {
            euclidean_defs: vec![(1, 1, variable(0), 4)],
            ..thread()
        },
        ProgramArithContext {
            linear_defs: vec![(1, variable(1))],
            ..thread()
        },
        ProgramArithContext {
            cta_local_vars: vec![0],
            ..thread()
        },
    ] {
        assert!(program_domain(&p, 32).is_none(), "{p:?}");
    }
}

#[cfg(test)]
#[test]
fn conditional_euclidean_index_proof_requires_grid_domain() {
    use verikernel_certified::general::check_general_program_with_context_and_certs as replay;
    let (ptx, spec, mut launch) = fixture(
        "mov.u32 %r4, %ctaid.x;\n    shr.u32 %r5, %r4, 1;\n    mad.wide.u32 %rd2, %r5, 4, %rd0;\n    ld.global.u32 %r6, [%rd2];",
    );
    launch.grid[0] = "64".into();
    let (prog, certs, lifted) =
        synthesize_general_safety_certs_with_context(&ptx, &spec, &launch).unwrap();
    assert_eq!(
        replay(&prog, &lifted.program_arith_context().unwrap(), &certs),
        Ok(1)
    );
    assert!(check_general_program_with_certs(&prog, &certs).is_err());
    launch.grid[0] = "65".into();
    let (bad, lifted) = lift_ptx_with_context(&ptx, &spec, &launch).unwrap();
    assert!(replay(&bad, &lifted.program_arith_context().unwrap(), &certs).is_err());
}

#[cfg(test)]
#[test]
fn guarded_writer_checks_derived_lane_and_barrier() {
    use verikernel_certified::general::check_general_program_with_context_and_certs as replay;
    let (ptx, spec, launch) = fixture(
        "shr.u32 %r4, %r0, 2;\n    and.b32 %r5, %r0, 3;\n    mad.lo.u32 %r6, %r4, 4, %r1;\n    setp.eq.u32 %p0, %r5, 0;\n    @%p0 st.shared.u32 [%r6], %r0;\n    bar.sync 0;\n    ld.shared.u32 %r3, [%r1 + 12];",
    );
    let (prog, mut certs, lifted) =
        synthesize_general_safety_certs_with_context(&ptx, &spec, &launch).unwrap();
    let ctx = lifted.program_arith_context().unwrap();
    assert_eq!(replay(&prog, &ctx, &certs), Ok(4));
    let Cert::WitnessInst { subst, .. } = &mut certs[3] else {
        panic!("expected a writer");
    };
    assert_eq!(subst.len(), 3);
    assert_eq!(subst[0], (THREAD_ID, constant(12)));
    subst[0].1 = constant(13);
    assert_eq!(
        replay(&prog, &ctx, &certs),
        Err(GeneralCheckErr::Unproved { index: 3 })
    );
    let missing = ptx.replace("bar.sync 0;", "");
    assert!(synthesize_general_safety_certs_with_context(&missing, &spec, &launch).is_err());
}

#[cfg(test)]
#[test]
fn xor_writer_requires_matching_row_and_checked_derived_substitution() {
    use verikernel_certified::general::check_program_obligation_cert as replay;
    let p = ProgramArithContext {
        var_bounds: vec![(1, 0, 7), (2, 0, 3), (3, 0, 7)],
        euclidean_defs: vec![(1, 2, variable(0), 4)],
        linear_defs: vec![(3, variable(1))],
        thread_local_vars: vec![0, 1, 2, 3],
        ..Default::default()
    };
    let ctx = program_domain(&p, 32).unwrap();
    let offset = || {
        add(
            &scale(&variable(3), 64).unwrap(),
            &scale(&variable(2), 16).unwrap(),
        )
        .unwrap()
    };
    let mut ob = ArithObligation::SharedReadInitialized {
        site_id: 3,
        region_id: 0,
        byte_offset: constant(80),
        width_bytes: 16,
        swizzle: SwizzleKind::Xor64B,
        swizzle_row: Some(constant(1)),
        addr_lanes: None,
        guards: vec![],
        writers: vec![SharedWriteSpec {
            site_id: 1,
            byte_offset: offset(),
            width_bytes: 16,
            swizzle: SwizzleKind::Xor64B,
            swizzle_row: Some(variable(3)),
            guards: vec![],
            is_cluster: false,
            dest_rank: None,
        }],
    };
    let cert = program_candidate(&ob, &ctx, &p, 32).unwrap();
    assert!(replay(&ob, &p, 32, &cert));
    if let ArithObligation::SharedReadInitialized { swizzle_row, .. } = &mut ob {
        *swizzle_row = Some(constant(2));
    }
    assert!(!replay(&ob, &p, 32, &cert));
    let mut pair = ArithObligation::SharedAccessDisjoint {
        site_id: 1,
        other_site_id: 1,
        region_id: 0,
        hazard: SharedHazardKind::WriteDisjoint,
        byte_offset: offset(),
        other_byte_offset: offset(),
        width_bytes: 16,
        other_width_bytes: 16,
        swizzle: SwizzleKind::Xor64B,
        other_swizzle: SwizzleKind::Xor64B,
        swizzle_row: Some(variable(3)),
        other_swizzle_row: Some(variable(3)),
        guards: vec![],
        other_guards: vec![],
        require_distinct_threads: true,
        is_cluster: false,
        atomic_same_addr_ok: false,
    };
    let cert = program_candidate(&pair, &ctx, &p, 32).unwrap();
    assert!(replay(&pair, &p, 32, &cert));
    if let ArithObligation::SharedAccessDisjoint {
        other_swizzle_row, ..
    } = &mut pair
    {
        *other_swizzle_row = Some(variable(2));
    }
    assert!(!replay(&pair, &p, 32, &cert));
}

#[cfg(test)]
#[test]
fn linear_read_partition_rejects_missing_bytes_tails_and_disabled_writers() {
    use verikernel_certified::general::check_program_obligation_cert as replay;
    let p = ProgramArithContext::default();
    let ctx = program_domain(&p, 32).unwrap();
    let read = |width, hole, disabled| ArithObligation::SharedReadInitialized {
        site_id: 5,
        region_id: 0,
        byte_offset: constant(0),
        width_bytes: width,
        swizzle: SwizzleKind::Linear,
        swizzle_row: None,
        addr_lanes: None,
        guards: vec![],
        writers: (0..4)
            .map(|i| SharedWriteSpec {
                site_id: i + 1,
                byte_offset: constant(i64::from(i * 4)),
                width_bytes: if hole && i == 1 { 3 } else { 4 },
                swizzle: SwizzleKind::Linear,
                swizzle_row: None,
                guards: if disabled && i == 2 {
                    vec![cmp(constant(0), CmpOp::Lt, constant(0))]
                } else {
                    vec![]
                },
                is_cluster: false,
                dest_rank: None,
            })
            .collect(),
    };
    let ob = read(16, false, false);
    let mut cert = program_candidate(&ob, &ctx, &p, 32).unwrap();
    assert!(replay(&ob, &p, 32, &cert));
    for bad in [
        read(17, false, false),
        read(16, true, false),
        read(16, false, true),
    ] {
        assert!(!replay(&bad, &p, 32, &cert));
    }
    let Cert::Conjunction { parts } = &mut cert else {
        panic!("expected four contiguous subreads");
    };
    assert_eq!(parts.len(), 4);
    parts.pop();
    assert!(!replay(&ob, &p, 32, &cert));
}

#[cfg(test)]
#[test]
fn selected_copy_size_preserves_the_exact_source_guard() {
    use verikernel_certified::general::check_general_program_with_context_and_certs as replay;
    let (ptx, spec, launch) = fixture(
        r#"mad.wide.u32 %rd2, %r0, 4, %rd0;
    setp.lt.u32 %p0, %r0, 31;
    selp.u32 %r4, 4, 0, %p0;
    cp.async.ca.shared.global [%r2], [%rd2 + 4], 4, %r4;
    cp.async.commit_group;
    cp.async.wait_group 0;
    bar.sync 0;"#,
    );
    let (prog, certs, metadata) =
        synthesize_general_safety_certs_with_context(&ptx, &spec, &launch).unwrap();
    assert!(replay(&prog, &metadata.program_arith_context().unwrap(), &certs).is_ok());
    for bad in [
        ptx.replace("%r0, 31;", "%r0, 32;"),
        ptx.replace("4, 0, %p0", "0, 4, %p0"),
    ] {
        assert!(synthesize_general_safety_certs_with_context(&bad, &spec, &launch).is_err());
    }
}

#[cfg(test)]
#[test]
fn loop_stride_proves_the_last_complete_group_only() {
    use verikernel_certified::general::check_general_program_with_context_and_certs as replay;
    let (ptx, spec, launch) = fixture(
        r#"mov.u32 %r4, 0;
header:
    setp.lt.u32 %p0, %r4, 32;
    @!%p0 bra done;
    mad.wide.u32 %rd2, %r4, 4, %rd0;
    ld.global.u32 %r5, [%rd2 + 12];
    add.u32 %r4, %r4, 4;
    bra header;
done:"#,
    );
    let (prog, certs, metadata) =
        synthesize_general_safety_certs_with_context(&ptx, &spec, &launch).unwrap();
    assert!(replay(&prog, &metadata.program_arith_context().unwrap(), &certs).is_ok());
    let bad = ptx.replace("%r4, %r4, 4;", "%r4, %r4, 3;");
    assert!(synthesize_general_safety_certs_with_context(&bad, &spec, &launch).is_err());
}

#[cfg(test)]
#[test]
fn scatter_requires_explicit_uniqueness_and_excludes_the_declared_sentinel() {
    use verikernel_certified::general::{
        ArrayElemInvariant, check_general_program_with_context_and_certs as replay,
    };
    use verikernel_spec_io::{BufferAccess, BufferElemInvariant, ParamSpec, SpecDType, ValueRange};
    let (ptx, mut spec, launch) = fixture(
        r#"mad.wide.u32 %rd2, %r0, 4, %rd0;
    ld.global.u32 %r3, [%rd2];
    mad.wide.u32 %rd3, %r3, 4, %rd1;
    st.global.u32 [%rd3], %r0;"#,
    );
    let ParamSpec::Buffer {
        dtype, value_range, ..
    } = &mut spec.params[0]
    else {
        panic!("missing source");
    };
    *dtype = SpecDType::U32;
    *value_range = Some(ValueRange {
        min: 0.0,
        max: 31.0,
    });
    let input = |access, invariant| {
        let mut s = spec.clone();
        if let ParamSpec::Buffer {
            access: mode,
            elem_invariant,
            ..
        } = &mut s.params[0]
        {
            *mode = access;
            *elem_invariant = invariant;
        }
        s
    };
    let unique = input(BufferAccess::In, Some(BufferElemInvariant::Unique));
    let (program, certs, lifted) =
        synthesize_general_safety_certs_with_context(&ptx, &unique, &launch).unwrap();
    let mut ctx = lifted.program_arith_context().unwrap();
    assert_eq!(ctx.array_reads[0].invariant, ArrayElemInvariant::Unique);
    assert_eq!(ctx.array_reads[0].flat_index, variable(THREAD_ID));
    assert_eq!(replay(&program, &ctx, &certs), Ok(3));
    ctx.array_reads[0].invariant = ArrayElemInvariant::None;
    assert!(replay(&program, &ctx, &certs).is_err());
    assert!(synthesize_general_safety_certs_with_context(&ptx, &spec, &launch).is_err());
    let mutable = input(BufferAccess::InOut, Some(BufferElemInvariant::Unique));
    let (writable, domain) = lift_ptx_with_context(&ptx, &mutable, &launch).unwrap();
    assert!(domain.array_reads.is_empty());
    assert_eq!(
        replay(&writable, &lifted.program_arith_context().unwrap(), &certs),
        Err(GeneralCheckErr::InvalidContext)
    );

    for value in [0, 7] {
        let except = input(
            BufferAccess::In,
            Some(BufferElemInvariant::UniqueExcept { value }),
        );
        let guarded = ptx.replace(
            "st.global",
            &format!("setp.ne.u32 %p0, %r3, {value};\n    @%p0 st.global"),
        );
        let (good, proof, domain) =
            synthesize_general_safety_certs_with_context(&guarded, &except, &launch).unwrap();
        let ctx = domain.program_arith_context().unwrap();
        assert_eq!(
            ctx.array_reads[0].invariant,
            ArrayElemInvariant::UniqueExcept { sentinel: value }
        );
        assert_eq!(replay(&good, &ctx, &proof), Ok(3));
        assert!(replay(&program, &ctx, &proof).is_err());
        assert!(replay(&program, &ctx, &certs).is_err());
        assert!(synthesize_general_safety_certs_with_context(&ptx, &except, &launch).is_err());
    }
}

#[cfg(test)]
#[test]
fn opposite_guards_require_congruent_reads_from_the_same_element() {
    use verikernel_certified::general::check_general_program_with_context_and_certs as replay;
    let (ptx, spec, launch) = fixture(
        r#"ld.global.u32 %r3, [%rd0];
    ld.global.u32 %r4, [%rd0];
    setp.eq.u32 %p0, %r0, 0;
    setp.lt.u32 %p1, %r3, 8;
    and.pred %p0, %p0, %p1;
    @%p0 st.global.u32 [%rd1], %r0;
    setp.eq.u32 %p0, %r0, 1;
    setp.ge.u32 %p1, %r4, 8;
    and.pred %p0, %p0, %p1;
    @%p0 st.global.u32 [%rd1], %r0;"#,
    );
    let (program, proof, domain) =
        synthesize_general_safety_certs_with_context(&ptx, &spec, &launch).unwrap();
    let mut ctx = domain.program_arith_context().unwrap();
    assert_eq!(ctx.array_reads.len(), 2);
    assert!(replay(&program, &ctx, &proof).is_ok());
    ctx.array_reads[1].invariant = verikernel_certified::general::ArrayElemInvariant::Unique;
    assert!(program_domain(&ctx, launch.block_threads()).is_none());
    let bad = ptx.replace("%r4, [%rd0]", "%r4, [%rd0 + 4]");
    let (mutated, domain) = lift_ptx_with_context(&bad, &spec, &launch).unwrap();
    assert!(replay(&mutated, &domain.program_arith_context().unwrap(), &proof).is_err());
    assert!(synthesize_general_safety_certs_with_context(&bad, &spec, &launch).is_err());
}

#[cfg(test)]
#[test]
fn chunked_wy_requires_matched_reads_and_rejects_overlapping_writes() {
    use verikernel_certified::general::check_general_program_with_context_and_certs as replay;
    let spec = OpSpec::from_json_str(
        r#"{
        "op_name":"recurrence", "params":[
          {"kind":"buffer","name":"begin","dtype":"u32","shape":["2"],"access":"in"},
          {"kind":"buffer","name":"length","dtype":"u32","shape":["2"],"access":"in"},
          {"kind":"buffer","name":"x","dtype":"f32","shape":["4"],"access":"in"},
          {"kind":"buffer","name":"state","dtype":"f32","shape":["2"],"access":"in_out"},
          {"kind":"buffer","name":"dst","dtype":"f32","shape":["4"],"access":"out"}],
        "numerics":{"mode":"exact_algebraic","min_acc_dtype":"f32"},
        "math":[{"op":"chunked_wy","out":"dst","state_inout":"state","u":"x","w":"x","q":"x",
          "a":"x","k_tail_t":"x","p":"x","decay":"x","seq_starts":"begin","seq_counts":"length"}]
    }"#,
    )
    .unwrap();
    let launch = LaunchBinding::from_json_str(
        r#"{"entry":"run","target_sm":"sm_120a","block":[32,1,1],"grid":["2","1","1"]}"#,
    )
    .unwrap();
    let ptx = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry run(.param .u64 begin, .param .u64 length, .param .u64 x, .param .u64 state, .param .u64 dst) {
    .reg .b32 %r<6>;
    .reg .b64 %rd<4>;
    .reg .pred %p<2>;
    ld.param.u64 %rd0, [begin];
    ld.param.u64 %rd1, [length];
    ld.param.u64 %rd2, [dst];
    mov.u32 %r0, %ctaid.x;
    mad.wide.u32 %rd3, %r0, 4, %rd0;
    ld.global.u32 %r1, [%rd3];
    mad.wide.u32 %rd3, %r0, 4, %rd1;
    ld.global.u32 %r2, [%rd3];
    mov.u32 %r5, %tid.x;
    setp.eq.u32 %p1, %r5, 0;
    mov.u32 %r3, 0;
header:
    setp.lt.u32 %p0, %r3, %r2;
    @!%p0 bra done;
    add.u32 %r4, %r1, %r3;
    mad.wide.u32 %rd3, %r4, 4, %rd2;
    @%p1 st.global.u32 [%rd3], %r0;
    add.u32 %r3, %r3, 1;
    bra header;
done:
    ret;
}"#;
    let (program, certs, domain) =
        synthesize_general_safety_certs_with_context(ptx, &spec, &launch).unwrap();
    let ctx = domain.program_arith_context().unwrap();
    assert_eq!(ctx.chunk_partitions.len(), 1);
    assert_eq!(replay(&program, &ctx, &certs), Ok(certs.len()));
    let mut undeclared = spec.clone();
    undeclared.math.clear();
    let (_, domain) = lift_ptx_with_context(ptx, &undeclared, &launch).unwrap();
    assert!(domain.chunk_partitions.is_empty());
    assert!(replay(&program, &domain.program_arith_context().unwrap(), &certs).is_err());
    for bad in [
        ptx.replace("%r0, 4, %rd1", "0, 4, %rd1"),
        ptx.replace("%r4, %r1, %r3", "%r4, 0, %r3"),
        ptx.replace("%r0, 4, %rd0", "0, 4, %rd0")
            .replace("%r0, 4, %rd1", "0, 4, %rd1"),
    ] {
        let (overlap, domain) = lift_ptx_with_context(&bad, &spec, &launch).unwrap();
        assert!(replay(&overlap, &domain.program_arith_context().unwrap(), &certs).is_err());
        assert!(synthesize_general_safety_certs_with_context(&bad, &spec, &launch).is_err());
    }
}

#[cfg(test)]
#[test]
fn guarded_tiled_store_requires_disjoint_thread_and_iteration_digits() {
    use verikernel_certified::general::check_general_program_with_context_and_certs as replay;
    let (ptx, mut spec, launch) = fixture(
        r#"mov.u32 %r4, 0;
header:
    setp.lt.u32 %p0, %r4, 112;
    @!%p0 bra done;
    add.u32 %r5, %r4, %r0;
    setp.lt.u32 %p1, %r5, 112;
    mad.wide.u32 %rd2, %r5, 4, %rd1;
    @%p1 st.global.u32 [%rd2], %r0;
    add.u32 %r4, %r4, 32;
    bra header;
done:"#,
    );
    for param in &mut spec.params {
        if let verikernel_spec_io::ParamSpec::Buffer { shape, .. } = param {
            *shape = vec!["1".into(), "112".into()];
        }
    }
    let (program, certs, lifted) =
        synthesize_general_safety_certs_with_context(&ptx, &spec, &launch).unwrap();
    assert!(replay(&program, &lifted.program_arith_context().unwrap(), &certs).is_ok());
    let overlap = ptx.replace("%r4, %r4, 32", "%r4, %r4, 31");
    let (bad, lifted) = lift_ptx_with_context(&overlap, &spec, &launch).unwrap();
    assert!(replay(&bad, &lifted.program_arith_context().unwrap(), &certs).is_err());
    assert!(synthesize_general_safety_certs_with_context(&overlap, &spec, &launch).is_err());
}
