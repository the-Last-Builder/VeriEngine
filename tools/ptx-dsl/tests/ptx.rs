//! PTX operand and control-flow regressions for the typed builder.

#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

use verikernel_dsl::{
    AtomicScope, ExternSmemArena, KernelBuilder, Mbarrier, MmaAcc, SmemAlign, SwizzleLayout,
    SwizzledTile,
};

fn assert_sequence(kb: KernelBuilder, lines: &[&str]) {
    let (ptx, size) = kb.clone().finish();
    assert_eq!(kb.clone().finish(), (ptx.clone(), size));
    let (with_hints, bytes, _) = kb.finish_with_hints();
    assert_eq!((&with_hints, bytes), (&ptx, size));
    let mut actual = ptx.lines().map(str::trim);
    for &line in lines {
        assert!(
            actual.any(|s| s == line),
            "missing or reordered `{line}` in {ptx}"
        );
    }
}

#[test]
fn nested_control_flow_preserves_label_order_and_signed_zero() {
    let mut kb = KernelBuilder::new("nested");
    kb.maxnreg(168);
    let limit = kb.param_u32("end");
    let iv = kb.const_u32(0);
    let acc = kb.const_f32(-0.0);
    let cond = kb.setp_lt_u32(iv, limit);
    kb.if_else(
        cond,
        |kb| {
            kb.while_lt_u32_step(iv, limit, 2, |kb, _| {
                kb.if_then(cond, |kb| {
                    let next = kb.add_f32_imm(acc, 1.0);
                    kb.assign_f32(acc, next);
                });
            });
        },
        KernelBuilder::fence_proxy_async_shared_cta,
    );
    kb.bar_sync();
    assert_eq!(
        kb.clone().finish_with_hints().2.as_deref(),
        Some(
            r#"{"if_else":[[4,19,0,5,15,17,18]],"if_then":[[8,12,0,9,11]],"while_lt_u32_step":[[5,15,1,0,2,1,8,12]]}"#
        )
    );
    assert_sequence(
        kb,
        &[
            ".visible .entry nested(.param .u32 end)",
            ".maxnreg 168",
            "ld.param.u32 %r0, [end];",
            "mov.u32 %r1, 0;",
            "mov.f32 %f0, 0f80000000;",
            "setp.lt.u32 %p0, %r1, %r0;",
            "@!%p0 bra L_1;",
            "L_3:",
            "setp.lt.u32 %p1, %r1, %r0;",
            "@!%p1 bra L_4;",
            "@!%p0 bra L_5;",
            "add.f32 %f1, %f0, 0f3f800000;",
            "mov.f32 %f0, %f1;",
            "L_5:",
            "add.u32 %r1, %r1, 2;",
            "bra L_3;",
            "L_4:",
            "bra L_2;",
            "L_1:",
            "fence.proxy.async.shared::cta;",
            "L_2:",
            "bar.sync 0;",
            "ret;",
        ],
    );
}

#[test]
fn guards_and_loops_reserve_labels_before_both_arms() {
    for mut kb in [
        KernelBuilder::new_sm90a("nested"),
        KernelBuilder::new("nested"),
    ] {
        let i = kb.const_u32(0);
        let limit = kb.const_u32(8);
        let p = kb.setp_lt_u32(i, limit);
        kb.if_else(
            p,
            |kb| kb.while_lt_u32_step(i, limit, 2, |kb, _| kb.if_then(p, |_| {})),
            |kb| {
                kb.if_then(p, |kb| {
                    kb.add_u32(i, limit);
                })
            },
        );
        kb.if_then(p, |_| {});
        let (ptx, bytes, hints) = kb.clone().finish_with_hints();
        assert_eq!(
            hints.as_deref(),
            Some(
                r#"{"if_else":[[3,18,0,4,12,14,17]],"if_then":[[7,9,0,8,8],[14,17,0,15,16],[18,20,0,19,19]],"while_lt_u32_step":[[4,12,0,1,2,1,7,9]]}"#
            )
        );
        assert!(ptx.ends_with(concat!(
            "    @!%p0 bra L_1;\nL_3:\n    setp.lt.u32 %p1, %r0, %r1;\n",
            "    @!%p1 bra L_4;\n    @!%p0 bra L_5;\nL_5:\n",
            "    add.u32 %r0, %r0, 2;\n    bra L_3;\nL_4:\n    bra L_2;\nL_1:\n",
            "    @!%p0 bra L_6;\n    add.u32 %r2, %r0, %r1;\nL_6:\nL_2:\n",
            "    @!%p0 bra L_7;\nL_7:\n    ret;\n}\n"
        )));
        assert_eq!(kb.finish(), (ptx, bytes));
    }
}

#[test]
fn explicit_empty_else_keeps_both_labels_and_callback_effects() {
    let mut kb = KernelBuilder::new("guard");
    let i = kb.const_u32(0);
    let p = kb.setp_lt_u32_imm(i, 1);
    let mut single = kb.clone();
    let then_body = |kb: &mut KernelBuilder| kb.if_then(p, |_| {});
    single.maxnreg(96);
    single.if_then(p, then_body);
    kb.if_else(p, then_body, |kb| kb.maxnreg(96));
    let (one, bytes) = single.clone().finish();
    let (two, shared, hints) = kb.clone().finish_with_hints();
    assert_eq!(single.finish_with_hints().0, one);
    assert_eq!(kb.finish(), (two.clone(), shared));
    assert_eq!(bytes, shared);
    assert_ne!(one, two);
    assert!(one.contains("@!%p0 bra L_1;\n    @!%p0 bra L_2;\nL_2:\nL_1:"));
    assert!(two.contains(".maxnreg 96\n"));
    assert!(two.contains("@!%p0 bra L_1;\n    @!%p0 bra L_3;\nL_3:\n    bra L_2;\nL_1:\nL_2:"));
    assert_eq!(
        hints.as_deref(),
        Some(r#"{"if_else":[[2,8,0,3,5,7,7]],"if_then":[[3,5,0,4,4]]}"#)
    );
}

#[test]
fn nested_waits_share_labels_but_return_if_uses_done() {
    let mut kb = KernelBuilder::new("waits");
    let ready = Mbarrier::declare(&mut kb, "ready").expect("barrier");
    let ptr = kb.param_ptr("ptr");
    let i = kb.const_u32(0);
    let p = kb.setp_lt_u32_imm(i, 1);
    kb.if_then(p, |kb| {
        ready.wait_parity(kb, 0);
        kb.return_if(p);
        kb.spin_acquire_u32_at_least(AtomicScope::Sys, ptr, i);
    });
    kb.if_then(p, |_| {});
    assert_sequence(
        kb,
        &[
            "@!%p0 bra L_1;",
            "L_2:",
            "mbarrier.try_wait.parity.shared::cta.b64 %p1, [ready], 0;",
            "@!%p1 bra L_2;",
            "@%p0 bra L_DONE;",
            "L_3:",
            "ld.acquire.sys.global.u32 %r1, [%rd0];",
            "@%p2 bra L_3;",
            "L_1:",
            "@!%p0 bra L_4;",
            "L_4:",
            "L_DONE:",
            "ret;",
        ],
    );
}

#[test]
fn late_declarations_reserve_user_symbols_including_fallback_names() {
    let mut kb = KernelBuilder::new("L_1");
    let i = kb.const_u32(0);
    let p = kb.setp_lt_u32_imm(i, 1);
    for _ in 0..5 {
        kb.if_then(p, |_| {});
    }
    kb.param_ptr("L_2");
    kb.declare_shared("L_3", SmemAlign::B4, "b32", 1)
        .expect("word");
    ExternSmemArena::declare(&mut kb, "L_4");
    kb.param_u32("L_1_0_0");
    kb.param_u32("L_1_0_1");
    kb.param_u32("L__5");
    assert_no_hints(kb.clone());
    assert_sequence(
        kb,
        &[
            ".extern .shared .align 128 .b8 L_4[];",
            ".visible .entry L_1(.param .u64 L_2, .param .u32 L_1_0_0, .param .u32 L_1_0_1, .param .u32 L__5)",
            ".shared .align 4 .b32 L_3[1];",
            "@!%p0 bra L_1_0_2;",
            "L_1_0_2:",
            "@!%p0 bra L_2_0_0;",
            "L_2_0_0:",
            "@!%p0 bra L_3_0_0;",
            "L_3_0_0:",
            "@!%p0 bra L_4_0_0;",
            "L_4_0_0:",
            "@!%p0 bra L_5;",
            "L_5:",
            "ld.param.u64 %rd0, [L_2];",
        ],
    );
}

#[test]
fn ascii_padding_is_ignored_only_when_reserving_label_names() {
    let mut kb = KernelBuilder::new("\tL_2 ");
    let i = kb.tid_x();
    let p = kb.setp_lt_u32_imm(i, 1);
    kb.if_then(p, |_| {});
    kb.if_then(p, |_| {});
    kb.param_u32("L_1 ");
    kb.param_ptr("\tL_1_0_0");
    kb.param_tensor_map(" L_1_0_1\t");
    kb.declare_shared("\r\nL_2_0_0 ", SmemAlign::B4, "b32", 1)
        .expect("word");
    ExternSmemArena::declare(&mut kb, " L_2_0_1\x0c");
    kb.return_if(p);

    let ptx = concat!(
        ".version 8.7\n.target sm_120a\n.address_size 64\n",
        ".extern .shared .align 128 .b8  L_2_0_1\x0c[];\n",
        ".visible .entry \tL_2 (.param .u32 L_1 , .param .u64 \tL_1_0_0, ",
        ".param .align 64 .b8  L_1_0_1\t[128])\n{\n",
        "    .reg .pred %p<1>;\n    .reg .b32 %r<2>;\n    .reg .b64 %rd<2>;\n",
        "    .shared .align 4 .b32 \r\nL_2_0_0 [1];\n",
        "    mov.u32 %r0, %tid.x;\n    setp.lt.u32 %p0, %r0, 1;\n",
        "    @!%p0 bra L_1_0_2;\nL_1_0_2:\n",
        "    @!%p0 bra L_2_0_2;\nL_2_0_2:\n",
        "    ld.param.u32 %r1, [L_1 ];\n",
        "    ld.param.u64 %rd0, [\tL_1_0_0];\n",
        "    cvta.param.u64 %rd1,  L_1_0_1\t;\n",
        "    @%p0 bra L_DONE;\nL_DONE:\n    ret;\n}\n"
    );
    assert_eq!(kb.clone().finish(), (ptx.to_string(), 4));
    assert_eq!(kb.finish_with_hints(), (ptx.to_string(), 4, None));
}

#[test]
fn replacing_guard_body_keeps_wait_and_guard_labels_distinct() {
    let mut kb = KernelBuilder::new("replace");
    let i = kb.const_u32(0);
    let p = kb.setp_lt_u32_imm(i, 1);
    let mut peer = kb.clone();
    let ready = Mbarrier::declare(&mut peer, "ready").expect("barrier");
    ready.wait_parity(&mut peer, 0);
    kb.if_then(p, |kb| *kb = peer);
    assert_no_hints(kb.clone());
    assert_sequence(kb, &["L_1:", "@!%p1 bra L_1;", "L_1_0_0:", "ret;"]);
}

#[test]
fn global_index_1d_vector_copy_matches_primitive_ptx_on_both_targets() {
    for (mut kb, target) in [
        (KernelBuilder::new_sm90a("vector_copy"), "sm_90a"),
        (KernelBuilder::new("vector_copy"), "sm_120a"),
    ] {
        let src = kb.param_ptr("src");
        let dst = kb.param_ptr("dst");
        let mut manual = kb.clone();
        let cta = manual.ctaid_x();
        let tid = manual.tid_x();
        let expected = manual.mad_lo_u32_imm(cta, 33, tid);
        let i = kb.global_index_1d(33);
        assert_eq!(i, expected);
        for (builder, i) in [(&mut kb, i), (&mut manual, expected)] {
            let read = builder.global_addr_1d(src, i, 4);
            let value = builder.ld_global_f32(read);
            let write = builder.global_addr_1d(dst, i, 4);
            builder.st_global_f32(write, value);
        }
        let ptx = format!(
            concat!(
                ".version 8.7\n.target {}\n.address_size 64\n",
                ".visible .entry vector_copy(.param .u64 src, .param .u64 dst)\n{{\n",
                "    .reg .b32 %r<3>;\n    .reg .b64 %rd<6>;\n    .reg .f32 %f<1>;\n",
                "    ld.param.u64 %rd0, [src];\n    ld.param.u64 %rd1, [dst];\n",
                "    mov.u32 %r0, %ctaid.x;\n    mov.u32 %r1, %tid.x;\n",
                "    mad.lo.u32 %r2, %r0, 33, %r1;\n",
                "    mul.wide.u32 %rd2, %r2, 4;\n    add.u64 %rd3, %rd0, %rd2;\n",
                "    ld.global.f32 %f0, [%rd3];\n",
                "    mul.wide.u32 %rd4, %r2, 4;\n    add.u64 %rd5, %rd1, %rd4;\n",
                "    st.global.f32 [%rd5], %f0;\n    ret;\n}}\n"
            ),
            target
        );
        let addresses = r#"{"global_addr_1d":[[5,0,2,4,2,3],[8,1,2,4,4,5]]}"#;
        let hints =
            r#"{"global_addr_1d":[[5,0,2,4,2,3],[8,1,2,4,4,5]],"global_index_1d":[[2,0,1,33,2]]}"#;
        assert_eq!(kb.clone().finish(), (ptx.clone(), 0));
        assert_eq!(
            manual.finish_with_hints(),
            (ptx.clone(), 0, Some(addresses.to_string()))
        );
        assert_eq!(kb.finish_with_hints(), (ptx, 0, Some(hints.to_string())));
    }
}

#[test]
fn global_index_1d_preserves_extreme_strides_and_nested_body_ranges() {
    for (step, block_x) in [(0, u32::MAX), (u32::MAX, 0)] {
        let mut kb = KernelBuilder::new("indices");
        let iv = kb.const_u32(0);
        let bound = kb.const_u32(8);
        let cond = kb.setp_lt_u32(iv, bound);
        kb.while_lt_u32_step(iv, bound, step, |kb, _| {
            kb.if_then(cond, |kb| {
                kb.global_index_1d(block_x);
                assert_no_hints(kb.clone());
            });
        });
        kb.global_index_1d(32);
        let (ptx, bytes, hints) = kb.clone().finish_with_hints();
        assert_eq!(kb.clone().finish(), (ptx.clone(), bytes));
        assert!(ptx.contains(&format!("mad.lo.u32 %r4, %r2, {block_x}, %r3;")));
        assert!(ptx.contains("L_2:\n    mov.u32 %r5, %ctaid.x;"));
        assert_eq!(
            hints,
            Some(format!(
                r#"{{"global_index_1d":[[7,2,3,{block_x},4],[14,5,6,32,7]],"if_then":[[6,11,0,7,10]],"while_lt_u32_step":[[3,14,0,1,{step},1,6,11]]}}"#
            ))
        );
        kb.param_ptr("indices");
        assert_no_hints(kb);
    }
}

#[test]
fn global_index_1d_shares_the_address_record_budget() {
    let mut kb = KernelBuilder::new("many_indices");
    let base = kb.param_ptr("base");
    let i = kb.global_index_1d(33);
    for _ in 1..16_384 {
        kb.global_addr_1d(base, i, 4);
    }
    assert!(kb.clone().finish_with_hints().2.is_some());
    kb.global_index_1d(33);
    assert_no_hints(kb);
}

fn indexed_copy(stride: u32, expand_manually: bool) -> KernelBuilder {
    let mut kb = KernelBuilder::new("indexed_copy");
    let src = kb.param_ptr("src");
    let dst = kb.param_ptr("dst");
    let i = kb.const_u32(0);
    let address = |kb: &mut KernelBuilder, base| {
        if expand_manually {
            let off = kb.mul_wide_u32_imm(i, stride);
            kb.add_u64(base, off)
        } else {
            kb.global_addr_1d(base, i, stride)
        }
    };
    let read = address(&mut kb, src);
    let value = kb.ld_global_f32(read);
    let write = address(&mut kb, dst);
    kb.st_global_f32(write, value);
    kb
}

#[test]
fn global_addr_1d_records_calls_not_matching_instruction_text() {
    for (stride, first, second) in [
        (
            4,
            "mul.wide.u32 %rd2, %r0, 4;",
            "mul.wide.u32 %rd4, %r0, 4;",
        ),
        (1, "cvt.u64.u32 %rd2, %r0;", "cvt.u64.u32 %rd4, %r0;"),
    ] {
        let kb = indexed_copy(stride, false);
        let (ptx, bytes, hints) = kb.clone().finish_with_hints();
        assert_eq!(bytes, 0);
        assert_eq!(
            hints,
            Some(format!(
                r#"{{"global_addr_1d":[[3,0,0,{stride},2,3],[6,1,0,{stride},4,5]]}}"#
            ))
        );
        assert_eq!(kb.clone().finish_with_hints(), (ptx.clone(), bytes, hints));
        assert_eq!(
            indexed_copy(stride, true).finish_with_hints(),
            (ptx, bytes, None)
        );
        assert_sequence(
            kb,
            &[
                ".target sm_120a",
                first,
                "add.u64 %rd3, %rd0, %rd2;",
                "ld.global.f32 %f0, [%rd3];",
                second,
                "add.u64 %rd5, %rd1, %rd4;",
                "st.global.f32 [%rd5], %f0;",
                "ret;",
            ],
        );
    }
}

#[test]
fn nested_guards_count_labels_and_empty_bodies_but_not_declarations() {
    let mut kb = KernelBuilder::new_sm90a("guards");
    kb.declare_shared("tile", SmemAlign::B16, "b32", 8)
        .expect("tile");
    let base = kb.param_ptr("base");
    let i = kb.tid_x();
    let pred = kb.setp_lt_u32_imm(i, 1);
    kb.if_then(pred, |kb| {
        kb.if_then(pred, |_| {});
        kb.global_addr_1d(base, i, 1);
    });
    kb.global_addr_1d(base, i, 4);
    let (ptx, bytes, hints) = kb.clone().finish_with_hints();
    assert_eq!(bytes, 32);
    assert_eq!(
        hints.as_deref(),
        Some(
            r#"{"global_addr_1d":[[6,0,0,1,1,2],[9,0,0,4,3,4]],"if_then":[[3,9,0,4,8],[4,6,0,5,5]]}"#
        )
    );
    assert_eq!(kb.clone().finish(), (ptx, bytes));
    assert_sequence(
        kb,
        &[
            "@!%p0 bra L_1;",
            "@!%p0 bra L_2;",
            "L_2:",
            "cvt.u64.u32 %rd1, %r0;",
            "L_1:",
            "mul.wide.u32 %rd3, %r0, 4;",
        ],
    );
}

#[test]
fn while_lt_u32_step_reports_structure_even_without_progress() {
    for overwrite in [false, true] {
        let mut kb = KernelBuilder::new("loop_body");
        let iv = kb.const_u32(0);
        let bound = kb.const_u32(8);
        kb.while_lt_u32_step(iv, bound, 0, |kb, i| {
            if overwrite {
                kb.assign_u32(i, bound);
            }
        });
        let (ptx, _, hints) = kb.finish_with_hints();
        assert!(ptx.contains("add.u32 %r0, %r0, 0;"));
        assert_eq!(ptx.contains("mov.u32 %r0, %r1;"), overwrite);
        let expected = if overwrite {
            r#"{"while_lt_u32_step":[[2,9,0,1,0,0,5,6]]}"#
        } else {
            r#"{"while_lt_u32_step":[[2,8,0,1,0,0,5,5]]}"#
        };
        assert_eq!(hints.as_deref(), Some(expected));
    }
}

fn assert_no_hints(kb: KernelBuilder) {
    let (ptx, bytes) = kb.clone().finish();
    assert_eq!(kb.finish_with_hints(), (ptx, bytes, None));
}

#[test]
fn unfinished_or_replaced_control_flow_has_no_attribution() {
    let mut kb = KernelBuilder::new("partial");
    let i = kb.tid_x();
    let pred = kb.setp_lt_u32_imm(i, 8);
    kb.if_then(pred, |kb| {
        let base = kb.param_ptr("base");
        kb.global_addr_1d(base, i, 4);
        assert_no_hints(kb.clone());
        *kb = indexed_copy(4, false);
    });
    assert_no_hints(kb);
}

#[test]
fn if_then_rejects_another_unfinished_body_at_the_same_row() {
    let mut kb = KernelBuilder::new("guards");
    let i = kb.tid_x();
    let p0 = kb.setp_lt_u32_imm(i, 8);
    let p1 = kb.setp_lt_u32_imm(i, 16);
    let mut peer = kb.clone();
    let mut snapshot = None;
    kb.if_then(p0, |kb| snapshot = Some(kb.clone()));
    peer.if_then(p1, |peer| *peer = snapshot.expect("unfinished guard"));
    let (ptx, bytes, hints) = kb.finish_with_hints();
    assert!(ptx.contains("@!%p0 bra L_1;"));
    assert_eq!(hints.as_deref(), Some(r#"{"if_then":[[3,5,0,4,4]]}"#));
    assert_eq!(peer.finish_with_hints(), (ptx, bytes, None));
}

#[test]
fn if_then_drops_hints_on_both_sides_of_a_live_swap() {
    let mut kb = KernelBuilder::new("swap");
    let i = kb.tid_x();
    let p0 = kb.setp_lt_u32_imm(i, 8);
    let p1 = kb.setp_lt_u32_imm(i, 16);
    let mut peer = kb.clone();
    kb.if_then(p0, |kb| peer.if_then(p1, |peer| std::mem::swap(kb, peer)));
    assert_no_hints(kb);
    assert_no_hints(peer);
}

#[test]
fn while_le_s32_keeps_address_hints_only_after_the_body_closes() {
    let mut kb = KernelBuilder::new("signed_loop");
    let base = kb.param_ptr("base");
    let iv = kb.const_u32(0);
    let bound = kb.const_u32(8);
    kb.while_le_s32(iv, bound, |kb, i| {
        kb.global_addr_1d(base, i, 4);
        assert_no_hints(kb.clone());
    });
    let (ptx, bytes) = kb.clone().finish();
    assert!(ptx.contains("L_2:"));
    let expected = (
        ptx,
        bytes,
        Some(r#"{"global_addr_1d":[[6,0,0,4,1,2]]}"#.to_string()),
    );
    assert_eq!(kb.clone().finish_with_hints(), expected);
    assert_eq!(kb.finish_with_hints(), expected);
}

#[test]
fn ambiguous_names_drop_all_candidates_without_changing_ptx() {
    for name in [
        "",
        "_",
        "L_DONE",
        "0bad",
        "x; ret;",
        "x\r\nret;",
        "x//",
        "\u{e9}",
    ] {
        let mut kb = KernelBuilder::new(name);
        let src = kb.param_ptr("src");
        let i = kb.const_u32(0);
        kb.global_addr_1d(src, i, 4);
        assert_no_hints(kb);
        let mut kb = indexed_copy(4, false);
        kb.param_u32(name);
        assert_no_hints(kb);
    }
    let mut kb = indexed_copy(4, false);
    kb.param_tensor_map("src");
    assert_no_hints(kb);
    let mut invalid = indexed_copy(4, false);
    let barrier = Mbarrier::declare(&mut invalid, "bad]").expect("layout");
    assert_no_hints(invalid);
    let mut kb = indexed_copy(4, false);
    barrier.arrive_cta(&mut kb);
    assert_no_hints(kb);
}

#[test]
fn expansion_budget_discards_the_whole_set_not_a_prefix() {
    let mut kb = KernelBuilder::new("many");
    let base = kb.param_ptr("base");
    let i = kb.const_u32(0);
    for _ in 0..16_384 {
        kb.global_addr_1d(base, i, 4);
    }
    assert!(kb.clone().finish_with_hints().2.is_some());
    let pred = kb.setp_lt_u32_imm(i, 1);
    kb.if_then(pred, |_| {});
    assert_no_hints(kb);
}

#[test]
fn static_shared_types_determine_array_size_and_aligned_footprint() {
    let mut kb = KernelBuilder::new("layout");
    for (ty, size, end) in [
        ("b8", 3, 3),
        ("b16", 6, 22),
        ("b32", 12, 44),
        ("u32", 12, 60),
        ("f32", 12, 76),
        ("b64", 24, 104),
    ] {
        let region = kb
            .declare_shared(format!("s_{ty}"), SmemAlign::B16, ty, 3)
            .expect("array");
        assert_eq!(region.size_bytes(), size);
        assert_eq!(kb.static_smem_bytes(), end);
    }
    SwizzledTile::declare(&mut kb, "tile", 2, SwizzleLayout::Xor128B).expect("swizzled tile");
    let (ptx, bytes) = kb.finish();
    assert_eq!(bytes, 128 + 256);
    for ty in ["b8", "b16", "b32", "u32", "f32", "b64"] {
        assert!(ptx.contains(&format!(".shared .align 16 .{ty} s_{ty}[3];")));
    }
    assert!(ptx.contains(".shared .align 128 .b8 tile[256];"));
}

#[test]
fn invalid_static_shared_declarations_leave_no_symbols_or_padding() {
    let mut kb = KernelBuilder::new("invalid");
    let before = kb.clone().finish();
    for (ty, count) in [("unknown", 1), ("b8", 0), ("b64", u32::MAX / 8 + 1)] {
        assert!(kb.declare_shared("bad", SmemAlign::B16, ty, count).is_err());
    }
    for rows in [0, u32::MAX / 128 + 1] {
        assert!(SwizzledTile::declare(&mut kb, "bad_tile", rows, SwizzleLayout::Xor128B).is_err());
    }
    assert_eq!(kb.clone().finish(), before);

    kb.declare_shared("first", SmemAlign::B4, "b8", 1)
        .expect("first byte");
    let first = kb.clone().finish();
    assert!(
        kb.declare_shared("padded", SmemAlign::B4, "b8", u32::MAX - 3)
            .is_err()
    );
    assert_eq!(kb.clone().finish(), first);
    kb.declare_shared("last", SmemAlign::B4, "b8", u32::MAX - 4)
        .expect("exact fit");
    assert_eq!(kb.static_smem_bytes(), u32::MAX);
    let full = kb.clone().finish();
    assert!(Mbarrier::declare(&mut kb, "overflow").is_err());
    assert_eq!(kb.finish(), full);
}

#[test]
fn tensor_map_positions_and_barrier_operands() {
    let mut kb = KernelBuilder::new("transfer");
    kb.param_ptr("ptr");
    let src = kb.param_tensor_map("src");
    let x = kb.param_u32("x");
    let dst = kb.param_tensor_map("dst");
    let ready = Mbarrier::declare(&mut kb, "ready").expect("static barrier");
    let mut arena = ExternSmemArena::declare(&mut kb, "arena");
    let barrier = arena.alloc(8, SmemAlign::B16);
    let tile = arena.alloc(128, SmemAlign::B256);
    let base = arena.base_addr(&mut kb);
    let done = Mbarrier::from_addr(barrier.addr(&mut kb));
    let addr = tile.addr(&mut kb);
    ready.init_cta(&mut kb, 1);
    done.init_cta_nofence(&mut kb, 1);
    ready.expect_tx_cta(&mut kb, 128);
    assert!(src.load_g2s(&mut kb, addr, &[], &ready).is_err());
    src.load_g2s(&mut kb, addr, &[x, base], &ready)
        .expect("load");
    ready.wait_parity(&mut kb, 1);
    done.arrive_cta(&mut kb);
    done.wait_parity_reg(&mut kb, x);
    kb.fence_proxy_async_shared_cta();
    dst.store_s2g(&mut kb, &[x], addr).expect("store");
    kb.cp_async_bulk_commit_group();
    kb.cp_async_bulk_wait_group_read(1);
    kb.cp_async_bulk_wait_group(0);
    assert_eq!(kb.static_smem_bytes(), 8);
    assert_sequence(
        kb,
        &[
            ".extern .shared .align 256 .b8 arena[];",
            ".visible .entry transfer(.param .u64 ptr, .param .align 64 .b8 src[128], .param .u32 x, .param .align 64 .b8 dst[128])",
            ".shared .align 16 .b64 ready[1];",
            "ld.param.u64 %rd0, [ptr];",
            "cvta.param.u64 %rd1, src;",
            "ld.param.u32 %r0, [x];",
            "cvta.param.u64 %rd2, dst;",
            "mov.u32 %r1, arena;",
            "mov.u32 %r2, arena;",
            "mov.u32 %r3, arena;",
            "add.u32 %r4, %r3, 256;",
            "mbarrier.init.shared::cta.b64 [ready], 1;",
            "fence.mbarrier_init.release.cluster;",
            "mbarrier.init.shared::cta.b64 [%r2], 1;",
            "mbarrier.arrive.expect_tx.shared::cta.b64 _, [ready], 128;",
            "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%r4], [%rd1, {%r0, %r1}], [ready];",
            "mbarrier.try_wait.parity.shared::cta.b64 %p0, [ready], 1;",
            "mbarrier.arrive.shared::cta.b64 _, [%r2];",
            "mbarrier.try_wait.parity.shared::cta.b64 %p1, [%r2], %r0;",
            "fence.proxy.async.shared::cta;",
            "cp.async.bulk.tensor.1d.global.shared::cta.tile.bulk_group [%rd2, {%r0}], [%r4];",
            "cp.async.bulk.commit_group;",
            "cp.async.bulk.wait_group.read 1;",
            "cp.async.bulk.wait_group 0;",
        ],
    );
}

#[test]
fn matrix_fragments_and_shuffle_keep_exact_operands() {
    let mut kb = KernelBuilder::new("fragments");
    let tile = kb
        .declare_shared("tile", SmemAlign::B128, "b8", 2048)
        .expect("shared tile");
    let addr = kb.smem_base(&tile);
    let iv = kb.const_u32(0);
    let end = kb.param_u32("end");
    let mut acc = MmaAcc::zero(&mut kb);
    kb.while_lt_u32_step(iv, end, 16, |kb, _| {
        let a = kb.ldmatrix_x4_b16(addr);
        let [b0, b1, ..] = kb.ldmatrix_x4_trans_b16(addr);
        acc.mma_bf16(kb, a, [b0, b1]);
        kb.stmatrix_x4_b16(addr, a, true);
    });
    let shuffled = kb.shfl_bfly_f32(acc.regs()[2], 8);
    kb.cvt_rn_bf16x2_f32(shuffled, acc.regs()[0]);
    assert_sequence(
        kb,
        &[
            "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r3, %r4, %r5, %r6}, [%r0];",
            "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%r7, %r8, %r9, %r10}, [%r0];",
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%f0, %f1, %f2, %f3}, {%r3, %r4, %r5, %r6}, {%r7, %r8}, {%f0, %f1, %f2, %f3};",
            "stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%r0], {%r3, %r4, %r5, %r6};",
            "shfl.sync.bfly.b32 %f4, %f2, 8, 31, 0xffffffff;",
            "cvt.rn.bf16x2.f32 %r11, %f4, %f0;",
        ],
    );
}

#[test]
fn wgmma_tracks_both_accumulators_and_descriptor_flags() {
    let mut kb = KernelBuilder::new_sm90a("warpgroup");
    let iv = kb.const_u32(0);
    let end = kb.param_u32("end");
    let arena = ExternSmemArena::declare(&mut kb, "arena");
    let addr = arena.base_addr(&mut kb);
    let a = kb.gmma_smem_desc(addr, SwizzleLayout::Xor128B);
    let b = kb.gmma_desc_add_byte_offset(a, 32);
    let ss = MmaAcc::zero(&mut kb).regs();
    let rs = MmaAcc::zero(&mut kb).regs();
    assert!(kb.wgmma_ss_bf16_f32(&ss[..3], a, b, true).is_err());
    kb.setmaxnreg_inc(168);
    kb.while_lt_u32_step(iv, end, 16, |kb, _| {
        let regs = kb.ldmatrix_x4_trans_b16(addr);
        kb.wgmma_fence();
        kb.wgmma_ss_bf16_f32_trans(&ss, a, b, false, true, false)
            .expect("shared operands");
        kb.wgmma_rs_bf16_f32_trans_b(&rs, regs, b, true)
            .expect("register operand");
        kb.wgmma_commit_group();
        kb.wgmma_wait_group(0);
    });
    kb.bar_sync();
    assert_sequence(
        kb,
        &[
            ".target sm_90a",
            "shr.u32 %r3, %r2, 4;",
            "and.b32 %r4, %r3, 16383;",
            "cvt.u64.u32 %rd0, %r4;",
            "or.b64 %rd1, %rd0, 0x4000004000010000;",
            "add.u64 %rd2, %rd1, 2;",
            "setmaxnreg.inc.sync.aligned.u32 168;",
            "wgmma.fence.sync.aligned;",
            "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%f0, %f1, %f2, %f3}, %rd1, %rd2, 0, 1, 1, 1, 0;",
            "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%f4, %f5, %f6, %f7}, {%r5, %r6, %r7, %r8}, %rd2, 1, 1, 1, 1;",
            "wgmma.commit_group.sync.aligned;",
            "wgmma.wait_group.sync.aligned 0;",
        ],
    );
}

#[test]
fn elementwise_memory_and_comparison_preserve_typed_operands() {
    let mut kb = KernelBuilder::new("elementwise");
    let ptr = kb.param_ptr("data");
    let tid = kb.tid_x();
    let addr = kb.global_addr_1d(ptr, tid, 2);
    let x = kb.ld_global_bf16_as_f32(addr);
    let y = kb.ld_global_f32(ptr);
    let pred = kb.setp_lt_u32_imm(tid, 32);
    let selected = kb.selp_f32_imm(f32::from_bits(0x7fc00001), x, pred);
    let sum = kb.add_f32(selected, y);
    kb.st_global_f32_as_bf16(addr, sum);
    kb.st_global_f32(ptr, x);
    assert_sequence(
        kb,
        &[
            ".reg .pred %p<1>;",
            ".reg .b16 %h<2>;",
            ".reg .b32 %r<1>;",
            ".reg .b64 %rd<3>;",
            ".reg .f32 %f<4>;",
            "mov.u32 %r0, %tid.x;",
            "mul.wide.u32 %rd1, %r0, 2;",
            "add.u64 %rd2, %rd0, %rd1;",
            "ld.global.b16 %h0, [%rd2];",
            "cvt.f32.bf16 %f0, %h0;",
            "ld.global.f32 %f1, [%rd0];",
            "setp.lt.u32 %p0, %r0, 32;",
            "selp.f32 %f2, 0f7fc00001, %f0, %p0;",
            "add.f32 %f3, %f2, %f1;",
            "cvt.rn.bf16.f32 %h1, %f3;",
            "st.global.b16 [%rd2], %h1;",
            "st.global.f32 [%rd0], %f0;",
        ],
    );
}

#[test]
fn arithmetic_preserves_typed_operands() {
    let mut kb = KernelBuilder::new("arithmetic");
    let i = kb.tid_x();
    let n = kb.param_u32("n");
    let remaining = kb.sub_u32(n, i);
    let pair = kb.mul_lo_u32_imm(i, 2);
    let offset = kb.mad_lo_u32(pair, n, i);
    let count = kb.min_u32(remaining, pair);
    let bytes = kb.shl_b32_imm(count, 2);
    let mask = kb.xor_b32(bytes, offset);
    let pred = kb.setp_lt_u32(i, n);
    kb.selp_u32(mask, i, pred);

    let x = kb.const_f32(1.0);
    let y = kb.const_f32(2.0);
    let diff = kb.sub_f32(y, x);
    let product = kb.mul_f32(diff, x);
    let sum = kb.fma_f32(x, y, product);
    let max = kb.max_f32(diff, sum);
    let exp = kb.ex2_approx_f32(max);
    kb.rcp_approx_ftz_f32(exp);
    assert_sequence(
        kb,
        &[
            "sub.u32 %r2, %r1, %r0;",
            "mul.lo.u32 %r3, %r0, 2;",
            "mad.lo.u32 %r4, %r3, %r1, %r0;",
            "min.u32 %r5, %r2, %r3;",
            "shl.b32 %r6, %r5, 2;",
            "xor.b32 %r7, %r6, %r4;",
            "selp.u32 %r8, %r7, %r0, %p0;",
            "sub.f32 %f2, %f1, %f0;",
            "mul.f32 %f3, %f2, %f0;",
            "fma.rn.f32 %f4, %f0, %f1, %f3;",
            "max.f32 %f5, %f2, %f4;",
            "ex2.approx.f32 %f6, %f5;",
            "rcp.approx.ftz.f32 %f7, %f6;",
        ],
    );
}

#[test]
fn emits_predicates_shared_memory_named_barriers_and_early_returns() {
    let mut kb = KernelBuilder::new("ptx_only");
    let addr = kb.const_u32(0);
    let limit = kb.const_u32(8);
    let pred = kb.setp_lt_u32(addr, limit);
    let x = kb.const_f32(1.0);
    kb.setp_ge_f32(x, x);
    kb.and_pred(pred, pred);
    kb.or_pred(pred, pred);
    kb.min_f32(x, x);
    kb.ld_shared_u32(addr);
    kb.st_shared_u32(addr, limit);
    kb.ldmatrix_x2_trans_b16(addr);
    kb.stmatrix_x2_b16(addr, [addr, limit], false);
    kb.bar_sync_named(1, 128);
    kb.if_else(pred, KernelBuilder::bar_sync, |kb| {
        kb.while_lt_u32_step(addr, limit, 1, |kb, _| kb.return_if(pred));
    });
    kb.bar_sync();
    let (ptx, _) = kb.finish();
    for op in [
        "setp.ge.f32",
        "and.pred",
        "or.pred",
        "min.f32",
        "ld.shared.u32",
        "st.shared.u32",
        "ldmatrix.sync.aligned.m8n8.x2",
        "stmatrix.sync.aligned.m8n8.x2",
        "bar.sync 1, 128",
        "bra L_DONE",
        "L_DONE:",
    ] {
        assert!(ptx.contains(op), "missing {op} in {ptx}");
    }
}
