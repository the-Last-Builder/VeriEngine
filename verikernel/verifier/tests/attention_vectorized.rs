#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

use verikernel::smt::SolverMode;
use verikernel::spec::{LaunchBinding, OpSpec};
use verikernel::verify::{Domain, DomainStatus, Verdict, VerifyConfig, VerifyReport, verify_ptx};
use verikernel_dsl::{KernelBuilder, Reg32, RegF32, SmemAlign};

const SPEC: &str = r#"{
    "op_name":"paged_decode", "dims":{"tokens":{"min":1,"max":32768}},
    "params":[
        {"kind":"buffer","name":"q","dtype":"bf16","shape":["tokens","16","1","256"],"access":"in","value_range":{"min":-65536,"max":65536}},
        {"kind":"buffer","name":"k","dtype":"bf16","shape":["8109923","4","2","256"],"access":"in","value_range":{"min":-65536,"max":65536}},
        {"kind":"buffer","name":"v","dtype":"bf16","shape":["8109923","4","2","256"],"access":"in","value_range":{"min":-65536,"max":65536}},
        {"kind":"buffer","name":"selected","dtype":"u32","shape":["tokens","513"],"access":"in","value_range":{"min":0,"max":8109922}},
        {"kind":"buffer","name":"kv_lens","dtype":"u32","shape":["tokens"],"access":"in","value_range":{"min":1,"max":2051}},
        {"kind":"buffer","name":"out","dtype":"f32","shape":["tokens","16","1","256"],"access":"out"},
        {"kind":"scalar","name":"tokens","dtype":"u32","binds_dim":"tokens","positive":true}
    ],
    "numerics":{"min_acc_dtype":"f32","mode":"exact_algebraic","require_finite":true},
    "math":[{"op":"attention","out":"out","q":"q","k":"k","v":"v","scale":0.0625,"causal":false,"page_table":"selected","kv_lens":"kv_lens"}]
}"#;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Pattern {
    Direct,
    Gqa,
    Staged,
    Split,
}

fn unpack(k: &mut KernelBuilder, packed: [Reg32; 4]) -> Vec<RegF32> {
    packed
        .into_iter()
        .flat_map(|r| {
            let (lo, hi) = k.unpack_bf16x2_to_f32(r);
            [lo, hi]
        })
        .collect()
}

fn read_tile(k: &mut KernelBuilder, lane: Reg32, base: u32) -> Vec<RegF32> {
    (0..4)
        .flat_map(|i| {
            let addr = k.add_u32_imm(lane, base + i * 128);
            let packed = k.ld_shared_u32(addr);
            let (lo, hi) = k.unpack_bf16x2_to_f32(packed);
            [lo, hi]
        })
        .collect()
}

// Build the schedules with the public DSL, without external model files.
fn kernel(pattern: Pattern) -> (String, u32) {
    let mut k = KernelBuilder::new("paged_decode");
    let q = k.param_ptr("q");
    let key = k.param_ptr("k");
    let val = k.param_ptr("v");
    let table = k.param_ptr("selected");
    let lengths = k.param_ptr("kv_lens");
    let out = k.param_ptr("out");
    let lse = (pattern == Pattern::Split).then(|| k.param_ptr("lse"));
    k.param_u32("tokens");
    let head = k.ctaid_x();
    let batch = k.ctaid_y();
    let batch = if pattern == Pattern::Split {
        let split = k.ctaid_z();
        k.mad_lo_u32_imm(batch, 16, split)
    } else {
        batch
    };
    let warp = k.warpid();
    let lane = k.laneid();
    let q_head = k.mad_lo_u32_imm(head, 8, warp);
    let row = k.mad_lo_u32_imm(batch, 16, q_head);
    let addr = k.global_addr_1d(lengths, batch, 4);
    let len = k.ld_global_u32(addr);
    let addr = k.global_addr_2d(q, row, 512, lane, 16);
    let packed = k.ld_global_v4_b32(addr, 0);
    let query = unpack(&mut k, packed);
    let col = k.mad_lo_u32_imm(head, 32, lane);
    let m = k.const_f32(-1e30);
    let l = k.const_f32(0.0);
    let o: [RegF32; 8] = std::array::from_fn(|_| k.const_f32(0.0));
    let steps = match pattern {
        Pattern::Direct | Pattern::Gqa => 1,
        Pattern::Staged | Pattern::Split => 4,
    };
    let tile = (pattern != Pattern::Direct).then(|| {
        let region = k.declare_shared("tiles", SmemAlign::B4, "u32", 4, 256 * steps);
        let base = k.smem_base(&region);
        let writer = if steps == 4 {
            let slot = k.mad_lo_u32_imm(warp, 128, lane);
            k.mad_lo_u32_imm(slot, 4, base)
        } else {
            k.mad_lo_u32_imm(lane, 4, base)
        };
        let reader = if steps == 4 {
            k.mad_lo_u32_imm(lane, 4, base)
        } else {
            writer
        };
        let rank = (steps == 4).then(|| k.and_b32_imm(warp, 3));
        let producer = if steps == 4 {
            k.setp_lt_u32_imm(warp, 4)
        } else {
            k.setp_eq_u32_imm(warp, 0)
        };
        let last = rank.map(|rank| (rank, k.sub_s32_imm(len, 1)));
        (writer, reader, producer, last)
    });
    let start = k.const_u32(0);
    k.while_lt_u32_step(start, len, steps, |k, iv| {
        let page = k.shr_u32_imm(iv, 2);
        let pages = if pattern == Pattern::Split { 33 } else { 513 };
        let idx = k.mad_lo_u32_imm(batch, pages, page);
        let addr = k.global_addr_1d(table, idx, 4);
        let phys = k.ld_global_u32(addr);
        let pos = if let Some((_, _, _, Some((rank, last)))) = tile {
            let wanted = k.add_u32(iv, rank);
            k.min_u32(wanted, last)
        } else {
            iv
        };
        let offset = k.and_b32_imm(pos, 3);
        let kv_row = k.mad_lo_u32_imm(phys, 4, offset);
        let addr = |k: &mut KernelBuilder, src| k.global_addr_2d(src, kv_row, 1024, col, 16);
        let update = |k: &mut KernelBuilder, keys: Vec<RegF32>, values: Vec<RegF32>| {
            let mut dot = k.const_f32(0.0);
            for (&q, key) in query.iter().zip(keys) {
                dot = k.fma_f32(q, key, dot);
            }
            let dot = k.warp_reduce_sum_f32(dot);
            let s = k.mul_f32_imm(dot, std::f32::consts::LOG2_E / 16.0);
            let next = k.max_f32(m, s);
            let diff = k.sub_f32(m, next);
            let alpha = k.ex2_approx_f32(diff);
            let diff = k.sub_f32(s, next);
            let p = k.ex2_approx_f32(diff);
            k.fma_f32_into(l, l, alpha, p);
            for (acc, v) in o.into_iter().zip(values) {
                let pv = k.mul_f32(p, v);
                k.fma_f32_into(acc, acc, alpha, pv);
            }
            k.assign_f32(m, next);
        };
        if let Some((writer, reader, producer, _)) = tile {
            let stage = |k: &mut KernelBuilder, src, base| {
                let ptr = addr(k, src);
                for (i, word) in k.ld_global_v4_b32(ptr, 0).into_iter().enumerate() {
                    let dst = k.add_u32_imm(writer, base + 128 * i as u32);
                    k.st_shared_u32(dst, word);
                }
            };
            if steps == 4 {
                k.if_else(producer, |k| stage(k, key, 0), |k| stage(k, val, 0));
            } else {
                k.if_then(producer, |k| {
                    stage(k, key, 0);
                    stage(k, val, 512);
                });
            }
            k.bar_sync();
            for rank in 0..steps {
                let consume = |k: &mut KernelBuilder| {
                    let keys = read_tile(k, reader, 512 * rank);
                    let values = read_tile(k, reader, 512 * (steps + rank));
                    if steps == 1 {
                        k.bar_sync();
                    }
                    update(k, keys, values);
                };
                if steps == 4 {
                    let pos = k.add_u32_imm(iv, rank);
                    let active = k.setp_lt_u32(pos, len);
                    k.if_then(active, consume);
                } else {
                    consume(k);
                }
            }
            if steps == 4 {
                k.bar_sync();
            }
        } else {
            let ka = addr(k, key);
            let va = addr(k, val);
            let kw = k.ld_global_v4_b32(ka, 0);
            let keys = unpack(k, kw);
            let vw = k.ld_global_v4_b32(va, 0);
            let values = unpack(k, vw);
            update(k, keys, values);
        }
    });
    let addr = k.global_addr_2d(out, row, 1024, lane, 32);
    for (i, chunk) in o.as_chunks::<4>().0.iter().enumerate() {
        let result = std::array::from_fn(|j| k.div_rn_f32(chunk[j], l));
        k.st_global_v4_f32(addr, 16 * i as i32, result);
    }
    if let Some(lse) = lse {
        let leader = k.setp_eq_u32_imm(lane, 0);
        k.if_then(leader, |k| {
            let log_l = k.lg2_approx_f32(l);
            let sum = k.add_f32(m, log_l);
            let natural = k.mul_f32_imm(sum, std::f32::consts::LN_2);
            let dst = k.global_addr_1d(lse, row, 4);
            k.st_global_f32(dst, natural);
        });
    }
    k.finish()
}

fn verify(pattern: Pattern, mutate: impl FnOnce(String) -> String) -> VerifyReport {
    let (ptx, bytes) = kernel(pattern);
    let ptx = mutate(ptx);
    let mut spec: serde_json::Value = serde_json::from_str(SPEC).unwrap();
    let mut launch = LaunchBinding::from_json_str(&format!(r#"{{"entry":"paged_decode","target_sm":"sm_120a","grid":["2","tokens","1"],"block":[256,1,1],"static_smem_bytes":{bytes}}}"#)).unwrap();
    if pattern == Pattern::Split {
        launch.grid[2] = "16".into();
        spec["dims"]["tokens"]["max"] = 32.into();
        let params = spec["params"].as_array_mut().unwrap();
        for p in params.iter_mut() {
            if p["shape"][0] == "tokens" {
                p["shape"][0] = "16*tokens".into();
            }
            if p["name"] == "selected" {
                p["shape"][1] = "33".into();
            }
            if p["name"] == "kv_lens" {
                p["value_range"]["max"] = 132.into();
            }
        }
        params.insert(params.len() - 1, serde_json::json!({
            "kind":"buffer","name":"lse","dtype":"f32","shape":["16*tokens","16","1"],"access":"out"
        }));
        spec["math"][0]["out_lse"] = "lse".into();
    }
    let spec: OpSpec = serde_json::from_value(spec).unwrap();
    verify_ptx(
        &ptx,
        &spec,
        &launch,
        &VerifyConfig::all_domains(SolverMode::Dual),
    )
}

fn assert_pass(pattern: Pattern) {
    let report = verify(pattern, std::convert::identity);
    assert_eq!(report.verdict, Verdict::Pass, "{report:#?}");
    assert_eq!(report.domains.len(), 5);
    assert!(report.domains.values().all(|&s| s == DomainStatus::Pass));
}

#[test]
fn direct() {
    assert_pass(Pattern::Direct);
}
#[test]
fn gqa() {
    assert_pass(Pattern::Gqa);
}
#[test]
fn staged() {
    assert_pass(Pattern::Staged);
}

#[test]
fn split_with_lane_zero_lse() {
    assert_pass(Pattern::Split);
}

fn mutate(pattern: Pattern, from: &str, to: &str) -> VerifyReport {
    verify(pattern, |ptx| {
        assert!(ptx.contains(from), "missing PTX mutation target: {from}");
        ptx.replacen(from, to, 1)
    })
}

fn rejected(report: VerifyReport) {
    assert_ne!(report.verdict, Verdict::Pass, "{report:#?}");
    assert!(
        matches!(
            report.domain_status(Domain::Functional),
            DomainStatus::Fail | DomainStatus::Inconclusive
        ),
        "{report:#?}"
    );
}

#[test]
fn wrong_word_or_half_order() {
    rejected(mutate(
        Pattern::Direct,
        "{%r20, %r21, %r22, %r23}",
        "{%r21, %r20, %r22, %r23}",
    ));
    rejected(mutate(Pattern::Gqa, "{%h8, %h9}", "{%h9, %h8}"));
}

#[test]
fn incomplete_warp_dot() {
    rejected(mutate(
        Pattern::Direct,
        ", 16, 31, 0xffffffff;",
        ", 8, 31, 0xffffffff;",
    ));
    rejected(mutate(
        Pattern::Gqa,
        "%f42, %f7, %f25, %f41;",
        "%f42, %f6, %f24, %f41;",
    ));
}

#[test]
fn wrong_scale() {
    rejected(mutate(Pattern::Direct, "0f3db8aa3b", "0f3db8aa3c"));
}

#[test]
fn in_bounds_wrong_kv_head() {
    for pattern in [Pattern::Direct, Pattern::Gqa] {
        let report = mutate(pattern, "%r13, %r1, 32, %r5;", "%r13, %r1, 0, %r5;");
        assert!(
            report
                .failures
                .iter()
                .any(|d| d.code == "PackedAttentionLayoutMismatch"),
            "{report:#?}"
        );
        rejected(report);
    }
}

#[test]
fn wrong_staged_word() {
    rejected(mutate(
        Pattern::Gqa,
        "ld.shared.u32 %r53, [%r52];",
        "ld.shared.u32 %r53, [%r50];",
    ));
}

#[test]
fn missing_publication_or_reuse_barrier() {
    rejected(mutate(Pattern::Gqa, "bar.sync 0;", ""));
    rejected(verify(Pattern::Gqa, |mut ptx| {
        let i = ptx.rfind("bar.sync 0;").unwrap();
        ptx.replace_range(i..i + "bar.sync 0;".len(), "");
        ptx
    }));
}

#[test]
fn last_output_lane_uses_its_own_value_and_divisor() {
    rejected(mutate(
        Pattern::Direct,
        "%f62, %f54, %f33;",
        "%f62, %f54, %f32;",
    ));
    rejected(mutate(Pattern::Gqa, "%f70, %f17, %f9;", "%f70, %f17, %f8;"));
}

#[test]
fn skipped_first_row_does_not_prove_positive_denominator() {
    let report = mutate(Pattern::Staged, "%r44, %r20, 0;", "%r44, %r20, 1;");
    assert!(
        report
            .failures
            .iter()
            .any(|failure| failure.domain == Domain::Numerics
                && failure.code == "UnguardedFloatDivision"),
        "{report:#?}"
    );
    rejected(report);
}

#[test]
fn wrong_tail_value_or_max_carry() {
    rejected(mutate(
        Pattern::Staged,
        "%f197, %f189, %f168;",
        "%f197, %f189, %f167;",
    ));
    rejected(mutate(
        Pattern::Staged,
        "mov.f32 %f8, %f95;",
        "mov.f32 %f8, %f94;",
    ));
}

#[test]
fn page_table_and_staging_rank_must_match_the_iteration() {
    rejected(mutate(Pattern::Direct, "%r15, %r14, 2;", "%r15, %r14, 3;"));
    rejected(mutate(Pattern::Staged, "%r18, %r4, 3;", "%r18, %r4, 1;"));
}

#[test]
fn missing_tail_probability_does_not_prove_positive_denominator() {
    let report = mutate(
        Pattern::Staged,
        "%f9, %f9, %f187, %f189;",
        "%f9, %f9, %f187, 0f00000000;",
    );
    assert!(
        report
            .failures
            .iter()
            .any(|d| d.domain == Domain::Numerics && d.code == "UnguardedFloatDivision"),
        "{report:#?}"
    );
    rejected(report);
}

#[test]
fn split_distributed_natural_log_lse() {
    let report = mutate(
        Pattern::Split,
        "add.f32 %f207, %f8, %f206;\n    mul.f32 %f208, %f207, 0f3f317218;",
        "mul.f32 %f207, %f206, 0f3f317218;\n    fma.rn.f32 %f208, %f8, 0f3f317218, %f207;",
    );
    assert_eq!(report.verdict, Verdict::Pass, "{report:#?}");
}

#[test]
fn split_lse_requires_exact_log_base_and_live_accumulators() {
    rejected(mutate(Pattern::Split, "0f3f317218", "0f3f317219"));
    rejected(mutate(
        Pattern::Split,
        "add.f32 %f207, %f8, %f206;",
        "add.f32 %f207, %f185, %f206;",
    ));
    rejected(mutate(
        Pattern::Split,
        "lg2.approx.f32 %f206, %f9;",
        "lg2.approx.f32 %f206, %f10;",
    ));
}

#[test]
fn split_length_and_lse_must_use_the_flattened_batch() {
    // Both substitutions are in-bounds but discard the split coordinate.
    for (from, to) in [
        ("%rd7, %r4, 4;", "%rd7, %r2, 4;"),
        ("%rd23, %r9, 4;", "%rd23, %r8, 4;"),
    ] {
        let report = mutate(Pattern::Split, from, to);
        assert!(
            report
                .failures
                .iter()
                .any(|d| d.code == "PackedAttentionLayoutMismatch"),
            "{report:#?}"
        );
        rejected(report);
    }
}

#[test]
fn split_lse_requires_lane_zero_store() {
    rejected(mutate(
        Pattern::Split,
        "setp.eq.u32 %p6, %r7, 0;",
        "setp.eq.u32 %p6, %r7, 1;",
    ));
    rejected(mutate(Pattern::Split, "st.global.f32 [%rd24], %f208;", ""));
}

fn verify_symbolic_staged(clamp_tail: u32) -> VerifyReport {
    let spec: OpSpec = serde_json::from_str(
        r#"{
            "op_name":"paged_decode_sym",
            "dims":{
                "tokens":{"min":1,"max":32768},
                "kv_pages_m1":{"min":0,"max":262143}
            },
            "params":[
                {"kind":"buffer","name":"q","dtype":"bf16","shape":["tokens","16","1","256"],"access":"in","value_range":{"min":-65536,"max":65536}},
                {"kind":"buffer","name":"k","dtype":"bf16","shape":["165 * kv_pages_m1 + 8","4","2","256"],"access":"in","value_range":{"min":-65536,"max":65536}},
                {"kind":"buffer","name":"v","dtype":"bf16","shape":["165 * kv_pages_m1 + 8","4","2","256"],"access":"in","value_range":{"min":-65536,"max":65536}},
                {"kind":"buffer","name":"selected","dtype":"u32","shape":["tokens","513"],"access":"in","value_range":{"min":0,"max":43253602}},
                {"kind":"buffer","name":"kv_lens","dtype":"u32","shape":["tokens"],"access":"in","value_range":{"min":1,"max":2051}},
                {"kind":"buffer","name":"out","dtype":"f32","shape":["tokens","16","1","256"],"access":"out"},
                {"kind":"scalar","name":"tokens","dtype":"u32","binds_dim":"tokens","positive":true},
                {"kind":"scalar","name":"kv_pages_m1","dtype":"u32","binds_dim":"kv_pages_m1"}
            ],
            "numerics":{"min_acc_dtype":"f32","mode":"exact_algebraic","require_finite":true},
            "math":[{"op":"attention","out":"out","q":"q","k":"k","v":"v","scale":0.0625,"causal":false,"page_table":"selected","kv_lens":"kv_lens"}]
        }"#,
    )
    .unwrap();
    let mut k = KernelBuilder::new("paged_decode_sym");
    let q = k.param_ptr("q");
    let key = k.param_ptr("k");
    let val = k.param_ptr("v");
    let table = k.param_ptr("selected");
    let lengths = k.param_ptr("kv_lens");
    let out = k.param_ptr("out");
    k.param_u32("tokens");
    let kv_pages_m1 = k.param_u32("kv_pages_m1");
    let tail = k.const_u32(clamp_tail);
    let max_group = k.mad_lo_u32_imm(kv_pages_m1, 165, tail);
    let head = k.ctaid_x();
    let batch = k.ctaid_y();
    let warp = k.warpid();
    let lane = k.laneid();
    let q_head = k.mad_lo_u32_imm(head, 8, warp);
    let row = k.mad_lo_u32_imm(batch, 16, q_head);
    let addr = k.global_addr_1d(lengths, batch, 4);
    let len = k.ld_global_u32(addr);
    let addr = k.global_addr_2d(q, row, 512, lane, 16);
    let packed = k.ld_global_v4_b32(addr, 0);
    let query = unpack(&mut k, packed);
    let col = k.mad_lo_u32_imm(head, 32, lane);
    let m = k.const_f32(-1e30);
    let l = k.const_f32(0.0);
    let o: [RegF32; 8] = std::array::from_fn(|_| k.const_f32(0.0));
    let region = k.declare_shared("tiles", SmemAlign::B4, "u32", 4, 256 * 4);
    let base = k.smem_base(&region);
    let slot = k.mad_lo_u32_imm(warp, 128, lane);
    let writer = k.mad_lo_u32_imm(slot, 4, base);
    let reader = k.mad_lo_u32_imm(lane, 4, base);
    let rank = k.and_b32_imm(warp, 3);
    let producer = k.setp_lt_u32_imm(warp, 4);
    let last = k.sub_s32_imm(len, 1);
    let start = k.const_u32(0);
    k.while_lt_u32_step(start, len, 4, |k, iv| {
        let page = k.shr_u32_imm(iv, 2);
        let idx = k.mad_lo_u32_imm(batch, 513, page);
        let addr = k.global_addr_1d(table, idx, 4);
        let phys_raw = k.ld_global_u32(addr);
        let phys = k.min_u32(phys_raw, max_group);
        let wanted = k.add_u32(iv, rank);
        let pos = k.min_u32(wanted, last);
        let offset = k.and_b32_imm(pos, 3);
        let kv_row = k.mad_lo_u32_imm(phys, 4, offset);
        let stage = |k: &mut KernelBuilder, src, smem_off| {
            let ptr = k.global_addr_2d(src, kv_row, 1024, col, 16);
            for (i, word) in k.ld_global_v4_b32(ptr, 0).into_iter().enumerate() {
                let dst = k.add_u32_imm(writer, smem_off + 128 * i as u32);
                k.st_shared_u32(dst, word);
            }
        };
        k.if_else(producer, |k| stage(k, key, 0), |k| stage(k, val, 0));
        k.bar_sync();
        for r in 0..4 {
            let pos = k.add_u32_imm(iv, r);
            let active = k.setp_lt_u32(pos, len);
            k.if_then(active, |k| {
                let keys = read_tile(k, reader, 512 * r);
                let values = read_tile(k, reader, 512 * (4 + r));
                let mut dot = k.const_f32(0.0);
                for (&q, key) in query.iter().zip(keys) {
                    dot = k.fma_f32(q, key, dot);
                }
                let dot = k.warp_reduce_sum_f32(dot);
                let s = k.mul_f32_imm(dot, std::f32::consts::LOG2_E / 16.0);
                let next = k.max_f32(m, s);
                let diff = k.sub_f32(m, next);
                let alpha = k.ex2_approx_f32(diff);
                let diff = k.sub_f32(s, next);
                let p = k.ex2_approx_f32(diff);
                k.fma_f32_into(l, l, alpha, p);
                for (acc, v) in o.into_iter().zip(values) {
                    let pv = k.mul_f32(p, v);
                    k.fma_f32_into(acc, acc, alpha, pv);
                }
                k.assign_f32(m, next);
            });
        }
        k.bar_sync();
    });
    let addr = k.global_addr_2d(out, row, 1024, lane, 32);
    for (i, chunk) in o.as_chunks::<4>().0.iter().enumerate() {
        let result = std::array::from_fn(|j| k.div_rn_f32(chunk[j], l));
        k.st_global_v4_f32(addr, 16 * i as i32, result);
    }
    let (ptx, smem_bytes) = k.finish();
    let launch = LaunchBinding::from_json_str(&format!(
        r#"{{"entry":"paged_decode_sym","target_sm":"sm_120a","grid":["2","tokens","1"],"block":[256,1,1],"static_smem_bytes":{smem_bytes}}}"#
    ))
    .unwrap();
    verify_ptx(
        &ptx,
        &spec,
        &launch,
        &VerifyConfig::all_domains(SolverMode::Dual),
    )
}

#[test]
fn symbolic_kv_capacity_with_min_clamp_passes_dual_smt() {
    let report = verify_symbolic_staged(7);
    assert_eq!(report.verdict, Verdict::Pass, "{report:#?}");
    assert_eq!(report.domains.len(), 5);
    assert!(
        report.domains.values().all(|&s| s == DomainStatus::Pass),
        "{report:#?}"
    );
}

#[test]
fn symbolic_kv_capacity_off_by_one_clamp_rejected() {
    let report = verify_symbolic_staged(6);
    assert!(
        report
            .failures
            .iter()
            .any(|d| d.code == "PackedAttentionLayoutMismatch"),
        "{report:#?}"
    );
    rejected(report);
}
