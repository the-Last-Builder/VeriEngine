#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

use verikernel::smt::SolverMode;
use verikernel::spec::{LaunchBinding, OpSpec};
use verikernel::verify::{Domain, DomainStatus, Verdict, VerifyConfig, VerifyReport, verify_ptx};
use verikernel_dsl::{KernelBuilder, MmaAcc, MmaLaneCoords, RegF32, SmemAlign};

const SPEC: &str = r#"{
    "op_name":"paged_mma", "dims":{"tokens":{"min":1,"max":32768},"kv_pages_m1":{"min":0,"max":262143}},
    "params":[
        {"kind":"buffer","name":"q","dtype":"bf16","shape":["tokens","16","1","256"],"access":"in","value_range":{"min":-65536,"max":65536}},
        {"kind":"buffer","name":"k","dtype":"bf16","shape":["165 * kv_pages_m1 + 8","4","2","256"],"access":"in","value_range":{"min":-65536,"max":65536}},
        {"kind":"buffer","name":"v","dtype":"bf16","shape":["165 * kv_pages_m1 + 8","4","2","256"],"access":"in","value_range":{"min":-65536,"max":65536}},
        {"kind":"buffer","name":"pages","dtype":"u32","shape":["tokens","513"],"access":"in","value_range":{"min":0,"max":43253602}},
        {"kind":"buffer","name":"lengths","dtype":"u32","shape":["tokens"],"access":"in","value_range":{"min":1,"max":2051}},
        {"kind":"buffer","name":"out","dtype":"f32","shape":["tokens","16","1","256"],"access":"out"},
        {"kind":"scalar","name":"tokens","dtype":"u32","binds_dim":"tokens","positive":true},
        {"kind":"scalar","name":"kv_pages_m1","dtype":"u32","binds_dim":"kv_pages_m1"}
    ],
    "numerics":{"min_acc_dtype":"f32","mode":"exact_algebraic","require_finite":true},
    "math":[{"op":"attention","out":"out","q":"q","k":"k","v":"v","scale":0.0625,"causal":false,"page_table":"pages","kv_lens":"lengths"}]
}"#;

fn reduce(k: &mut KernelBuilder, scores: [RegF32; 4], max: bool) -> RegF32 {
    let op = if max {
        KernelBuilder::max_f32
    } else {
        KernelBuilder::add_f32
    };
    let lo = op(k, scores[0], scores[1]);
    let hi = op(k, scores[2], scores[3]);
    let mut acc = op(k, lo, hi);
    for mask in [2, 1] {
        let peer = k.shfl_bfly_f32(acc, mask);
        acc = op(k, acc, peer);
    }
    acc
}

#[derive(Clone, Copy)]
enum Mask {
    Inactive(f32),
    Active,
}

fn kernel(mask: Mask, with_lse: bool, dynamic: bool) -> (String, u32) {
    let mut k = KernelBuilder::new("paged_mma");
    let q = k.param_ptr("q");
    let key = k.param_ptr("k");
    let val = k.param_ptr("v");
    let table = k.param_ptr("pages");
    let lengths = k.param_ptr("lengths");
    let out = k.param_ptr("out");
    let lse = with_lse.then(|| k.param_ptr("lse"));
    k.param_u32("tokens");
    let max_page = dynamic.then(|| {
        let pages = k.param_u32("kv_pages_m1");
        let tail = k.const_u32(7);
        k.mad_lo_u32_imm(pages, 165, tail)
    });
    let smem = k.declare_shared("kv", SmemAlign::B16, "b8", 1, 32 * 528);
    let base = k.smem_base(&smem);
    let head = k.ctaid_x();
    let batch = k.ctaid_y();
    let lane = k.laneid();
    let warp = k.warpid();
    let MmaLaneCoords { gid, tid4 } = MmaLaneCoords::from_lane(&mut k, lane);
    let col = k.mul_lo_u32_imm(tid4, 2);
    let qh = k.mad_lo_u32_imm(head, 8, gid);
    let row = k.mad_lo_u32_imm(batch, 16, qh);
    let addr = k.global_addr_1d(lengths, batch, 4);
    let len = k.ld_global_u32(addr);
    let last = k.sub_s32_imm(len, 1);
    let q_base = k.global_addr_2d(q, row, 512, col, 2);
    let query: Vec<_> = (0..32)
        .map(|i| {
            let addr = k.add_u64_imm(q_base, i * 16);
            k.ld_global_u32(addr)
        })
        .collect();
    let channel = k.mad_lo_u32_imm(head, 32, lane);
    let writer = k.mad_lo_u32_imm(warp, 528, base);
    let writer = k.mad_lo_u32_imm(lane, 16, writer);
    let krow = k.and_b32_imm(lane, 7);
    let khalf = k.and_b32_imm(lane, 8);
    let kr = k.mad_lo_u32_imm(krow, 528, base);
    let kr = k.mad_lo_u32_imm(khalf, 2, kr);
    let vrow = k.and_b32_imm(lane, 15);
    let vr = k.mad_lo_u32_imm(vrow, 528, base);
    let vr = k.mad_lo_u32_imm(warp, 128, vr);
    let m = k.const_f32(-1e30);
    let l = k.const_f32(0.0);
    let mut o: [MmaAcc; 8] = std::array::from_fn(|_| MmaAcc::zero(&mut k));
    let size = k.const_u32(16);
    let sentinel = match mask {
        Mask::Inactive(_) => None,
        Mask::Active => Some(k.const_f32(-1e30)),
    };
    let iv = k.const_u32(0);
    k.while_lt_u32_step(iv, len, 16, |k, iv| {
        for p in 0..4 {
            let pos = k.add_u32(iv, warp);
            let pos = k.add_u32_imm(pos, p * 4);
            let pos = k.min_u32(pos, last);
            let page = k.shr_u32_imm(pos, 2);
            let idx = k.mad_lo_u32_imm(batch, 513, page);
            let addr = k.global_addr_1d(table, idx, 4);
            let phys = k.ld_global_u32(addr);
            let phys = max_page.map_or(phys, |n| k.min_u32(phys, n));
            let off = k.and_b32_imm(pos, 3);
            let r = k.mad_lo_u32_imm(phys, 4, off);
            for (buf, start) in [(key, 0), (val, 16)] {
                let addr = k.global_addr_2d(buf, r, 1024, channel, 16);
                let dst = k.add_u32_imm(writer, (start + p * 4) * 528);
                k.cp_async_16b_zfill(dst, addr, size);
            }
        }
        k.cp_async_commit_group();
        k.cp_async_wait_group(0);
        k.bar_sync();
        let mut scores = [MmaAcc::zero(k), MmaAcc::zero(k)];
        for (s, pair) in query.as_chunks::<2>().0.iter().enumerate() {
            for (half, acc) in scores.iter_mut().enumerate() {
                let addr = k.add_u32_imm(kr, (32 * s + 8 * half * 528) as u32);
                let b = k.ldmatrix_x2_b16(addr);
                acc.mma_bf16(k, [pair[0], pair[0], pair[1], pair[1]], b);
            }
        }
        let rank = k.add_u32(iv, col);
        let scores = std::array::from_fn(|i| {
            let rank = k.add_u32_imm(rank, [0, 1, 8, 9][i]);
            let score = k.mul_f32_imm(scores[i / 2].regs()[i % 2], std::f32::consts::LOG2_E / 16.0);
            match mask {
                Mask::Active => {
                    let active = k.setp_lt_u32(rank, len);
                    k.selp_f32(score, sentinel.unwrap(), active)
                }
                Mask::Inactive(value) => {
                    let inactive = k.setp_ge_u32(rank, len);
                    k.selp_f32_imm(value, score, inactive)
                }
            }
        });
        let tile = reduce(k, scores, true);
        let next = k.max_f32(m, tile);
        let diff = k.sub_f32(m, next);
        let alpha = k.ex2_approx_f32(diff);
        let prob = scores.map(|s| {
            let d = k.sub_f32(s, next);
            k.ex2_approx_f32(d)
        });
        let sum = reduce(k, prob, false);
        k.fma_f32_into(l, l, alpha, sum);
        let lo = k.cvt_rn_bf16x2_f32(prob[1], prob[0]);
        let hi = k.cvt_rn_bf16x2_f32(prob[3], prob[2]);
        for (i, acc) in o.iter_mut().enumerate() {
            let addr = k.add_u32_imm(vr, 16 * 528 + i as u32 * 16);
            let b = k.ldmatrix_x2_trans_b16(addr);
            acc.scale_in_place_f32(k, alpha, alpha);
            acc.mma_bf16(k, [lo, lo, hi, hi], b);
        }
        k.assign_f32(m, next);
        k.bar_sync();
    });
    let d = k.mad_lo_u32_imm(warp, 64, col);
    let addr = k.global_addr_2d(out, row, 1024, d, 4);
    for (i, acc) in o.iter().enumerate() {
        for (j, &r) in acc.regs()[..2].iter().enumerate() {
            let y = k.div_rn_f32(r, l);
            let dst = k.add_u64_imm(addr, (i * 32 + j * 4) as u64);
            k.st_global_f32(dst, y);
        }
    }
    if let Some(lse) = lse {
        let writer = k.mad_lo_u32_imm(warp, 4, tid4);
        let leader = k.setp_eq_u32_imm(writer, 0);
        k.if_then(leader, |k| {
            let log = k.lg2_approx_f32(l);
            let sum = k.add_f32(m, log);
            let natural = k.mul_f32_imm(sum, std::f32::consts::LN_2);
            let dst = k.global_addr_1d(lse, row, 4);
            k.st_global_f32(dst, natural);
        });
    }
    k.finish()
}

fn verify(
    mask: Mask,
    with_lse: bool,
    dynamic: bool,
    mutate: impl FnOnce(String) -> String,
) -> VerifyReport {
    let (ptx, bytes) = kernel(mask, with_lse, dynamic);
    let mut spec: serde_json::Value = serde_json::from_str(SPEC).unwrap();
    let params = spec["params"].as_array_mut().unwrap();
    if !dynamic {
        params.pop();
        for p in &mut params[1..3] {
            p["shape"][0] = "43253603".into();
        }
    }
    if with_lse {
        params.insert(6, serde_json::json!({"kind":"buffer","name":"lse","dtype":"f32","shape":["tokens","16","1"],"access":"out"}));
        spec["math"][0]["out_lse"] = "lse".into();
    }
    if !dynamic {
        spec["dims"].as_object_mut().unwrap().remove("kv_pages_m1");
    }
    let spec: OpSpec = serde_json::from_value(spec).unwrap();
    let launch = LaunchBinding::from_json_str(&format!(r#"{{"entry":"paged_mma","target_sm":"sm_120a","grid":["2","tokens","1"],"block":[128,1,1],"static_smem_bytes":{bytes}}}"#)).unwrap();
    let ptx = mutate(ptx);
    verify_ptx(
        &ptx,
        &spec,
        &launch,
        &VerifyConfig::all_domains(SolverMode::Dual),
    )
}

fn pass(report: VerifyReport) {
    assert_eq!(report.verdict, Verdict::Pass, "{report:#?}");
    assert_eq!(report.domains.len(), 5);
    assert!(report.domains.values().all(|s| *s == DomainStatus::Pass));
}

#[test]
fn symbolic_paged_gqa() {
    pass(verify(
        Mask::Inactive(-1e30),
        false,
        true,
        std::convert::identity,
    ));
}

#[test]
fn static_paged_gqa_with_lse() {
    pass(verify(
        Mask::Inactive(f32::NEG_INFINITY),
        true,
        false,
        std::convert::identity,
    ));
}

#[test]
fn symbolic_active_predicate_and_register_mask() {
    pass(verify(Mask::Active, false, true, std::convert::identity));
}

fn refute(mutate: impl FnOnce(String) -> String, expected: &str) {
    let report = verify(Mask::Inactive(-1e30), false, true, |ptx| {
        let bad = mutate(ptx.clone());
        assert_ne!(bad, ptx);
        bad
    });
    assert_eq!(report.verdict, Verdict::Fail, "{report:#?}");
    assert_eq!(
        report.domain_status(Domain::Functional),
        DomainStatus::Fail,
        "{report:#?}"
    );
    assert!(
        report
            .failures
            .iter()
            .any(|f| f.domain == Domain::Functional && f.code == expected),
        "{report:#?}"
    );
}

fn reject(from: &str, to: &str, expected: &str) {
    refute(|ptx| ptx.replacen(from, to, 1), expected);
}

#[test]
fn missing_page_table_load() {
    refute(
        |mut ptx| {
            for (r, ptr) in [(66, 44), (77, 52), (88, 60), (99, 68)] {
                ptx = ptx.replace(
                    &format!("ld.global.u32 %r{r}, [%rd{ptr}];"),
                    &format!("mov.u32 %r{r}, 0;"),
                );
            }
            ptx
        },
        "PagedMmaScheduleMismatch",
    );
}

#[test]
fn missing_length_load() {
    reject(
        "ld.global.u32 %r15, [%rd7];",
        "mov.u32 %r15, 2051;",
        "PagedMmaScheduleMismatch",
    );
}

#[test]
fn loop_bound_must_be_loaded_length() {
    reject(
        "%p0, %r60, %r15;",
        "%p0, %r60, %r16;",
        "PagedMmaScheduleMismatch",
    );
}

#[test]
fn missing_tail_mask_on_last_score() {
    reject(
        "selp.f32 %f49, 0ff149f2ca, %f48, %p4;",
        "mov.f32 %f49, %f48;",
        "PagedMmaScheduleMismatch",
    );
}

#[test]
fn active_column_off_by_one() {
    reject(
        "%r205, %r201, 9;",
        "%r205, %r201, 8;",
        "PagedMmaLayoutMismatch",
    );
}

#[test]
fn too_small_page_clamp() {
    reject(
        "mov.u32 %r2, 7;",
        "mov.u32 %r2, 6;",
        "PagedMmaLayoutMismatch",
    );
}

#[test]
fn in_bounds_wrong_page_table_slot() {
    reject(
        "shr.u32 %r64, %r63, 2;",
        "shr.u32 %r64, %r63, 3;",
        "PagedMmaLayoutMismatch",
    );
}

#[test]
fn wrong_scale_on_one_score() {
    reject("0f3db8aa3b", "0f3db8aa3c", "PagedMmaScheduleMismatch");
}

#[test]
fn wrong_pv_fragment() {
    reject(
        "{%r206, %r206, %r207, %r207}",
        "{%r206, %r206, %r206, %r206}",
        "PagedMmaScheduleMismatch",
    );
}

#[test]
fn wrong_value_staging_source() {
    reject(
        "cp.async.cg.shared.global [%r71], [%rd50]",
        "cp.async.cg.shared.global [%r71], [%rd47]",
        "PagedMmaScheduleMismatch",
    );
}

#[test]
fn missing_butterfly_peer() {
    reject(
        "%f73, %f72, 1, 31",
        "%f73, %f72, 2, 31",
        "PagedMmaScheduleMismatch",
    );
}

#[test]
fn last_output_channel_must_use_its_own_accumulator() {
    reject(
        "%f90, %f31, %f1;",
        "%f90, %f30, %f1;",
        "PagedMmaScheduleMismatch",
    );
}

#[test]
fn value_fragment_must_address_its_own_warp_slice() {
    reject(
        "%r58, %r9, 128, %r57;",
        "%r58, %r9, 0, %r57;",
        "PagedMmaLayoutMismatch",
    );
}

#[test]
fn nonnegative_sentinel_cannot_mask_a_tail() {
    reject(
        "selp.f32 %f43, 0ff149f2ca",
        "selp.f32 %f43, 0f00000000",
        "PagedMmaScheduleMismatch",
    );
}

#[test]
fn wrong_lse_base() {
    let report = verify(Mask::Inactive(f32::NEG_INFINITY), true, false, |ptx| {
        ptx.replace("0f3f317218", "0f3f317219")
    });
    assert_eq!(
        report.domain_status(Domain::Functional),
        DomainStatus::Fail,
        "{report:#?}"
    );
}

#[test]
fn simulator_matches_one_key_and_partial_second_tile() {
    use std::collections::BTreeMap;
    use verikernel::hw_numerics::f32_to_bf16_rn;
    use verikernel::ptx::parse_ptx;
    use verikernel::sim::{SimConfig, simulate_grid};
    use verikernel::spec::{ConcreteInputs, eval_op_spec};

    let (ptx, bytes) = kernel(Mask::Inactive(-1e30), false, true);
    let values = |n: usize, freq: f32| -> Vec<u8> {
        (0..n)
            .flat_map(|i| f32_to_bf16_rn((i as f32 * freq).sin() * 0.5).to_le_bytes())
            .collect()
    };
    let inputs = ConcreteInputs {
        dims: BTreeMap::from([("tokens".into(), 2), ("kv_pages_m1".into(), 0)]),
        raw_buffers: BTreeMap::from([
            ("q".into(), values(2 * 16 * 256, 0.13)),
            ("k".into(), values(8 * 4 * 2 * 256, 0.14)),
            ("v".into(), values(8 * 4 * 2 * 256, 0.21)),
            (
                "pages".into(),
                (0..1026u32)
                    .flat_map(|i| ((7 + i * 5) % 8).to_le_bytes())
                    .collect(),
            ),
            (
                "lengths".into(),
                [1u32, 19].into_iter().flat_map(u32::to_le_bytes).collect(),
            ),
            ("out".into(), vec![0; 2 * 16 * 256 * 4]),
        ]),
        scalars_u64: BTreeMap::from([("tokens".into(), 2), ("kv_pages_m1".into(), 0)]),
        scalars_f64: BTreeMap::new(),
    };
    let spec: OpSpec = serde_json::from_str(SPEC).unwrap();
    let expected = eval_op_spec(&spec, &inputs).unwrap();
    let sim = simulate_grid(
        &parse_ptx(&ptx).unwrap(),
        "paged_mma",
        &SimConfig {
            grid: [2, 2, 1],
            block: [128, 1, 1],
            cluster_ctas: 1,
            smem_bytes: bytes as usize,
            buffers: inputs.raw_buffers,
            scalars: inputs.scalars_u64,
            pdl_enabled: false,
            pdl_dependent_params: Default::default(),
            max_steps_per_cta: 16384,
        },
    )
    .unwrap();
    for (i, bytes) in sim.buffers["out"].as_chunks::<4>().0.iter().enumerate() {
        let actual = f64::from(f32::from_le_bytes(*bytes));
        let reference = expected["out"][i];
        assert!(
            (actual - reference).abs() <= 0.003,
            "out[{i}]={actual}, expected {reference}"
        );
    }
}
