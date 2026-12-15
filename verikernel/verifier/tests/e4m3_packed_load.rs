#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

use verikernel::smt::SolverMode;
use verikernel::spec::{LaunchBinding, OpSpec};
use verikernel::verify::{Domain, DomainStatus, Verdict, VerifyConfig, VerifyReport, verify_ptx};
use verikernel_dsl::KernelBuilder;

fn verify(ptx: &str, spec: &str, launch: &str) -> VerifyReport {
    verify_ptx(
        ptx,
        &OpSpec::from_json_str(spec).expect("valid spec"),
        &LaunchBinding::from_json_str(launch).expect("valid launch"),
        &VerifyConfig::all_domains(SolverMode::Dual),
    )
}

fn assert_pass(report: VerifyReport) {
    assert_eq!(report.verdict, Verdict::Pass, "{report:#?}");
    assert_eq!(report.domains.len(), 5);
    assert!(report.domains.values().all(|&s| s == DomainStatus::Pass));
}

fn assert_rejected(report: VerifyReport, domain: Domain) {
    assert_ne!(report.verdict, Verdict::Pass, "{report:#?}");
    assert!(
        matches!(
            report.domain_status(domain),
            DomainStatus::Fail | DomainStatus::Inconclusive
        ),
        "{report:#?}"
    );
}

const GATHER: &str = r#"{
    "op_name":"scaled_gather",
    "dims":{"tokens":{"min":1,"max":4096}},
    "params":[
        {"kind":"buffer","name":"table","dtype":"e4m3","shape":["160003584","128"],"access":"in"},
        {"kind":"buffer","name":"indices","dtype":"u32","shape":["tokens","16"],"access":"in","value_range":{"min":0,"max":160003583}},
        {"kind":"buffer","name":"scale","dtype":"bf16","shape":["1"],"access":"in","value_range":{"min":0,"max":2}},
        {"kind":"buffer","name":"out","dtype":"bf16","shape":["tokens","16","128"],"access":"out"},
        {"kind":"scalar","name":"n","dtype":"u32","binds_dim":"tokens","positive":true}
    ],
    "numerics":{"mode":"exact_algebraic","min_acc_dtype":"f32","require_finite":true},
    "math":[
        {"op":"gather","out":"rows","table":"table","indices":"indices","axis":0},
        {"op":"pointwise","out":"scaled","func":"mul","inputs":["rows","scale"]},
        {"op":"pointwise","out":"out","func":"cast_bf16","inputs":["scaled"]}
    ]
}"#;

const GATHER_LAUNCH: &str = r#"{
    "entry":"scaled_gather","target_sm":"sm_120a","grid":["tokens","16","1"],"block":[64,1,1]
}"#;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Gather {
    Pair,
    RoundTrip,
    Word,
}

fn gather(load: Gather, swap: bool) -> String {
    let mut k = KernelBuilder::new("scaled_gather");
    let table = k.param_ptr("table");
    let indices = k.param_ptr("indices");
    let scale = k.param_ptr("scale");
    let out = k.param_ptr("out");
    k.param_u32("n");
    let t = k.ctaid_x();
    let h = k.ctaid_y();
    let tid = k.tid_x();
    let index = k.global_addr_2d(indices, t, 64, h, 4);
    let row = k.ld_global_u32(index);
    let scale = k.ld_global_bf16_as_f32(scale);
    let width = if load == Gather::Word { 4 } else { 2 };
    let src = k.global_addr_2d(table, row, 128, tid, width);
    let dst = k.global_addr_2d(out, t, 4096, h, 256);
    let dst = k.global_addr_1d(dst, tid, width * 2);
    let store = |k: &mut KernelBuilder, addr, lo, hi| {
        let lo = k.mul_f32(lo, scale);
        let hi = k.mul_f32(hi, scale);
        let packed = if swap {
            k.cvt_rn_bf16x2_f32(lo, hi)
        } else {
            k.cvt_rn_bf16x2_f32(hi, lo)
        };
        k.st_global_b32(addr, packed);
    };
    if load == Gather::Word {
        let raw = k.ld_global_u32(src);
        let [a, b, c, d] = k.unpack_e4m3x4_to_f32(raw);
        store(&mut k, dst, a, b);
        let next = k.add_u64_imm(dst, 4);
        store(&mut k, next, c, d);
    } else {
        let (a, b) = k.ld_global_e4m3x2_as_f32(src);
        let (a, b) = if load == Gather::RoundTrip {
            k.round_e4m3x2_f32(b, a)
        } else {
            (a, b)
        };
        store(&mut k, dst, a, b);
    }
    k.finish().0
}

#[test]
fn indexed_pair_gather_scales_and_rounds_both_lanes() {
    assert_pass(verify(&gather(Gather::Pair, false), GATHER, GATHER_LAUNCH));
}

#[test]
fn rounded_pair_requires_matching_format_before_widening() {
    let ptx = gather(Gather::RoundTrip, false);
    assert_pass(verify(&ptx, GATHER, GATHER_LAUNCH));
    let mismatched = ptx.replace("satfinite.e4m3x2.f32", "satfinite.e5m2x2.f32");
    assert_rejected(
        verify(&mismatched, GATHER, GATHER_LAUNCH),
        Domain::Functional,
    );
}

#[test]
fn indexed_word_gather_decodes_both_pairs_in_byte_order() {
    let launch = GATHER_LAUNCH.replace("[64,", "[32,");
    let mut ptx = gather(Gather::Word, false);
    assert_pass(verify(&ptx, GATHER, &launch));
    let word = ptx.rfind("ld.global.u32").unwrap();
    ptx.replace_range(word..word + "ld.global.u32".len(), "ld.global.b32");
    assert_pass(verify(&ptx, GATHER, &launch));
}

#[test]
fn reversed_pair_and_wrong_input_or_conversion_format_are_rejected() {
    assert_rejected(
        verify(&gather(Gather::Pair, true), GATHER, GATHER_LAUNCH),
        Domain::Functional,
    );
    let ptx = gather(Gather::Pair, false);
    for dtype in ["e5m2", "bf16", "f16"] {
        assert_rejected(
            verify(&ptx, &GATHER.replace("e4m3", dtype), GATHER_LAUNCH),
            Domain::Functional,
        );
    }
    for mutant in [
        ptx.replace("f16x2.e4m3x2", "f16x2.e5m2x2"),
        ptx.replace("cvt.f32.f16", "cvt.f32.bf16"),
    ] {
        assert_rejected(verify(&mutant, GATHER, GATHER_LAUNCH), Domain::Functional);
    }
}

const DOT: &str = r#"{
    "op_name":"expert_dot",
    "params":[
        {"kind":"buffer","name":"x","dtype":"bf16","shape":["512"],"access":"in","value_range":{"min":-2,"max":2}},
        {"kind":"buffer","name":"weights","dtype":"e4m3","shape":["4","256","512"],"access":"in"},
        {"kind":"buffer","name":"scales","dtype":"f32","shape":["4","2","4"],"access":"in","value_range":{"min":0,"max":2}},
        {"kind":"buffer","name":"expert","dtype":"u32","shape":["1"],"access":"in","value_range":{"min":0,"max":3}},
        {"kind":"buffer","name":"out","dtype":"bf16","shape":["256"],"access":"out"}
    ],
    "numerics":{"mode":"exact_algebraic","min_acc_dtype":"f32","require_finite":true},
    "math":[
        {"op":"gather","out":"w","table":"weights","indices":"expert","axis":0},
        {"op":"gather","out":"s","table":"scales","indices":"expert","axis":0},
        {"op":"reshape","out":"wb","input":"w","shape":["2","128","4","128"]},
        {"op":"reshape","out":"xb","input":"x","shape":["4","128"]},
        {"op":"reshape","out":"sb","input":"s","shape":["2","1","4"]},
        {"op":"pointwise","out":"products","func":"mul","inputs":["wb","xb"]},
        {"op":"reduce","out":"partials","kind":"sum","input":"products","axis":-1},
        {"op":"pointwise","out":"scaled","func":"mul","inputs":["partials","sb"]},
        {"op":"reduce","out":"totals","kind":"sum","input":"scaled","axis":-1},
        {"op":"reshape","out":"rows","input":"totals","shape":["256"]},
        {"op":"pointwise","out":"out","func":"cast_bf16","inputs":["rows"]}
    ]
}"#;

const DOT_LAUNCH: &str = r#"{
    "entry":"expert_dot","target_sm":"sm_120a","grid":["2","1","1"],"block":[128,1,1]
}"#;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Dot {
    Correct,
    NextScale,
    EscapedScratch,
}

fn expert_dot(variant: Dot) -> String {
    let mut k = KernelBuilder::new("expert_dot");
    let x = k.param_ptr("x");
    let weights = k.param_ptr("weights");
    let scales = k.param_ptr("scales");
    let expert = k.param_ptr("expert");
    let out = k.param_ptr("out");
    let e = k.ld_global_u32(expert);
    let group = k.ctaid_x();
    let tid = k.tid_x();
    let row = k.mad_lo_u32_imm(group, 128, tid);
    let w = k.global_addr_2d(weights, e, 256 * 512, row, 512);
    let s = k.global_addr_2d(scales, e, 2 * 4 * 4, group, 4 * 4);
    let total = k.const_f32(0.0);
    let mut result = total;
    let b = k.const_u32(0);
    let blocks = k.const_u32(4);
    k.while_lt_u32_step(b, blocks, 1, |k, b| {
        let partial = k.const_f32(0.0);
        if variant == Dot::EscapedScratch {
            result = partial;
        }
        let j = k.const_u32(0);
        let end = k.const_u32(128);
        k.while_lt_u32_step(j, end, 16, |k, j| {
            let wp = k.global_addr_2d(w, b, 128, j, 1);
            let xp = k.global_addr_2d(x, b, 256, j, 2);
            let words = k.ld_global_v4_b32(wp, 0);
            let x_lo = k.ld_global_v4_b32(xp, 0);
            let x_hi = k.ld_global_v4_b32(xp, 16);
            let mut activations = x_lo.into_iter().chain(x_hi);
            for word in words {
                let weights = k.unpack_e4m3x4_to_f32(word);
                for &[lo, hi] in weights.as_chunks::<2>().0 {
                    let (a, b) = k.unpack_bf16x2_to_f32(activations.next().unwrap());
                    k.fma_f32_into(partial, a, lo, partial);
                    k.fma_f32_into(partial, b, hi, partial);
                }
            }
        });
        let block = if variant == Dot::NextScale {
            k.add_u32_imm(b, 1)
        } else {
            b
        };
        let sp = k.global_addr_1d(s, block, 4);
        let scale = k.ld_global_f32(sp);
        k.fma_f32_into(total, partial, scale, total);
    });
    let dst = k.global_addr_1d(out, row, 2);
    k.st_global_f32_as_bf16(dst, result);
    k.finish().0
}

#[test]
fn vector_expert_dot_applies_each_scale_after_128_products() {
    assert_pass(verify(&expert_dot(Dot::Correct), DOT, DOT_LAUNCH));
    let report = verify(&expert_dot(Dot::NextScale), DOT, DOT_LAUNCH);
    assert_eq!(
        report.domain_status(Domain::Memory),
        DomainStatus::Fail,
        "{report:#?}"
    );
    assert_rejected(report, Domain::Functional);
}

#[test]
fn loop_scratch_is_not_the_reduction_result() {
    let report = verify(&expert_dot(Dot::EscapedScratch), DOT, DOT_LAUNCH);
    assert!(
        report
            .failures
            .iter()
            .any(|f| f.code == "OpaqueFunctionalExpr" && f.message.contains("uninitialized reg")),
        "{report:#?}"
    );
    assert_rejected(report, Domain::Functional);
}

// Only lane zero is observed. The verifier must still check the *entire* load,
// even when the extra byte would land in a physically allocated following row.
fn first_byte(width: u32, columns: u32, offset: u32) -> VerifyReport {
    let mut k = KernelBuilder::new("first_byte");
    let table = k.param_ptr("table");
    let out = k.param_ptr("out");
    let t = k.tid_x();
    let other = k.setp_ne_u32_imm(t, 0);
    k.return_if(other);
    let src = k.add_u64_imm(table, u64::from(offset));
    let lane = match width {
        2 => k.ld_global_e4m3x2_as_f32(src).0,
        4 => {
            let word = k.ld_global_u32(src);
            k.unpack_e4m3x4_to_f32(word)[0]
        }
        16 => {
            let words = k.ld_global_v4_b32(src, 0);
            k.unpack_e4m3x4_to_f32(words[0])[0]
        }
        _ => unreachable!(),
    };
    k.st_global_f32_as_bf16(out, lane);
    let spec = serde_json::json!({
        "op_name":"first_byte",
        "params":[
            {"kind":"buffer","name":"table","dtype":"e4m3","shape":["2",columns.to_string()],"access":"in"},
            {"kind":"buffer","name":"out","dtype":"bf16","shape":["1","1"],"access":"out"}
        ],
        "numerics":{"mode":"exact_algebraic","min_acc_dtype":"f32","require_finite":true},
        "math":[
            {"op":"slice","out":"row","input":"table","axis":0,"start":"0","end":"1"},
            {"op":"slice","out":"first","input":"row","axis":1,"start":offset.to_string(),"end":(offset + 1).to_string()},
            {"op":"pointwise","out":"out","func":"cast_bf16","inputs":["first"]}
        ]
    });
    verify(
        &k.finish().0,
        &spec.to_string(),
        r#"{"entry":"first_byte","target_sm":"sm_120a","grid":["1","1","1"],"block":[32,1,1]}"#,
    )
}

#[test]
fn unobserved_lanes_still_require_alignment_and_full_row_bounds() {
    for width in [2, 4, 16] {
        assert_pass(first_byte(width, width, 0));
        let past_row = first_byte(width, width - 1, 0);
        assert_eq!(
            past_row.domain_status(Domain::Memory),
            DomainStatus::Fail,
            "{past_row:#?}"
        );
        assert_rejected(past_row, Domain::Functional);
        let unaligned = first_byte(width, width * 2, 1);
        assert_eq!(
            unaligned.domain_status(Domain::Memory),
            DomainStatus::Pass,
            "{unaligned:#?}"
        );
        assert_rejected(unaligned, Domain::Functional);
    }
}
