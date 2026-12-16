#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

use verikernel::smt::SolverMode;
use verikernel::spec::{LaunchBinding, OpSpec};
use verikernel::verify::{Domain, DomainStatus, Verdict, VerifyConfig, VerifyReport, verify_ptx};

// Only the middle word of each selected row can change. An absent value on a
// continuation leaves the whole row untouched, while a fresh row must reset it.
const SPEC: &str = r#"{
    "op_name":"update_rows", "dims":{},
    "params":[
        {"kind":"buffer","name":"ids","dtype":"u32","shape":["64"],"access":"in",
         "elem_invariant":{"kind":"unique_except","value":0},"value_range":{"min":0,"max":127}},
        {"kind":"buffer","name":"present","dtype":"u32","shape":["64"],"access":"in"},
        {"kind":"buffer","name":"position","dtype":"u32","shape":["64"],"access":"in"},
        {"kind":"buffer","name":"values","dtype":"i32","shape":["64"],"access":"in"},
        {"kind":"buffer","name":"state","dtype":"i32","shape":["128","3"],"access":"in_out","null_slot_protected":true}
    ],
    "numerics":{"mode":"exact_bitwise","min_acc_dtype":"f32","require_finite":true},
    "math":[
        {"op":"gather","out":"rows","table":"state","indices":"ids"},
        {"op":"slice","out":"first","input":"rows","axis":1,"start":"0","end":"1"},
        {"op":"slice","out":"last","input":"rows","axis":1,"start":"2","end":"3"},
        {"op":"reshape","out":"incoming","input":"values","shape":["64","1"]},
        {"op":"reshape","out":"provided","input":"present","shape":["64","1"]},
        {"op":"reshape","out":"continuation","input":"position","shape":["64","1"]},
        {"op":"pointwise","out":"zero","func":"scale","inputs":["continuation"],"const_f64":0.0},
        {"op":"concat","out":"reset","axis":1,"inputs":["first","zero","last"]},
        {"op":"concat","out":"replaced","axis":1,"inputs":["first","incoming","last"]},
        {"op":"pointwise","out":"fallback","func":"where","inputs":["continuation","rows","reset"]},
        {"op":"pointwise","out":"updates","func":"where","inputs":["provided","replaced","fallback"]},
        {"op":"scatter","out":"state","base":"state","indices":"ids","values":"updates","null_index":0}
    ]
}"#;

const PTX: &str = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry update_rows(
    .param .u64 ids, .param .u64 present, .param .u64 position,
    .param .u64 values, .param .u64 state
) {
    .reg .pred %p<6>;
    .reg .b32 %r<5>;
    .reg .b64 %rd<7>;
    ld.param.u64 %rd0, [ids];
    ld.param.u64 %rd1, [present];
    ld.param.u64 %rd2, [position];
    ld.param.u64 %rd3, [values];
    ld.param.u64 %rd4, [state];
    mov.u32 %r0, %tid.x;
    mad.wide.u32 %rd5, %r0, 4, %rd0;
    ld.global.u32 %r1, [%rd5];
    setp.eq.u32 %p0, %r1, 0;
    @%p0 bra DONE;
    mad.wide.u32 %rd6, %r1, 12, %rd4;
    mad.wide.u32 %rd5, %r0, 4, %rd1;
    ld.global.u32 %r2, [%rd5];
    mad.wide.u32 %rd5, %r0, 4, %rd2;
    ld.global.u32 %r3, [%rd5];
    setp.ne.u32 %p1, %r3, 0;
    setp.ne.u32 %p2, %r2, 0;
    mul.lo.u32 %r4, %r3, 0;
    @%p1 ld.global.s32 %r4, [%rd6+4];
    mad.wide.u32 %rd5, %r0, 4, %rd3;
    @%p2 ld.global.s32 %r4, [%rd5];
    setp.eq.u32 %p3, %r3, 0;
    or.pred %p4, %p3, %p2;
    @%p4 st.global.s32 [%rd6+4], %r4;
DONE:
    ret;
}
"#;

fn verify(ptx: &str, threads: u32) -> VerifyReport {
    verify_update(ptx, threads, SPEC)
}

fn verify_update(ptx: &str, threads: u32, spec: &str) -> VerifyReport {
    let mut launch = LaunchBinding::from_json_str(
        r#"{"entry":"update_rows","target_sm":"sm_120a","block":[32,1,1],"grid":["1","1","1"]}"#,
    )
    .unwrap();
    launch.block[0] = threads;
    verify_ptx(
        ptx,
        &OpSpec::from_json_str(spec).unwrap(),
        &launch,
        &VerifyConfig::all_domains(SolverMode::Dual),
    )
}

fn assert_failure(report: VerifyReport, code: &str) {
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
            .any(|d| d.code == code && d.message.contains("state")),
        "{report:#?}"
    );
}

#[test]
fn dense_in_place_updates_must_cover_the_full_state() {
    let spec = r#"{
        "op_name":"update_rows",
        "params":[{"kind":"buffer","name":"state","dtype":"f32","shape":["64"],"access":"in_out"}],
        "numerics":{"mode":"exact_algebraic","min_acc_dtype":"f32","require_finite":true},
        "math":[{"op":"pointwise","func":"add","out":"state","inputs":["state","state"]}]
    }"#;
    let ptx = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry update_rows(.param .u64 state) {
    .reg .b32 %r;
    .reg .b64 %rd<2>;
    .reg .f32 %f;
    ld.param.u64 %rd0, [state];
    mov.u32 %r, %tid.x;
    mad.wide.u32 %rd1, %r, 4, %rd0;
    ld.global.f32 %f, [%rd1];
    add.f32 %f, %f, %f;
    st.global.f32 [%rd1], %f;
    ret;
}
"#;
    let report = verify_update(ptx, 64, spec);
    assert_eq!(report.verdict, Verdict::Pass, "{report:#?}");
    assert_failure(verify_update(ptx, 32, spec), "IncompleteOutputCoverage");
    // Even a derived quotient with a known range inside the launch must
    // not constrain out-of-launch witnesses.
    let extra = ptx.replace(".reg .b32 %r;", ".reg .b32 %r, %q;").replace(
        "mov.u32 %r, %tid.x;",
        "mov.u32 %r, %tid.x;\n    div.u32 %q, %r, 8;",
    );
    assert_failure(verify_update(&extra, 32, spec), "IncompleteOutputCoverage");
    let strided = ptx.replace(
        "mov.u32 %r, %tid.x;",
        "mov.u32 %r, %tid.x;\n    mul.lo.u32 %r, %r, 2;",
    );
    assert_failure(
        verify_update(&strided, 32, spec),
        "IncompleteOutputCoverage",
    );
}

#[test]
fn scatter_write_covers_resets_and_replacements_but_not_identity_branches() {
    let valid = verify(PTX, 64);
    assert_eq!(valid.verdict, Verdict::Pass, "{valid:#?}");
    let branch = PTX.replace("@%p4 st.global", "@!%p4 bra DONE;\n    st.global");
    let valid = verify(&branch, 64);
    assert_eq!(valid.verdict, Verdict::Pass, "{valid:#?}");
    for mutant in [
        branch.replace("or.pred %p4, %p3, %p2", "or.pred %p4, %p3, %p3"),
        PTX.replace("or.pred", "and.pred"),
        PTX.replace("or.pred %p4, %p3, %p2", "or.pred %p4, %p3, %p3"),
        PTX.replace("setp.eq.u32 %p0, %r1, 0", "setp.le.u32 %p0, %r1, 1"),
    ] {
        assert_failure(verify(&mutant, 64), "IncompleteOutputCoverage");
    }
}

#[test]
fn scatter_write_rejects_short_launch_and_strided_holes() {
    assert_failure(verify(PTX, 32), "IncompleteOutputCoverage");
    let strided = PTX.replace(
        "mov.u32 %r0, %tid.x;",
        "mov.u32 %r0, %tid.x;\n    mul.lo.u32 %r0, %r0, 2;",
    );
    assert_failure(verify(&strided, 32), "IncompleteOutputCoverage");
}

#[test]
fn scatter_write_combines_disjoint_sites_and_rejects_overlapping_guards() {
    let split = PTX.replace(
        "@%p4 st.global",
        "@%p2 st.global.s32 [%rd6+4], %r4;
    not.pred %p5, %p2;
    and.pred %p4, %p5, %p3;
    @%p4 st.global",
    );
    let valid = verify(&split, 64);
    assert_eq!(valid.verdict, Verdict::Pass, "{valid:#?}");
    let overlap = split.replace("and.pred %p4, %p5, %p3;", "mov.pred %p4, %p3;");
    assert_failure(verify(&overlap, 64), "UnexpectedScatterUpdate");
}

#[test]
fn scatter_separate_output_cannot_omit_a_base_copy() {
    let spec = OpSpec::from_json_str(
        r#"{
        "op_name":"copy_permutation", "dims":{},
        "params":[
            {"kind":"buffer","name":"ids","dtype":"u32","shape":["32"],"access":"in",
             "elem_invariant":{"kind":"unique"},"value_range":{"min":0,"max":31}},
            {"kind":"buffer","name":"base","dtype":"i32","shape":["32"],"access":"in"},
            {"kind":"buffer","name":"state","dtype":"i32","shape":["32"],"access":"out"}
        ],
        "numerics":{"mode":"exact_bitwise","min_acc_dtype":"f32","require_finite":true},
        "math":[
            {"op":"gather","out":"rows","table":"base","indices":"ids"},
            {"op":"scatter","out":"state","base":"base","indices":"ids","values":"rows"}
        ]
    }"#,
    )
    .unwrap();
    let launch = LaunchBinding::from_json_str(
        r#"{"entry":"copy_permutation","target_sm":"sm_120a","block":[32,1,1],"grid":["1","1","1"]}"#,
    ).unwrap();
    let ptx = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry copy_permutation(.param .u64 ids, .param .u64 base, .param .u64 state) {
    .reg .pred %p;
    .reg .b32 %r<3>;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd0, [ids];
    ld.param.u64 %rd1, [base];
    ld.param.u64 %rd2, [state];
    mov.u32 %r0, %tid.x;
    mad.wide.u32 %rd3, %r0, 4, %rd0;
    ld.global.u32 %r1, [%rd3];
    mad.wide.u32 %rd3, %r1, 4, %rd1;
    ld.global.s32 %r2, [%rd3];
    mad.wide.u32 %rd3, %r1, 4, %rd2;
    setp.ne.u32 %p, %r1, 0;
    st.global.s32 [%rd3], %r2;
    ret;
}
"#;
    let cfg = VerifyConfig::all_domains(SolverMode::Dual);
    let valid = verify_ptx(ptx, &spec, &launch, &cfg);
    assert_eq!(valid.verdict, Verdict::Pass, "{valid:#?}");
    let skipped = ptx.replace("st.global.s32", "@%p st.global.s32");
    assert_failure(
        verify_ptx(&skipped, &spec, &launch, &cfg),
        "IncompleteOutputCoverage",
    );
}
