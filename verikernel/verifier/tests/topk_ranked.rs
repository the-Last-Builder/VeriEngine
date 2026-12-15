#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

use std::collections::{BTreeMap, BTreeSet};
use verikernel::ptx::parse_ptx;
use verikernel::sim::{SimConfig, simulate_grid};
use verikernel::smt::SolverMode;
use verikernel::spec::{ConcreteInputs, LaunchBinding, OpSpec, eval_op_spec};
use verikernel::verify::{Domain, DomainStatus, Verdict, VerifyConfig, VerifyReport, verify_ptx};

fn verify_dual(ptx: &str, spec_json: &str, launch_json: &str) -> VerifyReport {
    let spec = OpSpec::from_json_str(spec_json).expect("valid OpSpec");
    let launch = LaunchBinding::from_json_str(launch_json).expect("valid LaunchBinding");
    verify_ptx(
        ptx,
        &spec,
        &launch,
        &VerifyConfig::all_domains(SolverMode::Dual),
    )
}

fn assert_functional_fail(report: VerifyReport, expected_code: &str) {
    assert_eq!(report.verdict, Verdict::Fail, "{report:#?}");
    assert_eq!(
        report.domain_status(Domain::Functional),
        DomainStatus::Fail,
        "{report:#?}"
    );
    assert!(
        report.failures.iter().any(|d| d.code == expected_code),
        "expected code `{expected_code}` in {report:#?}"
    );
}

fn f32_bytes(xs: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len() * 4);
    for &x in xs {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn decode_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn decode_u32(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

// ============================================================================
// 1. Register-based ranked TopK (k = 2, largest & smallest) with finite prefix
//    initialization + deterministic lower-index tie-breaking.
// ============================================================================

const REG_TOPK2_LARGEST_SPEC: &str = r#"{
    "op_name": "reg_topk2_largest",
    "dims": {
        "rows": {"min": 1, "max": 64},
        "cols": {"min": 2, "max": 128}
    },
    "params": [
        {"kind": "buffer", "name": "scores", "dtype": "f32", "shape": ["rows", "cols"], "access": "in"},
        {"kind": "buffer", "name": "out_vals", "dtype": "f32", "shape": ["rows", "2"], "access": "out"},
        {"kind": "buffer", "name": "out_idxs", "dtype": "u32", "shape": ["rows", "2"], "access": "out"},
        {"kind": "scalar", "name": "n_rows", "dtype": "u32", "binds_dim": "rows", "positive": true},
        {"kind": "scalar", "name": "n_cols", "dtype": "u32", "binds_dim": "cols", "positive": true}
    ],
    "numerics": {"mode": "exact_algebraic", "min_acc_dtype": "f32", "require_finite": true},
    "math": [
        {
            "op": "top_k",
            "out_values": "out_vals",
            "out_indices": "out_idxs",
            "input": "scores",
            "k": "2",
            "axis": 1,
            "largest": true
        }
    ]
}"#;

const REG_TOPK2_LARGEST_LAUNCH: &str = r#"{
    "entry": "reg_topk2_largest",
    "target_sm": "sm_120a",
    "block": [32, 1, 1],
    "grid": ["rows", "1", "1"]
}"#;

const REG_TOPK2_LARGEST_PTX: &str = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry reg_topk2_largest(
    .param .u64 scores,
    .param .u64 out_vals,
    .param .u64 out_idxs,
    .param .u32 n_rows,
    .param .u32 n_cols
) {
    .reg .pred %p<6>;
    .reg .b32 %r<14>;
    .reg .b64 %rd<12>;
    .reg .f32 %f<8>;
    ld.param.u64 %rd0, [scores];
    ld.param.u64 %rd1, [out_vals];
    ld.param.u64 %rd2, [out_idxs];
    ld.param.u32 %r0, [n_rows];
    ld.param.u32 %r1, [n_cols];
    mov.u32 %r2, %ctaid.x;
    setp.ge.u32 %p0, %r2, %r0;
    @%p0 bra L_DONE;
    mov.u32 %r3, %tid.x;
    setp.ne.u32 %p1, %r3, 0;
    @%p1 bra L_DONE;

    // Row base address: scores + row * n_cols * 4
    mul.lo.u32 %r4, %r2, %r1;
    mul.wide.u32 %rd3, %r4, 4;
    add.u64 %rd4, %rd0, %rd3;

    // Seed sorted prefix [0, 2) with strict > (lower-index tie-break).
    ld.global.f32 %f0, [%rd4];
    ld.global.f32 %f1, [%rd4+4];
    setp.gt.f32 %p2, %f1, %f0;
    selp.f32 %f2, %f1, %f0, %p2;
    selp.f32 %f3, %f0, %f1, %p2;
    selp.u32 %r5, 1, 0, %p2;
    selp.u32 %r6, 0, 1, %p2;

    mov.u32 %r7, 2;
L_LOOP:
    setp.ge.u32 %p3, %r7, %r1;
    @%p3 bra L_STORE;
    mad.wide.u32 %rd5, %r7, 4, %rd4;
    ld.global.f32 %f4, [%rd5];
    setp.gt.f32 %p4, %f4, %f2;
    setp.gt.f32 %p5, %f4, %f3;
    selp.f32 %f5, %f4, %f3, %p5;
    selp.u32 %r8, %r7, %r6, %p5;
    selp.f32 %f3, %f2, %f5, %p4;
    selp.u32 %r6, %r5, %r8, %p4;
    selp.f32 %f2, %f4, %f2, %p4;
    selp.u32 %r5, %r7, %r5, %p4;
    add.u32 %r7, %r7, 1;
    bra L_LOOP;

L_STORE:
    mul.wide.u32 %rd6, %r2, 8;
    add.u64 %rd7, %rd1, %rd6;
    add.u64 %rd8, %rd2, %rd6;
    st.global.f32 [%rd7], %f2;
    st.global.f32 [%rd7+4], %f3;
    st.global.u32 [%rd8], %r5;
    st.global.u32 [%rd8+4], %r6;
L_DONE:
    ret;
}
"#;

#[test]
fn register_topk2_largest_passes_dual_smt_sim_and_rejects_mutants() {
    let report = verify_dual(
        REG_TOPK2_LARGEST_PTX,
        REG_TOPK2_LARGEST_SPEC,
        REG_TOPK2_LARGEST_LAUNCH,
    );
    assert_eq!(report.verdict, Verdict::Pass, "{report:#?}");

    // Concrete simulation check with explicit equal-score ties verifying lowest-index tie-break.
    let spec = OpSpec::from_json_str(REG_TOPK2_LARGEST_SPEC).unwrap();
    let module = parse_ptx(REG_TOPK2_LARGEST_PTX).unwrap();
    let rows = 3usize;
    let cols = 6usize;
    // Row 0: all equal -> must pick [0, 1]
    // Row 1: tie for top-1 at indices 1 and 4 -> must pick [1, 4]
    // Row 2: unique top-1 at 5 (9.0), tie for top-2 at indices 0, 2, 3 (4.0) -> must pick [5, 0]
    let scores: Vec<f32> = vec![
        5.0, 5.0, 5.0, 5.0, 5.0, 5.0, // row 0
        1.0, 7.0, 2.0, 3.0, 7.0, 7.0, // row 1
        4.0, -1.0, 4.0, 4.0, 2.0, 9.0, // row 2
    ];
    let mut raw_buffers = BTreeMap::new();
    raw_buffers.insert("scores".to_string(), f32_bytes(&scores));
    raw_buffers.insert("out_vals".to_string(), vec![0u8; rows * 2 * 4]);
    raw_buffers.insert("out_idxs".to_string(), vec![0u8; rows * 2 * 4]);
    let mut concrete_dims = BTreeMap::new();
    concrete_dims.insert("rows".to_string(), rows);
    concrete_dims.insert("cols".to_string(), cols);
    let mut scalars_u64 = BTreeMap::new();
    scalars_u64.insert("n_rows".to_string(), rows as u64);
    scalars_u64.insert("n_cols".to_string(), cols as u64);
    let expected = eval_op_spec(
        &spec,
        &ConcreteInputs {
            dims: concrete_dims,
            raw_buffers: raw_buffers.clone(),
            scalars_u64: scalars_u64.clone(),
            scalars_f64: BTreeMap::new(),
        },
    )
    .expect("eval_op_spec");
    let sim_cfg = SimConfig {
        grid: [rows as u32, 1, 1],
        block: [32, 1, 1],
        cluster_ctas: 1,
        smem_bytes: 0,
        pdl_enabled: false,
        buffers: raw_buffers,
        scalars: scalars_u64,
        pdl_dependent_params: BTreeSet::new(),
        max_steps_per_cta: 16_384,
    };
    let sim_out = simulate_grid(&module, "reg_topk2_largest", &sim_cfg).expect("sim");
    assert_eq!(
        decode_u32(&sim_out.buffers["out_idxs"]),
        vec![0, 1, 1, 4, 5, 0]
    );
    for (got, &exp) in decode_f32(&sim_out.buffers["out_vals"])
        .into_iter()
        .zip(&expected["out_vals"])
    {
        assert!((f64::from(got) - exp).abs() < 1e-6);
    }
    for (got, &exp) in decode_u32(&sim_out.buffers["out_idxs"])
        .into_iter()
        .zip(&expected["out_idxs"])
    {
        assert_eq!(got as f64, exp);
    }

    // Negative control 1: wrong tie-break (`>=` instead of `>` -> higher index wins ties).
    let wrong_tie = REG_TOPK2_LARGEST_PTX.replace("setp.gt.f32", "setp.ge.f32");
    assert_functional_fail(
        verify_dual(&wrong_tie, REG_TOPK2_LARGEST_SPEC, REG_TOPK2_LARGEST_LAUNCH),
        "StoredExprMismatch",
    );

    // Negative control 2: wrong ordering (`<` instead of `>` -> smallest-k instead of largest-k).
    let wrong_order = REG_TOPK2_LARGEST_PTX.replace("setp.gt.f32", "setp.lt.f32");
    assert_functional_fail(
        verify_dual(
            &wrong_order,
            REG_TOPK2_LARGEST_SPEC,
            REG_TOPK2_LARGEST_LAUNCH,
        ),
        "StoredExprMismatch",
    );

    // Negative control 3: swapped output ranks (writes rank 1 into col 0 and rank 0 into col 1).
    let swapped_ranks = REG_TOPK2_LARGEST_PTX
        .replace("st.global.u32 [%rd8], %r5;", "st.global.u32 [%rd8], %r6;")
        .replace(
            "st.global.u32 [%rd8+4], %r6;",
            "st.global.u32 [%rd8+4], %r5;",
        );
    assert_functional_fail(
        verify_dual(
            &swapped_ranks,
            REG_TOPK2_LARGEST_SPEC,
            REG_TOPK2_LARGEST_LAUNCH,
        ),
        "StoredExprMismatch",
    );

    // Negative control 4: missing update (drops second-rank index store -> incomplete coverage).
    let missing_store = REG_TOPK2_LARGEST_PTX.replace("st.global.u32 [%rd8+4], %r6;", "");
    assert_functional_fail(
        verify_dual(
            &missing_store,
            REG_TOPK2_LARGEST_SPEC,
            REG_TOPK2_LARGEST_LAUNCH,
        ),
        "IncompleteOutputCoverage",
    );

    // Negative control 5: missing loop update (skips last column `n_cols - 1`).
    let missing_last_col = REG_TOPK2_LARGEST_PTX.replace(
        "L_LOOP:\n    setp.ge.u32 %p3, %r7, %r1;",
        "sub.u32 %r9, %r1, 1;\nL_LOOP:\n    setp.ge.u32 %p3, %r7, %r9;",
    );
    // Keep the peeled two-element prefix in range even after shortening
    // the loop, so the mismatch is provable rather than merely unliftable.
    let at_least_three = REG_TOPK2_LARGEST_SPEC.replace("\"min\": 2", "\"min\": 3");
    assert_functional_fail(
        verify_dual(&missing_last_col, &at_least_three, REG_TOPK2_LARGEST_LAUNCH),
        "StoredExprMismatch",
    );

    // Negative control 6: missing update to slot-1 index inside loop (keeps stale `%r6`).
    let stale_idx1 =
        REG_TOPK2_LARGEST_PTX.replace("selp.u32 %r6, %r5, %r8, %p4;", "mov.u32 %r6, %r6;");
    let stale_rep = verify_dual(
        &stale_idx1,
        REG_TOPK2_LARGEST_SPEC,
        REG_TOPK2_LARGEST_LAUNCH,
    );
    assert_ne!(
        stale_rep.verdict,
        Verdict::Pass,
        "stale slot-1 index must not pass: {stale_rep:#?}"
    );
}

#[test]
fn register_topk2_smallest_passes_dual_smt_and_rejects_wrong_tie_break() {
    let spec_smallest = REG_TOPK2_LARGEST_SPEC.replace("\"largest\": true", "\"largest\": false");
    let ptx_smallest = REG_TOPK2_LARGEST_PTX.replace("setp.gt.f32", "setp.lt.f32");
    let report = verify_dual(&ptx_smallest, &spec_smallest, REG_TOPK2_LARGEST_LAUNCH);
    assert_eq!(report.verdict, Verdict::Pass, "{report:#?}");

    // Wrong tie-break (`<=` instead of `<`) MUST FAIL.
    let wrong_tie = REG_TOPK2_LARGEST_PTX.replace("setp.gt.f32", "setp.le.f32");
    assert_functional_fail(
        verify_dual(&wrong_tie, &spec_smallest, REG_TOPK2_LARGEST_LAUNCH),
        "StoredExprMismatch",
    );

    // Wrong direction (`>` instead of `<`) MUST FAIL.
    assert_functional_fail(
        verify_dual(
            REG_TOPK2_LARGEST_PTX,
            &spec_smallest,
            REG_TOPK2_LARGEST_LAUNCH,
        ),
        "StoredExprMismatch",
    );
}

// ============================================================================
// 2. Shared-memory bounded descending shift-insertion TopK (k = 2 and k = 512)
// ============================================================================

fn smem_topk_spec(k: u32, min_cols: u32, max_cols: u32) -> String {
    format!(
        r#"{{
    "op_name": "smem_topk_idx",
    "dims": {{
        "tokens": {{"min": 1, "max": 64}},
        "cols": {{"min": {min_cols}, "max": {max_cols}}},
        "budget": {{"eq": {k}}}
    }},
    "params": [
        {{"kind": "buffer", "name": "scores", "dtype": "f32", "shape": ["tokens", "cols"], "access": "in"}},
        {{"kind": "buffer", "name": "out_idxs", "dtype": "u32", "shape": ["tokens", "budget"], "access": "out"}},
        {{"kind": "scalar", "name": "n_tokens", "dtype": "u32", "binds_dim": "tokens", "positive": true}},
        {{"kind": "scalar", "name": "n_cols", "dtype": "u32", "binds_dim": "cols", "positive": true}},
        {{"kind": "scalar", "name": "group_budget", "dtype": "u32", "binds_dim": "budget", "positive": true}}
    ],
    "numerics": {{"mode": "exact_algebraic", "min_acc_dtype": "f32", "require_finite": true}},
    "math": [
        {{
            "op": "top_k",
            "out_indices": "out_idxs",
            "input": "scores",
            "k": "budget",
            "axis": 1,
            "largest": true
        }}
    ]
}}"#
    )
}

fn smem_topk_launch(k: u32) -> String {
    let threads = k.max(32);
    let static_smem = threads * 4 * 2;
    format!(
        r#"{{
    "entry": "smem_topk_idx",
    "target_sm": "sm_120a",
    "block": [{threads}, 1, 1],
    "grid": ["tokens", "1", "1"],
    "static_smem_bytes": {static_smem},
    "max_smem_limit": 49152
}}"#
    )
}

fn smem_topk_ptx(k: u32) -> String {
    let bytes = k.max(32) * 4;
    format!(
        r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry smem_topk_idx(
    .param .u64 scores,
    .param .u64 out_idxs,
    .param .u32 n_tokens,
    .param .u32 n_cols,
    .param .u32 group_budget
) {{
    .shared .align 4 .b8 s_best[{bytes}];
    .shared .align 4 .b8 s_out[{bytes}];
    .reg .pred %p<8>;
    .reg .b32 %r<30>;
    .reg .b64 %rd<12>;
    .reg .f32 %f<6>;

    ld.param.u64 %rd0, [scores];
    ld.param.u64 %rd1, [out_idxs];
    ld.param.u32 %r0, [n_tokens];
    ld.param.u32 %r1, [n_cols];
    ld.param.u32 %r2, [group_budget];
    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %tid.x;
    mov.u32 %r24, s_best;
    mov.u32 %r25, s_out;
    mul.lo.u32 %r9, %r4, 4;
    add.u32 %r26, %r24, %r9;
    add.u32 %r27, %r25, %r9;
    mov.f32 %f0, 0fff800000;
    st.shared.f32 [%r26], %f0;
    st.shared.u32 [%r27], 0;
    bar.sync 0;
    setp.ne.u32 %p1, %r4, 0;
    @%p1 bra L_DONE;

    // Row base: scores + tok * n_cols * 4
    mul.lo.u32 %r7, %r3, %r1;
    mul.wide.u32 %rd2, %r7, 4;
    add.u64 %rd3, %rd0, %rd2;

    // Bounded descending shift-insertion over b = 0..n_cols.
    mov.u32 %r8, 0;
L_OUTER:
    setp.ge.u32 %p3, %r8, %r1;
    @%p3 bra L_WRITE;
    mad.wide.u32 %rd4, %r8, 4, %rd3;
    ld.global.f32 %f1, [%rd4];

    mov.u32 %r9, 0;
L_INNER:
    setp.ge.u32 %p4, %r9, %r2;
    @%p4 bra L_INNER_DONE;
    sub.u32 %r10, %r2, 1;
    sub.u32 %r11, %r10, %r9;
    mul.lo.u32 %r12, %r11, 4;
    add.u32 %r26, %r24, %r12;
    add.u32 %r27, %r25, %r12;
    ld.shared.f32 %f2, [%r26];
    ld.shared.u32 %r13, [%r27];
    setp.gt.f32 %p5, %f1, %f2;
    @!%p5 bra L_SKIP_INS;
    setp.gt.u32 %p6, %r9, 0;
    @!%p6 bra L_PLACE;
    add.u32 %r14, %r11, 1;
    mul.lo.u32 %r15, %r14, 4;
    add.u32 %r28, %r24, %r15;
    add.u32 %r29, %r25, %r15;
    st.shared.f32 [%r28], %f2;
    st.shared.u32 [%r29], %r13;
L_PLACE:
    st.shared.f32 [%r26], %f1;
    st.shared.u32 [%r27], %r8;
L_SKIP_INS:
    add.u32 %r9, %r9, 1;
    bra L_INNER;
L_INNER_DONE:
    add.u32 %r8, %r8, 1;
    bra L_OUTER;

L_WRITE:
    mul.lo.u32 %r16, %r3, %r2;
    mul.wide.u32 %rd5, %r16, 4;
    add.u64 %rd6, %rd1, %rd5;
    mov.u32 %r17, 0;
L_OUT_LOOP:
    setp.ge.u32 %p7, %r17, %r2;
    @%p7 bra L_DONE;
    mul.lo.u32 %r18, %r17, 4;
    add.u32 %r27, %r25, %r18;
    ld.shared.u32 %r19, [%r27];
    mad.wide.u32 %rd7, %r17, 4, %rd6;
    st.global.u32 [%rd7], %r19;
    add.u32 %r17, %r17, 1;
    bra L_OUT_LOOP;

L_DONE:
    ret;
}}
"#
    )
}

#[test]
fn smem_bounded_insertion_topk_passes_k2_and_k512_and_rejects_mutants() {
    // 1. Mini k = 2 (dual SMT + concrete simulation with ties).
    let spec_k2 = smem_topk_spec(2, 2, 16);
    let launch_k2 = smem_topk_launch(2);
    let ptx_k2 = smem_topk_ptx(2);
    let rep_k2 = verify_dual(&ptx_k2, &spec_k2, &launch_k2);
    assert_eq!(rep_k2.verdict, Verdict::Pass, "{rep_k2:#?}");

    // Concrete simulation check on k = 2 with equal-score ties.
    let module = parse_ptx(&ptx_k2).unwrap();
    let scores: Vec<f32> = vec![
        3.0, 3.0, 3.0, 1.0, // row 0 -> [0, 1]
        1.0, 8.0, 4.0, 8.0, // row 1 -> [1, 3]
    ];
    let mut raw_buffers = BTreeMap::new();
    raw_buffers.insert("scores".to_string(), f32_bytes(&scores));
    raw_buffers.insert("out_idxs".to_string(), vec![0u8; 2 * 2 * 4]);
    let mut scalars = BTreeMap::new();
    scalars.insert("n_tokens".to_string(), 2);
    scalars.insert("n_cols".to_string(), 4);
    scalars.insert("group_budget".to_string(), 2);
    let sim_cfg = SimConfig {
        grid: [2, 1, 1],
        block: [32, 1, 1],
        cluster_ctas: 1,
        smem_bytes: 256,
        pdl_enabled: false,
        buffers: raw_buffers,
        scalars,
        pdl_dependent_params: BTreeSet::new(),
        max_steps_per_cta: 16_384,
    };
    let sim_out = simulate_grid(&module, "smem_topk_idx", &sim_cfg).expect("sim smem k2");
    assert_eq!(decode_u32(&sim_out.buffers["out_idxs"]), vec![0, 1, 1, 3]);

    // 2. Full QSA budget k = 512 (O(1) symbolic verification without unrolling!).
    let spec_k512 = smem_topk_spec(512, 513, 4096);
    let launch_k512 = smem_topk_launch(512);
    let ptx_k512 = smem_topk_ptx(512);
    let rep_k512 = verify_dual(&ptx_k512, &spec_k512, &launch_k512);
    assert_eq!(rep_k512.verdict, Verdict::Pass, "{rep_k512:#?}");

    // 3. Adversarial negative controls on k = 512:
    // 3a. Wrong tie-break (`>=` instead of `>`) -> FAIL (`StoredExprMismatch`).
    let wrong_tie = ptx_k512.replace("setp.gt.f32 %p5, %f1, %f2;", "setp.ge.f32 %p5, %f1, %f2;");
    assert_functional_fail(
        verify_dual(&wrong_tie, &spec_k512, &launch_k512),
        "StoredExprMismatch",
    );

    // 3b. Wrong ordering (`<` instead of `>`) -> FAIL (`StoredExprMismatch`).
    let wrong_order = ptx_k512
        .replace("setp.gt.f32 %p5, %f1, %f2;", "setp.lt.f32 %p5, %f1, %f2;")
        .replace("0fff800000", "0f7f800000");
    assert_functional_fail(
        verify_dual(&wrong_order, &spec_k512, &launch_k512),
        "StoredExprMismatch",
    );

    // 3c. Incomplete output write loop (`budget - 1`) -> FAIL (`IncompleteOutputCoverage`).
    let short_write = ptx_k512.replace(
        "setp.ge.u32 %p7, %r17, %r2;",
        "sub.u32 %r20, %r2, 1;\n    setp.ge.u32 %p7, %r17, %r20;",
    );
    assert_functional_fail(
        verify_dual(&short_write, &spec_k512, &launch_k512),
        "IncompleteOutputCoverage",
    );

    // 3d. Strided output write loop (`add.u32 %r17, %r17, 2`) -> FAIL (`IncompleteOutputCoverage`).
    let strided_write = ptx_k512.replace("add.u32 %r17, %r17, 1;", "add.u32 %r17, %r17, 2;");
    assert_functional_fail(
        verify_dual(&strided_write, &spec_k512, &launch_k512),
        "IncompleteOutputCoverage",
    );

    for (from, to) in [
        ("setp.gt.u32 %p6, %r9, 0;", "setp.gt.u32 %p6, %r9, 1;"),
        (
            "st.shared.u32 [%r27], %r8;",
            "@%p6 st.shared.u32 [%r27], %r8;",
        ),
        (
            "st.shared.f32 [%r26], %f0;",
            "st.shared.f32 [%r26], 0f00000000;",
        ),
        (
            "L_INNER_DONE:",
            "L_INNER_DONE:
    st.shared.u32 [%r25], 0;",
        ),
        ("st.shared.u32 [%r27], %r8;", "st.shared.u32 [%r27], %r11;"),
        ("bar.sync 0;", ""),
    ] {
        let report = verify_dual(&ptx_k512.replace(from, to), &spec_k512, &launch_k512);
        assert_ne!(report.verdict, Verdict::Pass, "{to}: {report:#?}");
    }

    // 3e. Missing index shift (`st.shared.u32 [%r29], %r13;` removed) -> fail closed (not Pass).
    let missing_shift = ptx_k512.replace("st.shared.u32 [%r29], %r13;", "");
    let rep_missing = verify_dual(&missing_shift, &spec_k512, &launch_k512);
    assert_ne!(
        rep_missing.verdict,
        Verdict::Pass,
        "missing index shift must not pass: {rep_missing:#?}"
    );
}

// ============================================================================
// 3. Sentinel-dependent QSA-style TopK output coverage:
//    - `topk_counts`: dense `Out` with multi-branch sentinel `0xFFFFFFFF` vs `budget`
//    - `topk_blocks`: conditional `InOut` skipped on sentinel branch, full `0..budget` on active branch
// ============================================================================

const SENTINEL_TOPK_SPEC: &str = r#"{
    "op_name": "sentinel_topk_k2",
    "dims": {
        "tokens": {"min": 1, "max": 64},
        "cols": {"min": 4, "max": 64},
        "budget": {"eq": 2}
    },
    "params": [
        {"kind": "buffer", "name": "positions", "dtype": "u32", "shape": ["tokens"], "access": "in",
         "value_range": {"min": 0, "max": 1024}},
        {"kind": "buffer", "name": "scores", "dtype": "f32", "shape": ["tokens", "cols"], "access": "in"},
        {"kind": "buffer", "name": "topk_blocks", "dtype": "u32", "shape": ["tokens", "budget"], "access": "in_out"},
        {"kind": "buffer", "name": "topk_counts", "dtype": "u32", "shape": ["tokens"], "access": "out"},
        {"kind": "scalar", "name": "n_tokens", "dtype": "u32", "binds_dim": "tokens", "positive": true},
        {"kind": "scalar", "name": "n_cols", "dtype": "u32", "binds_dim": "cols", "positive": true},
        {"kind": "scalar", "name": "group_budget", "dtype": "u32", "binds_dim": "budget", "positive": true}
    ],
    "numerics": {"mode": "exact_algebraic", "min_acc_dtype": "f32", "require_finite": true},
    "math": [
        {"op": "pointwise", "out": "pos_plus_1", "func": "add", "inputs": ["positions"], "const_f64": 1.0},
        {"op": "pointwise", "out": "complete_groups", "func": "floor_div", "inputs": ["pos_plus_1"], "const_f64": 4.0},
        {"op": "pointwise", "out": "is_dense", "func": "cmp_le", "inputs": ["complete_groups"], "const_f64": 2.0},
        {"op": "pointwise", "out": "zero_tok", "func": "scale", "inputs": ["positions"], "const_f64": 0.0},
        {"op": "pointwise", "out": "sentinel_val", "func": "add", "inputs": ["zero_tok"], "const_f64": 4294967295.0},
        {"op": "pointwise", "out": "active_cnt", "func": "add", "inputs": ["zero_tok"], "const_f64": 2.0},
        {"op": "pointwise", "out": "topk_counts", "func": "where", "inputs": ["is_dense", "sentinel_val", "active_cnt"]},
        {"op": "top_k", "out_indices": "ranked_idx", "input": "scores", "k": "budget", "axis": 1, "largest": true},
        {"op": "reshape", "out": "is_dense_2d", "input": "is_dense", "shape": ["tokens", "1"]},
        {"op": "pointwise", "out": "topk_blocks", "func": "where", "inputs": ["is_dense_2d", "topk_blocks", "ranked_idx"]}
    ]
}"#;

const SENTINEL_TOPK_LAUNCH: &str = r#"{
    "entry": "sentinel_topk_k2",
    "target_sm": "sm_120a",
    "block": [32, 1, 1],
    "grid": ["tokens", "1", "1"],
    "static_smem_bytes": 256,
    "max_smem_limit": 49152
}"#;

const SENTINEL_TOPK_PTX: &str = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry sentinel_topk_k2(
    .param .u64 positions,
    .param .u64 scores,
    .param .u64 topk_blocks,
    .param .u64 topk_counts,
    .param .u32 n_tokens,
    .param .u32 n_cols,
    .param .u32 group_budget
) {
    .shared .align 4 .b8 s_best[128];
    .shared .align 4 .b8 s_out[128];
    .reg .pred %p<10>;
    .reg .b32 %r<32>;
    .reg .b64 %rd<14>;
    .reg .f32 %f<6>;

    ld.param.u64 %rd0, [positions];
    ld.param.u64 %rd1, [scores];
    ld.param.u64 %rd2, [topk_blocks];
    ld.param.u64 %rd3, [topk_counts];
    ld.param.u32 %r0, [n_tokens];
    ld.param.u32 %r1, [n_cols];
    ld.param.u32 %r2, [group_budget];
    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %tid.x;
    mov.u32 %r24, s_best;
    mov.u32 %r25, s_out;
    mul.lo.u32 %r9, %r4, 4;
    add.u32 %r26, %r24, %r9;
    add.u32 %r27, %r25, %r9;
    mov.f32 %f0, 0fff800000;
    st.shared.f32 [%r26], %f0;
    st.shared.u32 [%r27], 0;
    bar.sync 0;
    setp.ne.u32 %p1, %r4, 0;
    @%p1 bra L_DONE;

    // complete_groups = (positions[t] + 1) >> 2; sentinel 0xFFFFFFFF when <= group_budget.
    mad.wide.u32 %rd4, %r3, 4, %rd0;
    ld.global.u32 %r5, [%rd4];
    add.u32 %r6, %r5, 1;
    shr.u32 %r7, %r6, 2;
    setp.le.u32 %p2, %r7, %r2;
    @!%p2 bra L_SPARSE;
    mad.wide.u32 %rd5, %r3, 4, %rd3;
    mov.u32 %r20, 4294967295;
    st.global.u32 [%rd5], %r20;
    bra L_DONE;

L_SPARSE:

    mul.lo.u32 %r10, %r3, %r1;
    mul.wide.u32 %rd6, %r10, 4;
    add.u64 %rd7, %rd1, %rd6;

    mov.u32 %r11, 0;
L_OUTER:
    setp.ge.u32 %p4, %r11, %r1;
    @%p4 bra L_WRITE;
    mad.wide.u32 %rd8, %r11, 4, %rd7;
    ld.global.f32 %f1, [%rd8];

    mov.u32 %r12, 0;
L_INNER:
    setp.ge.u32 %p5, %r12, %r2;
    @%p5 bra L_INNER_DONE;
    sub.u32 %r13, %r2, 1;
    sub.u32 %r14, %r13, %r12;
    mul.lo.u32 %r15, %r14, 4;
    add.u32 %r26, %r24, %r15;
    add.u32 %r27, %r25, %r15;
    ld.shared.f32 %f2, [%r26];
    ld.shared.u32 %r16, [%r27];
    setp.gt.f32 %p6, %f1, %f2;
    @!%p6 bra L_SKIP_INS;
    setp.gt.u32 %p7, %r12, 0;
    @!%p7 bra L_PLACE;
    add.u32 %r17, %r14, 1;
    mul.lo.u32 %r18, %r17, 4;
    add.u32 %r28, %r24, %r18;
    add.u32 %r29, %r25, %r18;
    st.shared.f32 [%r28], %f2;
    st.shared.u32 [%r29], %r16;
L_PLACE:
    st.shared.f32 [%r26], %f1;
    st.shared.u32 [%r27], %r11;
L_SKIP_INS:
    add.u32 %r12, %r12, 1;
    bra L_INNER;
L_INNER_DONE:
    add.u32 %r11, %r11, 1;
    bra L_OUTER;

L_WRITE:
    mul.lo.u32 %r19, %r3, %r2;
    mul.wide.u32 %rd9, %r19, 4;
    add.u64 %rd10, %rd2, %rd9;
    mov.u32 %r21, 0;
L_OUT_LOOP:
    setp.ge.u32 %p8, %r21, %r2;
    @%p8 bra L_WRITE_CNT;
    mul.lo.u32 %r22, %r21, 4;
    add.u32 %r27, %r25, %r22;
    ld.shared.u32 %r23, [%r27];
    mad.wide.u32 %rd11, %r21, 4, %rd10;
    st.global.u32 [%rd11], %r23;
    add.u32 %r21, %r21, 1;
    bra L_OUT_LOOP;

L_WRITE_CNT:
    mad.wide.u32 %rd12, %r3, 4, %rd3;
    st.global.u32 [%rd12], %r2;

L_DONE:
    ret;
}
"#;

#[test]
fn sentinel_dependent_topk_coverage_passes_and_rejects_missing_branches() {
    let rep = verify_dual(SENTINEL_TOPK_PTX, SENTINEL_TOPK_SPEC, SENTINEL_TOPK_LAUNCH);
    assert_eq!(rep.verdict, Verdict::Pass, "{rep:#?}");

    // Mutant 1: skips active topk_blocks when `complete_groups <= budget + 1` (off-by-1 sentinel gap!).
    let wrong_thresh = SENTINEL_TOPK_PTX.replace(
        "setp.le.u32 %p2, %r7, %r2;",
        "add.u32 %r20, %r2, 1;\n    setp.le.u32 %p2, %r7, %r20;",
    );
    assert_functional_fail(
        verify_dual(&wrong_thresh, SENTINEL_TOPK_SPEC, SENTINEL_TOPK_LAUNCH),
        "StoredExprMismatch",
    );

    // Mutant 2: omits `topk_counts` write on the sentinel branch -> IncompleteOutputCoverage on `topk_counts`.
    let missing_sentinel_cnt = SENTINEL_TOPK_PTX.replace("st.global.u32 [%rd5], %r20;", "");
    assert_functional_fail(
        verify_dual(
            &missing_sentinel_cnt,
            SENTINEL_TOPK_SPEC,
            SENTINEL_TOPK_LAUNCH,
        ),
        "IncompleteOutputCoverage",
    );

    // Mutant 3: omits second rank write of `topk_blocks` on the active branch -> IncompleteOutputCoverage on `topk_blocks`.
    let missing_active_blk = SENTINEL_TOPK_PTX.replace(
        "setp.ge.u32 %p8, %r21, %r2;",
        "sub.u32 %r20, %r2, 1;\n    setp.ge.u32 %p8, %r21, %r20;",
    );
    assert_functional_fail(
        verify_dual(
            &missing_active_blk,
            SENTINEL_TOPK_SPEC,
            SENTINEL_TOPK_LAUNCH,
        ),
        "IncompleteOutputCoverage",
    );

    // Mutant 4: writes wrong sentinel value `0` instead of `0xFFFFFFFF` -> StoredExprMismatch.
    let wrong_sentinel = SENTINEL_TOPK_PTX.replace("mov.u32 %r20, 4294967295;", "mov.u32 %r20, 0;");
    assert_functional_fail(
        verify_dual(&wrong_sentinel, SENTINEL_TOPK_SPEC, SENTINEL_TOPK_LAUNCH),
        "StoredExprMismatch",
    );
}

const ARGMAX_SPEC: &str = r#"{
  "op_name": "logits_argmax",
  "dims": {
    "seqs": {
      "max": 32768,
      "min": 1
    }
  },
  "params": [
    {
      "access": "in",
      "dtype": "bf16",
      "kind": "buffer",
      "name": "raw",
      "shape": [
        "seqs",
        "248320"
      ],
      "value_range": {
        "max": 65536.0,
        "min": -65536.0
      }
    },
    {
      "access": "out",
      "dtype": "f32",
      "kind": "buffer",
      "name": "logits",
      "shape": [
        "seqs",
        "248320"
      ]
    },
    {
      "access": "out",
      "dtype": "u32",
      "kind": "buffer",
      "name": "sampled",
      "shape": [
        "seqs",
        "1"
      ]
    },
    {
      "binds_dim": "seqs",
      "dtype": "u32",
      "kind": "scalar",
      "name": "seqs",
      "positive": true
    }
  ],
  "numerics": {
    "min_acc_dtype": "f32",
    "mode": "exact_algebraic",
    "require_finite": true
  },
  "math": [
    {
      "func": "cast_f32",
      "inputs": [
        "raw"
      ],
      "op": "pointwise",
      "out": "logits"
    },
    {
      "axis": 1,
      "input": "raw",
      "k": "1",
      "largest": true,
      "op": "top_k",
      "out_indices": "sampled"
    }
  ]
}
"#;

const ARGMAX_LAUNCH: &str = r#"{
  "entry": "row_argmax",
  "target_sm": "sm_120a",
  "grid": [
    "seqs",
    "1",
    "1"
  ],
  "block": [
    256,
    1,
    1
  ],
  "static_smem_bytes": 0
}
"#;

const ARGMAX_PTX: &str = r#".version 8.7
.target sm_120a
.address_size 64
.visible .entry row_argmax(.param .u64 raw, .param .u64 logits, .param .u64 sampled, .param .u32 seqs)
{
    .reg .pred %p<4>;
    .reg .b16 %h<2>;
    .reg .b32 %r<8>;
    .reg .b64 %rd<14>;
    .reg .f32 %f<4>;
    ld.param.u64 %rd0, [raw];
    ld.param.u64 %rd1, [logits];
    ld.param.u64 %rd2, [sampled];
    ld.param.u32 %r0, [seqs];
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %tid.x;
    mov.u32 %r3, 248320;
    mov.u32 %r4, 0;
L_LOOP_0:
    setp.lt.u32 %p0, %r4, %r3;
    @!%p0 bra L_EXIT_1;
    add.u32 %r5, %r4, %r2;
    mul.wide.u32 %rd3, %r1, 496640;
    mad.wide.u32 %rd4, %r5, 2, %rd3;
    add.u64 %rd5, %rd0, %rd4;
    mul.wide.u32 %rd6, %r1, 993280;
    mad.wide.u32 %rd7, %r5, 4, %rd6;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.b16 %h0, [%rd5];
    cvt.f32.bf16 %f0, %h0;
    st.global.f32 [%rd8], %f0;
    add.u32 %r4, %r4, 256;
    bra L_LOOP_0;
L_EXIT_1:
    setp.eq.u32 %p1, %r2, 0;
    @!%p1 bra L_ENDIF_2;
    mov.f32 %f1, 0fff7fffff;
    mov.u32 %r6, 0;
    mov.u32 %r7, 0;
L_LOOP_3:
    setp.lt.u32 %p2, %r7, %r3;
    @!%p2 bra L_EXIT_4;
    mul.wide.u32 %rd9, %r1, 496640;
    mad.wide.u32 %rd10, %r7, 2, %rd9;
    add.u64 %rd11, %rd0, %rd10;
    ld.global.b16 %h1, [%rd11];
    cvt.f32.bf16 %f2, %h1;
    setp.gt.f32 %p3, %f2, %f1;
    selp.u32 %r6, %r7, %r6, %p3;
    max.f32 %f3, %f1, %f2;
    mov.f32 %f1, %f3;
    add.u32 %r7, %r7, 1;
    bra L_LOOP_3;
L_EXIT_4:
    mul.wide.u32 %rd12, %r1, 4;
    add.u64 %rd13, %rd2, %rd12;
    st.global.u32 [%rd13], %r6;
L_ENDIF_2:
    ret;
}
"#;

#[test]
fn counted_argmax_uses_the_running_score_and_the_previous_winner() {
    let report = verify_dual(ARGMAX_PTX, ARGMAX_SPEC, ARGMAX_LAUNCH);
    assert_eq!(report.verdict, Verdict::Pass, "{report:#?}");
    let selp = ARGMAX_PTX.replace("max.f32 %f3, %f1, %f2;", "selp.f32 %f3, %f2, %f1, %p3;");
    assert_eq!(
        verify_dual(&selp, ARGMAX_SPEC, ARGMAX_LAUNCH).verdict,
        Verdict::Pass
    );
    for (from, to) in [
        ("setp.gt.f32", "setp.ge.f32"),
        ("%r7, %r6, %p3", "%r7, 0, %p3"),
        ("max.f32 %f3, %f1, %f2", "mov.f32 %f3, %f2"),
        ("0fff7fffff", "0f00000000"),
        ("%r7, %r7, 1", "%r7, %r7, 2"),
        ("L_LOOP_3:", "L_LOOP_3:\n    mov.u32 %r6, 0;"),
        ("cvt.f32.bf16 %f2, %h1;", "cvt.f32.f16 %f2, %h1;"),
    ] {
        let report = verify_dual(&ARGMAX_PTX.replace(from, to), ARGMAX_SPEC, ARGMAX_LAUNCH);
        assert_ne!(report.verdict, Verdict::Pass, "{to}: {report:#?}");
    }
}

fn warp_argmax(mode: &str, distances: &[u32]) -> String {
    let mut ptx = String::new();
    for d in distances {
        ptx.push_str(&format!(
            r#"
    shfl.sync.{mode}.b32 %f2, %f1, {d}, 31, 0xffffffff;
    shfl.sync.{mode}.b32 %r7, %r6, {d}, 31, 0xffffffff;
    setp.gt.f32 %p2, %f2, %f1;
    setp.eq.f32 %p3, %f2, %f1;
    min.u32 %r8, %r6, %r7;
    selp.u32 %r9, %r8, %r6, %p3;
    selp.u32 %r6, %r7, %r9, %p2;
    max.f32 %f1, %f1, %f2;
"#
        ));
    }
    ptx
}

fn parallel_argmax(mode: &str) -> String {
    let (prefix, _) = ARGMAX_PTX.split_once("L_EXIT_1:").unwrap();
    let prefix = prefix.replace(".reg .b32 %r<8>;", ".reg .b32 %r<20>;\n    .shared .align 4 .b8 values[32];\n    .shared .align 4 .b8 indices[32];")
        .replace("L_LOOP_0:", "mov.f32 %f1, 0fff7fffff;\n    mov.u32 %r6, 0;\nL_LOOP_0:")
        .replace("    add.u32 %r4, %r4, 256;", r#"    setp.gt.f32 %p1, %f0, %f1;
    selp.u32 %r6, %r5, %r6, %p1;
    max.f32 %f1, %f1, %f0;
    add.u32 %r4, %r4, 256;"#);
    let warp = warp_argmax(mode, &[16, 8, 4, 2, 1]);
    let cta = warp_argmax(mode, &[4, 2, 1]);
    format!(
        r#"{prefix}L_EXIT_1:
{warp}
    mov.u32 %r10, %laneid;
    shr.u32 %r11, %r2, 5;
    mov.u32 %r12, values;
    mov.u32 %r13, indices;
    setp.eq.u32 %p0, %r10, 0;
    @!%p0 bra L_SYNC;
    mul.lo.u32 %r14, %r11, 4;
    add.u32 %r15, %r12, %r14;
    add.u32 %r16, %r13, %r14;
    st.shared.f32 [%r15], %f1;
    st.shared.u32 [%r16], %r6;
L_SYNC:
    bar.sync 0;
    and.b32 %r17, %r10, 7;
    mul.lo.u32 %r14, %r17, 4;
    add.u32 %r15, %r12, %r14;
    add.u32 %r16, %r13, %r14;
    ld.shared.f32 %f1, [%r15];
    ld.shared.u32 %r6, [%r16];
{cta}
    setp.eq.u32 %p1, %r2, 0;
    @!%p1 bra L_DONE;
    mul.wide.u32 %rd12, %r1, 4;
    add.u64 %rd13, %rd2, %rd12;
    st.global.u32 [%rd13], %r6;
L_DONE:
    ret;
}}
"#
    )
}

#[test]
fn parallel_argmax_covers_each_thread_and_resolves_cross_warp_ties() {
    let launch = ARGMAX_LAUNCH.replace("\"static_smem_bytes\": 0", "\"static_smem_bytes\": 64");
    for mode in ["bfly", "down"] {
        let ptx = parallel_argmax(mode);
        let report = verify_dual(&ptx, ARGMAX_SPEC, &launch);
        assert_eq!(report.verdict, Verdict::Pass, "{mode}: {report:#?}");

        // Simulate two tiles. Warp zero's lane zero only sees the maximum
        // in its second tile. Tied indices in other lanes and warps must
        // beat 256, and the winner must be an absolute index, not a lane.
        let mut scores = vec![0_u16; 512];
        for i in [17, 32, 200, 256, 273] {
            scores[i] = 0x3f80;
        }
        let sim = SimConfig {
            grid: [1, 1, 1],
            block: [256, 1, 1],
            cluster_ctas: 1,
            smem_bytes: 64,
            pdl_enabled: false,
            pdl_dependent_params: BTreeSet::new(),
            buffers: BTreeMap::from([
                (
                    "raw".into(),
                    scores.iter().copied().flat_map(u16::to_le_bytes).collect(),
                ),
                ("logits".into(), vec![0; 512 * 4]),
                ("sampled".into(), vec![0; 4]),
            ]),
            scalars: BTreeMap::from([("seqs".into(), 1)]),
            max_steps_per_cta: 16_384,
        };
        let small = parse_ptx(&ptx.replace("248320;", "512;")).unwrap();
        let actual = simulate_grid(&small, "row_argmax", &sim).unwrap();
        assert_eq!(decode_u32(&actual.buffers["sampled"]), [17]);
        assert_eq!(
            decode_f32(&actual.buffers["logits"]),
            scores
                .into_iter()
                .map(|bits| f32::from_bits(u32::from(bits) << 16))
                .collect::<Vec<_>>()
        );
        for (from, to) in [
            ("%r7, %r6, 16,", "%r7, %r6, 8,"),
            ("16, 31, 0xffffffff", "16, 31, 0xffff"),
            ("%p3, %f2, %f1;", "%p3, %f1, %f1;"),
            ("%r4, %r4, 256;", "%r4, %r4, 512;"),
            ("%r10, 0;", "%r10, 1;"),
            ("min.u32 %r8", "max.u32 %r8"),
            ("%r7, %r9, %p2", "%r7, %r6, %p2"),
            ("%r17, %r10, 7", "%r17, %r10, 3"),
            ("%r6, %r5, %r6", "%r6, %r4, %r6"),
            ("bar.sync 0;", ""),
        ] {
            let report = verify_dual(&ptx.replacen(from, to, 1), ARGMAX_SPEC, &launch);
            assert_ne!(report.verdict, Verdict::Pass, "{mode}, {to}: {report:#?}");
        }
    }
}

#[test]
fn register_topk8_softmax_routing() {
    use std::fmt::Write as _;
    let spec = REG_TOPK2_LARGEST_SPEC.replace("\"min\": 2, \"max\": 128", "\"min\": 8, \"max\": 256")
        .replace("\"rows\", \"2\"", "\"rows\", \"8\"")
        .replace("\"access\": \"in\"", r#""access": "in", "value_range": {"min": -1, "max": 1}"#)
        .replace("\"math\": [", r#""math": [
        {"op":"pointwise", "out":"exp_scores", "func":"exp", "inputs":["scores"]},
        {"op":"reduce", "out":"total", "kind":"sum", "input":"exp_scores", "axis":1, "keepdims":true},
        {"op":"pointwise", "out":"prob", "func":"div", "inputs":["exp_scores", "total"]},"#)
        .replace("\"input\": \"scores\"", "\"input\": \"prob\"")
        .replace("\"k\": \"2\"", "\"k\": \"8\"");
    let (prefix, _) = REG_TOPK2_LARGEST_PTX.split_once("// Seed sorted").unwrap();
    let mut ptx = prefix
        .replace("%p<6>", "%p<16>")
        .replace("%f<8>", "%f<20>")
        .replace("%r<14>", "%r<20>");
    ptx.push_str(
        r#"
    ld.global.f32 %f1, [%rd4];
    mul.f32 %f2, %f1, 0f3fb8aa3b;
    ex2.approx.f32 %f0, %f2;
    mov.u32 %r5, 1;
L_SUM:
    setp.ge.u32 %p2, %r5, %r1;
    @%p2 bra L_INIT;
    mad.wide.u32 %rd5, %r5, 4, %rd4;
    ld.global.f32 %f1, [%rd5];
    mul.f32 %f2, %f1, 0f3fb8aa3b;
    ex2.approx.f32 %f3, %f2;
    add.f32 %f0, %f0, %f3;
    add.u32 %r5, %r5, 1;
    bra L_SUM;
L_INIT:
    mov.u32 %r6, 0;
"#,
    );
    for j in 10..18 {
        writeln!(ptx, "    mov.f32 %f{j}, 0fbf800000;\n    mov.u32 %r{j}, 0;").unwrap();
    }
    ptx.push_str(
        r#"L_SELECT:
    setp.ge.u32 %p3, %r6, %r1;
    @%p3 bra L_STORE;
    mad.wide.u32 %rd5, %r6, 4, %rd4;
    ld.global.f32 %f1, [%rd5];
    mul.f32 %f2, %f1, 0f3fb8aa3b;
    ex2.approx.f32 %f3, %f2;
    div.rn.f32 %f4, %f3, %f0;
"#,
    );
    for j in 10..18 {
        writeln!(ptx, "    setp.gt.f32 %p{}, %f4, %f{j};", j - 6).unwrap();
    }
    for j in (10..18).rev() {
        writeln!(
            ptx,
            "    selp.f32 %f{j}, %f4, %f{j}, %p{};\n    selp.u32 %r{j}, %r6, %r{j}, %p{};",
            j - 6,
            j - 6
        )
        .unwrap();
        if j > 10 {
            writeln!(
                ptx,
                "    selp.f32 %f{j}, %f{}, %f{j}, %p{};\n    selp.u32 %r{j}, %r{}, %r{j}, %p{};",
                j - 1,
                j - 7,
                j - 1,
                j - 7
            )
            .unwrap();
        }
    }
    ptx.push_str(
        r#"    add.u32 %r6, %r6, 1;
    bra L_SELECT;
L_STORE:
    mul.wide.u32 %rd6, %r2, 32;
    add.u64 %rd7, %rd1, %rd6;
    add.u64 %rd8, %rd2, %rd6;
"#,
    );
    for j in 10..18 {
        writeln!(ptx,"    cvt.sat.f32.f32 %f{j}, %f{j};\n    st.global.f32 [%rd7+{}], %f{j};\n    st.global.u32 [%rd8+{}], %r{j};",(j-10)*4,(j-10)*4).unwrap();
    }
    ptx.push_str("L_DONE:\n    ret;\n}\n");
    let report = verify_dual(&ptx, &spec, REG_TOPK2_LARGEST_LAUNCH);
    assert_eq!(report.verdict, Verdict::Pass, "{report:#?}");
    let sim = SimConfig {
        grid: [1, 1, 1],
        block: [32, 1, 1],
        cluster_ctas: 1,
        smem_bytes: 0,
        pdl_enabled: false,
        pdl_dependent_params: BTreeSet::new(),
        buffers: BTreeMap::from([
            ("scores".into(), vec![0; 16 * 4]),
            ("out_vals".into(), vec![0; 8 * 4]),
            ("out_idxs".into(), vec![0; 8 * 4]),
        ]),
        scalars: BTreeMap::from([("n_rows".into(), 1), ("n_cols".into(), 16)]),
        max_steps_per_cta: 16_384,
    };
    let actual = simulate_grid(&parse_ptx(&ptx).unwrap(), "reg_topk2_largest", &sim).unwrap();
    assert_eq!(
        decode_u32(&actual.buffers["out_idxs"]),
        [0, 1, 2, 3, 4, 5, 6, 7]
    );
    assert_eq!(decode_f32(&actual.buffers["out_vals"]), [0.0625; 8]);
    for (from, to) in [
        ("%r17, %r16, %r17", "%r17, %r15, %r17"),
        ("setp.gt.f32", "setp.ge.f32"),
        ("div.rn.f32 %f4, %f3, %f0;", "div.rn.f32 %f4, %f3, %f3;"),
        ("mov.u32 %r5, 1;", "mov.u32 %r5, 2;"),
    ] {
        let report = verify_dual(&ptx.replace(from, to), &spec, REG_TOPK2_LARGEST_LAUNCH);
        assert_ne!(report.verdict, Verdict::Pass, "{to}: {report:#?}");
    }
}
