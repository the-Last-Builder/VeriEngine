#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use verikernel::hw_numerics::{bf16_to_f32, f16_to_f32, f32_to_bf16_rn, f32_to_f16_rn};
use verikernel::ptx::parse_ptx;
use verikernel::sim::{SimConfig, SimErrorKind, simulate_grid, simulate_grid_with_spec};
use verikernel::smt::SolverMode;
use verikernel::spec::{
    BufferAccess, BufferElemInvariant, ConcreteInputs, DimBound, LaunchBinding, NumericsMode,
    NumericsPolicy, OpSpec, ParamSpec, PointwiseOp, ReduceKind, ShapeDimExpr, SpecDType,
    TensorNode, eval_op_spec,
};
use verikernel::verify::{Domain, Verdict, VerifyConfig, verify_ptx};

struct DetRng(u64);

impl DetRng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_f32_unit(&mut self) -> f32 {
        let bits = (self.next_u64() >> 40) as f32 / ((1u32 << 24) as f32);
        bits * 2.0 - 1.0
    }
}

fn choose_concrete_dims(spec: &OpSpec) -> BTreeMap<String, usize> {
    let mut dims = BTreeMap::new();
    for (name, b) in &spec.dims {
        let v = if let Some(eq) = b.eq {
            eq as usize
        } else {
            let lo = b.min.unwrap_or(1) as usize;
            let hi = b.max.unwrap_or(16).min(16) as usize;
            let target = match name.as_str() {
                "T" => 6,
                "tokens" => 4,
                "slots" => 5,
                _ => 3,
            };
            let clamped = target.clamp(lo, hi.max(lo));
            if let Some(m) = b.multiple_of
                && m > 1
            {
                let m = m as usize;
                let up = clamped.div_ceil(m) * m;
                if up <= hi { up } else { lo }
            } else {
                clamped
            }
        };
        dims.insert(name.clone(), v);
    }
    dims
}

fn resolve_grid_dim(tok: &str, dims: &BTreeMap<String, usize>) -> u32 {
    if let Ok(v) = tok.trim().parse::<u32>() {
        return v;
    }
    let expr = ShapeDimExpr::parse(tok).expect("parse grid dim expr");
    expr.eval(dims).expect("resolve grid dim expr") as u32
}

fn verify_clean_sim_parity(name: &str, ptx: &str, spec: &OpSpec, launch: &LaunchBinding) {
    let module = parse_ptx(ptx).unwrap_or_else(|e| panic!("parse clean `{name}`: {e:?}"));
    let dims = choose_concrete_dims(spec);
    let mut rng = DetRng::new(0x51a7_c0de_0001 ^ (name.len() as u64));

    let mut concrete = ConcreteInputs {
        dims: dims.clone(),
        raw_buffers: BTreeMap::new(),
        scalars_f64: BTreeMap::new(),
        scalars_u64: BTreeMap::new(),
    };
    let mut sim_cfg = SimConfig {
        grid: [
            resolve_grid_dim(&launch.grid[0], &dims),
            resolve_grid_dim(&launch.grid[1], &dims),
            resolve_grid_dim(&launch.grid[2], &dims),
        ],
        block: launch.block,
        cluster_ctas: launch.cluster_ctas,
        smem_bytes: ((launch.static_smem_bytes + launch.dynamic_smem_bytes) as usize).max(4096),
        pdl_enabled: launch.pdl,
        pdl_dependent_params: launch
            .pdl_dependent
            .iter()
            .cloned()
            .collect::<BTreeSet<_>>(),
        buffers: BTreeMap::new(),
        scalars: BTreeMap::new(),
        max_steps_per_cta: 200_000,
    };

    let mut saved_null_slot_bytes: Option<Vec<u8>> = None;

    for p in &spec.params {
        match p {
            ParamSpec::Buffer {
                name: bname,
                dtype,
                shape,
                access,
                null_slot_protected,
                value_range,
                ..
            } => {
                let mut total_elems: usize = 1;
                for tok in shape {
                    let d = ShapeDimExpr::parse(tok.trim())
                        .expect("shape dim expr")
                        .eval(&dims)
                        .expect("dim");
                    total_elems *= d;
                }
                let elem_b = dtype.elem_bytes() as usize;
                let mut bytes = vec![0u8; total_elems * elem_b];
                if matches!(access, BufferAccess::In | BufferAccess::InOut) {
                    if bname == "slot_ids" {
                        let slots = *dims.get("slots").unwrap_or(&4);
                        for i in 0..total_elems {
                            // Explicitly test null slot 0 alongside distinct valid non-zero slots!
                            let s = if i == 0 {
                                0u32
                            } else {
                                ((i % (slots - 1)) + 1) as u32
                            };
                            bytes[i * 4..(i + 1) * 4].copy_from_slice(&s.to_le_bytes());
                        }
                    } else if bname == "positions" {
                        for i in 0..total_elems {
                            let pos = (i % 3) as u32;
                            bytes[i * 4..(i + 1) * 4].copy_from_slice(&pos.to_le_bytes());
                        }
                    } else {
                        for i in 0..total_elems {
                            let v = if let Some(vr) = value_range {
                                let lo = if vr.min <= -4.0 && vr.max >= 4.0 {
                                    -4.0
                                } else {
                                    vr.min
                                };
                                let hi = if vr.min <= -4.0 && vr.max >= 4.0 {
                                    4.0
                                } else {
                                    vr.max
                                };
                                let u = f64::from(rng.next_f32_unit()) * 0.5 + 0.5;
                                (lo + u * (hi - lo)).clamp(vr.min, vr.max) as f32
                            } else {
                                rng.next_f32_unit() * 0.75
                            };
                            match dtype {
                                SpecDType::F32 => {
                                    bytes[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
                                }
                                SpecDType::Bf16 => {
                                    let mut b16 = f32_to_bf16_rn(v);
                                    if let Some(vr) = value_range {
                                        let dec = f64::from(bf16_to_f32(b16));
                                        if dec < vr.min || dec > vr.max {
                                            let mid = ((vr.min + vr.max) * 0.5) as f32;
                                            b16 = f32_to_bf16_rn(mid);
                                        }
                                    }
                                    bytes[i * 2..(i + 1) * 2].copy_from_slice(&b16.to_le_bytes());
                                }
                                SpecDType::F16 => {
                                    let mut h16 = f32_to_f16_rn(v);
                                    if let Some(vr) = value_range {
                                        let dec = f64::from(f16_to_f32(h16));
                                        if dec < vr.min || dec > vr.max {
                                            let mid = ((vr.min + vr.max) * 0.5) as f32;
                                            h16 = f32_to_f16_rn(mid);
                                        }
                                    }
                                    bytes[i * 2..(i + 1) * 2].copy_from_slice(&h16.to_le_bytes());
                                }
                                SpecDType::U32 => {
                                    let limit = if bname == "dst_ids" {
                                        (*dims.get("buckets").unwrap_or(&3) as u64).max(1)
                                    } else {
                                        7
                                    };
                                    let u = (rng.next_u64() % limit) as u32;
                                    bytes[i * 4..(i + 1) * 4].copy_from_slice(&u.to_le_bytes());
                                }
                                _ => {}
                            }
                        }
                    }
                    if *null_slot_protected && shape.len() >= 2 {
                        let row_bytes = (total_elems / dims[&shape[0]]) * elem_b;
                        saved_null_slot_bytes = Some(bytes[..row_bytes].to_vec());
                    }
                }
                concrete.raw_buffers.insert(bname.clone(), bytes.clone());
                sim_cfg.buffers.insert(bname.clone(), bytes);
            }
            ParamSpec::Scalar {
                name: sname,
                dtype,
                binds_dim,
                value_range,
                ..
            } => {
                if dtype.is_float_or_quant() {
                    let fv = value_range.map_or(1.0_f64, |vr| (vr.min + vr.max) * 0.5);
                    concrete.scalars_f64.insert(sname.clone(), fv);
                    sim_cfg
                        .scalars
                        .insert(sname.clone(), u64::from((fv as f32).to_bits()));
                } else {
                    let val = binds_dim
                        .as_ref()
                        .and_then(|d| dims.get(d).copied())
                        .unwrap_or(1) as u64;
                    concrete.scalars_u64.insert(sname.clone(), val);
                    sim_cfg.scalars.insert(sname.clone(), val);
                }
            }
        }
    }

    let expected = eval_op_spec(spec, &concrete)
        .unwrap_or_else(|e| panic!("eval_op_spec failed for `{name}`: {e}"));
    let sim_out = if launch.tensor_maps.is_empty() {
        simulate_grid(&module, &launch.entry, &sim_cfg)
    } else {
        simulate_grid_with_spec(&module, spec, launch, &dims, &sim_cfg)
    }
    .unwrap_or_else(|e| panic!("simulate_grid failed for `{name}`: {e}"));

    for p in &spec.params {
        if let ParamSpec::Buffer {
            name: bname,
            dtype,
            access,
            null_slot_protected,
            ..
        } = p
            && matches!(access, BufferAccess::Out | BufferAccess::InOut)
        {
            let got_bytes = sim_out
                .buffers
                .get(bname)
                .unwrap_or_else(|| panic!("sim missing output buffer `{bname}` in `{name}`"));
            if *null_slot_protected && let Some(ref orig_slot0) = saved_null_slot_bytes {
                assert_eq!(
                    &got_bytes[..orig_slot0.len()],
                    orig_slot0.as_slice(),
                    "null slot 0 of `{bname}` was mutated during `{name}` simulation!"
                );
            }
            let Some(exp_vals) = expected.get(bname) else {
                continue;
            };
            let tol = match dtype {
                SpecDType::F32 => 5e-4_f64,
                SpecDType::Bf16 | SpecDType::F16 => 2e-2_f64,
                _ => 1e-6_f64,
            };
            let elem_b = dtype.elem_bytes() as usize;
            assert_eq!(
                got_bytes.len(),
                exp_vals.len() * elem_b,
                "output length mismatch on `{bname}` in `{name}`"
            );
            for (idx, &exp) in exp_vals.iter().enumerate() {
                let got = match dtype {
                    SpecDType::F32 => f64::from(f32::from_le_bytes([
                        got_bytes[idx * 4],
                        got_bytes[idx * 4 + 1],
                        got_bytes[idx * 4 + 2],
                        got_bytes[idx * 4 + 3],
                    ])),
                    SpecDType::Bf16 => f64::from(bf16_to_f32(u16::from_le_bytes([
                        got_bytes[idx * 2],
                        got_bytes[idx * 2 + 1],
                    ]))),
                    SpecDType::F16 => f64::from(f16_to_f32(u16::from_le_bytes([
                        got_bytes[idx * 2],
                        got_bytes[idx * 2 + 1],
                    ]))),
                    _ => 0.0,
                };
                let diff = (got - exp).abs();
                assert!(
                    diff <= tol * (1.0 + exp.abs()),
                    "sim/spec mismatch in `{name}` buffer `{bname}`[{idx}]: sim={got}, spec={exp}, diff={diff}"
                );
            }
        }
    }
}

#[derive(Debug, Deserialize)]
struct CaseEntry {
    name: String,
    expected_domain: Domain,
    expected_code: String,
}

#[test]
fn adversarial_red_blue_corpus_dual_smt_z3_and_cvc5() {
    let corpus_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../corpus/adversarial");
    let manifest_raw = std::fs::read_to_string(corpus_dir.join("manifest.json"))
        .expect("read adversarial corpus manifest.json");
    let entries: Vec<CaseEntry> =
        serde_json::from_str(&manifest_raw).expect("parse adversarial manifest.json");
    assert_eq!(
        entries.len(),
        38,
        "expected 38 red/blue adversarial corpus pairs"
    );

    let cfg = VerifyConfig::all_domains(SolverMode::Dual);

    for entry in &entries {
        let dir = corpus_dir.join(&entry.name);
        let spec = OpSpec::from_json_str(
            &std::fs::read_to_string(dir.join("spec.json")).expect("read spec.json"),
        )
        .unwrap_or_else(|e| panic!("invalid spec in `{}`: {e}", entry.name));
        let launch_clean = LaunchBinding::from_json_str(
            &std::fs::read_to_string(dir.join("launch_clean.json"))
                .expect("read launch_clean.json"),
        )
        .expect("parse launch_clean.json");
        let launch_mutant = LaunchBinding::from_json_str(
            &std::fs::read_to_string(dir.join("launch_mutant.json"))
                .expect("read launch_mutant.json"),
        )
        .expect("parse launch_mutant.json");
        let ptx_clean = std::fs::read_to_string(dir.join("clean.ptx")).expect("read clean.ptx");
        let ptx_mutant = std::fs::read_to_string(dir.join("mutant.ptx")).expect("read mutant.ptx");

        // 1. Clean kernel MUST PASS all 5 domains under Z3 ∧ CVC5 AND match `eval_op_spec`!
        let clean_rep = verify_ptx(&ptx_clean, &spec, &launch_clean, &cfg);
        assert_eq!(
            clean_rep.verdict,
            Verdict::Pass,
            "clean kernel `{}` failed under Z3 ∧ CVC5: {:#?}",
            entry.name,
            clean_rep.failures
        );
        verify_clean_sim_parity(&entry.name, &ptx_clean, &spec, &launch_clean);

        // 2. Mutant kernel MUST FAIL with the exact expected domain and code!
        let mut_rep = verify_ptx(&ptx_mutant, &spec, &launch_mutant, &cfg);
        assert_eq!(
            mut_rep.verdict,
            Verdict::Fail,
            "mutant kernel `{}` unexpectedly passed under Z3 ∧ CVC5!",
            entry.name
        );
        let matched = mut_rep
            .failures
            .iter()
            .find(|f| f.domain == entry.expected_domain && f.code == entry.expected_code);
        assert!(
            matched.is_some(),
            "mutant `{}` expected ({:?}, `{}`), got: {:#?}",
            entry.name,
            entry.expected_domain,
            entry.expected_code,
            mut_rep.failures
        );

        // 3. SMT-refuted memory/sync obligations MUST return a concrete counterexample witness!
        if matches!(
            entry.expected_code.as_str(),
            "NullSlotExcluded"
                | "U32OffsetNoOverflow"
                | "Int32AddressOverflow"
                | "GlobalInBounds"
                | "GlobalAccessDisjoint"
                | "LoopTerminates"
                | "SharedReadInitialized"
        ) && let Some(diag) = matched
        {
            assert!(
                !diag.witness.is_empty(),
                "mutant `{}` ({}) expected non-empty SMT counterexample witness",
                entry.name,
                entry.expected_code
            );
        }

        // 4. Verify safety-only mode independently catches global write races without Functional!
        if entry.name == "global_output_write_race" {
            let safety_rep = verify_ptx(
                &ptx_mutant,
                &spec,
                &launch_mutant,
                &VerifyConfig::safety_only(SolverMode::Dual),
            );
            assert_eq!(
                safety_rep.verdict,
                Verdict::Fail,
                "safety_only must catch global_output_write_race"
            );
            assert!(
                safety_rep
                    .failures
                    .iter()
                    .any(|f| f.domain == Domain::Memory && f.code == "GlobalAccessDisjoint"),
                "expected (Memory, GlobalAccessDisjoint) under safety_only, got: {:#?}",
                safety_rep.failures
            );
        }
    }
}

#[test]
fn dual_smt_refutes_non_unique_elect_one_and_overlapping_shared_write_with_witnesses() {
    let mut dims = BTreeMap::new();
    dims.insert(
        "rows".to_string(),
        DimBound {
            min: Some(1),
            max: Some(64),
            eq: None,
            multiple_of: None,
        },
    );
    let spec = OpSpec {
        op_name: "smem_check".to_string(),
        dims,
        params: vec![
            ParamSpec::Buffer {
                name: "x".to_string(),
                dtype: SpecDType::F32,
                shape: vec!["rows".to_string(), "128".to_string()],
                access: BufferAccess::In,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: None,
                tolerance: None,
            },
            ParamSpec::Buffer {
                name: "y".to_string(),
                dtype: SpecDType::F32,
                shape: vec!["rows".to_string(), "128".to_string()],
                access: BufferAccess::Out,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: None,
                tolerance: None,
            },
            ParamSpec::Scalar {
                name: "n_rows".to_string(),
                dtype: SpecDType::U32,
                binds_dim: Some("rows".to_string()),
                positive: true,
                value_range: None,
            },
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: None,
        },
        math: vec![TensorNode::Pointwise {
            out: "y".to_string(),
            func: PointwiseOp::Scale,
            inputs: vec!["x".to_string()],
            const_f64: Some(2.0),
        }],
    };
    let launch = LaunchBinding {
        entry: "k".to_string(),
        target_sm: "sm_120a".to_string(),
        cuda_minor_version: 0,
        block: [128, 1, 1],
        grid: ["rows".to_string(), "1".to_string(), "1".to_string()],
        static_smem_bytes: 512,
        dynamic_smem_bytes: 0,
        max_smem_limit: 49_152,
        cluster_ctas: 1,
        non_portable_cluster_optin: false,
        pdl: false,
        pdl_dependent: Vec::new(),
        arg_map: Vec::new(),
        tensor_maps: BTreeMap::new(),
        multi_gpu: None,
    };
    let cfg = VerifyConfig::all_domains(SolverMode::Dual);

    // 1. `laneid == 0` in a 128-thread (4-warp) CTA admits 4 threads -> ElectOneUnique MUST FAIL!
    let ptx_bad_elect = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k(.param .u64 x, .param .u64 y, .param .u32 n_rows)
{
    .reg .pred %p<2>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<4>;
    .shared .align 16 .b64 mbar[1];
    ld.param.u64 %rd0, [x];
    ld.param.u64 %rd1, [y];
    ld.param.u32 %r0, [n_rows];
    mov.u32 %r1, %ctaid.x;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra L_DONE;
    mov.u32 %r2, %laneid;
    setp.ne.u32 %p1, %r2, 0;
    @%p1 bra L_AFTER;
    mbarrier.init.shared::cta.b64 [mbar], 1;
    fence.mbarrier_init.release.cluster;
L_AFTER:
    bar.sync 0;
    mov.u32 %r3, %tid.x;
    mul.wide.u32 %rd5, %r1, 512;
    mad.wide.u32 %rd2, %r3, 4, %rd5;
    add.u64 %rd3, %rd0, %rd2;
    add.u64 %rd4, %rd1, %rd2;
    ld.global.f32 %f0, [%rd3];
    mul.f32 %f1, %f0, 0f40000000;
    st.global.f32 [%rd4], %f1;
L_DONE:
    ret;
}
"#;
    let rep_e = verify_ptx(ptx_bad_elect, &spec, &launch, &cfg);
    assert_eq!(rep_e.verdict, Verdict::Fail);
    let diag_e = rep_e
        .failures
        .iter()
        .find(|f| f.domain == Domain::Sync && f.code == "ElectOneUnique")
        .expect("expected ElectOneUnique counterexample");
    assert!(!diag_e.witness.is_empty());

    // 2. Two threads writing overlapping shared-memory slot (`laneid * 4` in 128-thread CTA) -> SharedWriteDisjoint MUST FAIL!
    let ptx_overlap = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k(.param .u64 x, .param .u64 y, .param .u32 n_rows)
{
    .reg .pred %p<2>;
    .reg .b32 %r<6>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<4>;
    .shared .align 16 .b32 buf[128];
    ld.param.u64 %rd0, [x];
    ld.param.u64 %rd1, [y];
    ld.param.u32 %r0, [n_rows];
    mov.u32 %r1, %ctaid.x;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra L_DONE;
    mov.u32 %r2, %laneid;
    mul.lo.u32 %r3, %r2, 4;
    mov.u32 %r4, buf;
    add.u32 %r5, %r4, %r3;
    mov.u32 %r3, %tid.x;
    mul.wide.u32 %rd5, %r1, 512;
    mad.wide.u32 %rd2, %r3, 4, %rd5;
    add.u64 %rd3, %rd0, %rd2;
    add.u64 %rd4, %rd1, %rd2;
    ld.global.f32 %f0, [%rd3];
    st.shared.f32 [%r5], %f0;
    bar.sync 0;
    ld.shared.f32 %f1, [%r5];
    mul.f32 %f2, %f1, 0f40000000;
    st.global.f32 [%rd4], %f2;
L_DONE:
    ret;
}
"#;
    let rep_o = verify_ptx(ptx_overlap, &spec, &launch, &cfg);
    assert_eq!(rep_o.verdict, Verdict::Fail);
    let diag_o = rep_o
        .failures
        .iter()
        .find(|f| f.domain == Domain::Memory && f.code == "SharedWriteDisjoint")
        .expect("expected SharedWriteDisjoint counterexample");
    assert!(!diag_o.witness.is_empty());
}

#[test]
fn symbolic_functional_verifier_fails_closed_on_wrong_const_dead_compute_swap_and_opaque_loop() {
    let mut dims = BTreeMap::new();
    dims.insert(
        "rows".to_string(),
        DimBound {
            min: Some(1),
            max: Some(64),
            eq: None,
            multiple_of: None,
        },
    );
    let scale_spec = OpSpec {
        op_name: "scale_two".to_string(),
        dims: dims.clone(),
        params: vec![
            ParamSpec::Buffer {
                name: "x".to_string(),
                dtype: SpecDType::F32,
                shape: vec!["rows".to_string(), "32".to_string()],
                access: BufferAccess::In,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: None,
                tolerance: None,
            },
            ParamSpec::Buffer {
                name: "y".to_string(),
                dtype: SpecDType::F32,
                shape: vec!["rows".to_string(), "32".to_string()],
                access: BufferAccess::Out,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: None,
                tolerance: None,
            },
            ParamSpec::Scalar {
                name: "n_rows".to_string(),
                dtype: SpecDType::U32,
                binds_dim: Some("rows".to_string()),
                positive: true,
                value_range: None,
            },
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: None,
        },
        math: vec![TensorNode::Pointwise {
            out: "y".to_string(),
            func: PointwiseOp::Scale,
            inputs: vec!["x".to_string()],
            const_f64: Some(2.0),
        }],
    };
    let launch = LaunchBinding {
        entry: "k".to_string(),
        target_sm: "sm_120a".to_string(),
        cuda_minor_version: 0,
        block: [32, 1, 1],
        grid: ["rows".to_string(), "1".to_string(), "1".to_string()],
        static_smem_bytes: 0,
        dynamic_smem_bytes: 0,
        max_smem_limit: 49_152,
        cluster_ctas: 1,
        non_portable_cluster_optin: false,
        pdl: false,
        pdl_dependent: Vec::new(),
        arg_map: Vec::new(),
        tensor_maps: BTreeMap::new(),
        multi_gpu: None,
    };
    let cfg_all = VerifyConfig::all_domains(SolverMode::Dual);
    let cfg_safety = VerifyConfig::safety_only(SolverMode::Dual);

    // 1. Wrong constant: multiplies by 3.0 (0f40400000) instead of 2.0 (0f40000000).
    let ptx_wrong_const = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k(.param .u64 x, .param .u64 y, .param .u32 n_rows)
{
    .reg .pred %p<2>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<4>;
    ld.param.u64 %rd0, [x];
    ld.param.u64 %rd1, [y];
    ld.param.u32 %r0, [n_rows];
    mov.u32 %r1, %ctaid.x;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra L_DONE;
    mov.u32 %r2, %tid.x;
    mul.wide.u32 %rd5, %r1, 128;
    mad.wide.u32 %rd2, %r2, 4, %rd5;
    add.u64 %rd3, %rd0, %rd2;
    add.u64 %rd4, %rd1, %rd2;
    ld.global.f32 %f0, [%rd3];
    mul.f32 %f1, %f0, 0f40400000;
    st.global.f32 [%rd4], %f1;
L_DONE:
    ret;
}
"#;
    let rep_wc = verify_ptx(ptx_wrong_const, &scale_spec, &launch, &cfg_all);
    assert_eq!(rep_wc.verdict, Verdict::Fail);
    assert!(
        rep_wc
            .failures
            .iter()
            .any(|f| f.domain == Domain::Functional && f.code == "StoredExprMismatch"),
        "expected StoredExprMismatch for wrong constant, got: {:#?}",
        rep_wc.failures
    );

    // 2. Dead compute: computes x * 2.0 into %f1, then stores raw %f0 into y.
    let ptx_dead_compute = ptx_wrong_const
        .replace(
            "mul.f32 %f1, %f0, 0f40400000;",
            "mul.f32 %f1, %f0, 0f40000000;",
        )
        .replace("st.global.f32 [%rd4], %f1;", "st.global.f32 [%rd4], %f0;");
    let rep_dc = verify_ptx(&ptx_dead_compute, &scale_spec, &launch, &cfg_all);
    assert_eq!(rep_dc.verdict, Verdict::Fail);
    assert!(
        rep_dc
            .failures
            .iter()
            .any(|f| f.domain == Domain::Functional && f.code == "StoredExprMismatch"),
        "expected StoredExprMismatch for dead compute, got: {:#?}",
        rep_dc.failures
    );

    // 3. Swapped non-commutative operands: spec requires `a - b`, PTX computes `b - a`.
    let sub_spec = OpSpec {
        op_name: "sub_ab".to_string(),
        dims,
        params: vec![
            ParamSpec::Buffer {
                name: "a".to_string(),
                dtype: SpecDType::F32,
                shape: vec!["rows".to_string(), "32".to_string()],
                access: BufferAccess::In,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: None,
                tolerance: None,
            },
            ParamSpec::Buffer {
                name: "b".to_string(),
                dtype: SpecDType::F32,
                shape: vec!["rows".to_string(), "32".to_string()],
                access: BufferAccess::In,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: None,
                tolerance: None,
            },
            ParamSpec::Buffer {
                name: "y".to_string(),
                dtype: SpecDType::F32,
                shape: vec!["rows".to_string(), "32".to_string()],
                access: BufferAccess::Out,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: None,
                tolerance: None,
            },
            ParamSpec::Scalar {
                name: "n_rows".to_string(),
                dtype: SpecDType::U32,
                binds_dim: Some("rows".to_string()),
                positive: true,
                value_range: None,
            },
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: None,
        },
        math: vec![TensorNode::Pointwise {
            out: "y".to_string(),
            func: PointwiseOp::Sub,
            inputs: vec!["a".to_string(), "b".to_string()],
            const_f64: None,
        }],
    };
    let ptx_sub_clean = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k(.param .u64 a, .param .u64 b, .param .u64 y, .param .u32 n_rows)
{
    .reg .pred %p<2>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<10>;
    .reg .f32 %f<4>;
    ld.param.u64 %rd0, [a];
    ld.param.u64 %rd1, [b];
    ld.param.u64 %rd2, [y];
    ld.param.u32 %r0, [n_rows];
    mov.u32 %r1, %ctaid.x;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra L_DONE;
    mov.u32 %r2, %tid.x;
    mul.wide.u32 %rd5, %r1, 128;
    mad.wide.u32 %rd3, %r2, 4, %rd5;
    add.u64 %rd4, %rd0, %rd3;
    add.u64 %rd6, %rd1, %rd3;
    add.u64 %rd7, %rd2, %rd3;
    ld.global.f32 %f0, [%rd4];
    ld.global.f32 %f1, [%rd6];
    sub.f32 %f2, %f0, %f1;
    st.global.f32 [%rd7], %f2;
L_DONE:
    ret;
}
"#;
    assert_eq!(
        verify_ptx(ptx_sub_clean, &sub_spec, &launch, &cfg_all).verdict,
        Verdict::Pass
    );
    let ptx_sub_swapped = ptx_sub_clean.replace("sub.f32 %f2, %f0, %f1;", "sub.f32 %f2, %f1, %f0;");
    let rep_sw = verify_ptx(&ptx_sub_swapped, &sub_spec, &launch, &cfg_all);
    assert_eq!(rep_sw.verdict, Verdict::Fail);
    assert!(
        rep_sw
            .failures
            .iter()
            .any(|f| f.domain == Domain::Functional && f.code == "StoredExprMismatch"),
        "expected StoredExprMismatch for swapped sub operands, got: {:#?}",
        rep_sw.failures
    );

    // 4. Opaque loop recurrence: MUST return `Inconclusive` under `all_domains`, NEVER false `Pass`,
    //    while passing safety domains under `safety_only`.
    let ptx_opaque_loop = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k(.param .u64 x, .param .u64 y, .param .u32 n_rows)
{
    .reg .pred %p<4>;
    .reg .b32 %r<6>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<4>;
    ld.param.u64 %rd0, [x];
    ld.param.u64 %rd1, [y];
    ld.param.u32 %r0, [n_rows];
    mov.u32 %r1, %ctaid.x;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra L_DONE;
    mov.u32 %r2, %tid.x;
    mul.wide.u32 %rd5, %r1, 128;
    mad.wide.u32 %rd2, %r2, 4, %rd5;
    add.u64 %rd3, %rd0, %rd2;
    add.u64 %rd4, %rd1, %rd2;
    ld.global.f32 %f0, [%rd3];
    mov.u32 %r3, 0;
L_LOOP:
    setp.ge.u32 %p1, %r3, 4;
    @%p1 bra L_AFTER;
    fma.rn.f32 %f0, %f0, 0f3fc00000, 0f3e800000;
    add.u32 %r3, %r3, 1;
    bra L_LOOP;
L_AFTER:
    st.global.f32 [%rd4], %f0;
L_DONE:
    ret;
}
"#;
    let rep_op_all = verify_ptx(ptx_opaque_loop, &scale_spec, &launch, &cfg_all);
    assert_eq!(
        rep_op_all.verdict,
        Verdict::Inconclusive,
        "opaque loop recurrence must fail closed as Inconclusive, got: {:#?}",
        rep_op_all
    );
    let rep_op_safe = verify_ptx(ptx_opaque_loop, &scale_spec, &launch, &cfg_safety);
    assert_eq!(
        rep_op_safe.verdict,
        Verdict::Pass,
        "opaque loop should still pass safety_only domains: {:#?}",
        rep_op_safe.failures
    );
}

fn base_scale_spec_and_launch(cols: u32, mode: NumericsMode) -> (OpSpec, LaunchBinding) {
    let mut dims = BTreeMap::new();
    dims.insert(
        "rows".to_string(),
        DimBound {
            min: Some(1),
            max: Some(64),
            eq: None,
            multiple_of: None,
        },
    );
    let spec = OpSpec {
        op_name: "scale_reg".to_string(),
        dims,
        params: vec![
            ParamSpec::Buffer {
                name: "x".to_string(),
                dtype: SpecDType::F32,
                shape: vec!["rows".to_string(), cols.to_string()],
                access: BufferAccess::In,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: None,
                tolerance: None,
            },
            ParamSpec::Buffer {
                name: "y".to_string(),
                dtype: SpecDType::F32,
                shape: vec!["rows".to_string(), cols.to_string()],
                access: BufferAccess::Out,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: None,
                tolerance: None,
            },
            ParamSpec::Scalar {
                name: "n_rows".to_string(),
                dtype: SpecDType::U32,
                binds_dim: Some("rows".to_string()),
                positive: true,
                value_range: None,
            },
        ],
        numerics: NumericsPolicy {
            mode,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: None,
        },
        math: vec![TensorNode::Pointwise {
            out: "y".to_string(),
            func: PointwiseOp::Scale,
            inputs: vec!["x".to_string()],
            const_f64: Some(2.0),
        }],
    };
    let launch = LaunchBinding {
        entry: "k".to_string(),
        target_sm: "sm_120a".to_string(),
        cuda_minor_version: 0,
        block: [cols, 1, 1],
        grid: ["rows".to_string(), "1".to_string(), "1".to_string()],
        static_smem_bytes: 0,
        dynamic_smem_bytes: 0,
        max_smem_limit: 49_152,
        cluster_ctas: 1,
        non_portable_cluster_optin: false,
        pdl: false,
        pdl_dependent: Vec::new(),
        arg_map: Vec::new(),
        tensor_maps: BTreeMap::new(),
        multi_gpu: None,
    };
    (spec, launch)
}

#[test]
fn spec_validation_rejects_unsatisfiable_and_unbounded_dims() {
    let bad_bounds = [
        DimBound {
            min: Some(10),
            max: Some(5),
            eq: None,
            multiple_of: None,
        },
        DimBound {
            min: Some(1),
            max: Some(3),
            eq: None,
            multiple_of: Some(4),
        },
        DimBound {
            min: Some(8),
            max: Some(16),
            eq: Some(4),
            multiple_of: None,
        },
        DimBound {
            min: None,
            max: None,
            eq: Some(7),
            multiple_of: Some(4),
        },
        DimBound {
            min: Some(1),
            max: Some(32),
            eq: None,
            multiple_of: Some(0),
        },
        DimBound {
            min: Some(1),
            max: Some((1u64 << 48) + 1),
            eq: None,
            multiple_of: None,
        },
    ];
    for (idx, bound) in bad_bounds.into_iter().enumerate() {
        let (mut spec, _) = base_scale_spec_and_launch(32, NumericsMode::ExactAlgebraic);
        spec.dims.insert("rows".to_string(), bound);
        assert!(
            spec.validate().is_err(),
            "expected OpSpec::validate() to reject invalid DimBound case #{idx}"
        );
    }
}

#[test]
fn memory_rejects_zero_byte_extern_shared_and_negative_u32_offset_with_witness() {
    let (spec, mut launch) = base_scale_spec_and_launch(32, NumericsMode::ExactAlgebraic);
    let cfg = VerifyConfig::all_domains(SolverMode::Dual);

    // 1. `.extern .shared` accessed when `dynamic_smem_bytes == 0` MUST fail `SharedInBounds`.
    let ptx_dyn = r#"
.version 8.7
.target sm_120a
.address_size 64
.extern .shared .align 16 .b8 dyn_buf[];
.visible .entry k(.param .u64 x, .param .u64 y, .param .u32 n_rows)
{
    .reg .pred %p<2>;
    .reg .b32 %r<6>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<4>;
    ld.param.u64 %rd0, [x];
    ld.param.u64 %rd1, [y];
    ld.param.u32 %r0, [n_rows];
    mov.u32 %r1, %ctaid.x;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra L_DONE;
    mov.u32 %r2, %tid.x;
    mul.wide.u32 %rd5, %r1, 128;
    mad.wide.u32 %rd2, %r2, 4, %rd5;
    add.u64 %rd3, %rd0, %rd2;
    add.u64 %rd4, %rd1, %rd2;
    ld.global.f32 %f0, [%rd3];
    mov.u32 %r3, dyn_buf;
    mul.lo.u32 %r4, %r2, 4;
    add.u32 %r5, %r3, %r4;
    st.shared.f32 [%r5], %f0;
    bar.sync 0;
    ld.shared.f32 %f1, [%r5];
    mul.f32 %f2, %f1, 0f40000000;
    st.global.f32 [%rd4], %f2;
L_DONE:
    ret;
}
"#;
    launch.dynamic_smem_bytes = 0;
    let rep_zero = verify_ptx(ptx_dyn, &spec, &launch, &cfg);
    assert_eq!(rep_zero.verdict, Verdict::Fail);
    assert!(
        rep_zero
            .failures
            .iter()
            .any(|f| f.domain == Domain::Memory && f.code == "SharedInBounds"),
        "expected SharedInBounds on 0-byte extern shared, got: {:#?}",
        rep_zero.failures
    );

    // With sufficient `dynamic_smem_bytes == 128`, the exact same `.extern .shared` kernel PASSES!
    launch.dynamic_smem_bytes = 128;
    let rep_ok = verify_ptx(ptx_dyn, &spec, &launch, &cfg);
    assert_eq!(
        rep_ok.verdict,
        Verdict::Pass,
        "extern shared with 128 bytes should pass, got: {:#?}",
        rep_ok.failures
    );

    // 2. Negative 32-bit byte offset (`tid.x - 1`) wrapped through `u32` MUST fail `U32OffsetNoOverflow` with witness!
    launch.dynamic_smem_bytes = 0;
    let ptx_neg = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k(.param .u64 x, .param .u64 y, .param .u32 n_rows)
{
    .reg .pred %p<2>;
    .reg .b32 %r<6>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<4>;
    ld.param.u64 %rd0, [x];
    ld.param.u64 %rd1, [y];
    ld.param.u32 %r0, [n_rows];
    mov.u32 %r1, %ctaid.x;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra L_DONE;
    mov.u32 %r2, %tid.x;
    sub.s32 %r3, %r2, 1;
    mul.lo.s32 %r4, %r3, 4;
    cvt.s64.s32 %rd2, %r4;
    add.u64 %rd3, %rd0, %rd2;
    add.u64 %rd4, %rd1, %rd2;
    ld.global.f32 %f0, [%rd3];
    mul.f32 %f1, %f0, 0f40000000;
    st.global.f32 [%rd4], %f1;
L_DONE:
    ret;
}
"#;
    let rep_neg = verify_ptx(ptx_neg, &spec, &launch, &cfg);
    assert_eq!(rep_neg.verdict, Verdict::Fail);
    let neg_diag = rep_neg
        .failures
        .iter()
        .find(|f| f.domain == Domain::Memory && f.code == "U32OffsetNoOverflow")
        .expect("expected U32OffsetNoOverflow on negative u32 offset");
    assert!(
        !neg_diag.witness.is_empty(),
        "expected non-empty witness for negative u32 offset"
    );
}

#[test]
fn pairwise_shared_and_cross_cta_cluster_races_fail_with_witnesses() {
    let (spec, mut launch) = base_scale_spec_and_launch(32, NumericsMode::ExactAlgebraic);
    let cfg = VerifyConfig::safety_only(SolverMode::Dual);

    // 1. Two distinct `st.shared` writes in one barrier phase: tid 0 writes [buf+0], tid 1 writes [buf+0].
    launch.static_smem_bytes = 128;
    let ptx_two_st = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k(.param .u64 x, .param .u64 y, .param .u32 n_rows)
{
    .reg .pred %p<4>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<4>;
    .shared .align 16 .b32 buf[32];
    ld.param.u64 %rd0, [x];
    ld.param.u64 %rd1, [y];
    ld.param.u32 %r0, [n_rows];
    mov.u32 %r1, %ctaid.x;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra L_DONE;
    mov.u32 %r2, %tid.x;
    mul.wide.u32 %rd5, %r1, 128;
    mad.wide.u32 %rd2, %r2, 4, %rd5;
    add.u64 %rd3, %rd0, %rd2;
    add.u64 %rd4, %rd1, %rd2;
    ld.global.f32 %f0, [%rd3];
    setp.eq.u32 %p1, %r2, 0;
    @!%p1 bra L_S1;
    st.shared.f32 [buf], %f0;
L_S1:
    setp.eq.u32 %p2, %r2, 1;
    @!%p2 bra L_S2;
    st.shared.f32 [buf], %f0;
L_S2:
    bar.sync 0;
    mul.f32 %f1, %f0, 0f40000000;
    st.global.f32 [%rd4], %f1;
L_DONE:
    ret;
}
"#;
    let rep_two = verify_ptx(ptx_two_st, &spec, &launch, &cfg);
    assert_eq!(rep_two.verdict, Verdict::Fail);
    let diag_two = rep_two
        .failures
        .iter()
        .find(|f| f.domain == Domain::Memory && f.code == "SharedWriteDisjoint")
        .expect("expected pairwise SharedWriteDisjoint across two st.shared sites");
    assert!(!diag_two.witness.is_empty());

    // 2. Two overlapping uncommitted `cp.async` writes in the same thread -> self-WAW SharedWriteDisjoint!
    let ptx_self_waw = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k(.param .u64 x, .param .u64 y, .param .u32 n_rows)
{
    .reg .pred %p<2>;
    .reg .b32 %r<6>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<4>;
    .shared .align 16 .b32 buf[32];
    ld.param.u64 %rd0, [x];
    ld.param.u64 %rd1, [y];
    ld.param.u32 %r0, [n_rows];
    mov.u32 %r1, %ctaid.x;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra L_DONE;
    mov.u32 %r2, %tid.x;
    mul.wide.u32 %rd5, %r1, 128;
    mad.wide.u32 %rd2, %r2, 4, %rd5;
    add.u64 %rd3, %rd0, %rd2;
    add.u64 %rd4, %rd1, %rd2;
    ld.global.f32 %f0, [%rd3];
    mov.u32 %r3, buf;
    mul.lo.u32 %r4, %r2, 4;
    add.u32 %r5, %r3, %r4;
    cp.async.ca.shared.global [%r5], [%rd3], 4;
    cp.async.ca.shared.global [%r5], [%rd3], 4;
    cp.async.commit_group;
    cp.async.wait_group 0;
    bar.sync 0;
    mul.f32 %f1, %f0, 0f40000000;
    st.global.f32 [%rd4], %f1;
L_DONE:
    ret;
}
"#;
    let rep_waw = verify_ptx(ptx_self_waw, &spec, &launch, &cfg);
    assert_eq!(rep_waw.verdict, Verdict::Fail);
    assert!(
        rep_waw
            .failures
            .iter()
            .any(|f| f.code == "SharedWriteDisjoint" && !f.witness.is_empty()),
        "expected self-WAW SharedWriteDisjoint with witness, got: {:#?}",
        rep_waw.failures
    );

    // 3. Cross-CTA ClusterStoreAsync race: `cluster_ctas == 2`, both ranks write `[buf]` at offset 0.
    launch.cluster_ctas = 2;
    launch.static_smem_bytes = 128;
    let ptx_cluster_race = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k(.param .u64 x, .param .u64 y, .param .u32 n_rows)
{
    .reg .pred %p<4>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<4>;
    .shared .align 16 .b64 mbar[1];
    .shared .align 16 .b8 buf[64];
    ld.param.u64 %rd0, [x];
    ld.param.u64 %rd1, [y];
    ld.param.u32 %r0, [n_rows];
    mov.u32 %r1, %ctaid.x;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra L_DONE;
    mov.u32 %r2, %tid.x;
    mul.wide.u32 %rd5, %r1, 128;
    mad.wide.u32 %rd2, %r2, 4, %rd5;
    add.u64 %rd3, %rd0, %rd2;
    add.u64 %rd4, %rd1, %rd2;
    ld.global.f32 %f0, [%rd3];
    setp.ne.u32 %p1, %r2, 0;
    @%p1 bra L_AFTER_INIT;
    mbarrier.init.shared::cta.b64 [mbar], 1;
    fence.mbarrier_init.release.cluster;
L_AFTER_INIT:
    bar.sync 0;
    @%p1 bra L_AFTER_TX;
    mbarrier.arrive.expect_tx.shared::cta.b64 _, [mbar], 16;
    st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [buf], {%f0, %f0, %f0, %f0}, [mbar];
L_AFTER_TX:
L_WAIT:
    mbarrier.try_wait.parity.shared::cta.b64 %p2, [mbar], 0;
    @!%p2 bra L_WAIT;
    bar.sync 0;
    mul.f32 %f1, %f0, 0f40000000;
    st.global.f32 [%rd4], %f1;
L_DONE:
    ret;
}
"#;
    let rep_cl = verify_ptx(ptx_cluster_race, &spec, &launch, &cfg);
    assert_eq!(rep_cl.verdict, Verdict::Fail);
    let diag_cl = rep_cl
        .failures
        .iter()
        .find(|f| f.domain == Domain::Memory && f.code == "SharedWriteDisjoint")
        .expect("expected cross-CTA SharedWriteDisjoint");
    assert_ne!(
        diag_cl.witness.get("cluster_ctarank"),
        diag_cl.witness.get("cluster_ctarank#t2"),
        "expected distinct cluster ranks in cross-CTA witness: {:?}",
        diag_cl.witness
    );
}

#[test]
fn cfg_numerics_rejects_branch_guard_loop_hex_and_underflow_hazards() {
    let (spec_alg, launch) = base_scale_spec_and_launch(32, NumericsMode::ExactAlgebraic);
    let (spec_bit, _) = base_scale_spec_and_launch(32, NumericsMode::ExactBitwise);
    let cfg_num = VerifyConfig {
        solver_mode: SolverMode::Dual,
        required_domains: BTreeSet::from([Domain::Numerics]),
        timeout_ms: 10_000,
        extern_transports: BTreeMap::new(),
    };

    let wrap_body = |body: &str| {
        format!(
            r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k(.param .u64 x, .param .u64 y, .param .u32 n_rows)
{{
    .reg .pred %p<4>;
    .reg .b32 %r<6>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<8>;
    ld.param.u64 %rd0, [x];
    ld.param.u64 %rd1, [y];
    ld.param.u32 %r0, [n_rows];
    mov.u32 %r1, %ctaid.x;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra L_DONE;
    mov.u32 %r2, %tid.x;
    mul.wide.u32 %rd5, %r1, 128;
    mad.wide.u32 %rd2, %r2, 4, %rd5;
    add.u64 %rd3, %rd0, %rd2;
    add.u64 %rd4, %rd1, %rd2;
    ld.global.f32 %f0, [%rd3];
{body}
    st.global.f32 [%rd4], %f2;
L_DONE:
    ret;
}}
"#
        )
    };

    // 1. Branch sets divisor to 0.0 on one arm.
    let ptx_branch = wrap_body(
        "    mov.f32 %f1, 0f3f800000;\n    setp.lt.u32 %p1, %r2, 16;\n    @!%p1 bra L_ZERO;\n    bra L_JOIN;\nL_ZERO:\n    mov.f32 %f1, 0f00000000;\nL_JOIN:\n    div.rn.f32 %f2, %f0, %f1;",
    );
    let r1 = verify_ptx(&ptx_branch, &spec_alg, &launch, &cfg_num);
    assert!(
        r1.failures
            .iter()
            .any(|f| f.code == "UnguardedFloatDivision")
    );

    // 2. `@%p` guarded write leaves previous 0.0 live.
    let ptx_pred = wrap_body(
        "    mov.f32 %f1, 0f00000000;\n    setp.lt.u32 %p1, %r2, 16;\n    @%p1 mov.f32 %f1, 0f3f800000;\n    div.rn.f32 %f2, %f0, %f1;",
    );
    let r2 = verify_ptx(&ptx_pred, &spec_alg, &launch, &cfg_num);
    assert!(
        r2.failures
            .iter()
            .any(|f| f.code == "UnguardedFloatDivision")
    );

    // 3. Loop back-edge clobbers divisor to 0.0 at latch.
    let ptx_loop = wrap_body(
        "    mov.f32 %f1, 0f3f800000;\n    mov.u32 %r3, 0;\nL_L:\n    setp.ge.u32 %p1, %r3, 2;\n    @%p1 bra L_END;\n    div.rn.f32 %f2, %f0, %f1;\n    mov.f32 %f1, 0f00000000;\n    add.u32 %r3, %r3, 1;\n    bra L_L;\nL_END:",
    );
    let r3 = verify_ptx(&ptx_loop, &spec_alg, &launch, &cfg_num);
    assert!(
        r3.failures
            .iter()
            .any(|f| f.code == "UnguardedFloatDivision")
    );

    // 4. Raw integer bit patterns `-0.0` (`0x80000000`) and `NaN` (`0x7fc00000`).
    let ptx_neg0 = wrap_body("    mov.b32 %f1, 2147483648;\n    rcp.approx.f32 %f2, %f1;");
    assert!(
        verify_ptx(&ptx_neg0, &spec_alg, &launch, &cfg_num)
            .failures
            .iter()
            .any(|f| f.code == "UnguardedFloatDivision")
    );
    let ptx_nan = wrap_body("    mov.b32 %f1, 2143289344;\n    rcp.approx.f32 %f2, %f1;");
    assert!(
        verify_ptx(&ptx_nan, &spec_alg, &launch, &cfg_num)
            .failures
            .iter()
            .any(|f| f.code == "UnguardedFloatDivision")
    );

    // 5. `ex2(-1000.0)` underflows to 0.0 -> `rcp` must fail!
    let ptx_ex2 = wrap_body(
        "    mov.f32 %f3, 0fc47a0000;\n    ex2.approx.f32 %f1, %f3;\n    rcp.approx.f32 %f2, %f1;",
    );
    assert!(
        verify_ptx(&ptx_ex2, &spec_alg, &launch, &cfg_num)
            .failures
            .iter()
            .any(|f| f.code == "UnguardedFloatDivision")
    );

    // 6. `rcp(rcp(x*x + 1e-6))`: `x*x` can overflow to `+Inf`, first `rcp` produces `0.0`, second `rcp` traps!
    let ptx_dbl_rcp = wrap_body(
        "    mul.f32 %f3, %f0, %f0;\n    add.f32 %f4, %f3, 0f358637bd;\n    rcp.approx.f32 %f5, %f4;\n    rcp.approx.f32 %f2, %f5;",
    );
    assert!(
        verify_ptx(&ptx_dbl_rcp, &spec_alg, &launch, &cfg_num)
            .failures
            .iter()
            .any(|f| f.code == "UnguardedFloatDivision")
    );

    // 7. `.approx` under `NumericsMode::ExactBitwise` MUST fail `ApproxInstructionInExactBitwise`!
    let ptx_approx = wrap_body("    rsqrt.approx.f32 %f2, 0f3f800000;");
    assert!(
        verify_ptx(&ptx_approx, &spec_bit, &launch, &cfg_num)
            .failures
            .iter()
            .any(|f| f.code == "ApproxInstructionInExactBitwise")
    );
}

#[test]
fn functional_rejects_partial_store_lane_corrupt_incomplete_shfl_and_bad_softmax() {
    let (spec_scale, launch32) = base_scale_spec_and_launch(32, NumericsMode::ExactAlgebraic);
    let cfg_all = VerifyConfig::all_domains(SolverMode::Dual);

    // 1. `@%p` partial-thread store (`tid.x == 0` only) fails functional verification!
    let ptx_partial_store = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k(.param .u64 x, .param .u64 y, .param .u32 n_rows)
{
    .reg .pred %p<3>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<4>;
    ld.param.u64 %rd0, [x];
    ld.param.u64 %rd1, [y];
    ld.param.u32 %r0, [n_rows];
    mov.u32 %r1, %ctaid.x;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra L_DONE;
    mov.u32 %r2, %tid.x;
    mul.wide.u32 %rd5, %r1, 128;
    mad.wide.u32 %rd2, %r2, 4, %rd5;
    add.u64 %rd3, %rd0, %rd2;
    add.u64 %rd4, %rd1, %rd2;
    ld.global.f32 %f0, [%rd3];
    mul.f32 %f1, %f0, 0f40000000;
    setp.eq.u32 %p1, %r2, 0;
    @%p1 st.global.f32 [%rd4], %f1;
L_DONE:
    ret;
}
"#;
    assert_ne!(
        verify_ptx(ptx_partial_store, &spec_scale, &launch32, &cfg_all).verdict,
        Verdict::Pass
    );

    // 2. `selp` zeroing one branch fails `StoredExprMismatch`.
    let ptx_selp = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k(.param .u64 x, .param .u64 y, .param .u32 n_rows)
{
    .reg .pred %p<3>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<4>;
    ld.param.u64 %rd0, [x];
    ld.param.u64 %rd1, [y];
    ld.param.u32 %r0, [n_rows];
    mov.u32 %r1, %ctaid.x;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra L_DONE;
    mov.u32 %r2, %tid.x;
    mul.wide.u32 %rd5, %r1, 128;
    mad.wide.u32 %rd2, %r2, 4, %rd5;
    add.u64 %rd3, %rd0, %rd2;
    add.u64 %rd4, %rd1, %rd2;
    ld.global.f32 %f0, [%rd3];
    mul.f32 %f1, %f0, 0f40000000;
    setp.lt.u32 %p1, %r2, 16;
    selp.f32 %f2, %f1, 0f00000000, %p1;
    st.global.f32 [%rd4], %f2;
L_DONE:
    ret;
}
"#;
    let r_selp = verify_ptx(ptx_selp, &spec_scale, &launch32, &cfg_all);
    assert_eq!(r_selp.verdict, Verdict::Fail);
    assert!(
        r_selp
            .failures
            .iter()
            .any(|f| f.code == "StoredExprMismatch")
    );

    // 3. `0.0` vs `1e-6` constant scale fails `StoredExprMismatch` (no loose absolute tolerance around zero!).
    let mut spec_zero = spec_scale.clone();
    spec_zero.math = vec![TensorNode::Pointwise {
        out: "y".to_string(),
        func: PointwiseOp::Scale,
        inputs: vec!["x".to_string()],
        const_f64: Some(0.0),
    }];
    let ptx_eps = ptx_selp
        .replace(
            "mul.f32 %f1, %f0, 0f40000000;",
            "mul.f32 %f1, %f0, 0f358637bd;",
        )
        .replace(
            "setp.lt.u32 %p1, %r2, 16;\n    selp.f32 %f2, %f1, 0f00000000, %p1;",
            "mov.f32 %f2, %f1;",
        );
    let r_zero = verify_ptx(&ptx_eps, &spec_zero, &launch32, &cfg_all);
    assert_eq!(r_zero.verdict, Verdict::Fail);
    assert!(
        r_zero
            .failures
            .iter()
            .any(|f| f.code == "StoredExprMismatch")
    );

    // 4. Single-step `shfl` (`d = 1` only) on 32-element reduction fails `StoredExprMismatch`!
    let mut dims_r = BTreeMap::new();
    dims_r.insert(
        "rows".to_string(),
        DimBound {
            min: Some(1),
            max: Some(32),
            eq: None,
            multiple_of: None,
        },
    );
    let spec_red = OpSpec {
        op_name: "red32".to_string(),
        dims: dims_r,
        params: vec![
            ParamSpec::Buffer {
                name: "x".to_string(),
                dtype: SpecDType::F32,
                shape: vec!["rows".to_string(), "32".to_string()],
                access: BufferAccess::In,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: None,
                tolerance: None,
            },
            ParamSpec::Buffer {
                name: "y".to_string(),
                dtype: SpecDType::F32,
                shape: vec!["rows".to_string(), "1".to_string()],
                access: BufferAccess::Out,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: None,
                tolerance: None,
            },
            ParamSpec::Scalar {
                name: "n_rows".to_string(),
                dtype: SpecDType::U32,
                binds_dim: Some("rows".to_string()),
                positive: true,
                value_range: None,
            },
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: None,
        },
        math: vec![TensorNode::Reduce {
            out: "y".to_string(),
            input: "x".to_string(),
            kind: ReduceKind::Sum,
            eps: None,
            axis: None,
            keepdims: false,
        }],
    };
    let ptx_one_shfl = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k(.param .u64 x, .param .u64 y, .param .u32 n_rows)
{
    .reg .pred %p<3>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<4>;
    ld.param.u64 %rd0, [x];
    ld.param.u64 %rd1, [y];
    ld.param.u32 %r0, [n_rows];
    mov.u32 %r1, %ctaid.x;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra L_DONE;
    mov.u32 %r2, %tid.x;
    mul.wide.u32 %rd5, %r1, 128;
    mad.wide.u32 %rd2, %r2, 4, %rd5;
    add.u64 %rd3, %rd0, %rd2;
    ld.global.f32 %f0, [%rd3];
    shfl.sync.bfly.b32 %f1, %f0, 1, 31, 0xffffffff;
    add.f32 %f0, %f0, %f1;
    setp.ne.u32 %p1, %r2, 0;
    @%p1 bra L_DONE;
    mul.wide.u32 %rd6, %r1, 4;
    add.u64 %rd4, %rd1, %rd6;
    st.global.f32 [%rd4], %f0;
L_DONE:
    ret;
}
"#;
    let r_shfl = verify_ptx(ptx_one_shfl, &spec_red, &launch32, &cfg_all);
    assert_eq!(r_shfl.verdict, Verdict::Fail);
    assert!(
        r_shfl
            .failures
            .iter()
            .any(|f| f.code == "StoredExprMismatch")
    );

    // 5. Vector `st.global.v2.f32` corrupting lane 1 fails `StoredExprMismatch`!
    let (spec_v2, mut launch_v2) = base_scale_spec_and_launch(64, NumericsMode::ExactAlgebraic);
    launch_v2.block = [32, 1, 1];
    let ptx_v2_bad = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k(.param .u64 x, .param .u64 y, .param .u32 n_rows)
{
    .reg .pred %p<2>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<6>;
    ld.param.u64 %rd0, [x];
    ld.param.u64 %rd1, [y];
    ld.param.u32 %r0, [n_rows];
    mov.u32 %r1, %ctaid.x;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra L_DONE;
    mov.u32 %r2, %tid.x;
    mul.wide.u32 %rd5, %r1, 256;
    mad.wide.u32 %rd2, %r2, 8, %rd5;
    add.u64 %rd3, %rd0, %rd2;
    add.u64 %rd4, %rd1, %rd2;
    ld.global.v2.f32 {%f0, %f1}, [%rd3];
    mul.f32 %f2, %f0, 0f40000000;
    mul.f32 %f3, %f1, 0f40400000;
    st.global.v2.f32 [%rd4], {%f2, %f3};
L_DONE:
    ret;
}
"#;
    let r_v2 = verify_ptx(ptx_v2_bad, &spec_v2, &launch_v2, &cfg_all);
    assert_eq!(r_v2.verdict, Verdict::Fail);
    assert!(r_v2.failures.iter().any(|f| f.code == "StoredExprMismatch"));

    // 6. `launch.arg_map` parameter remapping + `cvt.f32.bf16` widening passes cleanly!
    let mut spec_bf = spec_scale.clone();
    if let ParamSpec::Buffer { dtype, .. } = &mut spec_bf.params[0] {
        *dtype = SpecDType::Bf16;
    }
    let mut launch_map = launch32.clone();
    launch_map.arg_map = vec!["x".to_string(), "y".to_string(), "n_rows".to_string()];
    let ptx_mapped = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k(.param .u64 p_in, .param .u64 p_out, .param .u32 p_n)
{
    .reg .pred %p<2>;
    .reg .b16 %h<2>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<10>;
    .reg .f32 %f<4>;
    ld.param.u64 %rd0, [p_in];
    ld.param.u64 %rd1, [p_out];
    ld.param.u32 %r0, [p_n];
    mov.u32 %r1, %ctaid.x;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra L_DONE;
    mov.u32 %r2, %tid.x;
    mul.wide.u32 %rd5, %r1, 64;
    mad.wide.u32 %rd2, %r2, 2, %rd5;
    add.u64 %rd3, %rd0, %rd2;
    ld.global.b16 %h0, [%rd3];
    cvt.f32.bf16 %f0, %h0;
    mul.f32 %f1, %f0, 0f40000000;
    mul.wide.u32 %rd6, %r1, 128;
    mad.wide.u32 %rd7, %r2, 4, %rd6;
    add.u64 %rd4, %rd1, %rd7;
    st.global.f32 [%rd4], %f1;
L_DONE:
    ret;
}
"#;
    let r_map = verify_ptx(ptx_mapped, &spec_bf, &launch_map, &cfg_all);
    assert_eq!(
        r_map.verdict,
        Verdict::Pass,
        "arg_map + cvt.f32.bf16 widening should pass, got: {:#?}",
        r_map.failures
    );

    // 7. Attention inverted `m_new - m_old` AND missing `* LOG2_E` both fail!
    let swa_dir =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../corpus/adversarial/swa_window_bound");
    let swa_spec =
        OpSpec::from_json_str(&std::fs::read_to_string(swa_dir.join("spec.json")).unwrap())
            .unwrap();
    let swa_launch = LaunchBinding::from_json_str(
        &std::fs::read_to_string(swa_dir.join("launch_clean.json")).unwrap(),
    )
    .unwrap();
    let swa_clean = std::fs::read_to_string(swa_dir.join("clean.ptx")).unwrap();

    let swa_inv_sign = swa_clean.replace("sub.f32 %f8, %f3, %f7;", "sub.f32 %f8, %f7, %f3;");
    let r_inv = verify_ptx(&swa_inv_sign, &swa_spec, &swa_launch, &cfg_all);
    assert_eq!(r_inv.verdict, Verdict::Fail);
    assert!(
        r_inv
            .failures
            .iter()
            .any(|f| f.code == "OnlineSoftmaxRescaleViolation"),
        "expected OnlineSoftmaxRescaleViolation on inverted m_new - m_old, got: {:#?}",
        r_inv.failures
    );

    let swa_no_log2e = swa_clean.replace(
        "mul.f32 %f6, %f6, 0f3eb8aa3b;",
        "mul.f32 %f6, %f6, 0f3e800000;",
    );
    let r_base = verify_ptx(&swa_no_log2e, &swa_spec, &swa_launch, &cfg_all);
    assert_eq!(r_base.verdict, Verdict::Fail);
    assert!(
        r_base
            .failures
            .iter()
            .any(|f| f.code == "AttentionScaleOrBaseMismatch"),
        "expected AttentionScaleOrBaseMismatch on missing log2(e), got: {:#?}",
        r_base.failures
    );
}

fn loop_safety_spec_and_launch(
    bound_min: u64,
    bound_max: u64,
    mult: Option<u64>,
) -> (OpSpec, LaunchBinding) {
    let mut dims = BTreeMap::new();
    dims.insert(
        "rows".to_string(),
        DimBound {
            min: Some(1),
            max: Some(16),
            ..Default::default()
        },
    );
    dims.insert(
        "iters".to_string(),
        DimBound {
            min: Some(bound_min),
            max: Some(bound_max),
            multiple_of: mult,
            ..Default::default()
        },
    );
    let spec = OpSpec {
        op_name: "loop_safety".to_string(),
        dims,
        params: vec![
            ParamSpec::Buffer {
                name: "x".to_string(),
                dtype: SpecDType::F32,
                shape: vec!["rows".to_string(), "32".to_string()],
                access: BufferAccess::In,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: None,
                tolerance: None,
            },
            ParamSpec::Buffer {
                name: "y".to_string(),
                dtype: SpecDType::F32,
                shape: vec!["rows".to_string(), "32".to_string()],
                access: BufferAccess::Out,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: None,
                tolerance: None,
            },
            ParamSpec::Scalar {
                name: "n_rows".to_string(),
                dtype: SpecDType::U32,
                binds_dim: Some("rows".to_string()),
                positive: true,
                value_range: None,
            },
            ParamSpec::Scalar {
                name: "n_iters".to_string(),
                dtype: SpecDType::U32,
                binds_dim: Some("iters".to_string()),
                positive: false,
                value_range: None,
            },
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: None,
        },
        math: vec![TensorNode::Pointwise {
            out: "y".to_string(),
            func: PointwiseOp::Scale,
            inputs: vec!["x".to_string()],
            const_f64: Some(2.0),
        }],
    };
    let launch = LaunchBinding {
        entry: "k".to_string(),
        target_sm: "sm_120a".to_string(),
        cuda_minor_version: 0,
        block: [32, 1, 1],
        grid: ["rows".to_string(), "1".to_string(), "1".to_string()],
        static_smem_bytes: 0,
        dynamic_smem_bytes: 0,
        max_smem_limit: 49152,
        cluster_ctas: 1,
        non_portable_cluster_optin: false,
        pdl: false,
        pdl_dependent: Vec::new(),
        arg_map: Vec::new(),
        tensor_maps: BTreeMap::new(),
        multi_gpu: None,
    };
    (spec, launch)
}

#[test]
fn loop_termination_covers_all_operators_wraparound_and_unproved_loops() {
    let cfg = VerifyConfig::safety_only(SolverMode::Dual);
    let make_loop_ptx = |init_stmt: &str, cmp_stmt: &str, step_stmt: &str| {
        format!(
            r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k(.param .u64 x, .param .u64 y, .param .u32 n_rows, .param .u32 n_iters)
{{
    .reg .pred %p<3>;
    .reg .b32 %r<6>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<4>;
    ld.param.u64 %rd0, [x];
    ld.param.u64 %rd1, [y];
    ld.param.u32 %r0, [n_rows];
    ld.param.u32 %r5, [n_iters];
    mov.u32 %r1, %ctaid.x;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra L_DONE;
    mov.u32 %r2, %tid.x;
    mul.wide.u32 %rd5, %r1, 128;
    mad.wide.u32 %rd2, %r2, 4, %rd5;
    add.u64 %rd3, %rd0, %rd2;
    ld.global.f32 %f0, [%rd3];
    {init_stmt}
L_LOOP:
    {cmp_stmt}
    @%p1 bra L_EXIT;
    add.f32 %f0, %f0, 0f3f800000;
    {step_stmt}
    bra L_LOOP;
L_EXIT:
    add.u64 %rd4, %rd1, %rd2;
    st.global.f32 [%rd4], %f0;
L_DONE:
    ret;
}}
"#
        )
    };

    // 1. Positive: ascending `<` (`setp.ge.u32` exit), `<=` (`setp.gt.u32` exit),
    //    signed countdown `> 0` (`setp.le.s32` exit, step `-1`), aligned `!=` (`multiple_of = 4`, step `+4`).
    let (spec_std, launch) = loop_safety_spec_and_launch(0, 64, Some(4));
    for (label, ptx) in [
        (
            "ascending <",
            make_loop_ptx(
                "mov.u32 %r3, 0;",
                "setp.ge.u32 %p1, %r3, %r5;",
                "add.u32 %r3, %r3, 1;",
            ),
        ),
        (
            "ascending <=",
            make_loop_ptx(
                "mov.u32 %r3, 0;",
                "setp.gt.u32 %p1, %r3, %r5;",
                "add.u32 %r3, %r3, 1;",
            ),
        ),
        (
            "signed countdown > 0",
            make_loop_ptx(
                "mov.s32 %r3, %r5;",
                "setp.le.s32 %p1, %r3, 0;",
                "sub.s32 %r3, %r3, 1;",
            ),
        ),
        (
            "aligned != step +4",
            make_loop_ptx(
                "mov.u32 %r3, 0;",
                "setp.eq.u32 %p1, %r3, %r5;",
                "add.u32 %r3, %r3, 4;",
            ),
        ),
    ] {
        let rep = verify_ptx(&ptx, &spec_std, &launch, &cfg);
        assert_eq!(
            rep.verdict,
            Verdict::Pass,
            "valid terminating loop ({label}) must pass safety_only, got: {:#?}",
            rep.failures
        );
    }

    // 2. Negative: unsigned countdown `>= 0` underflows (`u32` wraps past 0).
    let ptx_u32_underflow = make_loop_ptx(
        "mov.u32 %r3, %r5;",
        "setp.lt.u32 %p1, %r3, 0;",
        "sub.u32 %r3, %r3, 1;",
    );
    let rep_uf = verify_ptx(&ptx_u32_underflow, &spec_std, &launch, &cfg);
    assert_eq!(rep_uf.verdict, Verdict::Fail);
    assert!(
        rep_uf.failures.iter().any(|f| f.code == "LoopTerminates"),
        "expected LoopTerminates on unsigned countdown underflow, got: {:#?}",
        rep_uf.failures
    );

    // 3. Negative: signed 32-bit overflow (`k <= 2147483647` wraps s32 on `k + 1`).
    let ptx_s32_overflow = make_loop_ptx(
        "mov.s32 %r3, 0;",
        "setp.gt.s32 %p1, %r3, 2147483647;",
        "add.s32 %r3, %r3, 1;",
    );
    let rep_of = verify_ptx(&ptx_s32_overflow, &spec_std, &launch, &cfg);
    assert_eq!(rep_of.verdict, Verdict::Fail);
    assert!(
        rep_of.failures.iter().any(|f| f.code == "LoopTerminates"),
        "expected LoopTerminates on s32 overflow, got: {:#?}",
        rep_of.failures
    );

    // 4. Negative: wrong step direction (`k < 16` with `step = -1`).
    let ptx_wrong_dir = make_loop_ptx(
        "mov.s32 %r3, 0;",
        "setp.ge.s32 %p1, %r3, 16;",
        "sub.s32 %r3, %r3, 1;",
    );
    let rep_dir = verify_ptx(&ptx_wrong_dir, &spec_std, &launch, &cfg);
    assert_eq!(rep_dir.verdict, Verdict::Fail);
    assert!(
        rep_dir.failures.iter().any(|f| f.code == "LoopTerminates"),
        "expected LoopTerminates on wrong step direction, got: {:#?}",
        rep_dir.failures
    );

    // 5. Negative: opaque non-affine loop condition with no linear IV fails `LoopTerminationUnproved`.
    let ptx_unproved = make_loop_ptx(
        "mov.u32 %r3, 1;",
        "setp.gt.f32 %p1, %f0, 0f42c80000;",
        "add.u32 %r3, %r3, 1;",
    );
    let rep_unp = verify_ptx(&ptx_unproved, &spec_std, &launch, &cfg);
    assert_eq!(rep_unp.verdict, Verdict::Fail);
    assert!(
        rep_unp
            .failures
            .iter()
            .any(|f| f.code == "LoopTerminationUnproved"),
        "expected LoopTerminationUnproved on float-conditioned loop, got: {:#?}",
        rep_unp.failures
    );
}

#[test]
fn shared_must_init_covers_broadcast_partial_and_unwritten_regions() {
    let cfg = VerifyConfig::safety_only(SolverMode::Dual);
    let (spec, mut launch) = loop_safety_spec_and_launch(1, 16, None);
    launch.static_smem_bytes = 128;

    // 1. Positive cross-thread broadcast: tid.x == 0 writes tile[0..4), bar.sync, all 32 lanes read tile[0..4).
    let ptx_broadcast = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k(.param .u64 x, .param .u64 y, .param .u32 n_rows, .param .u32 n_iters)
{
    .reg .pred %p<3>;
    .reg .b32 %r<8>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<4>;
    .shared .align 16 .b32 tile[32];
    ld.param.u64 %rd0, [x];
    ld.param.u64 %rd1, [y];
    ld.param.u32 %r0, [n_rows];
    mov.u32 %r1, %ctaid.x;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra L_DONE;
    mov.u32 %r2, %tid.x;
    mul.wide.u32 %rd5, %r1, 128;
    mad.wide.u32 %rd2, %r2, 4, %rd5;
    add.u64 %rd3, %rd0, %rd2;
    ld.global.f32 %f0, [%rd3];
    mov.u32 %r3, tile;
    setp.ne.u32 %p1, %r2, 0;
    @%p1 bra L_AFTER_W;
    st.shared.f32 [%r3], %f0;
L_AFTER_W:
    bar.sync 0;
    ld.shared.f32 %f1, [%r3];
    add.u64 %rd4, %rd1, %rd2;
    st.global.f32 [%rd4], %f1;
L_DONE:
    ret;
}
"#;
    let rep_bcast = verify_ptx(ptx_broadcast, &spec, &launch, &cfg);
    assert_eq!(
        rep_bcast.verdict,
        Verdict::Pass,
        "elected tid.x==0 broadcast should prove via exact LIA, got: {:#?}",
        rep_bcast.failures
    );

    // 2. Negative unwritten shared region fails structurally with `SharedMemoryUninitializedRead`.
    let ptx_unwritten = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k(.param .u64 x, .param .u64 y, .param .u32 n_rows, .param .u32 n_iters)
{
    .reg .pred %p<2>;
    .reg .b32 %r<8>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<4>;
    .shared .align 16 .b32 tile[32];
    ld.param.u64 %rd0, [x];
    ld.param.u64 %rd1, [y];
    ld.param.u32 %r0, [n_rows];
    mov.u32 %r1, %ctaid.x;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra L_DONE;
    mov.u32 %r2, %tid.x;
    mov.u32 %r3, tile;
    mul.lo.u32 %r4, %r2, 4;
    add.u32 %r5, %r3, %r4;
    ld.shared.f32 %f1, [%r5];
    mul.wide.u32 %rd5, %r1, 128;
    mad.wide.u32 %rd2, %r2, 4, %rd5;
    add.u64 %rd4, %rd1, %rd2;
    st.global.f32 [%rd4], %f1;
L_DONE:
    ret;
}
"#;
    let rep_unw = verify_ptx(ptx_unwritten, &spec, &launch, &cfg);
    assert_eq!(rep_unw.verdict, Verdict::Fail);
    assert!(
        rep_unw
            .failures
            .iter()
            .any(|f| f.domain == Domain::Memory && f.code == "SharedMemoryUninitializedRead"),
        "expected SharedMemoryUninitializedRead on unwritten region, got: {:#?}",
        rep_unw.failures
    );
}

#[test]
fn global_raw_war_aliasing_elem_invariants_and_sim_alias_checks() {
    let cfg = VerifyConfig::safety_only(SolverMode::Dual);

    // 1. Cross-CTA RAW/WAR hazard on an `in_out` buffer: CTA `i` reads row `(i+1)` while writing row `i`.
    let mut dims = BTreeMap::new();
    dims.insert(
        "rows".to_string(),
        DimBound {
            min: Some(2),
            max: Some(16),
            ..Default::default()
        },
    );
    let inout_spec = OpSpec {
        op_name: "inout_raw_war".to_string(),
        dims: dims.clone(),
        params: vec![
            ParamSpec::Buffer {
                name: "buf".to_string(),
                dtype: SpecDType::F32,
                shape: vec!["rows".to_string(), "32".to_string()],
                access: BufferAccess::InOut,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: None,
                tolerance: None,
            },
            ParamSpec::Scalar {
                name: "n_rows".to_string(),
                dtype: SpecDType::U32,
                binds_dim: Some("rows".to_string()),
                positive: true,
                value_range: None,
            },
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: None,
        },
        math: vec![TensorNode::Pointwise {
            out: "buf".to_string(),
            func: PointwiseOp::Scale,
            inputs: vec!["buf".to_string()],
            const_f64: Some(2.0),
        }],
    };
    let inout_launch = LaunchBinding {
        entry: "k".to_string(),
        target_sm: "sm_120a".to_string(),
        cuda_minor_version: 0,
        block: [32, 1, 1],
        grid: ["rows".to_string(), "1".to_string(), "1".to_string()],
        static_smem_bytes: 0,
        dynamic_smem_bytes: 0,
        max_smem_limit: 49152,
        cluster_ctas: 1,
        non_portable_cluster_optin: false,
        pdl: false,
        pdl_dependent: Vec::new(),
        arg_map: Vec::new(),
        tensor_maps: BTreeMap::new(),
        multi_gpu: None,
    };
    let ptx_raw_war = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k(.param .u64 buf, .param .u32 n_rows)
{
    .reg .pred %p<2>;
    .reg .b32 %r<5>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<4>;
    ld.param.u64 %rd0, [buf];
    ld.param.u32 %r0, [n_rows];
    mov.u32 %r1, %ctaid.x;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra L_DONE;
    mov.u32 %r2, %tid.x;
    // Read row 0 (collides with CTA 0's write to row 0 -> cross-CTA RAW/WAR race!)
    mul.wide.u32 %rd1, %r2, 4;
    add.u64 %rd2, %rd0, %rd1;
    ld.global.f32 %f0, [%rd2];
    mul.wide.u32 %rd3, %r1, 128;
    mad.wide.u32 %rd4, %r2, 4, %rd3;
    add.u64 %rd5, %rd0, %rd4;
    st.global.f32 [%rd5], %f0;
L_DONE:
    ret;
}
"#;
    let rep_rw = verify_ptx(ptx_raw_war, &inout_spec, &inout_launch, &cfg);
    assert_eq!(rep_rw.verdict, Verdict::Fail);
    assert!(
        rep_rw
            .failures
            .iter()
            .any(|f| f.domain == Domain::Memory && f.code == "GlobalAccessDisjoint"),
        "expected cross-CTA RAW/WAR GlobalAccessDisjoint failure, got: {:#?}",
        rep_rw.failures
    );

    // 2. Duplicate writable buffer binding in `arg_map` is rejected at ABI resolution.
    let mut dup_launch = inout_launch.clone();
    dup_launch.arg_map = vec!["buf".to_string(), "buf".to_string(), "n_rows".to_string()];
    let ptx_dup_arg = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k(.param .u64 a, .param .u64 b, .param .u32 n)
{
    ret;
}
"#;
    let rep_dup = verify_ptx(ptx_dup_arg, &inout_spec, &dup_launch, &cfg);
    assert_eq!(rep_dup.verdict, Verdict::Fail);
    assert!(
        rep_dup
            .failures
            .iter()
            .any(|f| f.domain == Domain::Contract),
        "expected Contract rejection for duplicate writable arg_map binding, got: {:#?}",
        rep_dup.failures
    );

    // 3. `BufferElemInvariant` validation rejects writable/float buffers and `eval_op_spec` rejects duplicates.
    let mut bad_inv_spec = inout_spec.clone();
    if let ParamSpec::Buffer { elem_invariant, .. } = &mut bad_inv_spec.params[0] {
        *elem_invariant = Some(BufferElemInvariant::Unique);
    }
    assert!(
        bad_inv_spec.validate().is_err(),
        "elem_invariant on writable float buffer must fail OpSpec::validate"
    );

    let mut inv_dims = BTreeMap::new();
    inv_dims.insert(
        "n".to_string(),
        DimBound {
            eq: Some(3),
            ..Default::default()
        },
    );
    let idx_spec = OpSpec {
        op_name: "unique_idx_gather".to_string(),
        dims: inv_dims,
        params: vec![
            ParamSpec::Buffer {
                name: "table".to_string(),
                dtype: SpecDType::F32,
                shape: vec!["4".to_string(), "1".to_string()],
                access: BufferAccess::In,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: None,
                tolerance: None,
            },
            ParamSpec::Buffer {
                name: "idx".to_string(),
                dtype: SpecDType::U32,
                shape: vec!["n".to_string()],
                access: BufferAccess::In,
                null_slot_protected: false,
                elem_invariant: Some(BufferElemInvariant::UniqueExcept { value: 0 }),
                value_range: None,
                tolerance: None,
            },
            ParamSpec::Buffer {
                name: "out".to_string(),
                dtype: SpecDType::F32,
                shape: vec!["n".to_string(), "1".to_string()],
                access: BufferAccess::Out,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: None,
                tolerance: None,
            },
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: None,
        },
        math: vec![TensorNode::Gather {
            out: "out".to_string(),
            table: "table".to_string(),
            indices: "idx".to_string(),
            axis: None,
            batch_dims: 0,
        }],
    };
    idx_spec
        .validate()
        .expect("valid unique_except u32 in buffer");
    let mut inp = ConcreteInputs::default();
    inp.dims.insert("n".to_string(), 3);
    inp.raw_buffers.insert(
        "table".to_string(),
        [1.0f32, 2.0, 3.0, 4.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect(),
    );
    // Duplicate non-zero index `2` violates `UniqueExcept { value: 0 }`.
    inp.raw_buffers.insert(
        "idx".to_string(),
        [0u32, 2, 2].iter().flat_map(|v| v.to_le_bytes()).collect(),
    );
    assert!(
        eval_op_spec(&idx_spec, &inp).is_err(),
        "eval_op_spec must reject duplicate non-zero indices"
    );
    // Duplicate sentinel `0` is allowed under `UniqueExcept { value: 0 }`.
    inp.raw_buffers.insert(
        "idx".to_string(),
        [0u32, 0, 2].iter().flat_map(|v| v.to_le_bytes()).collect(),
    );
    eval_op_spec(&idx_spec, &inp).expect("duplicate value=0 allowed under UniqueExcept");

    // 4. Cluster `SharedWriteDisjoint` with a CTA-uniform `Unique` array_read (`slot_ids[ctaid.x]`)
    //    must still refute a real cross-CTA race (no vacuous `v_id == v_id` collapse!).
    let mut cl_dims = BTreeMap::new();
    cl_dims.insert(
        "ctas".to_string(),
        DimBound {
            eq: Some(2),
            ..Default::default()
        },
    );
    let cl_spec = OpSpec {
        op_name: "cluster_unique_read_race".to_string(),
        dims: cl_dims,
        params: vec![
            ParamSpec::Buffer {
                name: "slot_ids".to_string(),
                dtype: SpecDType::U32,
                shape: vec!["ctas".to_string()],
                access: BufferAccess::In,
                null_slot_protected: false,
                elem_invariant: Some(BufferElemInvariant::Unique),
                value_range: None,
                tolerance: None,
            },
            ParamSpec::Buffer {
                name: "out".to_string(),
                dtype: SpecDType::F32,
                shape: vec!["ctas".to_string()],
                access: BufferAccess::Out,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: None,
                tolerance: None,
            },
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: None,
        },
        math: vec![TensorNode::Pointwise {
            out: "out".to_string(),
            func: PointwiseOp::Scale,
            inputs: vec!["slot_ids".to_string()],
            const_f64: Some(1.0),
        }],
    };
    let cl_launch = LaunchBinding {
        entry: "k".to_string(),
        target_sm: "sm_120a".to_string(),
        cuda_minor_version: 0,
        block: [32, 1, 1],
        grid: ["2".to_string(), "1".to_string(), "1".to_string()],
        static_smem_bytes: 32,
        dynamic_smem_bytes: 0,
        max_smem_limit: 49152,
        cluster_ctas: 2,
        non_portable_cluster_optin: false,
        pdl: false,
        pdl_dependent: Vec::new(),
        arg_map: Vec::new(),
        tensor_maps: BTreeMap::new(),
        multi_gpu: None,
    };
    let ptx_cl_race = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k(.param .u64 slot_ids, .param .u64 out)
{
    .reg .pred %p<3>;
    .reg .b32 %r<12>;
    .reg .b64 %rd<6>;
    .reg .f32 %f<2>;
    .shared .align 16 .b64 mbar[1];
    .shared .align 16 .b32 peer_buf[4];
    ld.param.u64 %rd0, [slot_ids];
    ld.param.u64 %rd1, [out];
    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %tid.x;
    mul.wide.u32 %rd2, %r0, 4;
    add.u64 %rd3, %rd0, %rd2;
    ld.global.u32 %r2, [%rd3];
    setp.eq.u32 %p0, %r1, 0;
    @!%p0 bra L_AFTER_INIT;
    mbarrier.init.shared::cta.b64 [mbar], 1;
    fence.mbarrier_init.release.cluster;
L_AFTER_INIT:
    barrier.cluster.arrive;
    barrier.cluster.wait;
    mov.f32 %f0, 0f3f800000;
    mov.u32 %r3, peer_buf;
    mov.u32 %r4, mbar;
    @!%p0 bra L_AFTER_ST;
    mbarrier.arrive.expect_tx.shared::cta.b64 _, [mbar], 4;
    // Bug: both CTA 0 and CTA 1 write to peer_buf[0] on rank 0 concurrently!
    mapa.shared::cluster.u32 %r5, %r3, 0;
    mapa.shared::cluster.u32 %r6, %r4, 0;
    st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.f32 [%r5], %f0, [%r6];
L_AFTER_ST:
L_WAIT:
    mbarrier.try_wait.parity.shared::cta.b64 %p1, [mbar], 0;
    @!%p1 bra L_WAIT;
    barrier.cluster.arrive;
    barrier.cluster.wait;
    ret;
}
"#;
    let rep_cl = verify_ptx(ptx_cl_race, &cl_spec, &cl_launch, &cfg);
    assert_eq!(
        rep_cl.verdict,
        Verdict::Fail,
        "2-CTA cluster race with Unique array_read must fail SharedWriteDisjoint, not vacuously pass"
    );
    assert!(
        rep_cl.failures.iter().any(|f| f.domain == Domain::Memory
            && f.code == "SharedWriteDisjoint"
            && !f.witness.is_empty()),
        "expected non-empty SharedWriteDisjoint witness on cluster race, got: {:#?}",
        rep_cl.failures
    );

    // 5. `simulate_grid` rejects duplicate entry parameters and forged 64-bit pointer scalars.
    let dup_param_ptx = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k(.param .u64 x, .param .u64 x)
{
    ret;
}
"#;
    let m_dup = parse_ptx(dup_param_ptx).expect("parse dup param");
    let mut sim_cfg = SimConfig {
        grid: [1, 1, 1],
        block: [32, 1, 1],
        cluster_ctas: 1,
        smem_bytes: 64,
        pdl_enabled: false,
        pdl_dependent_params: BTreeSet::new(),
        buffers: BTreeMap::new(),
        scalars: BTreeMap::new(),
        max_steps_per_cta: 1000,
    };
    sim_cfg.buffers.insert("x".to_string(), vec![0u8; 16]);
    let err_dup = simulate_grid(&m_dup, "k", &sim_cfg).expect_err("duplicate entry param");
    assert_eq!(err_dup.kind, SimErrorKind::ParameterAlias);

    let forged_ptx = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k(.param .u64 x, .param .u64 forged)
{
    ret;
}
"#;
    let m_forged = parse_ptx(forged_ptx).expect("parse forged scalar");
    // Buffer #0 is mapped at BUF_ADDR_BASE (1 << 36); forging that address in a scalar must fail.
    sim_cfg.scalars.insert("forged".to_string(), 1u64 << 36);
    let err_forged = simulate_grid(&m_forged, "k", &sim_cfg).expect_err("forged alias scalar");
    assert_eq!(err_forged.kind, SimErrorKind::ParameterAlias);
}
