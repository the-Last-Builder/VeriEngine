#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

mod common;

use common::{SplitMix64 as DetRng, fnv1a_64};
use serde::Deserialize;
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use verikernel::hw_numerics::{bf16_to_f32, f16_to_f32, f32_to_bf16_rn, f32_to_f16_rn};
use verikernel::ptx::{LoweredKernel, PtxStmt, VarTable, lower_entry_to_core, parse_ptx};
use verikernel::sim::{
    SimConfig, SimOutput, SimTrace, simulate_grid, simulate_grid_traced, simulate_grid_with_spec,
    simulate_grid_with_spec_traced,
};
use verikernel::smt::SolverMode;
use verikernel::spec::{
    BufferAccess, BufferElemInvariant, ConcreteInputs, DimBound, LaunchBinding, OpSpec, ParamSpec,
    ShapeDimExpr, SpecDType, TensorNode, ToleranceScale, eval_op_spec_with_magnitude,
};
use verikernel::verify::{Domain, Verdict, VerifyConfig, verify_ptx};
use verikernel_core::algebra::{
    CORE_LOG2E_ATOM_ID, CoreBinOp, CoreMathExpr, CoreRat, CoreUnaryOp, canonicalize_algebraic_core,
    canonicalize_bitwise_core, core_rat_try_reduce, magnitude_dual_core,
};
use verikernel_core::checker::emit_verified_obligations;
use verikernel_core::ir::{
    ArithObligation, AtomicScope, CmpOp, CoreStmt, LinearCmp, LinearExpr, LoopBound, LoopKind,
    MmaKind, SharedHazardKind, SwizzleKind,
};
use verikernel_core::numerics::{
    CoreDy, CoreErrorEnvelope, against_rounded_spec, certify_affine_bound, compose_local_error,
    core_env_tighten, err_add_unrounded, err_minmax, err_mma_dot_scale, err_mma_step,
    err_mul_unrounded,
};

// ============================================================================
// Corpus Loader (shared SplitMix64 PRNG and FNV-1a live in `common`)
// ============================================================================

#[derive(Debug, Deserialize)]
struct AdversarialManifestEntry {
    name: String,
    expected_domain: Domain,
    expected_code: String,
}

#[derive(Clone, Debug)]
struct CorpusSpecCase {
    name: String,
    ptx_clean: String,
    spec: OpSpec,
    launch_clean: LaunchBinding,
    mutant: Option<MutantBundle>,
}

#[derive(Clone, Debug)]
struct MutantBundle {
    ptx_mutant: String,
    launch_mutant: LaunchBinding,
    expected_domain: Domain,
    expected_code: String,
}

fn load_all_46_corpus_cases() -> Vec<CorpusSpecCase> {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let adv_dir = manifest_dir.join("../corpus/adversarial");
    let adv_entries: Vec<AdversarialManifestEntry> = serde_json::from_str(
        &std::fs::read_to_string(adv_dir.join("manifest.json"))
            .expect("read adversarial manifest.json"),
    )
    .expect("parse adversarial manifest.json");
    assert_eq!(adv_entries.len(), 38, "expected 38 adversarial specs");

    let mut cases = Vec::with_capacity(46);
    for entry in adv_entries {
        let dir = adv_dir.join(&entry.name);
        let spec = OpSpec::from_json_str(
            &std::fs::read_to_string(dir.join("spec.json")).expect("read adv spec.json"),
        )
        .unwrap_or_else(|e| panic!("parse adv spec `{}`: {e}", entry.name));
        let launch_clean = LaunchBinding::from_json_str(
            &std::fs::read_to_string(dir.join("launch_clean.json"))
                .expect("read launch_clean.json"),
        )
        .unwrap_or_else(|e| panic!("parse launch_clean `{}`: {e}", entry.name));
        let launch_mutant = LaunchBinding::from_json_str(
            &std::fs::read_to_string(dir.join("launch_mutant.json"))
                .expect("read launch_mutant.json"),
        )
        .unwrap_or_else(|e| panic!("parse launch_mutant `{}`: {e}", entry.name));
        let ptx_clean = std::fs::read_to_string(dir.join("clean.ptx")).expect("read clean.ptx");
        let ptx_mutant = std::fs::read_to_string(dir.join("mutant.ptx")).expect("read mutant.ptx");
        cases.push(CorpusSpecCase {
            name: entry.name,
            ptx_clean,
            spec,
            launch_clean,
            mutant: Some(MutantBundle {
                ptx_mutant,
                launch_mutant,
                expected_domain: entry.expected_domain,
                expected_code: entry.expected_code,
            }),
        });
    }

    let fl_dir = manifest_dir.join("../corpus/flagship");
    let fl_names: Vec<String> = serde_json::from_str(
        &std::fs::read_to_string(fl_dir.join("manifest.json"))
            .expect("read flagship manifest.json"),
    )
    .expect("parse flagship manifest.json");
    assert_eq!(fl_names.len(), 8, "expected 8 flagship specs");

    for name in fl_names {
        let dir = fl_dir.join(&name);
        let spec = OpSpec::from_json_str(
            &std::fs::read_to_string(dir.join("spec.json")).expect("read flagship spec.json"),
        )
        .unwrap_or_else(|e| panic!("parse flagship spec `{name}`: {e}"));
        let launch_clean = LaunchBinding::from_json_str(
            &std::fs::read_to_string(dir.join("launch.json")).expect("read flagship launch.json"),
        )
        .unwrap_or_else(|e| panic!("parse flagship launch `{name}`: {e}"));
        let ptx_clean =
            std::fs::read_to_string(dir.join("kernel.ptx")).expect("read flagship kernel.ptx");
        cases.push(CorpusSpecCase {
            name,
            ptx_clean,
            spec,
            launch_clean,
            mutant: None,
        });
    }

    assert_eq!(cases.len(), 46, "expected 46 total corpus specs");
    cases
}

// ============================================================================
// Concrete Input & Launch Geometry Synthesis
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DimProfile {
    Nominal,
    RemainderOrAlternate,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum InputMode {
    Random,
    Negative,
    Cancellation,
    SubnormalAndBoundary,
    AllNullSlot,
}

fn clamp_dim_to_bound(target: usize, b: &DimBound) -> usize {
    if let Some(eq) = b.eq {
        return eq as usize;
    }
    let lo = b.min.unwrap_or(1) as usize;
    let hi = b.max.map_or(usize::MAX, |m| m as usize);
    let clamped = target.clamp(lo, hi.max(lo));
    if let Some(m) = b.multiple_of
        && m > 1
    {
        let m = m as usize;
        let up = clamped.div_ceil(m) * m;
        if up <= hi {
            up
        } else {
            let dn = (hi / m) * m;
            if dn >= lo { dn } else { lo }
        }
    } else {
        clamped
    }
}

fn choose_dims_for_profile(
    spec: &OpSpec,
    launch: &LaunchBinding,
    profile: DimProfile,
) -> BTreeMap<String, usize> {
    let mut dims = BTreeMap::new();
    for (name, b) in &spec.dims {
        let target = match profile {
            DimProfile::Nominal => match name.as_str() {
                "T" => 6,
                "tokens" => 4,
                "slots" => 6,
                "buckets" => 3,
                "rows" if launch.grid[0].contains("cdiv(") => 35,
                _ => 3,
            },
            DimProfile::RemainderOrAlternate => match name.as_str() {
                "T" => 10,
                "tokens" => 5,
                "slots" => 7,
                "buckets" => 2,
                "rows" if launch.grid[0].contains("cdiv(") => 67,
                "rows" => 5,
                "N" => 5,
                _ => 5,
            },
        };
        let v = clamp_dim_to_bound(target, b);
        dims.insert(name.clone(), v);
    }
    // Keep `slots >= tokens + 1` whenever both exist and bounds permit so unique non-zero slot IDs
    // can be assigned alongside null slot 0.
    if let (Some(&toks), Some(sb)) = (dims.get("tokens"), spec.dims.get("slots"))
        && sb.eq.is_none()
    {
        let want = (toks + 2).max(dims["slots"]);
        let adjusted = clamp_dim_to_bound(want, sb);
        dims.insert("slots".to_string(), adjusted);
    }
    dims
}

fn resolve_grid_dim(tok: &str, dims: &BTreeMap<String, usize>) -> u32 {
    if let Ok(v) = tok.trim().parse::<u32>() {
        return v;
    }
    let expr = ShapeDimExpr::parse(tok).expect("parse grid dim expr");
    expr.eval(dims).expect("eval grid dim expr") as u32
}

fn eval_shape_elems(shape: &[String], dims: &BTreeMap<String, usize>) -> usize {
    let mut total = 1usize;
    for tok in shape {
        let d = ShapeDimExpr::parse(tok.trim())
            .expect("parse shape dim")
            .eval(dims)
            .expect("eval shape dim");
        total *= d;
    }
    total
}

struct SynthesizedLaunch {
    dims: BTreeMap<String, usize>,
    concrete: ConcreteInputs,
    sim_cfg: SimConfig,
}

fn synthesize_launch(
    case: &CorpusSpecCase,
    dims: BTreeMap<String, usize>,
    mode: InputMode,
    seed: u64,
) -> SynthesizedLaunch {
    let spec = &case.spec;
    let launch = &case.launch_clean;
    let mut rng = DetRng::new(seed ^ fnv1a_64(&case.name));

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
        pdl_dependent_params: launch.pdl_dependent.iter().cloned().collect(),
        buffers: BTreeMap::new(),
        scalars: BTreeMap::new(),
        max_steps_per_cta: 300_000,
    };

    // Derive semantic roles for index/scale buffers directly from `spec.math` (kernel-neutral).
    let buf_shapes: BTreeMap<String, Vec<String>> = spec
        .params
        .iter()
        .filter_map(|p| match p {
            ParamSpec::Buffer { name, shape, .. } => Some((name.clone(), shape.clone())),
            ParamSpec::Scalar { .. } => None,
        })
        .collect();
    let eval_axis_len = |buf_name: &str, axis: isize| -> Option<usize> {
        let shape = buf_shapes.get(buf_name)?;
        let rank = shape.len() as isize;
        let idx = if axis < 0 { rank + axis } else { axis };
        let tok = shape.get(usize::try_from(idx).ok()?)?;
        ShapeDimExpr::parse(tok.trim()).ok()?.eval(&dims).ok()
    };
    // Maps slot-index buffer -> (num_slots, null_slot_id).
    let mut slot_id_roles: BTreeMap<String, (u32, u32)> = BTreeMap::new();
    // Maps position buffer -> window size.
    let mut position_roles: BTreeMap<String, u32> = BTreeMap::new();
    // Set of tensor-scale buffers (require strictly positive values).
    let mut tensor_scale_roles: BTreeSet<String> = BTreeSet::new();
    // Maps scatter/gather index buffer -> target axis length.
    let mut index_limit_roles: BTreeMap<String, u64> = BTreeMap::new();
    for node in &spec.math {
        match node {
            TensorNode::CausalConv1d {
                state_inout,
                slot_ids,
                positions,
                window,
                null_slot_id,
                ..
            } => {
                let n_slots = eval_axis_len(state_inout, 0).unwrap_or(4) as u32;
                slot_id_roles.insert(slot_ids.clone(), (n_slots, *null_slot_id));
                position_roles.insert(positions.clone(), (*window).max(1));
            }
            TensorNode::Dequant {
                tensor_scale: Some(ts),
                ..
            } => {
                tensor_scale_roles.insert(ts.clone());
            }
            TensorNode::Scatter {
                base,
                indices,
                axis,
                ..
            } => {
                if let Some(lim) = eval_axis_len(base, *axis) {
                    index_limit_roles.insert(indices.clone(), (lim as u64).max(1));
                }
            }
            TensorNode::Gather {
                table,
                indices,
                axis,
                ..
            } => {
                if let Some(lim) = eval_axis_len(table, axis.unwrap_or(0)) {
                    index_limit_roles.insert(indices.clone(), (lim as u64).max(1));
                }
            }
            _ => {}
        }
    }

    const E4M3_POOL: [u8; 8] = [0x38, 0x3c, 0x34, 0x30, 0xb8, 0xb4, 0xb0, 0x28];
    const E4M3_NEG_POOL: [u8; 4] = [0xb8, 0xb4, 0xb0, 0xbc];
    const UE4M3_POOL: [u8; 4] = [0x38, 0x30, 0x3c, 0x40];
    const UE8M0_POOL: [u8; 3] = [126, 127, 128];

    for p in &spec.params {
        match p {
            ParamSpec::Buffer {
                name: bname,
                dtype,
                shape,
                access,
                value_range,
                ..
            } => {
                let total_elems = eval_shape_elems(shape, &dims);
                let elem_b = dtype.elem_bytes() as usize;
                let mut bytes = vec![0u8; total_elems * elem_b];

                if matches!(access, BufferAccess::In | BufferAccess::InOut) {
                    if let Some(&(n_slots, null_slot)) = slot_id_roles.get(bname) {
                        for i in 0..total_elems {
                            let s = if mode == InputMode::AllNullSlot || i == 0 {
                                null_slot
                            } else {
                                let cand = i as u32;
                                if cand != null_slot && cand < n_slots {
                                    cand
                                } else {
                                    null_slot
                                }
                            };
                            bytes[i * 4..(i + 1) * 4].copy_from_slice(&s.to_le_bytes());
                        }
                    } else if let Some(&window) = position_roles.get(bname) {
                        for i in 0..total_elems {
                            let pos = ((i as u32) + 1) % window;
                            bytes[i * 4..(i + 1) * 4].copy_from_slice(&pos.to_le_bytes());
                        }
                    } else if tensor_scale_roles.contains(bname) {
                        let ts = match mode {
                            InputMode::Negative => 0.5_f32,
                            InputMode::Cancellation => 1.0_f32,
                            InputMode::SubnormalAndBoundary => 0.25_f32,
                            _ => 0.75_f32,
                        };
                        bytes[0..4].copy_from_slice(&ts.to_le_bytes());
                    } else {
                        for i in 0..total_elems {
                            let sample_f32 = |rng: &mut DetRng| -> f32 {
                                let (lo, hi) = if let Some(vr) = value_range {
                                    (vr.min, vr.max)
                                } else {
                                    (-0.75, 0.75)
                                };
                                let v_f64 = match mode {
                                    InputMode::Random | InputMode::AllNullSlot => {
                                        let s_lo = if lo <= -4.0 && hi >= 4.0 { -4.0 } else { lo };
                                        let s_hi = if lo <= -4.0 && hi >= 4.0 { 4.0 } else { hi };
                                        let u = f64::from(rng.next_f32_unit()) * 0.5 + 0.5;
                                        (s_lo + u * (s_hi - s_lo)).clamp(lo, hi)
                                    }
                                    InputMode::Negative => {
                                        if hi <= 0.0 {
                                            let u = rng.next_f64_unit();
                                            (lo + u * (hi - lo)).clamp(lo, hi)
                                        } else if lo < 0.0 {
                                            let neg_lo = lo.max(-2.0);
                                            let u = rng.next_f64_unit();
                                            (neg_lo * (0.1 + 0.9 * u)).clamp(lo, hi)
                                        } else {
                                            (lo + rng.next_f64_unit() * (hi - lo).min(2.0))
                                                .clamp(lo, hi)
                                        }
                                    }
                                    InputMode::Cancellation => {
                                        let mag = hi.abs().min(lo.abs()).min(1.0);
                                        if lo < 0.0 && hi > 0.0 && mag > 0.0 {
                                            let base = mag * (0.5 + 0.25 * ((i / 2 % 3) as f64));
                                            let raw =
                                                if i % 2 == 0 { base } else { -base + 1e-3 * mag };
                                            raw.clamp(lo, hi)
                                        } else {
                                            (lo + rng.next_f64_unit() * (hi - lo).min(1.0))
                                                .clamp(lo, hi)
                                        }
                                    }
                                    InputMode::SubnormalAndBoundary => match i % 6 {
                                        0 => lo,
                                        1 => hi,
                                        2 => 0.0_f64.clamp(lo, hi),
                                        3 => 1e-40_f64.clamp(lo, hi),
                                        4 => (-1e-40_f64).clamp(lo, hi),
                                        _ => ((lo + hi) * 0.5).clamp(lo, hi),
                                    },
                                };
                                v_f64 as f32
                            };

                            match dtype {
                                SpecDType::F32 => {
                                    let mut v = sample_f32(&mut rng);
                                    if let Some(vr) = value_range
                                        && (f64::from(v) < vr.min || f64::from(v) > vr.max)
                                    {
                                        v = ((vr.min + vr.max) * 0.5) as f32;
                                    }
                                    bytes[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
                                }
                                SpecDType::Bf16 => {
                                    let v = sample_f32(&mut rng);
                                    let mut b16 = f32_to_bf16_rn(v);
                                    if let Some(vr) = value_range {
                                        let dec = f64::from(bf16_to_f32(b16));
                                        if dec < vr.min || dec > vr.max {
                                            b16 = f32_to_bf16_rn(((vr.min + vr.max) * 0.5) as f32);
                                        }
                                    }
                                    bytes[i * 2..(i + 1) * 2].copy_from_slice(&b16.to_le_bytes());
                                }
                                SpecDType::F16 => {
                                    let v = sample_f32(&mut rng);
                                    let mut h16 = f32_to_f16_rn(v);
                                    if let Some(vr) = value_range {
                                        let dec = f64::from(f16_to_f32(h16));
                                        if dec < vr.min || dec > vr.max {
                                            h16 = f32_to_f16_rn(((vr.min + vr.max) * 0.5) as f32);
                                        }
                                    }
                                    bytes[i * 2..(i + 1) * 2].copy_from_slice(&h16.to_le_bytes());
                                }
                                SpecDType::E2m1x2 => {
                                    let (lo_nib, hi_nib) = match mode {
                                        InputMode::Negative => (
                                            (0x9 + (rng.next_u64() % 7)) as u8,
                                            (0x9 + (rng.next_u64() % 7)) as u8,
                                        ),
                                        InputMode::Cancellation => {
                                            let m = (1 + (rng.next_u64() % 4)) as u8;
                                            (m, m | 0x8)
                                        }
                                        InputMode::SubnormalAndBoundary => {
                                            let pool = [0x0u8, 0x1, 0x7, 0x8, 0x9, 0xf];
                                            (pool[i % pool.len()], pool[(i + 1) % pool.len()])
                                        }
                                        _ => (
                                            (rng.next_u64() & 0x0f) as u8,
                                            ((rng.next_u64() >> 4) & 0x0f) as u8,
                                        ),
                                    };
                                    bytes[i] = lo_nib | (hi_nib << 4);
                                }
                                SpecDType::E4m3 => {
                                    bytes[i] = match mode {
                                        InputMode::Negative => {
                                            E4M3_NEG_POOL[rng.next_usize(E4M3_NEG_POOL.len())]
                                        }
                                        InputMode::Cancellation => {
                                            if i % 2 == 0 {
                                                0x38
                                            } else {
                                                0xb8
                                            }
                                        }
                                        InputMode::SubnormalAndBoundary => {
                                            let pool = [0x00u8, 0x01, 0x38, 0xb8, 0x3c, 0xbc];
                                            pool[i % pool.len()]
                                        }
                                        _ => E4M3_POOL[rng.next_usize(E4M3_POOL.len())],
                                    };
                                }
                                SpecDType::E5m2 => {
                                    let neg_pool = [0xb4u8, 0xb8, 0xbc, 0xc0];
                                    let pos_pool = [0x00u8, 0x34, 0x38, 0x3c, 0x40, 0xb8, 0xbc];
                                    bytes[i] = match mode {
                                        InputMode::Negative => {
                                            neg_pool[rng.next_usize(neg_pool.len())]
                                        }
                                        InputMode::Cancellation => {
                                            if i % 2 == 0 {
                                                0x3c
                                            } else {
                                                0xbc
                                            }
                                        }
                                        InputMode::SubnormalAndBoundary => {
                                            let pool = [0x00u8, 0x01, 0x3c, 0xbc, 0x40, 0xc0];
                                            pool[i % pool.len()]
                                        }
                                        _ => pos_pool[rng.next_usize(pos_pool.len())],
                                    };
                                }
                                SpecDType::Ue4m3 => {
                                    bytes[i] =
                                        if mode == InputMode::SubnormalAndBoundary && i % 4 == 0 {
                                            0x08
                                        } else {
                                            UE4M3_POOL[rng.next_usize(UE4M3_POOL.len())]
                                        };
                                }
                                SpecDType::Ue8m0 => {
                                    bytes[i] = UE8M0_POOL[rng.next_usize(UE8M0_POOL.len())];
                                }
                                SpecDType::U32 => {
                                    let limit = index_limit_roles.get(bname).copied().unwrap_or(7);
                                    let u = (rng.next_u64() % limit) as u32;
                                    bytes[i * 4..(i + 1) * 4].copy_from_slice(&u.to_le_bytes());
                                }
                                SpecDType::I32 => {
                                    let v = rng.next_range_i64(-8, 8) as i32;
                                    bytes[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
                                }
                                SpecDType::U16 => {
                                    let v = (rng.next_u64() % 16) as u16;
                                    bytes[i * 2..(i + 1) * 2].copy_from_slice(&v.to_le_bytes());
                                }
                                SpecDType::U8 => {
                                    bytes[i] = (rng.next_u64() % 16) as u8;
                                }
                                SpecDType::U64 => {
                                    let v = rng.next_u64() % 64;
                                    bytes[i * 8..(i + 1) * 8].copy_from_slice(&v.to_le_bytes());
                                }
                            }
                        }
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

    SynthesizedLaunch {
        dims,
        concrete,
        sim_cfg,
    }
}

fn run_sim(
    module: &verikernel::ptx::PtxModule,
    spec: &OpSpec,
    launch: &LaunchBinding,
    dims: &BTreeMap<String, usize>,
    sim_cfg: &SimConfig,
) -> Result<SimOutput, verikernel::sim::SimError> {
    if launch.tensor_maps.is_empty() && launch.arg_map.is_empty() {
        simulate_grid(module, &launch.entry, sim_cfg)
    } else {
        simulate_grid_with_spec(module, spec, launch, dims, sim_cfg)
    }
}

fn run_sim_traced(
    module: &verikernel::ptx::PtxModule,
    spec: &OpSpec,
    launch: &LaunchBinding,
    dims: &BTreeMap<String, usize>,
    sim_cfg: &SimConfig,
) -> Result<(SimOutput, SimTrace), verikernel::sim::SimError> {
    if launch.tensor_maps.is_empty() && launch.arg_map.is_empty() {
        simulate_grid_traced(module, &launch.entry, sim_cfg)
    } else {
        simulate_grid_with_spec_traced(module, spec, launch, dims, sim_cfg)
    }
}

// ============================================================================
// Standalone LinearExpr / LinearCmp / VarTable / ArithObligation Direct Evaluator
// ============================================================================

fn eval_linear_expr_i128(e: &LinearExpr, env: &BTreeMap<u32, i64>) -> Option<i128> {
    let mut acc = i128::from(e.constant);
    for t in &e.terms {
        let v = i128::from(*env.get(&t.var_id)?);
        acc = acc.checked_add(i128::from(t.coeff).checked_mul(v)?)?;
    }
    Some(acc)
}

fn eval_cmp_op_i128(op: CmpOp, lhs: i128, rhs: i128) -> bool {
    match op {
        CmpOp::Eq => lhs == rhs,
        CmpOp::Ne => lhs != rhs,
        CmpOp::Lt => lhs < rhs,
        CmpOp::Le => lhs <= rhs,
        CmpOp::Gt => lhs > rhs,
        CmpOp::Ge => lhs >= rhs,
    }
}

fn eval_linear_cmp_exact(c: &LinearCmp, env: &BTreeMap<u32, i64>) -> Option<bool> {
    let l = eval_linear_expr_i128(&c.lhs, env)?;
    let r = eval_linear_expr_i128(&c.rhs, env)?;
    Some(eval_cmp_op_i128(c.op, l, r))
}

fn eval_guards_all_true(guards: &[LinearCmp], env: &BTreeMap<u32, i64>) -> Option<bool> {
    let mut unknown = false;
    for g in guards {
        match eval_linear_cmp_exact(g, env) {
            Some(false) => return Some(false),
            Some(true) => {}
            None => unknown = true,
        }
    }
    if unknown { None } else { Some(true) }
}

fn read_concrete_int_buffer_elem(
    spec: &OpSpec,
    dims: &BTreeMap<String, usize>,
    raw_buffers: &BTreeMap<String, Vec<u8>>,
    buf_name: &str,
    row: i128,
    col: i128,
) -> Option<i64> {
    let p = spec.params.iter().find(|p| p.name() == buf_name)?;
    let ParamSpec::Buffer { dtype, shape, .. } = p else {
        return None;
    };
    let bytes = raw_buffers.get(buf_name)?;
    let elem_idx: usize = if shape.len() == 1 {
        let n = ShapeDimExpr::parse(&shape[0]).ok()?.eval(dims).ok()?;
        let c = usize::try_from(col).ok()?;
        if row != 0 || c >= n {
            return None;
        }
        c
    } else if shape.len() >= 2 {
        let cols = ShapeDimExpr::parse(shape.last()?).ok()?.eval(dims).ok()?;
        let r = usize::try_from(row).ok()?;
        let c = usize::try_from(col).ok()?;
        if c >= cols {
            return None;
        }
        r.checked_mul(cols)?.checked_add(c)?
    } else {
        return None;
    };
    let eb = dtype.elem_bytes() as usize;
    let off = elem_idx.checked_mul(eb)?;
    let sl = bytes.get(off..off + eb)?;
    match dtype {
        SpecDType::U8 => Some(i64::from(sl[0])),
        SpecDType::U16 => Some(i64::from(u16::from_le_bytes([sl[0], sl[1]]))),
        SpecDType::U32 => Some(i64::from(u32::from_le_bytes([sl[0], sl[1], sl[2], sl[3]]))),
        SpecDType::I32 => Some(i64::from(i32::from_le_bytes([sl[0], sl[1], sl[2], sl[3]]))),
        SpecDType::U64 => i64::try_from(u64::from_le_bytes([
            sl[0], sl[1], sl[2], sl[3], sl[4], sl[5], sl[6], sl[7],
        ]))
        .ok(),
        _ => None,
    }
}

fn populate_derived_vars(
    lowered: &LoweredKernel,
    spec: &OpSpec,
    dims: &BTreeMap<String, usize>,
    raw_buffers: Option<&BTreeMap<String, Vec<u8>>>,
    env: &mut BTreeMap<u32, i64>,
) {
    let vt = &lowered.var_table;
    for _pass in 0..8 {
        let mut changed = false;
        for v in vt.all() {
            if env.contains_key(&v.id) {
                continue;
            }
            if let (Some(mn), Some(mx)) = (v.min_val, v.max_val)
                && mn == mx
            {
                env.insert(v.id, mn);
                changed = true;
                continue;
            }
            if let Some(def) = &v.linear_def
                && let Some(val) =
                    eval_linear_expr_i128(def, env).and_then(|x| i64::try_from(x).ok())
            {
                env.insert(v.id, val);
                changed = true;
                continue;
            }
            if let Some((cmp, then_e, else_e)) = &v.ite_def
                && let Some(cond) = eval_linear_cmp_exact(cmp, env)
            {
                let chosen = if cond { then_e } else { else_e };
                if let Some(val) =
                    eval_linear_expr_i128(chosen, env).and_then(|x| i64::try_from(x).ok())
                {
                    env.insert(v.id, val);
                    changed = true;
                    continue;
                }
            }
            if let Some(ar) = &v.array_read
                && let Some(bufs) = raw_buffers
                && let Some(bname) = lowered.buffer_names.get(&ar.src_buf_id)
                && let (Some(r), Some(c)) = (
                    eval_linear_expr_i128(&ar.row, env),
                    eval_linear_expr_i128(&ar.col, env),
                )
                && let Some(val) = read_concrete_int_buffer_elem(spec, dims, bufs, bname, r, c)
            {
                env.insert(v.id, val);
                changed = true;
                continue;
            }
        }
        for (expr, divisor, q_id, r_id) in vt.div_mod_entries() {
            if *divisor <= 0 {
                continue;
            }
            if let Some(val) = eval_linear_expr_i128(expr, env) {
                let d = i128::from(*divisor);
                let q = val.div_euclid(d);
                let r = val.rem_euclid(d);
                if !env.contains_key(q_id)
                    && let Ok(q64) = i64::try_from(q)
                {
                    env.insert(*q_id, q64);
                    changed = true;
                }
                if !env.contains_key(r_id)
                    && let Ok(r64) = i64::try_from(r)
                {
                    env.insert(*r_id, r64);
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_concrete_var_env(
    lowered: &LoweredKernel,
    spec: &OpSpec,
    launch: &LaunchBinding,
    dims: &BTreeMap<String, usize>,
    scalars_u64: &BTreeMap<String, u64>,
    raw_buffers: Option<&BTreeMap<String, Vec<u8>>>,
    cta: [u32; 3],
    tid: [u32; 3],
) -> BTreeMap<u32, i64> {
    let vt = &lowered.var_table;
    let mut env = BTreeMap::new();
    let grid = [
        resolve_grid_dim(&launch.grid[0], dims),
        resolve_grid_dim(&launch.grid[1], dims),
        resolve_grid_dim(&launch.grid[2], dims),
    ];
    let block = launch.block;
    let flat_tid = tid[0] + tid[1] * block[0] + tid[2] * block[0] * block[1];
    let warpid = flat_tid / 32;
    let laneid = flat_tid % 32;
    let cluster_ctas = launch.cluster_ctas.max(1);
    let cluster_rank = cta[0] % cluster_ctas;
    let cluster_id_x = cta[0] / cluster_ctas;

    let set_if = |env: &mut BTreeMap<u32, i64>, name: &str, val: i64| {
        if let Some(id) = vt.id_of(name) {
            env.insert(id, val);
        }
    };

    set_if(&mut env, "tid.x", i64::from(tid[0]));
    set_if(&mut env, "tid.y", i64::from(tid[1]));
    set_if(&mut env, "tid.z", i64::from(tid[2]));
    set_if(&mut env, "laneid", i64::from(laneid));
    set_if(&mut env, "warpid", i64::from(warpid));
    set_if(&mut env, "lane_group", i64::from(laneid / 4));
    for b in 0..5u32 {
        set_if(
            &mut env,
            &format!("lane_bit{b}"),
            i64::from((laneid >> b) & 1),
        );
    }
    set_if(&mut env, "ctaid.x", i64::from(cta[0]));
    set_if(&mut env, "ctaid.y", i64::from(cta[1]));
    set_if(&mut env, "ctaid.z", i64::from(cta[2]));
    set_if(&mut env, "nctaid.x", i64::from(grid[0]));
    set_if(&mut env, "nctaid.y", i64::from(grid[1]));
    set_if(&mut env, "nctaid.z", i64::from(grid[2]));
    set_if(&mut env, "cluster_ctarank", i64::from(cluster_rank));
    set_if(&mut env, "cluster_id.x", i64::from(cluster_id_x));

    for (dname, &dv) in dims {
        set_if(&mut env, dname, dv as i64);
    }
    for (sname, &sv) in scalars_u64 {
        if let Ok(sv_i64) = i64::try_from(sv) {
            set_if(&mut env, sname, sv_i64);
        }
    }

    populate_derived_vars(lowered, spec, dims, raw_buffers, &mut env);
    env
}

fn eval_physical_smem_byte_offset(
    byte_offset: &LinearExpr,
    swizzle: SwizzleKind,
    swizzle_row: &Option<LinearExpr>,
    env: &BTreeMap<u32, i64>,
) -> Option<i128> {
    let base = eval_linear_expr_i128(byte_offset, env)?;
    let bits: u32 = match swizzle {
        SwizzleKind::Linear | SwizzleKind::Pad16B => return Some(base),
        SwizzleKind::Xor32B => 1,
        SwizzleKind::Xor64B => 2,
        SwizzleKind::Xor128B => 3,
    };
    let row = eval_linear_expr_i128(swizzle_row.as_ref()?, env)?;
    let row_mask = (1i128 << bits) - 1;
    let r_mod = row.rem_euclid(1i128 << bits) & row_mask;
    let period = 16i128 << bits;
    let q = base.div_euclid(period);
    let in_period = base.rem_euclid(period);
    let rem16 = in_period.rem_euclid(16);
    let chunk = (in_period / 16) & row_mask;
    let swiz_chunk = chunk ^ r_mod;
    Some(q * period + swiz_chunk * 16 + rem16)
}

fn strided_axis_boxes_overlap(
    dim: i128,
    c1: i128,
    b1: u32,
    es1: u32,
    c2: i128,
    b2: u32,
    es2: u32,
) -> bool {
    if dim <= 0 || b1 == 0 || es1 == 0 || b2 == 0 || es2 == 0 {
        return false;
    }
    if es1 == 1 && es2 == 1 {
        let lo = 0i128.max(c1.max(c2));
        let hi = dim.min((c1 + i128::from(b1)).min(c2 + i128::from(b2)));
        return lo < hi;
    }
    let n1 = u64::from(b1).div_ceil(u64::from(es1));
    let n2 = u64::from(b2).div_ceil(u64::from(es2));
    for k1 in 0..n1 {
        let p = c1 + i128::from(k1) * i128::from(es1);
        if p < 0 || p >= dim {
            continue;
        }
        let delta = p - c2;
        if delta >= 0 && delta % i128::from(es2) == 0 {
            let k2 = (delta / i128::from(es2)) as u64;
            if k2 < n2 {
                return true;
            }
        }
    }
    false
}

fn loop_rank_i128(iv_coeff: i64, op: CmpOp, bound: i128, step: i64, iv: i128) -> i128 {
    let upward = matches!(op, CmpOp::Lt | CmpOp::Le) || (matches!(op, CmpOp::Ne) && step > 0);
    let sc = i128::from(iv_coeff) * iv;
    if upward { bound - sc } else { sc - bound }
}

fn check_loop_terminates_at_trip(
    loop_kind: LoopKind,
    bound: &LoopBound,
    env: &BTreeMap<u32, i64>,
    trip: i128,
) -> Option<bool> {
    if bound.iv_coeff <= 0
        || bound.step == 0
        || bound.min_repr > bound.max_repr
        || matches!(bound.op, CmpOp::Eq)
    {
        return Some(false);
    }
    let init = eval_linear_expr_i128(&bound.init, env)?;
    let bnd = eval_linear_expr_i128(&bound.bound, env)?;
    let min_r = i128::from(bound.min_repr);
    let max_r = i128::from(bound.max_repr);
    let step = i128::from(bound.step);
    let coeff = i128::from(bound.iv_coeff);
    let is_ne = matches!(bound.op, CmpOp::Ne);
    let is_do_while = matches!(loop_kind, LoopKind::DoWhile);

    let in_repr = |v: i128| v >= min_r && v <= max_r;
    if !in_repr(init) || (coeff > 1 && !in_repr(coeff * init)) {
        return Some(false);
    }
    if is_do_while {
        let init_next = init + step;
        if !in_repr(init_next) || (coeff > 1 && !in_repr(coeff * init_next)) {
            return Some(false);
        }
        if let Some(bg) = &bound.body_guard {
            let bg_rhs = eval_linear_expr_i128(&bg.rhs, env)?;
            if !eval_cmp_op_i128(bg.op, coeff * init, bg_rhs) {
                return Some(false);
            }
        }
    }
    if is_ne && loop_rank_i128(bound.iv_coeff, bound.op, bnd, bound.step, init) < 0 {
        return Some(false);
    }

    let iv = init + step * trip;
    let iv_next = iv + step;
    let rank_curr = loop_rank_i128(bound.iv_coeff, bound.op, bnd, bound.step, iv);
    let rank_next = loop_rank_i128(bound.iv_coeff, bound.op, bnd, bound.step, iv_next);

    let step_reaches =
        in_repr(iv) && eval_cmp_op_i128(bound.op, coeff * iv, bnd) && (!is_ne || rank_curr >= 0);
    if step_reaches {
        if rank_next >= rank_curr || rank_curr < 0 || !in_repr(iv_next) {
            return Some(false);
        }
        if coeff > 1 && !in_repr(coeff * iv_next) {
            return Some(false);
        }
        if is_do_while {
            let iv_next2 = iv_next + step;
            if !in_repr(iv_next2) || (coeff > 1 && !in_repr(coeff * iv_next2)) {
                return Some(false);
            }
        }
        if is_ne && rank_next < 0 {
            return Some(false);
        }
    }
    Some(true)
}

struct DirectEvalCtx<'a> {
    var_table: &'a VarTable,
    region_limits: &'a BTreeMap<u32, u32>,
    block: [u32; 3],
    cluster_ctas: u32,
    trip_override: Option<i64>,
    read_byte_override: Option<i64>,
}

fn threads_distinct(
    vt: &VarTable,
    env_a: &BTreeMap<u32, i64>,
    env_b: &BTreeMap<u32, i64>,
    names: &[&str],
) -> Option<bool> {
    let mut any_checked = false;
    for &name in names {
        if let Some(id) = vt.id_of(name)
            && let (Some(&va), Some(&vb)) = (env_a.get(&id), env_b.get(&id))
        {
            any_checked = true;
            if va != vb {
                return Some(true);
            }
        }
    }
    if any_checked { Some(false) } else { None }
}

/// Standalone direct Rust evaluator for `verikernel_core::ir::ArithObligation` (completely
/// independent of `smt.rs`). Returns `Some(true)` if the obligation holds on `(env_a, env_b)`,
/// `Some(false)` if falsified, or `None` if required variables are absent.
fn eval_arith_obligation_concrete(
    ob: &ArithObligation,
    env_a: &BTreeMap<u32, i64>,
    env_b: &BTreeMap<u32, i64>,
    ctx: &DirectEvalCtx<'_>,
) -> Option<bool> {
    match ob {
        ArithObligation::GlobalInBounds {
            dims,
            coords,
            box_dims,
            elem_strides,
            guards,
            ..
        } => {
            if !eval_guards_all_true(guards, env_a)? {
                return Some(true);
            }
            let rank = dims.len();
            if rank == 0
                || coords.len() != rank
                || box_dims.len() != rank
                || elem_strides.len() != rank
            {
                return Some(false);
            }
            for a in 0..rank {
                if box_dims[a] == 0 || elem_strides[a] == 0 {
                    return Some(false);
                }
                let c = eval_linear_expr_i128(&coords[a], env_a)?;
                let d = eval_linear_expr_i128(&dims[a], env_a)?;
                let cnt = u128::from(box_dims[a]).div_ceil(u128::from(elem_strides[a]));
                let max_off = ((cnt - 1) * u128::from(elem_strides[a])) as i128;
                if c < 0 || c + max_off >= d {
                    return Some(false);
                }
            }
            Some(true)
        }
        ArithObligation::U32OffsetNoOverflow {
            coords,
            dims,
            width_elems,
            elem_bytes,
            guards,
            ..
        } => {
            if !eval_guards_all_true(guards, env_a)? {
                return Some(true);
            }
            if dims.is_empty() || coords.len() != dims.len() || *elem_bytes == 0 {
                return Some(false);
            }
            let rank = dims.len();
            let mut coord_vals = Vec::with_capacity(rank);
            for c_e in coords {
                let cv = eval_linear_expr_i128(c_e, env_a)?;
                if cv < 0 {
                    return Some(false);
                }
                coord_vals.push(cv);
            }
            let mut off = coord_vals[rank - 1];
            for a in (0..rank - 1).rev() {
                let d = eval_linear_expr_i128(&dims[a], env_a)?;
                off = off.checked_mul(d)?.checked_add(coord_vals[a])?;
            }
            if off < 0 {
                return Some(false);
            }
            let end_bytes = off
                .checked_add(i128::from(*width_elems))?
                .checked_mul(i128::from(*elem_bytes))?;
            Some(end_bytes <= 4_294_967_296i128)
        }
        ArithObligation::NullSlotExcluded {
            slot_expr, guards, ..
        } => {
            if !eval_guards_all_true(guards, env_a)? {
                return Some(true);
            }
            let s = eval_linear_expr_i128(slot_expr, env_a)?;
            Some(s != 0)
        }
        ArithObligation::SharedInBounds {
            region_id,
            byte_offset,
            width_bytes,
            smem_limit,
            guards,
            ..
        } => {
            if !eval_guards_all_true(guards, env_a)? {
                return Some(true);
            }
            let Some(&reg_lim) = ctx.region_limits.get(region_id) else {
                return Some(false);
            };
            let limit = i128::from(reg_lim.min(*smem_limit));
            let off = eval_linear_expr_i128(byte_offset, env_a)?;
            let w = i128::from(*width_bytes);
            Some(off >= 0 && off + w <= limit)
        }
        ArithObligation::SharedAccessDisjoint {
            byte_offset,
            width_bytes,
            swizzle,
            swizzle_row,
            guards,
            other_byte_offset,
            other_width_bytes,
            other_swizzle,
            other_swizzle_row,
            other_guards,
            is_cluster,
            require_distinct_threads,
            atomic_same_addr_ok,
            ..
        } => {
            if !eval_guards_all_true(guards, env_a)? || !eval_guards_all_true(other_guards, env_b)?
            {
                return Some(true);
            }
            if *require_distinct_threads {
                let names: &[&str] = if *is_cluster {
                    &["tid.x", "tid.y", "tid.z", "cluster_ctarank"]
                } else {
                    &["tid.x", "tid.y", "tid.z"]
                };
                if !threads_distinct(ctx.var_table, env_a, env_b, names)? {
                    return Some(true);
                }
            }
            let o1 = eval_physical_smem_byte_offset(byte_offset, *swizzle, swizzle_row, env_a)?;
            let o2 = eval_physical_smem_byte_offset(
                other_byte_offset,
                *other_swizzle,
                other_swizzle_row,
                env_b,
            )?;
            let w1 = i128::from(*width_bytes);
            let w2 = i128::from(*other_width_bytes);
            let overlaps = o1 < o2 + w2 && o2 < o1 + w1;
            if !overlaps {
                return Some(true);
            }
            if *atomic_same_addr_ok && *width_bytes == *other_width_bytes && o1 == o2 {
                return Some(true);
            }
            Some(false)
        }
        ArithObligation::SharedReadInitialized {
            byte_offset,
            width_bytes,
            swizzle,
            swizzle_row,
            addr_lanes,
            guards,
            writers,
            ..
        } => {
            if !eval_guards_all_true(guards, env_a)? {
                return Some(true);
            }
            if let Some(lanes) = *addr_lanes
                && lanes < 32
                && let Some(lid) = ctx.var_table.id_of("laneid")
                && let Some(&lv) = env_a.get(&lid)
                && lv >= i64::from(lanes)
            {
                return Some(true);
            }
            if *width_bytes == 0 {
                return Some(true);
            }
            let r_phys = eval_physical_smem_byte_offset(byte_offset, *swizzle, swizzle_row, env_a)?;
            let bytes_to_check: Vec<i128> = if let Some(rb) = ctx.read_byte_override {
                let rb128 = i128::from(rb);
                if rb128 < r_phys || rb128 >= r_phys + i128::from(*width_bytes) {
                    return None;
                }
                vec![rb128]
            } else {
                (r_phys..(r_phys + i128::from(*width_bytes))).collect()
            };

            if writers.is_empty() {
                return Some(false);
            }

            // Enumerate concrete CTA/cluster writer coordinates to directly check byte coverage.
            let vt = ctx.var_table;
            let reader_rank = vt
                .id_of("cluster_ctarank")
                .and_then(|id| env_a.get(&id).copied())
                .unwrap_or(0);
            let block = ctx.block;
            let cluster_ctas = ctx.cluster_ctas.max(1);

            let make_writer_env =
                |tx: u32, ty: u32, tz: u32, rank_opt: Option<u32>| -> BTreeMap<u32, i64> {
                    let mut wenv = env_a.clone();
                    let flat = tx + ty * block[0] + tz * block[0] * block[1];
                    let lane = flat % 32;
                    let warp = flat / 32;
                    let set = |m: &mut BTreeMap<u32, i64>, name: &str, v: i64| {
                        if let Some(id) = vt.id_of(name) {
                            m.insert(id, v);
                        }
                    };
                    set(&mut wenv, "tid.x", i64::from(tx));
                    set(&mut wenv, "tid.y", i64::from(ty));
                    set(&mut wenv, "tid.z", i64::from(tz));
                    set(&mut wenv, "laneid", i64::from(lane));
                    set(&mut wenv, "warpid", i64::from(warp));
                    set(&mut wenv, "lane_group", i64::from(lane / 4));
                    for b in 0..5u32 {
                        set(
                            &mut wenv,
                            &format!("lane_bit{b}"),
                            i64::from((lane >> b) & 1),
                        );
                    }
                    if let Some(r) = rank_opt {
                        set(&mut wenv, "cluster_ctarank", i64::from(r));
                        if let (Some(cid_id), Some(cx_id)) =
                            (vt.id_of("cluster_id.x"), vt.id_of("ctaid.x"))
                            && let Some(&cid) = env_a.get(&cid_id)
                        {
                            wenv.insert(cx_id, cid * i64::from(cluster_ctas) + i64::from(r));
                        }
                    }
                    wenv
                };

            let mut covered_bytes: BTreeSet<i128> = BTreeSet::new();
            for w in writers {
                if w.width_bytes == 0 {
                    continue;
                }
                let is_remote = w.is_cluster && w.dest_rank.is_some();
                let ranks: Vec<Option<u32>> = if is_remote {
                    (0..cluster_ctas).map(Some).collect()
                } else {
                    vec![None]
                };
                for rank_opt in ranks {
                    for tz in 0..block[2] {
                        for ty in 0..block[1] {
                            for tx in 0..block[0] {
                                let wenv = make_writer_env(tx, ty, tz, rank_opt);
                                if eval_guards_all_true(&w.guards, &wenv) != Some(true) {
                                    continue;
                                }
                                if is_remote
                                    && let Some(dr) = &w.dest_rank
                                    && eval_linear_expr_i128(dr, &wenv)
                                        != Some(i128::from(reader_rank))
                                {
                                    continue;
                                }
                                let Some(w_phys) = eval_physical_smem_byte_offset(
                                    &w.byte_offset,
                                    w.swizzle,
                                    &w.swizzle_row,
                                    &wenv,
                                ) else {
                                    continue;
                                };
                                for &rb in &bytes_to_check {
                                    if rb >= w_phys && rb < w_phys + i128::from(w.width_bytes) {
                                        covered_bytes.insert(rb);
                                    }
                                }
                                if covered_bytes.len() == bytes_to_check.len() {
                                    return Some(true);
                                }
                            }
                        }
                    }
                }
            }
            Some(covered_bytes.len() == bytes_to_check.len())
        }
        ArithObligation::GlobalAccessDisjoint {
            dims,
            coords,
            box_dims,
            elem_strides,
            guards,
            other_coords,
            other_box_dims,
            other_elem_strides,
            other_guards,
            require_distinct_threads,
            atomic_same_addr_scope,
            ..
        } => {
            if !eval_guards_all_true(guards, env_a)? || !eval_guards_all_true(other_guards, env_b)?
            {
                return Some(true);
            }
            let rank = dims.len();
            if rank == 0
                || coords.len() != rank
                || box_dims.len() != rank
                || elem_strides.len() != rank
                || other_coords.len() != rank
                || other_box_dims.len() != rank
                || other_elem_strides.len() != rank
            {
                return Some(false);
            }
            if *require_distinct_threads
                && !threads_distinct(
                    ctx.var_table,
                    env_a,
                    env_b,
                    &["tid.x", "tid.y", "tid.z", "ctaid.x", "ctaid.y", "ctaid.z"],
                )?
            {
                return Some(true);
            }
            let mut same_coords = true;
            for d in 0..rank {
                let dim_v = eval_linear_expr_i128(&dims[d], env_a)?;
                let c1 = eval_linear_expr_i128(&coords[d], env_a)?;
                let c2 = eval_linear_expr_i128(&other_coords[d], env_b)?;
                if c1 != c2 {
                    same_coords = false;
                }
                if !strided_axis_boxes_overlap(
                    dim_v,
                    c1,
                    box_dims[d],
                    elem_strides[d],
                    c2,
                    other_box_dims[d],
                    other_elem_strides[d],
                ) {
                    return Some(true);
                }
            }
            let same_shape = box_dims == other_box_dims && elem_strides == other_elem_strides;
            if same_shape && same_coords {
                match atomic_same_addr_scope {
                    Some(AtomicScope::Gpu | AtomicScope::Sys) => return Some(true),
                    Some(AtomicScope::Cta) => {
                        let diff_cta = threads_distinct(
                            ctx.var_table,
                            env_a,
                            env_b,
                            &["ctaid.x", "ctaid.y", "ctaid.z"],
                        )?;
                        return Some(!diff_cta);
                    }
                    Some(AtomicScope::Cluster) => {
                        let x_name = if ctx.var_table.id_of("cluster_id.x").is_some() {
                            "cluster_id.x"
                        } else {
                            "ctaid.x"
                        };
                        let diff_cl = threads_distinct(
                            ctx.var_table,
                            env_a,
                            env_b,
                            &[x_name, "ctaid.y", "ctaid.z"],
                        )?;
                        return Some(!diff_cl);
                    }
                    None => {}
                }
            }
            Some(false)
        }
        ArithObligation::ClusterRankInBounds {
            dest_rank,
            cluster_ctas,
            guards,
            ..
        } => {
            if !eval_guards_all_true(guards, env_a)? {
                return Some(true);
            }
            let r = eval_linear_expr_i128(dest_rank, env_a)?;
            let ctas = i128::from((*cluster_ctas).max(1));
            Some(r >= 0 && r < ctas)
        }
        ArithObligation::Int32NoOverflow {
            expr,
            signed,
            guards,
            ..
        } => {
            if !eval_guards_all_true(guards, env_a)? {
                return Some(true);
            }
            let v = eval_linear_expr_i128(expr, env_a)?;
            if *signed {
                Some(v >= i128::from(i32::MIN) && v <= i128::from(i32::MAX))
            } else {
                Some(v >= 0 && v <= i128::from(u32::MAX))
            }
        }
        ArithObligation::TmaAligned {
            expr,
            align_bytes,
            guards,
            ..
        } => {
            if !eval_guards_all_true(guards, env_a)? {
                return Some(true);
            }
            if *align_bytes == 0 {
                return Some(false);
            }
            let v = eval_linear_expr_i128(expr, env_a)?;
            Some(v >= 0 && v % i128::from(*align_bytes) == 0)
        }
        ArithObligation::LoopTerminates {
            loop_kind,
            bound,
            guards,
            ..
        } => {
            if !eval_guards_all_true(guards, env_a)? {
                return Some(true);
            }
            if let Some(t) = ctx.trip_override {
                return check_loop_terminates_at_trip(
                    *loop_kind,
                    bound,
                    env_a,
                    i128::from(t.max(0)),
                );
            }
            // Check base trip 0, interior trip, and final trip before exit.
            let init = eval_linear_expr_i128(&bound.init, env_a)?;
            let bnd = eval_linear_expr_i128(&bound.bound, env_a)?;
            if !check_loop_terminates_at_trip(*loop_kind, bound, env_a, 0)? {
                return Some(false);
            }
            let mut k = 0i128;
            while k < 10_000 {
                let iv = init + i128::from(bound.step) * k;
                if !eval_cmp_op_i128(bound.op, i128::from(bound.iv_coeff) * iv, bnd) {
                    break;
                }
                if !check_loop_terminates_at_trip(*loop_kind, bound, env_a, k)? {
                    return Some(false);
                }
                k += 1;
            }
            if k >= 10_000 {
                return Some(false);
            }
            check_loop_terminates_at_trip(*loop_kind, bound, env_a, k)
        }
        ArithObligation::ElectOneUnique { guard, guards, .. } => {
            if !eval_guards_all_true(guards, env_a)? || !eval_guards_all_true(guards, env_b)? {
                return Some(true);
            }
            if !threads_distinct(ctx.var_table, env_a, env_b, &["tid.x", "tid.y", "tid.z"])? {
                return Some(true);
            }
            let a_ok = eval_linear_cmp_exact(guard, env_a)?;
            let b_ok = eval_linear_cmp_exact(guard, env_b)?;
            Some(!(a_ok && b_ok))
        }
        ArithObligation::MmaScaleMapping {
            kind,
            sfa_row_expr,
            sfb_col_expr,
            guards,
            ..
        } => {
            if !matches!(kind, MmaKind::M16N8K32MxFp8 | MmaKind::M16N8K64NvFp4) {
                return Some(true);
            }
            if !eval_guards_all_true(guards, env_a)? || !eval_guards_all_true(guards, env_b)? {
                return Some(true);
            }
            let vt = ctx.var_table;
            if let Some(wid) = vt.id_of("warpid")
                && env_a.get(&wid) != env_b.get(&wid)
            {
                return Some(true);
            }
            let lid = vt.id_of("laneid")?;
            if env_a.get(&lid)? == env_b.get(&lid)? {
                return Some(true);
            }
            let lg = vt.id_of("lane_group")?;
            let lb0 = vt.id_of("lane_bit0")?;
            let sfa_a = eval_linear_expr_i128(sfa_row_expr, env_a)?;
            let sfa_b = eval_linear_expr_i128(sfa_row_expr, env_b)?;
            let exp_sfa_a = i128::from(*env_a.get(&lg)?) + 8 * i128::from(*env_a.get(&lb0)?);
            let exp_sfa_b = i128::from(*env_b.get(&lg)?) + 8 * i128::from(*env_b.get(&lb0)?);
            let sfb_a = eval_linear_expr_i128(sfb_col_expr, env_a)?;
            let sfb_b = eval_linear_expr_i128(sfb_col_expr, env_b)?;
            let exp_sfb_a = i128::from(*env_a.get(&lg)?);
            let exp_sfb_b = i128::from(*env_b.get(&lg)?);
            Some(
                (sfa_a - exp_sfa_a) == (sfa_b - exp_sfa_b)
                    && (sfb_a - exp_sfb_a) == (sfb_b - exp_sfb_b),
            )
        }
    }
}

fn obligation_code_and_site(ob: &ArithObligation) -> (&'static str, u32) {
    match ob {
        ArithObligation::GlobalInBounds { site_id, .. } => ("GlobalInBounds", *site_id),
        ArithObligation::U32OffsetNoOverflow { site_id, .. } => ("U32OffsetNoOverflow", *site_id),
        ArithObligation::NullSlotExcluded { site_id, .. } => ("NullSlotExcluded", *site_id),
        ArithObligation::SharedInBounds { site_id, .. } => ("SharedInBounds", *site_id),
        ArithObligation::SharedAccessDisjoint {
            site_id, hazard, ..
        } => {
            let code = match hazard {
                SharedHazardKind::WriteDisjoint => "SharedWriteDisjoint",
                SharedHazardKind::InFlightAccess => "SharedMemoryInFlightAccess",
                SharedHazardKind::NeedsBarrier => "SharedMemoryNeedsBarrier",
                SharedHazardKind::DataRace => "SharedMemoryDataRace",
                SharedHazardKind::MbarrierOverlap => "SharedMbarrierOverlap",
            };
            (code, *site_id)
        }
        ArithObligation::SharedReadInitialized { site_id, .. } => {
            ("SharedReadInitialized", *site_id)
        }
        ArithObligation::GlobalAccessDisjoint { site_id, .. } => ("GlobalAccessDisjoint", *site_id),
        ArithObligation::ClusterRankInBounds { site_id, .. } => {
            ("ClusterRankOutOfBounds", *site_id)
        }
        ArithObligation::Int32NoOverflow { site_id, .. } => ("Int32AddressOverflow", *site_id),
        ArithObligation::TmaAligned { site_id, .. } => ("TmaAligned", *site_id),
        ArithObligation::LoopTerminates { site_id, .. } => ("LoopTerminates", *site_id),
        ArithObligation::ElectOneUnique { site_id, .. } => ("ElectOneUnique", *site_id),
        ArithObligation::MmaScaleMapping { site_id, .. } => ("MmaScaleMapping", *site_id),
    }
}

// ============================================================================
// Exact Arbitrary-Precision Signed Rational Oracle (`BigInt` / `BigRat`)
// for Zero-Fuzz Differential Checking of `verikernel_core::{algebra, numerics}`
// ============================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
struct BigUint {
    /// Little-endian base-`2^32` limbs with no trailing zero limbs.
    limbs: Vec<u32>,
}

impl BigUint {
    fn zero() -> Self {
        Self { limbs: Vec::new() }
    }

    fn one() -> Self {
        Self { limbs: vec![1] }
    }

    fn from_u128(mut v: u128) -> Self {
        let mut limbs = Vec::new();
        while v != 0 {
            limbs.push((v & 0xffff_ffff) as u32);
            v >>= 32;
        }
        Self { limbs }
    }

    fn is_zero(&self) -> bool {
        self.limbs.is_empty()
    }

    fn normalize(&mut self) {
        while self.limbs.last() == Some(&0) {
            self.limbs.pop();
        }
    }

    fn shl_bits(&self, shift: u32) -> Self {
        if self.is_zero() || shift == 0 {
            return self.clone();
        }
        let word_shift = (shift / 32) as usize;
        let bit_shift = shift % 32;
        let mut out = vec![0u32; word_shift + self.limbs.len() + 1];
        let mut carry = 0u64;
        for (i, &w) in self.limbs.iter().enumerate() {
            let v = (u64::from(w) << bit_shift) | carry;
            out[word_shift + i] = (v & 0xffff_ffff) as u32;
            carry = v >> 32;
        }
        if carry != 0 {
            out[word_shift + self.limbs.len()] = carry as u32;
        }
        let mut res = Self { limbs: out };
        res.normalize();
        res
    }

    fn add(&self, other: &Self) -> Self {
        let n = self.limbs.len().max(other.limbs.len());
        let mut out = Vec::with_capacity(n + 1);
        let mut carry = 0u64;
        for i in 0..n {
            let a = u64::from(self.limbs.get(i).copied().unwrap_or(0));
            let b = u64::from(other.limbs.get(i).copied().unwrap_or(0));
            let s = a + b + carry;
            out.push((s & 0xffff_ffff) as u32);
            carry = s >> 32;
        }
        if carry != 0 {
            out.push(carry as u32);
        }
        let mut res = Self { limbs: out };
        res.normalize();
        res
    }

    /// Requires `self >= other`.
    fn sub(&self, other: &Self) -> Self {
        let mut out = Vec::with_capacity(self.limbs.len());
        let mut borrow = 0i64;
        for i in 0..self.limbs.len() {
            let a = i64::from(self.limbs[i]);
            let b = i64::from(other.limbs.get(i).copied().unwrap_or(0));
            let mut diff = a - b - borrow;
            if diff < 0 {
                diff += 1i64 << 32;
                borrow = 1;
            } else {
                borrow = 0;
            }
            out.push(diff as u32);
        }
        assert_eq!(borrow, 0, "BigUint::sub underflow");
        let mut res = Self { limbs: out };
        res.normalize();
        res
    }

    fn mul(&self, other: &Self) -> Self {
        if self.is_zero() || other.is_zero() {
            return Self::zero();
        }
        let mut out = vec![0u32; self.limbs.len() + other.limbs.len()];
        for (i, &a) in self.limbs.iter().enumerate() {
            let mut carry = 0u64;
            for (j, &b) in other.limbs.iter().enumerate() {
                let prod = u64::from(a) * u64::from(b) + u64::from(out[i + j]) + carry;
                out[i + j] = (prod & 0xffff_ffff) as u32;
                carry = prod >> 32;
            }
            let mut k = i + other.limbs.len();
            while carry != 0 {
                let s = u64::from(out[k]) + carry;
                out[k] = (s & 0xffff_ffff) as u32;
                carry = s >> 32;
                k += 1;
            }
        }
        let mut res = Self { limbs: out };
        res.normalize();
        res
    }

    fn cmp_mag(&self, other: &Self) -> Ordering {
        if self.limbs.len() != other.limbs.len() {
            return self.limbs.len().cmp(&other.limbs.len());
        }
        for i in (0..self.limbs.len()).rev() {
            if self.limbs[i] != other.limbs[i] {
                return self.limbs[i].cmp(&other.limbs[i]);
            }
        }
        Ordering::Equal
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct BigInt {
    neg: bool,
    mag: BigUint,
}

impl BigInt {
    fn zero() -> Self {
        Self {
            neg: false,
            mag: BigUint::zero(),
        }
    }

    fn from_i128(v: i128) -> Self {
        if v == 0 {
            Self::zero()
        } else {
            Self {
                neg: v < 0,
                mag: BigUint::from_u128(v.unsigned_abs()),
            }
        }
    }

    fn is_zero(&self) -> bool {
        self.mag.is_zero()
    }

    fn neg(&self) -> Self {
        if self.is_zero() {
            Self::zero()
        } else {
            Self {
                neg: !self.neg,
                mag: self.mag.clone(),
            }
        }
    }

    fn abs(&self) -> Self {
        Self {
            neg: false,
            mag: self.mag.clone(),
        }
    }

    fn shl_bits(&self, shift: u32) -> Self {
        if self.is_zero() {
            Self::zero()
        } else {
            Self {
                neg: self.neg,
                mag: self.mag.shl_bits(shift),
            }
        }
    }

    fn add(&self, other: &Self) -> Self {
        if self.neg == other.neg {
            let mag = self.mag.add(&other.mag);
            Self {
                neg: !mag.is_zero() && self.neg,
                mag,
            }
        } else {
            match self.mag.cmp_mag(&other.mag) {
                Ordering::Equal => Self::zero(),
                Ordering::Greater => Self {
                    neg: self.neg,
                    mag: self.mag.sub(&other.mag),
                },
                Ordering::Less => Self {
                    neg: other.neg,
                    mag: other.mag.sub(&self.mag),
                },
            }
        }
    }

    fn mul(&self, other: &Self) -> Self {
        if self.is_zero() || other.is_zero() {
            Self::zero()
        } else {
            Self {
                neg: self.neg ^ other.neg,
                mag: self.mag.mul(&other.mag),
            }
        }
    }
}

impl Ord for BigInt {
    fn cmp(&self, other: &Self) -> Ordering {
        match (self.neg, other.neg) {
            (true, false) => Ordering::Less,
            (false, true) => Ordering::Greater,
            (false, false) => self.mag.cmp_mag(&other.mag),
            (true, true) => other.mag.cmp_mag(&self.mag),
        }
    }
}

impl PartialOrd for BigInt {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Exact rational `num / den` with strictly positive `den > 0`.
#[derive(Clone, Debug)]
struct BigRat {
    num: BigInt,
    den: BigUint,
}

impl BigRat {
    fn zero() -> Self {
        Self {
            num: BigInt::zero(),
            den: BigUint::one(),
        }
    }

    fn from_i128(v: i128) -> Self {
        Self {
            num: BigInt::from_i128(v),
            den: BigUint::one(),
        }
    }

    fn from_frac(num: i128, den: u128) -> Self {
        assert!(den > 0);
        Self {
            num: BigInt::from_i128(num),
            den: BigUint::from_u128(den),
        }
    }

    fn from_core_dy(d: CoreDy) -> Self {
        if d.m == 0 {
            return Self::zero();
        }
        let m = BigInt::from_i128(d.m);
        if d.e >= 0 {
            let sh = u32::try_from(d.e).expect("reasonable positive dyadic exponent");
            Self {
                num: m.shl_bits(sh),
                den: BigUint::one(),
            }
        } else {
            let sh = u32::try_from(-d.e).expect("reasonable negative dyadic exponent");
            Self {
                num: m,
                den: BigUint::one().shl_bits(sh),
            }
        }
    }

    fn is_zero(&self) -> bool {
        self.num.is_zero()
    }

    fn is_neg(&self) -> bool {
        self.num.neg
    }

    fn neg(&self) -> Self {
        Self {
            num: self.num.neg(),
            den: self.den.clone(),
        }
    }

    fn abs(&self) -> Self {
        Self {
            num: self.num.abs(),
            den: self.den.clone(),
        }
    }

    fn add(&self, other: &Self) -> Self {
        let b_den = BigInt {
            neg: false,
            mag: other.den.clone(),
        };
        let a_den = BigInt {
            neg: false,
            mag: self.den.clone(),
        };
        let num = self.num.mul(&b_den).add(&other.num.mul(&a_den));
        let den = self.den.mul(&other.den);
        Self { num, den }
    }

    fn sub(&self, other: &Self) -> Self {
        self.add(&other.neg())
    }

    fn mul(&self, other: &Self) -> Self {
        Self {
            num: self.num.mul(&other.num),
            den: self.den.mul(&other.den),
        }
    }

    fn div(&self, other: &Self) -> Self {
        assert!(!other.is_zero(), "BigRat division by zero");
        let o_den = BigInt {
            neg: false,
            mag: other.den.clone(),
        };
        let mut num = self.num.mul(&o_den);
        if other.num.neg {
            num = num.neg();
        }
        let den = self.den.mul(&other.num.mag);
        Self { num, den }
    }

    fn min_ref(&self, other: &Self) -> Self {
        if self <= other {
            self.clone()
        } else {
            other.clone()
        }
    }

    fn max_ref(&self, other: &Self) -> Self {
        if self >= other {
            self.clone()
        } else {
            other.clone()
        }
    }
}

impl PartialEq for BigRat {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for BigRat {}

impl Ord for BigRat {
    fn cmp(&self, other: &Self) -> Ordering {
        let lhs = self.num.mul(&BigInt {
            neg: false,
            mag: other.den.clone(),
        });
        let rhs = other.num.mul(&BigInt {
            neg: false,
            mag: self.den.clone(),
        });
        lhs.cmp(&rhs)
    }
}

impl PartialOrd for BigRat {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

fn check_env_sound_exact(e: CoreErrorEnvelope, h: &BigRat, x_star: &BigRat, m_star: &BigRat) {
    let ilo = BigRat::from_core_dy(e.ideal_lo);
    let ihi = BigRat::from_core_dy(e.ideal_hi);
    let mlo = BigRat::from_core_dy(e.mag_lo);
    let mhi = BigRat::from_core_dy(e.mag_hi);
    let erel = BigRat::from_core_dy(e.exact_rel);
    let eabs = BigRat::from_core_dy(e.exact_abs);
    let mrel = BigRat::from_core_dy(e.mag_rel);
    let mabs = BigRat::from_core_dy(e.mag_abs);
    let maxe = BigRat::from_core_dy(e.max_abs_err);

    assert!(ilo <= *x_star, "ideal_lo <= x_star failed");
    assert!(*x_star <= ihi, "x_star <= ideal_hi failed");
    assert!(mlo <= *m_star, "mag_lo <= m_star failed");
    assert!(*m_star <= mhi, "m_star <= mag_hi failed");
    let abs_x = x_star.abs();
    assert!(abs_x <= *m_star, "|x_star| <= m_star failed");

    let err = h.sub(x_star).abs();
    assert!(err <= maxe, "|h - x*| <= max_abs_err failed");
    assert!(
        err <= erel.mul(&abs_x).add(&eabs),
        "|h - x*| <= exact_rel * |x*| + exact_abs failed"
    );
    assert!(
        err <= mrel.mul(m_star).add(&mabs),
        "|h - x*| <= mag_rel * m* + mag_abs failed"
    );
}

// ============================================================================
// Layer 1 Helpers — Loop Mapping & CoreProgram Walkthrough
// ============================================================================

struct CollectedLoop<'a> {
    site_id: u32,
    loop_kind: LoopKind,
    bound: &'a LoopBound,
    enclosing_guards: Vec<LinearCmp>,
}

fn collect_core_loops<'a>(
    stmts: &'a [CoreStmt],
    guards: &mut Vec<LinearCmp>,
    out: &mut Vec<CollectedLoop<'a>>,
) {
    for st in stmts {
        match st {
            CoreStmt::Inst { .. } => {}
            CoreStmt::If {
                cond,
                then_body,
                else_body,
                ..
            } => {
                let mark = guards.len();
                for g in &cond.when_true {
                    guards.push(g.duplicate());
                }
                collect_core_loops(then_body, guards, out);
                guards.truncate(mark);
                for g in &cond.when_false {
                    guards.push(g.duplicate());
                }
                collect_core_loops(else_body, guards, out);
                guards.truncate(mark);
            }
            CoreStmt::ElectOne { guard, body, .. } => {
                let mark = guards.len();
                guards.push(guard.duplicate());
                collect_core_loops(body, guards, out);
                guards.truncate(mark);
            }
            CoreStmt::Loop {
                site_id,
                loop_kind,
                bound,
                body,
                ..
            } => {
                if let Some(b) = bound {
                    out.push(CollectedLoop {
                        site_id: *site_id,
                        loop_kind: *loop_kind,
                        bound: b,
                        enclosing_guards: guards.iter().map(LinearCmp::duplicate).collect(),
                    });
                }
                collect_core_loops(body, guards, out);
            }
        }
    }
}

fn map_loop_site_to_header_pc(lowered: &LoweredKernel, loop_site_id: u32) -> Option<usize> {
    // Map normalized statement index -> flat simulator PC (`insts` index).
    let mut stmt_to_pc: BTreeMap<usize, usize> = BTreeMap::new();
    let mut pc = 0usize;
    for (sidx, st) in lowered.entry.stmts.iter().enumerate() {
        if matches!(st, PtxStmt::Inst(_)) {
            stmt_to_pc.insert(sidx, pc);
            pc += 1;
        }
    }

    for (&header_bb, shape) in &lowered.cfg.loop_shapes {
        let cond_bb = match shape {
            verikernel::ptx::CanonicalLoopShape::PreTested { .. } => header_bb,
            verikernel::ptx::CanonicalLoopShape::BottomTested {
                latch_cond_bb,
                header_has_exit,
                ..
            } => {
                if *header_has_exit {
                    header_bb
                } else {
                    *latch_cond_bb
                }
            }
            verikernel::ptx::CanonicalLoopShape::MbarrierSpin { .. } => continue,
        };
        if let verikernel::ptx::Terminator::CondBranch { line, .. } =
            lowered.cfg.blocks[cond_bb].term
            && line == loop_site_id
            && let Some(&first_stmt) = lowered.cfg.blocks[header_bb].inst_indices.first()
        {
            return stmt_to_pc.get(&first_stmt).copied();
        }
    }
    None
}

// ============================================================================
// LAYER 1: Lowered CoreProgram Footprint vs. Traced Simulation (All 46 Specs)
// ============================================================================

#[test]
fn layer1_lowered_core_program_matches_traced_simulation_all_46_corpus() {
    let cases = load_all_46_corpus_cases();
    assert_eq!(cases.len(), 46);

    let mut total_launches_checked = 0usize;
    let mut total_global_accesses_checked = 0usize;
    let mut total_shared_accesses_checked = 0usize;
    let mut total_loops_checked = 0usize;
    let mut total_null_slot_runs_checked = 0usize;

    for (idx, case) in cases.iter().enumerate() {
        let module = parse_ptx(&case.ptx_clean)
            .unwrap_or_else(|e| panic!("parse clean `{}`: {e:?}", case.name));
        let lowered = lower_entry_to_core(&module, &case.spec, &case.launch_clean)
            .unwrap_or_else(|e| panic!("lower clean `{}`: {e}", case.name));
        let obligations = emit_verified_obligations(&lowered.core_prog, &lowered.launch_contract)
            .unwrap_or_else(|v| {
                panic!("emit_verified_obligations failed on `{}`: {v:?}", case.name)
            });
        assert!(
            !obligations.is_empty() || !lowered.launch_contract.buffers.is_empty(),
            "expected lowered contract/obligations for `{}`",
            case.name
        );

        let nom_dims = choose_dims_for_profile(&case.spec, &case.launch_clean, DimProfile::Nominal);
        let alt_dims = choose_dims_for_profile(
            &case.spec,
            &case.launch_clean,
            DimProfile::RemainderOrAlternate,
        );
        let has_null_slot = lowered
            .launch_contract
            .buffers
            .iter()
            .any(|b| b.null_slot_protected);

        let mut runs: Vec<(BTreeMap<String, usize>, InputMode, u64)> =
            vec![(nom_dims.clone(), InputMode::Random, 0x1000 + idx as u64)];
        if alt_dims != nom_dims {
            runs.push((alt_dims, InputMode::Random, 0x2000 + idx as u64));
        }
        if has_null_slot {
            runs.push((nom_dims, InputMode::AllNullSlot, 0x3000 + idx as u64));
            total_null_slot_runs_checked += 1;
        }

        let mut core_loops = Vec::new();
        let mut gstack = Vec::new();
        collect_core_loops(&lowered.core_prog.body, &mut gstack, &mut core_loops);

        for (run_dims, mode, seed) in runs {
            let synth = synthesize_launch(case, run_dims, mode, seed);
            let (_sim_out, trace) = run_sim_traced(
                &module,
                &case.spec,
                &case.launch_clean,
                &synth.dims,
                &synth.sim_cfg,
            )
            .unwrap_or_else(|e| {
                panic!(
                    "simulate_grid_traced failed on `{}` (mode={mode:?}, dims={:?}): {e}",
                    case.name, synth.dims
                )
            });

            // 1. Cross-check every concrete global access against lowered BufferContract bounds,
            //    read-only vs writable contract, and NullSlotExcluded invariants.
            let grid_env = build_concrete_var_env(
                &lowered,
                &case.spec,
                &case.launch_clean,
                &synth.dims,
                &synth.concrete.scalars_u64,
                Some(&synth.concrete.raw_buffers),
                [0, 0, 0],
                [0, 0, 0],
            );
            let mut contract_by_name: BTreeMap<
                String,
                (&verikernel_core::ir::BufferContract, u64, u64),
            > = BTreeMap::new();
            for bc in &lowered.launch_contract.buffers {
                let bname = lowered
                    .buffer_names
                    .get(&bc.buf_id)
                    .unwrap_or_else(|| panic!("missing buffer_names for id {}", bc.buf_id))
                    .clone();
                let mut total_elems = 1u64;
                let mut outer_dim = 1u64;
                for (di, dim_expr) in bc.dims.iter().enumerate() {
                    let dv = eval_linear_expr_i128(dim_expr, &grid_env).unwrap_or_else(|| {
                        panic!(
                            "failed eval BufferContract dim on `{}` `{bname}`",
                            case.name
                        )
                    });
                    assert!(dv > 0, "non-positive dim {dv} on `{}` `{bname}`", case.name);
                    let d_u64 = dv as u64;
                    total_elems = total_elems.checked_mul(d_u64).expect("dim overflow");
                    if di + 1 == bc.dims.len() {
                        outer_dim = d_u64;
                    }
                }
                let total_bytes = total_elems
                    .checked_mul(u64::from(bc.elem_bytes))
                    .expect("byte len overflow");
                if let Some(sim_buf) = synth.sim_cfg.buffers.get(&bname) {
                    assert_eq!(
                        total_bytes,
                        sim_buf.len() as u64,
                        "BufferContract byte size mismatch on `{}` `{bname}`",
                        case.name
                    );
                }
                let slot0_bytes = total_bytes / outer_dim.max(1);
                contract_by_name.insert(bname, (bc, total_bytes, slot0_bytes));
            }

            assert!(
                !trace.global_accesses.is_empty(),
                "expected recorded global accesses on `{}`",
                case.name
            );
            for acc in &trace.global_accesses {
                let (bc, total_bytes, slot0_bytes) =
                    contract_by_name.get(&acc.buf_name).unwrap_or_else(|| {
                        panic!(
                            "traced global access to undeclared buffer `{}` in `{}`",
                            acc.buf_name, case.name
                        )
                    });
                let end = acc
                    .byte_offset
                    .checked_add(u64::from(acc.access_bytes))
                    .expect("access offset overflow");
                assert!(
                    end <= *total_bytes,
                    "OOB global access in `{}` `{}`: [{}..{}) > {total_bytes}",
                    case.name,
                    acc.buf_name,
                    acc.byte_offset,
                    end
                );
                if acc.is_write {
                    assert!(
                        bc.writable,
                        "write to read-only buffer `{}` in `{}`",
                        acc.buf_name, case.name
                    );
                    if bc.null_slot_protected {
                        assert_ne!(
                            mode,
                            InputMode::AllNullSlot,
                            "AllNullSlot launch wrote to null_slot_protected `{}` in `{}` at off={}",
                            acc.buf_name,
                            case.name,
                            acc.byte_offset
                        );
                        assert!(
                            acc.byte_offset >= *slot0_bytes,
                            "write touched null slot 0 ([0..{slot0_bytes})) of `{}` in `{}` at off={}",
                            acc.buf_name,
                            case.name,
                            acc.byte_offset
                        );
                    }
                }
            }
            total_global_accesses_checked += trace.global_accesses.len();
            total_shared_accesses_checked += trace.shared_accesses.len();

            // 2. Verify zero uninitialized shared-memory reads across all 46 clean kernels!
            assert!(
                trace.uninitialized_shared_reads.is_empty(),
                "clean kernel `{}` (mode={mode:?}, dims={:?}) had {} uninitialized shared reads: {:?}",
                case.name,
                synth.dims,
                trace.uninitialized_shared_reads.len(),
                &trace.uninitialized_shared_reads[..trace.uninitialized_shared_reads.len().min(4)]
            );

            // 3. Cross-check every lowered CoreStmt::Loop LoopBound against observed backedge counts!
            for cl in &core_loops {
                let header_pc =
                    map_loop_site_to_header_pc(&lowered, cl.site_id).unwrap_or_else(|| {
                        panic!(
                            "failed mapping CoreStmt::Loop site_id={} to PC in `{}`",
                            cl.site_id, case.name
                        )
                    });
                let mut expected_backedges = 0u64;
                let g = synth.sim_cfg.grid;
                let b = synth.sim_cfg.block;
                for bz in 0..g[2] {
                    for by in 0..g[1] {
                        for bx in 0..g[0] {
                            for tz in 0..b[2] {
                                for ty in 0..b[1] {
                                    for tx in 0..b[0] {
                                        let env = build_concrete_var_env(
                                            &lowered,
                                            &case.spec,
                                            &case.launch_clean,
                                            &synth.dims,
                                            &synth.concrete.scalars_u64,
                                            Some(&synth.concrete.raw_buffers),
                                            [bx, by, bz],
                                            [tx, ty, tz],
                                        );
                                        if eval_guards_all_true(&cl.enclosing_guards, &env)
                                            != Some(true)
                                        {
                                            continue;
                                        }
                                        let init = eval_linear_expr_i128(&cl.bound.init, &env)
                                            .expect("eval loop init");
                                        let bnd = eval_linear_expr_i128(&cl.bound.bound, &env)
                                            .expect("eval loop bound");
                                        let mut trips = 0u64;
                                        loop {
                                            let iv = init
                                                + i128::from(cl.bound.step) * i128::from(trips);
                                            let cond = eval_cmp_op_i128(
                                                cl.bound.op,
                                                i128::from(cl.bound.iv_coeff) * iv,
                                                bnd,
                                            );
                                            if !cond {
                                                break;
                                            }
                                            trips += 1;
                                            assert!(
                                                trips < 100_000,
                                                "LoopBound exceeded trip cap on `{}` ({:?})",
                                                case.name,
                                                cl.loop_kind
                                            );
                                        }
                                        expected_backedges += trips;
                                    }
                                }
                            }
                        }
                    }
                }
                let observed = trace
                    .loop_backedge_counts
                    .get(&header_pc)
                    .copied()
                    .unwrap_or(0);
                assert_eq!(
                    observed, expected_backedges,
                    "LoopBound backedge count mismatch in `{}` (header_pc={header_pc}, dims={:?}): observed={observed}, expected={expected_backedges}",
                    case.name, synth.dims
                );
                total_loops_checked += 1;
            }

            total_launches_checked += 1;
        }
    }

    // Verify that `simulate_grid_traced` catches genuine uninitialized shared reads on
    // every adversarial mutant whose expected failure code is `SharedReadInitialized`.
    let uninit_case = cases
        .iter()
        .find(|c| {
            c.mutant
                .as_ref()
                .is_some_and(|m| m.expected_code == "SharedReadInitialized")
        })
        .expect("find SharedReadInitialized mutant");
    let uninit_mut = uninit_case.mutant.as_ref().expect("mutant bundle");
    let mut_mod = parse_ptx(&uninit_mut.ptx_mutant).expect("parse uninit mutant");
    let dims = choose_dims_for_profile(
        &uninit_case.spec,
        &uninit_mut.launch_mutant,
        DimProfile::Nominal,
    );
    let synth = synthesize_launch(uninit_case, dims, InputMode::Random, 0xbad0);
    let (_, mut_trace) =
        simulate_grid_traced(&mut_mod, &uninit_mut.launch_mutant.entry, &synth.sim_cfg)
            .expect("simulate uninit mutant");
    assert!(
        !mut_trace.uninitialized_shared_reads.is_empty(),
        "expected traced simulation to detect uninitialized shared reads on `{}` mutant",
        uninit_case.name
    );

    eprintln!(
        "Layer 1 PASS: 46/46 corpus specs, {total_launches_checked} traced launches ({total_null_slot_runs_checked} all-null-slot), {total_global_accesses_checked} global accesses, {total_shared_accesses_checked} shared accesses, {total_loops_checked} LoopBound checks, mutant uninit-read detections={}",
        mut_trace.uninitialized_shared_reads.len()
    );
}

// ============================================================================
// LAYER 2: 3-Way Differential Check (eval_op_spec_with_magnitude vs.
// simulate_grid vs. verikernel_core::{algebra, numerics})
// ============================================================================

fn decode_sim_buffer_f64(bytes: &[u8], dtype: SpecDType, count: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let v = match dtype {
            SpecDType::F32 => f64::from(f32::from_le_bytes([
                bytes[i * 4],
                bytes[i * 4 + 1],
                bytes[i * 4 + 2],
                bytes[i * 4 + 3],
            ])),
            SpecDType::Bf16 => f64::from(bf16_to_f32(u16::from_le_bytes([
                bytes[i * 2],
                bytes[i * 2 + 1],
            ]))),
            SpecDType::F16 => f64::from(f16_to_f32(u16::from_le_bytes([
                bytes[i * 2],
                bytes[i * 2 + 1],
            ]))),
            SpecDType::U32 => f64::from(u32::from_le_bytes([
                bytes[i * 4],
                bytes[i * 4 + 1],
                bytes[i * 4 + 2],
                bytes[i * 4 + 3],
            ])),
            SpecDType::I32 => f64::from(i32::from_le_bytes([
                bytes[i * 4],
                bytes[i * 4 + 1],
                bytes[i * 4 + 2],
                bytes[i * 4 + 3],
            ])),
            SpecDType::U16 => f64::from(u16::from_le_bytes([bytes[i * 2], bytes[i * 2 + 1]])),
            SpecDType::U8 => f64::from(bytes[i]),
            SpecDType::U64 => u64::from_le_bytes([
                bytes[i * 8],
                bytes[i * 8 + 1],
                bytes[i * 8 + 2],
                bytes[i * 8 + 3],
                bytes[i * 8 + 4],
                bytes[i * 8 + 5],
                bytes[i * 8 + 6],
                bytes[i * 8 + 7],
            ]) as f64,
            other => panic!("unexpected output buffer dtype {other:?}"),
        };
        out.push(v);
    }
    out
}

fn eval_core_math_f64(e: &CoreMathExpr, env: &dyn Fn(u32) -> f64) -> f64 {
    match e {
        CoreMathExpr::Const(c) => (c.num as f64) / (c.den as f64),
        CoreMathExpr::Atom(id) => {
            if *id == CORE_LOG2E_ATOM_ID {
                std::f64::consts::LOG2_E
            } else {
                env(*id)
            }
        }
        CoreMathExpr::Unary(op, inner) => {
            let x = eval_core_math_f64(inner, env);
            match op {
                CoreUnaryOp::Neg => -x,
                CoreUnaryOp::Abs => x.abs(),
                CoreUnaryOp::Sqrt => x.sqrt(),
                CoreUnaryOp::Exp => x.exp(),
                CoreUnaryOp::Exp2 => x.exp2(),
                CoreUnaryOp::Sigmoid => 1.0 / (1.0 + (-x).exp()),
                CoreUnaryOp::Silu => x / (1.0 + (-x).exp()),
                CoreUnaryOp::OpaqueNonneg(k) => x.abs() + f64::from(*k) + 0.5,
                CoreUnaryOp::OpaqueAbsBounded(_) => x.tanh(),
                CoreUnaryOp::OpaqueSigned(_) => x * 0.75 - 0.25,
            }
        }
        CoreMathExpr::Binary(op, l, r) => {
            let a = eval_core_math_f64(l, env);
            let b = eval_core_math_f64(r, env);
            match op {
                CoreBinOp::Add => a + b,
                CoreBinOp::Sub => a - b,
                CoreBinOp::Mul => a * b,
                CoreBinOp::Div => a / b,
                CoreBinOp::Max => a.max(b),
                CoreBinOp::Min => a.min(b),
            }
        }
        CoreMathExpr::Fma(a, b, c) => {
            eval_core_math_f64(a, env) * eval_core_math_f64(b, env) + eval_core_math_f64(c, env)
        }
        CoreMathExpr::Ite(cid, t, f) => {
            if cid % 2 == 0 {
                eval_core_math_f64(t, env)
            } else {
                eval_core_math_f64(f, env)
            }
        }
        CoreMathExpr::ReduceSum {
            var_id,
            lo,
            hi,
            body,
        } => {
            let mut acc = 0.0;
            for k in *lo..*hi {
                acc +=
                    eval_core_math_f64(body, &|id| if id == *var_id { k as f64 } else { env(id) });
            }
            acc
        }
        CoreMathExpr::ReduceMax {
            var_id,
            lo,
            hi,
            body,
        } => (*lo..*hi)
            .map(|k| eval_core_math_f64(body, &|id| if id == *var_id { k as f64 } else { env(id) }))
            .fold(f64::NEG_INFINITY, f64::max),
        CoreMathExpr::ReduceMin {
            var_id,
            lo,
            hi,
            body,
        } => (*lo..*hi)
            .map(|k| eval_core_math_f64(body, &|id| if id == *var_id { k as f64 } else { env(id) }))
            .fold(f64::INFINITY, f64::min),
    }
}

fn eval_core_math_rat(e: &CoreMathExpr, env: &dyn Fn(u32) -> BigRat) -> Option<BigRat> {
    match e {
        CoreMathExpr::Const(c) => Some(BigRat::from_frac(c.num, c.den)),
        CoreMathExpr::Atom(id) => {
            if *id == CORE_LOG2E_ATOM_ID {
                None
            } else {
                Some(env(*id))
            }
        }
        CoreMathExpr::Unary(op, inner) => {
            let x = eval_core_math_rat(inner, env)?;
            match op {
                CoreUnaryOp::Neg => Some(x.neg()),
                CoreUnaryOp::Abs => Some(x.abs()),
                CoreUnaryOp::OpaqueNonneg(k) => Some(
                    x.abs()
                        .add(&BigRat::from_i128(i128::from(*k)))
                        .add(&BigRat::from_frac(1, 2)),
                ),
                CoreUnaryOp::OpaqueSigned(_) => Some(
                    x.mul(&BigRat::from_frac(3, 4))
                        .sub(&BigRat::from_frac(1, 4)),
                ),
                _ => None,
            }
        }
        CoreMathExpr::Binary(op, l, r) => {
            let a = eval_core_math_rat(l, env)?;
            let b = eval_core_math_rat(r, env)?;
            match op {
                CoreBinOp::Add => Some(a.add(&b)),
                CoreBinOp::Sub => Some(a.sub(&b)),
                CoreBinOp::Mul => Some(a.mul(&b)),
                CoreBinOp::Div => {
                    if b.is_zero() {
                        None
                    } else {
                        Some(a.div(&b))
                    }
                }
                CoreBinOp::Max => Some(a.max_ref(&b)),
                CoreBinOp::Min => Some(a.min_ref(&b)),
            }
        }
        CoreMathExpr::Fma(a, b, c) => {
            let va = eval_core_math_rat(a, env)?;
            let vb = eval_core_math_rat(b, env)?;
            let vc = eval_core_math_rat(c, env)?;
            Some(va.mul(&vb).add(&vc))
        }
        CoreMathExpr::Ite(cid, t, f) => {
            if cid % 2 == 0 {
                eval_core_math_rat(t, env)
            } else {
                eval_core_math_rat(f, env)
            }
        }
        CoreMathExpr::ReduceSum {
            var_id,
            lo,
            hi,
            body,
        } => {
            let mut acc = BigRat::zero();
            for k in *lo..*hi {
                let term = eval_core_math_rat(body, &|id| {
                    if id == *var_id {
                        BigRat::from_i128(i128::from(k))
                    } else {
                        env(id)
                    }
                })?;
                acc = acc.add(&term);
            }
            Some(acc)
        }
        CoreMathExpr::ReduceMax {
            var_id,
            lo,
            hi,
            body,
        } => {
            let mut best: Option<BigRat> = None;
            for k in *lo..*hi {
                let term = eval_core_math_rat(body, &|id| {
                    if id == *var_id {
                        BigRat::from_i128(i128::from(k))
                    } else {
                        env(id)
                    }
                })?;
                best = Some(match best {
                    Some(b) => b.max_ref(&term),
                    None => term,
                });
            }
            best
        }
        CoreMathExpr::ReduceMin {
            var_id,
            lo,
            hi,
            body,
        } => {
            let mut best: Option<BigRat> = None;
            for k in *lo..*hi {
                let term = eval_core_math_rat(body, &|id| {
                    if id == *var_id {
                        BigRat::from_i128(i128::from(k))
                    } else {
                        env(id)
                    }
                })?;
                best = Some(match best {
                    Some(b) => b.min_ref(&term),
                    None => term,
                });
            }
            best
        }
    }
}

fn gen_small_rat(rng: &mut DetRng) -> CoreRat {
    let num = rng.next_range_i64(-9, 9) as i128;
    let den = [1u128, 2, 3, 4, 5, 8][rng.next_usize(6)];
    core_rat_try_reduce(num, den).expect("non-zero den")
}

fn gen_random_core_expr(rng: &mut DetRng, depth: usize, pure_rational: bool) -> CoreMathExpr {
    if depth == 0 {
        return match rng.next_usize(3) {
            0 => CoreMathExpr::Const(gen_small_rat(rng)),
            _ => CoreMathExpr::Atom(1 + rng.next_usize(5) as u32),
        };
    }

    if pure_rational {
        match rng.next_usize(11) {
            0 => CoreMathExpr::Const(gen_small_rat(rng)),
            1 => CoreMathExpr::Atom(1 + rng.next_usize(5) as u32),
            2 => CoreMathExpr::Unary(
                CoreUnaryOp::Neg,
                Box::new(gen_random_core_expr(rng, depth - 1, true)),
            ),
            3 => CoreMathExpr::Unary(
                CoreUnaryOp::Abs,
                Box::new(gen_random_core_expr(rng, depth - 1, true)),
            ),
            4 => {
                let op = [
                    CoreBinOp::Add,
                    CoreBinOp::Sub,
                    CoreBinOp::Mul,
                    CoreBinOp::Max,
                    CoreBinOp::Min,
                ][rng.next_usize(5)];
                CoreMathExpr::Binary(
                    op,
                    Box::new(gen_random_core_expr(rng, depth - 1, true)),
                    Box::new(gen_random_core_expr(rng, depth - 1, true)),
                )
            }
            5 => {
                // Strictly positive denominator: |d| + 1/2 so rational division never divides by 0.
                let num = gen_random_core_expr(rng, depth - 1, true);
                let den_base = gen_random_core_expr(rng, depth - 1, true);
                let den = CoreMathExpr::Binary(
                    CoreBinOp::Add,
                    Box::new(CoreMathExpr::Unary(CoreUnaryOp::Abs, Box::new(den_base))),
                    Box::new(CoreMathExpr::Const(
                        core_rat_try_reduce(1, 2).expect("non-zero den"),
                    )),
                );
                CoreMathExpr::Binary(CoreBinOp::Div, Box::new(num), Box::new(den))
            }
            6 => CoreMathExpr::Fma(
                Box::new(gen_random_core_expr(rng, depth - 1, true)),
                Box::new(gen_random_core_expr(rng, depth - 1, true)),
                Box::new(gen_random_core_expr(rng, depth - 1, true)),
            ),
            7 => CoreMathExpr::Ite(
                rng.next_usize(4) as u32,
                Box::new(gen_random_core_expr(rng, depth - 1, true)),
                Box::new(gen_random_core_expr(rng, depth - 1, true)),
            ),
            8 => {
                // Trigger fraction-sum / adjacent-reduction-fusion / polynomial cancellation rules.
                let a = gen_random_core_expr(rng, depth - 1, true);
                let b = gen_random_core_expr(rng, depth - 1, true);
                let c_den = CoreMathExpr::Binary(
                    CoreBinOp::Add,
                    Box::new(CoreMathExpr::Unary(
                        CoreUnaryOp::Abs,
                        Box::new(CoreMathExpr::Atom(1 + rng.next_usize(4) as u32)),
                    )),
                    Box::new(CoreMathExpr::Const(CoreRat { num: 1, den: 1 })),
                );
                CoreMathExpr::Binary(
                    CoreBinOp::Add,
                    Box::new(CoreMathExpr::Binary(
                        CoreBinOp::Div,
                        Box::new(a),
                        Box::new(verikernel_core::algebra::dup_expr(&c_den)),
                    )),
                    Box::new(CoreMathExpr::Binary(
                        CoreBinOp::Div,
                        Box::new(b),
                        Box::new(c_den),
                    )),
                )
            }
            9 => {
                let lo = rng.next_range_i64(-2, 1);
                let hi = lo + rng.next_range_i64(1, 4);
                let vid = 10 + (depth as u32);
                let body = CoreMathExpr::Binary(
                    CoreBinOp::Add,
                    Box::new(CoreMathExpr::Binary(
                        CoreBinOp::Mul,
                        Box::new(CoreMathExpr::Atom(1 + rng.next_usize(4) as u32)),
                        Box::new(CoreMathExpr::Atom(vid)),
                    )),
                    Box::new(CoreMathExpr::Const(gen_small_rat(rng))),
                );
                CoreMathExpr::ReduceSum {
                    var_id: vid,
                    lo,
                    hi,
                    body: Box::new(body),
                }
            }
            _ => {
                let lo = rng.next_range_i64(-2, 1);
                let hi = lo + rng.next_range_i64(1, 4);
                let vid = 20 + (depth as u32);
                let body = CoreMathExpr::Binary(
                    CoreBinOp::Sub,
                    Box::new(CoreMathExpr::Atom(vid)),
                    Box::new(CoreMathExpr::Atom(1 + rng.next_usize(4) as u32)),
                );
                if rng.next_usize(2) == 0 {
                    CoreMathExpr::ReduceMax {
                        var_id: vid,
                        lo,
                        hi,
                        body: Box::new(body),
                    }
                } else {
                    CoreMathExpr::ReduceMin {
                        var_id: vid,
                        lo,
                        hi,
                        body: Box::new(body),
                    }
                }
            }
        }
    } else {
        match rng.next_usize(12) {
            0..=4 => gen_random_core_expr(rng, depth, true),
            5 => {
                // Bounded argument to exp/exp2 via sigmoid/abs-clamped leaf to avoid f64 overflow.
                let leaf = CoreMathExpr::Atom(1 + rng.next_usize(5) as u32);
                let scaled = CoreMathExpr::Binary(
                    CoreBinOp::Mul,
                    Box::new(leaf),
                    Box::new(CoreMathExpr::Const(
                        core_rat_try_reduce(1, 2).expect("non-zero den"),
                    )),
                );
                if rng.next_usize(2) == 0 {
                    CoreMathExpr::Unary(CoreUnaryOp::Exp, Box::new(scaled))
                } else {
                    CoreMathExpr::Unary(
                        CoreUnaryOp::Exp2,
                        Box::new(CoreMathExpr::Binary(
                            CoreBinOp::Mul,
                            Box::new(scaled),
                            Box::new(CoreMathExpr::Atom(CORE_LOG2E_ATOM_ID)),
                        )),
                    )
                }
            }
            6 => {
                // `sqrt(|e| + 1/4)` — strictly positive domain.
                let inner = gen_random_core_expr(rng, depth - 1, true);
                CoreMathExpr::Unary(
                    CoreUnaryOp::Sqrt,
                    Box::new(CoreMathExpr::Binary(
                        CoreBinOp::Add,
                        Box::new(CoreMathExpr::Unary(CoreUnaryOp::Abs, Box::new(inner))),
                        Box::new(CoreMathExpr::Const(
                            core_rat_try_reduce(1, 4).expect("non-zero den"),
                        )),
                    )),
                )
            }
            7 => {
                // Trigger `1 / (1 + exp(-x)) -> sigmoid(x)` or `x / (1 + exp(-x)) -> silu(x)`.
                let x = CoreMathExpr::Atom(1 + rng.next_usize(5) as u32);
                let denom = CoreMathExpr::Binary(
                    CoreBinOp::Add,
                    Box::new(CoreMathExpr::Const(CoreRat { num: 1, den: 1 })),
                    Box::new(CoreMathExpr::Unary(
                        CoreUnaryOp::Exp,
                        Box::new(CoreMathExpr::Unary(
                            CoreUnaryOp::Neg,
                            Box::new(verikernel_core::algebra::dup_expr(&x)),
                        )),
                    )),
                );
                let num = if rng.next_usize(2) == 0 {
                    CoreMathExpr::Const(CoreRat { num: 1, den: 1 })
                } else {
                    x
                };
                CoreMathExpr::Binary(CoreBinOp::Div, Box::new(num), Box::new(denom))
            }
            8 => {
                let x = CoreMathExpr::Atom(1 + rng.next_usize(5) as u32);
                CoreMathExpr::Unary(
                    if rng.next_usize(2) == 0 {
                        CoreUnaryOp::Sigmoid
                    } else {
                        CoreUnaryOp::Silu
                    },
                    Box::new(x),
                )
            }
            9 => {
                let x = gen_random_core_expr(rng, depth - 1, true);
                let op = [
                    CoreUnaryOp::OpaqueNonneg(rng.next_usize(3) as u32),
                    CoreUnaryOp::OpaqueAbsBounded(rng.next_usize(3) as u32),
                    CoreUnaryOp::OpaqueSigned(rng.next_usize(3) as u32),
                ][rng.next_usize(3)];
                CoreMathExpr::Unary(op, Box::new(x))
            }
            10 => {
                // Adjacent ReduceSum fusion trigger.
                let vid = 30;
                let split = rng.next_range_i64(1, 4);
                let r1 = CoreMathExpr::ReduceSum {
                    var_id: vid,
                    lo: 0,
                    hi: split,
                    body: Box::new(CoreMathExpr::Binary(
                        CoreBinOp::Mul,
                        Box::new(CoreMathExpr::Atom(1)),
                        Box::new(CoreMathExpr::Atom(vid)),
                    )),
                };
                let r2 = CoreMathExpr::ReduceSum {
                    var_id: vid,
                    lo: split,
                    hi: split + 3,
                    body: Box::new(CoreMathExpr::Binary(
                        CoreBinOp::Mul,
                        Box::new(CoreMathExpr::Atom(1)),
                        Box::new(CoreMathExpr::Atom(vid)),
                    )),
                };
                CoreMathExpr::Binary(CoreBinOp::Add, Box::new(r2), Box::new(r1))
            }
            _ => {
                let a = gen_random_core_expr(rng, depth - 1, false);
                let b = gen_random_core_expr(rng, depth - 1, false);
                let op = [
                    CoreBinOp::Add,
                    CoreBinOp::Sub,
                    CoreBinOp::Max,
                    CoreBinOp::Min,
                ][rng.next_usize(4)];
                CoreMathExpr::Binary(op, Box::new(a), Box::new(b))
            }
        }
    }
}

fn gen_nonneg_dy(rng: &mut DetRng, max_m: i128, min_e: i64, max_e: i64) -> CoreDy {
    let m = rng.next_range_i64(0, max_m as i64) as i128;
    let e = rng.next_range_i64(min_e, max_e);
    CoreDy { m, e }
}

fn gen_signed_dy(rng: &mut DetRng, max_m: i128, min_e: i64, max_e: i64) -> CoreDy {
    let m = rng.next_range_i64(-(max_m as i64), max_m as i64) as i128;
    let e = rng.next_range_i64(min_e, max_e);
    CoreDy { m, e }
}

/// Generates a well-formed `CoreErrorEnvelope` together with a concrete rational triple
/// `(h, x_star, m_star)` provably satisfying `env_sound(env, h, x_star, m_star)` near the tight
/// boundary of the envelope.
fn gen_sound_envelope_and_sample(
    rng: &mut DetRng,
    force_same_sign: bool,
) -> (CoreErrorEnvelope, BigRat, BigRat, BigRat) {
    let (ilo, ihi) = if force_same_sign {
        let a = gen_nonneg_dy(rng, 64, -4, 1);
        let b = gen_nonneg_dy(rng, 64, -4, 1);
        let (lo, hi) = if BigRat::from_core_dy(a) <= BigRat::from_core_dy(b) {
            (a, b)
        } else {
            (b, a)
        };
        if rng.next_usize(2) == 0 {
            (lo, hi)
        } else {
            (CoreDy { m: -hi.m, e: hi.e }, CoreDy { m: -lo.m, e: lo.e })
        }
    } else {
        let a = gen_signed_dy(rng, 64, -4, 1);
        let b = gen_signed_dy(rng, 64, -4, 1);
        if BigRat::from_core_dy(a) <= BigRat::from_core_dy(b) {
            (a, b)
        } else {
            (b, a)
        }
    };

    let ilo_r = BigRat::from_core_dy(ilo);
    let ihi_r = BigRat::from_core_dy(ihi);
    // Pick `x_star` inside `[ilo, ihi]` via exact rational convex combination `t / 8`.
    let t = rng.next_range_i64(0, 8) as i128;
    let x_star = ilo_r
        .mul(&BigRat::from_frac(8 - t, 8))
        .add(&ihi_r.mul(&BigRat::from_frac(t, 8)));

    let abs_x = x_star.abs();
    let mag_extra = if force_same_sign {
        BigRat::zero()
    } else {
        BigRat::from_core_dy(gen_nonneg_dy(rng, 16, -4, 0))
    };
    let m_star = abs_x.add(&mag_extra);

    let max_abs_ideal = ilo_r.abs().max_ref(&ihi_r.abs());
    let mag_lo = CoreDy::zero();
    let mag_hi_raw = CoreDy { m: 128, e: 2 };
    let mag_hi = if m_star <= BigRat::from_core_dy(mag_hi_raw)
        && max_abs_ideal <= BigRat::from_core_dy(mag_hi_raw)
    {
        mag_hi_raw
    } else {
        CoreDy { m: 1024, e: 4 }
    };

    let exact_rel = gen_nonneg_dy(rng, 16, -12, -4);
    let exact_abs = gen_nonneg_dy(rng, 16, -12, -4);
    let mag_rel = gen_nonneg_dy(rng, 16, -12, -4);
    let mag_abs = gen_nonneg_dy(rng, 16, -12, -4);
    let max_abs_err = gen_nonneg_dy(rng, 32, -8, -1);

    let raw_env = CoreErrorEnvelope {
        ideal_lo: ilo,
        ideal_hi: ihi,
        mag_lo,
        mag_hi,
        exact_rel,
        exact_abs,
        mag_rel,
        mag_abs,
        max_abs_err,
    };
    let env = core_env_tighten(raw_env).expect("core_env_tighten valid envelope");

    // Choose `h` at the tightest allowed error boundary so every clause is actively stressed!
    let bound_ex = BigRat::from_core_dy(env.exact_rel)
        .mul(&abs_x)
        .add(&BigRat::from_core_dy(env.exact_abs));
    let bound_mag = BigRat::from_core_dy(env.mag_rel)
        .mul(&m_star)
        .add(&BigRat::from_core_dy(env.mag_abs));
    let bound_max = BigRat::from_core_dy(env.max_abs_err);
    let allowed = bound_ex.min_ref(&bound_mag).min_ref(&bound_max);
    let h = if rng.next_usize(2) == 0 {
        x_star.add(&allowed)
    } else {
        x_star.sub(&allowed)
    };
    check_env_sound_exact(env, &h, &x_star, &m_star);
    (env, h, x_star, m_star)
}

#[test]
fn layer2_differential_spec_sim_and_core_algebra_numerics_all_46_corpus() {
    let cases = load_all_46_corpus_cases();
    assert_eq!(cases.len(), 46);

    let modes = [
        (InputMode::Random, 0x2001_u64),
        (InputMode::Negative, 0x2002_u64),
        (InputMode::Cancellation, 0x2003_u64),
        (InputMode::SubnormalAndBoundary, 0x2004_u64),
    ];

    let mut total_spec_sim_runs = 0usize;
    let mut total_output_elems_checked = 0usize;
    let mut total_toleranced_elems_checked = 0usize;

    // Clean corpus differential check (46 specs x 4 input modes): `eval_op_spec_with_magnitude` vs. `simulate_grid`.
    for case in &cases {
        let module = parse_ptx(&case.ptx_clean)
            .unwrap_or_else(|e| panic!("parse clean `{}`: {e:?}", case.name));
        let dims = choose_dims_for_profile(&case.spec, &case.launch_clean, DimProfile::Nominal);

        for &(mode, seed) in &modes {
            let synth = synthesize_launch(case, dims.clone(), mode, seed);
            let eval_out =
                eval_op_spec_with_magnitude(&case.spec, &synth.concrete).unwrap_or_else(|e| {
                    panic!(
                        "eval_op_spec_with_magnitude failed on `{}` (mode={mode:?}): {e}",
                        case.name
                    )
                });
            let sim_out = run_sim(
                &module,
                &case.spec,
                &case.launch_clean,
                &synth.dims,
                &synth.sim_cfg,
            )
            .unwrap_or_else(|e| {
                panic!(
                    "simulate_grid failed on `{}` (mode={mode:?}): {e}",
                    case.name
                )
            });

            for p in &case.spec.params {
                let ParamSpec::Buffer {
                    name: bname,
                    dtype,
                    access,
                    tolerance: buf_tol,
                    ..
                } = p
                else {
                    continue;
                };
                if !matches!(access, BufferAccess::Out | BufferAccess::InOut) {
                    continue;
                }
                let Some(exp_with_mag) = eval_out.get(bname) else {
                    continue;
                };
                let got_bytes = sim_out
                    .buffers
                    .get(bname)
                    .unwrap_or_else(|| panic!("missing sim buffer `{bname}` in `{}`", case.name));
                assert_eq!(
                    exp_with_mag.exact.len(),
                    exp_with_mag.magnitude.len(),
                    "exact/magnitude length mismatch on `{}` `{bname}`",
                    case.name
                );
                let sim_vals = decode_sim_buffer_f64(got_bytes, *dtype, exp_with_mag.exact.len());
                let eff_tol = (*buf_tol).or(case.spec.numerics.tolerance);

                for (i, &y_sim) in sim_vals.iter().enumerate() {
                    let y_exact = exp_with_mag.exact[i];
                    let y_mag = exp_with_mag.magnitude[i];

                    assert!(
                        y_mag >= 0.0,
                        "negative magnitude {y_mag} on `{}` `{bname}`[{i}] (mode={mode:?})",
                        case.name
                    );
                    assert!(
                        y_exact.abs() <= y_mag,
                        "|y_exact| <= y_mag failed on `{}` `{bname}`[{i}] (mode={mode:?}): |{y_exact}| > {y_mag}",
                        case.name
                    );

                    if case.spec.numerics.require_finite {
                        assert!(
                            y_sim.is_finite(),
                            "non-finite sim output {y_sim} on `{}` `{bname}`[{i}] (mode={mode:?})",
                            case.name
                        );
                    }

                    let diff = (y_sim - y_exact).abs();
                    if let Some(tol) = eff_tol {
                        let ref_scale = match tol.scale {
                            ToleranceScale::Exact => y_exact.abs(),
                            ToleranceScale::Magnitude => y_mag,
                        };
                        let bound = tol.abs_tol + tol.rel_tol * ref_scale;
                        assert!(
                            diff <= bound,
                            "ErrorTolerance violated on `{}` `{bname}`[{i}] (mode={mode:?}): |{y_sim} - {y_exact}| = {diff} > {bound} (abs_tol={}, rel_tol={}, scale={:?}, ref={ref_scale})",
                            case.name,
                            tol.abs_tol,
                            tol.rel_tol,
                            tol.scale
                        );
                        total_toleranced_elems_checked += 1;
                    } else if !dtype.is_float_or_quant() {
                        assert_eq!(
                            y_sim, y_exact,
                            "integer output mismatch on `{}` `{bname}`[{i}] (mode={mode:?})",
                            case.name
                        );
                    } else {
                        let base_tol = match dtype {
                            SpecDType::F32 => 5e-4_f64,
                            SpecDType::Bf16 | SpecDType::F16 => 2e-2_f64,
                            _ => 1e-6_f64,
                        };
                        assert!(
                            diff <= base_tol * (1.0 + y_mag),
                            "sim/spec mismatch on `{}` `{bname}`[{i}] (mode={mode:?}): sim={y_sim}, exact={y_exact}, mag={y_mag}, diff={diff}",
                            case.name
                        );
                    }
                    total_output_elems_checked += 1;
                }
            }
            total_spec_sim_runs += 1;
        }
    }

    // Randomized `verikernel_core::algebra` differential checks (1,000 seeded expression trees).
    let mut rng = DetRng::new(0x0a1b_2c3d_4e5f_6071);
    let rat_envs: [[BigRat; 6]; 3] = [
        [
            BigRat::zero(),
            BigRat::from_frac(-5, 4),
            BigRat::from_frac(3, 2),
            BigRat::from_frac(-1, 3),
            BigRat::from_frac(7, 8),
            BigRat::from_frac(-2, 5),
        ],
        [
            BigRat::zero(),
            BigRat::from_frac(9, 4),
            BigRat::from_frac(-7, 4),
            BigRat::from_frac(1, 2),
            BigRat::from_frac(-3, 5),
            BigRat::from_frac(5, 3),
        ],
        [
            BigRat::zero(),
            BigRat::from_frac(-1, 8),
            BigRat::from_frac(-3, 8),
            BigRat::from_frac(2, 3),
            BigRat::from_frac(1, 4),
            BigRat::from_frac(-7, 6),
        ],
    ];
    let f64_envs: [[f64; 6]; 3] = [
        [0.0, -1.25, 1.5, -0.333_333_333_333_333_3, 0.875, -0.4],
        [0.0, 2.25, -1.75, 0.5, -0.6, 1.666_666_666_666_666_7],
        [
            0.0,
            -0.125,
            -0.375,
            0.666_666_666_666_666_6,
            0.25,
            -1.166_666_666_666_666_7,
        ],
    ];

    let mut algebra_checks = 0usize;
    for i in 0..1000usize {
        let pure_rat = i < 500;
        let depth = 1 + rng.next_usize(3);
        let expr = gen_random_core_expr(&mut rng, depth, pure_rat);
        let bw = canonicalize_bitwise_core(&expr);
        let bw2 = canonicalize_bitwise_core(&bw);
        assert_eq!(
            bw, bw2,
            "canonicalize_bitwise_core not idempotent at seed #{i}"
        );
        let alg = canonicalize_algebraic_core(&expr);
        let dual = magnitude_dual_core(&expr);

        if pure_rat {
            for vals in &rat_envs {
                let lookup = |id: u32| vals[(id as usize) % vals.len()].clone();
                let v = eval_core_math_rat(&expr, &lookup).expect("exact rat eval");
                let v_bw = eval_core_math_rat(&bw, &lookup).expect("exact rat eval bw");
                let v_alg = eval_core_math_rat(&alg, &lookup).expect("exact rat eval alg");
                let m = eval_core_math_rat(&dual, &lookup).expect("exact rat eval dual");
                assert_eq!(v_bw, v, "exact rat bitwise canon mismatch at #{i}");
                assert_eq!(v_alg, v, "exact rat algebraic canon mismatch at #{i}");
                assert!(!m.is_neg(), "exact rat M(e) < 0 at #{i}");
                assert!(v.abs() <= m, "exact rat |e| <= M(e) failed at #{i}");
            }
        } else {
            for vals in &f64_envs {
                let lookup = |id: u32| vals[(id as usize) % vals.len()];
                let v = eval_core_math_f64(&expr, &lookup);
                let v_bw = eval_core_math_f64(&bw, &lookup);
                let v_alg = eval_core_math_f64(&alg, &lookup);
                let m = eval_core_math_f64(&dual, &lookup);
                assert!(
                    v.is_finite() && m.is_finite(),
                    "non-finite f64 eval at #{i}"
                );
                assert_eq!(
                    v_bw, v,
                    "bitwise canon f64 mismatch at #{i}: bw={v_bw} vs orig={v}"
                );
                let tol = 1e-9 * (1.0 + m.abs());
                assert!(
                    (v_alg - v).abs() <= tol,
                    "algebraic canon f64 mismatch at #{i}: alg={v_alg} vs orig={v}, mag={m}"
                );
                assert!(m >= -1e-12, "f64 M(e) < 0 at #{i}: m={m}");
                assert!(
                    v.abs() <= m + 1e-12 * (1.0 + m),
                    "f64 |e| <= M(e) failed at #{i}: |{v}| > {m}"
                );
            }
        }
        algebra_checks += 1;
    }

    // Randomized `verikernel_core::numerics` exact `BigRat` differential checks (1,000 seeded instances).
    let mut certify_checks = 0usize;
    let mut certify_true_count = 0usize;
    let mut envelope_combinator_checks = 0usize;

    for i in 0..1000usize {
        // 1. `certify_affine_bound` across randomized bounds + explicit interior-kink cases.
        let (s_min, s_max, e_rel, e_abs, max_e, abs_tol, rel_tol) = if i % 5 == 0 {
            // Deliberately construct an interior kink `s_kink = (max_e - e_abs) / e_rel in (s_min, s_max)`.
            let s_min = gen_nonneg_dy(&mut rng, 16, -4, 0);
            let span = CoreDy {
                m: rng.next_range_i64(4, 32) as i128,
                e: 0,
            };
            let s_max = verikernel_core::numerics::dy_add_up(s_min, span).expect("s_max");
            let e_rel = CoreDy {
                m: rng.next_range_i64(2, 16) as i128,
                e: -2,
            };
            let e_abs = gen_nonneg_dy(&mut rng, 8, -4, 0);
            let mid_k = CoreDy {
                m: rng.next_range_i64(1, 3) as i128,
                e: 0,
            };
            let s_mid = verikernel_core::numerics::dy_add_up(s_min, mid_k).expect("s_mid");
            let max_e = verikernel_core::numerics::dy_add_up(
                verikernel_core::numerics::dy_mul_up(e_rel, s_mid).expect("mul"),
                e_abs,
            )
            .expect("max_e");
            let abs_tol = gen_nonneg_dy(&mut rng, 32, -3, 1);
            let rel_tol = gen_nonneg_dy(&mut rng, 16, -3, 0);
            (s_min, s_max, e_rel, e_abs, max_e, abs_tol, rel_tol)
        } else {
            let a = gen_nonneg_dy(&mut rng, 64, -6, 2);
            let b = gen_nonneg_dy(&mut rng, 64, -6, 2);
            let (s_min, s_max) = if BigRat::from_core_dy(a) <= BigRat::from_core_dy(b) {
                (a, b)
            } else {
                (b, a)
            };
            let e_rel = gen_nonneg_dy(&mut rng, 32, -8, 1);
            let e_abs = gen_nonneg_dy(&mut rng, 32, -8, 1);
            let max_e = gen_nonneg_dy(&mut rng, 64, -6, 3);
            let abs_tol = gen_nonneg_dy(&mut rng, 64, -6, 3);
            let rel_tol = gen_nonneg_dy(&mut rng, 32, -8, 2);
            (s_min, s_max, e_rel, e_abs, max_e, abs_tol, rel_tol)
        };

        let certified = certify_affine_bound(s_min, s_max, e_rel, e_abs, max_e, abs_tol, rel_tol);
        if certified {
            certify_true_count += 1;
            let r_smin = BigRat::from_core_dy(s_min);
            let r_smax = BigRat::from_core_dy(s_max);
            let r_er = BigRat::from_core_dy(e_rel);
            let r_ea = BigRat::from_core_dy(e_abs);
            let r_me = BigRat::from_core_dy(max_e);
            let r_at = BigRat::from_core_dy(abs_tol);
            let r_rt = BigRat::from_core_dy(rel_tol);

            let mut sample_points = vec![r_smin.clone(), r_smax.clone()];
            for k in 1..=7i128 {
                let s = r_smin
                    .mul(&BigRat::from_frac(8 - k, 8))
                    .add(&r_smax.mul(&BigRat::from_frac(k, 8)));
                sample_points.push(s);
            }
            if !r_er.is_zero() && r_ea < r_me {
                let s_kink = r_me.sub(&r_ea).div(&r_er);
                if s_kink >= r_smin && s_kink <= r_smax {
                    sample_points.push(s_kink);
                }
            }
            for s in &sample_points {
                let lhs = r_me.min_ref(&r_er.mul(s).add(&r_ea));
                let rhs = r_at.add(&r_rt.mul(s));
                assert!(
                    lhs <= rhs,
                    "certify_affine_bound returned true but violated exact inequality at sample #{i}"
                );
            }
        }
        certify_checks += 1;

        // 2. All 7 `CoreErrorEnvelope` combinators verified in exact `BigRat`.
        let (env_a, ha, xa, ma) = gen_sound_envelope_and_sample(&mut rng, false);
        let (env_b, hb, xb, mb) = gen_sound_envelope_and_sample(&mut rng, false);

        // compose_local_error
        let d_rel = gen_nonneg_dy(&mut rng, 16, -12, -4);
        let d_abs = gen_nonneg_dy(&mut rng, 16, -12, -4);
        if let Some(out) = compose_local_error(env_a, d_rel, d_abs) {
            let local_err = BigRat::from_core_dy(d_rel)
                .mul(&ha.abs())
                .add(&BigRat::from_core_dy(d_abs));
            let h_comp = if i % 2 == 0 {
                ha.add(&local_err)
            } else {
                ha.sub(&local_err)
            };
            check_env_sound_exact(out, &h_comp, &xa, &ma);
            envelope_combinator_checks += 1;
        }

        // against_rounded_spec (sign-preserving perturbation `|y_spec - xa| <= u * |xa| + eta`)
        let u_cast = gen_nonneg_dy(&mut rng, 15, -8, -4);
        let eta_cast = gen_nonneg_dy(&mut rng, 8, -12, -5);
        if let Some(out) = against_rounded_spec(env_a, u_cast, eta_cast) {
            let max_shift = BigRat::from_core_dy(u_cast)
                .mul(&xa.abs())
                .add(&BigRat::from_core_dy(eta_cast));
            let y_spec = if xa.is_zero() {
                BigRat::zero()
            } else if xa.is_neg() {
                xa.sub(&max_shift).min_ref(&BigRat::zero())
            } else {
                xa.add(&max_shift).max_ref(&BigRat::zero())
            };
            let new_mag = ma.max_ref(&y_spec.abs());
            check_env_sound_exact(out, &ha, &y_spec, &new_mag);
            envelope_combinator_checks += 1;
        }

        // err_add_unrounded
        if let Some(out) = err_add_unrounded(env_a, env_b) {
            check_env_sound_exact(out, &ha.add(&hb), &xa.add(&xb), &ma.add(&mb));
            envelope_combinator_checks += 1;
        }

        // err_mul_unrounded (general + same_operand)
        if let Some(out) = err_mul_unrounded(env_a, env_b, false) {
            check_env_sound_exact(out, &ha.mul(&hb), &xa.mul(&xb), &ma.mul(&mb));
            envelope_combinator_checks += 1;
        }
        if let Some(out) = err_mul_unrounded(env_a, env_a, true) {
            check_env_sound_exact(out, &ha.mul(&ha), &xa.mul(&xa), &ma.mul(&ma));
            envelope_combinator_checks += 1;
        }

        // err_minmax (max + min)
        if let Some(out) = err_minmax(env_a, env_b, true) {
            check_env_sound_exact(out, &ha.max_ref(&hb), &xa.max_ref(&xb), &ma.max_ref(&mb));
            envelope_combinator_checks += 1;
        }
        if let Some(out) = err_minmax(env_a, env_b, false) {
            check_env_sound_exact(out, &ha.min_ref(&hb), &xa.min_ref(&xb), &ma.max_ref(&mb));
            envelope_combinator_checks += 1;
        }

        // err_mma_dot_scale + err_mma_step (both mixed-sign canceling sums and same-sign sums)
        let same_sign = i % 2 == 0;
        let k_len = if same_sign {
            [1i64, 4, 8, 16][rng.next_usize(4)]
        } else {
            [2i64, 4, 8, 16][rng.next_usize(4)]
        };
        let (prod_env, sum_h, sum_x, sum_m) = if same_sign {
            let (pe, hp, xp, mp) = gen_sound_envelope_and_sample(&mut rng, true);
            let k_rat = BigRat::from_i128(i128::from(k_len));
            (pe, hp.mul(&k_rat), xp.mul(&k_rat), mp.mul(&k_rat))
        } else {
            // Build a zero-straddling interval `[ilo, ihi]` (`ilo < 0 < ihi`) and sum `k_len`
            // opposite-sign terms with constructive error so `sum_x` cancels while `sum_m` grows.
            let neg_mag = gen_nonneg_dy(&mut rng, 48, -4, 0);
            let pos_mag = gen_nonneg_dy(&mut rng, 48, -4, 0);
            let ilo = CoreDy {
                m: -(neg_mag.m.max(1)),
                e: neg_mag.e,
            };
            let ihi = CoreDy {
                m: pos_mag.m.max(1),
                e: pos_mag.e,
            };
            let ilo_r = BigRat::from_core_dy(ilo);
            let ihi_r = BigRat::from_core_dy(ihi);
            let raw_env = CoreErrorEnvelope {
                ideal_lo: ilo,
                ideal_hi: ihi,
                mag_lo: CoreDy::zero(),
                mag_hi: CoreDy { m: 1024, e: 4 },
                exact_rel: gen_nonneg_dy(&mut rng, 16, -12, -4),
                exact_abs: gen_nonneg_dy(&mut rng, 16, -12, -4),
                mag_rel: gen_nonneg_dy(&mut rng, 16, -12, -4),
                mag_abs: gen_nonneg_dy(&mut rng, 16, -12, -4),
                max_abs_err: gen_nonneg_dy(&mut rng, 32, -8, -1),
            };
            let pe = core_env_tighten(raw_env).expect("core_env_tighten mixed-sign envelope");
            let mut sh = BigRat::zero();
            let mut sx = BigRat::zero();
            let mut sm = BigRat::zero();
            let err_sign_pos = i % 4 == 1;
            for j in 0..(k_len as usize) {
                let x_j = if j % 2 == 0 {
                    ilo_r.clone()
                } else {
                    ihi_r.clone()
                };
                let abs_xj = x_j.abs();
                let m_j = abs_xj.add(&BigRat::from_core_dy(gen_nonneg_dy(&mut rng, 8, -4, -1)));
                let bound_ex = BigRat::from_core_dy(pe.exact_rel)
                    .mul(&abs_xj)
                    .add(&BigRat::from_core_dy(pe.exact_abs));
                let bound_mag = BigRat::from_core_dy(pe.mag_rel)
                    .mul(&m_j)
                    .add(&BigRat::from_core_dy(pe.mag_abs));
                let bound_max = BigRat::from_core_dy(pe.max_abs_err);
                let allowed = bound_ex.min_ref(&bound_mag).min_ref(&bound_max);
                let h_j = if err_sign_pos {
                    x_j.add(&allowed)
                } else {
                    x_j.sub(&allowed)
                };
                check_env_sound_exact(pe, &h_j, &x_j, &m_j);
                sh = sh.add(&h_j);
                sx = sx.add(&x_j);
                sm = sm.add(&m_j);
            }
            (pe, sh, sx, sm)
        };
        if let Some(dot_out) = err_mma_dot_scale(prod_env, k_len) {
            check_env_sound_exact(dot_out, &sum_h, &sum_x, &sum_m);
            envelope_combinator_checks += 1;

            let step_rel = gen_nonneg_dy(&mut rng, 16, -12, -5);
            let step_abs = gen_nonneg_dy(&mut rng, 16, -12, -5);
            if let Some(step_out) = err_mma_step(dot_out, step_rel, step_abs, same_sign) {
                let dz = sum_h.sub(&sum_x).abs();
                let step_err = BigRat::from_core_dy(step_rel)
                    .mul(&sum_m.add(&dz))
                    .add(&BigRat::from_core_dy(step_abs));
                let h_step = if i % 3 == 0 {
                    sum_h.add(&step_err)
                } else {
                    sum_h.sub(&step_err)
                };
                check_env_sound_exact(step_out, &h_step, &sum_x, &sum_m);
                envelope_combinator_checks += 1;
            }
        }
    }

    // Explicit interior-kink traps for `certify_affine_bound`:
    // both endpoints `s_min` and `s_max` pass strictly, while the interior kink
    // `s_kink = (max_e - e_abs) / e_rel` violates the affine bound (`false`), and raising
    // `abs_tol` just enough to cover the kink flips certification to `true`.
    let mut kink_traps_checked = 0usize;
    for k_idx in 0..100usize {
        let s_min = CoreDy {
            m: rng.next_range_i64(0, 4) as i128,
            e: 0,
        };
        let d_left = rng.next_range_i64(2, 8) as i128;
        let d_right = rng.next_range_i64(2, 8) as i128;
        let s_kink = CoreDy {
            m: s_min.m + d_left,
            e: 0,
        };
        let s_max = CoreDy {
            m: s_kink.m + d_right,
            e: 0,
        };
        // `e_rel = 2`, `e_abs = 0`, `max_e = 2 * s_kink`.
        let e_rel = CoreDy { m: 2, e: 0 };
        let e_abs = CoreDy::zero();
        let max_e = CoreDy {
            m: 2 * s_kink.m,
            e: 0,
        };
        // `rel_tol = 1`:
        //   At `s_min`: `lhs = 2*s_min`, `rhs = abs_tol + s_min` -> need `abs_tol > s_min`.
        //   At `s_kink`: `lhs = 2*s_kink`, `rhs = abs_tol + s_kink` -> fails iff `abs_tol < s_kink`.
        //   At `s_max`: `lhs = 2*s_kink`, `rhs = abs_tol + s_kink + d_right` -> passes iff `abs_tol >= s_kink - d_right`.
        // Choose `abs_tol = s_kink - 1` (since `d_left >= 2` and `d_right >= 2`, both endpoints pass strictly!).
        let rel_tol = CoreDy { m: 1, e: 0 };
        let abs_tol_fail = CoreDy {
            m: s_kink.m - 1,
            e: 0,
        };
        let abs_tol_pass = CoreDy { m: s_kink.m, e: 0 };
        assert!(
            !certify_affine_bound(s_min, s_max, e_rel, e_abs, max_e, abs_tol_fail, rel_tol),
            "interior-kink trap #{k_idx} should be rejected by certify_affine_bound"
        );
        assert!(
            certify_affine_bound(s_min, s_max, e_rel, e_abs, max_e, abs_tol_pass, rel_tol),
            "tight interior-kink bound #{k_idx} should be certified by certify_affine_bound"
        );
        kink_traps_checked += 1;
    }

    assert!(
        certify_true_count > 100,
        "expected substantial certified affine bounds"
    );

    eprintln!(
        "Layer 2 PASS: 46/46 corpus specs ({total_spec_sim_runs} seeded sim/spec runs, {total_output_elems_checked} elements checked, {total_toleranced_elems_checked} explicit-tolerance elements), {algebra_checks} randomized algebra trees, {certify_checks} affine-certifier checks ({certify_true_count} certified, {kink_traps_checked} kink traps), {envelope_combinator_checks} exact BigRat envelope combinator checks"
    );
}

// ============================================================================
// LAYER 3: Direct Rust ArithObligation Evaluator & Mutant SMT Witness Replay
// ============================================================================

struct WitnessEnvs {
    env_a: BTreeMap<u32, i64>,
    env_b: BTreeMap<u32, i64>,
    trip: Option<i64>,
    read_byte: Option<i64>,
}

fn build_witness_envs(lowered: &LoweredKernel, witness: &BTreeMap<String, i64>) -> WitnessEnvs {
    let vt = &lowered.var_table;
    let mut env_a: BTreeMap<u32, i64> = BTreeMap::new();
    for v in vt.all() {
        if let Some(&val) = witness.get(&v.name) {
            env_a.insert(v.id, val);
        }
    }
    // Fill missing constant-bound / linear_def / ite_def variables deterministically.
    for _ in 0..6 {
        let mut changed = false;
        for v in vt.all() {
            if env_a.contains_key(&v.id) {
                continue;
            }
            if let (Some(mn), Some(mx)) = (v.min_val, v.max_val)
                && mn == mx
            {
                env_a.insert(v.id, mn);
                changed = true;
            } else if let Some(def) = &v.linear_def
                && let Some(val) =
                    eval_linear_expr_i128(def, &env_a).and_then(|x| i64::try_from(x).ok())
            {
                env_a.insert(v.id, val);
                changed = true;
            } else if let Some((cmp, then_e, else_e)) = &v.ite_def
                && let Some(cond) = eval_linear_cmp_exact(cmp, &env_a)
            {
                let chosen = if cond { then_e } else { else_e };
                if let Some(val) =
                    eval_linear_expr_i128(chosen, &env_a).and_then(|x| i64::try_from(x).ok())
                {
                    env_a.insert(v.id, val);
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    let mut env_b = env_a.clone();
    let mut overridden = BTreeSet::new();
    for v in vt.all() {
        for sfx in ["#t2", "#c2", "#g2"] {
            let key = format!("{}{sfx}", v.name);
            if let Some(&val) = witness.get(&key) {
                env_b.insert(v.id, val);
                overridden.insert(v.id);
            }
        }
    }
    // Re-evaluate derived linear_def / ite_def in env_b if their operands were overridden and the
    // variable itself wasn't explicitly printed in the solver model.
    if !overridden.is_empty() {
        for _ in 0..6 {
            let mut changed = false;
            for v in vt.all() {
                if overridden.contains(&v.id) {
                    continue;
                }
                if let Some(def) = &v.linear_def
                    && def.terms.iter().any(|t| overridden.contains(&t.var_id))
                    && let Some(val) =
                        eval_linear_expr_i128(def, &env_b).and_then(|x| i64::try_from(x).ok())
                {
                    env_b.insert(v.id, val);
                    overridden.insert(v.id);
                    changed = true;
                } else if let Some((cmp, then_e, else_e)) = &v.ite_def
                    && cmp
                        .lhs
                        .terms
                        .iter()
                        .chain(cmp.rhs.terms.iter())
                        .chain(then_e.terms.iter())
                        .chain(else_e.terms.iter())
                        .any(|t| overridden.contains(&t.var_id))
                    && let Some(cond) = eval_linear_cmp_exact(cmp, &env_b)
                {
                    let chosen = if cond { then_e } else { else_e };
                    if let Some(val) =
                        eval_linear_expr_i128(chosen, &env_b).and_then(|x| i64::try_from(x).ok())
                    {
                        env_b.insert(v.id, val);
                        overridden.insert(v.id);
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
    }
    let trip = witness.get("trip").copied();
    let read_byte = witness.get("read_byte").copied();
    WitnessEnvs {
        env_a,
        env_b,
        trip,
        read_byte,
    }
}

fn assert_witness_satisfies_launch_contract(
    case_name: &str,
    code: &str,
    spec: &OpSpec,
    launch: &LaunchBinding,
    lowered: &LoweredKernel,
    env_a: &BTreeMap<u32, i64>,
    env_b: &BTreeMap<u32, i64>,
) {
    let vt = &lowered.var_table;
    for (tag, env) in [("env_a", env_a), ("env_b", env_b)] {
        for v in vt.all() {
            let Some(&val) = env.get(&v.id) else {
                continue;
            };
            if let Some(mn) = v.min_val {
                assert!(
                    val >= mn,
                    "witness `{case_name}` ({code}) {tag} var `{}`={val} < min {mn}",
                    v.name
                );
            }
            if let Some(mx) = v.max_val {
                assert!(
                    val <= mx,
                    "witness `{case_name}` ({code}) {tag} var `{}`={val} > max {mx}",
                    v.name
                );
            }
            if let Some(m) = v.multiple_of
                && m > 1
            {
                assert_eq!(
                    val % m,
                    0,
                    "witness `{case_name}` ({code}) {tag} var `{}`={val} not multiple of {m}",
                    v.name
                );
            }
            if let Some(def) = &v.linear_def
                && let Some(rhs) = eval_linear_expr_i128(def, env)
            {
                assert_eq!(
                    i128::from(val),
                    rhs,
                    "witness `{case_name}` ({code}) {tag} linear_def mismatch on `{}`",
                    v.name
                );
            }
            if let Some((cmp, t_e, e_e)) = &v.ite_def
                && let Some(c) = eval_linear_cmp_exact(cmp, env)
            {
                let exp = eval_linear_expr_i128(if c { t_e } else { e_e }, env);
                if let Some(exp_v) = exp {
                    assert_eq!(
                        i128::from(val),
                        exp_v,
                        "witness `{case_name}` ({code}) {tag} ite_def mismatch on `{}`",
                        v.name
                    );
                }
            }
        }
        for (l, r) in vt.equalities() {
            if let (Some(lv), Some(rv)) =
                (eval_linear_expr_i128(l, env), eval_linear_expr_i128(r, env))
            {
                assert_eq!(
                    lv, rv,
                    "witness `{case_name}` ({code}) {tag} violated VarTable equality"
                );
            }
        }
        for c in vt.extra_cmps() {
            if let Some(ok) = eval_linear_cmp_exact(c, env) {
                assert!(
                    ok,
                    "witness `{case_name}` ({code}) {tag} violated VarTable extra_cmp `{c:?}`"
                );
            }
        }
        for (axis, tname) in ["tid.x", "tid.y", "tid.z"].iter().enumerate() {
            if let Some(id) = vt.id_of(tname)
                && let Some(&tv) = env.get(&id)
            {
                assert!(
                    tv >= 0 && tv < i64::from(launch.block[axis]),
                    "witness `{case_name}` ({code}) {tag} `{tname}`={tv} outside block[{}]={}",
                    axis,
                    launch.block[axis]
                );
            }
        }
        for (dname, db) in &spec.dims {
            if let Some(id) = vt.id_of(dname)
                && let Some(&dv) = env.get(&id)
            {
                if let Some(eq) = db.eq {
                    assert_eq!(dv, eq as i64, "witness dim `{dname}` != eq {eq}");
                }
                if let Some(mn) = db.min {
                    assert!(dv >= mn as i64, "witness dim `{dname}`={dv} < min {mn}");
                }
                if let Some(mx) = db.max {
                    assert!(dv <= mx as i64, "witness dim `{dname}`={dv} > max {mx}");
                }
                if let Some(m) = db.multiple_of
                    && m > 1
                {
                    assert_eq!(
                        dv % (m as i64),
                        0,
                        "witness dim `{dname}`={dv} not mult {m}"
                    );
                }
            }
        }
    }

    // Check 2-instance array_read congruence and uniqueness invariants across (env_a, env_b).
    let mut by_buf: BTreeMap<u32, Vec<(i64, i128, i128)>> = BTreeMap::new();
    for v in vt.all() {
        let Some(ar) = &v.array_read else {
            continue;
        };
        for env in [env_a, env_b] {
            if let (Some(&val), Some(r), Some(c)) = (
                env.get(&v.id),
                eval_linear_expr_i128(&ar.row, env),
                eval_linear_expr_i128(&ar.col, env),
            ) {
                by_buf.entry(ar.src_buf_id).or_default().push((val, r, c));
            }
        }
    }
    for (buf_id, reads) in by_buf {
        let inv = vt.buf_elem_invariant(buf_id);
        for i in 0..reads.len() {
            for j in (i + 1)..reads.len() {
                let (vi, ri, ci) = reads[i];
                let (vj, rj, cj) = reads[j];
                if ri == rj && ci == cj {
                    assert_eq!(
                        vi, vj,
                        "witness `{case_name}` ({code}) violated array_read congruence"
                    );
                } else {
                    match inv {
                        Some(BufferElemInvariant::Unique) => {
                            assert_ne!(
                                vi, vj,
                                "witness `{case_name}` ({code}) violated Unique invariant"
                            );
                        }
                        Some(BufferElemInvariant::UniqueExcept { value })
                            if vi != value && vj != value =>
                        {
                            assert_ne!(
                                vi, vj,
                                "witness `{case_name}` ({code}) violated UniqueExcept({value})"
                            );
                        }
                        Some(BufferElemInvariant::UniqueExcept { .. }) | None => {}
                    }
                }
            }
        }
    }
}

fn expand_env_with_loop_boundaries(
    lowered: &LoweredKernel,
    core_loops: &[CollectedLoop<'_>],
    base_env: &BTreeMap<u32, i64>,
) -> Vec<BTreeMap<u32, i64>> {
    let mut envs = vec![base_env.clone()];
    for cl in core_loops {
        let mut next_envs = Vec::new();
        for env in &envs {
            if eval_guards_all_true(&cl.enclosing_guards, env) != Some(true) {
                next_envs.push(env.clone());
                continue;
            }
            let (Some(init), Some(bnd)) = (
                eval_linear_expr_i128(&cl.bound.init, env),
                eval_linear_expr_i128(&cl.bound.bound, env),
            ) else {
                next_envs.push(env.clone());
                continue;
            };
            let mut trips = 0i128;
            while trips < 10_000 {
                let iv = init + i128::from(cl.bound.step) * trips;
                if !eval_cmp_op_i128(cl.bound.op, i128::from(cl.bound.iv_coeff) * iv, bnd) {
                    break;
                }
                trips += 1;
            }
            let mut sample_ks = Vec::new();
            if trips > 0 {
                sample_ks.push(0i128);
                if trips > 1 {
                    sample_ks.push(trips - 1);
                }
            } else if matches!(cl.loop_kind, LoopKind::DoWhile) {
                sample_ks.push(0i128);
            }
            if sample_ks.is_empty() {
                next_envs.push(env.clone());
                continue;
            }
            for k in sample_ks {
                let mut e2 = env.clone();
                let iv_val = (init + i128::from(cl.bound.step) * k) as i64;
                e2.insert(cl.bound.iv_var_id, iv_val);
                // Bind any ring/toggle variables associated with this loop header.
                for lmeta in lowered.sites.loop_headers.values() {
                    if lmeta
                        .induction_vars
                        .values()
                        .any(|(_, _, vid)| *vid == cl.bound.iv_var_id)
                    {
                        for (cycle_vars, modulus, init0) in &lmeta.ring_cycles {
                            if *modulus > 0 {
                                for (idx, &cv) in cycle_vars.iter().enumerate() {
                                    let val = (i128::from(*init0) - idx as i128 + k)
                                        .rem_euclid(i128::from(*modulus))
                                        as i64;
                                    e2.insert(cv, val);
                                }
                            }
                        }
                    }
                }
                next_envs.push(e2);
            }
        }
        envs = next_envs;
        if envs.len() > 8 {
            envs.truncate(8);
        }
    }
    envs
}

#[test]
fn layer3_arith_obligation_direct_eval_and_mutant_witness_validation() {
    let cases = load_all_46_corpus_cases();
    assert_eq!(cases.len(), 46);

    // Direct evaluation of all emitted `ArithObligation`s on all 46 clean corpus specs.
    let mut clean_obligations_total = 0usize;
    let mut clean_obligation_evals_true = 0usize;

    for (idx, case) in cases.iter().enumerate() {
        let module = parse_ptx(&case.ptx_clean)
            .unwrap_or_else(|e| panic!("parse clean `{}`: {e:?}", case.name));
        let lowered = lower_entry_to_core(&module, &case.spec, &case.launch_clean)
            .unwrap_or_else(|e| panic!("lower clean `{}`: {e}", case.name));
        let obligations = emit_verified_obligations(&lowered.core_prog, &lowered.launch_contract)
            .unwrap_or_else(|v| panic!("emit obligations `{}`: {v:?}", case.name));
        clean_obligations_total += obligations.len();

        let dims = choose_dims_for_profile(&case.spec, &case.launch_clean, DimProfile::Nominal);
        let synth = synthesize_launch(case, dims, InputMode::Random, 0x3000 + idx as u64);

        let mut core_loops = Vec::new();
        let mut gstack = Vec::new();
        collect_core_loops(&lowered.core_prog.body, &mut gstack, &mut core_loops);

        let g = synth.sim_cfg.grid;
        let b = synth.sim_cfg.block;
        let mut rng = DetRng::new(0x7777_u64 ^ fnv1a_64(&case.name));

        // Deterministic boundary + interior CTA coordinates.
        let mut ctas = BTreeSet::new();
        for &bx in &[0, 1.min(g[0] - 1), g[0] - 1] {
            for &by in &[0, g[1] - 1] {
                for &bz in &[0, g[2] - 1] {
                    ctas.insert([bx, by, bz]);
                }
            }
        }
        if case.launch_clean.cluster_ctas > 1 {
            for r in 0..case.launch_clean.cluster_ctas.min(g[0]) {
                ctas.insert([r, 0, 0]);
            }
        }
        let cta_list: Vec<[u32; 3]> = ctas.into_iter().take(6).collect();

        // Deterministic boundary + interior thread coordinates.
        let mut tids = BTreeSet::new();
        for &tx in &[
            0,
            1.min(b[0] - 1),
            15.min(b[0] - 1),
            16.min(b[0] - 1),
            31.min(b[0] - 1),
            b[0] - 1,
        ] {
            tids.insert([tx, 0, 0]);
        }
        for _ in 0..3 {
            tids.insert([
                rng.next_usize(b[0] as usize) as u32,
                rng.next_usize(b[1] as usize) as u32,
                rng.next_usize(b[2] as usize) as u32,
            ]);
        }
        let tid_list: Vec<[u32; 3]> = tids.into_iter().collect();

        let eval_ctx = DirectEvalCtx {
            var_table: &lowered.var_table,
            region_limits: &lowered.region_limits,
            block: b,
            cluster_ctas: case.launch_clean.cluster_ctas.max(1),
            trip_override: None,
            read_byte_override: None,
        };

        // Precompute per-(cta, tid) expanded loop environments.
        type CtaThreadEnvs = Vec<([u32; 3], Vec<BTreeMap<u32, i64>>)>;
        let mut envs_by_cta: BTreeMap<[u32; 3], CtaThreadEnvs> = BTreeMap::new();
        for &cta in &cta_list {
            let mut list = Vec::new();
            for &tid in &tid_list {
                let base = build_concrete_var_env(
                    &lowered,
                    &case.spec,
                    &case.launch_clean,
                    &synth.dims,
                    &synth.concrete.scalars_u64,
                    Some(&synth.concrete.raw_buffers),
                    cta,
                    tid,
                );
                let expanded = expand_env_with_loop_boundaries(&lowered, &core_loops, &base);
                list.push((tid, expanded));
            }
            envs_by_cta.insert(cta, list);
        }

        for ob in &obligations {
            let (code, site_id) = obligation_code_and_site(ob);
            let before_ob = clean_obligation_evals_true;
            match ob {
                ArithObligation::GlobalAccessDisjoint { .. } => {
                    // Test BOTH same-CTA and cross-CTA pairs across sampled threads/loop boundaries!
                    for (ci, &cta_a) in cta_list.iter().enumerate() {
                        for &cta_b in &cta_list[ci..] {
                            let list_a = &envs_by_cta[&cta_a];
                            let list_b = &envs_by_cta[&cta_b];
                            for (ti, (_, ea_list)) in list_a.iter().enumerate() {
                                for (_, eb_list) in
                                    list_b.iter().skip(if cta_a == cta_b { ti } else { 0 })
                                {
                                    for (ea, eb) in ea_list.iter().zip(eb_list.iter()) {
                                        if let Some(res) =
                                            eval_arith_obligation_concrete(ob, ea, eb, &eval_ctx)
                                        {
                                            assert!(
                                                res,
                                                "clean `{}` failed {code} at site {site_id} (cta_a={cta_a:?}, cta_b={cta_b:?})",
                                                case.name
                                            );
                                            clean_obligation_evals_true += 1;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                ArithObligation::SharedAccessDisjoint { is_cluster, .. } => {
                    for (ci, &cta_a) in cta_list.iter().enumerate() {
                        let peer_ctas: Vec<[u32; 3]> = if *is_cluster {
                            let cl = case.launch_clean.cluster_ctas.max(1);
                            cta_list[ci..]
                                .iter()
                                .copied()
                                .filter(|cb| {
                                    cb[1] == cta_a[1]
                                        && cb[2] == cta_a[2]
                                        && cb[0] / cl == cta_a[0] / cl
                                })
                                .collect()
                        } else {
                            vec![cta_a]
                        };
                        let list_a = &envs_by_cta[&cta_a];
                        for cta_b in peer_ctas {
                            let list_b = &envs_by_cta[&cta_b];
                            for (ti, (_, ea_list)) in list_a.iter().enumerate() {
                                for (_, eb_list) in
                                    list_b.iter().skip(if cta_a == cta_b { ti } else { 0 })
                                {
                                    for (ea, eb) in ea_list.iter().zip(eb_list.iter()) {
                                        if let Some(res) =
                                            eval_arith_obligation_concrete(ob, ea, eb, &eval_ctx)
                                        {
                                            assert!(
                                                res,
                                                "clean `{}` failed {code} at site {site_id} (cta_a={cta_a:?}, cta_b={cta_b:?})",
                                                case.name
                                            );
                                            clean_obligation_evals_true += 1;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                ArithObligation::ElectOneUnique { .. }
                | ArithObligation::MmaScaleMapping { .. } => {
                    for &cta in &cta_list {
                        let list = &envs_by_cta[&cta];
                        for (ti, (_, ea_list)) in list.iter().enumerate() {
                            for (_, eb_list) in &list[ti..] {
                                for (ea, eb) in ea_list.iter().zip(eb_list.iter()) {
                                    if let Some(res) =
                                        eval_arith_obligation_concrete(ob, ea, eb, &eval_ctx)
                                    {
                                        assert!(
                                            res,
                                            "clean `{}` failed {code} at site {site_id} (cta={cta:?})",
                                            case.name
                                        );
                                        clean_obligation_evals_true += 1;
                                    }
                                }
                            }
                        }
                    }
                }
                _ => {
                    // Single-thread / CTA obligations (`GlobalInBounds`, `U32OffsetNoOverflow`,
                    // `NullSlotExcluded`, `SharedInBounds`, `SharedReadInitialized`,
                    // `ClusterRankInBounds`, `Int32NoOverflow`, `TmaAligned`, `LoopTerminates`).
                    for &cta in &cta_list {
                        for (_, ea_list) in &envs_by_cta[&cta] {
                            for ea in ea_list {
                                if let Some(res) =
                                    eval_arith_obligation_concrete(ob, ea, ea, &eval_ctx)
                                {
                                    assert!(
                                        res,
                                        "clean `{}` failed {code} at site {site_id} (cta={cta:?})",
                                        case.name
                                    );
                                    clean_obligation_evals_true += 1;
                                }
                            }
                        }
                    }
                }
            }
            assert!(
                clean_obligation_evals_true > before_ob,
                "clean `{}` obligation {code} at site {site_id} was never concretely evaluated (missing env binding?): {ob:?}",
                case.name
            );
        }
    }

    // Dual-SMT (`Z3 ∧ CVC5`) mutant verification and direct counterexample witness falsification.
    let verify_cfg = VerifyConfig::all_domains(SolverMode::Dual);
    let mut mutants_checked = 0usize;
    let mut mutant_witnesses_falsified = 0usize;
    let mut falsified_by_code: BTreeMap<String, usize> = BTreeMap::new();

    for case in &cases {
        let Some(mut_bundle) = &case.mutant else {
            continue;
        };
        mutants_checked += 1;

        let rep = verify_ptx(
            &mut_bundle.ptx_mutant,
            &case.spec,
            &mut_bundle.launch_mutant,
            &verify_cfg,
        );
        assert_eq!(
            rep.verdict,
            Verdict::Fail,
            "adversarial mutant `{}` unexpectedly passed dual-SMT!",
            case.name
        );
        assert!(
            rep.failures.iter().any(|f| {
                f.domain == mut_bundle.expected_domain && f.code == mut_bundle.expected_code
            }),
            "adversarial mutant `{}` missing expected ({:?}, `{}`), got {:?}",
            case.name,
            mut_bundle.expected_domain,
            mut_bundle.expected_code,
            rep.failures
        );

        let is_smt_arith_code = |code: &str| {
            matches!(
                code,
                "GlobalInBounds"
                    | "U32OffsetNoOverflow"
                    | "NullSlotExcluded"
                    | "SharedInBounds"
                    | "GlobalAccessDisjoint"
                    | "SharedWriteDisjoint"
                    | "SharedMemoryInFlightAccess"
                    | "SharedMemoryNeedsBarrier"
                    | "SharedMemoryDataRace"
                    | "SharedMbarrierOverlap"
                    | "SharedReadInitialized"
                    | "ClusterRankOutOfBounds"
                    | "Int32AddressOverflow"
                    | "TmaAligned"
                    | "LoopTerminates"
                    | "ElectOneUnique"
                    | "MmaScaleMapping"
            )
        };
        let witness_diags: Vec<_> = rep
            .failures
            .iter()
            .filter(|f| !f.witness.is_empty() && is_smt_arith_code(&f.code))
            .collect();

        if is_smt_arith_code(&mut_bundle.expected_code) {
            assert!(
                witness_diags
                    .iter()
                    .any(|d| d.code == mut_bundle.expected_code),
                "adversarial mutant `{}` expected SMT-discharged `{}` to carry a counterexample witness, got failures={:?}",
                case.name,
                mut_bundle.expected_code,
                rep.failures
            );
        }

        if witness_diags.is_empty() {
            continue;
        }

        let module = parse_ptx(&mut_bundle.ptx_mutant).expect("parse mutant ptx");
        let lowered = lower_entry_to_core(&module, &case.spec, &mut_bundle.launch_mutant)
            .expect("lower mutant ptx");
        let obligations = emit_verified_obligations(&lowered.core_prog, &lowered.launch_contract)
            .expect("emit mutant obligations");

        for diag in witness_diags {
            let wenvs = build_witness_envs(&lowered, &diag.witness);
            assert_witness_satisfies_launch_contract(
                &case.name,
                &diag.code,
                &case.spec,
                &mut_bundle.launch_mutant,
                &lowered,
                &wenvs.env_a,
                &wenvs.env_b,
            );

            let eval_ctx = DirectEvalCtx {
                var_table: &lowered.var_table,
                region_limits: &lowered.region_limits,
                block: mut_bundle.launch_mutant.block,
                cluster_ctas: mut_bundle.launch_mutant.cluster_ctas.max(1),
                trip_override: wenvs.trip,
                read_byte_override: wenvs.read_byte,
            };

            let matching: Vec<&ArithObligation> = obligations
                .iter()
                .filter(|ob| {
                    let (oc, sid) = obligation_code_and_site(ob);
                    oc == diag.code && lowered.origins.source_line(sid) == diag.line
                })
                .collect();
            assert!(
                !matching.is_empty(),
                "no matching emitted ArithObligation found for `{}` ({} at line {})",
                case.name,
                diag.code,
                diag.line
            );

            let any_falsified = matching.iter().any(|ob| {
                eval_arith_obligation_concrete(ob, &wenvs.env_a, &wenvs.env_b, &eval_ctx)
                    == Some(false)
            });
            assert!(
                any_falsified,
                "SMT witness failed to falsify `{}` ({} at line {}) in direct Rust evaluator!\n  witness={:?}\n  matching_obs={:#?}",
                case.name, diag.code, diag.line, diag.witness, matching
            );
            mutant_witnesses_falsified += 1;
            *falsified_by_code.entry(diag.code.clone()).or_insert(0) += 1;
        }
    }

    assert_eq!(
        mutants_checked, 38,
        "expected all 38 adversarial mutants checked"
    );
    assert!(
        mutant_witnesses_falsified >= 15,
        "expected >= 15 SMT mutant witnesses directly falsified, got {mutant_witnesses_falsified}"
    );

    eprintln!(
        "Layer 3 PASS: 46/46 clean specs ({clean_obligations_total} emitted obligations, {clean_obligation_evals_true} concrete evaluations all true), {mutants_checked}/38 adversarial mutants checked, {mutant_witnesses_falsified} SMT counterexample witnesses directly falsified ({falsified_by_code:?})"
    );
}
