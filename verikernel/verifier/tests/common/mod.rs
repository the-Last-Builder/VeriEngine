#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use verikernel::sim::SimConfig;
use verikernel::sim::numerics::{f32_to_bf16_rn, f32_to_f16_rn};
use verikernel::spec::{BufferAccess, ConcreteInputs, LaunchBinding, OpSpec, ParamSpec, SpecDType};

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

fn fnv1a_64(s: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in s.as_bytes() {
        h ^= u64::from(*b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn flagship_corpus_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../corpus/flagship")
}

pub fn flagship_manifest() -> Vec<String> {
    let path = flagship_corpus_root().join("manifest.json");
    let raw = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("read flagship manifest `{}`: {e}", path.display()));
    serde_json::from_str(&raw).expect("parse flagship manifest.json")
}

pub fn load_flagship_artifacts(name: &str) -> (PathBuf, String, OpSpec, LaunchBinding) {
    let dir = flagship_corpus_root().join(name);
    let ptx = std::fs::read_to_string(dir.join("kernel.ptx"))
        .unwrap_or_else(|e| panic!("read `{name}` kernel.ptx: {e}"));
    let spec_str = std::fs::read_to_string(dir.join("spec.json"))
        .unwrap_or_else(|e| panic!("read `{name}` spec.json: {e}"));
    let launch_str = std::fs::read_to_string(dir.join("launch.json"))
        .unwrap_or_else(|e| panic!("read `{name}` launch.json: {e}"));
    let spec = OpSpec::from_json_str(&spec_str)
        .unwrap_or_else(|e| panic!("parse `{name}` spec.json: {e}"));
    let launch = LaunchBinding::from_json_str(&launch_str)
        .unwrap_or_else(|e| panic!("parse `{name}` launch.json: {e}"));
    (dir, ptx, spec, launch)
}

fn choose_val_dims(spec: &OpSpec) -> BTreeMap<String, usize> {
    let mut dims = BTreeMap::new();
    for (name, b) in &spec.dims {
        let v = if let Some(eq) = b.eq {
            eq as usize
        } else {
            let lo = b.min.unwrap_or(1) as usize;
            let hi = b.max.unwrap_or(16).min(16) as usize;
            let target = match name.as_str() {
                "T" => 10,
                "tokens" => 5,
                "slots" => 6,
                "N" => 4,
                _ => 4,
            };
            target.clamp(lo, hi.max(lo))
        };
        dims.insert(name.clone(), v);
    }
    dims
}

fn resolve_grid_dim(tok: &str, dims: &BTreeMap<String, usize>) -> u32 {
    if let Ok(v) = tok.trim().parse::<u32>() {
        return v;
    }
    *dims.get(tok.trim()).expect("resolve grid dim") as u32
}

pub struct FlagshipFixture {
    pub concrete: ConcreteInputs,
    pub sim_cfg: SimConfig,
    pub initial_null_slot_bytes: Option<(String, Vec<u8>)>,
}

pub fn synthesize_flagship_inputs(
    name: &str,
    spec: &OpSpec,
    launch: &LaunchBinding,
) -> FlagshipFixture {
    let dims = choose_val_dims(spec);
    let mut rng = DetRng::new(fnv1a_64(name) ^ 0x0f1a_65a1_0007);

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
        max_steps_per_cta: 300_000,
    };

    let mut initial_null_slot_bytes: Option<(String, Vec<u8>)> = None;
    const E4M3_POOL: [u8; 8] = [0x38, 0x3c, 0x34, 0x30, 0xb8, 0xb4, 0xb0, 0x28];
    const UE4M3_POOL: [u8; 4] = [0x38, 0x30, 0x3c, 0x40];
    const UE8M0_POOL: [u8; 3] = [126, 127, 128];

    for p in &spec.params {
        match p {
            ParamSpec::Buffer {
                name: bname,
                dtype,
                shape,
                access,
                null_slot_protected,
                elem_invariant: _,
            } => {
                let mut total_elems: usize = 1;
                for tok in shape {
                    let d = tok
                        .trim()
                        .parse::<usize>()
                        .unwrap_or_else(|_| *dims.get(tok.trim()).expect("dim"));
                    total_elems *= d;
                }
                let elem_b = dtype.elem_bytes() as usize;
                let mut bytes = vec![0u8; total_elems * elem_b];
                if matches!(access, BufferAccess::In | BufferAccess::InOut) {
                    if bname == "slot_ids" {
                        // Exercise every branch without cross-CTA write races:
                        // t=0 -> slot 0 (null slot, pos>0)
                        // t=1 -> slot == n_slots (OOB slot, pos>0)
                        // t>=2 -> distinct active slots 2, 3, 4 (leaving slots 1 & 5 idle)
                        let n_slots = *dims.get("slots").unwrap_or(&6) as u32;
                        for i in 0..total_elems {
                            let s = match i {
                                0 => 0u32,
                                1 => n_slots,
                                _ => (i as u32).min(n_slots.saturating_sub(1)),
                            };
                            bytes[i * 4..(i + 1) * 4].copy_from_slice(&s.to_le_bytes());
                        }
                    } else if bname == "positions" {
                        // t=0: pos=1 (null-slot read+write guard)
                        // t=1: pos=2 (OOB-slot read+write guard)
                        // t=2: pos=0 (active slot with zero history tap + write)
                        // t>=3: pos=1, 2 (active slots with non-zero history tap + write)
                        let pattern = [1u32, 2, 0, 1, 2];
                        for i in 0..total_elems {
                            let pos = pattern[i % pattern.len()];
                            bytes[i * 4..(i + 1) * 4].copy_from_slice(&pos.to_le_bytes());
                        }
                    } else if bname == "tensor_scale" {
                        let ts = 0.75_f32;
                        bytes[0..4].copy_from_slice(&ts.to_le_bytes());
                    } else {
                        for i in 0..total_elems {
                            match dtype {
                                SpecDType::F32 => {
                                    let v = rng.next_f32_unit() * 0.75;
                                    bytes[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
                                }
                                SpecDType::Bf16 => {
                                    let v = rng.next_f32_unit() * 0.75;
                                    let b16 = f32_to_bf16_rn(v);
                                    bytes[i * 2..(i + 1) * 2].copy_from_slice(&b16.to_le_bytes());
                                }
                                SpecDType::F16 => {
                                    let v = rng.next_f32_unit() * 0.75;
                                    let h16 = f32_to_f16_rn(v);
                                    bytes[i * 2..(i + 1) * 2].copy_from_slice(&h16.to_le_bytes());
                                }
                                SpecDType::E2m1x2 => {
                                    let lo = (rng.next_u64() & 0x0f) as u8;
                                    let hi = ((rng.next_u64() >> 4) & 0x0f) as u8;
                                    bytes[i] = lo | (hi << 4);
                                }
                                SpecDType::E4m3 => {
                                    bytes[i] =
                                        E4M3_POOL[(rng.next_u64() as usize) % E4M3_POOL.len()];
                                }
                                SpecDType::Ue4m3 => {
                                    bytes[i] =
                                        UE4M3_POOL[(rng.next_u64() as usize) % UE4M3_POOL.len()];
                                }
                                SpecDType::Ue8m0 => {
                                    bytes[i] =
                                        UE8M0_POOL[(rng.next_u64() as usize) % UE8M0_POOL.len()];
                                }
                                SpecDType::U32 => {
                                    let u = (rng.next_u64() % 7) as u32;
                                    bytes[i * 4..(i + 1) * 4].copy_from_slice(&u.to_le_bytes());
                                }
                                other => {
                                    panic!(
                                        "unsupported input dtype `{other:?}` in flagship `{name}`"
                                    )
                                }
                            }
                        }
                    }
                    if *null_slot_protected && shape.len() >= 2 {
                        let row_bytes = (total_elems / dims[&shape[0]]) * elem_b;
                        initial_null_slot_bytes =
                            Some((bname.clone(), bytes[..row_bytes].to_vec()));
                    }
                }
                concrete.raw_buffers.insert(bname.clone(), bytes.clone());
                sim_cfg.buffers.insert(bname.clone(), bytes);
            }
            ParamSpec::Scalar {
                name: sname,
                binds_dim,
                ..
            } => {
                let val = binds_dim
                    .as_ref()
                    .and_then(|d| dims.get(d).copied())
                    .unwrap_or(1) as u64;
                concrete.scalars_u64.insert(sname.clone(), val);
                sim_cfg.scalars.insert(sname.clone(), val);
            }
        }
    }

    FlagshipFixture {
        concrete,
        sim_cfg,
        initial_null_slot_bytes,
    }
}
