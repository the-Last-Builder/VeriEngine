#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

use serde_json::json;
use std::collections::BTreeMap;
use std::process::Command;
use verikernel::ptx::parse_ptx;
use verikernel::sim::{SimConfig, simulate_grid};
use verikernel::smt::SolverMode;
use verikernel::spec::{LaunchBinding, OpSpec};
use verikernel::verify::{Domain, DomainStatus, Verdict, VerifyConfig, VerifyReport, verify_ptx};
use verikernel_dsl::{KernelBuilder, Reg32, RegF32, SmemAlign};

struct Kernel {
    ptx: String,
    spec: OpSpec,
    launch: LaunchBinding,
}

impl Kernel {
    fn new(k: KernelBuilder, spec: serde_json::Value, threads: u32) -> Self {
        let (ptx, bytes) = k.finish();
        let spec = OpSpec::from_json_str(&spec.to_string()).unwrap();
        let launch = LaunchBinding::from_json_str(
            &json!({
                "entry":spec.op_name,"target_sm":"sm_120a","grid":["tokens","1","1"],
                "block":[threads,1,1],"static_smem_bytes":bytes
            })
            .to_string(),
        )
        .unwrap();
        Self { ptx, spec, launch }
    }

    fn verify(&self, ptx: &str) -> VerifyReport {
        verify_ptx(
            ptx,
            &self.spec,
            &self.launch,
            &VerifyConfig::all_domains(SolverMode::Dual),
        )
    }

    fn assemble(&self) {
        let path = std::env::temp_dir().join(format!(
            "topk_{}_{}.ptx",
            self.spec.op_name,
            std::process::id()
        ));
        std::fs::write(&path, &self.ptx).unwrap();
        let output = Command::new("ptxas")
            .args(["-O3", "-arch=sm_120a", "-v", "--warn-on-spills"])
            .arg(&path)
            .args(["-o", "/dev/null"])
            .output()
            .expect("ptxas in verification container");
        std::fs::remove_file(path).unwrap();
        let log = String::from_utf8_lossy(&output.stderr);
        eprintln!("{log}");
        assert!(
            output.status.success()
                && log.contains("0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads"),
            "{log}"
        );
    }

    fn check(&self) {
        let report = self.verify(&self.ptx);
        assert_eq!(
            report.verdict,
            Verdict::Pass,
            "{:?}: {:#?}",
            report.domains,
            report.failures.iter().take(3).collect::<Vec<_>>()
        );
        assert_eq!(report.domains.len(), 5);
        assert!(report.domains.values().all(|s| *s == DomainStatus::Pass));
        self.assemble();
    }

    fn reject(&self, name: &str, mutant: &str) {
        assert_ne!(mutant, self.ptx, "ineffective mutation: {name}");
        parse_ptx(mutant).expect("valid mutant");
        let report = self.verify(mutant);
        // Outside the certificate, an opaque symbolic expression is an
        // inconclusive result. It must block compilation just like a refutation.
        assert_ne!(report.verdict, Verdict::Pass, "{name}: {report:?}");
        assert!(
            report
                .failures
                .iter()
                .any(|d| matches!(d.domain, Domain::Functional | Domain::Sync)),
            "{name}: {report:?}"
        );
    }

    fn simulate(
        &self,
        rows: u32,
        buffers: BTreeMap<String, Vec<u8>>,
        width: Option<u32>,
    ) -> BTreeMap<String, Vec<u8>> {
        let mut scalars = BTreeMap::from([("tokens".into(), u64::from(rows))]);
        if let Some(n) = width {
            scalars.insert("max_groups".into(), u64::from(n));
        }
        let cfg = SimConfig {
            grid: [rows, 1, 1],
            block: self.launch.block,
            cluster_ctas: 1,
            smem_bytes: self.launch.static_smem_bytes as usize,
            pdl_enabled: false,
            buffers,
            scalars,
            pdl_dependent_params: Default::default(),
            max_steps_per_cta: 100_000,
        };
        simulate_grid(&parse_ptx(&self.ptx).unwrap(), &self.spec.op_name, &cfg)
            .unwrap()
            .buffers
    }
}

fn bitonic_sort(
    k: &mut KernelBuilder,
    tid: Reg32,
    values: Reg32,
    indices: Reg32,
    width: u32,
    threads: u32,
) {
    k.bar_sync();
    let mut size = 2;
    while size <= width {
        let mut stride = size / 2;
        while stride != 0 {
            for tile in 0..width / (2 * threads) {
                // Insert a zero bit into the pair number to obtain the lower endpoint.
                let start = tile * threads;
                let base = start + (start & !(stride - 1));
                let hi = k.shr_u32_imm(tid, stride.trailing_zeros());
                // Express the low five bits in the lane basis, but avoid
                // coupling a separate quotient and remainder across warps.
                let local = if stride < 64 {
                    let lo = k.and_b32_imm(tid, stride - 1);
                    k.mad_lo_u32_imm(hi, 2 * stride, lo)
                } else {
                    k.mad_lo_u32_imm(hi, stride, tid)
                };
                let a = k.add_u32_imm(local, base);
                let av = k.mad_lo_u32_imm(a, 4, values);
                let ai = k.mad_lo_u32_imm(a, 4, indices);
                let bv = k.add_u32_imm(av, stride * 4);
                let bi = k.add_u32_imm(ai, stride * 4);
                let x = k.ld_shared_f32(av);
                let i = k.ld_shared_u32(ai);
                let y = k.ld_shared_f32(bv);
                let j = k.ld_shared_u32(bi);
                let gt = k.setp_gt_f32(x, y);
                let eq = k.setp_eq_f32(x, y);
                let lt = k.setp_lt_u32(i, j);
                let tie = k.and_pred(eq, lt);
                let better = k.or_pred(gt, tie);
                // The inserted zero shifts the direction bit from size/2
                // in the pair number to size in the element index.
                let bit = k.and_b32_imm(tid, size - 1);
                let desc = if start & (size / 2) == 0 {
                    k.setp_lt_u32_imm(bit, size / 2)
                } else {
                    k.setp_eq_u32_imm(bit, size / 2)
                };
                let swap = k.xor_pred(better, desc);
                let first = k.selp_f32(y, x, swap);
                let first_id = k.selp_u32(j, i, swap);
                let last = k.selp_f32(x, y, swap);
                let last_id = k.selp_u32(i, j, swap);
                k.st_shared_f32(av, first);
                k.st_shared_u32(ai, first_id);
                k.st_shared_f32(bv, last);
                k.st_shared_u32(bi, last_id);
            }
            k.bar_sync();
            stride /= 2;
        }
        size *= 2;
    }
}

fn select(width: u32) -> Kernel {
    let threads = 1024.min(width / 2);
    let mut k = KernelBuilder::new("select_groups");
    let scores = k.param_ptr("scores");
    let positions = k.param_ptr("positions");
    let ranks = k.param_ptr("ranks");
    let groups = k.param_ptr("groups");
    k.param_u32("tokens");
    k.param_u32("max_groups");
    let row = k.ctaid_x();
    let tid = k.tid_x();
    let ptr = k.global_addr_1d(positions, row, 4);
    let pos = k.ld_global_u32(ptr);
    let len = k.add_u32_imm(pos, 1);
    let n = k.shr_u32_imm(len, 2);
    let dense = k.setp_lt_u32_imm(n, 513);
    k.if_then(dense, |k| {
        let zero = k.const_u32(0);
        let active = k.setp_lt_u32_imm(tid, 512);
        k.if_then(active, |k| {
            for tile in 0..512 / threads.min(512) {
                let col = k.add_u32_imm(tid, tile * threads);
                let src = k.global_addr_1d(ranks, col, 4);
                let rank = k.ld_global_u32(src);
                let valid = k.setp_lt_u32(rank, n);
                let id = k.selp_u32(rank, zero, valid);
                let dst = k.global_addr_2d(groups, row, 2048, col, 4);
                k.st_global_u32(dst, id);
            }
        });
    });
    k.return_if(dense);
    let values = k.declare_shared("values", SmemAlign::B4, "f32", 4, width);
    let indices = k.declare_shared("indices", SmemAlign::B4, "u32", 4, width);
    let values = k.smem_base(&values);
    let indices = k.smem_base(&indices);
    for tile in 0..width / threads {
        let col = k.add_u32_imm(tid, tile * threads);
        let src = k.global_addr_2d(scores, row, width * 4, col, 4);
        let score = k.ld_global_f32(src);
        let v = k.mad_lo_u32_imm(col, 4, values);
        let i = k.mad_lo_u32_imm(col, 4, indices);
        k.st_shared_f32(v, score);
        k.st_shared_u32(i, col);
    }
    bitonic_sort(&mut k, tid, values, indices, width, threads);
    if threads > 512 {
        let k_const = k.const_u32(512);
        let skip = k.setp_ge_u32(tid, k_const);
        k.return_if(skip);
    }
    for tile in 0..512 / threads.min(512) {
        let col = k.add_u32_imm(tid, tile * threads);
        let ptr = k.mad_lo_u32_imm(col, 4, indices);
        let id = k.ld_shared_u32(ptr);
        let dst = k.global_addr_2d(groups, row, 2048, col, 4);
        k.st_global_u32(dst, id);
    }
    Kernel::new(
        k,
        json!({
            "op_name":"select_groups", "dims":{"tokens":{"min":1,"max":32768},"max_groups":{"eq":width}},
            "params":[
                {"kind":"buffer","name":"scores","dtype":"f32","access":"in","shape":["tokens","max_groups"],"value_range":{"min":-1,"max":2e11}},
                {"kind":"buffer","name":"positions","dtype":"u32","access":"in","shape":["tokens","1"],"value_range":{"min":0,"max":1048575}},
                {"kind":"buffer","name":"ranks","dtype":"u32","access":"in","shape":["512"],"value_range":{"min":0,"max":511}},
                {"kind":"buffer","name":"groups","dtype":"u32","access":"out","shape":["tokens","512"]},
                {"kind":"scalar","name":"tokens","dtype":"u32","binds_dim":"tokens","positive":true},
                {"kind":"scalar","name":"max_groups","dtype":"u32","binds_dim":"max_groups","positive":true}
            ],
            "numerics":{"mode":"exact_algebraic","min_acc_dtype":"f32","require_finite":true},
            "math":[
                {"op":"pointwise","out":"length","func":"add","inputs":["positions"],"const_f64":1},
                {"op":"pointwise","out":"n","func":"floor_div","inputs":["length"],"const_f64":4},
                {"op":"pointwise","out":"dense","func":"cmp_lt","inputs":["n"],"const_f64":513},
                {"op":"pointwise","out":"valid","func":"cmp_lt","inputs":["ranks","n"]},
                {"op":"pointwise","out":"prefix","func":"where","inputs":["valid","ranks"],"const_f64":0},
                {"op":"top_k","out_indices":"ranked","input":"scores","k":"512","axis":1,"largest":true},
                {"op":"pointwise","out":"groups","func":"where","inputs":["dense","prefix","ranked"]}
            ]
        }),
        threads,
    )
}

#[test]
fn parallel_select() {
    for width in [512, 1024, 2048, 4096] {
        select(width).check();
    }
}

fn term(k: &mut KernelBuilder, x: RegF32, maximum: RegF32, zero: RegF32) -> RegF32 {
    let gap = k.sub_f32(maximum, x);
    let gap = k.max_f32(gap, zero);
    let shift = k.neg_f32(gap);
    let scaled = k.mul_f32_imm(shift, std::f32::consts::LOG2_E);
    let exp = k.ex2_approx_f32(scaled);
    k.max_f32(exp, zero)
}

fn route() -> Kernel {
    let mut k = KernelBuilder::new("route");
    let scores = k.param_ptr("scores");
    let experts = k.param_ptr("experts");
    let weights = k.param_ptr("weights");
    k.param_u32("tokens");
    let row = k.ctaid_x();
    let tid = k.tid_x();
    let lane = k.laneid();
    let zero = k.const_f32(0.0);
    // Each warp independently reduces eight coalesced stripes. All four
    // warps then use the same normalizer to publish disjoint probabilities.
    let inputs: [_; 8] = std::array::from_fn(|stripe| {
        let col = k.add_u32_imm(lane, stripe as u32 * 32);
        let ptr = k.global_addr_2d(scores, row, 512, col, 2);
        k.ld_global_bf16_as_f32(ptr)
    });
    let mut maximum = inputs[0];
    for &x in &inputs[1..] {
        maximum = k.max_f32(maximum, x);
    }
    for d in [16, 8, 4, 2, 1] {
        let peer = k.shfl_bfly_f32(maximum, d);
        maximum = k.max_f32(maximum, peer);
    }
    let mut total = term(&mut k, inputs[0], maximum, zero);
    for &x in &inputs[1..] {
        let exp = term(&mut k, x, maximum, zero);
        total = k.add_f32(total, exp);
    }
    let total = k.warp_reduce_sum_f32(total);
    let one = k.const_f32(1.0);
    let denom = k.max_f32(total, one);
    let inv = k.rcp_rn_f32(denom);
    let values = k.declare_shared("values", SmemAlign::B4, "f32", 4, 256);
    let indices = k.declare_shared("indices", SmemAlign::B4, "u32", 4, 256);
    let values = k.smem_base(&values);
    let indices = k.smem_base(&indices);
    for start in [0, 128] {
        let col = k.add_u32_imm(tid, start);
        let ptr = k.global_addr_2d(scores, row, 512, col, 2);
        let x = k.ld_global_bf16_as_f32(ptr);
        let exp = term(&mut k, x, maximum, zero);
        let prob = k.mul_f32(exp, inv);
        let v = k.mad_lo_u32_imm(col, 4, values);
        let i = k.mad_lo_u32_imm(col, 4, indices);
        k.st_shared_f32(v, prob);
        k.st_shared_u32(i, col);
    }
    bitonic_sort(&mut k, tid, values, indices, 256, 128);
    let active = k.setp_lt_u32_imm(tid, 8);
    k.if_then(active, |k| {
        let mut sum = k.ld_shared_f32(values);
        sum = k.max_f32(sum, zero);
        for rank in 1..8 {
            let ptr = k.add_u32_imm(values, rank * 4);
            let prob = k.ld_shared_f32(ptr);
            let prob = k.max_f32(prob, zero);
            sum = k.add_f32(sum, prob);
        }
        let floor = k.const_f32(1.0 / 512.);
        let mass = k.max_f32(sum, floor);
        let v = k.mad_lo_u32_imm(tid, 4, values);
        let i = k.mad_lo_u32_imm(tid, 4, indices);
        let prob = k.ld_shared_f32(v);
        let prob = k.max_f32(prob, zero);
        let id = k.ld_shared_u32(i);
        let weight = k.div_rn_f32(prob, mass);
        let a = k.global_addr_2d(experts, row, 32, tid, 4);
        let b = k.global_addr_2d(weights, row, 16, tid, 2);
        k.st_global_u32(a, id);
        k.st_global_f32_as_bf16(b, weight);
    });
    let mut spec = json!({
        "op_name":"route", "dims":{"tokens":{"min":1,"max":32768}},
        "params":[
            {"kind":"buffer","name":"scores","dtype":"bf16","access":"in","shape":["tokens","256"],"value_range":{"min":-65536,"max":65536}},
            {"kind":"buffer","name":"experts","dtype":"u32","access":"out","shape":["tokens","8"]},
            {"kind":"buffer","name":"weights","dtype":"bf16","access":"out","shape":["tokens","8"]},
            {"kind":"scalar","name":"tokens","dtype":"u32","binds_dim":"tokens","positive":true}
        ],
        "numerics":{"mode":"exact_algebraic","min_acc_dtype":"f32","require_finite":true},
        "math":[
            {"op":"reduce","out":"maximum","kind":"max","input":"scores","axis":1,"keepdims":true},
            {"op":"pointwise","out":"gap","func":"sub","inputs":["maximum","scores"]},
            {"op":"pointwise","out":"nonnegative","func":"max","inputs":["gap"],"const_f64":0},
            {"op":"pointwise","out":"shift","func":"neg","inputs":["nonnegative"]},
            {"op":"pointwise","out":"exponentials","func":"exp","inputs":["shift"]},
            {"op":"pointwise","out":"terms","func":"max","inputs":["exponentials"],"const_f64":0},
            {"op":"reduce","out":"total","kind":"sum","input":"terms","axis":1,"keepdims":true},
            {"op":"pointwise","out":"denom","func":"max","inputs":["total"],"const_f64":1},
            {"op":"pointwise","out":"prob","func":"div","inputs":["terms","denom"]},
            {"op":"top_k","out_values":"selected","out_indices":"experts","input":"prob","k":"8","axis":1,"largest":true},
            {"op":"pointwise","out":"chosen","func":"max","inputs":["selected"],"const_f64":0},
            {"op":"slice","out":"mass0","input":"chosen","axis":1,"start":"0","end":"1"}
        ]
    });
    let math = spec["math"].as_array_mut().unwrap();
    for rank in 1..8 {
        math.push(json!({"op":"slice","out":format!("p{rank}"),"input":"chosen","axis":1,"start":rank.to_string(),"end":(rank+1).to_string()}));
        math.push(json!({"op":"pointwise","out":format!("mass{rank}"),"func":"add","inputs":[format!("mass{}",rank-1),format!("p{rank}")]}));
    }
    math.extend([
        json!({"op":"pointwise","out":"normalizer","func":"max","inputs":["mass7"],"const_f64":1.0/512.0}),
        json!({"op":"pointwise","out":"normalized","func":"div","inputs":["chosen","normalizer"]}),
        json!({"op":"pointwise","out":"weights","func":"cast_bf16","inputs":["normalized"]}),
    ]);
    Kernel::new(k, spec, 128)
}

#[test]
fn parallel_route() {
    route().check();
}

fn indices(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect()
}

#[test]
fn dense_boundary_and_sparse_cutoff_ties_match_reference() {
    // Two pair tiles per thread exercise both the high direction bit and
    // the final cross-tile compare at stride 2048.
    let kernel = select(4096);
    let scores: Vec<_> = (0..4096).map(|i| ((i * 37) % 17) as f32 - 1.).collect();
    let mut expected: Vec<_> = (0..4096u32).collect();
    expected.sort_by(|&a, &b| scores[b as usize].total_cmp(&scores[a as usize]));
    let out = kernel.simulate(
        4,
        BTreeMap::from([
            (
                "scores".into(),
                scores
                    .iter()
                    .copied()
                    .cycle()
                    .take(4 * 4096)
                    .flat_map(f32::to_le_bytes)
                    .collect(),
            ),
            (
                "positions".into(),
                [0u32, 11, 2047, 2051]
                    .into_iter()
                    .flat_map(u32::to_le_bytes)
                    .collect(),
            ),
            (
                "ranks".into(),
                (0..512u32).flat_map(u32::to_le_bytes).collect(),
            ),
            ("groups".into(), vec![0xff; 4 * 512 * 4]),
        ]),
        Some(4096),
    );
    let result = indices(&out["groups"]);
    assert_eq!(&result[..512], &[0; 512]);
    assert_eq!(&result[512..515], &[0, 1, 2]);
    assert_eq!(&result[515..1024], &[0; 509]);
    assert_eq!(&result[1024..1536], &(0..512).collect::<Vec<_>>());
    assert_eq!(&result[1536..], &expected[..512]);
}

#[test]
fn equal_probability_experts_cross_warps_and_renormalize() {
    let kernel = route();
    let mut scores = [0u16; 256];
    let best = [4, 19, 63, 97, 122, 128, 183, 239, 255];
    for i in best {
        scores[i] = 0x3f80;
    }
    let out = kernel.simulate(
        1,
        BTreeMap::from([
            (
                "scores".into(),
                scores.into_iter().flat_map(u16::to_le_bytes).collect(),
            ),
            ("experts".into(), vec![0xff; 8 * 4]),
            ("weights".into(), vec![0; 8 * 2]),
        ]),
        None,
    );
    assert_eq!(
        indices(&out["experts"]),
        best[..8].iter().map(|&i| i as u32).collect::<Vec<_>>()
    );
    assert_eq!(
        out["weights"],
        [0x3e00u16; 8]
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect::<Vec<_>>()
    );
}

#[test]
fn bitonic_mutants_do_not_lift() {
    let kernel = route();
    let mut stages: Vec<_> = kernel.ptx.split("bar.sync 0;").collect();
    assert_eq!(stages.len(), 38);
    let first = stages[1];
    for (from, to) in [
        ("setp.lt.u32", "setp.gt.u32"),
        ("setp.gt.f32", "setp.ge.f32"),
        ("xor.pred", "or.pred"),
        ("and.pred", "or.pred"),
        ("setp.eq.f32", "setp.ne.f32"),
    ] {
        let changed = first.replacen(from, to, 1);
        kernel.reject(to, &kernel.ptx.replacen(first, &changed, 1));
    }
    kernel.reject(
        "overlapping pair endpoints",
        &kernel
            .ptx
            .replacen(first, &first.replacen(", 2, ", ", 1, ", 1), 1),
    );
    let direction = first
        .lines()
        .rev()
        .find(|l| l.contains("setp.lt.u32"))
        .unwrap();
    kernel.reject(
        "wrong direction bit",
        &kernel
            .ptx
            .replacen(direction, &direction.replace(", 1;", ", 2;"), 1),
    );
    let mut swapped = first.lines().filter(|l| l.contains("st.shared.u32"));
    let a = swapped.next().unwrap();
    let b = swapped.next().unwrap();
    let (pa, ia) = a.split_once(", ").unwrap();
    let (pb, ib) = b.split_once(", ").unwrap();
    kernel.reject(
        "swapped index outputs",
        &kernel
            .ptx
            .replacen(a, &format!("{pa}, {ib}"), 1)
            .replacen(b, &format!("{pb}, {ia}"), 1),
    );
    kernel.reject("dropped index", &kernel.ptx.replacen(b, "", 1));
    kernel.reject(
        "missing barrier",
        &kernel
            .ptx
            .replacen(&format!("{first}bar.sync 0;"), first, 1),
    );
    stages.remove(17);
    kernel.reject("missing stage", &stages.join("bar.sync 0;"));
    let mut ids = stages[0].lines().filter(|l| l.contains("st.shared.u32"));
    let init = ids.next().unwrap();
    let second = ids.next().unwrap();
    let (_, first_id) = init.split_once(", ").unwrap();
    let (dst, _) = second.split_once(", ").unwrap();
    kernel.reject(
        "duplicated original indices",
        &kernel
            .ptx
            .replacen(second, &format!("{dst}, {first_id}"), 1),
    );
    kernel.reject("missing initialization", &kernel.ptx.replacen(init, "", 1));
    kernel.reject(
        "broken warp reduction",
        &kernel
            .ptx
            .replacen(", 16, 31, 0xffffffff;", ", 8, 31, 0xffffffff;", 1),
    );
    kernel.reject(
        "wrong renormalization",
        &kernel.ptx.replacen("div.rn.f32", "mul.f32", 1),
    );
}

#[test]
fn dense_guard_and_ranked_output_coverage_are_checked() {
    let kernel = select(1024);
    kernel.reject(
        "wrong dense threshold",
        &kernel.ptx.replacen(", 513;", ", 512;", 1),
    );
    kernel.reject(
        "missing dense output rank",
        &kernel.ptx.replacen(", 512;", ", 511;", 1),
    );
}
