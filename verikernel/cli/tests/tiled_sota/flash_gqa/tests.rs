//! CUDA `ptxas -v` zero-spill validation for Hopper `sm_90a` Two-Stage WGMMA
//! Causal GQA and Blackwell `sm_120a` Two-Stage `ldmatrix + mma.sync` Causal
//! GQA, negative-twin safety checks (`0` false `Pass`), and optional
//! `VK_EXPORT_M23A_DIR` preview `.cubin` + `meta.json` exporter for H20 sanity.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use serde_json::json;
use verikernel::{SwizzleKind, TargetArch};
use verikernel_check::tiled::tc_online::plan_extract::extract_tc_online_plan;
use verikernel_check::{Verdict, verify};
use verikernel_cli::{PtxasReport, parse_ptxas_report, sha256_hex};
use verikernel_format::{lower_ptx, read_launch, read_program, read_spec};
use verikernel_model::launch::{CoreParamKind, DimExpr};

use super::sm90a::{FlashGqaFault, FlashGqaSm90aCfg, build_flash_gqa_sm90a};
use super::sm120a::{FlashGqaSm120aCfg, build_flash_gqa_sm120a};

fn assemble_ptxas(
    label: &str,
    arch: &str,
    ptx_bytes: &[u8],
    out_cubin: Option<&Path>,
) -> PtxasReport {
    let out_arg = out_cubin
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_else(|| "/dev/null".to_owned());
    let mut child = Command::new("ptxas")
        .args(["-v", &format!("-arch={arch}"), "/dev/stdin", "-o", &out_arg])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("CUDA ptxas must be installed inside container");
    child
        .stdin
        .take()
        .expect("ptxas stdin pipe")
        .write_all(ptx_bytes)
        .expect("write PTX to ptxas stdin");
    let out = child.wait_with_output().expect("wait for ptxas");
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(
        out.status.success(),
        "{label}: ptxas -arch={arch} failed (exit={:?}):\n{stderr}",
        out.status.code()
    );
    parse_ptxas_report(arch, &stderr)
        .unwrap_or_else(|e| panic!("{label}: ptxas spill/stack check failed: {e}\n{stderr}"))
}

fn cuobjdump_resource_usage(cubin_path: &Path) -> String {
    let out = Command::new("cuobjdump")
        .args(["--dump-resource-usage", &cubin_path.to_string_lossy()])
        .output()
        .expect("cuobjdump must be installed inside container");
    assert!(
        out.status.success(),
        "cuobjdump failed on {}: {}",
        cubin_path.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn eval_const_dim(d: &DimExpr) -> u64 {
    match d {
        DimExpr::Const { val } => *val,
        other => panic!("expected static const grid dim, got {other:?}"),
    }
}

fn swizzle_name(sw: SwizzleKind) -> &'static str {
    match sw {
        SwizzleKind::Linear => "NONE",
        SwizzleKind::Xor32B => "B32",
        SwizzleKind::Xor64B => "B64",
        SwizzleKind::Xor128B => "B128",
        SwizzleKind::Pad16B => "PAD16B",
    }
}

fn build_4d_tma_params_json(
    launch: &verikernel_model::launch::CoreLaunch,
    batch: u64,
    heads: u32,
    kv_heads: u32,
    seq_len: u64,
    head_dim: u32,
) -> Vec<serde_json::Value> {
    let d = u64::from(head_dim);
    let h = u64::from(heads);
    let kvh = u64::from(kv_heads);
    launch
        .params
        .iter()
        .map(|p| match p.kind {
            CoreParamKind::TensorMap { map_id } => {
                let tm = &launch.tensor_maps[map_id as usize];
                let h_dim = if tm.buf_id == 0 || tm.buf_id == 3 {
                    h
                } else {
                    kvh
                };
                // 4D tensor `[B, H, S, D]` in CUDA TMA innermost-first order `[D, S, H, B]`.
                let dims = [d, seq_len, h_dim, batch];
                let strides = [d * 2, seq_len * d * 2, h_dim * seq_len * d * 2];
                json!({
                    "kind": "TensorMap",
                    "buf_id": tm.buf_id,
                    "dtype": "BF16",
                    "dims": dims,
                    "strides": strides,
                    "box_dims": tm.box_dims,
                    "swizzle": swizzle_name(tm.swizzle),
                })
            }
            CoreParamKind::Ptr { buf_id } => json!({
                "kind": "Ptr",
                "buf_id": buf_id,
            }),
            CoreParamKind::ScalarDim { dim_id } => json!({
                "kind": "ScalarDim",
                "dim_id": dim_id,
            }),
        })
        .collect()
}

#[test]
fn flash_gqa_sm90a_and_sm120a_ptxas_zero_spill() {
    let export_dir = std::env::var("VK_EXPORT_M23A_DIR")
        .ok()
        .filter(|s| !s.is_empty())
        .map(|s| PathBuf::from(s).join("flash_gqa"));
    if let Some(dir) = &export_dir {
        fs::create_dir_all(dir).expect("create flash_gqa export dir");
    }

    let mut exported_meta_paths: Vec<String> = Vec::new();

    let sm90a_presets = [
        FlashGqaSm90aCfg::d128_s512(),
        FlashGqaSm90aCfg::d64_s512(),
        FlashGqaSm90aCfg::d128_s4096_h32_wg1(),
        FlashGqaSm90aCfg::d128_s4096_h32_wg2(),
        FlashGqaSm90aCfg::d128_s1024_s3_swap(),
    ];

    for cfg in sm90a_presets {
        let sub = build_flash_gqa_sm90a(cfg);
        let ptx_bytes = sub.ptx_bytes().expect("encode flash_gqa sm_90a PTX");
        let ptx_text = std::str::from_utf8(&ptx_bytes).expect("valid ASCII PTX");

        assert!(ptx_text.contains(".target sm_90a"));
        assert!(ptx_text.contains("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16"));
        assert!(ptx_text.contains("ldmatrix.sync.aligned.m8n8.x4.shared.b16"));
        assert!(ptx_text.contains("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16"));
        assert!(ptx_text.contains("shfl.sync.bfly.b32"));
        assert!(ptx_text.contains("cvt.rn.bf16x2.f32"));
        assert!(ptx_text.contains("cp.async.bulk.tensor.4d.global.shared::cta.tile.bulk_group"));

        let cubin_path = export_dir
            .as_ref()
            .map(|d| d.join(format!("{}.cubin", cfg.name)));
        let report = assemble_ptxas(cfg.name, "sm_90a", &ptx_bytes, cubin_path.as_deref());

        let (_, p_frame, l_frame) = sub.frames();
        let launch = read_launch(l_frame).expect("decode launch");
        let program = read_program(p_frame).expect("decode program");
        let lowered = lower_ptx(&launch, &program).expect("lower PTX");
        let ssa_words = program.reg_r_count + 2 * program.reg_rd_count + program.reg_f_count;

        let used_line = report
            .stderr
            .lines()
            .find(|l| l.contains("Used "))
            .unwrap_or("")
            .trim();
        eprintln!(
            "[flash_gqa] ptxas PASS {} (sm_90a): B={} H={}/{} S={} D={} wgs={} stages={} dyn_smem={}B stat_smem={}B ssa=(p={},r={},rd={},f={},words={}) lines={} [{}]",
            cfg.name,
            cfg.batch,
            cfg.heads,
            cfg.kv_heads,
            cfg.seq_len,
            cfg.head_dim,
            cfg.n_wgs,
            cfg.stages,
            launch.dynamic_smem_bytes,
            launch.static_smem_bytes,
            program.reg_p_count,
            program.reg_r_count,
            program.reg_rd_count,
            program.reg_f_count,
            ssa_words,
            lowered.lines.len(),
            used_line,
        );

        if let (Some(dir), Some(cp)) = (&export_dir, &cubin_path) {
            fs::write(dir.join(format!("{}.ptx", cfg.name)), &ptx_bytes).expect("write ptx");
            let cubin_bytes = fs::read(cp).expect("read cubin");
            let cubin_sha = sha256_hex(&cubin_bytes);
            let res_usage = cuobjdump_resource_usage(cp);
            assert!(
                res_usage.contains("LOCAL:0"),
                "{}: expected LOCAL:0 in cuobjdump:\n{res_usage}",
                cfg.name
            );
            let grid = [
                eval_const_dim(&launch.grid[0]),
                eval_const_dim(&launch.grid[1]),
                eval_const_dim(&launch.grid[2]),
            ];
            let params_json = build_4d_tma_params_json(
                &launch,
                cfg.batch,
                cfg.heads,
                cfg.kv_heads,
                cfg.seq_len,
                cfg.head_dim,
            );
            let meta = json!({
                "label": cfg.name,
                "op_kind": "flash_gqa_causal",
                "target_sm": "sm_90a",
                "entry": cfg.entry,
                "cubin_path": cp.to_string_lossy(),
                "cubin_sha256": cubin_sha,
                "batch": cfg.batch,
                "heads": cfg.heads,
                "kv_heads": cfg.kv_heads,
                "seq_len": cfg.seq_len,
                "head_dim": cfg.head_dim,
                "out_dtype": "BF16",
                "abs_tol": (cfg.abs_tol.m as f64) * 2.0f64.powi(cfg.abs_tol.e as i32),
                "grid": grid,
                "block": launch.block,
                "dyn_smem": launch.dynamic_smem_bytes,
                "stat_smem": launch.static_smem_bytes,
                "ptxas_regs": report.registers,
                "cuobjdump_resource_usage": res_usage,
                "params": params_json,
            });
            let meta_path = dir.join(format!("{}.meta.json", cfg.name));
            fs::write(
                &meta_path,
                serde_json::to_string_pretty(&meta).expect("json"),
            )
            .expect("write meta.json");
            exported_meta_paths.push(meta_path.to_string_lossy().into_owned());
        }
    }

    // Blackwell `sm_120a` Two-Stage `ldmatrix + mma.sync` Causal GQA presets
    // (plus `sm_90a` parity check variant so H20 silicon verifies the `mma.sync` +
    // `ldmatrix.trans` data path directly!).
    let sm120a_presets = [
        FlashGqaSm120aCfg::d128_s512(),
        FlashGqaSm120aCfg::d64_s512(),
        FlashGqaSm120aCfg::d128_s4096_h32(),
        FlashGqaSm120aCfg::sm90a_parity_check(),
    ];

    for cfg in sm120a_presets {
        let arch = match cfg.target {
            TargetArch::Sm90 => "sm_90",
            TargetArch::Sm90a => "sm_90a",
            TargetArch::Sm120 => "sm_120",
            TargetArch::Sm120a => "sm_120a",
        };
        let sub = build_flash_gqa_sm120a(cfg);
        let ptx_bytes = sub.ptx_bytes().expect("encode flash_gqa mma PTX");
        let ptx_text = std::str::from_utf8(&ptx_bytes).expect("valid ASCII PTX");

        assert!(ptx_text.contains(&format!(".target {arch}")));
        assert!(ptx_text.contains("ldmatrix.sync.aligned.m8n8.x4.shared.b16"));
        assert!(ptx_text.contains("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16"));
        assert!(ptx_text.contains("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"));
        assert!(ptx_text.contains("shfl.sync.bfly.b32"));
        assert!(ptx_text.contains("cvt.rn.bf16x2.f32"));

        let cubin_path = if cfg.target == TargetArch::Sm90a {
            export_dir
                .as_ref()
                .map(|d| d.join(format!("{}.cubin", cfg.name)))
        } else {
            None
        };
        let report = assemble_ptxas(cfg.name, arch, &ptx_bytes, cubin_path.as_deref());

        let (_, p_frame, l_frame) = sub.frames();
        let launch = read_launch(l_frame).expect("decode launch");
        let program = read_program(p_frame).expect("decode program");
        let lowered = lower_ptx(&launch, &program).expect("lower PTX");
        let ssa_words = program.reg_r_count + 2 * program.reg_rd_count + program.reg_f_count;

        let used_line = report
            .stderr
            .lines()
            .find(|l| l.contains("Used "))
            .unwrap_or("")
            .trim();
        eprintln!(
            "[flash_gqa] ptxas PASS {} ({arch}): B={} H={}/{} S={} D={} stages={} dyn_smem={}B stat_smem={}B ssa=(p={},r={},rd={},f={},words={}) lines={} [{}]",
            cfg.name,
            cfg.batch,
            cfg.heads,
            cfg.kv_heads,
            cfg.seq_len,
            cfg.head_dim,
            cfg.stages,
            launch.dynamic_smem_bytes,
            launch.static_smem_bytes,
            program.reg_p_count,
            program.reg_r_count,
            program.reg_rd_count,
            program.reg_f_count,
            ssa_words,
            lowered.lines.len(),
            used_line,
        );

        if let (Some(dir), Some(cp)) = (&export_dir, &cubin_path) {
            fs::write(dir.join(format!("{}.ptx", cfg.name)), &ptx_bytes).expect("write ptx");
            let cubin_bytes = fs::read(cp).expect("read cubin");
            let cubin_sha = sha256_hex(&cubin_bytes);
            let res_usage = cuobjdump_resource_usage(cp);
            assert!(
                res_usage.contains("LOCAL:0"),
                "{}: expected LOCAL:0 in cuobjdump:\n{res_usage}",
                cfg.name
            );
            let grid = [
                eval_const_dim(&launch.grid[0]),
                eval_const_dim(&launch.grid[1]),
                eval_const_dim(&launch.grid[2]),
            ];
            let params_json = build_4d_tma_params_json(
                &launch,
                cfg.batch,
                cfg.heads,
                cfg.kv_heads,
                cfg.seq_len,
                cfg.head_dim,
            );
            let meta = json!({
                "label": cfg.name,
                "op_kind": "flash_gqa_causal",
                "target_sm": arch,
                "entry": cfg.entry,
                "cubin_path": cp.to_string_lossy(),
                "cubin_sha256": cubin_sha,
                "batch": cfg.batch,
                "heads": cfg.heads,
                "kv_heads": cfg.kv_heads,
                "seq_len": cfg.seq_len,
                "head_dim": cfg.head_dim,
                "out_dtype": "BF16",
                "abs_tol": (cfg.abs_tol.m as f64) * 2.0f64.powi(cfg.abs_tol.e as i32),
                "grid": grid,
                "block": launch.block,
                "dyn_smem": launch.dynamic_smem_bytes,
                "stat_smem": launch.static_smem_bytes,
                "ptxas_regs": report.registers,
                "cuobjdump_resource_usage": res_usage,
                "params": params_json,
            });
            let meta_path = dir.join(format!("{}.meta.json", cfg.name));
            fs::write(
                &meta_path,
                serde_json::to_string_pretty(&meta).expect("json"),
            )
            .expect("write meta.json");
            exported_meta_paths.push(meta_path.to_string_lossy().into_owned());
        }
    }

    if let Some(dir) = &export_dir {
        fs::write(
            dir.join("index.json"),
            serde_json::to_string_pretty(&exported_meta_paths).expect("index json"),
        )
        .expect("write flash_gqa index.json");
    }
}

#[test]
fn flash_gqa_negative_twins_never_pass() {
    let faults = [
        ("omit_causal_mask", FlashGqaFault::OmitCausalMask),
        ("missing_rescale", FlashGqaFault::MissingRescale),
        ("bad_stage_barrier", FlashGqaFault::BadStageBarrier),
    ];

    for (tag, fault) in faults {
        let mut cfg90 = FlashGqaSm90aCfg::d128_s512();
        cfg90.entry = "flash_gqa_sm90a_neg";
        cfg90.fault = fault;
        let sub90 = build_flash_gqa_sm90a(cfg90);
        let ptx90 = sub90.ptx_bytes().expect("encode sm90a negative PTX");
        let rep90 = assemble_ptxas(&format!("sm90a_{tag}"), "sm_90a", &ptx90, None);
        let (s, p, l) = sub90.frames();
        let res90 = verify(s, p, l, None);
        assert!(
            !matches!(res90.verdict, Verdict::Pass(_)),
            "sm90a_{tag}: NEGATIVE TWIN FALSELY PASSED!"
        );
        eprintln!(
            "[flash_gqa] NEGATIVE sm90a_{tag}: ptxas_regs={:?} -> rejected ({:?})",
            rep90.registers,
            std::mem::discriminant(&res90.verdict)
        );

        let mut cfg120 = FlashGqaSm120aCfg::d128_s512();
        cfg120.entry = "flash_gqa_sm120a_neg";
        cfg120.fault = fault;
        let sub120 = build_flash_gqa_sm120a(cfg120);
        let ptx120 = sub120.ptx_bytes().expect("encode sm120a negative PTX");
        let rep120 = assemble_ptxas(&format!("sm120a_{tag}"), "sm_120a", &ptx120, None);
        let (s, p, l) = sub120.frames();
        let res120 = verify(s, p, l, None);
        assert!(
            !matches!(res120.verdict, Verdict::Pass(_)),
            "sm120a_{tag}: NEGATIVE TWIN FALSELY PASSED!"
        );
        eprintln!(
            "[flash_gqa] NEGATIVE sm120a_{tag}: ptxas_regs={:?} -> rejected ({:?})",
            rep120.registers,
            std::mem::discriminant(&res120.verdict)
        );
    }
}

#[test]
fn flash_gqa_plan_extraction_smoke() {
    let sm90a_presets = [
        FlashGqaSm90aCfg::d128_s512(),
        FlashGqaSm90aCfg::d64_s512(),
        FlashGqaSm90aCfg::d128_s4096_h32_wg1(),
        FlashGqaSm90aCfg::d128_s4096_h32_wg2(),
        FlashGqaSm90aCfg::d128_s1024_s3_swap(),
    ];
    for cfg in sm90a_presets {
        let sub = build_flash_gqa_sm90a(cfg);
        let (s_f, p_f, l_f) = sub.frames();
        let spec = read_spec(s_f).expect("spec");
        let prog = read_program(p_f).expect("prog");
        let launch = read_launch(l_f).expect("launch");
        let lowered = lower_ptx(&launch, &prog).expect("lower");
        assert!(
            extract_tc_online_plan(&spec, &prog, &launch, &lowered.lines).is_some(),
            "POSITIVE sm90a {} failed plan extraction!",
            cfg.name
        );
    }

    let sm120a_presets = [
        FlashGqaSm120aCfg::d128_s512(),
        FlashGqaSm120aCfg::d64_s512(),
        FlashGqaSm120aCfg::d128_s4096_h32(),
        FlashGqaSm120aCfg::sm90a_parity_check(),
    ];
    for cfg in sm120a_presets {
        let sub = build_flash_gqa_sm120a(cfg);
        let (s_f, p_f, l_f) = sub.frames();
        let spec = read_spec(s_f).expect("spec");
        let prog = read_program(p_f).expect("prog");
        let launch = read_launch(l_f).expect("launch");
        let lowered = lower_ptx(&launch, &prog).expect("lower");
        assert!(
            extract_tc_online_plan(&spec, &prog, &launch, &lowered.lines).is_some(),
            "POSITIVE sm120a {} failed plan extraction!",
            cfg.name
        );
    }

    let faults = [
        ("omit_causal_mask", FlashGqaFault::OmitCausalMask),
        ("missing_rescale", FlashGqaFault::MissingRescale),
        ("bad_stage_barrier", FlashGqaFault::BadStageBarrier),
    ];
    for (tag, fault) in faults {
        let mut c90 = FlashGqaSm90aCfg::d128_s512();
        c90.entry = "flash_gqa_sm90a_neg";
        c90.fault = fault;
        let sub90 = build_flash_gqa_sm90a(c90);
        let (s_f, p_f, l_f) = sub90.frames();
        let spec = read_spec(s_f).expect("spec");
        let prog = read_program(p_f).expect("prog");
        let launch = read_launch(l_f).expect("launch");
        let lowered = lower_ptx(&launch, &prog).expect("lower");
        assert!(
            extract_tc_online_plan(&spec, &prog, &launch, &lowered.lines).is_none(),
            "NEGATIVE sm90a_{tag} falsely matched plan!"
        );

        let mut c120 = FlashGqaSm120aCfg::d128_s512();
        c120.entry = "flash_gqa_sm120a_neg";
        c120.fault = fault;
        let sub120 = build_flash_gqa_sm120a(c120);
        let (s_f, p_f, l_f) = sub120.frames();
        let spec = read_spec(s_f).expect("spec");
        let prog = read_program(p_f).expect("prog");
        let launch = read_launch(l_f).expect("launch");
        let lowered = lower_ptx(&launch, &prog).expect("lower");
        assert!(
            extract_tc_online_plan(&spec, &prog, &launch, &lowered.lines).is_none(),
            "NEGATIVE sm120a_{tag} falsely matched plan!"
        );
    }
}
