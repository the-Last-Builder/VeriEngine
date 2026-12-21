//! CUDA `ptxas -v` zero-spill validation for `sm_90a` and `sm_120a` SOTA GEMM
//! schedules (`64x128x64`, `64x256x64`, warp-specialized `128x128x64`,
//! `128x256x64`, and Blackwell `sm_120a` prefetched `32x32x64`), plus optional
//! `VK_EXPORT_M23A_DIR` preview `.cubin` + `meta.json` exporter for local H20
//! silicon-first checks.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use serde_json::json;
use verikernel::SwizzleKind;
use verikernel_cli::{PtxasReport, parse_ptxas_report, sha256_hex};
use verikernel_format::{lower_ptx, read_launch, read_program};
use verikernel_model::launch::{CoreParamKind, DimExpr};

use super::{GemmScheduleKind, GemmSotaCfg, build_gemm_sota, build_gemm_sota_sm120a_32x32x64_p3};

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
    assert!(
        !stderr.contains("C7508"),
        "{label}: ptxas ignored setmaxnreg (C7508):\n{stderr}"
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

#[test]
fn gemm_sota_sm90a_and_sm120a_ptxas_zero_spill() {
    let export_dir = std::env::var("VK_EXPORT_M23A_DIR")
        .ok()
        .filter(|s| !s.is_empty())
        .map(|s| PathBuf::from(s).join("gemm_sota"));
    if let Some(dir) = &export_dir {
        fs::create_dir_all(dir).expect("create gemm_sota export dir");
    }

    let sm90a_presets = [
        GemmSotaCfg::sm90a_64x128x64_p3_4096(),
        GemmSotaCfg::sm90a_64x128x64_p4_4096(),
        GemmSotaCfg::sm90a_64x256x64_p4_4096(),
        GemmSotaCfg::sm90a_wg384_128x128x64_s4_4096(),
        GemmSotaCfg::sm90a_wg384_128x256x64_s3_4096(),
    ];

    let mut exported_meta_paths: Vec<String> = Vec::new();

    for cfg in sm90a_presets {
        let sub = build_gemm_sota(cfg);
        let ptx_bytes = sub.ptx_bytes().expect("encode gemm_sota sm_90a PTX");
        let ptx_text = std::str::from_utf8(&ptx_bytes).expect("valid ASCII PTX");

        assert!(ptx_text.contains("wgmma.mma_async.sync.aligned.m64n"));
        assert!(ptx_text.contains("stmatrix.sync.aligned.m8n8.x4.shared.b16"));
        assert!(ptx_text.contains("cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group"));
        if cfg.kind == GemmScheduleKind::WarpSpecialized2Cons {
            assert!(ptx_text.contains("setmaxnreg.dec.sync.aligned.u32"));
            assert!(ptx_text.contains("setmaxnreg.inc.sync.aligned.u32"));
        }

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
            "[gemm_sota] ptxas PASS {} (sm_90a): {}x{}x{} block={} stages={} dyn_smem={}B stat_smem={}B ssa=(p={},r={},rd={},f={},words={}) lines={} [{}]",
            cfg.name,
            cfg.m_val,
            cfg.n_val,
            cfg.k_val,
            launch.block[0],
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
            let params_json: Vec<serde_json::Value> = launch
                .params
                .iter()
                .map(|p| match p.kind {
                    CoreParamKind::TensorMap { map_id } => {
                        let tm = &launch.tensor_maps[map_id as usize];
                        json!({
                            "kind": "TensorMap",
                            "buf_id": tm.buf_id,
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
                    CoreParamKind::PeerPtrTable { buf_id, rank_count } => json!({
                        "kind": "PeerPtrTable",
                        "buf_id": buf_id,
                        "rank_count": rank_count,
                    }),
                })
                .collect();
            let grid = [
                eval_const_dim(&launch.grid[0]),
                eval_const_dim(&launch.grid[1]),
                eval_const_dim(&launch.grid[2]),
            ];
            let meta = json!({
                "label": cfg.name,
                "op_kind": "contraction",
                "target_sm": "sm_90a",
                "entry": cfg.entry,
                "cubin_path": cp.to_string_lossy(),
                "cubin_sha256": cubin_sha,
                "m": cfg.m_val,
                "n": cfg.n_val,
                "k": cfg.k_val,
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
        .expect("write gemm_sota index.json");
    }

    // Blackwell `sm_120a` prefetched `32x32x64` stages=3 warp-MMA GEMM.
    let sub120 = build_gemm_sota_sm120a_32x32x64_p3(4096, 4096, 4096);
    let ptx120 = sub120.ptx_bytes().expect("encode sm_120a gemm_sota PTX");
    let ptx120_text = std::str::from_utf8(&ptx120).expect("valid ASCII PTX");
    assert!(ptx120_text.contains(".target sm_120a"));
    assert!(ptx120_text.contains("ldmatrix.sync.aligned.m8n8.x4.shared.b16"));
    assert!(ptx120_text.contains("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"));
    let rep120 = assemble_ptxas("gemm_sota_sm120a_32x32x64_p3", "sm_120a", &ptx120, None);
    let (_, p120, l120) = sub120.frames();
    let launch120 = read_launch(l120).expect("decode sm120a launch");
    let prog120 = read_program(p120).expect("decode sm120a program");
    let lowered120 = lower_ptx(&launch120, &prog120).expect("lower sm120a PTX");
    let used120 = rep120
        .stderr
        .lines()
        .find(|l| l.contains("Used "))
        .unwrap_or("")
        .trim();
    eprintln!(
        "[gemm_sota] ptxas PASS gemm_sota_sm120a_32x32x64_p3 (sm_120a): dyn_smem={}B lines={} [{}]",
        launch120.dynamic_smem_bytes,
        lowered120.lines.len(),
        used120,
    );
}

#[test]
fn gemm_sota_formal_verify_and_package() {
    use crate::tiled_sota::{check_preset_times, packaging::assert_packaged_sota, verify_preset};

    use verikernel_check::{Pending, Verdict, scalar::PrepareError};

    let mut times = Vec::new();
    for cfg in [
        GemmSotaCfg::sm90a_64x128x64_p3_4096(),
        GemmSotaCfg::sm90a_64x128x64_p4_4096(),
        GemmSotaCfg::sm90a_64x256x64_p4_4096(),
    ] {
        let sub = build_gemm_sota(cfg);
        let (checked, elapsed) = verify_preset(cfg.name, &sub);
        times.push(elapsed);
        if cfg.name == GemmSotaCfg::sm90a_64x128x64_p4_4096().name {
            assert_packaged_sota(
                &checked,
                "gemm_sota",
                cfg.name,
                "sm_90a",
                cfg.entry,
                3,
                [128, 1, 1],
            );
        }
    }
    let name = "gemm_sota_sm120a_32x32x64_p3";
    let sub = build_gemm_sota_sm120a_32x32x64_p3(4096, 4096, 4096);
    let (checked, elapsed) = verify_preset(name, &sub);
    times.push(elapsed);
    assert_packaged_sota(&checked, "gemm_sota", name, "sm_120a", name, 2, [32, 1, 1]);

    check_preset_times("gemm_sota", &times);

    // Keep the advisory warp-specialized probes separate from the certified timings.
    let mut hinted = Vec::new();
    for cfg in [
        GemmSotaCfg::sm90a_wg384_128x128x64_s4_4096(),
        GemmSotaCfg::sm90a_wg384_128x256x64_s3_4096(),
    ] {
        let sub = build_gemm_sota(cfg);
        let bytes = sub.hints_bytes().expect("encode schedule hints");
        let hints = verikernel_format::read_hints(&bytes).expect("decode schedule hints");
        let tracks = hints.track_slices();
        let advice = hints.as_hints(&tracks);
        let (verdict, elapsed) = crate::tiled_sota::time_preset(cfg.name, &sub, Some(&advice));
        assert!(matches!(
            verdict,
            Verdict::Pass(_)
                | Verdict::Inconclusive(Pending::Preparation(PrepareError::UnsupportedDomain))
        ));
        hinted.push(elapsed);
    }
    check_preset_times("gemm_sota wg384 with hints", &hinted);
}

#[test]
fn gemm_sota_negative_controls_never_pass() {
    use crate::tiled_sota::assert_rejected;
    use verikernel_format::freeze_launch;

    let mut cfg = GemmSotaCfg::sm90a_64x128x64_p4_4096();
    let sub = build_gemm_sota(cfg);
    let (s, p, l) = sub.frames();
    let mut launch = read_launch(l).expect("decode launch");
    launch.dynamic_smem_bytes = 0;
    assert_rejected(
        "missing shared storage",
        s,
        p,
        &freeze_launch(&launch).unwrap(),
    );
    let mut launch = read_launch(l).expect("decode launch");
    launch.block[0] /= 2;
    assert_rejected("partial warpgroup", s, p, &freeze_launch(&launch).unwrap());

    cfg.abs_tol = verimath::CoreDy { m: 1, e: -30 };
    let tight = build_gemm_sota(cfg);
    let (s, p, l) = tight.frames();
    assert_rejected("insufficient rounding budget", s, p, l);
}
