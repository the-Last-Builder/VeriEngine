//! CUDA 13.0 `ptxas -arch=sm_90a -v` zero-spill validation, virtual SSA register
//! budget checks, lowered `FlatPtxLine` PC skeleton inspection, 3-primitive
//! `Hints` round-trip & erasure tests, and heterogeneous negative-twin tests.

use std::io::Write;
use std::process::{Command, Stdio};

use verikernel::{HintScope, Hints, TargetSlice};
use verikernel_check::{Verdict, verify};
use verikernel_cli::{PtxasReport, parse_ptxas_report, sha256_hex};
use verikernel_format::{lower_ptx, read_hints, read_launch, read_program};
use verikernel_model::ir::{FlatPtxLine, KernelInst};

use super::{EpilogueKind, WarpgroupGemmCfg, WgFault, build_warpgroup_gemm};

fn assemble_ptxas_sm90a(label: &str, ptx_bytes: &[u8]) -> PtxasReport {
    let mut child = Command::new("ptxas")
        .args(["-v", "-arch=sm_90a", "/dev/stdin", "-o", "/dev/null"])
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
        "{label}: ptxas -arch=sm_90a failed (exit={:?}):\n{stderr}",
        out.status.code()
    );
    assert!(
        !stderr.contains("C7508"),
        "{label}: ptxas ignored setmaxnreg (C7508):\n{stderr}"
    );
    parse_ptxas_report("sm_90a", &stderr)
        .unwrap_or_else(|e| panic!("{label}: ptxas spill/stack check failed: {e}\n{stderr}"))
}

fn format_flat_line(pc: usize, line: &FlatPtxLine) -> Option<String> {
    match line {
        FlatPtxLine::Label { id } => Some(format!("  pc={pc:03}: Label(L_{id})")),
        FlatPtxLine::Branch { target_label } => {
            Some(format!("  pc={pc:03}: Branch(L_{target_label})"))
        }
        FlatPtxLine::BranchIf {
            pred,
            negated,
            target_label,
        } => {
            let neg = if *negated { "!" } else { "" };
            Some(format!(
                "  pc={pc:03}: BranchIf(@{neg}%p{}, L_{target_label})",
                pred.id
            ))
        }
        FlatPtxLine::Ret => Some(format!("  pc={pc:03}: Ret")),
        FlatPtxLine::Inst { inst } => {
            let tag = match inst {
                KernelInst::BarSync => "BarSync",
                KernelInst::MbarrierInit {
                    expected_arrivals, ..
                } => {
                    return Some(format!(
                        "  pc={pc:03}: MbarrierInit(arrivals={expected_arrivals})"
                    ));
                }
                KernelInst::FenceMbarrierInitReleaseCluster => "FenceMbarrierInitReleaseCluster",
                KernelInst::SetMaxNReg { regs, is_inc } => {
                    let kind = if *is_inc { "inc" } else { "dec" };
                    return Some(format!("  pc={pc:03}: SetMaxNReg({kind}, {regs})"));
                }
                KernelInst::MbarrierWaitParity { .. } => "MbarrierWaitParity",
                KernelInst::TmaLoadG2S { map_id, .. } => {
                    return Some(format!("  pc={pc:03}: TmaLoadG2S(map={map_id})"));
                }
                KernelInst::MbarrierArriveExpectTx { tx_bytes, .. } => {
                    return Some(format!(
                        "  pc={pc:03}: MbarrierArriveExpectTx(tx={tx_bytes})"
                    ));
                }
                KernelInst::WgmmaFence => "WgmmaFence",
                KernelInst::WgmmaMmaAsyncSsBf16 { n_dim, .. } => {
                    return Some(format!("  pc={pc:03}: WgmmaMmaAsyncSsBf16(n={n_dim})"));
                }
                KernelInst::WgmmaCommitGroup => "WgmmaCommitGroup",
                KernelInst::WgmmaWaitGroup { max_pending } => {
                    return Some(format!("  pc={pc:03}: WgmmaWaitGroup({max_pending})"));
                }
                KernelInst::MbarrierArrive { .. } => "MbarrierArrive",
                KernelInst::StMatrixX4B16 { .. } => "StMatrixX4B16",
                KernelInst::FenceProxyAsyncSharedCta => "FenceProxyAsyncSharedCta",
                KernelInst::TmaStoreS2G { map_id, .. } => {
                    return Some(format!("  pc={pc:03}: TmaStoreS2G(map={map_id})"));
                }
                KernelInst::BulkCommitGroup => "BulkCommitGroup",
                KernelInst::BulkWaitGroup {
                    max_pending,
                    read_only,
                } => {
                    let ro = if *read_only { ".read" } else { "" };
                    return Some(format!("  pc={pc:03}: BulkWaitGroup{ro}({max_pending})"));
                }
                _ => return None,
            };
            Some(format!("  pc={pc:03}: {tag}"))
        }
    }
}

#[test]
fn warpgroup_sota_kernels_ptxas_sm90a_zero_spill_and_pc_skeleton() {
    let presets = [
        (
            "wg256_global_2stage",
            WarpgroupGemmCfg::wg256_global_2stage(),
        ),
        (
            "wg256_global_bf16_2stage",
            WarpgroupGemmCfg::wg256_global_bf16_2stage(),
        ),
        (
            "wg384_global_3stage",
            WarpgroupGemmCfg::wg384_global_3stage(),
        ),
        (
            "wg256_tma_epilogue_2stage",
            WarpgroupGemmCfg::wg256_tma_epilogue_2stage(),
        ),
        (
            "wg384_tma_epilogue_3stage",
            WarpgroupGemmCfg::wg384_tma_epilogue_3stage(),
        ),
    ];

    for (label, cfg) in presets {
        assert!(
            cfg.wraparounds() > 4,
            "{label}: expected >4 generation wraparounds, got {}",
            cfg.wraparounds()
        );
        assert!(
            cfg.cta_register_sum() <= 65_536,
            "{label}: CTA register sum {} exceeds 65,536",
            cfg.cta_register_sum()
        );

        let sub = build_warpgroup_gemm(cfg, true);
        let ptx_bytes = sub.ptx_bytes().expect("encode warpgroup PTX");
        let ptx_text = std::str::from_utf8(&ptx_bytes).expect("valid ASCII PTX");

        assert!(ptx_text.contains(&format!(".maxnreg {}", cfg.base_regs)));
        assert!(ptx_text.contains(&format!(
            "setmaxnreg.dec.sync.aligned.u32 {};",
            cfg.prod_regs
        )));
        assert!(ptx_text.contains(&format!(
            "setmaxnreg.inc.sync.aligned.u32 {};",
            cfg.cons_regs
        )));
        if cfg.epilogue == EpilogueKind::TmaStoreS2g {
            assert!(ptx_text.contains("cvt.rn.bf16x2.f32 "));
            assert!(ptx_text.contains("stmatrix.sync.aligned.m8n8.x4.shared.b16 "));
            assert!(ptx_text.contains("fence.proxy.async.shared::cta;"));
            assert!(
                ptx_text.contains("cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group ")
            );
            assert!(ptx_text.contains("cp.async.bulk.commit_group;"));
            assert!(ptx_text.contains("cp.async.bulk.wait_group 0;"));
        }

        let report = assemble_ptxas_sm90a(label, &ptx_bytes);
        let (_, p_frame, l_frame) = sub.frames();
        let launch = read_launch(l_frame).expect("decode launch frame");
        let program = read_program(p_frame).expect("decode program frame");
        let lowered = lower_ptx(&launch, &program).expect("lower warpgroup PTX");

        let ssa_words = program.reg_r_count + 2 * program.reg_rd_count + program.reg_f_count;
        assert!(
            ssa_words <= 512,
            "{label}: virtual SSA register words {ssa_words} exceeds 512"
        );

        let mut skeleton = Vec::new();
        for (pc, line) in lowered.lines.iter().enumerate() {
            if let Some(s) = format_flat_line(pc, line) {
                skeleton.push(s);
            }
        }
        assert!(
            skeleton.iter().any(|s| s.contains("SetMaxNReg(dec")),
            "{label}: missing SetMaxNReg(dec) in lowered PC skeleton"
        );
        assert!(
            skeleton.iter().any(|s| s.contains("SetMaxNReg(inc")),
            "{label}: missing SetMaxNReg(inc) in lowered PC skeleton"
        );

        let bar_line = report
            .stderr
            .lines()
            .find(|l| l.contains("Used "))
            .unwrap_or("")
            .trim();
        eprintln!(
            "[warpgroup] ptxas PASS {label}: block={} stages={} wraps={} smem={}B(dyn)+{}B(stat) cta_regs={} ssa=(p={},h={},r={},rd={},f={},words={}) ptxas=[{bar_line}] lines={}",
            cfg.block_x,
            cfg.stages,
            cfg.wraparounds(),
            launch.dynamic_smem_bytes,
            launch.static_smem_bytes,
            cfg.cta_register_sum(),
            program.reg_p_count,
            program.reg_h_count,
            program.reg_r_count,
            program.reg_rd_count,
            program.reg_f_count,
            ssa_words,
            lowered.lines.len(),
        );
        eprintln!(
            "[warpgroup] PC skeleton for {label}:\n{}",
            skeleton.join("\n")
        );
    }
}

#[test]
fn warpgroup_hints_roundtrip_and_erasure_bit_identical() {
    let cases = [
        (
            "wg256_global_2stage",
            WarpgroupGemmCfg::wg256_global_2stage(),
        ),
        (
            "wg384_global_3stage",
            WarpgroupGemmCfg::wg384_global_3stage(),
        ),
        (
            "wg256_tma_epilogue_2stage",
            WarpgroupGemmCfg::wg256_tma_epilogue_2stage(),
        ),
        (
            "wg384_tma_epilogue_3stage",
            WarpgroupGemmCfg::wg384_tma_epilogue_3stage(),
        ),
    ];

    for (label, cfg) in cases {
        let plain = build_warpgroup_gemm(cfg, false);
        let hinted = build_warpgroup_gemm(cfg, true);
        let mut bad_lag_cfg = cfg;
        bad_lag_cfg.fault = WgFault::WrongReadsFromLag;
        let bad_lag = build_warpgroup_gemm(bad_lag_cfg, true);

        // 100% Hint Erasure: identical (S, P, L) frames and identical PTX SHA-256.
        assert_eq!(
            plain.frames(),
            hinted.frames(),
            "{label}: hinted frames diverged"
        );
        assert_eq!(
            plain.frames(),
            bad_lag.frames(),
            "{label}: wrong-lag frames diverged"
        );

        let plain_sha = sha256_hex(&plain.ptx_bytes().expect("plain ptx"));
        let hinted_sha = sha256_hex(&hinted.ptx_bytes().expect("hinted ptx"));
        let bad_lag_sha = sha256_hex(&bad_lag.ptx_bytes().expect("bad_lag ptx"));
        assert_eq!(
            plain_sha, hinted_sha,
            "{label}: hinted PTX SHA-256 diverged"
        );
        assert_eq!(
            plain_sha, bad_lag_sha,
            "{label}: bad_lag PTX SHA-256 diverged"
        );

        // Wire `'H'` v1 round-trip for all 3 primitives.
        let h_bytes = hinted.hints_bytes().expect("freeze hints");
        let decoded = read_hints(&h_bytes).expect("decode hints");
        assert_eq!(
            decoded.scoped.len(),
            1,
            "{label}: expected 1 ScopedRepresents"
        );
        assert_eq!(decoded.scoped[0].scope, HintScope::TopLevel);
        assert!(matches!(
            decoded.scoped[0].slice,
            TargetSlice::RecurrencePrefix { .. }
        ));
        assert_eq!(decoded.reads_from.len(), 1, "{label}: expected 1 ReadsFrom");
        assert_eq!(decoded.reads_from[0].generation_stride, 1);
        assert_eq!(decoded.reads_from[0].generation_offset, 0);
        assert_eq!(decoded.tracks.len(), 1, "{label}: expected 1 Track");

        let bad_bytes = bad_lag.hints_bytes().expect("freeze bad-lag hints");
        let bad_decoded = read_hints(&bad_bytes).expect("decode bad-lag hints");
        assert_eq!(bad_decoded.reads_from[0].generation_stride, 2);
        assert_eq!(bad_decoded.reads_from[0].generation_offset, 1);

        // Verify exact Hint Erasure under absent, valid, wrong-lag (N4), and stale/foreign hints:
        // when `verify` passes (Sub-stage 3+), every regime must Pass with bit-identical PTX bytes;
        // when non-Pass, no hint regime may spuriously produce Pass.
        let (s, p, l) = plain.frames();
        let v_none = verify(s, p, l, None);
        let v_good = hinted.with_hints(|h| verify(s, p, l, Some(h)));
        let v_bad_lag = bad_lag.with_hints(|h| verify(s, p, l, Some(h)));
        let foreign = Hints {
            contract: b"foreign-contract",
            program: b"foreign-program",
            launch: b"foreign-launch",
            observations: &[],
            scoped: &[],
            reads_from: &[],
            tracks: &[],
        };
        let v_foreign = verify(s, p, l, Some(&foreign));
        let regimes = [
            ("valid", &v_good),
            ("N4_wrong_reads_from_lag", &v_bad_lag),
            ("stale_foreign", &v_foreign),
        ];
        match &v_none.verdict {
            Verdict::Pass(k0) => {
                for (regime, rep) in regimes {
                    let Verdict::Pass(ki) = &rep.verdict else {
                        panic!("{label} [{regime}]: expected Verdict::Pass under Hint Erasure");
                    };
                    assert_eq!(
                        ki.emit(),
                        k0.emit(),
                        "{label} [{regime}]: emitted PTX bytes diverged under Hint Erasure"
                    );
                }
            }
            _ => {
                for (regime, rep) in regimes {
                    assert!(
                        !matches!(rep.verdict, Verdict::Pass(_)),
                        "{label} [{regime}]: hint regime falsely produced Verdict::Pass"
                    );
                }
            }
        }
    }
}

#[test]
fn warpgroup_heterogeneous_negative_twins_never_pass() {
    let mut n1 = WarpgroupGemmCfg::wg256_global_2stage();
    n1.entry = "wg_neg_n1_missing_dec";
    n1.fault = WgFault::MissingSetMaxNRegDec;

    let mut n2 = WarpgroupGemmCfg::wg384_global_3stage();
    n2.entry = "wg_neg_n2_imbalanced_regs";
    n2.fault = WgFault::ImbalancedSetMaxNReg;
    assert_eq!(n2.cta_register_sum(), 66_560);
    assert!(n2.cta_register_sum() > 65_536);

    let mut n3a = WarpgroupGemmCfg::wg256_global_2stage();
    n3a.entry = "wg_neg_n3a_missing_arrive_empty";
    n3a.fault = WgFault::MissingArriveEmpty;

    let mut n3b = WarpgroupGemmCfg::wg256_global_2stage();
    n3b.entry = "wg_neg_n3b_missing_wait_full";
    n3b.fault = WgFault::MissingWaitFull;

    let mut n5a = WarpgroupGemmCfg::wg256_tma_epilogue_2stage();
    n5a.entry = "wg_neg_n5a_epilogue_read_only_wait";
    n5a.fault = WgFault::EpilogueReadOnlyWaitOnly;

    let mut n5b = WarpgroupGemmCfg::wg256_tma_epilogue_2stage();
    n5b.entry = "wg_neg_n5b_epilogue_overwrite_before_read_wait";
    n5b.fault = WgFault::EpilogueOverwriteBeforeReadWait;

    // N4 (`WrongReadsFromLag`) carries valid (S, P, L) and is tested solely for
    // bit-identical Hint Erasure in `warpgroup_hints_roundtrip_and_erasure_bit_identical`.
    let twins = [
        ("N1_missing_setmaxnreg_dec", n1),
        ("N2_imbalanced_setmaxnreg_66560", n2),
        ("N3a_missing_arrive_empty", n3a),
        ("N3b_missing_wait_full", n3b),
        ("N5a_epilogue_read_only_wait_only", n5a),
        ("N5b_epilogue_overwrite_before_read_wait", n5b),
    ];

    for (label, cfg) in twins {
        let sub = build_warpgroup_gemm(cfg, true);
        let ptx_bytes = sub.ptx_bytes().expect("encode negative twin PTX");
        let ptx_text = std::str::from_utf8(&ptx_bytes).expect("ASCII PTX");

        // Every negative twin is syntactically valid PTX that CUDA `ptxas` alone
        // cannot refute, demonstrating why VeriKernel's formal verifier is required.
        let ptxas = assemble_ptxas_sm90a(label, &ptx_bytes);

        match cfg.fault {
            WgFault::MissingSetMaxNRegDec => {
                assert!(!ptx_text.contains("setmaxnreg.dec."));
                assert_eq!(ptx_text.matches("setmaxnreg.inc.").count(), 2);
            }
            WgFault::ImbalancedSetMaxNReg => {
                assert!(ptx_text.contains("setmaxnreg.dec.sync.aligned.u32 40;"));
                assert!(ptx_text.contains("setmaxnreg.inc.sync.aligned.u32 240;"));
            }
            WgFault::MissingArriveEmpty => {
                assert!(!ptx_text.contains("mbarrier.arrive.shared::cta.b64"));
            }
            WgFault::MissingWaitFull => {
                assert_eq!(
                    ptx_text
                        .matches("mbarrier.try_wait.parity.shared::cta.b64")
                        .count(),
                    1
                );
            }
            WgFault::EpilogueReadOnlyWaitOnly => {
                assert!(ptx_text.contains("cp.async.bulk.wait_group.read 0;"));
                assert!(!ptx_text.contains("cp.async.bulk.wait_group 0;"));
            }
            WgFault::EpilogueOverwriteBeforeReadWait => {
                let store_pos = ptx_text
                    .find("cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group")
                    .expect("tma_store_s2g present");
                let wait_pos = ptx_text
                    .find("cp.async.bulk.wait_group 0;")
                    .expect("wait_group present");
                let after_store = &ptx_text[store_pos..wait_pos];
                assert!(
                    after_store.contains("stmatrix.sync.aligned.m8n8.x4.shared.b16"),
                    "{label}: expected premature stmatrix overwrite between store and wait"
                );
            }
            WgFault::None | WgFault::WrongReadsFromLag => unreachable!(),
        }

        let (s, p, l) = sub.frames();
        let res_no_hints = verify(s, p, l, None);
        let res_with_hints = sub.with_hints(|h| verify(s, p, l, Some(h)));
        assert!(
            !matches!(res_no_hints.verdict, Verdict::Pass(_)),
            "{label}: NEGATIVE TWIN FALSELY PASSED (no hints)!"
        );
        assert!(
            !matches!(res_with_hints.verdict, Verdict::Pass(_)),
            "{label}: NEGATIVE TWIN FALSELY PASSED (with hints)!"
        );
        eprintln!(
            "[warpgroup] NEGATIVE {label}: ptxas_regs={:?} (ptxas silent) -> verifier non-Pass confirmed ({:?})",
            ptxas.registers,
            std::mem::discriminant(&res_with_hints.verdict)
        );
    }
}
