//! `ptxas` zero-stack, zero-spill assembly of the verified encoder output for
//! integer word transfers, system-scope mailbox accesses, the approximate
//! reciprocal square root and peer pointer table parameters on `sm_90a` and
//! `sm_120a`. These frames never reach `package`: only a checked kernel can.

use std::io::Write;
use std::process::{Command, Stdio};

use verikernel_cli::{PtxasReport, parse_ptxas_report};
use verikernel_format::encode_ptx;
use verikernel_model::ir::{KernelInst, KernelProgram, KernelStmt, Reg32, Reg64, RegF32};
use verikernel_model::launch::{CoreLaunch, CoreParamDecl, CoreParamKind, DimExpr, TargetArch};

const TARGETS: [(TargetArch, &str); 2] = [
    (TargetArch::Sm90a, "sm_90a"),
    (TargetArch::Sm120a, "sm_120a"),
];

fn r(id: u32) -> Reg32 {
    Reg32 { id }
}
fn rd(id: u32) -> Reg64 {
    Reg64 { id }
}
fn f(id: u32) -> RegF32 {
    RegF32 { id }
}

fn param(param_id: u32, name: &[u8], kind: CoreParamKind) -> CoreParamDecl {
    CoreParamDecl {
        param_id,
        name: name.to_vec(),
        kind,
    }
}

/// Parameters: `data` (pointer), `peers` (peer pointer table over `data`)
/// and `flag` (mailbox pointer), loaded into `%rd0`, `%rd1` and `%rd2`.
fn launch(target_arch: TargetArch) -> CoreLaunch {
    CoreLaunch {
        entry_name: b"word_access".to_vec(),
        target_arch,
        block: [32, 1, 1],
        grid: [DimExpr::Const { val: 1 }; 3],
        static_smem_bytes: 0,
        dynamic_smem_bytes: 0,
        max_smem_limit: 0,
        maxnreg: None,
        params: vec![
            param(0, b"data", CoreParamKind::Ptr { buf_id: 0 }),
            param(
                1,
                b"peers",
                CoreParamKind::PeerPtrTable {
                    buf_id: 0,
                    rank_count: 8,
                },
            ),
            param(2, b"flag", CoreParamKind::Ptr { buf_id: 1 }),
        ],
        tensor_maps: vec![],
        shared_regions: vec![],
    }
}

fn program(body: Vec<KernelInst>) -> KernelProgram {
    let mut stmts: Vec<KernelStmt> = (0..3)
        .map(|id| KernelInst::LoadParamU64 {
            dst_rd: rd(id),
            param_id: id,
        })
        .chain(body)
        .map(|inst| KernelStmt::Inst { site_id: 0, inst })
        .collect();
    for (site_id, stmt) in stmts.iter_mut().enumerate() {
        if let KernelStmt::Inst { site_id: id, .. } = stmt {
            *id = site_id as u32;
        }
    }
    KernelProgram {
        reg_p_count: 0,
        reg_h_count: 0,
        reg_r_count: 2,
        reg_rd_count: 4,
        reg_f_count: 2,
        body: stmts,
    }
}

fn assemble(label: &str, arch: &str, ptx: &[u8]) -> PtxasReport {
    let mut child = Command::new("ptxas")
        .arg(format!("-arch={arch}"))
        .args([
            "--warn-on-spills",
            "--warn-on-local-memory-usage",
            "--warning-as-error",
            "-v",
            "-o",
            "/dev/null",
            "-",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("CUDA ptxas must be installed inside container");
    child
        .stdin
        .take()
        .expect("ptxas stdin pipe")
        .write_all(ptx)
        .expect("write PTX to ptxas stdin");
    let out = child.wait_with_output().expect("wait for ptxas");
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(
        out.status.success(),
        "{label}: ptxas -arch={arch} failed:\n{stderr}"
    );
    parse_ptxas_report(arch, &stderr)
        .unwrap_or_else(|e| panic!("{label}: ptxas stack/spill check failed: {e}\n{stderr}"))
}

/// Encode with the verified encoder, require each exact row and assemble it
/// with zero stack and zero spills on both targets.
fn check(label: &str, body: fn() -> Vec<KernelInst>, rows: &[&str]) {
    for (target, arch) in TARGETS {
        let ptx = encode_ptx(&launch(target), &program(body())).expect("encodable frame");
        let text = std::str::from_utf8(&ptx).expect("ASCII PTX");
        assert!(
            text.contains(".param .u64 data, .param .u64 peers, .param .u64 flag"),
            "{label}: {text}"
        );
        for row in rows {
            assert!(text.contains(row), "{label}: missing {row:?} in\n{text}");
        }
        let report = assemble(label, arch, &ptx);
        assert!(
            report
                .stderr
                .contains("0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads"),
            "{label} on {arch}:\n{}",
            report.stderr
        );
    }
}

#[test]
fn rsqrt_approx_ftz_f32_assembles_without_stack_or_spills() {
    check(
        "rsqrt",
        || {
            vec![
                KernelInst::LdGlobalF32 {
                    dst_f: f(0),
                    addr_rd: rd(0),
                },
                KernelInst::RsqrtApproxFtzF32 {
                    dst_f: f(1),
                    src_f: f(0),
                },
                KernelInst::StGlobalF32 {
                    addr_rd: rd(0),
                    val_f: f(1),
                },
            ]
        },
        &["    rsqrt.approx.ftz.f32 %f1, %f0;\n"],
    );
}

#[test]
fn global_u32_load_and_store_assemble_without_stack_or_spills() {
    check(
        "word",
        || {
            vec![
                KernelInst::LdGlobalU32 {
                    dst_r: r(0),
                    addr_rd: rd(0),
                },
                KernelInst::StGlobalU32 {
                    addr_rd: rd(2),
                    val_r: r(0),
                },
            ]
        },
        &[
            "    ld.global.u32 %r0, [%rd0];\n",
            "    st.global.u32 [%rd2], %r0;\n",
        ],
    );
}

#[test]
fn peer_table_u64_load_assembles_without_stack_or_spills() {
    check(
        "peer",
        || {
            vec![
                KernelInst::LdGlobalU64 {
                    dst_rd: rd(3),
                    addr_rd: rd(1),
                },
                KernelInst::LdGlobalU32 {
                    dst_r: r(0),
                    addr_rd: rd(0),
                },
                KernelInst::StGlobalU32 {
                    addr_rd: rd(3),
                    val_r: r(0),
                },
            ]
        },
        &[
            "    ld.param.u64 %rd1, [peers];\n",
            "    ld.global.u64 %rd3, [%rd1];\n",
            "    st.global.u32 [%rd3], %r0;\n",
        ],
    );
}

#[test]
fn system_scope_mailbox_accesses_assemble_without_stack_or_spills() {
    check(
        "mailbox",
        || {
            vec![
                KernelInst::LdGlobalU32 {
                    dst_r: r(0),
                    addr_rd: rd(0),
                },
                KernelInst::StReleaseSysGlobalU32 {
                    addr_rd: rd(2),
                    val_r: r(0),
                },
                KernelInst::LdAcquireSysGlobalU32 {
                    dst_r: r(1),
                    addr_rd: rd(2),
                },
                KernelInst::StGlobalU32 {
                    addr_rd: rd(0),
                    val_r: r(1),
                },
            ]
        },
        &[
            "    st.release.sys.global.u32 [%rd2], %r0;\n",
            "    ld.acquire.sys.global.u32 %r1, [%rd2];\n",
        ],
    );
}
