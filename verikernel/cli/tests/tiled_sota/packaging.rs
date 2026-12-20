//! End-to-end `verikernel-cli` certified packager tests taking real verified
//! `&CheckedKernel` outputs from SOTA WGMMA GEMM (`sm_90a`), warp MMA GEMM
//! (`sm_120a`), and Online-Softmax Causal GQA (`sm_90a` & `sm_120a`) through
//! real `ptxas` zero-spill `.cubin` assembly and schema-exact `OpCandidateJson`
//! emission.

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use verikernel::TargetArch;
use verikernel_check::CheckedKernel;
use verikernel_cli::{
    KernelArgJson, LaunchActionJson, ModuleKindJson, OpCandidateJson, PackageSpec,
    package_checked_kernel, sha256_hex,
};
use verimath_check::verigraph::GraphCertificate;

use super::gemm_mma::{MmaGemmCfg, build_mma_gemm};
use super::gemm_wgmma::{WgmmaGemmCfg, build_wgmma_gemm};
use super::online_gqa::{MdOnlineGqaCfg, build_flat1d_online_gqa, build_md_online_gqa};
use super::verify_pass_timed;

static PKG_SEQ: AtomicU64 = AtomicU64::new(0);

fn fresh_pkg_dir(tag: &str) -> PathBuf {
    let seq = PKG_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "verikernel-sota-pkg-{tag}-{}-{seq}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp package dir");
    dir
}

pub(super) fn assert_packaged_sota(
    checked: &CheckedKernel<'_>,
    op_name: &str,
    cand_name: &str,
    expected_sm: &str,
    expected_entry: &str,
    expected_tma_args: usize,
    expected_block: [u32; 3],
) {
    let out_dir = fresh_pkg_dir(cand_name);
    let spec = PackageSpec::new(
        op_name,
        cand_name,
        &out_dir,
        format!("verikernel package --op {op_name}"),
    );
    let cert = GraphCertificate {
        call_count: 1,
        slot_count: 4,
        verified_outputs: vec![1],
        verified_states: vec![],
        output_envelopes: vec![],
    };
    let artifact = package_checked_kernel(checked, &spec, Some(&cert))
        .unwrap_or_else(|err| panic!("{cand_name}: package_checked_kernel failed: {err:?}"));

    assert!(
        artifact
            .ptxas
            .stderr
            .contains("0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads")
    );
    assert_eq!(artifact.target_sm, expected_sm);
    assert_eq!(artifact.entry, expected_entry);
    assert_eq!(artifact.sha256.len(), 64);
    assert!(
        artifact
            .sha256
            .chars()
            .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
    );
    assert!(artifact.cubin_bytes > 64);

    let cubin = fs::read(&artifact.cubin_path).expect("read cubin");
    assert_eq!(&cubin[..4], b"\x7fELF");
    assert_eq!(sha256_hex(&cubin), artifact.sha256);

    let raw_json = fs::read_to_string(&artifact.candidate_path).expect("read candidate.json");
    let decoded: OpCandidateJson = serde_json::from_str(&raw_json).expect("decode OpCandidateJson");
    assert_eq!(decoded, artifact.candidate);
    assert_eq!(decoded.op, op_name);
    assert_eq!(decoded.provenance.target_sm, expected_sm);
    assert_eq!(decoded.modules.len(), 1);
    assert_eq!(decoded.modules[0].kind, ModuleKindJson::Cubin);
    assert_eq!(decoded.modules[0].sha256, artifact.sha256);
    assert_eq!(decoded.launches.len(), 1);

    let LaunchActionJson::Kernel {
        entry, block, args, ..
    } = &decoded.launches[0].action;
    assert_eq!(entry, expected_entry);
    assert_eq!(*block, expected_block);
    let tma_count = args
        .iter()
        .filter(|a| matches!(a, KernelArgJson::TensorMap(_)))
        .count();
    assert_eq!(tma_count, expected_tma_args);

    eprintln!(
        "[tiled_sota] PACKAGED {cand_name} ({expected_sm}): {} B cubin, regs={:?}, sha256={}..",
        artifact.cubin_bytes,
        artifact.ptxas.registers,
        &artifact.sha256[..12]
    );
    let _ = fs::remove_dir_all(&out_dir);
}

#[test]
fn package_verified_sm90a_wgmma_gemm_zero_spill_cubin() {
    let cfg = WgmmaGemmCfg::hopper_baseline();
    let (s, p, l) = build_wgmma_gemm(cfg);
    let (checked, _) = verify_pass_timed("pkg_sm90a_wgmma_gemm", &s, &p, &l);
    assert_packaged_sota(
        &checked,
        "bf16_gemm",
        "cand_wgmma_sm90a",
        "sm_90a",
        cfg.entry,
        2,
        [128, 1, 1],
    );
}

#[test]
fn package_verified_sm120a_mma_gemm_zero_spill_cubin() {
    let cfg = MmaGemmCfg::blackwell_baseline();
    let (s, p, l) = build_mma_gemm(cfg);
    let (checked, _) = verify_pass_timed("pkg_sm120a_mma_gemm", &s, &p, &l);
    assert_packaged_sota(
        &checked,
        "bf16_gemm",
        "cand_mma_sm120a",
        "sm_120a",
        cfg.entry,
        2,
        [32, 1, 1],
    );
}

#[test]
fn package_verified_online_causal_gqa_zero_spill_cubin_both_targets() {
    let md_cfg = MdOnlineGqaCfg::sm120a_causal_gqa();
    let (s, p, l) = build_md_online_gqa(md_cfg);
    let (checked_md, _) = verify_pass_timed("pkg_sm120a_md_online_gqa", &s, &p, &l);
    assert_packaged_sota(
        &checked_md,
        "causal_gqa_md",
        "cand_md_gqa_sm120a",
        "sm_120a",
        md_cfg.entry,
        0,
        [128, 1, 1],
    );

    for (target, expected_sm, cand_name) in [
        (TargetArch::Sm90a, "sm_90a", "cand_flat_gqa_sm90a"),
        (TargetArch::Sm120a, "sm_120a", "cand_flat_gqa_sm120a"),
    ] {
        let sub = build_flat1d_online_gqa(target, 32);
        let (s, p, l) = sub.frames();
        let (checked, _) = verify_pass_timed(cand_name, s, p, l);
        assert_packaged_sota(
            &checked,
            "causal_gqa_flat",
            cand_name,
            expected_sm,
            "flat1d_online_causal_gqa",
            0,
            [128, 1, 1],
        );
    }
}
