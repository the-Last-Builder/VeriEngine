#!/usr/bin/env bash
# Build a downstream crate, not a workspace example or a verifier invocation.
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cd "$tmp"
mkdir src
cat >Cargo.toml <<TOML
[package]
name = "ptx-consumer"
version = "0.1.0"
edition = "2024"

[workspace]

[dependencies]
verimath-model = { path = "$root/verimath/model" }
verimath-check = { path = "$root/verimath/check" }
verikernel-model = { path = "$root/verikernel/model" }
verikernel-format = { path = "$root/verikernel/format" }
verikernel-check = { path = "$root/verikernel/check" }
TOML
cat >src/main.rs <<'RS'
#![forbid(unsafe_code)]
use verikernel_check::bind_ptx;
use verikernel_format::encode_ptx;
use verikernel_model::launch::{CoreLaunch, CoreParamDecl, CoreParamKind, DimExpr, TargetArch};
use verikernel_model::{KernelInst, KernelProgram, KernelStmt, Reg64, RegF32};
use verimath_check::numerics::rounding::{inverse_log_rounds_to, inverse_sqrt_rounds_to};
use verimath_model::{CoreDy, CoreValueRange};

fn main() {
    let at = |m| {
        let x = CoreDy { m, e: 0 };
        CoreValueRange { lo: x, hi: x }
    };
    assert!(inverse_sqrt_rounds_to(at(128), 0x3db504f3));
    assert!(!inverse_sqrt_rounds_to(at(128), 0x3db504f2));
    assert!(inverse_log_rounds_to(at(2), 0x3fb8aa3b, 9));
    assert!(!inverse_log_rounds_to(at(2), 0x3fb8aa3b, 3));
    let ptr = |id, name: &[u8]| CoreParamDecl {
        param_id: id,
        name: name.to_vec(),
        kind: CoreParamKind::Ptr { buf_id: id },
    };
    let launch = CoreLaunch {
        entry_name: b"copy".to_vec(),
        target_arch: TargetArch::Sm90a,
        block: [1; 3],
        grid: [DimExpr::Const { val: 1 }; 3],
        static_smem_bytes: 0,
        dynamic_smem_bytes: 0,
        max_smem_limit: 0,
        maxnreg: None,
        params: vec![ptr(0, b"src"), ptr(1, b"dst")],
        tensor_maps: vec![],
        shared_regions: vec![],
    };
    let stmt = |site_id, inst| KernelStmt::Inst { site_id, inst };
    let src = Reg64 { id: 0 };
    let dst = Reg64 { id: 1 };
    let word = RegF32 { id: 0 };
    let program = KernelProgram {
        reg_p_count: 0,
        reg_h_count: 0,
        reg_r_count: 0,
        reg_rd_count: 2,
        reg_f_count: 1,
        body: vec![
            stmt(0, KernelInst::LoadParamU64 { dst_rd: src, param_id: 0 }),
            stmt(1, KernelInst::LoadParamU64 { dst_rd: dst, param_id: 1 }),
            stmt(2, KernelInst::LdGlobalF32 { dst_f: word, addr_rd: src }),
            stmt(3, KernelInst::StGlobalF32 { addr_rd: dst, val_f: word }),
        ],
    };
    let mut bytes = encode_ptx(&launch, &program).unwrap();
    assert_eq!(bytes, concat!(
        ".version 8.7\n.target sm_90a\n.address_size 64\n",
        ".visible .entry copy(.param .u64 src, .param .u64 dst)\n{\n",
        "    .reg .b64 %rd<2>;\n    .reg .f32 %f<1>;\n",
        "    ld.param.u64 %rd0, [src];\n    ld.param.u64 %rd1, [dst];\n",
        "    ld.global.f32 %f0, [%rd0];\n    st.global.f32 [%rd1], %f0;\n",
        "    ret;\n}\n",
    ).as_bytes());
    assert!(bind_ptx(&launch, &program, &bytes).unwrap().is_some());
    bytes.push(b'\n');
    assert!(bind_ptx(&launch, &program, &bytes).unwrap().is_none());
    println!("Ordinary Rust consumer OK: canonical copy PTX matched, extra byte rejected");
}
RS

# Cargo must add the external root and prune unrelated workspace packages.
# Seed resolution with the reviewed graph, then build from the private lock.
cp "$root/Cargo.lock" .
cargo metadata --offline --format-version=1 >/dev/null
cargo run --offline --locked --target-dir "$tmp/target"
