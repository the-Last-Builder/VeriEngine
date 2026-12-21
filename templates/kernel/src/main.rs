//! Offline kernel authoring. Consumers need only the emitted artifact metadata.
#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]
#![deny(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::todo,
    clippy::unimplemented
)]

mod catalog;
mod pointwise;
mod positions;
mod rows;

use std::path::Path;
use verikernel::TargetArch;
use verikernel_cli::target_arch_str;
use verimath::{Contract, CoreDy, CoreValueRange, Real, Tensor, TolerancePolicy, ToleranceScale};

type Result<T> = std::result::Result<T, String>;

fn bounded(n: u64, limit: i128) -> Tensor<Real, 1> {
    Tensor::f32([n]).range(CoreValueRange {
        lo: CoreDy { m: -limit, e: 0 },
        hi: CoreDy { m: limit, e: 0 },
    })
}

fn contract(m: i128, e: i64) -> Contract {
    Contract::algebraic(TolerancePolicy::Bounded {
        abs_tol: CoreDy { m, e },
        rel_tol: CoreDy { m: 0, e: 0 },
        scale: ToleranceScale::Exact,
    })
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [task, arch, out] = args.as_slice() else {
        return Err("expected <residual|step|model> <target_sm> <directory>".into());
    };
    let target = [
        TargetArch::Sm90,
        TargetArch::Sm90a,
        TargetArch::Sm120,
        TargetArch::Sm120a,
    ]
    .into_iter()
    .find(|&a| target_arch_str(a) == arch)
    .ok_or_else(|| format!("unsupported target {arch}"))?;
    let dir = Path::new(out);
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    match task.as_str() {
        "residual" | "step" => rows::package(target, dir, task == "step"),
        "model" => catalog::package(target, dir),
        _ => Err(format!("unknown build task {task}")),
    }
}
