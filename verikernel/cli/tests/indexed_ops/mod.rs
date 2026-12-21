//! End-to-end certificates for guarded and indirect global memory kernels.
mod gated_elementwise;
mod pair_rotate_scatter;
mod row_normalize;
mod table_gather;

use std::fs;
use std::sync::atomic::{AtomicU64, Ordering};

use verikernel::{
    CmpOp, Def, DimExpr, Kernel, LaunchConfig, Reg32, Reg64, Result, SpecialReg, Submission,
    TargetArch, build,
};
use verikernel_check::scalar::{PrepareError, symbolic_domain::SymbolicDomainError};
use verikernel_check::{CheckedKernel, Pending, Verdict, verify};
use verikernel_cli::{
    DTypeJson, DimExprJson, KernelArgJson, LaunchActionJson, ModuleKindJson, OpCandidateJson,
    PackageSpec, ResourceSliceJson, package_checked_kernel, sha256_hex, target_arch_str,
};
use verimath::{
    Contract, CoreDy, CoreValueRange, Dim, Int, Real, Storage, Tensor, TolerancePolicy,
    ToleranceScale, Value, function,
};

const TARGETS: [TargetArch; 2] = [TargetArch::Sm90a, TargetArch::Sm120a];
const ROWS: Dim = Dim::bounded(0, 1, 32768);
const ONE: DimExpr = DimExpr::Const { val: 1 };
const ROW_COUNT: DimExpr = DimExpr::Dim { dim_id: 0 };
const UNIT: CoreValueRange = range(-1, 1);

const fn range(lo: i128, hi: i128) -> CoreValueRange {
    CoreValueRange {
        lo: CoreDy { m: lo, e: 0 },
        hi: CoreDy { m: hi, e: 0 },
    }
}

const fn contract(abs: CoreDy, rel: CoreDy) -> Contract {
    Contract::algebraic(TolerancePolicy::Bounded {
        abs_tol: abs,
        rel_tol: rel,
        scale: ToleranceScale::Exact,
    })
}

const ZERO: CoreDy = CoreDy { m: 0, e: 0 };

fn address<'k>(
    k: &mut Kernel<'k>,
    base: Def<'k, Reg64>,
    index: Def<'k, Reg32>,
    bytes: u32,
) -> Result<Def<'k, Reg64>> {
    let offset = k.rd()?;
    let offset = k.mul_wide_u32(offset, index, bytes)?;
    k.add_u64(offset.reg(), base, offset)
}

#[track_caller]
fn certified(sub: &Submission) -> CheckedKernel<'_> {
    let (s, p, l) = sub.frames();
    let checked = match verify(s, p, l, None).verdict {
        Verdict::Pass(k) => k,
        Verdict::Fail(v) => panic!("positive kernel failed with {v:?}"),
        Verdict::Invalid(e) => panic!("invalid positive kernel {e:?}"),
        Verdict::Inconclusive(e) => panic!("inconclusive positive kernel {e:?}"),
    };
    assert_eq!(checked.frames(), (s, p, l));
    assert_eq!(checked.emit(), sub.ptx_bytes().unwrap());
    checked
}

fn check_launch(candidate: &OpCandidateJson, l: &[u8]) {
    let launch = verikernel_format::read_launch(l).unwrap();
    assert_eq!(candidate.launches.len(), 1);
    assert_eq!(candidate.launches[0].when, None);
    let LaunchActionJson::Kernel {
        module,
        entry,
        grid,
        block,
        args,
        ..
    } = &candidate.launches[0].action;
    assert_eq!(*module, 0);
    assert_eq!(entry.as_bytes(), launch.entry_name);
    assert_eq!(*block, launch.block);
    assert_eq!(args.len(), launch.params.len());
    let scalar = args.len() - 1;
    for (i, arg) in args[..scalar].iter().enumerate() {
        assert_eq!(
            *arg,
            KernelArgJson::Slice(ResourceSliceJson::param(i as u32))
        );
    }
    let count = DimExprJson::Param(scalar as u32);
    assert_eq!(
        args[scalar],
        KernelArgJson::Dim {
            expr: count.clone(),
            dtype: DTypeJson::U32
        }
    );
    let expected = launch.grid.map(|d| match d {
        DimExpr::Const { val } => DimExprJson::Const(val),
        DimExpr::Dim { dim_id: 0 } => count.clone(),
        DimExpr::CdivConst { dim_id: 0, divisor } => {
            DimExprJson::CeilDiv(Box::new(count.clone()), divisor)
        }
        _ => panic!("unexpected grid dimension {d:?}"),
    });
    assert_eq!(*grid, expected);
}

fn package(target: TargetArch, sub: Submission, expected: &[&str]) {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let checked = certified(&sub);
    let (_, _, l) = checked.frames();
    let launch = verikernel_format::read_launch(l).unwrap();
    let name = std::str::from_utf8(&launch.entry_name).unwrap();
    let sm = target_arch_str(target);
    let dir = std::env::temp_dir().join(format!(
        "indexed-{}-{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let text = std::str::from_utf8(checked.emit()).unwrap();
    let mut remaining = text;
    for row in expected {
        let Some((_, tail)) = remaining.split_once(row) else {
            panic!("missing or out-of-order {row} in {text}");
        };
        remaining = tail;
    }
    let spec = PackageSpec::new(
        name,
        format!("{name}_{sm}"),
        &dir,
        "cargo test --offline --locked -p verikernel-cli --test package --release indexed_ops::",
    );
    fs::create_dir(&dir).unwrap();
    let artifact = package_checked_kernel(&checked, &spec, None).unwrap();
    assert_eq!(artifact.target_sm, sm);
    assert_eq!(artifact.entry, name);
    let log = &artifact.ptxas.stderr;
    assert!(
        log.lines()
            .any(|s| s.trim() == "0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads"),
        "{log}"
    );
    let cubin = fs::read(&artifact.cubin_path).unwrap();
    assert!(cubin.starts_with(b"\x7fELF"));
    assert_eq!(cubin.len(), artifact.cubin_bytes);
    assert_eq!(sha256_hex(&cubin), artifact.sha256);
    assert_eq!(artifact.cubin_path, dir.join(&artifact.sha256));
    let candidate: OpCandidateJson =
        serde_json::from_slice(&fs::read(&artifact.candidate_path).unwrap()).unwrap();
    assert_eq!(candidate, artifact.candidate);
    assert_eq!(candidate.op, name);
    assert_eq!(candidate.provenance.target_sm, sm);
    assert_eq!(candidate.modules.len(), 1);
    assert_eq!(candidate.modules[0].target_sm, sm);
    assert_eq!(candidate.modules[0].kind, ModuleKindJson::Cubin);
    assert_eq!(candidate.modules[0].source, artifact.sha256);
    check_launch(&candidate, l);
    assert_eq!(candidate.modules[0].sha256, artifact.sha256);
    let registers = artifact.ptxas.registers.unwrap();
    eprintln!(
        "{name} {sm} {} B cubin, {registers} registers, 0 B stack and spills",
        cubin.len()
    );
    fs::remove_dir_all(dir).unwrap();
}

// Every counterexample must have a well-formed graph and an emittable program.
// Inconclusive is a refusal to certify, distinct from a proved violation.
#[track_caller]
fn rejected(s: &[u8], p: &[u8], l: &[u8]) {
    let spec = verikernel_format::read_spec(s).unwrap();
    verimath_check::verigraph::check_spec_well_formed(&spec).unwrap();
    let launch = verikernel_format::read_launch(l).unwrap();
    let program = verikernel_format::read_program(p).unwrap();
    verikernel_format::emit::lower_and_encode_ptx(&launch, &program).unwrap();
    match verify(s, p, l, None).verdict {
        Verdict::Fail(e) => eprintln!("negative twin failed with {e:?}"),
        Verdict::Inconclusive(e) => {
            assert_eq!(
                e,
                Pending::Preparation(PrepareError::SymbolicDomain(
                    SymbolicDomainError::Unsupported
                ))
            );
            eprintln!("negative twin refused with {e:?}");
        }
        Verdict::Pass(_) => panic!("negative twin was certified"),
        Verdict::Invalid(e) => panic!("invalid negative twin {e:?}"),
    }
}

#[track_caller]
fn reject_program(reference: &Submission, twin: Submission) {
    let checked = certified(reference);
    let (s, p, l) = checked.frames();
    let (other_s, other_p, other_l) = twin.frames();
    assert_eq!((s, l), (other_s, other_l));
    assert_ne!(p, other_p);
    assert_ne!(checked.emit(), twin.ptx_bytes().unwrap());
    rejected(other_s, other_p, other_l);
}

#[track_caller]
fn reject_contract(reference: &Submission, twin: Submission) {
    let checked = certified(reference);
    let (s, p, l) = checked.frames();
    let (other_s, other_p, other_l) = twin.frames();
    assert_eq!((p, l), (other_p, other_l));
    assert_ne!(s, other_s);
    assert_eq!(checked.emit(), twin.ptx_bytes().unwrap());
    rejected(other_s, other_p, other_l);
}
