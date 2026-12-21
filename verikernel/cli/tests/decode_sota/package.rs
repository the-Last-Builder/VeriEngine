//! Exercise canonical frames, advisory hints, assembly and candidate bytes.
pub use super::manifest::Output;
use std::fs;
use verikernel::{Submission, TargetArch};
use verikernel_check::{CheckedKernel, Verdict, verify};
use verikernel_cli::{
    DTypeJson, DimExprJson, KernelArgJson, LaunchActionJson, ModuleKindJson, OpCandidateJson,
    PackagedArtifact, package_checked_kernel, sha256_hex,
};

pub const TARGETS: [TargetArch; 2] = [TargetArch::Sm90a, TargetArch::Sm120a];

pub fn checked(sub: &Submission) -> CheckedKernel<'_> {
    let (s, p, l) = sub.frames();
    let hints = sub.hints();
    assert!(!hints.scoped.is_empty() || !hints.observations.is_empty());
    let pass = |advice| match verify(s, p, l, advice).verdict {
        Verdict::Pass(k) => k,
        Verdict::Fail(v) => panic!("contract violation {v:?}"),
        Verdict::Inconclusive(v) => panic!("inconclusive {v:?}"),
        Verdict::Invalid(v) => panic!("invalid frames {v:?}"),
    };
    let bytes = sub.hints_bytes().expect("encode advice");
    let decoded = verikernel_format::read_hints(&bytes).expect("decode advice");
    let tracks = decoded.track_slices();
    let round_trip = decoded.as_hints(&tracks);
    let result = pass(Some(&hints));
    assert_eq!(result.emit(), pass(Some(&round_trip)).emit());
    assert_eq!(result.emit(), sub.ptx_bytes().unwrap());
    assert_eq!(result.emit(), pass(None).emit());
    result
}

pub fn rejected(control: &Submission, sub: &Submission) {
    // Keep the same operator and launch. Require a legal lowering and
    // check that even the positive schedule's hints cannot certify the twin.
    let (s, p, l) = sub.frames();
    let (reference, program, launch) = control.frames();
    assert_eq!(s, reference);
    assert_eq!(l, launch);
    assert_ne!(p, program);
    let bytes = sub.ptx_bytes().unwrap();
    assert!(!bytes.is_empty());
    assert_ne!(bytes, checked(control).emit());
    for advice in [None, Some(&sub.hints()), Some(&control.hints())] {
        match verify(s, p, l, advice).verdict {
            Verdict::Fail(_) | Verdict::Inconclusive(_) => {}
            Verdict::Pass(_) => panic!("incorrect schedule received a certificate"),
            Verdict::Invalid(e) => panic!("negative twin must have valid frames {e:?}"),
        }
    }
}

pub fn assemble(sub: &Submission, entry: &str, target: TargetArch) -> OpCandidateJson {
    let kernel = checked(sub);
    let out = Output::single(target, entry, sub);
    let artifact =
        package_checked_kernel(&kernel, &out.spec(entry), None).expect("certified cubin");
    assert_eq!(artifact.graph_calls, None);
    validate(artifact, entry, target)
}

pub fn dump(artifact: &PackagedArtifact, mode: &str) -> String {
    let out = std::process::Command::new("cuobjdump")
        .arg(mode)
        .arg(&artifact.cubin_path)
        .output()
        .expect("cuobjdump in the verification image");
    assert!(
        out.status.success(),
        "cuobjdump {mode} failed for {} on {}\n{}",
        artifact.entry,
        artifact.target_sm,
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).expect("cuobjdump output")
}

pub fn validate(artifact: PackagedArtifact, entry: &str, target: TargetArch) -> OpCandidateJson {
    let sm = match target {
        TargetArch::Sm90a => "sm_90a",
        TargetArch::Sm120a => "sm_120a",
        _ => panic!("unexpected target"),
    };
    assert_eq!(artifact.target_sm, sm);
    assert_eq!(artifact.entry, entry);
    assert!(
        artifact
            .ptxas
            .stderr
            .contains("0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads")
    );
    assert!(
        !artifact.ptxas.stderr.contains("C7520"),
        "{}",
        artifact.ptxas.stderr
    );
    let cubin = fs::read(&artifact.cubin_path).unwrap();
    assert_eq!(cubin.len(), artifact.cubin_bytes);
    assert!(cubin.starts_with(b"\x7fELF"));
    assert_eq!(sha256_hex(&cubin), artifact.sha256);
    let candidate: OpCandidateJson =
        serde_json::from_slice(&fs::read(&artifact.candidate_path).unwrap()).unwrap();
    assert_eq!(candidate, artifact.candidate);
    assert_eq!(candidate.provenance.target_sm, sm);
    assert_eq!(candidate.modules.len(), 1);
    let module = &candidate.modules[0];
    assert_eq!(module.target_sm, sm);
    assert_eq!(module.kind, ModuleKindJson::Cubin);
    assert_eq!(module.sha256, artifact.sha256);
    assert_eq!(module.source, artifact.sha256);
    assert_eq!(candidate.launches.len(), 1);
    let launch = &candidate.launches[0];
    assert_eq!(launch.when, None);
    let LaunchActionJson::Kernel {
        module,
        entry: symbol,
        ..
    } = &launch.action;
    assert_eq!(*module, 0);
    assert_eq!(symbol, entry);
    let regs = artifact.ptxas.registers.expect("ptxas register count");
    assert!(regs > 0);
    let usage = dump(&artifact, "--dump-resource-usage");
    let dir = artifact.cubin_path.parent().unwrap();
    fs::write(dir.join("ptxas.log"), &artifact.ptxas.stderr).unwrap();
    fs::write(dir.join("resources.log"), &usage).unwrap();
    assert!(usage.contains(&format!("Function {entry}:")), "{usage}");
    for field in ["STACK:0", "LOCAL:0", &format!("REG:{regs}")] {
        assert!(
            usage.split_whitespace().any(|s| s == field),
            "missing {field} for {entry} on {sm}\n{usage}"
        );
    }
    eprintln!("{entry} {sm} · {regs} registers · 0 B stack · 0 B spill stores · 0 B spill loads");
    candidate
}

// Read the dynamic row count from the serialized argument list. The grid
// expression must name that same argument, even when buffer counts differ.
fn rows(args: &[KernelArgJson]) -> DimExprJson {
    let mut scalars = args.iter().enumerate().filter_map(|(i, arg)| match arg {
        KernelArgJson::Dim { expr, dtype } => {
            assert_eq!(*dtype, DTypeJson::U32);
            assert_eq!(*expr, DimExprJson::Param(i as u32));
            Some(expr.clone())
        }
        _ => None,
    });
    let rows = scalars.next().expect("row count argument");
    assert!(scalars.next().is_none());
    rows
}

pub fn row_tiles(candidate: &OpCandidateJson, cols: u32, planes: u64, max_rows: u64) {
    use DimExprJson::{CeilDiv, Const};
    let LaunchActionJson::Kernel {
        block, grid, args, ..
    } = &candidate.launches[0].action;
    let [Const(x), y, Const(z)] = grid else {
        panic!("expected a symbolic grid of row tiles");
    };
    let height = if max_rows <= 32 { 1 } else { 4 };
    assert_eq!(*block, [32, height, 1]);
    assert_eq!(*x * u64::from(block[0]), u64::from(cols));
    assert_eq!(*z, planes);
    let height = u64::from(height);
    let m_arg = rows(args);
    if height == 1 {
        assert_eq!(*y, m_arg);
    } else {
        assert_eq!(*y, CeilDiv(Box::new(m_arg), height));
    }
    for m in 1..=max_rows {
        let y = m.div_ceil(height);
        let active = (0..y * height).filter(|&i| i < m).count();
        assert_eq!(active as u64, m);
        assert!((y - 1) * height < m);
    }
}

pub fn query_tiles(candidate: &OpCandidateJson, planes: u64) {
    let LaunchActionJson::Kernel {
        block, grid, args, ..
    } = &candidate.launches[0].action;
    assert_eq!(*block, [128, 1, 1]);
    assert_eq!(
        *grid,
        [
            rows(args),
            DimExprJson::Const(4),
            DimExprJson::Const(planes)
        ]
    );
}
