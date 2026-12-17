#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

use std::io::Write;
use std::process::{Command, Stdio};
use verikernel_certified::{CoreLaunch, CoreOpSpec, KernelProgram, check_and_emit_certified_ptx};
use verikernel_sim::spec::{LaunchBinding, OpSpec};
use verikernel_synth::{ptx_bridge::lift_ptx_to_core_program, synth::synthesize_witness};

pub struct Corpus {
    pub spec: OpSpec,
    pub launch: LaunchBinding,
    pub ptx: &'static str,
}

// Read the owner's files independently of the DSL builder being certified.
macro_rules! corpus {
    ($dir:literal) => {{
        const SPEC: &str = include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../corpus/",
            $dir,
            "/spec.json"
        ));
        const LAUNCH: &str = include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../corpus/",
            $dir,
            "/launch.json"
        ));
        const PTX: &str = include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../corpus/",
            $dir,
            "/kernel.ptx"
        ));
        $crate::sota_dsl::acceptance::Corpus {
            spec: verikernel_sim::spec::OpSpec::from_json_str(SPEC).expect("owner specification"),
            launch: verikernel_sim::spec::LaunchBinding::from_json_str(LAUNCH)
                .expect("owner launch"),
            ptx: PTX,
        }
    }};
}
pub(crate) use corpus;

pub fn certify(spec: CoreOpSpec, launch: CoreLaunch, program: KernelProgram) -> Vec<u8> {
    let witness = synthesize_witness(&spec, &launch, &program).expect("infer witness");
    let (checked, bytes) =
        check_and_emit_certified_ptx(spec, launch, program, witness).expect("certify and emit PTX");
    let emitted = std::str::from_utf8(&bytes).expect("canonical PTX text");
    let recovered =
        lift_ptx_to_core_program(emitted, checked.launch()).expect("re-lift certified PTX");
    assert_eq!(
        &recovered,
        checked.program(),
        "emission changed the program"
    );
    bytes
}

pub fn assemble_without_spills(arch: &str, bytes: &[u8]) {
    let mut child = Command::new("ptxas")
        .arg(format!("-arch={arch}"))
        .args(["-v", "-o", "/dev/null", "-"])
        .stdin(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("ptxas is required for certified PTX");
    let write = child.stdin.take().expect("ptxas pipe").write_all(bytes);
    let output = child.wait_with_output().expect("wait for ptxas");
    let log = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "ptxas {arch}: {log}");
    write.expect("send all certified bytes to ptxas");
    let frames: Vec<_> = log
        .lines()
        .filter(|line| line.contains("bytes stack frame"))
        .map(str::trim)
        .collect();
    assert_eq!(
        frames,
        ["0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads"],
        "ptxas {arch}: {log}"
    );
}
