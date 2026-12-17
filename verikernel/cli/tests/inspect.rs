#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

mod copy;

use copy::{COPY_MANIFEST, COPY_SOURCE};
use std::fs;
use std::process::Command;
use verikernel_cli::inspect;
use verikernel_ptx_semantics::{KernelInst, KernelStmt, Reg64, RegF32};
use verikernel_spec_model::{CoreParamKind, DimExpr, TargetArch};

const MATH: &str =
    "fn copy(x: &Matrix) -> Matrix { Matrix::from_fn([x.rows(), x.cols()], |i, j| x[(i, j)]) }";
const SPEC: &str = r#"{
    "dims":[], "scalars":[], "constraints":[],
    "buffers":[
        {"name":"x","dtype":"f32","access":"in","shape":[{"kind":"const","value":1},{"kind":"const","value":1}]},
        {"name":"y","dtype":"f32","access":"out","shape":[{"kind":"const","value":1},{"kind":"const","value":1}]}
    ],
    "outputs":[{"target":"y","function":"copy"}],
    "numerics":{"mode":"exact_algebraic","min_acc_dtype":"f32","require_finite":true,
                "default_tolerance":{"kind":"bounded","abs_tol":0,"rel_tol":0,"scale":"exact"}}
}"#;
const LAUNCH: &str = r#"{
    "entry":"copy", "target_sm":"sm_90a", "block":[1,1,1], "grid":[1,1,1],
    "params":[{"name":"src","buffer":"x"},{"name":"dst","buffer":"y"}]
}"#;
const PTX: &str = ".version 8.7
.target sm_90a
.address_size 64
.visible .entry copy(.param .u64 src, .param .u64 dst)
{
    .reg .b64 %rd<2>;
    .reg .f32 %f<1>;
    ld.param.u64 %rd0, [src];
    ld.param.u64 %rd1, [dst];
    ld.global.f32 %f0, [%rd0];
    st.global.f32 [%rd1], %f0;
    ret;
}
";

#[test]
fn inspect_binds_both_targets_and_preserves_instructions() -> Result<(), String> {
    check_copy_inputs(MATH, SPEC)
}

#[test]
fn inspect_singleton_f32_copy_on_both_targets() -> Result<(), String> {
    check_copy_inputs(COPY_SOURCE, COPY_MANIFEST)
}

fn check_copy_inputs(math: &str, spec: &str) -> Result<(), String> {
    for (name, arch) in [
        ("sm_90a", TargetArch::Sm90a),
        ("sm_120a", TargetArch::Sm120a),
    ] {
        let inputs = inspect(
            &PTX.replace("sm_90a", name),
            math,
            spec,
            &LAUNCH.replace("sm_90a", name),
        )?;
        assert_eq!(inputs.frozen().buffer_names(), ["x", "y"]);
        let launch = inputs.launch();
        assert_eq!(launch.entry_name, b"copy");
        assert_eq!(launch.target_arch, arch);
        assert_eq!(launch.block, [1; 3]);
        assert_eq!(launch.grid, [DimExpr::Const { val: 1 }; 3]);
        assert_eq!(launch.params[0].kind, CoreParamKind::Ptr { buf_id: 0 });
        assert_eq!(launch.params[1].kind, CoreParamKind::Ptr { buf_id: 1 });
        let program = inputs.program();
        assert_eq!((program.reg_rd_count, program.reg_f_count), (2, 1));
        let src = Reg64 { id: 0 };
        let dst = Reg64 { id: 1 };
        let data = RegF32 { id: 0 };
        assert_eq!(
            program.body,
            [
                KernelStmt::Inst {
                    site_id: 0,
                    inst: KernelInst::LoadParamU64 {
                        dst_rd: src,
                        param_id: 0
                    }
                },
                KernelStmt::Inst {
                    site_id: 1,
                    inst: KernelInst::LoadParamU64 {
                        dst_rd: dst,
                        param_id: 1
                    }
                },
                KernelStmt::Inst {
                    site_id: 2,
                    inst: KernelInst::LdGlobalF32 {
                        dst_f: data,
                        addr_rd: src
                    }
                },
                KernelStmt::Inst {
                    site_id: 3,
                    inst: KernelInst::StGlobalF32 {
                        addr_rd: dst,
                        val_f: data
                    }
                },
            ]
        );
    }
    Ok(())
}

#[test]
fn inspect_does_not_infer_buffer_ids_or_repair_the_program() -> Result<(), String> {
    let launch = LAUNCH
        .replace("\"x\"", "\"y\"")
        .replace("\"dst\",\"buffer\":\"y\"", "\"dst\",\"buffer\":\"x\"");
    let ptx = PTX
        .replace("    .reg .b64 %rd<2>;", "    .reg .pred %p<3>;\n    .reg .b16 %h<4>;\n    .reg .b32 %r<5>;\n    .reg .b64 %rd<8>;")
        .replace("%f<1>", "%f<3>")
        .replace("[%rd1]", "[%rd0]");
    let inputs = inspect(&ptx, MATH, SPEC, &launch)?;
    assert_eq!(
        inputs.launch().params[0].kind,
        CoreParamKind::Ptr { buf_id: 1 }
    );
    let program = inputs.program();
    assert_eq!(
        (
            program.reg_p_count,
            program.reg_h_count,
            program.reg_r_count
        ),
        (3, 4, 5)
    );
    assert_eq!((program.reg_rd_count, program.reg_f_count), (8, 3));
    assert!(matches!(
        program.body[3],
        KernelStmt::Inst {
            inst: KernelInst::StGlobalF32 {
                addr_rd: Reg64 { id: 0 },
                ..
            },
            ..
        }
    ));
    Ok(())
}

fn rejected(ptx: &str, launch: &str, reason: &str) {
    let error = inspect(ptx, MATH, SPEC, launch)
        .err()
        .expect("expected an input error");
    assert!(error.contains(reason), "{error}: expected {reason}");
}

#[test]
fn inspect_requires_an_unambiguous_launch_and_matching_ptx_signature() {
    for (old, new) in [
        ("\"entry\"", "\"entry\":\"copy\",\"entry\""),
        ("\"grid\"", "\"unused\":[0],\"grid\""),
        ("\"src\"", "\"dst\""),
        ("\"x\"", "\"y\""),
        ("\"x\"", "\"missing\""),
        ("\"src\"", "\"src);\\nret;\""),
        ("\"dst\"", "\"dst\",\"kind\":\"ptr\""),
        (r#"{"name":"src","buffer":"x"}"#, r#"["src","x"]"#),
        (r#",{"name":"dst","buffer":"y"}"#, ""),
        ("[1,1,1]", "[1,0,1]"),
    ] {
        rejected(PTX, &LAUNCH.replace(old, new), "malformed launch");
    }
    for (old, new) in [("copy", "other"), ("sm_90a", "sm_120a"), ("src", "in_ptr")] {
        rejected(PTX, &LAUNCH.replace(old, new), "launch mismatch");
    }
    rejected(
        PTX,
        &LAUNCH.replace("sm_90a", "sm_100a"),
        "unsupported launch",
    );
    rejected(
        PTX,
        &LAUNCH.replace("[1,1,1]", "[2,1,1]"),
        "unsupported launch",
    );
    assert!(inspect(PTX, "fn invalid(", SPEC, LAUNCH).is_err());
    assert!(inspect(PTX, MATH, r#"{"op":"copy"}"#, LAUNCH).is_err());
}

#[test]
fn inspect_never_discards_ambiguous_or_unsupported_ptx() {
    for (old, new) in [
        ("%rd<2>", "%rd<1>"),
        ("%rd<2>", "%rd<4294967296>"),
        ("%rd<2>", "%rd<064>"),
        ("sm_90a", "sm_90a, unknown_qualifier"),
        ("ret;", ";\n    ret;"),
        ("ret;", ".loc 1 1 0 xor.b32 %r0, %r0, %r0;\n    ret;"),
        ("ret;", "mov.f32 %f0, -1.0;\n    ret;"),
        ("%f<1>", "%f<0>"),
        ("%f0", "%f00"),
        ("[src]", "[other]"),
        ("[%rd0]", "[%rd0+4]"),
        ("ret;", "ret;\n    ret;"),
        ("ret;", ""),
        (";\n    ret;", ";    ret;"),
        (".param .u64 dst", ".param .u64 src"),
        (".reg .f32", ".reg .b64 %rd<2>;\n    .reg .f32"),
        ("ld.global", "@%p0 ld.global"),
        ("st.global", "bra L;\n    st.global"),
        ("\n}", "\n}\n// extra"),
    ] {
        assert!(
            inspect(&PTX.replace(old, new), MATH, SPEC, LAUNCH).is_err(),
            "{new}"
        );
    }
    rejected(&PTX.repeat(2), LAUNCH, "PTX");
    rejected(
        &PTX.replace("ld.global.f32", "ld.global.b16"),
        LAUNCH,
        "unsupported PTX",
    );
}

#[test]
fn inspect_cli_reads_files_without_a_verdict_or_artifacts() -> std::io::Result<()> {
    check_cli_output(MATH, SPEC, "sm_90a")?;
    for name in ["sm_90a", "sm_120a"] {
        check_cli_output(COPY_SOURCE, COPY_MANIFEST, name)?;
    }
    Ok(())
}

fn check_cli_output(math: &str, spec: &str, arch: &str) -> std::io::Result<()> {
    let dir = std::env::temp_dir().join(format!("inspect-{}", std::process::id()));
    fs::create_dir(&dir)?;
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_verikernel"));
    cmd.current_dir(&dir).arg("inspect");
    for (name, text) in [
        ("ptx", PTX.replace("sm_90a", arch).as_str()),
        ("math", math),
        ("spec", spec),
        ("launch", LAUNCH.replace("sm_90a", arch).as_str()),
    ] {
        fs::write(dir.join(name), text)?;
        cmd.arg(format!("--{name}")).arg(name);
    }
    let output = cmd.output()?;
    let count = fs::read_dir(&dir)?.count();
    fs::remove_dir_all(&dir)?;
    assert!(
        output.status.success(),
        "{:?}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(count, 4);
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.starts_with("INSPECT ONLY · not verified"));
    assert!(stdout.contains("LdGlobalF32"));
    assert!(!stdout.contains("PASS"));
    assert!(!stdout.contains("FAIL"));
    Ok(())
}

#[test]
fn inspect_cli_rejects_removed_commands_and_flags() -> std::io::Result<()> {
    for arg in [
        "verify",
        "compile",
        "--ir",
        "--lifted",
        "--proof",
        "--out-proof",
        "--out-ptx",
        "--out-cubin",
        "--out-attestation",
        "--out-candidate",
    ] {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_verikernel"));
        if arg.starts_with('-') {
            cmd.arg("inspect");
        }
        let output = cmd.arg(arg).output()?;
        assert_eq!(output.status.code(), Some(2));
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains(arg)
                && (stderr.contains("unexpected argument")
                    || stderr.contains("unrecognized subcommand")),
            "{stderr}"
        );
    }
    Ok(())
}
