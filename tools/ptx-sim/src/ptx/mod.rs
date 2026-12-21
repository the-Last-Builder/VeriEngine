//! PTX syntax for concrete Hopper and Blackwell simulations.

pub mod ast;
pub(crate) mod normalize;
mod parser;

pub use ast::{
    DType, DataSpace, FloatRoundMode, MmaDescriptor, MmaKind, Operand, PredGuard, PtxDataDecl,
    PtxEntry, PtxFunc, PtxInst, PtxModule, PtxParam, PtxRegDecl, PtxScopeBlock, PtxSmemDecl,
    PtxStmt, PtxTarget, WgmmaDescriptor, WgmmaInputKind, WgmmaKind,
};
pub use parser::{ParseError, parse_ptx};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::{SimConfig, SimErrorKind, simulate_grid};

    #[test]
    fn parse_ptx_rejects_unsupported_statements_without_skipping_instructions() {
        for (body, message) in [
            (".loc 1 1 0 xor.b32 %r, %r, 1;", ".loc"),
            (".loc 1 1 0\nxor.b32 %r, %r, 1;", ".loc"),
            ("mov.f32 %f, -1.0;", "-1.0"),
            ("mov.f32 %f, 1.0;", "1.0"),
            ("mov.u32 %r, 09;", "09"),
            (";", "instruction mnemonic"),
            (",", "instruction mnemonic"),
        ] {
            let src = format!(
                ".version 8.7\n.target sm_120a\n.address_size 64\n.entry run() {{ {body} ret; }}"
            );
            let errors = parse_ptx(&src).expect_err(body);
            assert!(
                errors
                    .iter()
                    .any(|e| e.line == 4 && e.message.contains(message)),
                "{body}: {errors:?}"
            );
        }
    }

    #[test]
    fn parse_ptx_decodes_integer_radices_and_rejects_unmodeled_headers() {
        let src = ".version 8.7\n.target sm_120a\n.address_size 0100\n.entry run() .reqntid 0600,0b1,0x1 { ret; }";
        let module = parse_ptx(src).expect("octal, binary and hexadecimal");
        assert_eq!(module.address_size, Some(64));
        assert_eq!(module.entries[0].reqntid, Some([384, 1, 1]));
        for bad in [
            src.replace("0100", "064"),
            src.replace("8.7", "8.6"),
            src.replace("sm_120a", "sm_120a, unknown"),
            src.replace("sm_120a", "sm_100a"),
            src.replace(".entry", ".file 1 \"x\" .entry"),
            src.replace("run()", "run(.param .u64 .ptr .global buf)"),
            src.replace("{ ret; }", ".maxclusterrank 2 .maxclusterrank 4 { ret; }"),
            src.replace("8.7", "9.0").replace(
                "{ ret; }",
                ".reqnctapercluster 1,1,1 .blocksareclusters { ret; }",
            ),
            src.replace(".entry", ".global .f32 x = 0fzzzzzzzz; .entry"),
        ] {
            assert!(parse_ptx(&bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn parse_ptx_runs_generated_hopper_and_blackwell_stores() {
        use verikernel::{Launch, TargetArch, build_unverified};

        for target in [TargetArch::Sm90a, TargetArch::Sm120a] {
            let preview = build_unverified(Launch::scalar("store", target), |k| {
                let (out_r, val_r) = (k.rd()?, k.f32()?);
                let out = k.param_u64(out_r, "out")?;
                let value = k.mov_f32(val_r, (-1.0f32).to_bits())?;
                k.st_global_f32(out, value)
            })
            .expect("build store kernel");
            let module = parse_ptx(preview.ptx_text()).expect("generated PTX");
            let mut cfg = SimConfig {
                block: [1, 1, 1],
                ..Default::default()
            };
            cfg.buffers.insert("out".into(), vec![0; 4]);
            let output = simulate_grid(&module, "store", &cfg).expect("generated store");
            assert_eq!(output.buffers["out"], (-1.0f32).to_le_bytes());
        }
    }

    #[test]
    fn parse_ptx_and_execute_scoped_call() {
        let ptx = r#"
.version 8.7
.target sm_90a
.address_size 64
.func (.param .u32 result) twice(.param .u32 arg) {
    .reg .u32 %r;
    ld.param.u32 %r, [arg];
    add.u32 %r, %r, %r;
    st.param.u32 [result], %r;
    ret;
}
.visible .entry run(.param .u64 output) {
    .reg .u64 %rd;
    .reg .u32 %r, %r1;
    .param .u32 x;
    .param .u32 y;
    ld.param.u64 %rd, [output];
    mov.u32 %r, 4;
    {
        st.param.u32 [x], 3;
        call.uni (y), twice, (x);
    }
    ld.param.u32 %r1, [y];
    add.u32 %r, %r, %r1;
    st.global.u32 [%rd], %r;
    bra done;
done:
    ret;
}
"#;
        let mut cfg = SimConfig {
            block: [1, 1, 1],
            ..Default::default()
        };
        cfg.buffers.insert("output".into(), vec![0; 4]);
        let run = |src| simulate_grid(&parse_ptx(src).expect("parse scoped call"), "run", &cfg);
        assert_eq!(
            run(ptx).expect("inline twice").buffers["output"],
            10u32.to_le_bytes()
        );
        let err = run(&ptx.replace("bra done", "bra missing")).expect_err("missing target");
        assert_eq!(err.kind, SimErrorKind::InvalidOperand);
        assert!(err.message.contains("missing"));
        assert!(parse_ptx(&ptx.replace(".version 8.7", ".version 8.7\n.version 8.8")).is_err());
    }
}
