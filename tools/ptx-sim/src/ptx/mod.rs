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
