//! Hopper and Blackwell PTX syntax, parsing, and formatting.

pub mod abi;
pub mod ast;
pub mod cfg;
pub mod normalize;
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

    #[test]
    fn parse_ptx_and_normalize_entry_inline_scoped_calls_before_cfg_validation() {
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
.visible .entry run() {
    .param .u32 x;
    .param .u32 y;
    {
        st.param.u32 [x], 1;
        call.uni (y), twice, (x);
    }
    bra done;
done:
    ret;
}
"#;
        let module = parse_ptx(ptx).expect("parse scoped call");
        let module = parse_ptx(&module.format_ptx()).expect("reparse formatted module");
        let entry = module.entry("run").expect("entry");
        let normalized = normalize::normalize_entry(&module, entry).expect("inline function");
        cfg::validate_cfg(&normalized.entry).expect("valid inlined flow");
        let mut site_id = 0;
        for stmt in &normalized.entry.stmts {
            assert!(!matches!(stmt, PtxStmt::Scope(_)));
            if let PtxStmt::Inst(inst) = stmt {
                site_id += 1;
                assert_eq!(inst.site_id, site_id);
                assert_ne!(inst.opcode, "call");
            }
        }
        let bad = parse_ptx(&ptx.replace("bra done", "bra missing")).expect("parse bad branch");
        let normalized = normalize::normalize_entry(&bad, bad.entry("run").expect("entry"))
            .expect("normalize branch");
        let err = cfg::validate_cfg(&normalized.entry).expect_err("missing target");
        assert!(err.message.contains("missing"));
    }
}
