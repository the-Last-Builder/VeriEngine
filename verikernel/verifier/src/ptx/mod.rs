//! Canonical `sm_120`/`sm_120a` PTX AST, parser, reducible CFG analyzer, affine symbolic domain,
//! and fail-closed lifter into `verikernel-core`.

pub mod ast;
pub mod cfg;
pub mod lower;
pub mod parser;
pub mod sym;

pub use ast::{
    ptx_elem_bytes, ptx_load_store_bytes, ptx_type_bytes, ptx_vec_len, MmaDescriptor, Operand,
    PtxEntry, PtxInst, PtxModule, PtxParam, PtxRegDecl, PtxSmemDecl, PtxStmt, PtxTarget,
};
pub use lower::{lower_entry_to_core, LowerError, LoweredKernel};
pub use parser::{parse_ptx, ParseError};
pub use sym::{VarInfo, VarTable};
