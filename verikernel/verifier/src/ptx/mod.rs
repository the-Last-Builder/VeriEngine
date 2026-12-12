//! Canonical `sm_120`/`sm_120a` PTX AST, parser, reducible CFG analyzer, affine symbolic domain,
//! and fail-closed lifter into `verikernel-core`.

pub mod ast;
pub mod cfg;
pub mod lower;
pub mod parser;
pub mod sym;

pub use ast::{
    MmaDescriptor, Operand, PtxEntry, PtxInst, PtxModule, PtxParam, PtxRegDecl, PtxSmemDecl,
    PtxStmt, PtxTarget, ptx_elem_bytes, ptx_load_store_bytes, ptx_type_bytes, ptx_vec_len,
};
pub use lower::{
    CpAsyncSiteMeta, GlobalSiteMeta, LoopHeaderMeta, LowerError, LoweredKernel, ResolvedEntryParam,
    ResolvedParamTarget, SharedSiteMeta, SiteLoweringTable, lower_entry_to_core,
    resolve_entry_params,
};
pub use parser::{ParseError, parse_ptx};
pub use sym::{VarInfo, VarTable, VarUniformity};
