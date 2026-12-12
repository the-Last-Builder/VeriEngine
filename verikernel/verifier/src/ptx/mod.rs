//! Canonical `sm_120`/`sm_120a` PTX AST, parser, hygienic normalizer, reducible CFG analyzer,
//! affine symbolic domain, and fail-closed lifter into `verikernel-core`.

pub mod ast;
pub mod cfg;
pub mod lower;
pub mod normalize;
pub mod parser;
pub mod sym;

pub use ast::{
    DataSpace, MmaDescriptor, Operand, PtxDataDecl, PtxEntry, PtxFunc, PtxInst, PtxModule,
    PtxParam, PtxRegDecl, PtxScopeBlock, PtxSmemDecl, PtxStmt, PtxTarget, is_ptx_storage_dtype,
    parse_atomic_dtype, parse_commutative_atomic_op, ptx_elem_bytes, ptx_load_store_bytes,
    ptx_param_width_bits, ptx_type_bytes, ptx_vec_len,
};
pub use cfg::CanonicalLoopShape;
pub use lower::{
    AtomicSiteMeta, CpAsyncSiteMeta, GlobalSiteMeta, LoopHeaderMeta, LowerError, LoweredKernel,
    ResolvedEntryParam, ResolvedParamTarget, SharedSiteMeta, SiteLoweringTable, TmaSiteMeta,
    lower_entry_to_core, resolve_entry_params,
};
pub use normalize::{NormalizedEntry, SiteOrigin, SiteOriginTable, normalize_entry};
pub use parser::{ParseError, parse_ptx};
pub use sym::{VarInfo, VarTable, VarUniformity};
