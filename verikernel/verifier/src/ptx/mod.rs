//! Canonical `sm_120`/`sm_120a` PTX AST, parser, hygienic normalizer, reducible CFG analyzer,
//! affine symbolic domain, and fail-closed lifter into `verikernel-core`.

pub(crate) mod ast;
pub(crate) mod cfg;
pub(crate) mod lower;
pub(crate) mod normalize;
pub(crate) mod parser;
pub(crate) mod sym;

pub use ast::{
    DataSpace, MmaDescriptor, Operand, PredGuard, PtxDataDecl, PtxEntry, PtxFunc, PtxInst,
    PtxModule, PtxParam, PtxRegDecl, PtxScopeBlock, PtxSmemDecl, PtxStmt, PtxTarget,
};
pub use cfg::{BasicBlock, CanonicalLoopShape, Cfg, Terminator, build_and_validate_cfg};
pub use lower::{
    AtomicSiteMeta, CpAsyncSiteMeta, GlobalSiteMeta, LoopHeaderMeta, LowerError, LoweredKernel,
    ResolvedEntryParam, ResolvedParamTarget, SharedSiteMeta, SiteLoweringTable, TmaSiteMeta,
    lower_entry_to_core, resolve_entry_params,
};
pub use normalize::{NormalizedEntry, SiteOrigin, SiteOriginTable, normalize_entry};
pub use parser::{ParseError, parse_ptx};
pub use sym::{ArrayReadOrigin, VarInfo, VarKind, VarTable, VarUniformity};
