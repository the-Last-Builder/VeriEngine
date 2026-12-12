//! Canonical structured `sm_120`/`sm_120a` PTX IR, launch contract, and certified arithmetic
//! obligation ASTs for `verikernel-core`.
use vstd::prelude::*;

verus! {

/// Supported Blackwell target architectures for canonical PTX verification.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum TargetArch {
    /// Baseline Blackwell (`sm_120`), excluding architecture-accelerated block-scaled MMA.
    Sm120,
    /// Architecture-accelerated workstation Blackwell (`sm_120a`), enabling native block-scaled MMA.
    Sm120a,
}

/// Element and accumulator data types modeled across `sm_120a` tensor/numeric checks.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum DType {
    F16,
    BF16,
    F32,
    E4M3,
    E2M1,
    UE4M3,
    UE8M0,
}

/// Warp-level `mma.sync.aligned` instruction families on `sm_120` / `sm_120a`.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum MmaKind {
    M16N8K16Bf16,
    M16N8K16F16,
    M16N8K32MxFp8,
    M16N8K64NvFp4,
}

/// Byte-denominated shared-memory tile swizzle layouts.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum SwizzleKind {
    Linear,
    /// Adds +16 bytes of padding per row (for `row_bytes % 64 == 0`), shifting 8 rows across banks.
    Pad16B,
    /// 1-bit XOR across 16-byte chunks (`row_bytes % 32 == 0`).
    Xor32B,
    /// 2-bit XOR across 16-byte chunks (`row_bytes % 64 == 0`).
    Xor64B,
    /// 3-bit XOR across 16-byte chunks (`row_bytes % 128 == 0`).
    Xor128B,
}

/// Syntactic PTX cache-hint modifier on `ld.global`.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum CacheHint {
    None,
    NoAllocate,
    L2Prefetch256B,
    /// `L2::cache_hint` / `createpolicy.fractional.L2::evict_first` (unsafe before CUDA 13.4).
    L2EvictFirst,
}

/// Syntactic addressing offset width used to form a global memory address.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum AddrWidth {
    /// 32-bit offset added to base pointer (requires non-overflow proof to prevent truncation).
    U32Offset,
    /// Widened 64-bit pointer offset (`mul.wide.u32` / hoisted 64-bit induction).
    U64Offset,
}

/// Parity expression supplied to `mbarrier.try_wait.parity`.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum ParityMode {
    /// Static phase parity literal (`0` or `1`).
    Fixed(u8),
    /// Loop-carried parity bit initialized to `0` and toggled (`^= 1`) once per iteration.
    Toggle,
}

/// Uniformity scope of a symbolic variable inside a CTA.
/// Reused both to compute branch uniformity inside `verikernel-core` and to clone thread-local
/// variables across two threads `(t1, t2)` during dual-SMT disjointness/elect-one discharge.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum VarScope {
    CtaUniform,
    ThreadLocal,
}

/// Single `coeff * var_id` term inside a linear arithmetic expression.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct LinearTerm {
    pub coeff: i64,
    pub var_id: u32,
    pub scope: VarScope,
}

/// Non-recursive affine expression `constant + sum_i (terms[i].coeff * var(terms[i].var_id))`.
#[derive(PartialEq, Eq, Debug)]
pub struct LinearExpr {
    pub terms: Vec<LinearTerm>,
    pub constant: i64,
}

pub open spec fn linear_expr_eq(a: LinearExpr, b: LinearExpr) -> bool {
    a.constant == b.constant && a.terms@ == b.terms@
}

pub open spec fn opt_linear_expr_eq(a: Option<LinearExpr>, b: Option<LinearExpr>) -> bool {
    match (a, b) {
        (Some(x), Some(y)) => linear_expr_eq(x, y),
        (None, None) => true,
        _ => false,
    }
}

pub open spec fn expr_free_of_var_spec(e: &LinearExpr, var_id: u32) -> bool {
    forall|i: int| #![trigger e.terms@[i]] 0 <= i < e.terms@.len() ==> e.terms@[i].var_id != var_id
}

pub open spec fn linear_cmp_eq(a: LinearCmp, b: LinearCmp) -> bool {
    linear_expr_eq(a.lhs, b.lhs) && a.op == b.op && linear_expr_eq(a.rhs, b.rhs)
}

pub open spec fn guards_eq(a: Seq<LinearCmp>, b: Seq<LinearCmp>) -> bool {
    a.len() == b.len() && forall|i: int| 0 <= i < a.len() ==> linear_cmp_eq(#[trigger] a[i], b[i])
}

impl LinearExpr {
    pub open spec fn spec_is_cta_uniform(&self) -> bool {
        forall|i: int|
            #![trigger self.terms@[i]]
            0 <= i < self.terms@.len() ==> self.terms@[i].scope == VarScope::CtaUniform
    }

    pub fn constant(c: i64) -> (res: Self)
        ensures
            res.constant == c,
            res.terms@.len() == 0,
            res.spec_is_cta_uniform(),
    {
        LinearExpr { terms: Vec::new(), constant: c }
    }

    pub fn single_var(var_id: u32, scope: VarScope) -> (res: Self)
        ensures
            res.constant == 0,
            res.terms@.len() == 1,
            res.terms@[0] == (LinearTerm { coeff: 1, var_id, scope }),
    {
        let mut terms = Vec::new();
        terms.push(LinearTerm { coeff: 1, var_id, scope });
        LinearExpr { terms, constant: 0 }
    }

    pub fn is_cta_uniform(&self) -> (res: bool)
        ensures
            res == self.spec_is_cta_uniform(),
    {
        let mut i: usize = 0;
        while i < self.terms.len()
            invariant
                0 <= i <= self.terms@.len(),
                forall|j: int|
                    #![trigger self.terms@[j]]
                    0 <= j < i ==> self.terms@[j].scope == VarScope::CtaUniform,
            decreases self.terms@.len() - i,
        {
            if !matches!(self.terms[i].scope, VarScope::CtaUniform) {
                return false;
            }
            i = i + 1;
        }
        true
    }

    pub fn free_of_var(&self, var_id: u32) -> (res: bool)
        ensures
            res == expr_free_of_var_spec(self, var_id),
    {
        let mut i: usize = 0;
        while i < self.terms.len()
            invariant
                0 <= i <= self.terms@.len(),
                forall|j: int|
                    #![trigger self.terms@[j]]
                    0 <= j < i ==> self.terms@[j].var_id != var_id,
            decreases self.terms@.len() - i,
        {
            if self.terms[i].var_id == var_id {
                return false;
            }
            i = i + 1;
        }
        true
    }

    pub fn duplicate(&self) -> (res: Self)
        ensures
            linear_expr_eq(res, *self),
    {
        let mut out: Vec<LinearTerm> = Vec::new();
        let mut i: usize = 0;
        while i < self.terms.len()
            invariant
                0 <= i <= self.terms@.len(),
                out@.len() == i,
                forall|j: int| 0 <= j < i ==> #[trigger] out@[j] == self.terms@[j],
            decreases self.terms@.len() - i,
        {
            out.push(self.terms[i]);
            i = i + 1;
        }
        proof {
            assert(out@ =~= self.terms@);
        }
        LinearExpr { terms: out, constant: self.constant }
    }
}

pub fn dup_opt_linear_expr(e: &Option<LinearExpr>) -> (res: Option<LinearExpr>)
    ensures
        opt_linear_expr_eq(res, *e),
{
    match e {
        Some(v) => Some(v.duplicate()),
        None => None,
    }
}

/// Comparison operator for linear path guards.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum CmpOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

impl CmpOp {
    pub open spec fn spec_negate(self) -> CmpOp {
        match self {
            CmpOp::Eq => CmpOp::Ne,
            CmpOp::Ne => CmpOp::Eq,
            CmpOp::Lt => CmpOp::Ge,
            CmpOp::Le => CmpOp::Gt,
            CmpOp::Gt => CmpOp::Le,
            CmpOp::Ge => CmpOp::Lt,
        }
    }

    pub fn negate(self) -> (res: CmpOp)
        ensures
            res == self.spec_negate(),
    {
        match self {
            CmpOp::Eq => CmpOp::Ne,
            CmpOp::Ne => CmpOp::Eq,
            CmpOp::Lt => CmpOp::Ge,
            CmpOp::Le => CmpOp::Gt,
            CmpOp::Gt => CmpOp::Le,
            CmpOp::Ge => CmpOp::Lt,
        }
    }
}

/// Linear guard predicate `lhs <op> rhs`.
#[derive(PartialEq, Eq, Debug)]
pub struct LinearCmp {
    pub lhs: LinearExpr,
    pub op: CmpOp,
    pub rhs: LinearExpr,
}

impl LinearCmp {
    pub open spec fn spec_is_cta_uniform(&self) -> bool {
        self.lhs.spec_is_cta_uniform() && self.rhs.spec_is_cta_uniform()
    }

    pub fn is_cta_uniform(&self) -> (res: bool)
        ensures
            res == self.spec_is_cta_uniform(),
    {
        self.lhs.is_cta_uniform() && self.rhs.is_cta_uniform()
    }

    pub fn duplicate(&self) -> (res: Self)
        ensures
            linear_cmp_eq(res, *self),
    {
        LinearCmp { lhs: self.lhs.duplicate(), op: self.op, rhs: self.rhs.duplicate() }
    }

    pub fn negated(&self) -> (res: Self)
        ensures
            linear_expr_eq(res.lhs, self.lhs),
            res.op == self.op.spec_negate(),
            linear_expr_eq(res.rhs, self.rhs),
    {
        LinearCmp { lhs: self.lhs.duplicate(), op: self.op.negate(), rhs: self.rhs.duplicate() }
    }
}

pub fn duplicate_guards(guards: &Vec<LinearCmp>) -> (res: Vec<LinearCmp>)
    ensures
        guards_eq(res@, guards@),
{
    let mut out: Vec<LinearCmp> = Vec::new();
    let mut i: usize = 0;
    while i < guards.len()
        invariant
            0 <= i <= guards@.len(),
            out@.len() == i,
            forall|j: int| 0 <= j < i ==> linear_cmp_eq(#[trigger] out@[j], guards@[j]),
        decreases guards@.len() - i,
    {
        out.push(guards[i].duplicate());
        i = i + 1;
    }
    out
}

/// Structured branch or loop condition whose CTA-uniformity is computed inside `verikernel-core`.
#[derive(PartialEq, Eq, Debug)]
pub enum BranchCond {
    Linear(LinearCmp),
    /// Non-affine predicate: treated conservatively as thread-divergent with no linear guard.
    OpaqueNonUniform,
}

impl BranchCond {
    pub open spec fn spec_is_cta_uniform(&self) -> bool {
        match self {
            BranchCond::Linear(cmp) => cmp.spec_is_cta_uniform(),
            BranchCond::OpaqueNonUniform => false,
        }
    }

    pub fn is_cta_uniform(&self) -> (res: bool)
        ensures
            res == self.spec_is_cta_uniform(),
    {
        match self {
            BranchCond::Linear(cmp) => cmp.is_cta_uniform(),
            BranchCond::OpaqueNonUniform => false,
        }
    }
}

/// Buffer parameter contract projected from immutable `OpSpec` + `LaunchBinding`.
#[derive(PartialEq, Eq, Debug)]
pub struct BufferContract {
    pub buf_id: u32,
    pub writable: bool,
    pub pdl_dependent: bool,
    pub null_slot_protected: bool,
    pub dim_rows: LinearExpr,
    pub dim_cols: LinearExpr,
}

/// Static launch and hardware capability contract for a single PTX entry.
#[derive(PartialEq, Eq, Debug)]
pub struct LaunchContract {
    pub target_sm: TargetArch,
    /// CUDA minor version within CUDA 13.x (e.g., 0 for CUDA 13.0, 4 for CUDA 13.4).
    pub cuda_minor_version: u32,
    pub block_threads: u32,
    pub static_smem_bytes: u32,
    pub dynamic_smem_bytes: u32,
    pub max_smem_limit: u32,
    pub cluster_ctas: u32,
    pub non_portable_cluster_optin: bool,
    pub pdl_enabled: bool,
    pub buffers: Vec<BufferContract>,
}

/// Canonical `sm_120`/`sm_120a` PTX instruction primitives checked directly by `verikernel-core`.
#[derive(PartialEq, Eq, Debug)]
pub enum CoreInst {
    GlobalLoad {
        buf_id: u32,
        row: LinearExpr,
        col: LinearExpr,
        width_elems: u32,
        addr_width: AddrWidth,
        cache_hint: CacheHint,
    },
    GlobalStore {
        buf_id: u32,
        row: LinearExpr,
        col: LinearExpr,
        width_elems: u32,
        addr_width: AddrWidth,
        /// Optional slot-index expression checked non-zero for `null_slot_protected` buffers.
        slot_expr: Option<LinearExpr>,
    },
    SharedLoad {
        region_id: u32,
        byte_offset: LinearExpr,
        width_bytes: u32,
        swizzle: SwizzleKind,
        swizzle_row: Option<LinearExpr>,
    },
    SharedStore {
        region_id: u32,
        byte_offset: LinearExpr,
        width_bytes: u32,
        swizzle: SwizzleKind,
        swizzle_row: Option<LinearExpr>,
    },
    ClusterStoreAsync {
        region_id: u32,
        mb_id: u32,
        byte_offset: LinearExpr,
        width_bytes: u32,
        swizzle: SwizzleKind,
        swizzle_row: Option<LinearExpr>,
        dest_rank: Option<LinearExpr>,
    },
    CpAsync {
        buf_id: u32,
        src_row: LinearExpr,
        src_col: LinearExpr,
        width_elems: u32,
        addr_width: AddrWidth,
        dst_region_id: u32,
        dst_byte_offset: LinearExpr,
        dst_width_bytes: u32,
        dst_swizzle: SwizzleKind,
        dst_swizzle_row: Option<LinearExpr>,
    },
    CpAsyncCommit,
    CpAsyncWaitGroup { max_pending: u32 },
    BarSync,
    ClusterBarrierArrive,
    ClusterBarrierWait,
    MbarrierInit { mb_id: u32 },
    MbarrierInitFence,
    MbarrierArriveExpectTx { mb_id: u32, tx_bytes: u32 },
    MbarrierTryWait { mb_id: u32, parity: ParityMode },
    ShflSync { membermask: u32, active_lanes_mask: u32, subwarp_width: u32 },
    LdMatrix {
        region_id: u32,
        byte_offset: LinearExpr,
        width_bytes: u32,
        membermask: u32,
        active_lanes_mask: u32,
        swizzle: SwizzleKind,
        swizzle_row: Option<LinearExpr>,
        tile_rows: u32,
        row_bytes: u32,
        addr_lanes: u32,
    },
    MmaSync {
        kind: MmaKind,
        membermask: u32,
        active_lanes_mask: u32,
        acc_dtype: DType,
        lane_expr: LinearExpr,
        sfa_row_expr: LinearExpr,
        sfb_col_expr: LinearExpr,
    },
    GridDepWait,
    /// Fail-closed markers lowered from disallowed PTX instructions.
    ForbiddenTcgen05,
    ForbiddenDynamicAlloca,
    ForbiddenGenericPointer,
    Return,
}

/// Normalized linear induction and continuation-bound witness for a canonical `CoreStmt::Loop`.
///
/// Represents a pre-tested loop whose primary unconditionally-updated integer induction variable
/// `iv_var_id` starts at `init`, advances by `iv_next = iv + step` on every iteration, continues
/// only while `iv_coeff * iv <op> bound` holds (`iv_coeff > 0`, `op != Eq`), and stays within the
/// PTX arithmetic representation bounds `[min_repr, max_repr]` without integer wraparound.
#[derive(PartialEq, Eq, Debug)]
pub struct LoopBound {
    pub iv_var_id: u32,
    pub iv_coeff: i64,
    pub op: CmpOp,
    pub bound: LinearExpr,
    pub init: LinearExpr,
    pub step: i64,
    pub min_repr: i64,
    pub max_repr: i64,
}

pub open spec fn loop_bound_eq(a: LoopBound, b: LoopBound) -> bool {
    a.iv_var_id == b.iv_var_id && a.iv_coeff == b.iv_coeff && a.op == b.op && linear_expr_eq(
        a.bound,
        b.bound,
    ) && linear_expr_eq(a.init, b.init) && a.step == b.step && a.min_repr == b.min_repr
        && a.max_repr == b.max_repr
}

pub open spec fn loop_bound_valid(b: &LoopBound) -> bool {
    b.iv_coeff > 0 && b.step != 0 && b.min_repr <= b.max_repr && !matches!(b.op, CmpOp::Eq)
        && expr_free_of_var_spec(&b.bound, b.iv_var_id) && expr_free_of_var_spec(
        &b.init,
        b.iv_var_id,
    )
}

impl LoopBound {
    pub fn duplicate(&self) -> (res: Self)
        ensures
            loop_bound_eq(res, *self),
    {
        LoopBound {
            iv_var_id: self.iv_var_id,
            iv_coeff: self.iv_coeff,
            op: self.op,
            bound: self.bound.duplicate(),
            init: self.init.duplicate(),
            step: self.step,
            min_repr: self.min_repr,
            max_repr: self.max_repr,
        }
    }
}

/// Certified completed shared-memory writer footprint snapshot for `SharedReadInitialized`.
#[derive(PartialEq, Eq, Debug)]
pub struct SharedWriteSpec {
    pub site_id: u32,
    pub byte_offset: LinearExpr,
    pub width_bytes: u32,
    pub swizzle: SwizzleKind,
    pub swizzle_row: Option<LinearExpr>,
    pub guards: Vec<LinearCmp>,
    pub is_cluster: bool,
    pub dest_rank: Option<LinearExpr>,
}

impl SharedWriteSpec {
    pub fn duplicate(&self) -> (res: Self) {
        SharedWriteSpec {
            site_id: self.site_id,
            byte_offset: self.byte_offset.duplicate(),
            width_bytes: self.width_bytes,
            swizzle: self.swizzle,
            swizzle_row: dup_opt_linear_expr(&self.swizzle_row),
            guards: duplicate_guards(&self.guards),
            is_cluster: self.is_cluster,
            dest_rank: dup_opt_linear_expr(&self.dest_rank),
        }
    }
}

/// Structured reducible control-flow statement tree (irreducible CFGs are unrepresentable).
#[derive(PartialEq, Eq, Debug)]
pub enum CoreStmt {
    Inst { site_id: u32, inst: CoreInst },
    If { site_id: u32, cond: BranchCond, then_body: Vec<CoreStmt>, else_body: Vec<CoreStmt> },
    Loop { site_id: u32, cond: BranchCond, bound: Option<LoopBound>, body: Vec<CoreStmt> },
    /// Elected single-thread section (`if (tid == 0)` / `elect.sync`) emitting `ElectOneUnique`.
    ElectOne { site_id: u32, guard: LinearCmp, body: Vec<CoreStmt> },
}

/// Canonical structured program checked directly by `verikernel-core`.
#[derive(PartialEq, Eq, Debug)]
pub struct CoreProgram {
    pub body: Vec<CoreStmt>,
}

/// Verification domain attribution (strictly domain names, zero planning labels).
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum CheckDomain {
    Contract,
    Memory,
    Sync,
    Functional,
    Numerics,
}

/// Concrete fail-closed structural violation caught directly inside `verikernel-core`.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum ViolationKind {
    ControlNestingDepthExceeded,
    InvalidBlockThreads,
    ForbiddenTcgen05OnSm120,
    BlockScaledMmaRequiresSm120a,
    UnsafeL2CacheHintPreCuda134,
    ForbiddenDynamicAlloca,
    GenericPointerAmbiguity,
    SharedMemoryExceedsLimit,
    ClusterExceedsPortableLimit,
    PdlReadBeforeWait,
    UnknownBufferParam,
    ReadOnlyBufferWrite,
    MissingNullSlotExpression,
    InvalidSwizzleGeometry,
    BarrierDivergence,
    ElectOneRequiresUniformContext,
    ElectOneLeaksCpAsync,
    MbarrierMutationInDivergentBranch,
    ShuffleMaskMismatch,
    CollectiveMaskMismatch,
    CpAsyncUnbalancedOnExit,
    MbarrierUninitialized,
    MbarrierMissingInitFence,
    MbarrierTxBytesOverflow,
    MbarrierTxBytesMismatch,
    MbarrierParityMismatch,
    MbarrierUnbalancedOnExit,
    SharedMemoryInFlightAccess,
    SharedMemoryNeedsBarrier,
    SharedMemoryDataRace,
    SharedMemoryUninitializedRead,
    LoopStateNotInductive,
    LoopTerminationUnproved,
    InvalidMmaAccumulatorDtype,
}

/// Actionable violation with domain attribution and exact source `site_id`.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct Violation {
    pub domain: CheckDomain,
    pub kind: ViolationKind,
    pub site_id: u32,
}

/// Certified pure-math obligations emitted by `verikernel-core` for dual-SMT (`Z3 ∧ CVC5`) discharge.
#[derive(PartialEq, Eq, Debug)]
pub enum ArithObligation {
    GlobalInBounds2D {
        site_id: u32,
        buf_id: u32,
        row: LinearExpr,
        col: LinearExpr,
        width_elems: u32,
        dim_rows: LinearExpr,
        dim_cols: LinearExpr,
        guards: Vec<LinearCmp>,
    },
    U32OffsetNoOverflow {
        site_id: u32,
        buf_id: u32,
        row: LinearExpr,
        col: LinearExpr,
        width_elems: u32,
        dim_cols: LinearExpr,
        guards: Vec<LinearCmp>,
    },
    NullSlotExcluded { site_id: u32, buf_id: u32, slot_expr: LinearExpr, guards: Vec<LinearCmp> },
    SharedInBounds {
        site_id: u32,
        region_id: u32,
        byte_offset: LinearExpr,
        width_bytes: u32,
        smem_limit: u32,
        guards: Vec<LinearCmp>,
    },
    SharedWriteDisjoint {
        site_id: u32,
        region_id: u32,
        byte_offset: LinearExpr,
        width_bytes: u32,
        swizzle: SwizzleKind,
        swizzle_row: Option<LinearExpr>,
        guards: Vec<LinearCmp>,
        other_byte_offset: LinearExpr,
        other_width_bytes: u32,
        other_swizzle: SwizzleKind,
        other_swizzle_row: Option<LinearExpr>,
        other_guards: Vec<LinearCmp>,
        is_cluster: bool,
        require_distinct_threads: bool,
    },
    SharedReadInitialized {
        site_id: u32,
        region_id: u32,
        byte_offset: LinearExpr,
        width_bytes: u32,
        swizzle: SwizzleKind,
        swizzle_row: Option<LinearExpr>,
        addr_lanes: Option<u32>,
        guards: Vec<LinearCmp>,
        writers: Vec<SharedWriteSpec>,
    },
    GlobalAccessDisjoint {
        site_id: u32,
        buf_id: u32,
        row: LinearExpr,
        col: LinearExpr,
        width_elems: u32,
        guards: Vec<LinearCmp>,
        other_site_id: u32,
        other_row: LinearExpr,
        other_col: LinearExpr,
        other_width_elems: u32,
        other_guards: Vec<LinearCmp>,
        is_waw: bool,
        require_distinct_threads: bool,
    },
    LoopTerminates { site_id: u32, bound: LoopBound, guards: Vec<LinearCmp> },
    ElectOneUnique { site_id: u32, guard: LinearCmp, guards: Vec<LinearCmp> },
    MmaScaleMapping {
        site_id: u32,
        kind: MmaKind,
        lane_expr: LinearExpr,
        sfa_row_expr: LinearExpr,
        sfb_col_expr: LinearExpr,
        guards: Vec<LinearCmp>,
    },
}

impl MmaKind {
    pub open spec fn requires_sm120a(self) -> bool {
        matches!(self, MmaKind::M16N8K32MxFp8 | MmaKind::M16N8K64NvFp4)
    }

    pub fn needs_sm120a(self) -> (res: bool)
        ensures
            res == self.requires_sm120a(),
    {
        match self {
            MmaKind::M16N8K32MxFp8 | MmaKind::M16N8K64NvFp4 => true,
            MmaKind::M16N8K16Bf16 | MmaKind::M16N8K16F16 => false,
        }
    }
}

} // verus!
