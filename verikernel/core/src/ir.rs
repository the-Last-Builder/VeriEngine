//! Canonical structured `sm_120`/`sm_120a` PTX IR, launch contract, and certified arithmetic
//! obligation ASTs for `verikernel-core`.
use vstd::prelude::*;

verus! {

/// Supported NVIDIA Hopper (`sm_90`/`sm_90a`) and Blackwell (`sm_120`/`sm_120a`) target architectures.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum TargetArch {
    /// Baseline Hopper (`sm_90`), excluding architecture-accelerated warpgroup MMA (`wgmma`).
    Sm90,
    /// Architecture-accelerated Hopper (`sm_90a`), enabling native `wgmma`, TMA multicast, and `setmaxnreg`.
    Sm90a,
    /// Baseline Blackwell (`sm_120`), excluding architecture-accelerated block-scaled MMA.
    Sm120,
    /// Architecture-accelerated workstation Blackwell (`sm_120a`), enabling native block-scaled MMA.
    Sm120a,
}

impl TargetArch {
    pub open spec fn spec_is_hopper(self) -> bool {
        matches!(self, TargetArch::Sm90 | TargetArch::Sm90a)
    }

    pub fn is_hopper(self) -> (res: bool)
        ensures
            res == self.spec_is_hopper(),
    {
        matches!(self, TargetArch::Sm90 | TargetArch::Sm90a)
    }

    pub open spec fn spec_is_blackwell(self) -> bool {
        matches!(self, TargetArch::Sm120 | TargetArch::Sm120a)
    }

    pub fn is_blackwell(self) -> (res: bool)
        ensures
            res == self.spec_is_blackwell(),
    {
        matches!(self, TargetArch::Sm120 | TargetArch::Sm120a)
    }

    pub open spec fn spec_supports_wgmma(self) -> bool {
        matches!(self, TargetArch::Sm90a)
    }

    pub fn supports_wgmma(self) -> (res: bool)
        ensures
            res == self.spec_supports_wgmma(),
    {
        matches!(self, TargetArch::Sm90a)
    }

    pub open spec fn spec_supports_tma_multicast(self) -> bool {
        matches!(self, TargetArch::Sm90a)
    }

    pub fn supports_tma_multicast(self) -> (res: bool)
        ensures
            res == self.spec_supports_tma_multicast(),
    {
        matches!(self, TargetArch::Sm90a)
    }

    pub open spec fn spec_supports_setmaxnreg(self) -> bool {
        matches!(self, TargetArch::Sm90a | TargetArch::Sm120a)
    }

    pub fn supports_setmaxnreg(self) -> (res: bool)
        ensures
            res == self.spec_supports_setmaxnreg(),
    {
        matches!(self, TargetArch::Sm90a | TargetArch::Sm120a)
    }

    pub open spec fn spec_supports_block_scaled_mma(self) -> bool {
        matches!(self, TargetArch::Sm120a)
    }

    pub fn supports_block_scaled_mma(self) -> (res: bool)
        ensures
            res == self.spec_supports_block_scaled_mma(),
    {
        matches!(self, TargetArch::Sm120a)
    }

    pub open spec fn spec_supports_multimem(self) -> bool {
        matches!(self, TargetArch::Sm90a)
    }

    pub fn supports_multimem(self) -> (res: bool)
        ensures
            res == self.spec_supports_multimem(),
    {
        matches!(self, TargetArch::Sm90a)
    }
}

/// Element and accumulator data types modeled across Hopper and Blackwell tensor/numeric checks.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum DType {
    F16,
    BF16,
    F32,
    E4M3,
    E5M2,
    E2M1,
    UE4M3,
    UE8M0,
}

/// Warp-level `mma.sync.aligned` instruction families across Hopper and Blackwell.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum MmaKind {
    M16N8K16Bf16,
    M16N8K16F16,
    M16N8K32Fp8 { a_is_e5m2: bool, b_is_e5m2: bool },
    M16N8K32MxFp8,
    M16N8K64NvFp4,
}

/// Input operand format family for Hopper (`sm_90a`) warpgroup `wgmma.mma_async`.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum WgmmaInputKind {
    Bf16,
    F16,
    Fp8 { a_is_e5m2: bool, b_is_e5m2: bool },
}

/// Hopper (`sm_90a`) warpgroup MMA instruction shape (`m64nNk{16,32}`) and operand precision.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct WgmmaKind {
    pub n_dim: u32,
    pub input: WgmmaInputKind,
}

impl WgmmaKind {
    pub open spec fn spec_valid_shape(self) -> bool {
        self.n_dim == 8 || self.n_dim == 16 || self.n_dim == 32 || self.n_dim == 64 || self.n_dim
            == 128 || self.n_dim == 256
    }

    pub fn is_valid_shape(self) -> (res: bool)
        ensures
            res == self.spec_valid_shape(),
    {
        self.n_dim == 8 || self.n_dim == 16 || self.n_dim == 32 || self.n_dim == 64 || self.n_dim
            == 128 || self.n_dim == 256
    }

    pub open spec fn spec_acc_dtype_valid(self, acc_dtype: DType) -> bool {
        match self.input {
            WgmmaInputKind::F16 => matches!(acc_dtype, DType::F16 | DType::F32),
            WgmmaInputKind::Bf16 | WgmmaInputKind::Fp8 { .. } => matches!(acc_dtype, DType::F32),
        }
    }

    pub fn acc_dtype_valid(self, acc_dtype: DType) -> (res: bool)
        ensures
            res == self.spec_acc_dtype_valid(acc_dtype),
    {
        match self.input {
            WgmmaInputKind::F16 => matches!(acc_dtype, DType::F16 | DType::F32),
            WgmmaInputKind::Bf16 | WgmmaInputKind::Fp8 { .. } => matches!(acc_dtype, DType::F32),
        }
    }
}

/// Operand `A` provenance for Hopper `wgmma.mma_async` (shared-memory descriptor or register file).
#[derive(PartialEq, Eq, Debug)]
pub enum WgmmaOperandA {
    Shared {
        region_id: u32,
        byte_offset: LinearExpr,
        width_bytes: u32,
        swizzle: SwizzleKind,
        swizzle_row: Option<LinearExpr>,
    },
    Registers,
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
    /// Loop-carried parity bit initialized to `0` and toggled (`^= 1`) once per iteration or ring wrap.
    Toggle,
    /// Loop-carried inverted parity bit initialized to `1` (`1 - p`) and toggled (`^= 1`) once per
    /// iteration or ring wrap (for reverse-pressure `empty_mb` rings ready on initial phase `0`).
    ToggleInverted,
}

/// Canonical natural loop evaluation shape.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum LoopKind {
    /// Pre-tested `while` loop (`0+` trips).
    While,
    /// Bottom-tested `do-while` loop (`1+` trips).
    DoWhile,
}

/// Atomic read-modify-write / reduction operation kind (`atom.*` / `red.*`).
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum AtomicOp {
    Add,
    Min,
    Max,
    And,
    Or,
    Xor,
    Exch,
    Cas,
    Inc,
    Dec,
}

impl AtomicOp {
    pub open spec fn spec_is_commutative(self) -> bool {
        matches!(
            self,
            AtomicOp::Add
                | AtomicOp::Min
                | AtomicOp::Max
                | AtomicOp::And
                | AtomicOp::Or
                | AtomicOp::Xor
        )
    }

    pub fn is_commutative(self) -> (res: bool)
        ensures
            res == self.spec_is_commutative(),
    {
        matches!(
            self,
            AtomicOp::Add
                | AtomicOp::Min
                | AtomicOp::Max
                | AtomicOp::And
                | AtomicOp::Or
                | AtomicOp::Xor
        )
    }
}

/// PTX memory synchronization scope on atomic instructions.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum AtomicScope {
    Cta,
    Cluster,
    Gpu,
    Sys,
}

impl AtomicScope {
    pub open spec fn spec_rank(self) -> int {
        match self {
            AtomicScope::Cta => 0,
            AtomicScope::Cluster => 1,
            AtomicScope::Gpu => 2,
            AtomicScope::Sys => 3,
        }
    }

    pub fn min_scope(self, other: AtomicScope) -> (res: AtomicScope)
        ensures
            res.spec_rank() <= self.spec_rank(),
            res.spec_rank() <= other.spec_rank(),
    {
        match (self, other) {
            (AtomicScope::Cta, _) | (_, AtomicScope::Cta) => AtomicScope::Cta,
            (AtomicScope::Cluster, _) | (_, AtomicScope::Cluster) => AtomicScope::Cluster,
            (AtomicScope::Gpu, _) | (_, AtomicScope::Gpu) => AtomicScope::Gpu,
            (AtomicScope::Sys, AtomicScope::Sys) => AtomicScope::Sys,
        }
    }
}

/// Classification of shared-memory spatial disjointness obligations.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum SharedHazardKind {
    /// Same-phase concurrent writes (`Memory` / `SharedWriteDisjoint`).
    WriteDisjoint,
    /// Access colliding with an in-flight `cp.async`, `mbarrier`, or `bulk_group` (`Sync` / `SharedMemoryInFlightAccess`).
    InFlightAccess,
    /// Access colliding with a waited async transfer not yet ordered by `bar.sync` (`Sync` / `SharedMemoryNeedsBarrier`).
    NeedsBarrier,
    /// Same-phase RAW / WAR or cross-branch shared hazard (`Sync` / `SharedMemoryDataRace`).
    DataRace,
    /// Access overlapping an active `mbarrier` state word in shared memory (`Memory` / `SharedMbarrierOverlap`).
    MbarrierOverlap,
}

/// Uniformity scope of a symbolic variable across a multi-GPU world and inside a CTA.
/// Reused both to compute world/CTA/warpgroup/warp branch uniformity inside `verikernel-core` and
/// to clone non-CTA-uniform variables across two threads `(t1, t2)` during dual-SMT discharge.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum VarScope {
    WorldUniform,
    CtaUniform,
    WarpgroupUniform,
    WarpUniform,
    ThreadLocal,
}

impl VarScope {
    pub open spec fn spec_is_world_uniform(self) -> bool {
        matches!(self, VarScope::WorldUniform)
    }

    pub open spec fn spec_is_cta_uniform(self) -> bool {
        matches!(self, VarScope::WorldUniform | VarScope::CtaUniform)
    }

    pub open spec fn spec_is_warpgroup_uniform(self) -> bool {
        matches!(self, VarScope::WorldUniform | VarScope::CtaUniform | VarScope::WarpgroupUniform)
    }

    pub open spec fn spec_is_warp_uniform(self) -> bool {
        matches!(
            self,
            VarScope::WorldUniform
                | VarScope::CtaUniform
                | VarScope::WarpgroupUniform
                | VarScope::WarpUniform
        )
    }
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

pub open spec fn opt_linear_cmp_eq(a: Option<LinearCmp>, b: Option<LinearCmp>) -> bool {
    match (a, b) {
        (Some(x), Some(y)) => linear_cmp_eq(x, y),
        (None, None) => true,
        _ => false,
    }
}

pub open spec fn guards_eq(a: Seq<LinearCmp>, b: Seq<LinearCmp>) -> bool {
    a.len() == b.len() && forall|i: int| 0 <= i < a.len() ==> linear_cmp_eq(#[trigger] a[i], b[i])
}

pub open spec fn exprs_eq(a: Seq<LinearExpr>, b: Seq<LinearExpr>) -> bool {
    a.len() == b.len() && forall|i: int| 0 <= i < a.len() ==> linear_expr_eq(#[trigger] a[i], b[i])
}

impl LinearExpr {
    pub open spec fn spec_is_world_uniform(&self) -> bool {
        forall|i: int|
            #![trigger self.terms@[i]]
            0 <= i < self.terms@.len() ==> self.terms@[i].scope.spec_is_world_uniform()
    }

    pub open spec fn spec_is_cta_uniform(&self) -> bool {
        forall|i: int|
            #![trigger self.terms@[i]]
            0 <= i < self.terms@.len() ==> self.terms@[i].scope.spec_is_cta_uniform()
    }

    pub open spec fn spec_is_warpgroup_uniform(&self) -> bool {
        forall|i: int|
            #![trigger self.terms@[i]]
            0 <= i < self.terms@.len() ==> self.terms@[i].scope.spec_is_warpgroup_uniform()
    }

    pub open spec fn spec_is_warp_uniform(&self) -> bool {
        forall|i: int|
            #![trigger self.terms@[i]]
            0 <= i < self.terms@.len() ==> self.terms@[i].scope.spec_is_warp_uniform()
    }

    pub fn constant(c: i64) -> (res: Self)
        ensures
            res.constant == c,
            res.terms@.len() == 0,
            res.spec_is_world_uniform(),
            res.spec_is_cta_uniform(),
            res.spec_is_warpgroup_uniform(),
            res.spec_is_warp_uniform(),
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

    pub fn is_world_uniform(&self) -> (res: bool)
        ensures
            res == self.spec_is_world_uniform(),
    {
        let mut i: usize = 0;
        while i < self.terms.len()
            invariant
                0 <= i <= self.terms@.len(),
                forall|j: int|
                    #![trigger self.terms@[j]]
                    0 <= j < i ==> self.terms@[j].scope.spec_is_world_uniform(),
            decreases self.terms@.len() - i,
        {
            if !matches!(self.terms[i].scope, VarScope::WorldUniform) {
                return false;
            }
            i = i + 1;
        }
        true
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
                    0 <= j < i ==> self.terms@[j].scope.spec_is_cta_uniform(),
            decreases self.terms@.len() - i,
        {
            if !matches!(self.terms[i].scope, VarScope::WorldUniform | VarScope::CtaUniform) {
                return false;
            }
            i = i + 1;
        }
        true
    }

    pub fn is_warpgroup_uniform(&self) -> (res: bool)
        ensures
            res == self.spec_is_warpgroup_uniform(),
    {
        let mut i: usize = 0;
        while i < self.terms.len()
            invariant
                0 <= i <= self.terms@.len(),
                forall|j: int|
                    #![trigger self.terms@[j]]
                    0 <= j < i ==> self.terms@[j].scope.spec_is_warpgroup_uniform(),
            decreases self.terms@.len() - i,
        {
            if !matches!(
                self.terms[i].scope,
                VarScope::WorldUniform | VarScope::CtaUniform | VarScope::WarpgroupUniform
            ) {
                return false;
            }
            i = i + 1;
        }
        true
    }

    pub fn is_warp_uniform(&self) -> (res: bool)
        ensures
            res == self.spec_is_warp_uniform(),
    {
        let mut i: usize = 0;
        while i < self.terms.len()
            invariant
                0 <= i <= self.terms@.len(),
                forall|j: int|
                    #![trigger self.terms@[j]]
                    0 <= j < i ==> self.terms@[j].scope.spec_is_warp_uniform(),
            decreases self.terms@.len() - i,
        {
            if !matches!(
                self.terms[i].scope,
                VarScope::WorldUniform
                    | VarScope::CtaUniform
                    | VarScope::WarpgroupUniform
                    | VarScope::WarpUniform
            ) {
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

    /// Exact structural equality check (`constant` and term list identical).
    pub fn structural_eq(&self, other: &LinearExpr) -> (res: bool)
        ensures
            res == linear_expr_eq(*self, *other),
    {
        if self.constant != other.constant || self.terms.len() != other.terms.len() {
            return false;
        }
        let mut i: usize = 0;
        while i < self.terms.len()
            invariant
                0 <= i <= self.terms@.len(),
                self.terms@.len() == other.terms@.len(),
                self.constant == other.constant,
                forall|j: int| 0 <= j < i ==> #[trigger] self.terms@[j] == other.terms@[j],
            decreases self.terms@.len() - i,
        {
            if self.terms[i].coeff != other.terms[i].coeff || self.terms[i].var_id
                != other.terms[i].var_id
                || !matches!(
                    (self.terms[i].scope, other.terms[i].scope),
                    (VarScope::WorldUniform, VarScope::WorldUniform)
                        | (VarScope::CtaUniform, VarScope::CtaUniform)
                        | (VarScope::WarpgroupUniform, VarScope::WarpgroupUniform)
                        | (VarScope::WarpUniform, VarScope::WarpUniform)
                        | (VarScope::ThreadLocal, VarScope::ThreadLocal)
                ) {
                return false;
            }
            i = i + 1;
        }
        proof {
            assert(self.terms@ =~= other.terms@);
        }
        true
    }

    /// Substitutes `var_id -> scale * var_id + offset` across all matching terms using checked
    /// 64-bit arithmetic (returning `None` on overflow so callers fail closed).
    pub fn subst_affine(&self, var_id: u32, scale: i64, offset: i64) -> (res: Option<LinearExpr>) {
        let mut out: Vec<LinearTerm> = Vec::new();
        let mut c: i64 = self.constant;
        let mut i: usize = 0;
        while i < self.terms.len()
            invariant
                0 <= i <= self.terms@.len(),
            decreases self.terms@.len() - i,
        {
            let t = self.terms[i];
            if t.var_id == var_id {
                let new_coeff = match t.coeff.checked_mul(scale) {
                    Some(v) => v,
                    None => return None,
                };
                let delta = match t.coeff.checked_mul(offset) {
                    Some(v) => v,
                    None => return None,
                };
                c =
                match c.checked_add(delta) {
                    Some(v) => v,
                    None => return None,
                };
                if new_coeff != 0 {
                    out.push(LinearTerm { coeff: new_coeff, var_id: t.var_id, scope: t.scope });
                }
            } else {
                out.push(t);
            }
            i = i + 1;
        }
        Some(LinearExpr { terms: out, constant: c })
    }

    /// Simultaneously renames variables according to `(from_id, to_id)` pairs in `map`
    /// (preserving closed `N`-stage ring permutations without sequential clobbering).
    pub fn rename_vars(&self, map: &Vec<(u32, u32)>) -> (res: LinearExpr) {
        if map.is_empty() {
            return self.duplicate();
        }
        let mut out: Vec<LinearTerm> = Vec::new();
        let mut i: usize = 0;
        while i < self.terms.len()
            invariant
                0 <= i <= self.terms@.len(),
            decreases self.terms@.len() - i,
        {
            let t = self.terms[i];
            let mut mapped_id = t.var_id;
            let mut j: usize = 0;
            while j < map.len()
                invariant
                    0 <= j <= map@.len(),
                decreases map@.len() - j,
            {
                if map[j].0 == t.var_id {
                    mapped_id = map[j].1;
                    break;
                }
                j = j + 1;
            }
            out.push(LinearTerm { coeff: t.coeff, var_id: mapped_id, scope: t.scope });
            i = i + 1;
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

pub fn dup_linear_exprs(v: &Vec<LinearExpr>) -> (res: Vec<LinearExpr>)
    ensures
        exprs_eq(res@, v@),
{
    let mut out: Vec<LinearExpr> = Vec::new();
    let mut i: usize = 0;
    while i < v.len()
        invariant
            0 <= i <= v@.len(),
            out@.len() == i,
            forall|j: int| 0 <= j < i ==> linear_expr_eq(#[trigger] out@[j], v@[j]),
        decreases v@.len() - i,
    {
        out.push(v[i].duplicate());
        i = i + 1;
    }
    out
}

pub fn exprs_structural_eq(a: &Vec<LinearExpr>, b: &Vec<LinearExpr>) -> (res: bool)
    ensures
        res == exprs_eq(a@, b@),
{
    if a.len() != b.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < a.len()
        invariant
            0 <= i <= a@.len(),
            a@.len() == b@.len(),
            forall|j: int| 0 <= j < i ==> linear_expr_eq(#[trigger] a@[j], b@[j]),
        decreases a@.len() - i,
    {
        if !a[i].structural_eq(&b[i]) {
            return false;
        }
        i = i + 1;
    }
    true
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
    pub open spec fn spec_is_world_uniform(&self) -> bool {
        self.lhs.spec_is_world_uniform() && self.rhs.spec_is_world_uniform()
    }

    pub open spec fn spec_is_cta_uniform(&self) -> bool {
        self.lhs.spec_is_cta_uniform() && self.rhs.spec_is_cta_uniform()
    }

    pub open spec fn spec_is_warpgroup_uniform(&self) -> bool {
        self.lhs.spec_is_warpgroup_uniform() && self.rhs.spec_is_warpgroup_uniform()
    }

    pub open spec fn spec_is_warp_uniform(&self) -> bool {
        self.lhs.spec_is_warp_uniform() && self.rhs.spec_is_warp_uniform()
    }

    pub fn is_world_uniform(&self) -> (res: bool)
        ensures
            res == self.spec_is_world_uniform(),
    {
        self.lhs.is_world_uniform() && self.rhs.is_world_uniform()
    }

    pub fn is_cta_uniform(&self) -> (res: bool)
        ensures
            res == self.spec_is_cta_uniform(),
    {
        self.lhs.is_cta_uniform() && self.rhs.is_cta_uniform()
    }

    pub fn is_warpgroup_uniform(&self) -> (res: bool)
        ensures
            res == self.spec_is_warpgroup_uniform(),
    {
        self.lhs.is_warpgroup_uniform() && self.rhs.is_warpgroup_uniform()
    }

    pub fn is_warp_uniform(&self) -> (res: bool)
        ensures
            res == self.spec_is_warp_uniform(),
    {
        self.lhs.is_warp_uniform() && self.rhs.is_warp_uniform()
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

    pub fn structural_eq(&self, other: &LinearCmp) -> (res: bool)
        ensures
            res == linear_cmp_eq(*self, *other),
    {
        let op_eq =
            matches!(
            (self.op, other.op),
            (CmpOp::Eq, CmpOp::Eq)
                | (CmpOp::Ne, CmpOp::Ne)
                | (CmpOp::Lt, CmpOp::Lt)
                | (CmpOp::Le, CmpOp::Le)
                | (CmpOp::Gt, CmpOp::Gt)
                | (CmpOp::Ge, CmpOp::Ge)
        );
        op_eq && self.lhs.structural_eq(&other.lhs) && self.rhs.structural_eq(&other.rhs)
    }

    pub fn subst_affine(&self, var_id: u32, scale: i64, offset: i64) -> (res: Option<LinearCmp>) {
        let lhs = match self.lhs.subst_affine(var_id, scale, offset) {
            Some(v) => v,
            None => return None,
        };
        let rhs = match self.rhs.subst_affine(var_id, scale, offset) {
            Some(v) => v,
            None => return None,
        };
        Some(LinearCmp { lhs, op: self.op, rhs })
    }

    pub fn rename_vars(&self, map: &Vec<(u32, u32)>) -> (res: LinearCmp) {
        LinearCmp { lhs: self.lhs.rename_vars(map), op: self.op, rhs: self.rhs.rename_vars(map) }
    }
}

pub fn dup_u32_pairs(v: &Vec<(u32, u32)>) -> (res: Vec<(u32, u32)>)
    ensures
        res@ =~= v@,
{
    let mut out: Vec<(u32, u32)> = Vec::new();
    let mut i: usize = 0;
    while i < v.len()
        invariant
            0 <= i <= v@.len(),
            out@.len() == i,
            forall|j: int| 0 <= j < i ==> #[trigger] out@[j] == v@[j],
        decreases v@.len() - i,
    {
        out.push(v[i]);
        i = i + 1;
    }
    out
}

pub fn dup_opt_linear_cmp(c: &Option<LinearCmp>) -> (res: Option<LinearCmp>)
    ensures
        opt_linear_cmp_eq(res, *c),
{
    match c {
        Some(v) => Some(v.duplicate()),
        None => None,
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

/// Non-recursive flat branch/loop predicate representation supporting conjunctive (`and.pred`),
/// De Morgan disjunctive (`or.pred`), negated (`not.pred`), and CTA-uniform opaque conditions.
#[derive(PartialEq, Eq, Debug)]
pub struct BranchCond {
    /// Conjunctive linear predicates guaranteed true along the `then` (or loop-continue) path.
    pub when_true: Vec<LinearCmp>,
    /// Conjunctive linear predicates guaranteed true along the `else` (or loop-exit) path.
    pub when_false: Vec<LinearCmp>,
    /// Worst-case uniformity scope of any non-affine residual terms not captured linearly.
    pub residual_scope: VarScope,
    /// True iff `when_true` and `when_false` form an exact boolean partition of the predicate.
    pub exact_partition: bool,
}

impl BranchCond {
    pub open spec fn spec_is_world_uniform(&self) -> bool {
        self.residual_scope.spec_is_world_uniform() && (forall|i: int|
            0 <= i < self.when_true@.len() ==> (
            #[trigger] self.when_true@[i]).spec_is_world_uniform()) && (forall|j: int|
            0 <= j < self.when_false@.len() ==> (
            #[trigger] self.when_false@[j]).spec_is_world_uniform())
    }

    pub open spec fn spec_is_cta_uniform(&self) -> bool {
        self.residual_scope.spec_is_cta_uniform() && (forall|i: int|
            0 <= i < self.when_true@.len() ==> (
            #[trigger] self.when_true@[i]).spec_is_cta_uniform()) && (forall|j: int|
            0 <= j < self.when_false@.len() ==> (
            #[trigger] self.when_false@[j]).spec_is_cta_uniform())
    }

    pub open spec fn spec_is_warpgroup_uniform(&self) -> bool {
        self.residual_scope.spec_is_warpgroup_uniform() && (forall|i: int|
            0 <= i < self.when_true@.len() ==> (
            #[trigger] self.when_true@[i]).spec_is_warpgroup_uniform()) && (forall|j: int|
            0 <= j < self.when_false@.len() ==> (
            #[trigger] self.when_false@[j]).spec_is_warpgroup_uniform())
    }

    pub open spec fn spec_is_warp_uniform(&self) -> bool {
        self.residual_scope.spec_is_warp_uniform() && (forall|i: int|
            0 <= i < self.when_true@.len() ==> (
            #[trigger] self.when_true@[i]).spec_is_warp_uniform()) && (forall|j: int|
            0 <= j < self.when_false@.len() ==> (
            #[trigger] self.when_false@[j]).spec_is_warp_uniform())
    }

    pub fn linear(cmp: LinearCmp) -> (res: Self) {
        let neg = cmp.negated();
        let mut wt: Vec<LinearCmp> = Vec::new();
        wt.push(cmp);
        let mut wf: Vec<LinearCmp> = Vec::new();
        wf.push(neg);
        BranchCond {
            when_true: wt,
            when_false: wf,
            residual_scope: VarScope::WorldUniform,
            exact_partition: true,
        }
    }

    pub fn opaque_non_uniform() -> (res: Self)
        ensures
            !res.spec_is_cta_uniform(),
    {
        BranchCond {
            when_true: Vec::new(),
            when_false: Vec::new(),
            residual_scope: VarScope::ThreadLocal,
            exact_partition: false,
        }
    }

    pub fn opaque_cta_uniform() -> (res: Self)
        ensures
            res.spec_is_cta_uniform(),
    {
        BranchCond {
            when_true: Vec::new(),
            when_false: Vec::new(),
            residual_scope: VarScope::CtaUniform,
            exact_partition: false,
        }
    }

    pub fn is_world_uniform(&self) -> (res: bool)
        ensures
            res == self.spec_is_world_uniform(),
    {
        if !matches!(self.residual_scope, VarScope::WorldUniform) {
            return false;
        }
        let mut i: usize = 0;
        while i < self.when_true.len()
            invariant
                0 <= i <= self.when_true@.len(),
                self.residual_scope.spec_is_world_uniform(),
                forall|k: int|
                    0 <= k < i ==> (#[trigger] self.when_true@[k]).spec_is_world_uniform(),
            decreases self.when_true@.len() - i,
        {
            if !self.when_true[i].is_world_uniform() {
                return false;
            }
            i = i + 1;
        }
        let mut j: usize = 0;
        while j < self.when_false.len()
            invariant
                0 <= j <= self.when_false@.len(),
                self.residual_scope.spec_is_world_uniform(),
                forall|k: int|
                    0 <= k < self.when_true@.len() ==> (
                    #[trigger] self.when_true@[k]).spec_is_world_uniform(),
                forall|k: int|
                    0 <= k < j ==> (#[trigger] self.when_false@[k]).spec_is_world_uniform(),
            decreases self.when_false@.len() - j,
        {
            if !self.when_false[j].is_world_uniform() {
                return false;
            }
            j = j + 1;
        }
        true
    }

    pub fn is_cta_uniform(&self) -> (res: bool)
        ensures
            res == self.spec_is_cta_uniform(),
    {
        if !matches!(self.residual_scope, VarScope::WorldUniform | VarScope::CtaUniform) {
            return false;
        }
        let mut i: usize = 0;
        while i < self.when_true.len()
            invariant
                0 <= i <= self.when_true@.len(),
                self.residual_scope.spec_is_cta_uniform(),
                forall|k: int| 0 <= k < i ==> (#[trigger] self.when_true@[k]).spec_is_cta_uniform(),
            decreases self.when_true@.len() - i,
        {
            if !self.when_true[i].is_cta_uniform() {
                return false;
            }
            i = i + 1;
        }
        let mut j: usize = 0;
        while j < self.when_false.len()
            invariant
                0 <= j <= self.when_false@.len(),
                self.residual_scope.spec_is_cta_uniform(),
                forall|k: int|
                    0 <= k < self.when_true@.len() ==> (
                    #[trigger] self.when_true@[k]).spec_is_cta_uniform(),
                forall|k: int|
                    0 <= k < j ==> (#[trigger] self.when_false@[k]).spec_is_cta_uniform(),
            decreases self.when_false@.len() - j,
        {
            if !self.when_false[j].is_cta_uniform() {
                return false;
            }
            j = j + 1;
        }
        true
    }

    pub fn is_warpgroup_uniform(&self) -> (res: bool)
        ensures
            res == self.spec_is_warpgroup_uniform(),
    {
        if !matches!(
            self.residual_scope,
            VarScope::WorldUniform | VarScope::CtaUniform | VarScope::WarpgroupUniform
        ) {
            return false;
        }
        let mut i: usize = 0;
        while i < self.when_true.len()
            invariant
                0 <= i <= self.when_true@.len(),
                self.residual_scope.spec_is_warpgroup_uniform(),
                forall|k: int|
                    0 <= k < i ==> (#[trigger] self.when_true@[k]).spec_is_warpgroup_uniform(),
            decreases self.when_true@.len() - i,
        {
            if !self.when_true[i].is_warpgroup_uniform() {
                return false;
            }
            i = i + 1;
        }
        let mut j: usize = 0;
        while j < self.when_false.len()
            invariant
                0 <= j <= self.when_false@.len(),
                self.residual_scope.spec_is_warpgroup_uniform(),
                forall|k: int|
                    0 <= k < self.when_true@.len() ==> (
                    #[trigger] self.when_true@[k]).spec_is_warpgroup_uniform(),
                forall|k: int|
                    0 <= k < j ==> (#[trigger] self.when_false@[k]).spec_is_warpgroup_uniform(),
            decreases self.when_false@.len() - j,
        {
            if !self.when_false[j].is_warpgroup_uniform() {
                return false;
            }
            j = j + 1;
        }
        true
    }

    pub fn is_warp_uniform(&self) -> (res: bool)
        ensures
            res == self.spec_is_warp_uniform(),
    {
        if !matches!(
            self.residual_scope,
            VarScope::WorldUniform
                | VarScope::CtaUniform
                | VarScope::WarpgroupUniform
                | VarScope::WarpUniform
        ) {
            return false;
        }
        let mut i: usize = 0;
        while i < self.when_true.len()
            invariant
                0 <= i <= self.when_true@.len(),
                self.residual_scope.spec_is_warp_uniform(),
                forall|k: int|
                    0 <= k < i ==> (#[trigger] self.when_true@[k]).spec_is_warp_uniform(),
            decreases self.when_true@.len() - i,
        {
            if !self.when_true[i].is_warp_uniform() {
                return false;
            }
            i = i + 1;
        }
        let mut j: usize = 0;
        while j < self.when_false.len()
            invariant
                0 <= j <= self.when_false@.len(),
                self.residual_scope.spec_is_warp_uniform(),
                forall|k: int|
                    0 <= k < self.when_true@.len() ==> (
                    #[trigger] self.when_true@[k]).spec_is_warp_uniform(),
                forall|k: int|
                    0 <= k < j ==> (#[trigger] self.when_false@[k]).spec_is_warp_uniform(),
            decreases self.when_false@.len() - j,
        {
            if !self.when_false[j].is_warp_uniform() {
                return false;
            }
            j = j + 1;
        }
        true
    }

    /// True iff `self` represents a single linear comparison and its exact negation (enabling
    /// linear branch write-set merging across `If` arms).
    pub fn is_exact_single_linear(&self) -> (res: bool) {
        if !self.exact_partition || self.when_true.len() != 1 || self.when_false.len() != 1 {
            return false;
        }
        let neg = self.when_true[0].negated();
        neg.structural_eq(&self.when_false[0])
    }
}

/// Buffer parameter contract projected from immutable `OpSpec` + `LaunchBinding` (plus read-only LUTs).
/// `dims` has rank >= 1 with innermost contiguous axis `0` first (`[N]` for 1D, `[cols, rows]` for
/// 2D row-major, `[d_0, ..., d_{r-1}]` for N-D).
#[derive(PartialEq, Eq, Debug)]
pub struct BufferContract {
    pub buf_id: u32,
    pub writable: bool,
    pub pdl_dependent: bool,
    pub null_slot_protected: bool,
    pub elem_bytes: u32,
    pub dims: Vec<LinearExpr>,
}

impl BufferContract {
    pub fn duplicate(&self) -> (res: Self)
        ensures
            res.buf_id == self.buf_id,
            res.writable == self.writable,
            res.pdl_dependent == self.pdl_dependent,
            res.null_slot_protected == self.null_slot_protected,
            res.elem_bytes == self.elem_bytes,
            exprs_eq(res.dims@, self.dims@),
    {
        BufferContract {
            buf_id: self.buf_id,
            writable: self.writable,
            pdl_dependent: self.pdl_dependent,
            null_slot_protected: self.null_slot_protected,
            elem_bytes: self.elem_bytes,
            dims: dup_linear_exprs(&self.dims),
        }
    }
}

/// Addressing view class of a bound kernel buffer parameter.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum BufferViewKind {
    DefaultOrLocal,
    PeerTable,
    Multicast,
}

/// Positional PTX `.entry` parameter binding projected from ABI resolution.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct EntryParamContract {
    pub param_idx: u32,
    pub bound_buf_id: Option<u32>,
    pub is_tensor_map: bool,
    pub view_kind: BufferViewKind,
}

/// Cross-rank synchronization channel declaration (`PeerMailbox` or `sm_90a` `MulticastCounter`).
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct SyncChannelContract {
    pub channel_id: u32,
    pub max_ctas: u32,
    pub uses_multicast: bool,
}

/// Shared-memory region declaration (static array or canonical `.extern .shared` dynamic slab).
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct SharedRegionContract {
    pub region_id: u32,
    pub size_bytes: u32,
    pub align_bytes: u32,
    pub is_dynamic: bool,
}

/// Certified `CUtensorMap` descriptor contract projected from `LaunchBinding.tensor_maps` (rank 1..=5,
/// innermost axis 0 first).
#[derive(PartialEq, Eq, Debug)]
pub struct TensorMapContract {
    pub map_id: u32,
    pub buf_id: u32,
    pub elem_bytes: u32,
    pub dims: Vec<LinearExpr>,
    pub box_dims: Vec<u32>,
    pub elem_strides: Vec<u32>,
    /// Exact tile byte volume (`prod_d(ceil(box_dims[d] / elem_strides[d])) * elem_bytes`).
    pub tile_bytes: u32,
    pub swizzle: SwizzleKind,
    pub oob_zero_fill: bool,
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
    pub entry_params: Vec<EntryParamContract>,
    pub shared_regions: Vec<SharedRegionContract>,
    pub tensor_maps: Vec<TensorMapContract>,
    /// Canonical `WarpgroupUniform` CTA warpgroup index (`0 .. block_threads / 128`) variable ID, if bound.
    pub warpgroup_id_var: Option<u32>,
    /// Canonical `WarpUniform` CTA warp index (`0 .. block_threads / 32`) variable ID, if bound.
    pub warp_id_var: Option<u32>,
    /// Optional multi-GPU SPMD group size expression (`>= 2`) for symmetric/peer communication kernels.
    pub world_size: Option<LinearExpr>,
    /// Canonical `CtaUniform` rank index (`0 .. world_size`) variable ID, if bound.
    pub rank_var: Option<u32>,
    /// Declared cross-rank `.sys` synchronization channels (`PeerMailbox` or `MulticastCounter`).
    pub sync_channels: Vec<SyncChannelContract>,
}

/// Global store transport mode for unified DRF, proxy-alias, and async remote write tracking.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum GlobalStoreMode {
    Unicast,
    Multicast,
    AsyncRemotePut,
}

/// Canonical cross-rank `.sys` barrier arrival/wait protocol kind.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum CrossRankSyncKind {
    WarpParallelMailbox,
    ElectedMulticastCounter,
}

/// Global operand span for TMA linear (`cp.async.bulk`) or tiled (`cp.async.bulk.tensor`) transfers.
#[derive(PartialEq, Eq, Debug)]
pub enum TmaGlobalSpan {
    Linear {
        buf_id: u32,
        /// Innermost coordinate `coords[0]` first (`[col]` for 1D, `[col, row]` for 2D, N-D).
        coords: Vec<LinearExpr>,
        width_elems: u32,
        addr_width: AddrWidth,
        transfer_bytes: u32,
    },
    TensorMap {
        map_id: u32,
        /// Rank `1..=5`, innermost coordinate `coords[0]` first.
        coords: Vec<LinearExpr>,
    },
}

/// Canonical `sm_120`/`sm_120a` PTX instruction primitives checked directly by `verikernel-core`.
#[derive(PartialEq, Eq, Debug)]
pub enum CoreInst {
    /// Unified N-D global load (innermost axis `0` first).
    GlobalLoad {
        buf_id: u32,
        coords: Vec<LinearExpr>,
        width_elems: u32,
        addr_width: AddrWidth,
        cache_hint: CacheHint,
        is_multimem_reduce: bool,
        is_cross_rank: bool,
    },
    /// Unified N-D global store or commutative atomic (innermost axis `0` first).
    GlobalStore {
        buf_id: u32,
        coords: Vec<LinearExpr>,
        width_elems: u32,
        addr_width: AddrWidth,
        atomic: Option<(AtomicOp, AtomicScope)>,
        /// Optional slot-index expression checked non-zero for `null_slot_protected` buffers.
        slot_expr: Option<LinearExpr>,
        store_mode: GlobalStoreMode,
        is_cross_rank: bool,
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
    SharedAtomic { region_id: u32, op: AtomicOp, byte_offset: LinearExpr, width_bytes: u32 },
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
        src_coords: Vec<LinearExpr>,
        width_elems: u32,
        addr_width: AddrWidth,
        /// Optional valid-source predicate from 4-operand `cp.async ..., src_size` zero-fill.
        src_guard: Option<LinearCmp>,
        dst_region_id: u32,
        dst_byte_offset: LinearExpr,
        dst_width_bytes: u32,
        dst_swizzle: SwizzleKind,
        dst_swizzle_row: Option<LinearExpr>,
    },
    CpAsyncCommit,
    CpAsyncWaitGroup { max_pending: u32 },
    TmaLoad {
        span: TmaGlobalSpan,
        dst_region_id: u32,
        dst_byte_offset: LinearExpr,
        mb_id: u32,
        is_cluster: bool,
        dest_rank: Option<LinearExpr>,
        multicast_mask: Option<u32>,
    },
    TmaStore { span: TmaGlobalSpan, src_region_id: u32, src_byte_offset: LinearExpr },
    BulkCommit,
    BulkWaitGroup { max_pending: u32, read_only: bool },
    FenceProxyAsyncShared,
    FenceProxyAlias,
    RemotePutWait,
    /// Auxiliary table load (peer pointer table, sync mailbox peer table, or persistent step
    /// epoch array) whose 1D index must satisfy `0 <= index < len` under active path guards.
    AuxTableLoad { table_id: u32, index: LinearExpr, len: LinearExpr },
    CrossRankArrive {
        channel_id: u32,
        sync_kind: CrossRankSyncKind,
        cta_coord: LinearExpr,
        scope: AtomicScope,
        is_release: bool,
        epoch_step: u32,
        active_lanes: Option<LinearExpr>,
        lane_var_id: Option<u32>,
    },
    CrossRankWait {
        channel_id: u32,
        sync_kind: CrossRankSyncKind,
        cta_coord: LinearExpr,
        scope: AtomicScope,
        is_acquire: bool,
        epoch_step: u32,
        active_lanes: Option<LinearExpr>,
        lane_var_id: Option<u32>,
    },
    StepEpochCommit { channel_id: u32, cta_coord: LinearExpr, epoch_step: u32 },
    BarSync,
    NamedBarSync { bar_id: u32, thread_count: u32 },
    NamedBarArrive { bar_id: u32, thread_count: u32 },
    SetMaxNReg { regs: u32, is_inc: bool },
    ClusterBarrierArrive,
    ClusterBarrierWait,
    MbarrierInit {
        mb_id: u32,
        region_id: u32,
        byte_offset: LinearExpr,
        span_bytes: u32,
        expected_arrivals: u32,
    },
    MbarrierInitFence,
    MbarrierArrive { mb_id: u32, count: u32 },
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
    StMatrix {
        region_id: u32,
        byte_offset: LinearExpr,
        width_bytes: u32,
        membermask: u32,
        active_lanes_mask: u32,
        swizzle: SwizzleKind,
        swizzle_row: Option<LinearExpr>,
        tile_rows: u32,
        row_bytes: u32,
    },
    MmaSync {
        kind: MmaKind,
        membermask: u32,
        active_lanes_mask: u32,
        acc_dtype: DType,
        sfa_row_expr: LinearExpr,
        sfb_col_expr: LinearExpr,
    },
    WgmmaFence,
    WgmmaMmaAsync {
        wgmma_kind: WgmmaKind,
        acc_dtype: DType,
        op_a: WgmmaOperandA,
        b_region_id: u32,
        b_byte_offset: LinearExpr,
        b_width_bytes: u32,
        b_swizzle: SwizzleKind,
        b_swizzle_row: Option<LinearExpr>,
    },
    WgmmaCommitGroup,
    WgmmaWaitGroup { max_pending: u32 },
    GridDepWait,
    ClusterRankCheck { target_rank: LinearExpr },
    /// 1D 32-bit coordinate non-overflow check emitted when widening a 32-bit coordinate into 64-bit pointer arithmetic.
    Int32Check { check_expr: LinearExpr, signed: bool },
    /// Fail-closed markers lowered from disallowed PTX instructions.
    ForbiddenTcgen05,
    ForbiddenSm100aTma,
    ForbiddenDynamicAlloca,
    ForbiddenGenericPointer,
    Return,
}

/// Normalized linear induction and continuation-bound witness for a canonical `CoreStmt::Loop`.
///
/// Represents a loop whose primary unconditionally-updated integer induction variable `iv_var_id`
/// starts at `init`, advances by `iv_next = iv + step` on every iteration, continues only while
/// `iv_coeff * iv <op> bound` holds (`iv_coeff > 0`, `op != Eq`), and stays within PTX arithmetic
/// representation bounds `[min_repr, max_repr]` without integer wraparound.
#[derive(PartialEq, Eq, Debug)]
pub struct LoopBound {
    pub iv_var_id: u32,
    pub iv_scope: VarScope,
    pub iv_coeff: i64,
    pub op: CmpOp,
    pub bound: LinearExpr,
    pub init: LinearExpr,
    pub step: i64,
    pub min_repr: i64,
    pub max_repr: i64,
    /// Optional certified body-entry guard valid on every executed trip `0..=exit_trip` (especially
    /// for `LoopKind::DoWhile`, where the raw latch condition is false on the final iteration).
    pub body_guard: Option<LinearCmp>,
    /// Optional 2-stage `0/1` toggle variable flipped once per iteration for back-edge async shifts.
    pub toggle_var_id: Option<u32>,
    /// Optional N-stage (`N in 2..=4`) ring-buffer stage variable back-edge renames `(cur_var_id, prev_var_id)`.
    pub stage_var_shifts: Vec<(u32, u32)>,
}

pub open spec fn loop_bound_eq(a: LoopBound, b: LoopBound) -> bool {
    a.iv_var_id == b.iv_var_id && a.iv_scope == b.iv_scope && a.iv_coeff == b.iv_coeff && a.op
        == b.op && linear_expr_eq(a.bound, b.bound) && linear_expr_eq(a.init, b.init) && a.step
        == b.step && a.min_repr == b.min_repr && a.max_repr == b.max_repr && opt_linear_cmp_eq(
        a.body_guard,
        b.body_guard,
    ) && a.toggle_var_id == b.toggle_var_id && a.stage_var_shifts@ =~= b.stage_var_shifts@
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
            iv_scope: self.iv_scope,
            iv_coeff: self.iv_coeff,
            op: self.op,
            bound: self.bound.duplicate(),
            init: self.init.duplicate(),
            step: self.step,
            min_repr: self.min_repr,
            max_repr: self.max_repr,
            body_guard: dup_opt_linear_cmp(&self.body_guard),
            toggle_var_id: self.toggle_var_id,
            stage_var_shifts: dup_u32_pairs(&self.stage_var_shifts),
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

pub open spec fn shared_write_spec_eq(a: SharedWriteSpec, b: SharedWriteSpec) -> bool {
    a.site_id == b.site_id && linear_expr_eq(a.byte_offset, b.byte_offset) && a.width_bytes
        == b.width_bytes && a.swizzle == b.swizzle && opt_linear_expr_eq(
        a.swizzle_row,
        b.swizzle_row,
    ) && guards_eq(a.guards@, b.guards@) && a.is_cluster == b.is_cluster && opt_linear_expr_eq(
        a.dest_rank,
        b.dest_rank,
    )
}

impl SharedWriteSpec {
    pub fn duplicate(&self) -> (res: Self)
        ensures
            shared_write_spec_eq(res, *self),
    {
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
    Loop {
        site_id: u32,
        loop_kind: LoopKind,
        cond: BranchCond,
        bound: Option<LoopBound>,
        body: Vec<CoreStmt>,
    },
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
    ForbiddenSm100aTmaOnSm120,
    BlockScaledMmaRequiresSm120a,
    UnsafeL2CacheHintPreCuda134,
    ForbiddenDynamicAlloca,
    GenericPointerAmbiguity,
    SharedMemoryExceedsLimit,
    UnknownSharedRegion,
    UnknownTensorMap,
    InvalidTmaDescriptor,
    ClusterExceedsPortableLimit,
    PdlReadBeforeWait,
    UnknownBufferParam,
    DuplicateBufferId,
    WritableBufferAlias,
    ReadOnlyBufferWrite,
    IncompatibleGlobalView,
    MissingNullSlotExpression,
    InvalidSwizzleGeometry,
    BarrierDivergence,
    ElectOneRequiresUniformContext,
    ElectOneLeaksCpAsync,
    TmaRequiresElectOne,
    MissingAsyncProxyFence,
    BulkGroupIssuerMismatch,
    BulkAsyncUnbalancedOnExit,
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
    MbarrierArriveBeforeWgmmaWait,
    SharedMemoryUninitializedRead,
    LoopStateNotInductive,
    LoopTerminationUnproved,
    InvalidMmaAccumulatorDtype,
    WgmmaRequiresSm90a,
    WgmmaMissingFence,
    WgmmaUnbalancedOnExit,
    TmaMulticastRequiresSm90aCluster,
    InvalidNamedBarrier,
    InvalidSetMaxNReg,
    MixedPeerAndMulticastViews,
    MultimemRequiresSm90a,
    MultimemRequiresMulticastView,
    CrossRankSyncRequiresSysReleaseAcquire,
    CrossRankBarrierDivergence,
    CrossRankBarrierMissingPreCtaSync,
    CrossRankBarrierMissingPostCtaSync,
    CrossRankEpochAlias,
    MissingOrMismatchedEpochCommit,
    UnsynchronizedCrossRankAccessOnEntry,
    UnsynchronizedCrossRankAccessOnExit,
    MissingProxyAliasFence,
    UnflushedAsyncRemoteWrite,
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
    GlobalInBounds {
        site_id: u32,
        buf_id: u32,
        dims: Vec<LinearExpr>,
        coords: Vec<LinearExpr>,
        box_dims: Vec<u32>,
        elem_strides: Vec<u32>,
        guards: Vec<LinearCmp>,
    },
    U32OffsetNoOverflow {
        site_id: u32,
        buf_id: u32,
        coords: Vec<LinearExpr>,
        dims: Vec<LinearExpr>,
        width_elems: u32,
        elem_bytes: u32,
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
    SharedAccessDisjoint {
        site_id: u32,
        hazard: SharedHazardKind,
        region_id: u32,
        byte_offset: LinearExpr,
        width_bytes: u32,
        swizzle: SwizzleKind,
        swizzle_row: Option<LinearExpr>,
        guards: Vec<LinearCmp>,
        other_site_id: u32,
        other_byte_offset: LinearExpr,
        other_width_bytes: u32,
        other_swizzle: SwizzleKind,
        other_swizzle_row: Option<LinearExpr>,
        other_guards: Vec<LinearCmp>,
        is_cluster: bool,
        require_distinct_threads: bool,
        atomic_same_addr_ok: bool,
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
        dims: Vec<LinearExpr>,
        coords: Vec<LinearExpr>,
        box_dims: Vec<u32>,
        elem_strides: Vec<u32>,
        guards: Vec<LinearCmp>,
        other_site_id: u32,
        other_coords: Vec<LinearExpr>,
        other_box_dims: Vec<u32>,
        other_elem_strides: Vec<u32>,
        other_guards: Vec<LinearCmp>,
        is_waw: bool,
        require_distinct_threads: bool,
        require_distinct_ctas: bool,
        broadcast_rank_axis: bool,
        other_broadcast_rank_axis: bool,
        atomic_same_addr_scope: Option<AtomicScope>,
    },
    ClusterRankInBounds {
        site_id: u32,
        dest_rank: LinearExpr,
        cluster_ctas: u32,
        guards: Vec<LinearCmp>,
    },
    Int32NoOverflow { site_id: u32, expr: LinearExpr, signed: bool, guards: Vec<LinearCmp> },
    TmaAligned { site_id: u32, expr: LinearExpr, align_bytes: u32, guards: Vec<LinearCmp> },
    LoopTerminates { site_id: u32, loop_kind: LoopKind, bound: LoopBound, guards: Vec<LinearCmp> },
    ElectOneUnique { site_id: u32, guard: LinearCmp, guards: Vec<LinearCmp> },
    MmaScaleMapping {
        site_id: u32,
        kind: MmaKind,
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
            MmaKind::M16N8K16Bf16 | MmaKind::M16N8K16F16 | MmaKind::M16N8K32Fp8 { .. } => false,
        }
    }
}

} // verus!
