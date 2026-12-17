//! Auxiliary domains for affine reasoning, loop bounds and warpgroup shapes.
use vstd::prelude::*;

verus! {

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum CheckDomain {
    Contract,
    Memory,
    Sync,
    Functional,
    Numerics,
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum VarScope {
    WorldUniform,
    CtaUniform,
    WarpgroupUniform,
    WarpUniform,
    ThreadLocal,
}

impl VarScope {
    pub open spec fn spec_is_cta_uniform(self) -> bool {
        matches!(self, VarScope::WorldUniform | VarScope::CtaUniform)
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

/// Canonical natural loop evaluation shape.
#[cfg(verus_only)]
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum LoopKind {
    /// Pre-tested `while` loop (`0+` trips).
    While,
    /// Bottom-tested `do-while` loop (`1+` trips).
    DoWhile,
}

/// Input operand format family for Hopper (`sm_90a`) warpgroup `wgmma.mma_async`.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum WgmmaInputKind {
    Bf16,
}

/// Hopper (`sm_90a`) warpgroup MMA instruction shape (`m64nNk16`) and operand precision.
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
}

} // verus!
