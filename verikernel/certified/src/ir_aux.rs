//! Auxiliary domains for affine reasoning and loop bounds.
use vstd::prelude::*;

verus! {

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

} // verus!
