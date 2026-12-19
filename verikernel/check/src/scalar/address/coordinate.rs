//! Exact unsigned affine indices over the two varying coordinates of a scalar grid.
//! Coefficient arithmetic is checked separately from the consumer's register width.
use crate::model_proofs::geometry::core::*;
use verikernel_model::geometry::*;
use verikernel_model::ir::SpecialReg;
use verikernel_model::launch::{CoreLaunch, DimExpr};
use verikernel_model::operational::*;
use vstd::arithmetic::mul::*;
use vstd::prelude::*;

verus! {

/// A fixed pair of coefficients avoids allocating a term list for every register.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Index {
    pub cta: u64,
    pub tid: u64,
    pub bias: u64,
}

impl Index {
    pub open spec fn eval(&self, c: ThreadCoords) -> int {
        c.cta_x as int * self.cta as int + c.tid_x as int * self.tid as int + self.bias as int
    }

    pub fn constant(value: u32) -> (out: Self)
        ensures
            forall|c: ThreadCoords| #[trigger] out.eval(c) == value,
    {
        Self { cta: 0, tid: 0, bias: value as u64 }
    }

    pub fn special(reg: SpecialReg) -> (out: Option<Self>)
        ensures
            out is Some <==> matches!(reg, SpecialReg::TidX | SpecialReg::CtaIdX),
            out is Some ==> forall|c: ThreadCoords| #[trigger]
                (out->Some_0).eval(c) == spec_read_special(c, reg),
    {
        match reg {
            SpecialReg::TidX => Some(Self { cta: 0, tid: 1, bias: 0 }),
            SpecialReg::CtaIdX => Some(Self { cta: 1, tid: 0, bias: 0 }),
            _ => None,
        }
    }

    pub fn add(&self, b: &Self) -> (out: Option<Self>)
        ensures
            out is Some ==> forall|c: ThreadCoords| #[trigger]
                (out->Some_0).eval(c) == self.eval(c) + b.eval(c),
    {
        let sum = Self {
            cta: self.cta.checked_add(b.cta)?,
            tid: self.tid.checked_add(b.tid)?,
            bias: self.bias.checked_add(b.bias)?,
        };
        assert forall|c: ThreadCoords| #[trigger] sum.eval(c) == self.eval(c) + b.eval(c) by {
            lemma_mul_is_distributive_add(c.cta_x as int, self.cta as int, b.cta as int);
            lemma_mul_is_distributive_add(c.tid_x as int, self.tid as int, b.tid as int);
        }
        Some(sum)
    }

    pub fn scale(&self, k: u32) -> (out: Option<Self>)
        ensures
            out is Some ==> forall|c: ThreadCoords| #[trigger]
                (out->Some_0).eval(c) == self.eval(c) * k as int,
    {
        let product = Self {
            cta: self.cta.checked_mul(k as u64)?,
            tid: self.tid.checked_mul(k as u64)?,
            bias: self.bias.checked_mul(k as u64)?,
        };
        assert forall|c: ThreadCoords| #[trigger] product.eval(c) == self.eval(c) * k as int by {
            let x = c.cta_x as int * self.cta as int;
            let y = c.tid_x as int * self.tid as int;
            lemma_mul_is_associative(c.cta_x as int, self.cta as int, k as int);
            lemma_mul_is_associative(c.tid_x as int, self.tid as int, k as int);
            lemma_mul_is_distributive_add_other_way(k as int, x, y);
            lemma_mul_is_distributive_add_other_way(k as int, x + y, self.bias as int);
        }
        Some(product)
    }

    // Nonnegative coefficients attain their joint maximum at the last thread.
    fn maximum(&self, l: &CoreLaunch) -> (out: Option<u64>)
        ensures
            grid_geometry(l) && out is Some ==> out->Some_0 == (grid_ctas(l) - 1) * self.cta as int
                + (l.block[0] - 1) * self.tid as int + self.bias as int,
    {
        let DimExpr::Const { val } = l.grid[0] else { return None };
        let x = val.checked_sub(1)?.checked_mul(self.cta)?;
        let y = (l.block[0] as u64).checked_sub(1)?.checked_mul(self.tid)?;
        x.checked_add(y)?.checked_add(self.bias)
    }

    /// Check an exclusive limit before relying on an unwrapped register value.
    pub fn within(&self, l: &CoreLaunch, limit: u64) -> (ok: bool)
        ensures
            ok && grid_geometry(l) ==> forall|t: nat|
                t < grid_threads(l) ==> 0 <= #[trigger] self.eval(thread_coords(l, t)) < limit,
    {
        let Some(max) = self.maximum(l) else { return false };
        assert forall|t: nat| grid_geometry(l) && t < grid_threads(l) implies 0
            <= #[trigger] self.eval(thread_coords(l, t)) <= max by {
            lemma_thread_coords(l, t);
            let c = thread_coords(l, t);
            lemma_mul_inequality(0, c.cta_x as int, self.cta as int);
            lemma_mul_inequality(0, c.tid_x as int, self.tid as int);
            lemma_mul_inequality(c.cta_x as int, grid_ctas(l) - 1, self.cta as int);
            lemma_mul_inequality(c.tid_x as int, l.block[0] - 1, self.tid as int);
        }
        max < limit
    }

    /// A coefficient is immaterial only if its coordinate is always zero.
    pub fn linear(&self, l: &CoreLaunch, stride: u32) -> (ok: bool)
        ensures
            ok && grid_geometry(l) ==> forall|t: nat|
                t < grid_threads(l) ==> #[trigger] self.eval(thread_coords(l, t)) == t as int
                    * stride as int,
    {
        proof {
            lemma_mul_inequality(l.block[0] as int, u32::MAX as int, stride as int);
        }
        let step = l.block[0] as u64 * stride as u64;
        if self.bias != 0 || (self.tid != stride as u64 && l.block[0] != 1) || (self.cta != step
            && !matches!(l.grid[0], DimExpr::Const { val: 1 })) {
            return false;
        }
        assert forall|t: nat| grid_geometry(l) && t < grid_threads(l) implies #[trigger] self.eval(
            thread_coords(l, t),
        ) == t as int * stride as int by {
            lemma_thread_coords(l, t);
            let c = thread_coords(l, t);
            let block = l.block[0] as int;
            if self.cta != step {
                assert(c.cta_x == 0);
                lemma_mul_basics(self.cta as int);
                lemma_mul_basics(step as int);
            }
            if self.tid != stride {
                assert(c.tid_x == 0);
                lemma_mul_basics(self.tid as int);
                lemma_mul_basics(stride as int);
            }
            assert(c.cta_x as int * self.cta as int == c.cta_x as int * step as int);
            assert(c.tid_x as int * self.tid as int == c.tid_x as int * stride as int);
            lemma_mul_is_associative(c.cta_x as int, block, stride as int);
            lemma_mul_is_distributive_add_other_way(
                stride as int,
                c.cta_x as int * block,
                c.tid_x as int,
            );
        }
        true
    }

    /// Return the exact constant if this index does not vary across threads or CTAs.
    pub fn constant_value(&self) -> (out: Option<u32>)
        ensures
            out is Some ==> forall|c: ThreadCoords| #[trigger] self.eval(c) == out->Some_0 as int,
    {
        if self.cta == 0 && self.tid == 0 && self.bias <= u32::MAX as u64 {
            proof {
                assert forall|c: ThreadCoords| #[trigger] self.eval(c) == self.bias as int by {
                    lemma_mul_basics(c.cta_x as int);
                    lemma_mul_basics(c.tid_x as int);
                }
            }
            Some(self.bias as u32)
        } else {
            None
        }
    }

    pub fn constant_u64(value: u64) -> (out: Self)
        ensures
            forall|c: ThreadCoords| #[trigger] out.eval(c) == value as int,
    {
        let out = Self { cta: 0, tid: 0, bias: value };
        proof {
            assert forall|c: ThreadCoords| #[trigger] out.eval(c) == value as int by {
                lemma_mul_basics(c.cta_x as int);
                lemma_mul_basics(c.tid_x as int);
            }
        }
        out
    }

    /// Factor a byte offset as `(scale * t + bias) * elem_bytes` across the full
    /// grid `t < grid_threads(l)`, verifying every element index is below `limit_elems`
    /// and fits in `u32`.
    pub fn affine_elements(&self, l: &CoreLaunch, elem_bytes: u64, limit_elems: u64) -> (out:
        Option<(u32, u32)>)
        ensures
            out is Some && grid_geometry(l) && elem_bytes > 0 ==> {
                let (scale, bias) = out->Some_0;
                &&& (scale as int * (grid_threads(l) - 1) + bias as int) < limit_elems
                &&& (scale as int * (grid_threads(l) - 1) + bias as int) <= u32::MAX
                &&& forall|t: nat|
                    t < grid_threads(l) ==> #[trigger] self.eval(thread_coords(l, t)) == (
                    scale as int * t as int + bias as int) * elem_bytes as int
            },
    {
        if elem_bytes == 0 || limit_elems == 0 {
            return None;
        }
        let DimExpr::Const { val: ctas } = l.grid[0] else { return None };
        let block = l.block[0] as u64;
        if ctas == 0 || block == 0 {
            return None;
        }
        let total = ctas.checked_mul(block)?;
        let last_t = total.checked_sub(1)?;
        if self.bias % elem_bytes != 0 {
            return None;
        }
        let bias64 = self.bias / elem_bytes;
        if bias64 > u32::MAX as u64 {
            return None;
        }
        let scale_bytes = if block > 1 {
            self.tid
        } else if ctas > 1 {
            self.cta
        } else {
            0u64
        };
        if scale_bytes > u32::MAX as u64 || scale_bytes % elem_bytes != 0 {
            return None;
        }
        let scale64 = scale_bytes / elem_bytes;
        if scale64 > u32::MAX as u64 {
            return None;
        }
        let linear_part = Self { cta: self.cta, tid: self.tid, bias: 0 };
        if !linear_part.linear(l, scale_bytes as u32) {
            return None;
        }
        let max_idx = last_t.checked_mul(scale64)?.checked_add(bias64)?;
        if max_idx >= limit_elems || max_idx > u32::MAX as u64 {
            return None;
        }
        let scale = scale64 as u32;
        let bias = bias64 as u32;
        proof {
            if grid_geometry(l) {
                lemma_grid_threads(l);
                assert(total == grid_threads(l));
                lemma_mul_is_commutative(last_t as int, scale as int);
                assert(scale as int * (grid_threads(l) - 1) + bias as int == max_idx as int);
            }
            assert forall|t: nat|
                grid_geometry(l) && t < grid_threads(l) implies #[trigger] self.eval(
                thread_coords(l, t),
            ) == (scale as int * t as int + bias as int) * elem_bytes as int by {
                lemma_grid_threads(l);
                vstd::arithmetic::div_mod::lemma_fundamental_div_mod(
                    self.bias as int,
                    elem_bytes as int,
                );
                vstd::arithmetic::div_mod::lemma_fundamental_div_mod(
                    scale_bytes as int,
                    elem_bytes as int,
                );
                lemma_mul_is_commutative(elem_bytes as int, bias as int);
                lemma_mul_is_commutative(elem_bytes as int, scale as int);
                let c = thread_coords(l, t);
                assert(linear_part.eval(c) == t as int * scale_bytes as int);
                assert(self.eval(c) == linear_part.eval(c) + self.bias as int);
                assert(scale_bytes as int == scale as int * elem_bytes as int);
                assert(self.bias as int == bias as int * elem_bytes as int);
                assert(self.eval(c) == (scale as int * t as int + bias as int) * elem_bytes as int)
                    by (nonlinear_arith)
                    requires
                        self.eval(c) == t as int * scale_bytes as int + self.bias as int,
                        scale_bytes as int == scale as int * elem_bytes as int,
                        self.bias as int == bias as int * elem_bytes as int,
                ;
            }
        }
        Some((scale, bias))
    }
}

// In a partial warp, the next CTA must not alias the preceding tail. A range
// check alone cannot distinguish these two byte displacements.
proof fn example_partial_warp(l: &CoreLaunch) {
    let one = DimExpr::Const { val: 1 };
    let grid = CoreLaunch { grid: [DimExpr::Const { val: 2 }, one, one], block: [33, 1, 1], ..*l };
    assert(grid_geometry(&grid) && grid_threads(&grid) == 66);
    let tail = thread_coords(&grid, 32);
    let next = thread_coords(&grid, 33);
    let exact = Index { cta: 132, tid: 4, bias: 0 };
    let short = Index { cta: 128, tid: 4, bias: 0 };
    assert(exact.eval(tail) == 128 && exact.eval(next) == 132);
    assert(short.eval(tail) == short.eval(next) == 128);
    assert(exact.eval(thread_coords(&grid, 65)) == 260);
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use verikernel_model::launch::TargetArch;

    fn launch(ctas: u64, block: u32) -> CoreLaunch {
        let one = DimExpr::Const { val: 1 };
        CoreLaunch {
            entry_name: b"k".to_vec(),
            target_arch: TargetArch::Sm90a,
            grid: [DimExpr::Const { val: ctas }, one, one],
            block: [block, 1, 1],
            static_smem_bytes: 0,
            dynamic_smem_bytes: 0,
            max_smem_limit: 0,
            maxnreg: None,
            params: vec![],
            tensor_maps: vec![],
            shared_regions: vec![],
        }
    }

    #[test]
    fn range_does_not_establish_stride_across_partial_warps() {
        let l = launch(2, 33);
        let tid = Index::special(SpecialReg::TidX).unwrap();
        let cta = Index::special(SpecialReg::CtaIdX).unwrap();
        let index = |step| cta.scale(step).unwrap().add(&tid).unwrap();
        let exact = index(33).scale(4).unwrap();
        assert!(exact.linear(&l, 4));
        assert!(exact.within(&l, 261));
        assert!(!exact.within(&l, 260));
        assert!(!exact.linear(&l, 1));
        let short = index(32).scale(4).unwrap();
        assert!(short.within(&l, 261));
        assert!(!short.linear(&l, 4));
        let shifted = exact.add(&Index::constant(3)).unwrap();
        assert!(shifted.within(&l, 264));
        assert!(!shifted.within(&l, 263));
        assert!(!shifted.linear(&l, 4));
        assert!(Index::special(SpecialReg::LaneId).is_none());
    }

    #[test]
    fn no_wrapping_in_coefficients_or_range_checks() {
        let cta = Index::special(SpecialReg::CtaIdX).unwrap();
        let big = cta.scale(u32::MAX).unwrap().scale(u32::MAX).unwrap();
        assert!(big.scale(2).is_none());
        assert!(big.add(&big).is_none());
        assert!(big.within(&launch(2, 33), u64::MAX));
        assert!(!big.within(&launch(3, 33), u64::MAX));
        let tid = Index::special(SpecialReg::TidX).unwrap();
        let index = cta.scale(32).unwrap().add(&tid).unwrap();
        assert!(index.within(&launch(134_217_728, 32), 1 << 32));
        assert!(!index.within(&launch(134_217_729, 32), 1 << 32));
    }

    #[test]
    fn singleton_axes_and_zero_stride() {
        let tid = Index::special(SpecialReg::TidX).unwrap();
        assert!(tid.linear(&launch(1, 33), 1));
        assert!(!tid.linear(&launch(2, 33), 1));
        let cta = Index::special(SpecialReg::CtaIdX).unwrap();
        assert!(cta.linear(&launch(2, 1), 1));
        let zero = cta.scale(0).unwrap();
        assert!(zero.linear(&launch(2, 33), 0));
        assert!(!zero.within(&launch(2, 33), 0));
    }
}
