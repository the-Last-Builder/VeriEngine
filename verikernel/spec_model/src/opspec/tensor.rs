//! Finite row-major shapes, exact extent evaluation, checked linear indexing and bit tensors.
use super::*;

verus! {

pub type Shape = Seq<int>;

pub type Dims = Seq<int>;

pub open spec fn extent(e: Extent, dim_env: spec_fn(u32) -> int) -> int
    decreases e,
{
    match e {
        Extent::Const { val } => val as int,
        Extent::Dim { dim_id } => dim_env(dim_id),
        Extent::Div { dim_id, divisor } => {
            let x = dim_env(dim_id);
            let d = divisor as int;
            if d > 0 && x >= 0 && x % d == 0 {
                x / d
            } else {
                -1
            }
        },
        Extent::Cdiv { dim_id, divisor } => {
            let x = dim_env(dim_id);
            let d = divisor as int;
            if d > 0 && x >= 0 {
                (x + d - 1) / d
            } else {
                -1
            }
        },
        Extent::CeilDiv(a, divisor) => {
            let n = extent(*a, dim_env);
            let d = divisor as int;
            if n >= 0 && d > 0 {
                (n + d - 1) / d
            } else {
                -1
            }
        },
        Extent::Add(a, b) => {
            let x = extent(*a, dim_env);
            let y = extent(*b, dim_env);
            if x >= 0 && y >= 0 {
                x + y
            } else {
                -1
            }
        },
        Extent::Mul(a, b) => {
            let x = extent(*a, dim_env);
            let y = extent(*b, dim_env);
            if x >= 0 && y >= 0 {
                x * y
            } else {
                -1
            }
        },
    }
}

pub open spec fn dim_divisible_by(b: DimBound, divisor: u64) -> bool {
    if divisor == 0 {
        false
    } else {
        (b.min == b.max && b.min % divisor == 0) || b.multiple_of % divisor == 0
    }
}

/// Structural extent well-formedness: referenced dimensions exist, divisors are positive, and
/// exact division is guaranteed by the referenced dimension's equality or divisibility bound.
pub open spec fn extent_well_formed(dims: Seq<DimBound>, e: Extent) -> bool
    decreases e,
{
    match e {
        Extent::Const { val: _ } => true,
        Extent::Dim { dim_id } => dim_id < dims.len(),
        Extent::Div { dim_id, divisor } => dim_id < dims.len() && dim_divisible_by(
            dims[dim_id as int],
            divisor,
        ),
        Extent::Cdiv { dim_id, divisor } => dim_id < dims.len() && divisor > 0,
        Extent::CeilDiv(a, divisor) => divisor > 0 && extent_well_formed(dims, *a),
        Extent::Add(a, b) => extent_well_formed(dims, *a) && extent_well_formed(dims, *b),
        Extent::Mul(a, b) => extent_well_formed(dims, *a) && extent_well_formed(dims, *b),
    }
}

pub open spec fn shape_well_formed(dims: Seq<DimBound>, es: Seq<Extent>) -> bool {
    forall|i: int| 0 <= i < es.len() ==> extent_well_formed(dims, #[trigger] es[i])
}

pub open spec fn shape(es: Seq<Extent>, dim_env: spec_fn(u32) -> int) -> Shape {
    Seq::new(es.len(), |i: int| extent(es[i], dim_env))
}

pub open spec fn positive(s: Shape) -> bool {
    forall|i: int| 0 <= i < s.len() ==> #[trigger] s[i] > 0
}

pub open spec fn inside(s: Shape, p: Shape) -> bool {
    s.len() == p.len() && forall|i: int| 0 <= i < s.len() ==> 0 <= #[trigger] p[i] < s[i]
}

pub open spec fn size(s: Shape) -> nat
    decreases s.len(),
{
    if s.len() == 0 {
        1
    } else {
        (s[0] as nat) * size(s.skip(1))
    }
}

pub open spec fn offset(s: Shape, p: Shape) -> int
    decreases s.len(),
{
    if s.len() == 0 {
        0
    } else {
        p[0] * size(s.skip(1)) + offset(s.skip(1), p.skip(1))
    }
}

pub open spec fn coord(s: Shape, i: int) -> Shape {
    Seq::new(s.len(), |j: int| (i / size(s.skip(j + 1)) as int) % s[j])
}

/// Row-major finite tensor of exact storage bit patterns. Undefined tensors read as `-1`.
pub ghost struct BitTensor {
    pub dims: Shape,
    pub at: spec_fn(Shape) -> int,
    pub defined: bool,
}

pub open spec fn bit_tensor(s: Shape, ok: bool, f: spec_fn(Shape) -> int) -> BitTensor {
    BitTensor { dims: s, at: f, defined: ok && positive(s) }
}

impl BitTensor {
    pub open spec fn get(self, p: Shape) -> int {
        if self.defined && inside(self.dims, p) {
            (self.at)(p)
        } else {
            -1
        }
    }
}

} // verus!
