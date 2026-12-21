//! Operand ranges and per-result absolute tolerances are part of the
//! operator contract. Both page ranges have at least one eligible token.
use super::layout::*;
use crate::tiled::tail_gemm::grid::*;

use verimath_model::opspec::{Mode, ToleranceScale};
use verimath_model::{CoreDy, CoreValueRange};

verus! {

#[derive(Clone,Copy)]
pub enum Stage {
    Direct(u64),
    Parts,
    Merge,
    Reference,
}

impl Stage {
    pub open spec fn inputs(self) -> int {
        if self is Merge {
            3
        } else {
            5
        }
    }

    pub open spec fn outputs(self) -> int {
        if self is Parts {
            3
        } else {
            1
        }
    }

    pub open spec fn count(self) -> int {
        self.inputs() + self.outputs()
    }

    pub open spec fn min_keys(self) -> i128 {
        match self {
            Stage::Direct(rows) => rows as i128,
            _ => 2687,
        }
    }

    pub open spec fn error(self, b: int) -> i64 {
        match self {
            Stage::Direct(_) => -6i64,
            Stage::Merge => -5i64,
            Stage::Parts => if b == 6 {
                -12i64
            } else {
                2i64
            },
            Stage::Reference => -4i64,
        }
    }

    pub open spec fn layout(self, b: int) -> Layout {
        if self is Merge {
            if b == 0 {
                Layout::Partial
            } else if b == 3 {
                Layout::Query
            } else {
                Layout::Stats
            }
        } else if b == 0 {
            Layout::Query
        } else if b == 1 || b == 2 {
            Layout::Block
        } else if b == 3 {
            Layout::Table
        } else if b == 4 {
            Layout::Lengths
        } else if !(self is Parts) {
            Layout::Query
        } else if b == 5 {
            Layout::Partial
        } else {
            Layout::Stats
        }
    }

    pub open spec fn declares(self, s: &OpSpec) -> bool {
        let d = &s.domain;
        let sc = d.scalars@[0];
        let dim = d.dims@[0];
        &&& d.dims@.len() == 1 && dim.min == 1 && 1 <= dim.max <= 128 && dim.multiple_of == 1
        &&& dim.max == match self {
            Stage::Direct(rows) => rows,
            _ => 128u64,
        }
        &&& d.scalars@.len() == 1 && sc.dtype == Storage::U32 && sc.binds_dim == Some(0u32)
        &&& sc.value_range is None && !sc.positive && d.constraints@.len() == 0
        &&& s.numerics.mode == Mode::ExactAlgebraic && s.numerics.min_acc_dtype == Storage::F32
        &&& s.numerics.require_finite
        &&& d.buffers@.len() == self.count() && s.math.outputs@.len() == self.outputs()
        &&& forall|b: int| #![trigger d.buffers@[b]] 0 <= b < self.count() ==> declared(s, self, b)
    }

    pub open spec fn dtype(self, b: int) -> Storage {
        if self is Merge || b >= 5 {
            Storage::F32
        } else if b < 3 {
            Storage::Bf16
        } else {
            Storage::U32
        }
    }

    pub open spec fn range(self, b: int) -> Option<CoreValueRange> {
        if b >= self.inputs() {
            None
        } else if self is Merge {
            if b == 0 {
                Some(interval(-2304i128, 2304))
            } else if b == 1 {
                Some(interval(-16i128, 16))
            } else {
                Some(interval(240, 2304))
            }
        } else if b < 2 && !(self is Direct) {
            Some(scaled_range())
        } else if b < 3 {
            Some(interval(-1i128, 1))
        } else if b == 3 {
            Some(interval(0, 511))
        } else {
            Some(interval(self.min_keys(), 4096))
        }
    }
}

pub open spec fn declared(s: &OpSpec, k: Stage, j: int) -> bool {
    &&& !null_slot_protected_at(s, j)
    &&& if j < k.inputs() {
        &&& access_at(s, j) == Some(Access::In)
        &&& matches_tensor(&s.domain.buffers@[j], k.layout(j), k.dtype(j), k.range(j))
    } else {
        &&& access_at(s, j) == Some(Access::Out)
        &&& matches_tensor(&s.domain.buffers@[j], k.layout(j), Storage::F32, None)
        &&& s.math.outputs@[j - k.inputs()].target == j
        &&& resolved_policy(s, j) == Some(policy(k.error(j)))
    }
}

pub open spec fn policy(e: i64) -> TolerancePolicy {
    TolerancePolicy::Bounded {
        abs_tol: CoreDy { m: 1, e },
        rel_tol: CoreDy { m: 0, e: 0 },
        scale: ToleranceScale::Exact,
    }
}

} // verus!
