//! Inspect buffer declarations and numerical policies before pattern matching.
use super::domain::*;
use super::layout::*;
use crate::tiled::tail_gemm::grid::*;
use verimath_check::verigraph::check_spec_well_formed;
use verimath_model::opspec::{Mode, ToleranceScale};
use verimath_model::{CoreDy, CoreValueRange};

verus! {

fn tolerance(s: &OpSpec, b: usize, e: i64) -> (ok: bool)
    requires
        b < s.numerics.output_tolerance@.len(),
    ensures
        ok ==> resolved_policy(s, b as int) == Some(policy(e)),
{
    let pol = match s.numerics.output_tolerance[b] {
        Some(p) => Some(p),
        None => s.numerics.default_tolerance,
    };
    match pol {
        Some(
            TolerancePolicy::Bounded { abs_tol, rel_tol, scale: ToleranceScale::Exact },
        ) => abs_tol.m == 1 && abs_tol.e == e && rel_tol.m == 0 && rel_tol.e == 0,
        _ => false,
    }
}

pub(super) fn check_domain(s: &OpSpec, k: Stage) -> (ok: bool)
    ensures
        ok ==> k.declares(s) && well_formed(s),
{
    let d = &s.domain;
    let b = &d.buffers;
    let merge = matches!(k,Stage::Merge);
    let split = matches!(k,Stage::Parts);
    let n = if merge {
        3usize
    } else {
        5usize
    };
    let o = if split {
        3usize
    } else {
        1usize
    };
    if b.len() != n + o || s.math.outputs.len() != o || d.dims.len() != 1 || d.scalars.len() != 1
        || !d.constraints.is_empty() || s.effects.access.len() != n + o
        || s.effects.null_slot_protected.len() != n + o || s.numerics.output_tolerance.len() != n
        + o || !s.numerics.require_finite || !matches!(s.numerics.min_acc_dtype,Storage::F32)
        || !matches!(s.numerics.mode,Mode::ExactAlgebraic) {
        return false;
    }
    let sc = &d.scalars[0];
    let m = d.dims[0];
    let rows = match k {
        Stage::Direct(max) => max,
        _ => 128u64,
    };
    if sc.positive || !matches!(sc.dtype,Storage::U32) || !matches!(sc.binds_dim,Some(0))
        || sc.value_range.is_some() || m.min != 1 || m.max != rows || rows == 0 || rows > 128
        || m.multiple_of != 1 {
        return false;
    }
    if merge {
        let r = span(240, 2304);
        if !tensor(&b[0], Layout::Partial, Storage::F32, span(-2304, 2304)) || !tensor(
            &b[1],
            Layout::Stats,
            Storage::F32,
            span(-16, 16),
        ) || !tensor(&b[2], Layout::Stats, Storage::F32, r) {
            return false;
        }
    } else {
        let min = if matches!(k,Stage::Direct(_)) {
            rows as i128
        } else {
            2687i128
        };
        let unit = span(-1, 1);
        let dot = if matches!(k,Stage::Direct(_)) {
            unit
        } else {
            Some(CoreValueRange { lo: CoreDy { m: -1, e: -3 }, hi: CoreDy { m: 1, e: -3 } })
        };
        if !tensor(&b[0], Layout::Query, Storage::Bf16, dot) || !tensor(
            &b[1],
            Layout::Block,
            Storage::Bf16,
            dot,
        ) || !tensor(&b[2], Layout::Block, Storage::Bf16, unit) || !tensor(
            &b[3],
            Layout::Table,
            Storage::U32,
            span(0, 511),
        ) || !tensor(&b[4], Layout::Lengths, Storage::U32, span(min, 4096)) {
            return false;
        }
    }
    proof {
        assert forall|j: int| 0 <= j < n implies matches_tensor(
            &(#[trigger] b@[j]),
            k.layout(j),
            k.dtype(j),
            k.range(j),
        ) by {
            assert(j == 0 || j == 1 || j == 2 || j == 3 || j == 4);
        }
    }
    let mut i = 0;
    while i < n + o
        invariant
            i <= n + o,
            n == k.inputs(),
            o == k.outputs(),
            n <= 5 && o <= 3,
            b.len() == n + o,
            b@ == s.domain.buffers@,
            s.math.outputs.len() == o,
            s.effects.access.len() == n + o && s.effects.null_slot_protected.len() == n + o,
            s.numerics.output_tolerance.len() == n + o,
            split == (k is Parts),
            forall|j: int| 0 <= j < i ==> #[trigger] declared(s, k, j),
            forall|j: int|
                0 <= j < n ==> matches_tensor(
                    &(#[trigger] b@[j]),
                    k.layout(j),
                    k.dtype(j),
                    k.range(j),
                ),
        decreases n + o - i,
    {
        if s.effects.null_slot_protected[i] {
            return false;
        }
        if i < n {
            if !matches!(s.effects.access[i],Access::In) {
                return false;
            }
        } else {
            let e = match k {
                Stage::Parts => if i == 6 {
                    -12
                } else {
                    2
                },
                Stage::Direct(_) => -6,
                Stage::Merge => -5,
                Stage::Reference => -4,
            };
            let shape = if split {
                if i == 5 {
                    Layout::Partial
                } else {
                    Layout::Stats
                }
            } else {
                Layout::Query
            };
            if !matches!(s.effects.access[i],Access::Out) || s.math.outputs[i - n].target as usize
                != i || !tensor(&b[i], shape, Storage::F32, None) || !tolerance(s, i, e) {
                return false;
            }
            proof {
                assert(i >= n);
                assert(shape == k.layout(i as int));
                assert(e == k.error(i as int));
                assert(matches_tensor(&b@[i as int], k.layout(i as int), Storage::F32, None));
                assert(resolved_policy(s, i as int) == Some(policy(k.error(i as int))));
            }
        }
        assert(!null_slot_protected_at(s, i as int));
        assert(access_at(s, i as int) == Some(
            if i < n {
                Access::In
            } else {
                Access::Out
            },
        ));
        assert(declared(s, k, i as int));
        i += 1;
    }
    proof {
        assert forall|b: int| #![trigger s.domain.buffers@[b]] 0 <= b < k.count() implies declared(
            s,
            k,
            b,
        ) by {}
        assert(k.declares(s));
    }
    check_spec_well_formed(s).is_ok()
}

} // verus!
