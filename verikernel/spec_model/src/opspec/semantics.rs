//! Well-formedness, input domain, defined formula evaluation and complete effect/numeric
//! satisfaction for the generic `OpSpec` semantics.
use super::expr::*;
use super::tensor::*;
use super::value::*;
use super::*;

verus! {

/// Legal caller input: dimension valuation, scalar bit patterns and initial storage bit tensors.
pub ghost struct InputState {
    pub dims: spec_fn(u32) -> int,
    pub scalar_bits: spec_fn(u32) -> int,
    pub tensors: spec_fn(u32) -> BitTensor,
}

/// Concrete safe execution observation: accumulator storage, final bit patterns and physical
/// write counts. Undeclared buffer IDs and out-of-shape coordinates must have zero writes.
pub ghost struct Execution {
    pub acc_dtype: Storage,
    pub bits: spec_fn(u32, Seq<int>) -> int,
    pub writes: spec_fn(u32, Seq<int>) -> nat,
}

pub open spec fn range_well_formed(r: CoreValueRange) -> bool {
    real_dy(r.lo) <= real_dy(r.hi)
}

pub open spec fn dim_bound_well_formed(b: DimBound) -> bool {
    b.multiple_of > 0 && b.min <= b.max
}

pub open spec fn null_slot_protected_at(s: &OpSpec, id: int) -> bool {
    if 0 <= id < s.effects.null_slot_protected@.len() {
        s.effects.null_slot_protected@[id]
    } else {
        false
    }
}

pub open spec fn scalar_well_formed(s: &OpSpec, sid: int) -> bool {
    if 0 <= sid < s.domain.scalars@.len() {
        let sc = s.domain.scalars@[sid];
        &&& match sc.binds_dim {
            Some(d) => d < s.domain.dims@.len() && sc.dtype.integer(),
            None => true,
        }
        &&& match sc.value_range {
            Some(r) => range_well_formed(r),
            None => true,
        }
    } else {
        false
    }
}

pub open spec fn buffer_well_formed(s: &OpSpec, bid: int) -> bool {
    if 0 <= bid < s.domain.buffers@.len() {
        let b = &s.domain.buffers@[bid];
        &&& b.shape@.len() > 0
        &&& shape_well_formed(s.domain.dims@, b.shape@)
        &&& match b.value_range {
            Some(r) => range_well_formed(r)
                && matches!(
                access_at(s, bid),
                Some(Access::In) | Some(Access::InOut),
            ),
            None => true,
        }
        &&& match b.elem_invariant {
            Some(inv) => matches!(access_at(s, bid), Some(Access::In)) && b.dtype.integer()
                && match inv {
                Uniqueness::Unique => true,
                Uniqueness::UniqueExcept(v) => int_representable(b.dtype, v as int),
            },
            None => true,
        }
    } else {
        false
    }
}

pub open spec fn domain_well_formed(s: &OpSpec) -> bool {
    // `InputState` and expressions address declarations by `u32` IDs. Each declaration table
    // is capped at the `u32` address space so admitted int indices cannot alias distinct entries.
    &&& s.domain.dims@.len() <= 4294967296
    &&& s.domain.scalars@.len() <= 4294967296
    &&& s.domain.buffers@.len() <= 4294967296
    &&& forall|id: int|
        0 <= id < s.domain.dims@.len() ==> dim_bound_well_formed(#[trigger] s.domain.dims@[id])
    &&& forall|sid: int|
        #![trigger s.domain.scalars@[sid]]
        0 <= sid < s.domain.scalars@.len() ==> scalar_well_formed(s, sid)
    &&& forall|bid: int|
        #![trigger s.domain.buffers@[bid]]
        0 <= bid < s.domain.buffers@.len() ==> buffer_well_formed(s, bid)
    &&& forall|ci: int|
        #![trigger s.domain.constraints@[ci]]
        0 <= ci < s.domain.constraints@.len() ==> expr_sort(
            s,
            0,
            Seq::empty(),
            &s.domain.constraints@[ci],
        ) == Some(Sort::Bool)
}

pub open spec fn output_def_well_formed(s: &OpSpec, target: u32, body: &Expr) -> bool {
    if 0 <= target < s.domain.buffers@.len() {
        let b = &s.domain.buffers@[target as int];
        out_or_inout_at(s, target as int) && expr_sort(s, b.shape@.len() as int, Seq::empty(), body)
            == Some(scalar_sort(b.dtype))
    } else {
        false
    }
}

pub open spec fn math_well_formed(s: &OpSpec) -> bool {
    &&& s.math.outputs@.len() > 0
    &&& forall|oi: int|
        #![trigger s.math.outputs@[oi]]
        0 <= oi < s.math.outputs@.len() ==> {
            let o = s.math.outputs@[oi];
            output_def_well_formed(s, o.target, &o.body)
        }
    &&& forall|oi: int, oj: int|
        #![trigger s.math.outputs@[oi], s.math.outputs@[oj]]
        0 <= oi < s.math.outputs@.len() && 0 <= oj < s.math.outputs@.len() && oi != oj
            ==> s.math.outputs@[oi].target != s.math.outputs@[oj].target
    &&& forall|bid: int|
        #![trigger s.domain.buffers@[bid]]
        0 <= bid < s.domain.buffers@.len() ==> match access_at(s, bid) {
            Some(Access::Out) | Some(Access::InOut) => exists|oi: int|
                0 <= oi < s.math.outputs@.len() && s.math.outputs@[oi].target == bid,
            Some(Access::In) => true,
            None => false,
        }
}

pub open spec fn policy_allowed_for_mode(mode: Mode, policy: &TolerancePolicy) -> bool {
    match mode {
        Mode::ExactBitwise => match policy {
            TolerancePolicy::ExactBits => true,
            _ => false,
        },
        Mode::ExactAlgebraic => true,
    }
}

pub open spec fn policy_allowed_for_output(
    mode: Mode,
    dtype: Storage,
    policy: &TolerancePolicy,
) -> bool {
    if policy_allowed_for_mode(mode, policy) {
        match policy {
            TolerancePolicy::ExactBits => true,
            TolerancePolicy::Bounded { abs_tol: _, rel_tol: _, scale: _ } => !dtype.integer(),
        }
    } else {
        false
    }
}

pub open spec fn resolved_policy(s: &OpSpec, bid: int) -> Option<TolerancePolicy> {
    if 0 <= bid < s.numerics.output_tolerance@.len() {
        match s.numerics.output_tolerance@[bid] {
            Some(p) => Some(p),
            None => s.numerics.default_tolerance,
        }
    } else {
        None
    }
}

pub open spec fn numerics_well_formed(s: &OpSpec) -> bool {
    &&& s.numerics.min_acc_dtype.is_acc_float()
    &&& match s.numerics.default_tolerance {
        Some(p) => policy_well_formed(&p) && policy_allowed_for_mode(s.numerics.mode, &p),
        None => false,
    }
    &&& s.numerics.output_tolerance@.len() == s.domain.buffers@.len()
    &&& forall|bid: int|
        #![trigger s.domain.buffers@[bid], s.numerics.output_tolerance@[bid]]
        0 <= bid < s.domain.buffers@.len() ==> {
            let b = &s.domain.buffers@[bid];
            match access_at(s, bid) {
                Some(Access::In) => s.numerics.output_tolerance@[bid] is None,
                Some(Access::Out) | Some(Access::InOut) => {
                    match s.numerics.output_tolerance@[bid] {
                        Some(p) => policy_well_formed(&p) && policy_allowed_for_output(
                            s.numerics.mode,
                            b.dtype,
                            &p,
                        ),
                        None => match s.numerics.default_tolerance {
                            Some(p) => policy_allowed_for_output(s.numerics.mode, b.dtype, &p),
                            None => false,
                        },
                    }
                },
                None => false,
            }
        }
}

pub open spec fn effects_well_formed(s: &OpSpec) -> bool {
    &&& s.effects.access@.len() == s.domain.buffers@.len()
    &&& s.effects.null_slot_protected@.len() == s.domain.buffers@.len()
    &&& forall|bid: int|
        #![trigger s.domain.buffers@[bid], s.effects.null_slot_protected@[bid]]
        0 <= bid < s.domain.buffers@.len() ==> {
            let b = &s.domain.buffers@[bid];
            match access_at(s, bid) {
                Some(acc) => !null_slot_protected_at(s, bid) || (b.shape@.len() > 0
                    && matches!(
                    acc,
                    Access::InOut,
                )),
                None => false,
            }
        }
}

pub open spec fn well_formed(s: &OpSpec) -> bool {
    &&& domain_well_formed(s)
    &&& math_well_formed(s)
    &&& numerics_well_formed(s)
    &&& effects_well_formed(s)
}

pub open spec fn buffer_shape(s: &OpSpec, inp: &InputState, bid: int) -> Shape {
    if 0 <= bid < s.domain.buffers@.len() {
        shape(s.domain.buffers@[bid].shape@, inp.dims)
    } else {
        Seq::empty()
    }
}

pub open spec fn dim_assignment_ok(s: &OpSpec, inp: &InputState, id: int) -> bool {
    if 0 <= id < s.domain.dims@.len() {
        let b = s.domain.dims@[id];
        if b.multiple_of == 0 {
            false
        } else {
            let d = (inp.dims)(id as u32);
            b.min as int <= d && d <= b.max as int && d % (b.multiple_of as int) == 0
        }
    } else {
        false
    }
}

pub open spec fn input_bits_value_ok(
    dtype: Storage,
    bits: int,
    range: Option<CoreValueRange>,
) -> bool {
    if !dtype.finite(bits) {
        false
    } else {
        let x = dtype.decode(bits);
        match range {
            Some(r) => real_dy(r.lo) <= x && x <= real_dy(r.hi),
            None => true,
        }
    }
}

pub open spec fn scalar_input_ok(s: &OpSpec, inp: &InputState, sid: int) -> bool {
    if 0 <= sid < s.domain.scalars@.len() {
        let sc = s.domain.scalars@[sid];
        let bits = (inp.scalar_bits)(sid as u32);
        if !sc.dtype.finite(bits) {
            false
        } else {
            let x = sc.dtype.decode(bits);
            &&& match sc.binds_dim {
                Some(d) => d < s.domain.dims@.len() && x == (inp.dims)(d) as real,
                None => true,
            }
            &&& (!sc.positive || x > 0real)
            &&& match sc.value_range {
                Some(r) => real_dy(r.lo) <= x && x <= real_dy(r.hi),
                None => true,
            }
        }
    } else {
        false
    }
}

pub open spec fn elem_invariant_ok(
    inv: Uniqueness,
    dtype: Storage,
    tensor: BitTensor,
    sh: Shape,
) -> bool {
    match inv {
        Uniqueness::Unique => forall|p: Shape, q: Shape|
            inside(sh, p) && inside(sh, q) && p != q ==> decode_int_bits(
                dtype,
                #[trigger] (tensor.at)(p),
            ) != decode_int_bits(dtype, #[trigger] (tensor.at)(q)),
        Uniqueness::UniqueExcept(v) => forall|p: Shape, q: Shape|
            inside(sh, p) && inside(sh, q) && p != q && decode_int_bits(
                dtype,
                #[trigger] (tensor.at)(p),
            ) != v as int && decode_int_bits(dtype, #[trigger] (tensor.at)(q)) != v as int
                ==> decode_int_bits(dtype, #[trigger] (tensor.at)(p)) != decode_int_bits(
                dtype,
                #[trigger] (tensor.at)(q),
            ),
    }
}

pub open spec fn buffer_input_ok(s: &OpSpec, inp: &InputState, bid: int) -> bool {
    if 0 <= bid < s.domain.buffers@.len() {
        let b = &s.domain.buffers@[bid];
        let sh = buffer_shape(s, inp, bid);
        if !positive(sh) {
            false
        } else {
            match access_at(s, bid) {
                Some(Access::In) | Some(Access::InOut) => {
                    let t = (inp.tensors)(bid as u32);
                    &&& t.defined && t.dims == sh
                    &&& forall|p: Shape|
                        inside(sh, p) ==> input_bits_value_ok(
                            b.dtype,
                            #[trigger] (t.at)(p),
                            b.value_range,
                        )
                    &&& match b.elem_invariant {
                        Some(inv) => elem_invariant_ok(inv, b.dtype, t, sh),
                        None => true,
                    }
                },
                Some(Access::Out) => true,
                None => false,
            }
        }
    } else {
        false
    }
}

pub open spec fn domain_assumptions(s: &OpSpec, inp: &InputState) -> bool {
    &&& forall|id: int|
        #![trigger s.domain.dims@[id]]
        0 <= id < s.domain.dims@.len() ==> dim_assignment_ok(s, inp, id)
    &&& forall|sid: int|
        #![trigger s.domain.scalars@[sid]]
        0 <= sid < s.domain.scalars@.len() ==> scalar_input_ok(s, inp, sid)
    &&& forall|bid: int|
        #![trigger s.domain.buffers@[bid]]
        0 <= bid < s.domain.buffers@.len() ==> buffer_input_ok(s, inp, bid)
}

pub open spec fn constraints_hold(s: &OpSpec, inp: &InputState) -> bool {
    forall|ci: int|
        #![trigger s.domain.constraints@[ci]]
        0 <= ci < s.domain.constraints@.len() ==> eval_expr(
            s,
            inp,
            Seq::empty(),
            Seq::empty(),
            &s.domain.constraints@[ci],
        ) == Value::Bool(true)
}

pub open spec fn constraints_defined(s: &OpSpec) -> bool {
    forall|inp: InputState|
        domain_assumptions(s, &inp) ==> forall|ci: int|
            #![trigger s.domain.constraints@[ci]]
            0 <= ci < s.domain.constraints@.len() ==> match eval_expr(
                s,
                &inp,
                Seq::empty(),
                Seq::empty(),
                &s.domain.constraints@[ci],
            ) {
                Value::Bool(_) => true,
                _ => false,
            }
}

pub open spec fn input_valid(s: &OpSpec, inp: &InputState) -> bool {
    well_formed(s) && domain_assumptions(s, inp) && constraints_hold(s, inp)
}

pub open spec fn input_domain_nonempty(s: &OpSpec) -> bool {
    well_formed(s) && exists|inp: InputState|
        domain_assumptions(s, &inp) && constraints_hold(s, &inp)
}

pub open spec fn outputs_defined(s: &OpSpec, inp: &InputState) -> bool {
    forall|oi: int|
        #![trigger s.math.outputs@[oi]]
        0 <= oi < s.math.outputs@.len() ==> {
            let o = s.math.outputs@[oi];
            if 0 <= o.target < s.domain.buffers@.len() {
                let b = &s.domain.buffers@[o.target as int];
                let sh = buffer_shape(s, inp, o.target as int);
                positive(sh) && forall|p: Shape|
                    inside(sh, p) ==> reference_value_defined(
                        b.dtype,
                        eval_expr(s, inp, p, Seq::empty(), &o.body),
                    )
            } else {
                false
            }
        }
}

pub open spec fn formula_defined(s: &OpSpec) -> bool {
    &&& well_formed(s)
    &&& constraints_defined(s)
    &&& forall|inp: InputState|
        domain_assumptions(s, &inp) && constraints_hold(s, &inp) ==> outputs_defined(s, &inp)
}

/// Complete specification validity: well-formed structure, non-empty legal input domain and
/// every output formula/reference value defined on every legal input.
pub open spec fn spec_valid(s: &OpSpec) -> bool {
    &&& well_formed(s)
    &&& input_domain_nonempty(s)
    &&& formula_defined(s)
}

pub open spec fn protected_location(s: &OpSpec, bid: int, coords: Shape) -> bool {
    if 0 <= bid < s.domain.buffers@.len() {
        match access_at(s, bid) {
            Some(Access::In) => true,
            Some(_) => null_slot_protected_at(s, bid) && coords.len() > 0 && coords[0] == 0,
            None => true,
        }
    } else {
        true
    }
}

pub open spec fn old_bits(inp: &InputState, bid: int, coords: Shape) -> int {
    (inp.tensors)(bid as u32).get(coords)
}

/// Write-effect obligations: no writes to undeclared buffer IDs or out-of-bounds coordinates,
/// no writes to read-only or protected locations (with protected state bits preserved), and
/// exactly one physical write to every unprotected `Out`/`InOut` coordinate, including
/// mathematically unchanged states and every secondary output of a multi-output specification.
pub open spec fn effects_satisfied(s: &OpSpec, inp: &InputState, exec: &Execution) -> bool {
    forall|bi: u32, coords: Shape|
        #![trigger (exec.writes)(bi, coords)]
        {
            let w = (exec.writes)(bi, coords);
            if (bi as int) < s.domain.buffers@.len() {
                let sh = buffer_shape(s, inp, bi as int);
                if inside(sh, coords) {
                    match access_at(s, bi as int) {
                        Some(Access::In) => w == 0nat && (exec.bits)(bi, coords) == old_bits(
                            inp,
                            bi as int,
                            coords,
                        ),
                        Some(Access::Out) => if null_slot_protected_at(s, bi as int) && coords.len()
                            > 0 && coords[0] == 0 {
                            w == 0nat
                        } else {
                            w == 1nat
                        },
                        Some(Access::InOut) => if null_slot_protected_at(s, bi as int)
                            && coords.len() > 0 && coords[0] == 0 {
                            w == 0nat && (exec.bits)(bi, coords) == old_bits(inp, bi as int, coords)
                        } else {
                            w == 1nat
                        },
                        None => false,
                    }
                } else {
                    w == 0nat
                }
            } else {
                w == 0nat
            }
        }
}

pub open spec fn output_value_ok(
    s: &OpSpec,
    inp: &InputState,
    exec: &Execution,
    bid: int,
    coords: Shape,
    body: &Expr,
) -> bool {
    if 0 <= bid < s.domain.buffers@.len() {
        let b = &s.domain.buffers@[bid];
        let bits = (exec.bits)(bid as u32, coords);
        let ref_v = eval_expr(s, inp, coords, Seq::empty(), body);
        match resolved_policy(s, bid) {
            Some(policy) => match policy {
                TolerancePolicy::ExactBits => {
                    &&& reference_bits_defined(b.dtype, ref_v)
                    &&& bits == reference_bits(b.dtype, ref_v)
                    &&& b.dtype.finite(bits)
                    &&& (!s.numerics.require_finite || reference_finite_storable(b.dtype, ref_v))
                },
                TolerancePolicy::Bounded { abs_tol: _, rel_tol: _, scale: _ } => {
                    &&& b.dtype.finite(bits)
                    &&& (!s.numerics.require_finite || reference_finite_storable(b.dtype, ref_v))
                    &&& tolerance_holds(&policy, b.dtype.decode(bits), value_to_number(ref_v))
                },
            },
            None => false,
        }
    } else {
        false
    }
}

/// Per-output numeric obligation for every output coordinate, including protected `InOut`
/// coordinates, using each output's resolved tolerance policy and including exact-bit, bounded,
/// finite and both-scale conditions. Protected `Out` declarations are rejected by well-formedness.
pub open spec fn outputs_numeric_satisfied(s: &OpSpec, inp: &InputState, exec: &Execution) -> bool {
    forall|oi: int|
        #![trigger s.math.outputs@[oi]]
        0 <= oi < s.math.outputs@.len() ==> {
            let o = s.math.outputs@[oi];
            if 0 <= o.target < s.domain.buffers@.len() {
                let sh = buffer_shape(s, inp, o.target as int);
                forall|p: Shape|
                    inside(sh, p) ==> output_value_ok(s, inp, exec, o.target as int, p, &o.body)
            } else {
                false
            }
        }
}

pub open spec fn acc_dtype_satisfied(s: &OpSpec, exec: &Execution) -> bool {
    acc_dtype_ok(exec.acc_dtype, s.numerics.min_acc_dtype)
}

pub open spec fn run_obligations(s: &OpSpec, inp: &InputState, exec: &Execution) -> bool {
    &&& effects_satisfied(s, inp, exec)
    &&& acc_dtype_satisfied(s, exec)
    &&& outputs_numeric_satisfied(s, inp, exec)
}

/// Validity of a specification together with all contract, numeric and effect obligations for one
/// legal input and one concrete safe execution observation.
pub open spec fn satisfies(s: &OpSpec, inp: &InputState, exec: &Execution) -> bool {
    &&& spec_valid(s)
    &&& input_valid(s, inp)
    &&& run_obligations(s, inp, exec)
}

/// Deterministic observation helper over one caller-supplied behavior function. This is a
/// property of the mathematical contract for one fixed input-to-observation mapping, not the
/// concrete PTX program satisfaction theorem over every permitted hardware execution.
pub open spec fn behavior_satisfies_spec(
    s: &OpSpec,
    behavior: spec_fn(InputState) -> Execution,
) -> bool {
    spec_valid(s) && forall|inp: InputState|
        input_valid(s, &inp) ==> {
            let ex = behavior(inp);
            run_obligations(s, &inp, &ex)
        }
}

} // verus!
