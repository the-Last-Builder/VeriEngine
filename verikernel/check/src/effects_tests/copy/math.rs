//! Mathematical contracts of singleton and vector F32 copies. No machine or launch assumptions.
use super::super::{INPUT_VALUE, READ_INDEX};
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use verimath_model::CoreDy;
use vstd::arithmetic::power2::*;
use vstd::prelude::*;

verus! {

pub(super) open spec fn copy_buffer_at_length(b: &BufferDecl, count: u64) -> bool {
    &&& b.dtype == Storage::F32
    &&& b.shape@ == seq![Extent::Const { val: count }]
    &&& b.value_range is None
    &&& b.elem_invariant is None
}

pub(super) open spec fn copy_buffer(b: &BufferDecl) -> bool {
    copy_buffer_at_length(b, 1)
}

pub(super) open spec fn copy_fields(s: &OpSpec, count: u64, read_index: Expr) -> bool {
    let zero = CoreDy { m: 0, e: 0 };
    &&& s.domain.dims@.len() == 0
    &&& s.domain.scalars@.len() == 0
    &&& s.domain.constraints@.len() == 0
    &&& s.domain.buffers@.len() == 2
    &&& copy_buffer_at_length(&s.domain.buffers@[0], count)
    &&& copy_buffer_at_length(&s.domain.buffers@[1], count)
    &&& s.effects.access@ == seq![Access::In, Access::Out]
    &&& s.effects.null_slot_protected@ == seq![false, false]
    &&& s.math.nodes@.len() == 2
    &&& s.math.nodes@[0] == read_index
    &&& s.math.nodes@[1] == (Expr::Read { buf: 0, index: READ_INDEX })
    &&& s.math.outputs@.len() == 1
    &&& s.math.outputs@[0].target == 1
    &&& s.math.outputs@[0].body == INPUT_VALUE
    &&& s.numerics.mode == Mode::ExactAlgebraic
    &&& s.numerics.min_acc_dtype == Storage::F32
    &&& s.numerics.require_finite
    &&& s.numerics.default_tolerance == Some(
        TolerancePolicy::Bounded { abs_tol: zero, rel_tol: zero, scale: ToleranceScale::Exact },
    )
    &&& s.numerics.output_tolerance@ == seq![None, None]
}

pub(super) open spec fn copy_spec(s: &OpSpec) -> bool {
    copy_fields(s, 1, Expr::IntLit { int_val: 0 })
}

pub(super) open spec fn vector_copy_spec(s: &OpSpec, count: u64) -> bool {
    &&& 1 <= count <= 4294967296
    &&& copy_fields(s, count, Expr::Coord { axis: 0 })
}

// Both index expressions select the current position on their respective domains.
spec fn copy_at_length(s: &OpSpec, count: u64) -> bool {
    (count == 1 && copy_spec(s)) || vector_copy_spec(s, count)
}

proof fn lemma_zero_dyadic()
    ensures
        real_dy(CoreDy { m: 0, e: 0 }) == 0real,
{
    let zero = CoreDy { m: 0, e: 0 };
    verimath_check::model_proofs::number::lemma_dy_to_rat_def(zero);
    vstd::arithmetic::mul::lemma_mul_basics(pow2(0) as int);
    let r = verimath_model::dy_to_rat(zero);
    assert(r.num as real / r.den as real == 0real) by (nonlinear_arith)
        requires
            r.num == 0,
            r.den == 1,
    ;
}

proof fn lemma_copy_shape(s: &OpSpec, count: u64, inp: &InputState)
    requires
        copy_at_length(s, count),
    ensures
        buffer_shape(s, inp, 0) == seq![count as int],
        buffer_shape(s, inp, 1) == seq![count as int],
{
    assert(buffer_shape(s, inp, 0) =~= seq![count as int]);
    assert(buffer_shape(s, inp, 1) =~= seq![count as int]);
}

proof fn lemma_copy_well_formed(s: &OpSpec, count: u64)
    requires
        copy_at_length(s, count),
    ensures
        well_formed(s),
{
    hide(expr_sort);
    assert(graph_ordered(s.math.nodes@));
    assert(expr_sort(s, 1, seq![], &s.math.outputs@[0].body) == Some(Sort::Real)) by {
        reveal_with_fuel(expr_sort, 2);
    }
    lemma_zero_dyadic();
    assert(buffer_well_formed(s, 0) && buffer_well_formed(s, 1));
    assert(domain_well_formed(s));
    assert(effects_well_formed(s));
    assert(numerics_well_formed(s));
    assert(output_def_well_formed(s, 1, &s.math.outputs@[0].body));
    assert(math_well_formed(s));
}

spec fn copy_tensor_input(count: u64, at: spec_fn(Shape) -> int) -> InputState {
    InputState {
        dims: |_: u32| 0int,
        scalar_bits: |_: u32| 0int,
        tensors: |_: u32| bit_tensor(seq![count as int], true, at),
    }
}

proof fn lemma_copy_tensor_input(s: &OpSpec, count: u64, at: spec_fn(Shape) -> int)
    requires
        copy_at_length(s, count),
        forall|p: Shape| inside(seq![count as int], p) ==> Storage::F32.finite(#[trigger] at(p)),
    ensures
        input_valid(s, &copy_tensor_input(count, at)),
{
    let inp = copy_tensor_input(count, at);
    lemma_copy_well_formed(s, count);
    lemma_copy_shape(s, count, &inp);
    assert(buffer_input_ok(s, &inp, 0));
    assert(buffer_input_ok(s, &inp, 1));
    assert(domain_assumptions(s, &inp));
}

spec fn copy_input(bits: int) -> InputState {
    copy_tensor_input(1, |_: Shape| bits)
}

proof fn lemma_copy_input(s: &OpSpec, bits: int)
    requires
        copy_spec(s),
        Storage::F32.finite(bits),
    ensures
        input_valid(s, &copy_input(bits)),
        old_bits(&copy_input(bits), 0, seq![0int]) == bits,
{
    lemma_copy_tensor_input(s, 1, |_: Shape| bits);
}

proof fn lemma_copy_read_at(s: &OpSpec, count: u64, inp: &InputState, pos: Shape)
    requires
        copy_at_length(s, count),
        input_valid(s, inp),
        inside(seq![count as int], pos),
    ensures
        Storage::F32.finite(old_bits(inp, 0, pos)),
        eval_expr(s, inp, pos, seq![], &s.math.outputs@[0].body) == Value::Real(
            exact(Storage::F32.decode(old_bits(inp, 0, pos))),
        ),
{
    lemma_copy_shape(s, count, inp);
    let sh = seq![count as int];
    assert(buffer_input_ok(s, inp, 0));
    assert(0 <= pos[0] < count);
    assert(old_bits(inp, 0, pos) == ((inp.tensors)(0).at)(pos));
    assert(Storage::F32.finite(old_bits(inp, 0, pos)));
    reveal_with_fuel(size, 2);
    assert(size(sh.skip(1)) == 1);
    vstd::arithmetic::mul::lemma_mul_basics(count as int);
    assert(size(sh) == count);
    vstd::arithmetic::div_mod::lemma_small_mod(pos[0] as nat, count as nat);
    assert(pos[0] % (count as int) == pos[0]);
    assert(coord(sh, pos[0])[0] == pos[0]);
    assert(coord(sh, pos[0]) =~= pos);
    reveal_with_fuel(eval_node, 2);
}

// The singleton's literal index is independent of the evaluation coordinates.
proof fn lemma_copy_read(s: &OpSpec, inp: &InputState, p: Shape)
    requires
        copy_spec(s),
        input_valid(s, inp),
    ensures
        Storage::F32.finite(old_bits(inp, 0, seq![0int])),
        eval_expr(s, inp, p, seq![], &s.math.outputs@[0].body) == Value::Real(
            exact(Storage::F32.decode(old_bits(inp, 0, seq![0int]))),
        ),
{
    lemma_copy_read_at(s, 1, inp, seq![0int]);
    reveal_with_fuel(eval_node, 2);
}

pub(super) proof fn lemma_vector_copy_read(s: &OpSpec, count: u64, inp: &InputState, pos: Shape)
    requires
        vector_copy_spec(s, count),
        input_valid(s, inp),
        inside(seq![count as int], pos),
    ensures
        Storage::F32.finite(old_bits(inp, 0, pos)),
        eval_expr(s, inp, pos, seq![], &s.math.outputs@[0].body) == Value::Real(
            exact(Storage::F32.decode(old_bits(inp, 0, pos))),
        ),
{
    lemma_copy_read_at(s, count, inp, pos);
}

proof fn lemma_copy_defined(s: &OpSpec, count: u64, inp: &InputState)
    requires
        copy_at_length(s, count),
        input_valid(s, inp),
    ensures
        outputs_defined(s, inp),
{
    lemma_copy_shape(s, count, inp);
    assert(positive(buffer_shape(s, inp, 1)));
    assert forall|p: Shape| #[trigger]
        inside(seq![count as int], p) implies reference_value_defined(
        Storage::F32,
        eval_expr(s, inp, p, seq![], &s.math.outputs@[0].body),
    ) by {
        lemma_copy_read_at(s, count, inp, p);
    }
}

proof fn lemma_copy_at_length_valid(s: &OpSpec, count: u64)
    requires
        copy_at_length(s, count),
    ensures
        spec_valid(s),
        forall|inp: InputState| #[trigger]
            input_valid(s, &inp) ==> buffer_shape(s, &inp, 0) == seq![count as int] && buffer_shape(
                s,
                &inp,
                1,
            ) == seq![count as int],
{
    hide(well_formed);
    hide(domain_assumptions);
    hide(outputs_defined);
    lemma2_to64();
    lemma_copy_tensor_input(s, count, |_: Shape| 0int);
    assert(input_domain_nonempty(s));
    assert forall|inp: InputState| #[trigger] input_valid(s, &inp) implies buffer_shape(s, &inp, 0)
        == seq![count as int] && buffer_shape(s, &inp, 1) == seq![count as int] by {
        lemma_copy_shape(s, count, &inp);
    }
    assert forall|inp: InputState|
        domain_assumptions(s, &inp) && constraints_hold(s, &inp) implies outputs_defined(
        s,
        &inp,
    ) by {
        lemma_copy_defined(s, count, &inp);
    }
}

pub(super) proof fn lemma_copy_valid(s: &OpSpec)
    requires
        copy_spec(s),
    ensures
        spec_valid(s),
        s.domain.buffers@.len() == 2,
        access_at(s, 0) == Some(Access::In),
        access_at(s, 1) == Some(Access::Out),
        forall|inp: InputState| #[trigger]
            input_valid(s, &inp) ==> buffer_shape(s, &inp, 0) == seq![1int] && buffer_shape(
                s,
                &inp,
                1,
            ) == seq![1int],
{
    lemma_copy_at_length_valid(s, 1);
}

pub(super) proof fn lemma_vector_copy_valid(s: &OpSpec, count: u64)
    requires
        vector_copy_spec(s, count),
    ensures
        spec_valid(s),
        well_formed(s),
        input_domain_nonempty(s),
        formula_defined(s),
        forall|inp: InputState| #[trigger]
            input_valid(s, &inp) ==> buffer_shape(s, &inp, 0) == seq![count as int] && buffer_shape(
                s,
                &inp,
                1,
            ) == seq![count as int],
{
    lemma_copy_at_length_valid(s, count);
}

proof fn lemma_f32_scale(e: int)
    requires
        e <= 127,
    ensures
        0real <= two(e) <= two(127),
{
    lemma_pow2_pos(127);
    if e < 0 {
        let d = pow2((-e) as nat) as real;
        lemma_pow2_pos((-e) as nat);
        assert(0real <= 1real / d <= 1real) by (nonlinear_arith)
            requires
                d >= 1real,
        ;
    } else if e < 127 {
        lemma_pow2_strictly_increases(e as nat, 127);
    }
}

/// A finite exponent field is at most 254. Even at that exponent, a 23-bit
/// fraction leaves a full ULP below 2^128, strictly more than half an ULP.
proof fn lemma_finite_f32_castable(bits: int)
    requires
        Storage::F32.finite(bits),
    ensures
        Storage::F32.castable(Storage::F32.decode(bits)),
{
    lemma2_to64();
    let unit = pow2(Storage::F32.fraction_bits()) as int;
    let mag = bits % Storage::F32.sign_bit();
    let e = mag / unit;
    let frac = (mag % unit) as real / unit as real;
    assert(unit == 0x800000);
    assert(Storage::F32.sign_bit() / (2 * unit) - 1 == 127) by (nonlinear_arith)
        requires
            Storage::F32.sign_bit() == 0x80000000,
            unit == 0x800000,
    ;
    assert(0 <= mag < 2139095040);
    assert(0 <= e <= 254 && 0 <= mag % unit < 0x800000) by (nonlinear_arith)
        requires
            e == mag / unit,
            unit == 0x800000,
            0 <= mag < 2139095040,
    ;
    let significand = if e == 0 {
        frac
    } else {
        1real + frac
    };
    let exponent = if e == 0 {
        -126int
    } else {
        e - 127
    };
    let v = significand * two(exponent);
    lemma_f32_scale(exponent);
    assert(0real <= frac <= 8388607real / 8388608real) by (nonlinear_arith)
        requires
            frac == (mag % unit) as real / unit as real,
            unit == 0x800000,
            0 <= mag % unit < 0x800000,
    ;
    assert(0real <= v <= (16777215real / 8388608real) * two(127)) by (nonlinear_arith)
        requires
            0real <= significand <= 16777215real / 8388608real,
            0real <= two(exponent) <= two(127),
            v == significand * two(exponent),
    ;
    lemma_pow2_pos(103);
    lemma_pow2_adds(103, 24);
    lemma_pow2_unfold(128);
    assert((16777215real / 8388608real) * two(127) < two(128) - two(103));
    assert(Storage::F32.decode(bits) == if bits >= Storage::F32.sign_bit() {
        -v
    } else {
        v
    });
    assert(abs(Storage::F32.decode(bits)) == v);
}

pub(super) proof fn lemma_singleton_position()
    ensures
        forall|p: Shape| #[trigger] inside(seq![1int], p) ==> p == seq![0int],
{
    assert forall|p: Shape| #[trigger] inside(seq![1int], p) implies p == seq![0int] by {
        assert(p[0] == 0);
        assert(p =~= seq![0int]);
    }
}

/// The zero bounded budget compares decoded values, so it allows either sign of zero.
proof fn lemma_copy_value_ok(s: &OpSpec, count: u64, inp: &InputState, exec: &Execution, pos: Shape)
    requires
        copy_at_length(s, count),
        input_valid(s, inp),
        inside(seq![count as int], pos),
    ensures
        output_value_ok(s, inp, exec, 1, pos, &s.math.outputs@[0].body) == {
            let observed = (exec.bits)(1, pos);
            Storage::F32.finite(observed) && Storage::F32.decode(observed) == Storage::F32.decode(
                old_bits(inp, 0, pos),
            )
        },
{
    lemma_copy_read_at(s, count, inp, pos);
    lemma_finite_f32_castable(old_bits(inp, 0, pos));
    lemma_zero_dyadic();
    assert(reference_finite_storable(
        Storage::F32,
        eval_expr(s, inp, pos, seq![], &s.math.outputs@[0].body),
    ));
}

pub(super) proof fn lemma_vector_copy_outputs(
    s: &OpSpec,
    count: u64,
    inp: &InputState,
    exec: &Execution,
)
    requires
        vector_copy_spec(s, count),
        input_valid(s, inp),
        forall|p: Shape|
            inside(seq![count as int], p) ==> #[trigger] (exec.bits)(1, p) == old_bits(inp, 0, p),
    ensures
        outputs_numeric_satisfied(s, inp, exec),
{
    hide(eval_expr);
    hide(output_value_ok);
    lemma_copy_shape(s, count, inp);
    assert forall|p: Shape| #[trigger] inside(seq![count as int], p) implies output_value_ok(
        s,
        inp,
        exec,
        1,
        p,
        &s.math.outputs@[0].body,
    ) by {
        lemma_vector_copy_read(s, count, inp, p);
        lemma_copy_value_ok(s, count, inp, exec, p);
    }
    assert forall|oi: int| #![trigger s.math.outputs@[oi]] 0 <= oi < s.math.outputs@.len() implies {
        let o = s.math.outputs@[oi];
        0 <= o.target < s.domain.buffers@.len() && forall|p: Shape| #[trigger]
            inside(buffer_shape(s, inp, o.target as int), p) ==> output_value_ok(
                s,
                inp,
                exec,
                o.target as int,
                p,
                &o.body,
            )
    } by {
        assert(oi == 0);
        assert(s.math.outputs@[0].target == 1);
        assert(buffer_shape(s, inp, 1) == seq![count as int]);
    }
}

proof fn lemma_copy_numeric_iff(s: &OpSpec, inp: &InputState, exec: &Execution)
    requires
        copy_spec(s),
        input_valid(s, inp),
    ensures
        outputs_numeric_satisfied(s, inp, exec) == {
            let observed = (exec.bits)(1, seq![0int]);
            Storage::F32.finite(observed) && Storage::F32.decode(observed) == Storage::F32.decode(
                old_bits(inp, 0, seq![0int]),
            )
        },
{
    let pos = seq![0int];
    let body = &s.math.outputs@[0].body;
    lemma_copy_shape(s, 1, inp);
    lemma_copy_value_ok(s, 1, inp, exec, pos);
    if output_value_ok(s, inp, exec, 1, pos, body) {
        lemma_singleton_position();
        assert(outputs_numeric_satisfied(s, inp, exec));
    } else if outputs_numeric_satisfied(s, inp, exec) {
        assert(inside(buffer_shape(s, inp, 1), pos));
        assert(output_value_ok(s, inp, exec, 1, pos, body));
    }
}

pub(super) proof fn lemma_copy_outputs(s: &OpSpec, inp: &InputState, exec: &Execution)
    requires
        copy_spec(s),
        input_valid(s, inp),
        (exec.bits)(1, seq![0int]) == old_bits(inp, 0, seq![0int]),
    ensures
        outputs_numeric_satisfied(s, inp, exec),
        ({
            let reference = eval_expr(s, inp, seq![0int], seq![], &s.math.outputs@[0].body);
            &&& reference is Real
            &&& value_valid(reference)
            &&& Storage::F32.finite((exec.bits)(1, seq![0int]))
            &&& Storage::F32.decode((exec.bits)(1, seq![0int])) == value_to_number(reference).x
        }),
{
    lemma_copy_read(s, inp, seq![0int]);
    lemma_copy_numeric_iff(s, inp, exec);
}

spec fn copy_observation(input: int, output: int) -> Execution {
    Execution {
        acc_dtype: Storage::F32,
        bits: |id: u32, _: Shape|
            if id == 0 {
                input
            } else {
                output
            },
        writes: |id: u32, p: Shape|
            if id == 1 && p == seq![0int] {
                1nat
            } else {
                0nat
            },
    }
}

#[verifier::nonlinear]
proof fn lemma_f32_zero_and_one()
    ensures
        Storage::F32.decode(0x80000000) == 0real,
        Storage::F32.decode(0) == 0real,
        Storage::F32.decode(0x3f800000) == 1real,
{
    lemma2_to64();
    lemma_pow2_pos(126);
}

proof fn lemma_copy_numeric_examples(s: &OpSpec)
    requires
        copy_spec(s),
{
    hide(input_valid);
    hide(outputs_numeric_satisfied);
    lemma2_to64();
    assert(Storage::F32.finite(0));
    assert(Storage::F32.finite(0x80000000));
    assert(Storage::F32.finite(1));
    assert(Storage::F32.finite(0x7f7fffff));
    assert(Storage::F32.finite(0xff7fffff));
    assert forall|bits: int| #[trigger] Storage::F32.finite(bits) implies input_valid(
        s,
        &copy_input(bits),
    ) && outputs_numeric_satisfied(s, &copy_input(bits), &copy_observation(bits, bits)) by {
        lemma_copy_input(s, bits);
        lemma_copy_outputs(s, &copy_input(bits), &copy_observation(bits, bits));
    }
    let inp = copy_input(0x80000000);
    lemma_copy_input(s, 0x80000000);
    let zero = copy_observation(0x80000000, 0);
    let one = copy_observation(0x80000000, 0x3f800000);
    lemma_copy_numeric_iff(s, &inp, &zero);
    lemma_copy_numeric_iff(s, &inp, &one);
    lemma_f32_zero_and_one();
    assert(outputs_numeric_satisfied(s, &inp, &zero));
    assert(!outputs_numeric_satisfied(s, &inp, &one));
}

fn vector_copy_buffer_example(count: u64) -> (b: BufferDecl)
    ensures
        copy_buffer_at_length(&b, count),
{
    let shape = vec![Extent::Const { val: count }];
    proof {
        assert(shape@ =~= seq![Extent::Const { val: count }]);
    }
    BufferDecl { dtype: Storage::F32, shape, value_range: None, elem_invariant: None }
}

fn copy_buffer_example() -> (b: BufferDecl)
    ensures
        copy_buffer(&b),
{
    vector_copy_buffer_example(1)
}

// The singleton and vector graphs differ only in the index node.
fn copy_fields_example(
    src: BufferDecl,
    dst: BufferDecl,
    index: Expr,
    Ghost(count): Ghost<u64>,
) -> (s: OpSpec)
    requires
        copy_buffer_at_length(&src, count),
        copy_buffer_at_length(&dst, count),
    ensures
        copy_fields(&s, count, index),
{
    let zero = CoreDy { m: 0, e: 0 };
    let s = OpSpec {
        domain: Domain {
            dims: vec![],
            scalars: vec![],
            constraints: vec![],
            buffers: vec![src, dst],
        },
        effects: Effects {
            access: vec![Access::In, Access::Out],
            null_slot_protected: vec![false, false],
        },
        math: Math {
            nodes: vec![index, Expr::Read { buf: 0, index: READ_INDEX }],
            outputs: vec![OutputDef { target: 1, body: INPUT_VALUE }],
        },
        numerics: Numerics {
            mode: Mode::ExactAlgebraic,
            min_acc_dtype: Storage::F32,
            require_finite: true,
            default_tolerance: Some(
                TolerancePolicy::Bounded {
                    abs_tol: zero,
                    rel_tol: zero,
                    scale: ToleranceScale::Exact,
                },
            ),
            output_tolerance: vec![None, None],
        },
    };
    proof {
        assert(s.effects.access@ =~= seq![Access::In, Access::Out]);
        assert(s.effects.null_slot_protected@ =~= seq![false, false]);
        assert(s.numerics.output_tolerance@ =~= seq![None, None]);
    }
    s
}

pub(super) fn copy_spec_example() -> (s: OpSpec)
    ensures
        copy_spec(&s),
        spec_valid(&s),
{
    let s = copy_fields_example(
        copy_buffer_example(),
        copy_buffer_example(),
        Expr::IntLit { int_val: 0 },
        Ghost(1),
    );
    proof {
        assert(copy_spec(&s));
        lemma_copy_valid(&s);
        lemma_copy_numeric_examples(&s);
    }
    s
}

pub(super) fn vector_copy_spec_example(count: u64) -> (s: OpSpec)
    requires
        1 <= count <= 4294967296,
    ensures
        vector_copy_spec(&s, count),
        spec_valid(&s),
{
    let s = copy_fields_example(
        vector_copy_buffer_example(count),
        vector_copy_buffer_example(count),
        Expr::Coord { axis: 0 },
        Ghost(count),
    );
    proof {
        lemma_vector_copy_valid(&s, count);
    }
    s
}

/// A read from index zero instead of the final cell must fail even if the prefix is exact.
proof fn lemma_vector_copy_numeric_example(s: &OpSpec)
    requires
        vector_copy_spec(s, 66),
{
    hide(input_valid);
    hide(output_value_ok);
    hide(Storage::decode);
    let first = seq![0int];
    let second = seq![1int];
    let last = seq![65int];
    assert(first[0] == 0 && second[0] == 1 && last[0] == 65);
    let at = |p: Shape|
        if p == last {
            0x3f800000int
        } else if p == first {
            0x80000000int
        } else {
            0int
        };
    lemma2_to64();
    assert(Storage::F32.finite(0));
    assert(Storage::F32.finite(0x80000000));
    assert(Storage::F32.finite(0x3f800000));
    assert forall|p: Shape| Storage::F32.finite(#[trigger] at(p)) by {
        assert(at(p) == 0 || at(p) == 0x80000000 || at(p) == 0x3f800000);
    }
    lemma_copy_tensor_input(s, 66, at);
    let inp = copy_tensor_input(66, at);
    let good = Execution {
        acc_dtype: Storage::F32,
        bits: |_: u32, p: Shape| at(p),
        writes: |id: u32, p: Shape|
            if id == 1 && inside(seq![66int], p) {
                1nat
            } else {
                0nat
            },
    };
    assert(input_valid(s, &inp));
    lemma_vector_copy_outputs(s, 66, &inp, &good);
    assert(outputs_numeric_satisfied(s, &inp, &good));
    assert((good.bits)(1, first) == 0x80000000);
    assert((good.bits)(1, second) == 0);
    assert((good.bits)(1, last) == 0x3f800000);
    let wrong = Execution {
        bits: |id: u32, p: Shape|
            if id == 1 && p == last {
                at(first)
            } else {
                at(p)
            },
        ..good
    };
    lemma_f32_zero_and_one();
    lemma_copy_value_ok(s, 66, &inp, &wrong, last);
    assert(!output_value_ok(s, &inp, &wrong, 1, last, &s.math.outputs@[0].body));
    lemma_copy_shape(s, 66, &inp);
    assert(inside(buffer_shape(s, &inp, 1), last));
    assert(!outputs_numeric_satisfied(s, &inp, &wrong));
}

fn vector_copy_numeric_example() {
    let s = vector_copy_spec_example(66);
    proof {
        lemma_vector_copy_numeric_example(&s);
    }
}

} // verus!
