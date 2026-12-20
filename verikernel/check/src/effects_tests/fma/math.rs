//! Singleton F32 addition of half an ulp at one. Only the absolute budget varies.
use super::super::{INPUT_VALUE, READ_INDEX};
use crate::model_proofs::hardware_rounding::rounding::*;
use verikernel_model::hardware::scalar::fma_rn_f32;
use verikernel_model::hardware::scalar::rounding::*;
use verikernel_model::launch::TargetArch;
use verimath_check::model_proofs::rounding::*;
use verimath_model::number::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use verimath_model::rounding::*;
use vstd::prelude::*;

verus! {

pub(super) const ZERO: CoreDy = CoreDy { m: 0, e: 0 };

pub(super) const DELTA: CoreDy = CoreDy { m: 1, e: -24 };

pub(super) const HALF_DELTA: CoreDy = CoreDy { m: 1, e: -25 };

pub(super) const DELTA_ID: ValueId = ValueId { node: 2, output: 0 };

pub(super) const SUM_ID: ValueId = ValueId { node: 3, output: 0 };

pub(super) open spec fn fma_buffer(b: &BufferDecl) -> bool {
    &&& b.dtype == Storage::F32
    &&& b.shape@ == seq![Extent::Const { val: 1 }]
    &&& b.value_range is None && b.elem_invariant is None
}

pub(super) open spec fn fma_spec(s: &OpSpec, tight: bool) -> bool {
    &&& s.domain.dims@.len() == 0 && s.domain.scalars@.len() == 0
    &&& s.domain.constraints@.len() == 0 && s.domain.buffers@.len() == 2
    &&& fma_buffer(&s.domain.buffers@[0]) && fma_buffer(&s.domain.buffers@[1])
    &&& s.effects.access@ == seq![Access::In, Access::Out]
    &&& s.effects.null_slot_protected@ == seq![false, false]
    &&& s.math.nodes@.len() == 4
    &&& s.math.nodes@[0] == (Expr::IntLit { int_val: 0 })
    &&& s.math.nodes@[1] == (Expr::Read { buf: 0, index: READ_INDEX })
    &&& s.math.nodes@[2] == (Expr::RealLit { real_val: DELTA })
    &&& s.math.nodes@[3] == (Expr::Binary {
        binary_op: BinaryOp::Add,
        lhs: INPUT_VALUE,
        rhs: DELTA_ID,
    })
    &&& s.math.outputs@.len() == 1 && s.math.outputs@[0].target == 1
    &&& s.math.outputs@[0].body == SUM_ID
    &&& s.numerics.mode == Mode::ExactAlgebraic && s.numerics.min_acc_dtype == Storage::F32
    &&& s.numerics.require_finite
    &&& s.numerics.default_tolerance == Some(
        TolerancePolicy::Bounded {
            abs_tol: if tight {
                HALF_DELTA
            } else {
                DELTA
            },
            rel_tol: ZERO,
            scale: ToleranceScale::Exact,
        },
    )
    &&& s.numerics.output_tolerance@ == seq![None, None]
}

pub(super) proof fn lemma_fma_constants()
    ensures
        real_dy(ZERO) == 0real,
        real_dy(DELTA) == two(-24),
        real_dy(HALF_DELTA) == two(-25),
        0real < two(-25) < two(-24) < two(103),
        two(104) == 2real * two(103),
        Storage::F32.finite(0x3f800000) && Storage::F32.decode(0x3f800000) == 1real,
        Storage::F32.finite(0x33800000) && Storage::F32.decode(0x33800000) == two(-24),
        Storage::F32.finite(0) && Storage::F32.decode(0) == 0real,
{
    reveal(vstd::arithmetic::power::pow);
    reveal(dy_to_rat);
    reveal(dy_int_to_rat);
    assert(real_dy(ZERO) == 0real && 0real < two(-25) < two(-24) < two(103) && two(104) == 2real
        * two(103) && Storage::F32.finite(0x3f800000) && Storage::F32.decode(0x3f800000) == 1real
        && Storage::F32.finite(0x33800000) && Storage::F32.decode(0x33800000) == two(-24)
        && Storage::F32.finite(0) && Storage::F32.decode(0) == 0real) by (compute);
}

pub(super) open spec fn fma_input(bits: int) -> InputState {
    InputState {
        dims: |_: u32| 0int,
        scalar_bits: |_: u32| 0int,
        tensors: |_: u32| bit_tensor(seq![1int], true, |_: Shape| bits),
    }
}

pub(super) proof fn lemma_fma_shape(s: &OpSpec, tight: bool, inp: &InputState)
    requires
        fma_spec(s, tight),
    ensures
        buffer_shape(s, inp, 0) == seq![1int],
        buffer_shape(s, inp, 1) == seq![1int],
        inside(seq![1int], seq![0int]),
        forall|p: Shape| #[trigger] inside(seq![1int], p) ==> p == seq![0int],
{
    assert(buffer_shape(s, inp, 0) =~= seq![1int]);
    assert(buffer_shape(s, inp, 1) =~= seq![1int]);
    assert forall|p: Shape| #[trigger] inside(seq![1int], p) implies p == seq![0int] by {
        assert(p[0] == 0);
        assert(p =~= seq![0int]);
    }
}

proof fn lemma_well_formed(s: &OpSpec, tight: bool)
    requires
        fma_spec(s, tight),
    ensures
        well_formed(s),
{
    assert(graph_ordered(s.math.nodes@));
    assert(expr_sort(s, 1, seq![], &READ_INDEX) == Some(Sort::Int));
    assert(expr_sort(s, 1, seq![], &INPUT_VALUE) == Some(Sort::Real));
    assert(expr_sort(s, 1, seq![], &DELTA_ID) == Some(Sort::Real));
    assert(expr_sort(s, 1, seq![], &s.math.outputs@[0].body) == Some(Sort::Real));
    lemma_fma_constants();
    assert(buffer_well_formed(s, 0) && buffer_well_formed(s, 1));
    assert(domain_well_formed(s));
    assert(effects_well_formed(s));
    assert(numerics_well_formed(s));
    assert(output_def_well_formed(s, 1, &s.math.outputs@[0].body));
    assert(math_well_formed(s));
}

/// Every finite encoding, including either zero, occurs in the domain of both contracts.
pub(super) proof fn lemma_fma_input(s: &OpSpec, tight: bool, bits: int)
    requires
        fma_spec(s, tight),
        Storage::F32.finite(bits),
    ensures
        input_valid(s, &fma_input(bits)),
        old_bits(&fma_input(bits), 0, seq![0int]) == bits,
{
    hide(well_formed);
    lemma_well_formed(s, tight);
    let inp = fma_input(bits);
    lemma_fma_shape(s, tight, &inp);
    assert(buffer_input_ok(s, &inp, 0) && buffer_input_ok(s, &inp, 1));
}

pub(super) proof fn lemma_fma_reference(s: &OpSpec, tight: bool, inp: &InputState)
    requires
        fma_spec(s, tight),
        input_valid(s, inp),
    ensures
        Storage::F32.finite(old_bits(inp, 0, seq![0int])),
        ({
            let v = eval_expr(s, inp, seq![0int], seq![], &s.math.outputs@[0].body);
            &&& v is Real && value_valid(v)
            &&& value_to_number(v).x == Storage::F32.decode(old_bits(inp, 0, seq![0int])) + two(-24)
            &&& reference_finite_storable(Storage::F32, v)
        }),
{
    lemma_fma_shape(s, tight, inp);
    lemma_fma_constants();
    let sh = seq![1int];
    let pos = seq![0int];
    assert(buffer_input_ok(s, inp, 0));
    assert(old_bits(inp, 0, pos) == ((inp.tensors)(0).at)(pos));
    lemma_f32_range(old_bits(inp, 0, pos));
    reveal_with_fuel(size, 2);
    assert(size(sh.skip(1)) == 1);
    vstd::arithmetic::mul::lemma_mul_basics(1);
    assert(size(sh) == 1);
    assert(coord(sh, 0) =~= pos);
    reveal_with_fuel(eval_node, 3);
    let x = Storage::F32.decode(old_bits(inp, 0, pos));
    assert(eval_expr(s, inp, pos, seq![], &s.math.outputs@[0].body) == Value::Real(
        exact(x).plus(exact(two(-24))),
    ));
}

pub(super) proof fn lemma_fma_valid(s: &OpSpec, tight: bool)
    requires
        fma_spec(s, tight),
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
    hide(well_formed);
    hide(domain_assumptions);
    lemma_fma_constants();
    lemma_fma_input(s, tight, 0x3f800000);
    assert(input_domain_nonempty(s));
    assert forall|inp: InputState| #[trigger] input_valid(s, &inp) implies buffer_shape(s, &inp, 0)
        == seq![1int] && buffer_shape(s, &inp, 1) == seq![1int] by {
        lemma_fma_shape(s, tight, &inp);
    }
    assert forall|inp: InputState|
        domain_assumptions(s, &inp) && constraints_hold(s, &inp) implies outputs_defined(
        s,
        &inp,
    ) by {
        lemma_fma_shape(s, tight, &inp);
        lemma_fma_reference(s, tight, &inp);
        assert(positive(buffer_shape(s, &inp, 1)));
    }
}

/// Compare with x itself. The same argument also covers the incorrect zero addend:
/// its rounded value equals x numerically, so the physical budget alone cannot reject it.
pub(super) proof fn lemma_fma_result(arch: TargetArch, x: int, addend: int) -> (y: int)
    requires
        Storage::F32.finite(x),
        addend == 0x33800000 || addend == 0,
    ensures
        fma_rn_f32(arch, x, 0x3f800000, addend).allows(y),
        forall|r: int| #[trigger] fma_rn_f32(arch, x, 0x3f800000, addend).allows(r) ==> r == y,
        Storage::F32.finite(y),
        ({
            let t = Storage::F32;
            let fused = t.decode(x) * t.decode(0x3f800000) + t.decode(addend);
            let reference = t.decode(x) + two(-24);
            &&& t.castable(fused)
            &&& (fused == reference) == (addend == 0x33800000)
            &&& abs(t.decode(y) - reference) <= two(-24)
        }),
{
    lemma_fma_constants();
    lemma_f32_range(x);
    let t = Storage::F32;
    assert(t.decode(x) * t.decode(0x3f800000) == t.decode(x)) by (nonlinear_arith)
        requires
            t.decode(0x3f800000) == 1real,
    ;
    let y = lemma_fma_singleton(arch, x, 0x3f800000, addend);
    lemma_fma_nearest(arch, x, 0x3f800000, addend, y, x);
    y
}

proof fn lemma_budget(s: &OpSpec, tight: bool, inp: &InputState, exec: &Execution)
    requires
        fma_spec(s, tight),
        input_valid(s, inp),
    ensures
        outputs_numeric_satisfied(s, inp, exec) == {
            let y = (exec.bits)(1, seq![0int]);
            let reference = Storage::F32.decode(old_bits(inp, 0, seq![0int])) + two(-24);
            Storage::F32.finite(y) && abs(Storage::F32.decode(y) - reference) <= if tight {
                two(-25)
            } else {
                two(-24)
            }
        },
{
    lemma_fma_constants();
    lemma_fma_shape(s, tight, inp);
    lemma_fma_reference(s, tight, inp);
    let pos = seq![0int];
    let body = &s.math.outputs@[0].body;
    let y = (exec.bits)(1, pos);
    let reference = Storage::F32.decode(old_bits(inp, 0, pos)) + two(-24);
    let budget = if tight {
        two(-25)
    } else {
        two(-24)
    };
    assert(output_value_ok(s, inp, exec, 1, pos, body) == (Storage::F32.finite(y) && abs(
        Storage::F32.decode(y) - reference,
    ) <= budget));
    if output_value_ok(s, inp, exec, 1, pos, body) {
        assert(outputs_numeric_satisfied(s, inp, exec));
    } else if outputs_numeric_satisfied(s, inp, exec) {
        assert(output_value_ok(s, inp, exec, 1, pos, body));
    }
}

pub(super) proof fn lemma_fma_outputs(
    s: &OpSpec,
    inp: &InputState,
    exec: &Execution,
    arch: TargetArch,
    addend: int,
)
    requires
        fma_spec(s, false),
        input_valid(s, inp),
        addend == 0x33800000 || addend == 0,
        fma_rn_f32(arch, old_bits(inp, 0, seq![0int]), 0x3f800000, addend).allows(
            (exec.bits)(1, seq![0int]),
        ),
    ensures
        outputs_numeric_satisfied(s, inp, exec),
        ({
            let t = Storage::F32;
            let x = t.decode(old_bits(inp, 0, seq![0int]));
            let v = eval_expr(s, inp, seq![0int], seq![], &s.math.outputs@[0].body);
            &&& v is Real && value_valid(v)
            &&& value_to_number(v).x == x + two(-24)
            &&& (value_to_number(v).x == x * t.decode(0x3f800000) + t.decode(addend)) == (addend
                == 0x33800000)
        }),
{
    hide(outputs_numeric_satisfied);
    lemma_fma_reference(s, false, inp);
    lemma_fma_result(arch, old_bits(inp, 0, seq![0int]), addend);
    lemma_budget(s, false, inp, exec);
}

/// At x = 1 the midpoint rounds down to the even word, exactly exhausting the budget.
pub(super) proof fn lemma_fma_tie(arch: TargetArch)
    ensures
        fma_rn_f32(arch, 0x3f800000, 0x3f800000, 0x33800000).allows(0x3f800000),
        forall|y: int| #[trigger]
            fma_rn_f32(arch, 0x3f800000, 0x3f800000, 0x33800000).allows(y) ==> y == 0x3f800000,
        forall|y: int| #[trigger]
            fma_rn_f32(arch, 0x3f800000, 0x3f800000, 0).allows(y) ==> y == 0x3f800000,
{
    let one = 0x3f800000int;
    lemma_fma_constants();
    lemma_fma_exact(one, one, 0x33800000);
    lemma_fma_exact(one, one, 0);
    let y = lemma_fma_result(arch, one, 0x33800000);
    let unchanged = lemma_fma_result(arch, one, 0);
    reveal(vstd::arithmetic::power::pow);
    reveal(dy_int_to_rat);
    reveal(rat_mul);
    reveal(rat_add);
    reveal(rat_sub);
    reveal(rat_abs);
    reveal(rat_le);
    reveal(rat_lt);
    assert({
        let one = 0x3f800000int;
        &&& Storage::F32.sign_bit() == 0x80000000
        &&& rn_cell(Storage::F32, one, fma_exact(one, one, 0x33800000), false)
        &&& rn_cell(Storage::F32, one, fma_exact(one, one, 0), false)
    }) by (compute);
    lemma_rn_cell_unique(y, one, fma_exact(one, one, 0x33800000), false);
    lemma_rn_cell_unique(unchanged, one, fma_exact(one, one, 0), false);
}

pub(super) proof fn lemma_fma_at_one(s: &OpSpec, tight: bool, exec: &Execution)
    requires
        fma_spec(s, tight),
        (exec.bits)(1, seq![0int]) == 0x3f800000,
    ensures
        input_valid(s, &fma_input(0x3f800000)),
        old_bits(&fma_input(0x3f800000), 0, seq![0int]) == 0x3f800000,
        outputs_numeric_satisfied(s, &fma_input(0x3f800000), exec) == !tight,
{
    hide(outputs_numeric_satisfied);
    lemma_fma_constants();
    lemma_fma_input(s, tight, 0x3f800000);
    lemma_budget(s, tight, &fma_input(0x3f800000), exec);
}

fn fma_buffer_example() -> (b: BufferDecl)
    ensures
        fma_buffer(&b),
{
    let shape = vec![Extent::Const { val: 1 }];
    proof {
        assert(shape@ =~= seq![Extent::Const { val: 1 }]);
    }
    BufferDecl { dtype: Storage::F32, shape, value_range: None, elem_invariant: None }
}

pub(super) fn fma_spec_example(tight: bool) -> (s: OpSpec)
    ensures
        fma_spec(&s, tight),
        spec_valid(&s),
{
    let s = OpSpec {
        domain: Domain {
            dims: vec![],
            scalars: vec![],
            constraints: vec![],
            buffers: vec![fma_buffer_example(), fma_buffer_example()],
        },
        effects: Effects {
            access: vec![Access::In, Access::Out],
            null_slot_protected: vec![false, false],
        },
        math: Math {
            nodes:
                vec![
                Expr::IntLit { int_val: 0 },
                Expr::Read { buf: 0, index: READ_INDEX },
                Expr::RealLit { real_val: DELTA },
                Expr::Binary { binary_op: BinaryOp::Add, lhs: INPUT_VALUE, rhs: DELTA_ID },
            ],
            outputs: vec![OutputDef { target: 1, body: SUM_ID }],
        },
        numerics: Numerics {
            mode: Mode::ExactAlgebraic,
            min_acc_dtype: Storage::F32,
            require_finite: true,
            default_tolerance: Some(
                TolerancePolicy::Bounded {
                    abs_tol: if tight {
                        HALF_DELTA
                    } else {
                        DELTA
                    },
                    rel_tol: ZERO,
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
        lemma_fma_valid(&s, tight);
    }
    s
}

fn fma_budget_example(arch: TargetArch) {
    let normal = fma_spec_example(false);
    let tight = fma_spec_example(true);
    proof {
        let one = 0x3f800000int;
        let inp = fma_input(one);
        let exec = Execution {
            acc_dtype: Storage::F32,
            bits: |_: u32, _: Shape| one,
            writes: |b: u32, p: Shape|
                if b == 1 && p == seq![0int] {
                    1nat
                } else {
                    0nat
                },
        };
        lemma_fma_tie(arch);
        assert(fma_rn_f32(arch, one, one, 0x33800000).allows((exec.bits)(1, seq![0int])));
        lemma_fma_at_one(&normal, false, &exec);
        lemma_fma_at_one(&tight, true, &exec);
        assert(input_valid(&normal, &inp) && input_valid(&tight, &inp));
        assert(outputs_numeric_satisfied(&normal, &inp, &exec));
        assert(!outputs_numeric_satisfied(&tight, &inp, &exec));
    }
}

} // verus!
