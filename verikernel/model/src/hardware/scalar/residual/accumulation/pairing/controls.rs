//! Range [1,4), first slot masked. At shift one both active ideal weights
//! are one. In the first active slot the mass sees 257/256 but the FMA sees
//! one. The two active V's differ, so swapping them preserves the ideal sum
//! but not the pairing obligation.
use super::*;
use verimath_model::analysis::exponential;
use verimath_model::opspec::value::quantity::Quantity;
use verimath_model::opspec::UnaryOp;

verus! {

spec fn samples() -> Samples {
    let z = Cut::point(0real);
    let u = Cut::point(1real);
    Samples {
        scores: seq![z, z, u, u],
        values: seq![z, u, u, z],
        active: seq![false, false, true, true],
    }
}

spec fn rows() -> Seq<Step> {
    seq![
        Step {
            weight: 0x80000000,
            value: 0x3f800000,
            half: Some(0x8000),
            wide: 0x80000000,
            out: Pair { numerator: 0, mass: 0 },
        },
        Step {
            weight: 0x3f808000,
            value: 0x3f800000,
            half: Some(0x3f80),
            wide: 0x3f800000,
            out: Pair { numerator: 0x3f800000, mass: 0x3f808000 },
        },
        Step {
            weight: 0x3f800000,
            value: 0,
            half: Some(0x3f80),
            wide: 0x3f800000,
            out: Pair { numerator: 0x3f800000, mass: 0x40004000 },
        },
    ]
}

// Keep the set-membership reasoning on these concrete operands separate
// from the quantification over sequence indices.
proof fn operations()
    ensures
        rows()[0].allowed(TargetArch::Sm90a, at(rows(), 0)),
        rows()[1].allowed(TargetArch::Sm90a, at(rows(), 1)),
        rows()[2].allowed(TargetArch::Sm90a, at(rows(), 2)),
{
    signed_zero_and_conversion();
    reveal(vstd::arithmetic::power::pow);
    reveal(dy_int_to_rat);
    reveal(dy_to_rat);
    reveal(rat_mul);
    reveal(rat_add);
    reveal(rat_sub);
    reveal(rat_abs);
    reveal(rat_le);
    reveal(rat_lt);
    assert({
        let t = Storage::F32;
        let b = Storage::Bf16;
        let h = spec_hw_profile(TargetArch::Sm90a);
        let zero = binary_value(t, 0);
        let neg = binary_value(t, 0x80000000);
        let one = binary_value(t, 0x3f800000);
        let w = binary_value(t, 0x3f808000);
        let d0 = rat_add(zero, neg);
        let p0 = rounding::fma_exact(0x80000000, 0x3f800000, 0);
        let d1 = rat_add(zero, w);
        let p1 = rounding::fma_exact(0x3f800000, 0x3f800000, 0);
        let d2 = rat_add(w, one);
        let p2 = rounding::fma_exact(0x3f800000, 0, 0x3f800000);
        &&& t.sign_bit() == 0x80000000 && t.finite(0) && t.finite(0x80000000)
        &&& t.finite(0x3f800000) && t.finite(0x3f808000) && t.finite(0x40004000)
        &&& b.finite(0x8000) && b.finite(0x3f80)
        &&& t.decode(0x80000000) == 0real && t.decode(0x3f808000) == 257real / 256real
        &&& t.decode(0x3f800000) == 1real
        &&& spec_hw_f32_finite(h, neg) && spec_hw_f32_finite(h, one)
        &&& b.castable(rat_real(one)) && rn_cell(b, 0x3f80, one, false)
        &&& spec_hw_bf16_cast_axiom(h, one, binary_value(b, 0x3f80))
        &&& t.castable(rat_real(d0)) && t.castable(rat_real(p0))
        &&& t.castable(rat_real(d1)) && t.castable(rat_real(p1))
        &&& t.castable(rat_real(d2)) && t.castable(rat_real(p2))
        &&& rn_cell(t, 0, d0, false) && rn_cell(t, 0, p0, false)
        &&& rn_cell(t, 0x3f808000, d1, false) && rn_cell(t, 0x3f800000, p1, false)
        &&& rn_cell(t, 0x40004000, d2, false) && rn_cell(t, 0x3f800000, p2, false)
        &&& spec_hw_f32_round_axiom(zero, d0, h.f32_add_rel, h.f32_subnormal_abs)
        &&& spec_hw_f32_round_axiom(zero, p0, h.f32_fma_rel, h.f32_subnormal_abs)
        &&& spec_hw_f32_round_axiom(w, d1, h.f32_add_rel, h.f32_subnormal_abs)
        &&& spec_hw_f32_round_axiom(one, p1, h.f32_fma_rel, h.f32_subnormal_abs)
        &&& spec_hw_f32_round_axiom(
            binary_value(t, 0x40004000),
            d2,
            h.f32_add_rel,
            h.f32_subnormal_abs,
        )
        &&& spec_hw_f32_round_axiom(one, p2, h.f32_fma_rel, h.f32_subnormal_abs)
    }) by (compute);
    vstd::set_lib::lemma_int_range(0, 65536);
    vstd::set_lib::lemma_int_range(0, 0x100000000);
    broadcast use ScalarResult::lemma_from_codes;

}

spec fn decoded_words() -> bool {
    let t = Storage::F32;
    &&& t.decode(0) == 0real && t.decode(0x80000000) == 0real
    &&& t.decode(0x3f800000) == 1real && t.decode(0x3f808000) == 257real / 256real
    &&& t.decode(0x40004000) == 513real / 256real
    &&& t.finite(0x3f000000) && t.decode(0x3f000000) == 0.5real
    &&& Storage::Bf16.decode(0x8000) == 0real && Storage::Bf16.decode(0x3f80) == 1real
}

proof fn words()
    ensures
        ordered(TargetArch::Sm90a, rows(), samples(), 1, 4),
        has_positive(rows(), 3),
        decoded_words(),
{
    hide(Step::allowed);
    reveal(vstd::arithmetic::power::pow);
    assert(decoded_words()) by (compute);
    operations();
    let arch = TargetArch::Sm90a;
    let s = rows();
    assert forall|i: int| 0 <= i < s.len() implies #[trigger] s[i].allowed(arch, at(s, i)) by {
        assert(i == 0 || i == 1 || i == 2);
    }
    assert(Storage::F32.decode(s[1].weight) > 0real);
    lemma_point(0real);
    lemma_point(1real);
    let xs = samples();
    assert forall|i: int|
        0 <= i < xs.active.len() && #[trigger] xs.active[i] implies xs.scores[i].wf()
        && xs.values[i].wf() by {
        assert(i == 2 || i == 3);
    }
    assert forall|i: int| 0 <= i < s.len() implies {
        let row = #[trigger] s[i];
        &&& Cut::point(Storage::F32.decode(row.value)) == xs.values[1 + i]
        &&& !xs.active[1 + i] ==> Storage::F32.decode(row.weight) == 0real
    } by {
        assert(i == 0 || i == 1 || i == 2);
    }
}

proof fn rejection() {
    words();
    let arch = TargetArch::Sm90a;
    let s = rows();
    let xs = samples();
    let z = Cut::point(0real);
    let u = Cut::point(1real);
    let short = seq![s[0], s[1]];
    assert forall|i: int| 0 <= i < short.len() implies #[trigger] short[i].allowed(
        arch,
        at(short, i),
    ) by {
        assert(i == 0 || i == 1);
        assert(s[i].allowed(arch, at(s, i)));
    }
    assert(admissible(arch, short));
    assert(!ordered(arch, short, xs, 1, 4));
    lemma_point(0real);
    lemma_point(1real);
    assert(u.above(0real) && !z.above(0real));
    let swapped = Samples { values: seq![z, u, z, u], ..xs };
    let repeated = Samples { values: seq![z, u, u, u], ..xs };
    let masked = Samples { active: seq![false, false, false, true], ..xs };
    assert(Storage::F32.decode(s[1].value) == 1real && Storage::F32.decode(s[2].value) == 0real);
    assert(!ordered(arch, s, swapped, 1, 4));
    assert(!ordered(arch, s, repeated, 1, 4));
    assert(Storage::F32.decode(s[1].weight) > 0real && Storage::F32.decode(s[1].wide) == 1real);
    assert(!ordered(arch, s, masked, 1, 4));
}

proof fn numerical()
    ensures
        sufficient(
            rows(),
            samples(),
            1,
            4,
            Cut::point(1real),
            0x3f000000,
            Cut::point(1real / 256real),
        ),
        samples().fold(1, 4, Cut::point(0real)).normalized() == Some(Cut::point(0.5real)),
{
    words();
    let arch = TargetArch::Sm90a;
    let s = rows();
    let xs = samples();
    let z = Cut::point(0real);
    let u = Cut::point(1real);
    let y = Cut::point(0.5real);
    let a = 1real / 512real;
    lemma_point(1real);
    lemma_point(0real);
    lemma_neg(u);
    exponential::lemma_exp_zero();
    lemma_mul_one(u);
    lemma_mul_zero(u);
    lemma_add_points(0real, 0real);
    lemma_add_points(0real, 1real);
    lemma_add_points(1real, 0real);
    lemma_add_points(1real, 1real);
    assert(xs.fold(1, 1, u) == Totals::zero());
    assert(xs.fold(1, 2, u) == Totals::zero());
    assert(xs.fold(1, 3, u) == (Totals { mass: u, numerator: u }));
    assert(xs.fold(1, 4, u) == (Totals { mass: Cut::point(2real), numerator: u }));
    assert(xs.active[2]);
    sums::lemma_normalized(xs, 1, 4, u);
    lemma_div_points(1real, 2real);
    lemma_add_points(0.5real, 0real);
    lemma_add_points(1real, -0.5real);
    lemma_add_points(0real, -0.5real);
    lemma_add_points(257real / 256real, -1real);
    lemma_mul_points(0real, 0.5real);
    lemma_mul_points(0real, -0.5real);
    lemma_mul_points(2real * a, 0.5real);
    lemma_mul_points(0.5real, 0real);
    lemma_add_points(-2real * a, 0real);
    assert(mismatch(s[0], xs, 1, u, y) == z && s[0].error(at(s, 0), y) == z);
    assert(mismatch(s[1], xs, 2, u, y) == Cut::point(a));
    assert(s[1].error(at(s, 1), y) == Cut::point(-2real * a));
    assert(mismatch(s[2], xs, 3, u, y) == z && s[2].error(at(s, 2), y) == z);
    lemma_abs_point(0real);
    lemma_abs_point(a);
    lemma_abs_point(-2real * a);
    lemma_add_points(0real, a);
    lemma_add_points(a, 2real * a);
    lemma_add_points(3real * a, 0real);
    assert(charges(s, xs, 1, 0, u, y) == z);
    assert(charges(s, xs, 1, 1, u, y) == z);
    assert(charges(s, xs, 1, 2, u, y) == Cut::point(3real * a));
    assert(charges(s, xs, 1, 3, u, y) == Cut::point(3real * a));
    lemma_add_points(3real * a, a);
    lemma_mul_points(2real * a, 513real / 256real);
    lemma_point_order(4real * a, 2real * a * (513real / 256real));
    // Omitting the nonzero final discrepancy would accept this tighter allocation.
    let tight = 3real / 1024real;
    lemma_mul_points(tight, 513real / 256real);
    lemma_point_order(4real * a, tight * (513real / 256real));
    assert(3real * a <= tight * (513real / 256real));
    assert(!sufficient(s, xs, 1, 4, u, 0x3f000000, Cut::point(tight)));
}

spec fn id(node: u32) -> ValueId {
    ValueId { node, output: 0 }
}

// Use the expression evaluator's actual zero-seeded folds. This graph uses
// only literals and locals, so the enclosing op and input are arbitrary.
spec fn graph() -> Seq<Expr> {
    seq![
        Expr::IntLit { int_val: 0 },
        Expr::IntLit { int_val: 1 },
        Expr::IntLit { int_val: 2 },
        Expr::IntLit { int_val: 3 },
        Expr::IntLit { int_val: 4 },
        Expr::Unary { unary_op: UnaryOp::ToReal, arg: id(0) },
        Expr::Unary { unary_op: UnaryOp::ToReal, arg: id(1) },
        Expr::Local { depth: 0 },
        Expr::Local { depth: 1 },
        Expr::Binary { binary_op: BinaryOp::Lt, lhs: id(7), rhs: id(2) },
        Expr::Binary { binary_op: BinaryOp::Lt, lhs: id(7), rhs: id(3) },
        Expr::Unary { unary_op: UnaryOp::Exp, arg: id(6) },
        Expr::If { cond: id(9), then_expr: id(5), else_expr: id(11) },
        Expr::If { cond: id(10), then_expr: id(6), else_expr: id(5) },
        Expr::Binary { binary_op: BinaryOp::Mul, lhs: id(12), rhs: id(13) },
        Expr::Binary { binary_op: BinaryOp::Add, lhs: id(8), rhs: id(12) },
        Expr::Binary { binary_op: BinaryOp::Add, lhs: id(8), rhs: id(14) },
        Expr::Fold { init: id(5), lo: id(1), hi: id(4), step: id(15) },
        Expr::Fold { init: id(5), lo: id(1), hi: id(4), step: id(16) },
        Expr::Binary { binary_op: BinaryOp::Div, lhs: id(18), rhs: id(17) },
    ]
}

spec fn folds() -> weighted::Sums {
    weighted::Sums {
        mass: weighted::Sum { step: id(15), acc: id(8), term: id(12) },
        numerator: weighted::Sum { step: id(16), acc: id(8), term: id(14) },
        weight: id(12),
        value: id(13),
    }
}

proof fn leaves(e: weighted::Environment, f: Seq<Value>, i: int)
    requires
        e.nodes == graph(),
        f.len() > 0,
        f[0] == Value::Int(i),
    ensures
        e.at(f, id(12)) == if i < 2 {
            Value::Real(exact(0real))
        } else {
            Quantity::exact(Cut::point(1real).exp()).value()
        },
        e.at(f, id(13)) == Value::Real(
            exact(
                if i < 3 {
                    1real
                } else {
                    0real
                },
            ),
        ),
{
    hide(Quantity::value);
    hide(Cut::wf);
    hide(Cut::point);
    hide(Cut::le);
    assert(e.at(f, id(0)) == Value::Int(0));
    assert(e.at(f, id(1)) == Value::Int(1));
    assert(e.at(f, id(2)) == Value::Int(2));
    assert(e.at(f, id(3)) == Value::Int(3));
    assert(e.at(f, id(5)) == Value::Real(exact(0real)));
    assert(e.at(f, id(6)) == Value::Real(exact(1real)));
    assert(e.at(f, id(7)) == Value::Int(i));
    assert(e.at(f, id(9)) == Value::Bool(i < 2));
    assert(e.at(f, id(10)) == Value::Bool(i < 3));
    assert(e.at(f, id(11)) == Quantity::exact(Cut::point(1real).exp()).value());
}

proof fn paired(e: weighted::Environment)
    requires
        e.nodes == graph(),
    ensures
        folds().paired(e, samples(), 1, 4),
{
    hide(Quantity::value);
    hide(Step::allowed);
    hide(expr::eval_node);
    hide(Cut::wf);
    hide(Cut::point);
    hide(Cut::le);
    let sums = folds();
    let xs = samples();
    let z = Cut::point(0real);
    let u = Cut::point(1real);
    words();
    lemma_point(0real);
    lemma_point(1real);
    lemma_abs_point(0real);
    lemma_abs_point(1real);
    lemma_point_order(0real, 0real);
    lemma_point_order(1real, 1real);
    quantity::lemma_value(Quantity::exact(u.exp()));
    assert forall|i: int, acc: Value| 1 <= i < 4 && value_valid(acc) implies #[trigger] sums.leaves(
        e,
        xs,
        i,
        acc,
    ) by {
        let f = seq![Value::Int(i), acc] + e.locals;
        leaves(e, f, i);
        sums::lemma_term(xs, i, z);
        assert(i == 1 || i == 2 || i == 3);
    }
}

proof fn quotient(env: weighted::Environment) {
    hide(Quantity::value);
    hide(Step::allowed);
    let e = weighted::Environment { nodes: graph(), ..env };
    let xs = samples();
    let u = Cut::point(1real);
    let sums = folds();
    paired(e);
    words();
    numerical();
    lemma_point(1real);
    assert(e.at(e.locals, id(0)) == Value::Int(0));
    assert(e.at(e.locals, id(1)) == Value::Int(1));
    assert(e.at(e.locals, id(4)) == Value::Int(4));
    assert(e.at(e.locals, id(5)) == Value::Real(exact(0real)));
    assert(xs.active[2]);
    lemma_point(1real / 256real);
    lemma_ordered_quotient(
        TargetArch::Sm90a,
        rows(),
        e,
        sums,
        xs,
        1,
        4,
        u,
        id(17),
        id(18),
        id(19),
        0x3f000000,
        Cut::point(1real / 256real),
    );
    assert(weighted::denotes(e.at(e.locals, id(19)), Cut::point(0.5real)));
}

} // verus!
