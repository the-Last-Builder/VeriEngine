#[cfg(test)]
mod tests {
    use super::super::tests::*;

    fn after_perturbation(
        r: Option<CoreValueRange>,
        f: impl Fn(&mut Dag, ValueId) -> ValueId,
    ) -> (OpSpec, GraphSpec) {
        let reference = element(8, r, budget(0), &f);
        let mut slots = slots(&reference);
        slots.push(scratch(Storage::F32, 8));
        let copy = element(8, r, budget(-10), |_, x| x);
        let op = element(8, None, budget(-30), f);
        let calls = vec![bind(copy, &[0, 2]), bind(op, &[2, 1])];
        (
            reference,
            GraphSpec {
                slots,
                states: vec![],
                calls,
            },
        )
    }

    #[test]
    fn bounded_activations_and_signed_exponential() {
        for (op, lower, upper, max_error) in [
            (UnaryOp::Sigmoid, 0, 1, -11),
            (UnaryOp::Tanh, -1, 1, -9),
            (UnaryOp::Silu, -2, 2, -9),
            (UnaryOp::Exp, 0, 8, -7),
        ] {
            let (s, g) = after_perturbation(range(-2, 2), |d, x| d.unary(op, x));
            let cert = pass(&s, &g);
            let e = cert.output_envelopes[0].1;
            assert!(dy_le(dy(lower, 0), e.ideal_lo) && dy_le(e.ideal_hi, dy(upper, 0)));
            assert!(dy_lt(dy(0, 0), e.max_abs_err) && dy_lt(e.max_abs_err, dy(1, max_error)));
            if matches!(op, UnaryOp::Exp) {
                assert!(dy_lt(dy(1, -3), e.ideal_lo));
                assert!(dy_lt(dy(7, 0), e.ideal_hi));
            }
        }
    }

    #[test]
    fn log_and_root_use_the_perturbed_lower_endpoint() {
        for op in [UnaryOp::Log, UnaryOp::Sqrt] {
            let (s, g) = after_perturbation(range(1, 4), |d, x| d.unary(op, x));
            let e = pass(&s, &g).output_envelopes[0].1;
            if matches!(op, UnaryOp::Sqrt) {
                assert!(dy_le(dy(1, 0), e.ideal_lo) && dy_le(e.ideal_hi, dy(2, 0)));
                assert!(dy_lt(e.max_abs_err, dy(1, -10)));
            } else {
                assert!(dy_le(dy(0, 0), e.ideal_lo) && dy_lt(e.ideal_hi, dy(3, -1)));
                assert!(dy_lt(dy(1, -10), e.max_abs_err) && dy_lt(e.max_abs_err, dy(1, -9)));
            }
            let near_zero = Some(CoreValueRange {
                lo: dy(1, -11),
                hi: dy(2, 0),
            });
            let (s, g) = after_perturbation(near_zero, |d, x| d.unary(op, x));
            assert!(matches!(
                verify_graph_decomposition(&s, &g),
                GraphVerdict::Inconclusive(_)
            ));
        }
    }

    #[test]
    fn signed_division_rejects_a_possible_zero() {
        let divide = |d: &mut Dag, x| {
            let one = d.real(1);
            d.binary(BinaryOp::Div, one, x)
        };
        let (s, g) = after_perturbation(range(-4, -1), divide);
        let e = pass(&s, &g).output_envelopes[0].1;
        assert!(dy_le(dy(-1, 0), e.ideal_lo));
        assert!(dy_le(e.ideal_hi, dy(-1, -2)));
        let near_zero = Some(CoreValueRange {
            lo: dy(-4, 0),
            hi: dy(-1, -11),
        });
        for r in [range(-4, 1), near_zero] {
            let (s, g) = after_perturbation(r, divide);
            assert!(matches!(
                verify_graph_decomposition(&s, &g),
                GraphVerdict::Inconclusive(_)
            ));
        }
    }

    #[test]
    fn min_max_and_guard_joins_take_the_larger_operand_error() {
        for op in [BinaryOp::Min, BinaryOp::Max] {
            let (s, g) = after_perturbation(range(-1, 1), |d, x| {
                let two = d.real(2);
                let scaled = d.binary(BinaryOp::Mul, x, two);
                let extreme = d.binary(op, x, scaled);
                let p = d.coord();
                let cutoff = d.int(4);
                let mask = d.binary(BinaryOp::Lt, p, cutoff);
                d.select(mask, extreme, x)
            });
            let e = pass(&s, &g).output_envelopes[0].1;
            assert!(dy_le(dy(2, -10), e.max_abs_err) && dy_lt(e.max_abs_err, dy(3, -10)));
            let (lo, hi) = if matches!(op, BinaryOp::Min) {
                (-2, 1)
            } else {
                (-1, 2)
            };
            assert!(dy_le(dy(lo, 0), e.ideal_lo) && dy_le(e.ideal_hi, dy(hi, 0)));
        }
    }

    #[test]
    fn rounding_at_a_cast_composes_with_the_incoming_error() {
        let mut prev = dy(1, -10);
        for to in [Storage::F32, Storage::F16, Storage::Bf16] {
            let (s, g) = after_perturbation(range(-1, 1), |d, arg| d.push(Expr::Cast { to, arg }));
            let e = pass(&s, &g).output_envelopes[0].1;
            assert!(dy_lt(prev, e.max_abs_err));
            prev = e.max_abs_err;
        }
    }

    #[test]
    fn static_guards_skip_undefined_branches_and_extrema_bound_the_result() {
        let build = |tol| {
            element(8, range(-1, 1), tol, |d, x| {
                let z = d.real(0);
                let invalid = d.unary(UnaryOp::Log, z);
                let flag = d.push(Expr::BoolLit { bool_val: false });
                let enabled = d.unary(UnaryOp::Not, flag);
                let a = d.select(flag, invalid, x);
                let b = d.select(enabled, a, invalid);
                let zero = d.binary(BinaryOp::Max, b, z);
                let one = d.real(1);
                d.binary(BinaryOp::Min, one, zero)
            })
        };
        let s = build(budget(-10));
        let g = single(&s, build(budget(-20)));
        let e = pass(&s, &g).output_envelopes[0].1;
        assert_eq!(e.ideal_lo.m, 0);
        assert!(dy_le(e.ideal_hi, dy(1, 0)));
    }

    #[test]
    fn trigonometric_envelopes_separate_error_bounds_from_native_existence() {
        for op in [UnaryOp::Sin, UnaryOp::Cos] {
            let (s, g) = after_perturbation(range(-2, 2), |d, x| d.unary(op, x));
            let identity = element(8, range(-2, 2), budget(-8), |_, x| x);
            let copy = single(&identity, element(8, range(-2, 2), budget(-10), |_, x| x));
            let input = propagate_chain_envelopes(&identity, &copy).unwrap()[1]
                .unwrap()
                .envelope;
            let e = cut_env::trig_envelope(op, input).unwrap();
            assert_eq!((e.ideal_lo, e.ideal_hi), (dy(-1, 0), dy(1, 0)));
            assert_eq!(e.max_abs_err, input.max_abs_err);
            assert!(matches!(
                verify_graph_decomposition(&s, &g),
                GraphVerdict::Inconclusive(GraphInconclusive::Unsupported { .. })
            ));

            let zero = |tol| element(8, range(0, 0), tol, |d, x| d.unary(op, x));
            let reference = zero(budget(-8));
            let graph = single(&reference, zero(budget(-20)));
            let e = pass(&reference, &graph).output_envelopes[0].1;
            let expected = if matches!(op, UnaryOp::Sin) { 0 } else { 1 };
            assert_eq!((e.ideal_lo.m, e.ideal_hi.m), (expected, expected));
        }
    }
}
