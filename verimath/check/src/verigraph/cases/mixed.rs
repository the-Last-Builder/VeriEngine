#[cfg(test)]
mod tests {
    use super::super::tests::*;

    fn rotary(tol: TolerancePolicy, invariant: Uniqueness, limit: i128) -> OpSpec {
        let mut d = Dag::new();
        let p = d.coord();
        let position = d.read(0, p);
        let width = d.int(8);
        let idx = d.binary(BinaryOp::Mod, position, width);
        let x = d.read(1, idx);
        let y = d.read(2, idx);
        // Gather each pair by its exact index and rotate at the destination.
        // The guard proves the native series argument is zero at the origin.
        let origin = d.int(0);
        let at_origin = d.binary(BinaryOp::Eq, p, origin);
        let angle = d.unary(UnaryOp::ToReal, p);
        let sin0 = d.unary(UnaryOp::Sin, angle);
        let cos0 = d.unary(UnaryOp::Cos, angle);
        let sin_table = d.read(3, p);
        let cos_table = d.read(4, p);
        let sin = d.select(at_origin, sin0, sin_table);
        let cos = d.select(at_origin, cos0, cos_table);
        let xc = d.binary(BinaryOp::Mul, x, cos);
        let xs = d.binary(BinaryOp::Mul, x, sin);
        let yc = d.binary(BinaryOp::Mul, y, cos);
        let ys = d.binary(BinaryOp::Mul, y, sin);
        let first = d.binary(BinaryOp::Sub, xc, ys);
        let second = d.binary(BinaryOp::Add, xs, yc);
        let gate = d.unary(UnaryOp::Silu, first);
        let gated = d.binary(BinaryOp::Mul, gate, second);
        let mut indices = buf(Storage::U32, 8, range(0, limit));
        indices.elem_invariant = Some(invariant);
        let input = || (buf(Storage::Bf16, 8, range(-1, 1)), Access::In);
        let mut s = d.finish(
            vec![
                (indices, Access::In),
                input(),
                input(),
                input(),
                input(),
                (buf(Storage::Bf16, 8, None), Access::Out),
                (buf(Storage::U32, 8, None), Access::Out),
            ],
            &[(5, gated), (6, idx)],
            tol,
        );
        s.numerics.output_tolerance[6] = Some(TolerancePolicy::ExactBits);
        s
    }

    #[test]
    fn indexed_rotary_tables_feed_a_bf16_silu_gate_with_exact_indices() {
        for (invariant, limit) in [(Uniqueness::Unique, 15), (Uniqueness::UniqueExcept(0), 3)] {
            let s = rotary(budget(-4), invariant, limit);
            let g = single(&s, rotary(TolerancePolicy::ExactBits, invariant, limit));
            let c = pass(&s, &g);
            assert_eq!(c.verified_outputs, vec![5, 6]);
            let r = propagate_chain_envelopes(&s, &g).unwrap();
            assert!(dy_lt(dy(0, 0), r[5].unwrap().envelope.max_abs_err));
            let indices = r[6].unwrap();
            assert_eq!(Some(indices.concrete), range(0, 7));
            assert_eq!(indices.envelope.max_abs_err.m, 0);
        }
    }

    #[test]
    fn integer_invariants_need_a_witness_and_cannot_be_strengthened_by_a_call() {
        let s = rotary(budget(0), Uniqueness::Unique, 3);
        let g = single(&s, rotary(budget(-8), Uniqueness::Unique, 3));
        assert!(matches!(
            verify_graph_decomposition(&s, &g),
            GraphVerdict::Inconclusive(GraphInconclusive::Unsupported {
                reason: UnsupportedReason::DomainNonEmptinessUnproved
            })
        ));
        assert!(matches!(
            propagate_chain_envelopes(&s, &g),
            Err(ChainError::Inconclusive(GraphInconclusive::Unsupported {
                reason: UnsupportedReason::DomainNonEmptinessUnproved
            }))
        ));
        let s = rotary(budget(0), Uniqueness::UniqueExcept(0), 15);
        let g = single(&s, rotary(budget(-8), Uniqueness::Unique, 15));
        assert!(matches!(
            propagate_chain_envelopes(&s, &g),
            Err(ChainError::Inconclusive(_))
        ));
    }

    fn signed_guards() -> OpSpec {
        use BinaryOp::*;
        let mut d = Dag::new();
        let pos = d.coord();
        let a = d.read(0, pos);
        let b = d.read(1, pos);
        let product = d.binary(Mul, a, b);
        let bound = d.int(4);
        let low = d.int(-5);
        let raised = d.binary(Max, product, low);
        let clipped = d.binary(Min, raised, bound);
        let left = d.binary(Lt, a, b);
        let right = d.binary(Gt, a, b);
        let unequal = d.binary(Or, left, right);
        let different = d.binary(Ne, a, b);
        let same = d.binary(Eq, unequal, different);
        let before = d.binary(Le, pos, bound);
        let after = d.binary(Ge, pos, bound);
        let include = d.binary(Ne, before, after);
        let cond = d.binary(And, same, include);
        let out = d.select(cond, clipped, a);
        let fractional = Some(CoreValueRange {
            lo: dy(-5, -1),
            hi: dy(7, -1),
        });
        d.finish(
            vec![
                (buf(Storage::I32, 8, fractional), Access::In),
                (buf(Storage::I32, 8, range(-4, 1)), Access::In),
                (buf(Storage::I32, 8, None), Access::Out),
                (buf(Storage::I32, 8, None), Access::Out),
            ],
            &[(2, product), (3, out)],
            TolerancePolicy::ExactBits,
        )
    }

    #[test]
    fn signed_corners_fractional_bounds_and_unknown_boolean_guards() {
        let s = signed_guards();
        let g = single(&s, signed_guards());
        let c = pass(&s, &g);
        let r = propagate_chain_envelopes(&s, &g).unwrap();
        assert_eq!(Some(r[0].unwrap().concrete), range(-2, 3));
        assert_eq!(Some(r[2].unwrap().concrete), range(-12, 8));
        assert_eq!(Some(r[3].unwrap().concrete), range(-5, 4));
        assert!(c.output_envelopes.iter().all(|(_, e)| e.max_abs_err.m == 0));
    }

    #[test]
    fn padded_tail_reads_require_a_strict_coordinate_bound() {
        let build = |op, reverse, tol| {
            let mut d = Dag::new();
            let i = d.coord();
            let n = d.push(Expr::Length { buf: 0, axis: 0 });
            let x = d.read(0, i);
            let pad = d.real(-2);
            let out = if reverse {
                let skip = d.binary(op, n, i);
                d.select(skip, pad, x)
            } else {
                let inside = d.binary(op, i, n);
                d.select(inside, x, pad)
            };
            d.finish(
                vec![
                    (buf(Storage::F32, 3, range(-1, 1)), Access::In),
                    (buf(Storage::F32, 8, None), Access::Out),
                ],
                &[(1, out)],
                tol,
            )
        };
        for (op, reverse) in [(BinaryOp::Lt, false), (BinaryOp::Le, true)] {
            let s = build(op, reverse, budget(-8));
            let g = single(&s, build(op, reverse, budget(-20)));
            let e = pass(&s, &g).output_envelopes[0].1;
            assert_eq!((e.ideal_lo, e.ideal_hi), (dy(-2, 0), dy(1, 0)));
        }
        let s = build(BinaryOp::Le, false, budget(-8));
        let g = single(&s, build(BinaryOp::Le, false, budget(-20)));
        assert!(matches!(
            verify_graph_decomposition(&s, &g),
            GraphVerdict::Inconclusive(_)
        ));
    }

    #[test]
    fn integer_cast_checks_the_half_precision_finite_limit() {
        let build = |limit: i128, tol| {
            let mut d = Dag::new();
            let p = d.coord();
            let arg = d.read(0, p);
            let y = d.push(Expr::Cast {
                to: Storage::F16,
                arg,
            });
            d.finish(
                vec![
                    (buf(Storage::I32, 4, range(-limit, limit)), Access::In),
                    (buf(Storage::F32, 4, None), Access::Out),
                ],
                &[(1, y)],
                tol,
            )
        };
        let s = build(65504, budget(-8));
        let g = single(&s, build(65504, budget(-20)));
        let e = pass(&s, &g).output_envelopes[0].1;
        assert!(dy_le(e.max_abs_err, dy(1, -20)));
        let s = build(65505, budget(-8));
        let g = single(&s, build(65505, budget(-20)));
        assert!(matches!(
            propagate_chain_envelopes(&s, &g),
            Err(ChainError::Inconclusive(_))
        ));
    }

    #[test]
    fn boolean_short_circuit_skips_invalid_integer_remainders() {
        let build = || {
            let mut d = Dag::new();
            let zero = d.int(0);
            let i = d.coord();
            let bad = d.binary(BinaryOp::Mod, i, zero);
            let guard = d.binary(BinaryOp::Eq, bad, zero);
            let yes = d.push(Expr::BoolLit { bool_val: true });
            let no = d.unary(UnaryOp::Not, yes);
            let a = d.binary(BinaryOp::And, no, guard);
            let b = d.binary(BinaryOp::Or, yes, guard);
            let first = d.binary(BinaryOp::Eq, i, zero);
            let always = d.select(first, yes, b);
            let never = d.select(first, a, no);
            let val = d.select(never, bad, i);
            let out = d.select(always, val, bad);
            d.finish(
                vec![(buf(Storage::U32, 4, None), Access::Out)],
                &[(0, out)],
                TolerancePolicy::ExactBits,
            )
        };
        let s = build();
        let g = single(&s, build());
        let c = pass(&s, &g);
        assert_eq!(c.output_envelopes[0].1.max_abs_err.m, 0);
    }
}
