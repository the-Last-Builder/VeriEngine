#[cfg(test)]
mod tests {
    use super::super::tests::*;
    use BinaryOp::{Add, Div, FloorDiv, Le, Mod, Mul, Sub};
    use ReduceKind::{Max, Min, Sum};
    use UnaryOp::{Exp, Log};

    fn causal(tol: TolerancePolicy) -> OpSpec {
        let mut d = Dag::new();
        let p = d.coord();
        let width = d.int(4);
        let q = d.binary(FloorDiv, p, width);
        let key = d.binary(Mod, p, width);
        let k = d.push(Expr::Local { depth: 0 });
        let base = d.binary(Mul, q, width);
        let pos = d.binary(Add, base, k);
        let score = d.read(0, pos);
        let active = d.binary(Le, k, q);
        let floor = d.real(-1);
        let masked = d.select(active, score, floor);
        let peak = d.reduce(Max, 4, masked);
        let centered = d.binary(Sub, score, peak);
        let weight = d.unary(Exp, centered);
        let zero = d.real(0);
        let mass = d.select(active, weight, zero);
        let denom = d.reduce(Sum, 4, mass);
        let x = d.read(0, p);
        let delta = d.binary(Sub, x, peak);
        let num = d.unary(Exp, delta);
        let ratio = d.binary(Div, num, denom);
        let visible = d.binary(Le, key, q);
        let out = d.select(visible, ratio, zero);
        d.finish(
            vec![
                (buf(Storage::F32, 16, range(-1, 1)), Access::In),
                (buf(Storage::F32, 16, None), Access::Out),
            ],
            &[(1, out)],
            tol,
        )
    }

    #[test]
    fn causal_softmax_includes_the_first_visible_key_in_every_row() {
        let s = causal(budget(-12));
        let g = single(&s, causal(budget(-20)));
        let e = pass(&s, &g).output_envelopes[0].1;
        assert_eq!(e.ideal_lo.m, 0);
        assert!(dy_le(dy(1, 0), e.ideal_hi));
        assert!(dy_le(e.max_abs_err, dy(1, -20)));
    }

    fn partial_score(d: &mut Dag, level: Option<u32>) -> ValueId {
        let block = match level {
            Some(depth) => d.push(Expr::Local { depth }),
            None => d.coord(),
        };
        let width = d.int(4);
        let offset = d.binary(Mul, block, width);
        let k = d.push(Expr::Local { depth: 0 });
        let pos = d.binary(Add, offset, k);
        d.read(0, pos)
    }

    fn partial_lse(d: &mut Dag, nested: bool) -> ValueId {
        let x = partial_score(d, nested.then_some(1));
        let peak = d.reduce(Max, 4, x);
        let inner = partial_score(d, nested.then_some(2));
        let inner_peak = d.reduce(Max, 4, inner);
        let delta = d.binary(Sub, x, inner_peak);
        let exp = d.unary(Exp, delta);
        let mass = d.reduce(Sum, 4, exp);
        let log = d.unary(Log, mass);
        d.binary(Add, peak, log)
    }

    fn merge_lse(d: &mut Dag, materialized: bool) -> ValueId {
        let x = if materialized {
            let k = d.push(Expr::Local { depth: 0 });
            d.read(0, k)
        } else {
            partial_lse(d, true)
        };
        let max = d.reduce(Max, 2, x);
        let z = d.binary(Sub, x, max);
        let exp = d.unary(Exp, z);
        let mass = d.reduce(Sum, 2, exp);
        let log = d.unary(Log, mass);
        d.binary(Add, max, log)
    }

    fn unary_reduction(
        d: Dag,
        x: ValueId,
        n: u64,
        m: u64,
        r: Option<CoreValueRange>,
        tol: TolerancePolicy,
    ) -> OpSpec {
        d.finish(
            vec![
                (buf(Storage::F32, n, r), Access::In),
                (buf(Storage::F32, m, None), Access::Out),
            ],
            &[(1, x)],
            tol,
        )
    }

    #[test]
    fn split_kv_log_sum_exp_propagates_the_first_stage_error() {
        let mut d = Dag::new();
        let out = merge_lse(&mut d, false);
        let s = unary_reduction(d, out, 8, 1, range(-1, 1), budget(0));
        let mut d = Dag::new();
        let partial = partial_lse(&mut d, false);
        let first = unary_reduction(d, partial, 8, 2, range(-1, 1), budget(-24));
        let mut d = Dag::new();
        let merged = merge_lse(&mut d, true);
        let second = unary_reduction(d, merged, 2, 1, range(-2, 5), budget(-24));
        let mut slots = slots(&s);
        slots.push(scratch(Storage::F32, 2));
        let g = GraphSpec {
            slots,
            states: vec![],
            calls: vec![bind(first, &[0, 2]), bind(second, &[2, 1])],
        };
        let chain = propagate_chain_envelopes(&s, &g).unwrap();
        let c = pass(&s, &g);
        assert_eq!(c.call_count, 2);
        let output = chain[1].unwrap().envelope;
        assert_eq!(c.output_envelopes, vec![(1, output)]);
        assert!(dy_lt(
            chain[2].unwrap().envelope.max_abs_err,
            output.max_abs_err
        ));
    }

    fn reduce(n: u64, kind: ReduceKind, tol: TolerancePolicy) -> OpSpec {
        let mut d = Dag::new();
        let k = d.push(Expr::Local { depth: 0 });
        let x = d.read(0, k);
        let total = d.reduce(kind, n as i64, x);
        unary_reduction(d, total, n, 1, range(-2, 2), tol)
    }

    #[test]
    fn extrema_preserve_a_uniform_perturbation_while_sums_accumulate_it() {
        for n in [1, 16, 1024] {
            for kind in [Max, Min, Sum] {
                let mut s = reduce(n, kind, budget(2));
                s.domain.buffers[0].value_range = range(-1, 1);
                let mut slots = slots(&s);
                slots.push(scratch(Storage::F32, n));
                let copy = element(n, range(-1, 1), budget(-10), |_, x| x);
                let kernel = reduce(n, kind, budget(-25));
                let g = GraphSpec {
                    slots,
                    states: vec![],
                    calls: vec![bind(copy, &[0, 2]), bind(kernel, &[2, 1])],
                };
                let err = pass(&s, &g).output_envelopes[0].1.max_abs_err;
                let scale = if matches!(kind, Sum) { n as i128 } else { 1 };
                assert!(dy_le(dy(scale, -10), err) && dy_lt(err, dy(scale * 2, -10)));
            }
        }
    }

    #[test]
    fn a_shifted_extremum_uses_only_the_half_open_index_interval() {
        for kind in [Min, Max] {
            let build = |tol| {
                let mut d = Dag::new();
                let lo = d.int(2);
                let hi = d.int(6);
                let i = d.push(Expr::Local { depth: 0 });
                let body = d.unary(UnaryOp::ToReal, i);
                let out = d.push(Expr::Reduce { kind, lo, hi, body });
                d.finish(
                    vec![(buf(Storage::F32, 1, None), Access::Out)],
                    &[(0, out)],
                    tol,
                )
            };
            let s = build(budget(-12));
            let g = single(&s, build(budget(-20)));
            let e = pass(&s, &g).output_envelopes[0].1;
            assert_eq!((e.ideal_lo, e.ideal_hi), (dy(2, 0), dy(5, 0)));
        }
    }

    #[test]
    fn an_empty_extremum_has_no_defined_identity() {
        for kind in [Min, Max] {
            let mut s = reduce(1, kind, budget(-10));
            let mut k = reduce(1, kind, budget(-20));
            for op in [&mut s, &mut k] {
                let Expr::Reduce { hi, .. } = op.math.nodes[op.math.outputs[0].body.node as usize]
                else {
                    panic!("expected reduction")
                };
                op.math.nodes[hi.node as usize] = Expr::IntLit { int_val: 0 };
            }
            let g = single(&s, k);
            assert!(matches!(
                verify_graph_decomposition(&s, &g),
                GraphVerdict::Inconclusive(_)
            ));
        }
    }
}
