//! Causal GQA with contiguous [head, position, component] buffers. Import this
//! module by path and open, e.g., `s384_kv2::freeze()?.with(...)` for q, k, v, o.
#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

use verimath::{
    Contract, CoreDy, CoreValueRange, Real, Tensor, TolerancePolicy, ToleranceScale, Value,
    function,
};

const HEADS: u32 = 4;
const D: u32 = 128;
const ZERO: CoreDy = CoreDy { m: 0, e: 0 };
const RANGE: CoreValueRange = CoreValueRange {
    lo: CoreDy { m: -1, e: 0 },
    hi: CoreDy { m: 1, e: 0 },
};
const POLICY: TolerancePolicy = TolerancePolicy::Bounded {
    abs_tol: CoreDy {
        m: 900_719_925_474_099,
        e: -54,
    },
    rel_tol: ZERO,
    scale: ToleranceScale::Exact,
};

fn attention<'m>(
    q: Value<'m, Real, 1>,
    k: Value<'m, Real, 1>,
    v: Value<'m, Real, 1>,
    sequence: u32,
    kv_heads: u32,
) -> Value<'m, Real, 1> {
    // A logical [query head, query position, key position] domain, not a buffer.
    let pair = q.indices_in(u64::from(HEADS * sequence * sequence));
    let s = pair.integer_like(sequence.into());
    let width = pair.integer_like(D.into());
    let query = pair.floor_div(s);
    let i = query.floor_mod(s);
    let j = pair.floor_mod(s);
    let group = query
        .floor_div(s)
        .floor_div(pair.integer_like((HEADS / kv_heads).into()));
    let key = group * s + j;
    let q_base = query * width;
    let k_base = key * width;
    let dimension = width.real();
    let zero = dimension.dyadic_like(ZERO);
    let dot = zero.fold(0..D.into(), |d, acc| {
        acc + q.at(q_base + d) * k.at(k_base + d)
    });
    let weight = i.less(j).select(zero, (dot / dimension.sqrt()).exp());

    let out = q.indices();
    let width = out.integer_like(D.into());
    let first = out.floor_div(width) * out.integer_like(sequence.into());
    let component = out.floor_mod(width);
    let zero = q.dyadic_like(ZERO);
    let numerator = zero.fold(0..sequence.into(), |j, acc| {
        let p = first + j;
        acc + weight.at(p) * v.at(key.at(p) * width + component)
    });
    // At least j = 0 survives in every row, with strictly positive exp.
    let denominator = zero.fold(0..sequence.into(), |j, acc| acc + weight.at(first + j));
    numerator / denominator
}

macro_rules! reference {
    ($name:ident, $s:literal, $kv:literal) => {
        pub mod $name {
            use super::*;

            #[function(outputs(o))]
            pub fn gqa(q: Value<Real, 1>, k: Value<Real, 1>, v: Value<Real, 1>) -> Value<Real, 1> {
                attention(q, k, v, $s, $kv)
            }

            pub fn freeze() -> verimath::Result<verimath::Frozen<gqa::Definition>> {
                let o = Tensor::bf16([u64::from(HEADS * $s * D)]);
                let kv = Tensor::bf16([u64::from($kv * $s * D)]).range(RANGE);
                gqa::freeze(
                    gqa::Tensors {
                        q: o.range(RANGE),
                        k: kv,
                        v: kv,
                        o,
                    },
                    Contract::algebraic(POLICY),
                )
            }
        }
    };
}

reference!(s128_kv1, 128, 1);
reference!(s128_kv2, 128, 2);
reference!(s384_kv1, 384, 1);
reference!(s384_kv2, 384, 2);

#[cfg(test)]
mod tests {
    use super::*;
    use verimath::{Mode, OpSpec, Storage, ValueId};
    use verimath_model::opspec::{Access, BinaryOp, Expr, Extent, UnaryOp};

    #[test]
    fn grouped_causal_references() {
        macro_rules! check {
            ($case:ident, $s:literal, $kv:literal) => {{
                let op = $case::freeze().unwrap();
                op.with(|view| {
                    let m = view.math();
                    check_graph(op.data(), [m.q.id(), m.k.id(), m.v.id(), m.o.id()], $s, $kv);
                })
                .unwrap();
            }};
        }
        check!(s128_kv1, 128, 1);
        check!(s128_kv2, 128, 2);
        check!(s384_kv1, 384, 1);
        check!(s384_kv2, 384, 2);
    }

    // Inspect the actual output's dependencies. The model's exact evaluator is
    // spec-only; these checks do not execute an approximate host softmax.
    fn check_graph(spec: &OpSpec, [q, k, v, o]: [ValueId; 4], s: i64, kv: i64) {
        use BinaryOp::{Add, Div, FloorDiv, Lt, Mod, Mul};
        let q_len = (4 * s * 128) as u64;
        let kv_len = (kv * s * 128) as u64;
        let pairs = (4 * s * s) as u64;
        assert_eq!(
            spec.effects.access,
            [Access::In, Access::In, Access::In, Access::Out]
        );
        assert_eq!(spec.domain.buffers.len(), 4);
        assert!(spec.domain.scalars.is_empty());
        for (b, len) in [q_len, kv_len, kv_len, q_len].into_iter().enumerate() {
            let decl = &spec.domain.buffers[b];
            assert_eq!(decl.dtype, Storage::Bf16);
            assert!(matches!(decl.shape.as_slice(), [Extent::Const { val }] if *val == len));
            assert_eq!(
                decl.value_range,
                (b < 3).then_some(CoreValueRange {
                    lo: CoreDy { m: -1, e: 0 },
                    hi: CoreDy { m: 1, e: 0 },
                })
            );
        }
        assert_eq!(spec.numerics.mode, Mode::ExactAlgebraic);
        assert_eq!(spec.numerics.min_acc_dtype, Storage::F32);
        assert!(spec.numerics.require_finite);
        // Freeze the largest multiple of 2^-54 below 1/20, not a rounded f64.
        assert_eq!(
            spec.numerics.default_tolerance,
            Some(TolerancePolicy::Bounded {
                abs_tol: CoreDy {
                    m: (1_i128 << 54) / 20,
                    e: -54,
                },
                rel_tol: CoreDy { m: 0, e: 0 },
                scale: ToleranceScale::Exact,
            })
        );
        assert_eq!(spec.numerics.output_tolerance, [None; 4]);
        assert_eq!(spec.math.outputs.len(), 1);
        assert_eq!(spec.math.outputs[0].body, o);
        assert_eq!(spec.math.outputs[0].target, 3);

        let node = |id: ValueId| spec.math.nodes[id.node as usize];
        for (buf, id) in [q, k, v].into_iter().enumerate() {
            let Expr::Read { buf: source, index } = node(id) else {
                panic!("expected input read")
            };
            assert_eq!(source as usize, buf);
            assert_eq!(node(index), Expr::Coord { axis: 0 });
        }
        let binary = |id, op| {
            let Expr::Binary {
                binary_op,
                lhs,
                rhs,
            } = node(id)
            else {
                panic!("expected {op:?}")
            };
            assert_eq!(binary_op, op);
            (lhs, rhs)
        };
        let unary = |id, op| {
            let Expr::Unary { unary_op, arg } = node(id) else {
                panic!("expected {op:?}")
            };
            assert_eq!(unary_op, op);
            arg
        };
        let at = |id, len| {
            let Expr::At {
                value,
                extent,
                index,
            } = node(id)
            else {
                panic!("expected gather")
            };
            assert_eq!(extent, len);
            (value, index)
        };
        let int = |id, int_val| assert_eq!(node(id), Expr::IntLit { int_val });
        let zero = |id| {
            assert_eq!(
                node(id),
                Expr::RealLit {
                    real_val: CoreDy { m: 0, e: 0 }
                }
            )
        };
        let sum_term = |id, end| {
            let Expr::Fold { init, lo, hi, step } = node(id) else {
                panic!("expected fold")
            };
            zero(init);
            int(lo, 0);
            int(hi, end);
            let (acc, term) = binary(step, Add);
            assert_eq!(node(acc), Expr::Local { depth: 1 });
            term
        };
        let (num, den) = binary(o, Div);
        let (w, value) = binary(sum_term(num, s), Mul);
        let (weight, p) = at(w, pairs);
        let (den_weight, den_p) = at(sum_term(den, s), pairs);
        assert_eq!(weight, den_weight);
        let (first, j) = binary(p, Add);
        assert_eq!(node(j), Expr::Local { depth: 0 });
        let (den_first, den_j) = binary(den_p, Add);
        assert_eq!(den_first, first);
        assert_eq!(node(den_j), node(j));
        let (row, stride) = binary(first, Mul);
        int(stride, s);
        let (out, width) = binary(row, FloorDiv);
        assert_eq!(node(out), Expr::Coord { axis: 0 });
        int(width, 128);
        let (source, index) = at(value, kv_len);
        assert_eq!(source, v);
        let (base, component) = binary(index, Add);
        assert_eq!(binary(component, Mod), (out, width));
        let (key_at_p, d) = binary(base, Mul);
        assert_eq!(d, width);
        let (key, v_pair) = at(key_at_p, pairs);
        assert_eq!(v_pair, p);

        // In particular row zero admits only j=0 (not the next 63 zeros
        // of an impulse input); the diagonal always takes the exp branch.
        let Expr::If {
            cond,
            then_expr,
            else_expr,
        } = node(weight)
        else {
            panic!("expected causal weight")
        };
        zero(then_expr);
        let (i, j) = binary(cond, Lt);
        let (pair, stride) = binary(j, Mod);
        assert_eq!(node(pair), Expr::Coord { axis: 0 });
        int(stride, s);
        let (query, modulus) = binary(i, Mod);
        assert_eq!(modulus, stride);
        assert_eq!(binary(query, FloorDiv), (pair, stride));
        let (base, position) = binary(key, Add);
        assert_eq!(position, j);
        let (group, len) = binary(base, Mul);
        assert_eq!(len, stride);
        let (head, per_group) = binary(group, FloorDiv);
        int(per_group, 4 / kv);
        assert_eq!(binary(head, FloorDiv), (query, stride));

        let (dot, scale) = binary(unary(else_expr, UnaryOp::Exp), Div);
        let width = unary(unary(scale, UnaryOp::Sqrt), UnaryOp::ToReal);
        int(width, 128);
        let (qd, kd) = binary(sum_term(dot, 128), Mul);
        for (term, input, len, row) in [(qd, q, q_len, query), (kd, k, kv_len, key)] {
            let (source, index) = at(term, len);
            assert_eq!(source, input);
            let (base, d) = binary(index, Add);
            assert_eq!(node(d), Expr::Local { depth: 0 });
            assert_eq!(binary(base, Mul), (row, width));
        }
    }
}
