//! End-to-end checks of graph numerics through the public verifier and chain API.
mod activations;
mod attention;
mod chain;
mod mixed;

#[cfg(test)]
mod tests {
    pub(super) use super::super::*;
    pub(super) use crate::numerics::{dy_le, dy_lt};
    pub(super) use verimath_model::graph::*;
    pub(super) use verimath_model::number::{CoreDy, CoreValueRange};
    pub(super) use verimath_model::opspec::*;

    pub(super) fn dy(m: i128, e: i64) -> CoreDy {
        CoreDy { m, e }
    }

    pub(super) fn range(lo: i128, hi: i128) -> Option<CoreValueRange> {
        Some(CoreValueRange {
            lo: dy(lo, 0),
            hi: dy(hi, 0),
        })
    }

    pub(super) fn budget(exponent: i64) -> TolerancePolicy {
        TolerancePolicy::Bounded {
            abs_tol: dy(1, exponent),
            rel_tol: dy(0, 0),
            scale: ToleranceScale::Exact,
        }
    }

    pub(super) fn shape(n: u64) -> Vec<Extent> {
        vec![Extent::Const { val: n }]
    }

    pub(super) fn buf(dtype: Storage, n: u64, value_range: Option<CoreValueRange>) -> BufferDecl {
        BufferDecl {
            dtype,
            shape: shape(n),
            value_range,
            elem_invariant: None,
        }
    }

    pub(super) struct Dag(Vec<Expr>);

    impl Dag {
        pub(super) fn new() -> Self {
            Self(Vec::new())
        }
        pub(super) fn push(&mut self, expr: Expr) -> ValueId {
            let node = self.0.len() as u32;
            self.0.push(expr);
            ValueId { node, output: 0 }
        }

        pub(super) fn int(&mut self, int_val: i64) -> ValueId {
            self.push(Expr::IntLit { int_val })
        }

        pub(super) fn real(&mut self, m: i128) -> ValueId {
            self.push(Expr::RealLit { real_val: dy(m, 0) })
        }

        pub(super) fn coord(&mut self) -> ValueId {
            self.push(Expr::Coord { axis: 0 })
        }

        pub(super) fn read(&mut self, buf: u32, index: ValueId) -> ValueId {
            self.push(Expr::Read { buf, index })
        }

        pub(super) fn unary(&mut self, unary_op: UnaryOp, arg: ValueId) -> ValueId {
            self.push(Expr::Unary { unary_op, arg })
        }

        pub(super) fn binary(
            &mut self,
            binary_op: BinaryOp,
            lhs: ValueId,
            rhs: ValueId,
        ) -> ValueId {
            self.push(Expr::Binary {
                binary_op,
                lhs,
                rhs,
            })
        }

        pub(super) fn select(
            &mut self,
            cond: ValueId,
            then_expr: ValueId,
            else_expr: ValueId,
        ) -> ValueId {
            self.push(Expr::If {
                cond,
                then_expr,
                else_expr,
            })
        }

        pub(super) fn reduce(&mut self, kind: ReduceKind, n: i64, body: ValueId) -> ValueId {
            let lo = self.int(0);
            let hi = self.int(n);
            self.push(Expr::Reduce { kind, lo, hi, body })
        }

        pub(super) fn finish(
            self,
            declarations: Vec<(BufferDecl, Access)>,
            defs: &[(u32, ValueId)],
            tol: TolerancePolicy,
        ) -> OpSpec {
            let count = declarations.len();
            let (buffers, access) = declarations.into_iter().unzip();
            let outputs = defs
                .iter()
                .map(|&(target, body)| OutputDef { target, body })
                .collect();
            OpSpec {
                domain: Domain {
                    dims: vec![],
                    scalars: vec![],
                    buffers,
                    constraints: vec![],
                },
                effects: Effects {
                    access,
                    null_slot_protected: vec![false; count],
                },
                math: Math {
                    nodes: self.0,
                    outputs,
                },
                numerics: Numerics {
                    mode: Mode::ExactAlgebraic,
                    min_acc_dtype: Storage::F32,
                    require_finite: true,
                    default_tolerance: Some(tol),
                    output_tolerance: vec![None; count],
                },
            }
        }
    }

    pub(super) fn slots(s: &OpSpec) -> Vec<SlotDecl> {
        s.domain
            .buffers
            .iter()
            .enumerate()
            .map(|(i, b)| {
                let ref_buf = i as u32;
                let kind = match s.effects.access[i] {
                    Access::In => SlotKind::ExternalIn { ref_buf },
                    Access::Out => SlotKind::ExternalOut { ref_buf },
                    Access::InOut => SlotKind::State { ref_buf },
                };
                let Extent::Const { val } = b.shape[0] else {
                    panic!("expected fixed extent")
                };
                SlotDecl {
                    kind,
                    dtype: b.dtype,
                    shape: shape(val),
                    value_range: b.value_range,
                }
            })
            .collect()
    }

    pub(super) fn scratch(dtype: Storage, n: u64) -> SlotDecl {
        SlotDecl {
            kind: SlotKind::Intermediate,
            dtype,
            shape: shape(n),
            value_range: None,
        }
    }

    pub(super) fn bind(spec: OpSpec, buffers: &[u32]) -> CallCut {
        CallCut {
            spec,
            binding: CallBinding {
                dims: vec![],
                scalars: vec![],
                buffers: buffers.to_vec(),
            },
        }
    }

    pub(super) fn single(s: &OpSpec, kernel: OpSpec) -> GraphSpec {
        let slots = slots(s);
        let ids: Vec<_> = (0..slots.len() as u32).collect();
        let states = ids
            .iter()
            .copied()
            .filter(|&i| matches!(slots[i as usize].kind, SlotKind::State { .. }))
            .map(|i| StateTransition {
                ref_state_buf: i,
                read_slot: i,
                write_slot: i,
                null_slot_protected: false,
            })
            .collect();
        GraphSpec {
            slots,
            states,
            calls: vec![bind(kernel, &ids)],
        }
    }

    pub(super) fn pass(s: &OpSpec, g: &GraphSpec) -> GraphCertificate {
        match verify_graph_decomposition(s, g) {
            GraphVerdict::Pass(cert) => cert,
            other => panic!("expected a verified decomposition, got {other:?}"),
        }
    }

    pub(super) fn element(
        n: u64,
        r: Option<CoreValueRange>,
        tol: TolerancePolicy,
        f: impl FnOnce(&mut Dag, ValueId) -> ValueId,
    ) -> OpSpec {
        let mut d = Dag::new();
        let i = d.coord();
        let x = d.read(0, i);
        let y = f(&mut d, x);
        d.finish(
            vec![
                (buf(Storage::F32, n, r), Access::In),
                (buf(Storage::F32, n, None), Access::Out),
            ],
            &[(1, y)],
            tol,
        )
    }
}
