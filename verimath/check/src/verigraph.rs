//! Verified `VeriGraph` cut extraction, composition checking, counterexample witness
//! refutation, and end-to-end error propagation.
#![allow(clippy::result_large_err)]
pub mod compose;
pub mod cut_env;
pub mod error_prop;
pub mod extract;
mod integer;
pub mod lemmas;
pub mod rounding_err;
pub mod trigonometry;
pub mod types;
pub mod verify;
pub mod well_formed;
pub mod witness;

pub use error_prop::{propagate_chain_envelopes, ChainEnvelope, ChainError};
pub use extract::extract_cut_spec;
pub use types::*;
pub use verify::verify_graph_decomposition;
pub use well_formed::{check_graph_well_formed, check_spec_well_formed, GraphLayout};

mod cases;

#[cfg(test)]
mod tests {
    use super::*;
    use verimath_model::graph::*;
    use verimath_model::number::{CoreDy, CoreValueRange};
    use verimath_model::opspec::{
        Access, BinaryOp, BufferDecl, DimBound, Domain, Effects, Expr, Extent, Math, Mode,
        Numerics, OpSpec, OutputDef, ReduceKind, ScalarDecl, Storage, TolerancePolicy,
        ToleranceScale, UnaryOp, ValueId,
    };

    fn dy(m: i128, e: i64) -> CoreDy {
        CoreDy { m, e }
    }

    fn unit_range() -> CoreValueRange {
        CoreValueRange {
            lo: dy(-1, 0),
            hi: dy(1, 0),
        }
    }

    fn eps_range() -> CoreValueRange {
        CoreValueRange {
            lo: dy(1, 0),
            hi: dy(1, 0),
        }
    }

    fn tol_exact(exp: i64) -> TolerancePolicy {
        TolerancePolicy::Bounded {
            abs_tol: dy(1, exp),
            rel_tol: dy(1, exp),
            scale: ToleranceScale::Exact,
        }
    }

    fn dim_ext(dim_id: u32) -> Extent {
        Extent::Dim { dim_id }
    }

    fn c_ext(val: u64) -> Extent {
        Extent::Const { val }
    }

    fn cshape(dims: &[u64]) -> Vec<Extent> {
        dims.iter().map(|&val| c_ext(val)).collect()
    }

    fn clone_ext(e: &Extent) -> Extent {
        match e {
            Extent::Const { val } => Extent::Const { val: *val },
            Extent::Dim { dim_id } => Extent::Dim { dim_id: *dim_id },
            Extent::Div { dim_id, divisor } => Extent::Div {
                dim_id: *dim_id,
                divisor: *divisor,
            },
            Extent::Cdiv { dim_id, divisor } => Extent::Cdiv {
                dim_id: *dim_id,
                divisor: *divisor,
            },
            Extent::Add(a, b) => Extent::Add(Box::new(clone_ext(a)), Box::new(clone_ext(b))),
            Extent::Mul(a, b) => Extent::Mul(Box::new(clone_ext(a)), Box::new(clone_ext(b))),
            Extent::CeilDiv(a, d) => Extent::CeilDiv(Box::new(clone_ext(a)), *d),
        }
    }

    fn clone_shape(s: &[Extent]) -> Vec<Extent> {
        s.iter().map(clone_ext).collect()
    }

    fn buf_decl(dtype: Storage, shape: &[Extent], range: Option<CoreValueRange>) -> BufferDecl {
        BufferDecl {
            dtype,
            shape: clone_shape(shape),
            value_range: range,
            elem_invariant: None,
        }
    }

    fn f32_eps_scalar() -> ScalarDecl {
        ScalarDecl {
            dtype: Storage::F32,
            binds_dim: None,
            positive: true,
            value_range: Some(eps_range()),
        }
    }

    struct Dag(Vec<Expr>);

    impl Dag {
        fn new() -> Self {
            Self(Vec::new())
        }

        fn push(&mut self, op: Expr) -> ValueId {
            let node = self.0.len() as u32;
            self.0.push(op);
            ValueId { node, output: 0 }
        }

        fn add(&mut self, lhs: ValueId, rhs: ValueId) -> ValueId {
            self.push(Expr::Binary {
                binary_op: BinaryOp::Add,
                lhs,
                rhs,
            })
        }

        fn mul(&mut self, lhs: ValueId, rhs: ValueId) -> ValueId {
            self.push(Expr::Binary {
                binary_op: BinaryOp::Mul,
                lhs,
                rhs,
            })
        }

        fn div(&mut self, lhs: ValueId, rhs: ValueId) -> ValueId {
            self.push(Expr::Binary {
                binary_op: BinaryOp::Div,
                lhs,
                rhs,
            })
        }

        fn fdiv(&mut self, lhs: ValueId, rhs: ValueId) -> ValueId {
            self.push(Expr::Binary {
                binary_op: BinaryOp::FloorDiv,
                lhs,
                rhs,
            })
        }

        fn cast_real(&mut self, arg: ValueId) -> ValueId {
            self.push(Expr::Unary {
                unary_op: UnaryOp::ToReal,
                arg,
            })
        }

        fn rsqrt(&mut self, arg: ValueId) -> ValueId {
            self.push(Expr::Unary {
                unary_op: UnaryOp::Rsqrt,
                arg,
            })
        }

        fn emit_extent(&mut self, e: &Extent) -> ValueId {
            match e {
                Extent::Const { val } => self.push(Expr::IntLit {
                    int_val: *val as i64,
                }),
                Extent::Dim { dim_id } => self.push(Expr::Dim { id: *dim_id }),
                Extent::Div { dim_id, divisor } => {
                    let d = self.push(Expr::Dim { id: *dim_id });
                    let dv = self.push(Expr::IntLit {
                        int_val: *divisor as i64,
                    });
                    self.fdiv(d, dv)
                }
                Extent::Cdiv { dim_id, divisor } => {
                    let d = self.push(Expr::Dim { id: *dim_id });
                    let addend = self.push(Expr::IntLit {
                        int_val: (*divisor - 1) as i64,
                    });
                    let num = self.add(d, addend);
                    let dv = self.push(Expr::IntLit {
                        int_val: *divisor as i64,
                    });
                    self.fdiv(num, dv)
                }
                Extent::Add(a, b) => {
                    let ea = self.emit_extent(a);
                    let eb = self.emit_extent(b);
                    self.add(ea, eb)
                }
                Extent::Mul(a, b) => {
                    let ea = self.emit_extent(a);
                    let eb = self.emit_extent(b);
                    self.mul(ea, eb)
                }
                Extent::CeilDiv(a, divisor) => {
                    let ea = self.emit_extent(a);
                    let addend = self.push(Expr::IntLit {
                        int_val: (*divisor - 1) as i64,
                    });
                    let num = self.add(ea, addend);
                    let dv = self.push(Expr::IntLit {
                        int_val: *divisor as i64,
                    });
                    self.fdiv(num, dv)
                }
            }
        }

        /// Left-associated Horner row-major flat index over arbitrary-rank symbolic coordinates.
        /// Skips `Extent::Const { val: 1 }` broadcast axes.
        fn read_nd_horner(&mut self, buf: u32, coords: &[ValueId], shape: &[Extent]) -> ValueId {
            let mut acc: Option<ValueId> = None;
            for (c, ext) in coords.iter().zip(shape.iter()) {
                if matches!(ext, Extent::Const { val: 1 }) {
                    continue;
                }
                acc = match acc {
                    None => Some(*c),
                    Some(prev) => {
                        let d = self.emit_extent(ext);
                        let p = self.mul(prev, d);
                        Some(self.add(p, *c))
                    }
                };
            }
            let idx = acc.unwrap_or_else(|| self.push(Expr::IntLit { int_val: 0 }));
            self.push(Expr::Read { buf, index: idx })
        }

        /// Right-associated strided row-major flat index:
        /// `c0 * (d1 * d2 * ...) + c1 * (d2 * ...) + ... + c_{r-1}`.
        fn read_nd_strided(&mut self, buf: u32, coords: &[ValueId], shape: &[Extent]) -> ValueId {
            let mut terms: Vec<ValueId> = Vec::new();
            for i in 0..shape.len() {
                if matches!(shape[i], Extent::Const { val: 1 }) {
                    continue;
                }
                let mut stride: Option<ValueId> = None;
                for ext in &shape[i + 1..] {
                    if matches!(ext, Extent::Const { val: 1 }) {
                        continue;
                    }
                    let d = self.emit_extent(ext);
                    stride = match stride {
                        None => Some(d),
                        Some(s) => Some(self.mul(s, d)),
                    };
                }
                let term = match stride {
                    None => coords[i],
                    Some(s) => self.mul(coords[i], s),
                };
                terms.push(term);
            }
            let mut idx = match terms.pop() {
                Some(t) => t,
                None => self.push(Expr::IntLit { int_val: 0 }),
            };
            while let Some(t) = terms.pop() {
                idx = self.add(t, idx);
            }
            self.push(Expr::Read { buf, index: idx })
        }

        /// Row-wise RMS scale over the last axis (`axis = shape.len() - 1`) for `h = buf_a + buf_b`.
        fn row_rms_scale_nd_sum_inputs(
            &mut self,
            buf_a: u32,
            buf_b: u32,
            eps_scalar: u32,
            shape: &[Extent],
            use_length_bound: bool,
        ) -> ValueId {
            let rank = shape.len();
            let lo = self.push(Expr::IntLit { int_val: 0 });
            let hi = if use_length_bound {
                self.push(Expr::Length {
                    buf: buf_a,
                    axis: (rank - 1) as u32,
                })
            } else {
                self.emit_extent(&shape[rank - 1])
            };
            let mut coords: Vec<ValueId> = Vec::with_capacity(rank);
            for a in 0..(rank - 1) {
                coords.push(self.push(Expr::Coord { axis: a as u32 }));
            }
            coords.push(self.push(Expr::Local { depth: 0 }));
            let va = self.read_nd_horner(buf_a, &coords, shape);
            let vb = self.read_nd_horner(buf_b, &coords, shape);
            let hk = self.add(va, vb);
            let sq = self.mul(hk, hk);
            let sum = self.push(Expr::Reduce {
                kind: ReduceKind::Sum,
                lo,
                hi,
                body: sq,
            });
            let width_real = self.cast_real(hi);
            let ms = self.div(sum, width_real);
            let eps = self.push(Expr::Scalar { id: eps_scalar });
            let shifted = self.add(ms, eps);
            self.rsqrt(shifted)
        }
    }

    fn make_sym_spec(
        dims: Vec<DimBound>,
        scalars: Vec<ScalarDecl>,
        buffers: Vec<BufferDecl>,
        access: Vec<Access>,
        null_slot_protected: Vec<bool>,
        nodes: Vec<Expr>,
        outputs: Vec<OutputDef>,
        default_tolerance: TolerancePolicy,
        output_tolerance: Vec<Option<TolerancePolicy>>,
    ) -> OpSpec {
        OpSpec {
            domain: Domain {
                dims,
                scalars,
                buffers,
                constraints: Vec::new(),
            },
            effects: Effects {
                access,
                null_slot_protected,
            },
            math: Math { nodes, outputs },
            numerics: Numerics {
                mode: Mode::ExactAlgebraic,
                min_acc_dtype: Storage::F32,
                require_finite: true,
                default_tolerance: Some(default_tolerance),
                output_tolerance,
            },
        }
    }

    fn build_nd_rmsnorm_residual_ref(
        dims: Vec<DimBound>,
        shape: &[Extent],
        w_shape: &[Extent],
        ref_tol: TolerancePolicy,
    ) -> (OpSpec, ValueId, ValueId, ValueId, ValueId) {
        let rank = shape.len();
        let mut d = Dag::new();
        let mut coords = Vec::with_capacity(rank);
        for a in 0..rank {
            coords.push(d.push(Expr::Coord { axis: a as u32 }));
        }
        let x = d.read_nd_horner(0, &coords, shape);
        let r = d.read_nd_horner(1, &coords, shape);
        let h = d.add(x, r);
        let s = d.row_rms_scale_nd_sum_inputs(0, 1, 0, shape, false);
        let hs = d.mul(h, s);
        let mut w_coords = Vec::with_capacity(rank);
        for a in 0..rank {
            w_coords.push(d.push(Expr::Coord { axis: a as u32 }));
        }
        let w = d.read_nd_horner(2, &w_coords, w_shape);
        let y = d.mul(hs, w);
        let z = d.add(h, y);
        let spec = make_sym_spec(
            dims,
            vec![f32_eps_scalar()],
            vec![
                buf_decl(Storage::F32, shape, Some(unit_range())),
                buf_decl(Storage::F32, shape, Some(unit_range())),
                buf_decl(Storage::F32, w_shape, Some(unit_range())),
                buf_decl(Storage::F32, shape, None),
                buf_decl(Storage::F32, shape, None),
            ],
            vec![Access::In, Access::In, Access::In, Access::Out, Access::Out],
            vec![false; 5],
            d.0,
            vec![
                OutputDef { target: 3, body: y },
                OutputDef { target: 4, body: z },
            ],
            ref_tol,
            vec![None; 5],
        );
        (spec, h, s, y, z)
    }

    fn build_nd_add_kernel(
        dims: Vec<DimBound>,
        shape: &[Extent],
        in_dtype: Storage,
        out_dtype: Storage,
        strided: bool,
        tol: TolerancePolicy,
    ) -> OpSpec {
        let mut d = Dag::new();
        let coords: Vec<ValueId> = (0..shape.len())
            .map(|a| d.push(Expr::Coord { axis: a as u32 }))
            .collect();
        let a = if strided {
            d.read_nd_strided(0, &coords, shape)
        } else {
            d.read_nd_horner(0, &coords, shape)
        };
        let b = if strided {
            d.read_nd_strided(1, &coords, shape)
        } else {
            d.read_nd_horner(1, &coords, shape)
        };
        let sum = d.add(a, b);
        make_sym_spec(
            dims,
            vec![],
            vec![
                buf_decl(in_dtype, shape, None),
                buf_decl(Storage::F32, shape, None),
                buf_decl(out_dtype, shape, None),
            ],
            vec![Access::In, Access::In, Access::Out],
            vec![false; 3],
            d.0,
            vec![OutputDef {
                target: 2,
                body: sum,
            }],
            tol,
            vec![None; 3],
        )
    }

    fn build_nd_rms_scale_kernel(
        dims: Vec<DimBound>,
        shape: &[Extent],
        s_shape: &[Extent],
        h_dtype: Storage,
        use_length_bound: bool,
        tol: TolerancePolicy,
    ) -> OpSpec {
        let rank = shape.len();
        let mut d = Dag::new();
        let lo = d.push(Expr::IntLit { int_val: 0 });
        let hi = if use_length_bound {
            d.push(Expr::Length {
                buf: 0,
                axis: (rank - 1) as u32,
            })
        } else {
            d.emit_extent(&shape[rank - 1])
        };
        let mut coords: Vec<ValueId> = (0..(rank - 1))
            .map(|a| d.push(Expr::Coord { axis: a as u32 }))
            .collect();
        coords.push(d.push(Expr::Local { depth: 0 }));
        let hk = d.read_nd_horner(0, &coords, shape);
        let sq = d.mul(hk, hk);
        let sum = d.push(Expr::Reduce {
            kind: ReduceKind::Sum,
            lo,
            hi,
            body: sq,
        });
        let width_real = d.cast_real(hi);
        let ms = d.div(sum, width_real);
        let eps = d.push(Expr::Scalar { id: 0 });
        let shifted = d.add(ms, eps);
        let s = d.rsqrt(shifted);
        make_sym_spec(
            dims,
            vec![f32_eps_scalar()],
            vec![
                buf_decl(h_dtype, shape, None),
                buf_decl(Storage::F32, s_shape, None),
            ],
            vec![Access::In, Access::Out],
            vec![false; 2],
            d.0,
            vec![OutputDef { target: 1, body: s }],
            tol,
            vec![None; 2],
        )
    }

    fn build_nd_scale_mul_kernel(
        dims: Vec<DimBound>,
        shape: &[Extent],
        s_shape: &[Extent],
        w_shape: &[Extent],
        h_dtype: Storage,
        swap_s_axes: Option<(usize, usize)>,
        tol: TolerancePolicy,
    ) -> OpSpec {
        let mut d = Dag::new();
        let coords: Vec<ValueId> = (0..shape.len())
            .map(|a| d.push(Expr::Coord { axis: a as u32 }))
            .collect();
        let h = d.read_nd_horner(0, &coords, shape);
        let mut s_coords = coords.clone();
        if let Some((a, b)) = swap_s_axes {
            s_coords.swap(a, b);
        }
        let s = d.read_nd_horner(1, &s_coords, s_shape);
        let hs = d.mul(h, s);
        let w = d.read_nd_horner(2, &coords, w_shape);
        let y = d.mul(hs, w);
        make_sym_spec(
            dims,
            vec![],
            vec![
                buf_decl(h_dtype, shape, None),
                buf_decl(Storage::F32, s_shape, None),
                buf_decl(Storage::F32, w_shape, None),
                buf_decl(Storage::F32, shape, None),
            ],
            vec![Access::In, Access::In, Access::In, Access::Out],
            vec![false; 4],
            d.0,
            vec![OutputDef { target: 3, body: y }],
            tol,
            vec![None; 4],
        )
    }

    fn nd_base_slots(shape: &[Extent], w_shape: &[Extent]) -> Vec<SlotDecl> {
        vec![
            SlotDecl {
                kind: SlotKind::ExternalIn { ref_buf: 0 },
                dtype: Storage::F32,
                shape: clone_shape(shape),
                value_range: Some(unit_range()),
            },
            SlotDecl {
                kind: SlotKind::ExternalIn { ref_buf: 1 },
                dtype: Storage::F32,
                shape: clone_shape(shape),
                value_range: Some(unit_range()),
            },
            SlotDecl {
                kind: SlotKind::ExternalIn { ref_buf: 2 },
                dtype: Storage::F32,
                shape: clone_shape(w_shape),
                value_range: Some(unit_range()),
            },
            SlotDecl {
                kind: SlotKind::ExternalOut { ref_buf: 3 },
                dtype: Storage::F32,
                shape: clone_shape(shape),
                value_range: None,
            },
            SlotDecl {
                kind: SlotKind::ExternalOut { ref_buf: 4 },
                dtype: Storage::F32,
                shape: clone_shape(shape),
                value_range: None,
            },
        ]
    }

    #[test]
    fn symbolic_2d_rmsnorm_residual_three_realizations_extracted_cuts_bf16_and_bugs() {
        let dims = vec![
            DimBound {
                min: 1,
                max: 64,
                multiple_of: 1,
            },
            DimBound {
                min: 4,
                max: 16,
                multiple_of: 1,
            },
        ];
        let shape = vec![dim_ext(0), dim_ext(1)];
        let s_shape = vec![dim_ext(0), c_ext(1)];
        let w_shape = vec![c_ext(1), dim_ext(1)];
        let dim_bind = vec![0, 1];
        let k_tol = tol_exact(-20);

        // Single untouched symbolic 2D reference spec.
        let (ref_spec, h_id, s_id, y_id, z_id) =
            build_nd_rmsnorm_residual_ref(dims.clone(), &shape, &w_shape, tol_exact(-8));

        // Realization 1: unfused 4-kernel decomposition (with `Length` reduction bound in rms_scale).
        let mut slots_unfused = nd_base_slots(&shape, &w_shape);
        slots_unfused.push(SlotDecl {
            kind: SlotKind::Intermediate,
            dtype: Storage::F32,
            shape: clone_shape(&shape),
            value_range: None,
        });
        slots_unfused.push(SlotDecl {
            kind: SlotKind::Intermediate,
            dtype: Storage::F32,
            shape: clone_shape(&s_shape),
            value_range: None,
        });
        let g_unfused = GraphSpec {
            slots: slots_unfused,
            states: vec![],
            calls: vec![
                CallCut {
                    spec: build_nd_add_kernel(
                        dims.clone(),
                        &shape,
                        Storage::F32,
                        Storage::F32,
                        false,
                        k_tol,
                    ),
                    binding: CallBinding {
                        dims: dim_bind.clone(),
                        scalars: vec![],
                        buffers: vec![0, 1, 5],
                    },
                },
                CallCut {
                    spec: build_nd_rms_scale_kernel(
                        dims.clone(),
                        &shape,
                        &s_shape,
                        Storage::F32,
                        true,
                        k_tol,
                    ),
                    binding: CallBinding {
                        dims: dim_bind.clone(),
                        scalars: vec![0],
                        buffers: vec![5, 6],
                    },
                },
                CallCut {
                    spec: build_nd_scale_mul_kernel(
                        dims.clone(),
                        &shape,
                        &s_shape,
                        &w_shape,
                        Storage::F32,
                        None,
                        k_tol,
                    ),
                    binding: CallBinding {
                        dims: dim_bind.clone(),
                        scalars: vec![],
                        buffers: vec![5, 6, 2, 3],
                    },
                },
                CallCut {
                    spec: build_nd_add_kernel(
                        dims.clone(),
                        &shape,
                        Storage::F32,
                        Storage::F32,
                        false,
                        k_tol,
                    ),
                    binding: CallBinding {
                        dims: dim_bind.clone(),
                        scalars: vec![],
                        buffers: vec![5, 3, 4],
                    },
                },
            ],
        };
        match verify_graph_decomposition(&ref_spec, &g_unfused) {
            GraphVerdict::Pass(cert) => {
                assert_eq!(cert.call_count, 4);
                assert_eq!(cert.verified_outputs, vec![3, 4]);
            }
            other => panic!("expected Pass for symbolic 2D unfused realization, got {other:?}"),
        }

        // Realization 2: fully fused single kernel.
        let (fused_k, _, _, _, _) =
            build_nd_rmsnorm_residual_ref(dims.clone(), &shape, &w_shape, k_tol);
        let g_fused = GraphSpec {
            slots: nd_base_slots(&shape, &w_shape),
            states: vec![],
            calls: vec![CallCut {
                spec: fused_k,
                binding: CallBinding {
                    dims: dim_bind.clone(),
                    scalars: vec![0],
                    buffers: vec![0, 1, 2, 3, 4],
                },
            }],
        };
        assert!(matches!(
            verify_graph_decomposition(&ref_spec, &g_fused),
            GraphVerdict::Pass(_)
        ));

        // Realization 3: re-cut after `s` extracted directly via `extract_cut_spec` for BOTH stages!
        let stage1_nodes: Vec<u32> = (0..=s_id.node).collect();
        let stage2_nodes: Vec<u32> =
            ((s_id.node + 1)..(ref_spec.math.nodes.len() as u32)).collect();
        let ext_s1 = extract_cut_spec(
            &ref_spec,
            &CutRegion {
                nodes: stage1_nodes,
                cut_inputs: vec![],
                intermediate_outputs: vec![
                    CutOutputOverride {
                        value: h_id,
                        dtype: Storage::F32,
                        shape: clone_shape(&shape),
                        tolerance: None,
                    },
                    CutOutputOverride {
                        value: s_id,
                        dtype: Storage::F32,
                        shape: clone_shape(&s_shape),
                        tolerance: None,
                    },
                ],
                default_tolerance: k_tol,
                mode: Mode::ExactAlgebraic,
                min_acc_dtype: Storage::F32,
            },
        )
        .unwrap();
        assert_eq!(ext_s1.external_in_bufs, vec![0, 1]);
        assert_eq!(ext_s1.live_outs, vec![h_id, s_id]);

        let ext_s2 = extract_cut_spec(
            &ref_spec,
            &CutRegion {
                nodes: stage2_nodes,
                cut_inputs: vec![
                    CutInputSpec {
                        value: h_id,
                        dtype: Storage::F32,
                        shape: clone_shape(&shape),
                        value_range: None,
                    },
                    CutInputSpec {
                        value: s_id,
                        dtype: Storage::F32,
                        shape: clone_shape(&s_shape),
                        value_range: None,
                    },
                ],
                intermediate_outputs: vec![],
                default_tolerance: k_tol,
                mode: Mode::ExactAlgebraic,
                min_acc_dtype: Storage::F32,
            },
        )
        .unwrap();
        assert_eq!(ext_s2.external_in_bufs, vec![2]);
        assert_eq!(ext_s2.live_ins, vec![h_id, s_id]);
        assert_eq!(ext_s2.live_outs, vec![y_id, z_id]);

        let mut slots_recut = nd_base_slots(&shape, &w_shape);
        slots_recut.push(SlotDecl {
            kind: SlotKind::Intermediate,
            dtype: Storage::F32,
            shape: clone_shape(&shape),
            value_range: None,
        });
        slots_recut.push(SlotDecl {
            kind: SlotKind::Intermediate,
            dtype: Storage::F32,
            shape: clone_shape(&s_shape),
            value_range: None,
        });
        let g_recut = GraphSpec {
            slots: slots_recut,
            states: vec![],
            calls: vec![
                CallCut {
                    spec: ext_s1.spec,
                    binding: CallBinding {
                        dims: dim_bind.clone(),
                        scalars: vec![0],
                        buffers: vec![0, 1, 5, 6],
                    },
                },
                CallCut {
                    spec: ext_s2.spec,
                    binding: CallBinding {
                        dims: dim_bind.clone(),
                        scalars: vec![0],
                        buffers: vec![2, 5, 6, 3, 4],
                    },
                },
            ],
        };
        match verify_graph_decomposition(&ref_spec, &g_recut) {
            GraphVerdict::Pass(cert) => assert_eq!(cert.call_count, 2),
            other => panic!("expected Pass for extracted 2-stage symbolic re-cut, got {other:?}"),
        }

        // Symbolic BF16 intermediate `h`: tight budget -> Inconclusive, wide budget -> Pass.
        let build_sym_bf16_recut = || {
            let s1 = extract_cut_spec(
                &ref_spec,
                &CutRegion {
                    nodes: (0..=s_id.node).collect(),
                    cut_inputs: vec![],
                    intermediate_outputs: vec![
                        CutOutputOverride {
                            value: h_id,
                            dtype: Storage::Bf16,
                            shape: clone_shape(&shape),
                            tolerance: Some(TolerancePolicy::ExactBits),
                        },
                        CutOutputOverride {
                            value: s_id,
                            dtype: Storage::F32,
                            shape: clone_shape(&s_shape),
                            tolerance: None,
                        },
                    ],
                    default_tolerance: k_tol,
                    mode: Mode::ExactAlgebraic,
                    min_acc_dtype: Storage::F32,
                },
            )
            .unwrap();
            let s2 = extract_cut_spec(
                &ref_spec,
                &CutRegion {
                    nodes: ((s_id.node + 1)..(ref_spec.math.nodes.len() as u32)).collect(),
                    cut_inputs: vec![
                        CutInputSpec {
                            value: h_id,
                            dtype: Storage::Bf16,
                            shape: clone_shape(&shape),
                            value_range: None,
                        },
                        CutInputSpec {
                            value: s_id,
                            dtype: Storage::F32,
                            shape: clone_shape(&s_shape),
                            value_range: None,
                        },
                    ],
                    intermediate_outputs: vec![],
                    default_tolerance: k_tol,
                    mode: Mode::ExactAlgebraic,
                    min_acc_dtype: Storage::F32,
                },
            )
            .unwrap();
            let mut sl = nd_base_slots(&shape, &w_shape);
            sl.push(SlotDecl {
                kind: SlotKind::Intermediate,
                dtype: Storage::Bf16,
                shape: clone_shape(&shape),
                value_range: None,
            });
            sl.push(SlotDecl {
                kind: SlotKind::Intermediate,
                dtype: Storage::F32,
                shape: clone_shape(&s_shape),
                value_range: None,
            });
            GraphSpec {
                slots: sl,
                states: vec![],
                calls: vec![
                    CallCut {
                        spec: s1.spec,
                        binding: CallBinding {
                            dims: dim_bind.clone(),
                            scalars: vec![0],
                            buffers: vec![0, 1, 5, 6],
                        },
                    },
                    CallCut {
                        spec: s2.spec,
                        binding: CallBinding {
                            dims: dim_bind.clone(),
                            scalars: vec![0],
                            buffers: vec![2, 5, 6, 3, 4],
                        },
                    },
                ],
            }
        };
        let (ref_tight, _, _, _, _) =
            build_nd_rmsnorm_residual_ref(dims.clone(), &shape, &w_shape, tol_exact(-10));
        assert!(matches!(
            verify_graph_decomposition(&ref_tight, &build_sym_bf16_recut()),
            GraphVerdict::Inconclusive(GraphInconclusive::ErrorBudgetExceeded { .. })
        ));
        let (ref_wide, _, _, _, _) =
            build_nd_rmsnorm_residual_ref(dims.clone(), &shape, &w_shape, tol_exact(-2));
        match verify_graph_decomposition(&ref_wide, &build_sym_bf16_recut()) {
            GraphVerdict::Pass(cert) => {
                assert_eq!(cert.output_envelopes.len(), 2);
                assert!(cert.output_envelopes[0].1.max_abs_err.m > 0);
                assert!(cert.output_envelopes[1].1.max_abs_err.m > 0);
            }
            other => panic!("expected Pass under wide symbolic BF16 budget, got {other:?}"),
        }

        // Missing branch bug: `z` computes `h + h` instead of `h + y` -> Fail(SemanticMismatch on z).
        let mut slots_miss = nd_base_slots(&shape, &w_shape);
        slots_miss.push(SlotDecl {
            kind: SlotKind::Intermediate,
            dtype: Storage::F32,
            shape: clone_shape(&shape),
            value_range: None,
        });
        slots_miss.push(SlotDecl {
            kind: SlotKind::Intermediate,
            dtype: Storage::F32,
            shape: clone_shape(&s_shape),
            value_range: None,
        });
        let g_missing_branch = GraphSpec {
            slots: slots_miss,
            states: vec![],
            calls: vec![
                CallCut {
                    spec: build_nd_add_kernel(
                        dims.clone(),
                        &shape,
                        Storage::F32,
                        Storage::F32,
                        false,
                        k_tol,
                    ),
                    binding: CallBinding {
                        dims: dim_bind.clone(),
                        scalars: vec![],
                        buffers: vec![0, 1, 5],
                    },
                },
                CallCut {
                    spec: build_nd_rms_scale_kernel(
                        dims.clone(),
                        &shape,
                        &s_shape,
                        Storage::F32,
                        false,
                        k_tol,
                    ),
                    binding: CallBinding {
                        dims: dim_bind.clone(),
                        scalars: vec![0],
                        buffers: vec![5, 6],
                    },
                },
                CallCut {
                    spec: build_nd_scale_mul_kernel(
                        dims.clone(),
                        &shape,
                        &s_shape,
                        &w_shape,
                        Storage::F32,
                        None,
                        k_tol,
                    ),
                    binding: CallBinding {
                        dims: dim_bind.clone(),
                        scalars: vec![],
                        buffers: vec![5, 6, 2, 3],
                    },
                },
                CallCut {
                    spec: build_nd_add_kernel(
                        dims,
                        &shape,
                        Storage::F32,
                        Storage::F32,
                        false,
                        k_tol,
                    ),
                    binding: CallBinding {
                        dims: dim_bind,
                        scalars: vec![],
                        buffers: vec![5, 5, 4],
                    },
                },
            ],
        };
        assert!(matches!(
            verify_graph_decomposition(&ref_spec, &g_missing_branch),
            GraphVerdict::Fail(GraphViolation::SemanticMismatch {
                ref_buf: 4,
                is_state: false,
                ..
            })
        ));
    }

    #[test]
    fn symbolic_square_and_4d_hypercube_transposed_broadcast_axis_refuted() {
        let k_tol = tol_exact(-20);

        // Case A: Symbolic square `[N, N]` where `N in [1, 16]` (min == 1!).
        // Witness selection must pick `N >= 2` to refute reading `s` along `Coord(1)` vs `Coord(0)`.
        let sym_sq_dims = vec![DimBound {
            min: 1,
            max: 16,
            multiple_of: 1,
        }];
        let sq_shape = vec![dim_ext(0), dim_ext(0)];
        let sq_s_shape = vec![dim_ext(0), c_ext(1)];
        let sq_w_shape = vec![c_ext(1), dim_ext(0)];
        let (ref_sq, _, _, _, _) = build_nd_rmsnorm_residual_ref(
            sym_sq_dims.clone(),
            &sq_shape,
            &sq_w_shape,
            tol_exact(-8),
        );
        let mut slots_sq = nd_base_slots(&sq_shape, &sq_w_shape);
        slots_sq.push(SlotDecl {
            kind: SlotKind::Intermediate,
            dtype: Storage::F32,
            shape: clone_shape(&sq_shape),
            value_range: None,
        });
        slots_sq.push(SlotDecl {
            kind: SlotKind::Intermediate,
            dtype: Storage::F32,
            shape: clone_shape(&sq_s_shape),
            value_range: None,
        });
        let g_sq_bad = GraphSpec {
            slots: slots_sq,
            states: vec![],
            calls: vec![
                CallCut {
                    spec: build_nd_add_kernel(
                        sym_sq_dims.clone(),
                        &sq_shape,
                        Storage::F32,
                        Storage::F32,
                        false,
                        k_tol,
                    ),
                    binding: CallBinding {
                        dims: vec![0],
                        scalars: vec![],
                        buffers: vec![0, 1, 5],
                    },
                },
                CallCut {
                    spec: build_nd_rms_scale_kernel(
                        sym_sq_dims.clone(),
                        &sq_shape,
                        &sq_s_shape,
                        Storage::F32,
                        false,
                        k_tol,
                    ),
                    binding: CallBinding {
                        dims: vec![0],
                        scalars: vec![0],
                        buffers: vec![5, 6],
                    },
                },
                CallCut {
                    spec: build_nd_scale_mul_kernel(
                        sym_sq_dims.clone(),
                        &sq_shape,
                        &sq_s_shape,
                        &sq_w_shape,
                        Storage::F32,
                        Some((0, 1)),
                        k_tol,
                    ),
                    binding: CallBinding {
                        dims: vec![0],
                        scalars: vec![],
                        buffers: vec![5, 6, 2, 3],
                    },
                },
                CallCut {
                    spec: build_nd_add_kernel(
                        sym_sq_dims,
                        &sq_shape,
                        Storage::F32,
                        Storage::F32,
                        false,
                        k_tol,
                    ),
                    binding: CallBinding {
                        dims: vec![0],
                        scalars: vec![],
                        buffers: vec![5, 3, 4],
                    },
                },
            ],
        };
        match verify_graph_decomposition(&ref_sq, &g_sq_bad) {
            GraphVerdict::Fail(GraphViolation::SemanticMismatch {
                ref_buf: 3,
                is_state: false,
                diff:
                    DependencyDiff::WrongCoordAxis {
                        expected_axis: 0,
                        actual_axis: 1,
                    },
                witness_coord,
                ..
            }) => {
                assert_eq!(witness_coord.len(), 2);
            }
            other => {
                panic!("expected WrongCoordAxis(0, 1) on symbolic [N, N] with min=1, got {other:?}")
            }
        }

        // Case B: 4D hypercube `[2, 2, 4, 4]` where `S == D == 4`, swapping axes 2 and 3 in `s`.
        let shape4 = cshape(&[2, 2, 4, 4]);
        let s_shape4 = cshape(&[2, 2, 4, 1]);
        let w_shape4 = cshape(&[1, 1, 1, 4]);
        let (ref4, _, _, _, _) =
            build_nd_rmsnorm_residual_ref(vec![], &shape4, &w_shape4, tol_exact(-8));
        let mut slots4 = nd_base_slots(&shape4, &w_shape4);
        slots4.push(SlotDecl {
            kind: SlotKind::Intermediate,
            dtype: Storage::F32,
            shape: clone_shape(&shape4),
            value_range: None,
        });
        slots4.push(SlotDecl {
            kind: SlotKind::Intermediate,
            dtype: Storage::F32,
            shape: clone_shape(&s_shape4),
            value_range: None,
        });
        let g4_bad = GraphSpec {
            slots: slots4,
            states: vec![],
            calls: vec![
                CallCut {
                    spec: build_nd_add_kernel(
                        vec![],
                        &shape4,
                        Storage::F32,
                        Storage::F32,
                        false,
                        k_tol,
                    ),
                    binding: CallBinding {
                        dims: vec![],
                        scalars: vec![],
                        buffers: vec![0, 1, 5],
                    },
                },
                CallCut {
                    spec: build_nd_rms_scale_kernel(
                        vec![],
                        &shape4,
                        &s_shape4,
                        Storage::F32,
                        false,
                        k_tol,
                    ),
                    binding: CallBinding {
                        dims: vec![],
                        scalars: vec![0],
                        buffers: vec![5, 6],
                    },
                },
                CallCut {
                    spec: build_nd_scale_mul_kernel(
                        vec![],
                        &shape4,
                        &s_shape4,
                        &w_shape4,
                        Storage::F32,
                        Some((2, 3)),
                        k_tol,
                    ),
                    binding: CallBinding {
                        dims: vec![],
                        scalars: vec![],
                        buffers: vec![5, 6, 2, 3],
                    },
                },
                CallCut {
                    spec: build_nd_add_kernel(
                        vec![],
                        &shape4,
                        Storage::F32,
                        Storage::F32,
                        false,
                        k_tol,
                    ),
                    binding: CallBinding {
                        dims: vec![],
                        scalars: vec![],
                        buffers: vec![5, 3, 4],
                    },
                },
            ],
        };
        match verify_graph_decomposition(&ref4, &g4_bad) {
            GraphVerdict::Fail(GraphViolation::SemanticMismatch {
                ref_buf: 3,
                is_state: false,
                diff:
                    DependencyDiff::WrongCoordAxis {
                        expected_axis: 2,
                        actual_axis: 3,
                    },
                witness_coord,
                ..
            }) => {
                assert_eq!(witness_coord.len(), 4);
            }
            other => panic!("expected WrongCoordAxis(2, 3) on 4D hypercube, got {other:?}"),
        }
    }

    #[test]
    fn symbolic_3d_and_4d_rmsnorm_residual_all_realizations_broadcast_and_swapped_residuals() {
        let k_tol = tol_exact(-20);

        // Part A: Symbolic 4D `[B: 1..4, H: 1..4, S: 1..8, D: 4..8]` Residual + RMSNorm.
        let dims4 = vec![
            DimBound {
                min: 1,
                max: 4,
                multiple_of: 1,
            },
            DimBound {
                min: 1,
                max: 4,
                multiple_of: 1,
            },
            DimBound {
                min: 1,
                max: 8,
                multiple_of: 1,
            },
            DimBound {
                min: 4,
                max: 8,
                multiple_of: 1,
            },
        ];
        let shape4 = vec![dim_ext(0), dim_ext(1), dim_ext(2), dim_ext(3)];
        let s_shape4 = vec![dim_ext(0), dim_ext(1), dim_ext(2), c_ext(1)];
        let w_shape4 = vec![c_ext(1), c_ext(1), c_ext(1), dim_ext(3)];
        let dim_bind4 = vec![0, 1, 2, 3];
        let (ref4, h4, s4, _, _) =
            build_nd_rmsnorm_residual_ref(dims4.clone(), &shape4, &w_shape4, tol_exact(-8));

        // 1. Unfused 4-kernel realization (mixing right-associated strided & Horner indexing).
        let mut slots_u4 = nd_base_slots(&shape4, &w_shape4);
        slots_u4.push(SlotDecl {
            kind: SlotKind::Intermediate,
            dtype: Storage::F32,
            shape: clone_shape(&shape4),
            value_range: None,
        });
        slots_u4.push(SlotDecl {
            kind: SlotKind::Intermediate,
            dtype: Storage::F32,
            shape: clone_shape(&s_shape4),
            value_range: None,
        });
        let g4_unfused = GraphSpec {
            slots: slots_u4,
            states: vec![],
            calls: vec![
                CallCut {
                    spec: build_nd_add_kernel(
                        dims4.clone(),
                        &shape4,
                        Storage::F32,
                        Storage::F32,
                        true,
                        k_tol,
                    ),
                    binding: CallBinding {
                        dims: dim_bind4.clone(),
                        scalars: vec![],
                        buffers: vec![0, 1, 5],
                    },
                },
                CallCut {
                    spec: build_nd_rms_scale_kernel(
                        dims4.clone(),
                        &shape4,
                        &s_shape4,
                        Storage::F32,
                        false,
                        k_tol,
                    ),
                    binding: CallBinding {
                        dims: dim_bind4.clone(),
                        scalars: vec![0],
                        buffers: vec![5, 6],
                    },
                },
                CallCut {
                    spec: build_nd_scale_mul_kernel(
                        dims4.clone(),
                        &shape4,
                        &s_shape4,
                        &w_shape4,
                        Storage::F32,
                        None,
                        k_tol,
                    ),
                    binding: CallBinding {
                        dims: dim_bind4.clone(),
                        scalars: vec![],
                        buffers: vec![5, 6, 2, 3],
                    },
                },
                CallCut {
                    spec: build_nd_add_kernel(
                        dims4.clone(),
                        &shape4,
                        Storage::F32,
                        Storage::F32,
                        false,
                        k_tol,
                    ),
                    binding: CallBinding {
                        dims: dim_bind4.clone(),
                        scalars: vec![],
                        buffers: vec![5, 3, 4],
                    },
                },
            ],
        };
        match verify_graph_decomposition(&ref4, &g4_unfused) {
            GraphVerdict::Pass(_) => {}
            other => panic!("expected Pass for 4D unfused realization, got {other:?}"),
        }

        // 2. Fully fused 4D realization.
        let (fused4, _, _, _, _) =
            build_nd_rmsnorm_residual_ref(dims4.clone(), &shape4, &w_shape4, k_tol);
        let g4_fused = GraphSpec {
            slots: nd_base_slots(&shape4, &w_shape4),
            states: vec![],
            calls: vec![CallCut {
                spec: fused4,
                binding: CallBinding {
                    dims: dim_bind4.clone(),
                    scalars: vec![0],
                    buffers: vec![0, 1, 2, 3, 4],
                },
            }],
        };
        assert!(matches!(
            verify_graph_decomposition(&ref4, &g4_fused),
            GraphVerdict::Pass(_)
        ));

        // 3. Re-cut 4D realization extracted directly via `extract_cut_spec` for Stage 1 & Stage 2.
        let ext4_s1 = extract_cut_spec(
            &ref4,
            &CutRegion {
                nodes: (0..=s4.node).collect(),
                cut_inputs: vec![],
                intermediate_outputs: vec![
                    CutOutputOverride {
                        value: h4,
                        dtype: Storage::F32,
                        shape: clone_shape(&shape4),
                        tolerance: None,
                    },
                    CutOutputOverride {
                        value: s4,
                        dtype: Storage::F32,
                        shape: clone_shape(&s_shape4),
                        tolerance: None,
                    },
                ],
                default_tolerance: k_tol,
                mode: Mode::ExactAlgebraic,
                min_acc_dtype: Storage::F32,
            },
        )
        .unwrap();
        let ext4_s2 = extract_cut_spec(
            &ref4,
            &CutRegion {
                nodes: ((s4.node + 1)..(ref4.math.nodes.len() as u32)).collect(),
                cut_inputs: vec![
                    CutInputSpec {
                        value: h4,
                        dtype: Storage::F32,
                        shape: clone_shape(&shape4),
                        value_range: None,
                    },
                    CutInputSpec {
                        value: s4,
                        dtype: Storage::F32,
                        shape: clone_shape(&s_shape4),
                        value_range: None,
                    },
                ],
                intermediate_outputs: vec![],
                default_tolerance: k_tol,
                mode: Mode::ExactAlgebraic,
                min_acc_dtype: Storage::F32,
            },
        )
        .unwrap();
        let mut slots_r4 = nd_base_slots(&shape4, &w_shape4);
        slots_r4.push(SlotDecl {
            kind: SlotKind::Intermediate,
            dtype: Storage::F32,
            shape: clone_shape(&shape4),
            value_range: None,
        });
        slots_r4.push(SlotDecl {
            kind: SlotKind::Intermediate,
            dtype: Storage::F32,
            shape: clone_shape(&s_shape4),
            value_range: None,
        });
        let g4_recut = GraphSpec {
            slots: slots_r4,
            states: vec![],
            calls: vec![
                CallCut {
                    spec: ext4_s1.spec,
                    binding: CallBinding {
                        dims: dim_bind4.clone(),
                        scalars: vec![0],
                        buffers: vec![0, 1, 5, 6],
                    },
                },
                CallCut {
                    spec: ext4_s2.spec,
                    binding: CallBinding {
                        dims: dim_bind4.clone(),
                        scalars: vec![0],
                        buffers: vec![2, 5, 6, 3, 4],
                    },
                },
            ],
        };
        assert!(matches!(
            verify_graph_decomposition(&ref4, &g4_recut),
            GraphVerdict::Pass(_)
        ));

        // 4. Symbolic 4D BF16 intermediate `h`: tight budget -> Inconclusive, wide budget -> Pass.
        let build_4d_bf16_recut = || {
            let s1 = extract_cut_spec(
                &ref4,
                &CutRegion {
                    nodes: (0..=s4.node).collect(),
                    cut_inputs: vec![],
                    intermediate_outputs: vec![
                        CutOutputOverride {
                            value: h4,
                            dtype: Storage::Bf16,
                            shape: clone_shape(&shape4),
                            tolerance: Some(TolerancePolicy::ExactBits),
                        },
                        CutOutputOverride {
                            value: s4,
                            dtype: Storage::F32,
                            shape: clone_shape(&s_shape4),
                            tolerance: None,
                        },
                    ],
                    default_tolerance: k_tol,
                    mode: Mode::ExactAlgebraic,
                    min_acc_dtype: Storage::F32,
                },
            )
            .unwrap();
            let s2 = extract_cut_spec(
                &ref4,
                &CutRegion {
                    nodes: ((s4.node + 1)..(ref4.math.nodes.len() as u32)).collect(),
                    cut_inputs: vec![
                        CutInputSpec {
                            value: h4,
                            dtype: Storage::Bf16,
                            shape: clone_shape(&shape4),
                            value_range: None,
                        },
                        CutInputSpec {
                            value: s4,
                            dtype: Storage::F32,
                            shape: clone_shape(&s_shape4),
                            value_range: None,
                        },
                    ],
                    intermediate_outputs: vec![],
                    default_tolerance: k_tol,
                    mode: Mode::ExactAlgebraic,
                    min_acc_dtype: Storage::F32,
                },
            )
            .unwrap();
            let mut sl = nd_base_slots(&shape4, &w_shape4);
            sl.push(SlotDecl {
                kind: SlotKind::Intermediate,
                dtype: Storage::Bf16,
                shape: clone_shape(&shape4),
                value_range: None,
            });
            sl.push(SlotDecl {
                kind: SlotKind::Intermediate,
                dtype: Storage::F32,
                shape: clone_shape(&s_shape4),
                value_range: None,
            });
            GraphSpec {
                slots: sl,
                states: vec![],
                calls: vec![
                    CallCut {
                        spec: s1.spec,
                        binding: CallBinding {
                            dims: dim_bind4.clone(),
                            scalars: vec![0],
                            buffers: vec![0, 1, 5, 6],
                        },
                    },
                    CallCut {
                        spec: s2.spec,
                        binding: CallBinding {
                            dims: dim_bind4.clone(),
                            scalars: vec![0],
                            buffers: vec![2, 5, 6, 3, 4],
                        },
                    },
                ],
            }
        };
        let (ref4_tight, _, _, _, _) =
            build_nd_rmsnorm_residual_ref(dims4.clone(), &shape4, &w_shape4, tol_exact(-10));
        assert!(matches!(
            verify_graph_decomposition(&ref4_tight, &build_4d_bf16_recut()),
            GraphVerdict::Inconclusive(GraphInconclusive::ErrorBudgetExceeded { .. })
        ));
        let (ref4_wide, _, _, _, _) =
            build_nd_rmsnorm_residual_ref(dims4, &shape4, &w_shape4, tol_exact(-2));
        assert!(matches!(
            verify_graph_decomposition(&ref4_wide, &build_4d_bf16_recut()),
            GraphVerdict::Pass(_)
        ));

        // Part B: 3D symbolic `[B: 1..4, S: 1..8, D: 4..8]` dual-residual with middle-broadcast
        // weight `w[B, 1, D]` -- passes in both call orders, rejects swapped residuals in both.
        let dims3 = vec![
            DimBound {
                min: 1,
                max: 4,
                multiple_of: 1,
            },
            DimBound {
                min: 1,
                max: 8,
                multiple_of: 1,
            },
            DimBound {
                min: 4,
                max: 8,
                multiple_of: 1,
            },
        ];
        let shape3 = vec![dim_ext(0), dim_ext(1), dim_ext(2)];
        let w_mid3 = vec![dim_ext(0), c_ext(1), dim_ext(2)];
        let mut d3 = Dag::new();
        let c3: Vec<ValueId> = (0..3)
            .map(|a| d3.push(Expr::Coord { axis: a as u32 }))
            .collect();
        let x3 = d3.read_nd_horner(0, &c3, &shape3);
        let r0_3 = d3.read_nd_horner(1, &c3, &shape3);
        let r1_3 = d3.read_nd_horner(2, &c3, &shape3);
        let w3 = d3.read_nd_horner(3, &c3, &w_mid3);
        let h0_3 = d3.add(x3, r0_3);
        let s0_3 = d3.row_rms_scale_nd_sum_inputs(0, 1, 0, &shape3, false);
        let h0s0_3 = d3.mul(h0_3, s0_3);
        let y0_3 = d3.mul(h0s0_3, w3);
        let h1_3 = d3.add(x3, r1_3);
        let s1_3 = d3.row_rms_scale_nd_sum_inputs(0, 2, 0, &shape3, false);
        let h1s1_3 = d3.mul(h1_3, s1_3);
        let y1_3 = d3.mul(h1s1_3, w3);
        let ref3 = make_sym_spec(
            dims3.clone(),
            vec![f32_eps_scalar()],
            vec![
                buf_decl(Storage::F32, &shape3, Some(unit_range())),
                buf_decl(Storage::F32, &shape3, Some(unit_range())),
                buf_decl(Storage::F32, &shape3, Some(unit_range())),
                buf_decl(Storage::F32, &w_mid3, Some(unit_range())),
                buf_decl(Storage::F32, &shape3, None),
                buf_decl(Storage::F32, &shape3, None),
            ],
            vec![
                Access::In,
                Access::In,
                Access::In,
                Access::In,
                Access::Out,
                Access::Out,
            ],
            vec![false; 6],
            d3.0,
            vec![
                OutputDef {
                    target: 4,
                    body: y0_3,
                },
                OutputDef {
                    target: 5,
                    body: y1_3,
                },
            ],
            tol_exact(-8),
            vec![None; 6],
        );
        let build_branch3 = || {
            let mut dk = Dag::new();
            let kc: Vec<ValueId> = (0..3)
                .map(|a| dk.push(Expr::Coord { axis: a as u32 }))
                .collect();
            let kx = dk.read_nd_horner(0, &kc, &shape3);
            let kr = dk.read_nd_horner(1, &kc, &shape3);
            let kw = dk.read_nd_horner(2, &kc, &w_mid3);
            let kh = dk.add(kx, kr);
            let ks = dk.row_rms_scale_nd_sum_inputs(0, 1, 0, &shape3, false);
            let khs = dk.mul(kh, ks);
            let ky = dk.mul(khs, kw);
            make_sym_spec(
                dims3.clone(),
                vec![f32_eps_scalar()],
                vec![
                    buf_decl(Storage::F32, &shape3, None),
                    buf_decl(Storage::F32, &shape3, None),
                    buf_decl(Storage::F32, &w_mid3, None),
                    buf_decl(Storage::F32, &shape3, None),
                ],
                vec![Access::In, Access::In, Access::In, Access::Out],
                vec![false; 4],
                dk.0,
                vec![OutputDef {
                    target: 3,
                    body: ky,
                }],
                k_tol,
                vec![None; 4],
            )
        };
        let make_g3 = |swap: bool, reorder: bool| {
            let slots = vec![
                SlotDecl {
                    kind: SlotKind::ExternalIn { ref_buf: 0 },
                    dtype: Storage::F32,
                    shape: clone_shape(&shape3),
                    value_range: Some(unit_range()),
                },
                SlotDecl {
                    kind: SlotKind::ExternalIn { ref_buf: 1 },
                    dtype: Storage::F32,
                    shape: clone_shape(&shape3),
                    value_range: Some(unit_range()),
                },
                SlotDecl {
                    kind: SlotKind::ExternalIn { ref_buf: 2 },
                    dtype: Storage::F32,
                    shape: clone_shape(&shape3),
                    value_range: Some(unit_range()),
                },
                SlotDecl {
                    kind: SlotKind::ExternalIn { ref_buf: 3 },
                    dtype: Storage::F32,
                    shape: clone_shape(&w_mid3),
                    value_range: Some(unit_range()),
                },
                SlotDecl {
                    kind: SlotKind::ExternalOut { ref_buf: 4 },
                    dtype: Storage::F32,
                    shape: clone_shape(&shape3),
                    value_range: None,
                },
                SlotDecl {
                    kind: SlotKind::ExternalOut { ref_buf: 5 },
                    dtype: Storage::F32,
                    shape: clone_shape(&shape3),
                    value_range: None,
                },
            ];
            let (r0_s, r1_s) = if swap { (2, 1) } else { (1, 2) };
            let c0 = CallCut {
                spec: build_branch3(),
                binding: CallBinding {
                    dims: vec![0, 1, 2],
                    scalars: vec![0],
                    buffers: vec![0, r0_s, 3, 4],
                },
            };
            let c1 = CallCut {
                spec: build_branch3(),
                binding: CallBinding {
                    dims: vec![0, 1, 2],
                    scalars: vec![0],
                    buffers: vec![0, r1_s, 3, 5],
                },
            };
            GraphSpec {
                slots,
                states: vec![],
                calls: if reorder { vec![c1, c0] } else { vec![c0, c1] },
            }
        };
        assert!(matches!(
            verify_graph_decomposition(&ref3, &make_g3(false, false)),
            GraphVerdict::Pass(_)
        ));
        assert!(matches!(
            verify_graph_decomposition(&ref3, &make_g3(false, true)),
            GraphVerdict::Pass(_)
        ));
        for reorder in [false, true] {
            match verify_graph_decomposition(&ref3, &make_g3(true, reorder)) {
                GraphVerdict::Fail(GraphViolation::SemanticMismatch {
                    ref_buf: 4,
                    is_state: false,
                    diff:
                        DependencyDiff::WrongBufferRead {
                            expected_buf: 1,
                            actual_buf: 2,
                        },
                    ..
                }) => {}
                other => panic!("expected WrongBufferRead(1, 2) in 3D, got {other:?}"),
            }
        }
    }

    #[test]
    fn all_seven_symbolic_extent_variants_pass_and_refute() {
        let dims = vec![
            DimBound {
                min: 2,
                max: 8,
                multiple_of: 2,
            },
            DimBound {
                min: 3,
                max: 9,
                multiple_of: 1,
            },
        ];
        // Exercises all 7 `Extent` variants: `Div`, `Add`, `Cdiv`, `Const`, `Mul`, `CeilDiv`, `Dim`.
        let shape = vec![
            Extent::Div {
                dim_id: 0,
                divisor: 2,
            },
            Extent::Add(
                Box::new(Extent::Cdiv {
                    dim_id: 1,
                    divisor: 2,
                }),
                Box::new(c_ext(1)),
            ),
            Extent::Mul(
                Box::new(Extent::CeilDiv(Box::new(dim_ext(0)), 2)),
                Box::new(c_ext(2)),
            ),
        ];
        let k_tol = tol_exact(-20);

        // Reference: `y = (x + r) * (x + r)` over the 3D compound-extent shape.
        let mut dr = Dag::new();
        let rc: Vec<ValueId> = (0..3)
            .map(|a| dr.push(Expr::Coord { axis: a as u32 }))
            .collect();
        let rx = dr.read_nd_horner(0, &rc, &shape);
        let rr = dr.read_nd_horner(1, &rc, &shape);
        let rt = dr.add(rx, rr);
        let ry = dr.mul(rt, rt);
        let ref_spec = make_sym_spec(
            dims.clone(),
            vec![],
            vec![
                buf_decl(Storage::F32, &shape, Some(unit_range())),
                buf_decl(Storage::F32, &shape, Some(unit_range())),
                buf_decl(Storage::F32, &shape, None),
            ],
            vec![Access::In, Access::In, Access::Out],
            vec![false; 3],
            dr.0,
            vec![OutputDef {
                target: 2,
                body: ry,
            }],
            tol_exact(-8),
            vec![None; 3],
        );

        // Stage 2 kernel reading `t` using `Expr::Length` for compound axes!
        let build_square_or_double = |use_add_bug: bool| {
            let mut dk = Dag::new();
            let c0 = dk.push(Expr::Coord { axis: 0 });
            let c1 = dk.push(Expr::Coord { axis: 1 });
            let c2 = dk.push(Expr::Coord { axis: 2 });
            let l1 = dk.push(Expr::Length { buf: 0, axis: 1 });
            let l2 = dk.push(Expr::Length { buf: 0, axis: 2 });
            let p0 = dk.mul(c0, l1);
            let s01 = dk.add(p0, c1);
            let p1 = dk.mul(s01, l2);
            let idx = dk.add(p1, c2);
            let t = dk.push(Expr::Read { buf: 0, index: idx });
            let out = if use_add_bug {
                dk.add(t, t)
            } else {
                dk.mul(t, t)
            };
            make_sym_spec(
                dims.clone(),
                vec![],
                vec![
                    buf_decl(Storage::F32, &shape, None),
                    buf_decl(Storage::F32, &shape, None),
                ],
                vec![Access::In, Access::Out],
                vec![false; 2],
                dk.0,
                vec![OutputDef {
                    target: 1,
                    body: out,
                }],
                k_tol,
                vec![None; 2],
            )
        };

        let make_graph = |use_add_bug: bool| GraphSpec {
            slots: vec![
                SlotDecl {
                    kind: SlotKind::ExternalIn { ref_buf: 0 },
                    dtype: Storage::F32,
                    shape: clone_shape(&shape),
                    value_range: Some(unit_range()),
                },
                SlotDecl {
                    kind: SlotKind::ExternalIn { ref_buf: 1 },
                    dtype: Storage::F32,
                    shape: clone_shape(&shape),
                    value_range: Some(unit_range()),
                },
                SlotDecl {
                    kind: SlotKind::ExternalOut { ref_buf: 2 },
                    dtype: Storage::F32,
                    shape: clone_shape(&shape),
                    value_range: None,
                },
                SlotDecl {
                    kind: SlotKind::Intermediate,
                    dtype: Storage::F32,
                    shape: clone_shape(&shape),
                    value_range: None,
                },
            ],
            states: vec![],
            calls: vec![
                CallCut {
                    spec: build_nd_add_kernel(
                        dims.clone(),
                        &shape,
                        Storage::F32,
                        Storage::F32,
                        false,
                        k_tol,
                    ),
                    binding: CallBinding {
                        dims: vec![0, 1],
                        scalars: vec![],
                        buffers: vec![0, 1, 3],
                    },
                },
                CallCut {
                    spec: build_square_or_double(use_add_bug),
                    binding: CallBinding {
                        dims: vec![0, 1],
                        scalars: vec![],
                        buffers: vec![3, 2],
                    },
                },
            ],
        };

        // Valid decomposition across all 7 Extent variants -> Pass.
        assert!(matches!(
            verify_graph_decomposition(&ref_spec, &make_graph(false)),
            GraphVerdict::Pass(_)
        ));
        // Wrong formula (`t + t` vs `t * t`) over compound symbolic extents -> Fail(SemanticMismatch).
        assert!(matches!(
            verify_graph_decomposition(&ref_spec, &make_graph(true)),
            GraphVerdict::Fail(GraphViolation::SemanticMismatch {
                ref_buf: 2,
                is_state: false,
                ..
            })
        ));
    }

    #[test]
    fn symbolic_3d_and_4d_inout_persistent_states_updated_unchanged_and_extracted() {
        let dims3 = vec![
            DimBound {
                min: 1,
                max: 4,
                multiple_of: 1,
            },
            DimBound {
                min: 1,
                max: 6,
                multiple_of: 1,
            },
            DimBound {
                min: 2,
                max: 8,
                multiple_of: 1,
            },
        ];
        let shape3 = vec![dim_ext(0), dim_ext(1), dim_ext(2)];
        let k_tol = tol_exact(-20);

        // 3D symbolic spec with two persistent `InOut` states:
        // - `state_a` (buf 1, `null_slot_protected: true`) updated to `x + state_a`
        // - `state_b` (buf 2, `null_slot_protected: false`) UNCHANGED (`next_b = state_b`,
        //   exercising arbitrary-rank `materialize_external_slot`)
        // - `y` (buf 3, Out) = `(x + state_a) + state_b`
        let mut d = Dag::new();
        let c_sb: Vec<ValueId> = (0..3)
            .map(|a| d.push(Expr::Coord { axis: a as u32 }))
            .collect();
        let sb = d.read_nd_horner(2, &c_sb, &shape3);
        let c: Vec<ValueId> = (0..3)
            .map(|a| d.push(Expr::Coord { axis: a as u32 }))
            .collect();
        let x = d.read_nd_horner(0, &c, &shape3);
        let sa = d.read_nd_horner(1, &c, &shape3);
        let next_a = d.add(x, sa);
        let y = d.add(next_a, sb);
        let ref_spec = make_sym_spec(
            dims3.clone(),
            vec![],
            vec![
                buf_decl(Storage::F32, &shape3, Some(unit_range())),
                buf_decl(Storage::F32, &shape3, Some(unit_range())),
                buf_decl(Storage::F32, &shape3, Some(unit_range())),
                buf_decl(Storage::F32, &shape3, None),
            ],
            vec![Access::In, Access::InOut, Access::InOut, Access::Out],
            vec![false, true, false, false],
            d.0,
            vec![
                OutputDef {
                    target: 1,
                    body: next_a,
                },
                OutputDef {
                    target: 2,
                    body: sb,
                },
                OutputDef { target: 3, body: y },
            ],
            tol_exact(-10),
            vec![None; 4],
        );

        // Extract a cut updating `state_a` and computing `y` while leaving `state_b` external.
        let cut_nodes: Vec<u32> = ((sb.node + 1)..(ref_spec.math.nodes.len() as u32)).collect();
        let ext = extract_cut_spec(
            &ref_spec,
            &CutRegion {
                nodes: cut_nodes,
                cut_inputs: vec![CutInputSpec {
                    value: sb,
                    dtype: Storage::F32,
                    shape: clone_shape(&shape3),
                    value_range: None,
                }],
                intermediate_outputs: vec![],
                default_tolerance: k_tol,
                mode: Mode::ExactAlgebraic,
                min_acc_dtype: Storage::F32,
            },
        )
        .unwrap();
        // Extracted cut MUST preserve `Access::InOut` and `null_slot_protected == true` on `state_a`!
        let state_a_local = ext.external_in_bufs.iter().position(|&b| b == 1).unwrap();
        assert_eq!(ext.spec.effects.access[state_a_local], Access::InOut);
        assert!(ext.spec.effects.null_slot_protected[state_a_local]);

        let base_slots3 = || {
            vec![
                SlotDecl {
                    kind: SlotKind::ExternalIn { ref_buf: 0 },
                    dtype: Storage::F32,
                    shape: clone_shape(&shape3),
                    value_range: Some(unit_range()),
                },
                SlotDecl {
                    kind: SlotKind::State { ref_buf: 1 },
                    dtype: Storage::F32,
                    shape: clone_shape(&shape3),
                    value_range: Some(unit_range()),
                },
                SlotDecl {
                    kind: SlotKind::State { ref_buf: 2 },
                    dtype: Storage::F32,
                    shape: clone_shape(&shape3),
                    value_range: Some(unit_range()),
                },
                SlotDecl {
                    kind: SlotKind::ExternalOut { ref_buf: 3 },
                    dtype: Storage::F32,
                    shape: clone_shape(&shape3),
                    value_range: None,
                },
            ]
        };
        let valid_states = || {
            vec![
                StateTransition {
                    ref_state_buf: 1,
                    read_slot: 1,
                    write_slot: 1,
                    null_slot_protected: true,
                },
                StateTransition {
                    ref_state_buf: 2,
                    read_slot: 2,
                    write_slot: 2,
                    null_slot_protected: false,
                },
            ]
        };

        // 1. Valid 3D extracted cut + explicit identity write for unprotected `state_b` -> Pass.
        let mut db_id = Dag::new();
        let bc: Vec<ValueId> = (0..3)
            .map(|a| db_id.push(Expr::Coord { axis: a as u32 }))
            .collect();
        let bs_val = db_id.read_nd_horner(0, &bc, &shape3);
        let state_b_id_spec = make_sym_spec(
            dims3.clone(),
            vec![],
            vec![buf_decl(Storage::F32, &shape3, None)],
            vec![Access::InOut],
            vec![false],
            db_id.0,
            vec![OutputDef {
                target: 0,
                body: bs_val,
            }],
            k_tol,
            vec![None],
        );
        let g_missing_state_b_write = GraphSpec {
            slots: base_slots3(),
            states: valid_states(),
            calls: vec![CallCut {
                spec: ext.spec,
                binding: CallBinding {
                    dims: vec![0, 1, 2],
                    scalars: vec![],
                    buffers: vec![0, 1, 2, 3],
                },
            }],
        };
        assert_eq!(
            verify_graph_decomposition(&ref_spec, &g_missing_state_b_write),
            GraphVerdict::Fail(GraphViolation::UnwrittenOutput {
                ref_buf: 2,
                slot: 2,
            })
        );
        let mut valid_calls = g_missing_state_b_write.calls;
        valid_calls.push(CallCut {
            spec: state_b_id_spec,
            binding: CallBinding {
                dims: vec![0, 1, 2],
                scalars: vec![],
                buffers: vec![2],
            },
        });
        let g_valid = GraphSpec {
            slots: base_slots3(),
            states: valid_states(),
            calls: valid_calls,
        };
        match verify_graph_decomposition(&ref_spec, &g_valid) {
            GraphVerdict::Pass(cert) => {
                assert_eq!(cert.verified_outputs, vec![3]);
                assert_eq!(cert.verified_states, vec![1, 2]);
            }
            other => panic!("expected Pass for 3D updated+unchanged InOut graph, got {other:?}"),
        }

        // 2. Wrong `StateTransition::write_slot` -> `Fail(WrongStateSlot)`.
        let mut bad_states = valid_states();
        bad_states[0].write_slot = 2;
        let g_wrong_slot = GraphSpec {
            slots: base_slots3(),
            states: bad_states,
            calls: vec![],
        };
        assert_eq!(
            verify_graph_decomposition(&ref_spec, &g_wrong_slot),
            GraphVerdict::Fail(GraphViolation::WrongStateSlot {
                ref_state_buf: 1,
                expected_slot: 1,
                actual_slot: 2,
            })
        );

        // 3. Dropping `null_slot_protected` -> `Fail(ProtectedSlotViolation)`.
        let mut unprotected_spec = build_nd_add_kernel(
            dims3.clone(),
            &shape3,
            Storage::F32,
            Storage::F32,
            false,
            k_tol,
        );
        unprotected_spec.effects.access = vec![Access::In, Access::InOut, Access::Out];
        unprotected_spec.effects.null_slot_protected = vec![false, false, false];
        unprotected_spec.math.outputs.push(OutputDef {
            target: 1,
            body: unprotected_spec.math.outputs[0].body,
        });
        let g_unprot = GraphSpec {
            slots: base_slots3(),
            states: valid_states(),
            calls: vec![CallCut {
                spec: unprotected_spec,
                binding: CallBinding {
                    dims: vec![0, 1, 2],
                    scalars: vec![],
                    buffers: vec![0, 1, 3],
                },
            }],
        };
        assert_eq!(
            verify_graph_decomposition(&ref_spec, &g_unprot),
            GraphVerdict::Fail(GraphViolation::ProtectedSlotViolation {
                call: 0,
                local_buf: 1,
                slot: 1,
            })
        );

        // 4. Miswired state write (`x + state_a` written to `state_b` instead of `state_a`)
        //    -> `Fail(SemanticMismatch { ref_buf: 1, is_state: true, .. })`.
        let mut dm = Dag::new();
        let mc: Vec<ValueId> = (0..3)
            .map(|a| dm.push(Expr::Coord { axis: a as u32 }))
            .collect();
        let mx = dm.read_nd_horner(0, &mc, &shape3);
        let msa = dm.read_nd_horner(1, &mc, &shape3);
        let msb = dm.read_nd_horner(2, &mc, &shape3);
        let mna = dm.add(mx, msa);
        let my = dm.add(mna, msb);
        let miswired_k = make_sym_spec(
            dims3,
            vec![],
            vec![
                buf_decl(Storage::F32, &shape3, None),
                buf_decl(Storage::F32, &shape3, None),
                buf_decl(Storage::F32, &shape3, None),
                buf_decl(Storage::F32, &shape3, None),
            ],
            vec![Access::In, Access::In, Access::InOut, Access::Out],
            vec![false; 4],
            dm.0,
            vec![
                OutputDef {
                    target: 2,
                    body: mna,
                },
                OutputDef {
                    target: 3,
                    body: my,
                },
            ],
            k_tol,
            vec![None; 4],
        );
        let g_miswired = GraphSpec {
            slots: base_slots3(),
            states: valid_states(),
            calls: vec![CallCut {
                spec: miswired_k,
                binding: CallBinding {
                    dims: vec![0, 1, 2],
                    scalars: vec![],
                    buffers: vec![0, 1, 2, 3],
                },
            }],
        };
        assert!(matches!(
            verify_graph_decomposition(&ref_spec, &g_miswired),
            GraphVerdict::Fail(GraphViolation::SemanticMismatch {
                ref_buf: 1,
                is_state: true,
                ..
            })
        ));

        // 5. 4D unchanged `InOut` state pass-through with zero calls MUST be rejected
        //    (`effects_satisfied` requires exact write multiplicity 1 on unprotected rows).
        let shape4 = cshape(&[2, 2, 2, 2]);
        let mut d4 = Dag::new();
        let c4: Vec<ValueId> = (0..4)
            .map(|a| d4.push(Expr::Coord { axis: a as u32 }))
            .collect();
        let s4_val = d4.read_nd_horner(0, &c4, &shape4);
        let ref4_id = make_sym_spec(
            vec![],
            vec![],
            vec![buf_decl(Storage::F32, &shape4, Some(unit_range()))],
            vec![Access::InOut],
            vec![true],
            d4.0,
            vec![OutputDef {
                target: 0,
                body: s4_val,
            }],
            tol_exact(-10),
            vec![None],
        );
        let g4_id = GraphSpec {
            slots: vec![SlotDecl {
                kind: SlotKind::State { ref_buf: 0 },
                dtype: Storage::F32,
                shape: clone_shape(&shape4),
                value_range: Some(unit_range()),
            }],
            states: vec![StateTransition {
                ref_state_buf: 0,
                read_slot: 0,
                write_slot: 0,
                null_slot_protected: true,
            }],
            calls: vec![],
        };
        assert_eq!(
            verify_graph_decomposition(&ref4_id, &g4_id),
            GraphVerdict::Fail(GraphViolation::UnwrittenOutput {
                ref_buf: 0,
                slot: 0,
            })
        );
    }
}
