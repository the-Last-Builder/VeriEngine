//! Multi-dimensional `[B, H, S, 128]` / `[B, KV, S, 128]` unit tests for
//! `verify_online_reduce` and `budget_sufficient` (single-pass tiled online,
//! two-pass, symbolic/concrete `B` and `S`, `swap_xy`, all masks, `Bf16 | F32`,
//! `Bc in {16, 32, 64}`, `G in {1, 2, 4, 8}`, tail `MinU32` clamp, `< 0.05`
//! envelope at `S <= 4096, T <= 64`, and negative controls).
#[cfg(test)]
mod tests {
    use super::super::err::budget_sufficient;
    use super::super::reduce::verify_online_reduce;
    use super::super::spec_types::MaskKind;
    use verikernel_format::emit::lower_ptx;
    use verikernel_model::ir::*;
    use verikernel_model::launch::{
        CmpOp, CoreLaunch, CoreParamDecl, CoreParamKind, DimExpr, TargetArch,
    };
    use verimath_model::opspec::{
        Access, BinaryOp, BufferDecl, DimBound, Domain, Effects, Expr, Extent, Math, Mode,
        Numerics, OpSpec, OutputDef, Storage, TolerancePolicy, ToleranceScale, UnaryOp, ValueId,
    };
    use verimath_model::{CoreDy, CoreValueRange};

    const INV_SQRT_128: u32 = 0x3db5_04f3;
    const INV_LOG2: u32 = 0x3fb8_aa3b;
    const NEG_16: u32 = 0xc180_0000;

    #[derive(Clone, Copy)]
    enum Batch {
        Const(u64),
        Sym(u32, DimBound),
    }

    #[derive(Clone, Copy)]
    enum SeqDim {
        Const(u64),
        Sym(u32, DimBound),
    }

    #[derive(Clone, Copy)]
    struct MdCfg {
        target: TargetArch,
        swap_xy: bool,
        batch_grid: DimExpr,
        heads: u32,
        kv_heads: u32,
        seq_const: Option<u32>,
        seq_dim_id: Option<u32>,
        mask: MaskKind,
        out_dtype: Storage,
        bc: Option<u32>,
        has_min: bool,
    }

    fn r(id: u32) -> Reg32 {
        Reg32 { id }
    }
    fn rd(id: u32) -> Reg64 {
        Reg64 { id }
    }
    fn f(id: u32) -> RegF32 {
        RegF32 { id }
    }
    fn h(id: u32) -> Reg16 {
        Reg16 { id }
    }
    fn p(id: u32) -> Pred {
        Pred { id }
    }
    fn imm(val: u32) -> U32Operand {
        U32Operand::Imm { val }
    }
    fn reg(reg: Reg32) -> U32Operand {
        U32Operand::Reg { reg }
    }
    fn st(inst: KernelInst) -> KernelStmt {
        KernelStmt::Inst { site_id: 0, inst }
    }
    fn tol_005() -> CoreDy {
        CoreDy { m: 51, e: -10 }
    }
    fn lp(
        iv: Reg32,
        limit: Reg32,
        step: u32,
        cond_pred: Pred,
        body: Vec<KernelStmt>,
    ) -> KernelStmt {
        KernelStmt::WhileLtU32 {
            site_id: 0,
            iv,
            limit,
            step,
            cond_pred,
            loop_state_u32: Vec::new(),
            loop_state_f32: Vec::new(),
            body,
        }
    }
    fn mad(dst_r: Reg32, a_r: Reg32, b_u32: U32Operand, c_r: Reg32) -> KernelStmt {
        st(KernelInst::MadLoU32 {
            dst_r,
            a_r,
            b_u32,
            c_r,
        })
    }
    fn mw(dst_rd: Reg64, lhs_r: Reg32, v: u32) -> KernelStmt {
        st(KernelInst::MulWideU32 {
            dst_rd,
            lhs_r,
            rhs_u32: imm(v),
        })
    }
    fn a64(dst_rd: Reg64, lhs_rd: Reg64, rhs_rd: Reg64) -> KernelStmt {
        st(KernelInst::AddU64 {
            dst_rd,
            lhs_rd,
            rhs_rd,
        })
    }
    fn mv(dst_r: Reg32, src_u32: U32Operand) -> KernelStmt {
        st(KernelInst::MovU32 { dst_r, src_u32 })
    }
    fn mf_b(dst_f: RegF32, bits: u32) -> KernelStmt {
        st(KernelInst::MovF32 {
            dst_f,
            src_f32: F32Operand::Bits { bits },
        })
    }
    fn ld16(dst_f: RegF32, tmp_h: Reg16, addr_rd: Reg64) -> KernelStmt {
        st(KernelInst::LdGlobalBf16ToF32 {
            dst_f,
            tmp_h,
            addr_rd,
        })
    }
    fn fma(dst_f: RegF32, a_f: RegF32, b_f: RegF32, c_f: RegF32) -> KernelStmt {
        st(KernelInst::FmaRnF32 {
            dst_f,
            a_f,
            b_f,
            c_f,
        })
    }
    fn mulf_r(dst_f: RegF32, lhs_f: RegF32, reg: RegF32) -> KernelStmt {
        st(KernelInst::MulRnF32 {
            dst_f,
            lhs_f,
            rhs_f32: F32Operand::Reg { reg },
        })
    }
    fn mulf_c(dst_f: RegF32, lhs_f: RegF32, value: Constant, bits: u32) -> KernelStmt {
        st(KernelInst::MulRnF32 {
            dst_f,
            lhs_f,
            rhs_f32: F32Operand::Rounded { value, bits },
        })
    }
    fn selp(dst_f: RegF32, a_f32: F32Operand, b_f: RegF32, pred: Pred) -> KernelStmt {
        st(KernelInst::SelpF32 {
            dst_f,
            a_f32,
            b_f,
            pred,
        })
    }
    fn setp(dst_p: Pred, op: CmpOp, lhs_r: Reg32, rhs_u32: U32Operand) -> KernelStmt {
        st(KernelInst::SetpU32 {
            dst_p,
            op,
            lhs_r,
            rhs_u32,
        })
    }
    fn ldp(dst_rd: Reg64, param_id: u32) -> KernelStmt {
        st(KernelInst::LoadParamU64 { dst_rd, param_id })
    }
    fn rs(dst_r: Reg32, reg: SpecialReg) -> KernelStmt {
        st(KernelInst::ReadSpecial { dst_r, reg })
    }
    fn subf(dst_f: RegF32, lhs_f: RegF32, rhs_f: RegF32) -> KernelStmt {
        st(KernelInst::SubRnF32 {
            dst_f,
            lhs_f,
            rhs_f,
        })
    }
    fn ex2(dst_f: RegF32, src_f: RegF32) -> KernelStmt {
        st(KernelInst::Ex2ApproxF32 {
            dst_f,
            src_f,
            ftz: true,
        })
    }

    fn nd(n: &mut Vec<Expr>, e: Expr) -> ValueId {
        let node = n.len() as u32;
        n.push(e);
        ValueId { node, output: 0 }
    }
    fn bn(n: &mut Vec<Expr>, binary_op: BinaryOp, lhs: ValueId, rhs: ValueId) -> ValueId {
        nd(
            n,
            Expr::Binary {
                binary_op,
                lhs,
                rhs,
            },
        )
    }
    fn un(n: &mut Vec<Expr>, unary_op: UnaryOp, arg: ValueId) -> ValueId {
        nd(n, Expr::Unary { unary_op, arg })
    }
    fn fold(n: &mut Vec<Expr>, init: ValueId, lo: ValueId, hi: ValueId, step: ValueId) -> ValueId {
        nd(n, Expr::Fold { init, lo, hi, step })
    }
    fn ite(n: &mut Vec<Expr>, cond: ValueId, then_expr: ValueId, else_expr: ValueId) -> ValueId {
        nd(
            n,
            Expr::If {
                cond,
                then_expr,
                else_expr,
            },
        )
    }
    fn md_idx(
        n: &mut Vec<Expr>,
        hk: u32,
        seq: SeqDim,
        hg: ValueId,
        pos: ValueId,
        c: ValueId,
    ) -> ValueId {
        let b0 = nd(n, Expr::Coord { axis: 0 });
        let hl = nd(n, Expr::IntLit { int_val: hk as i64 });
        let bm = bn(n, BinaryOp::Mul, b0, hl);
        let bh = bn(n, BinaryOp::Add, bm, hg);
        let sv = match seq {
            SeqDim::Const(v) => nd(n, Expr::IntLit { int_val: v as i64 }),
            SeqDim::Sym(id, _) => nd(n, Expr::Dim { id }),
        };
        let rm = bn(n, BinaryOp::Mul, bh, sv);
        let row = bn(n, BinaryOp::Add, rm, pos);
        let d128 = nd(n, Expr::IntLit { int_val: 128 });
        let om = bn(n, BinaryOp::Mul, row, d128);
        bn(n, BinaryOp::Add, om, c)
    }

    fn build_md_spec(
        batch: Batch,
        heads: u32,
        kv: u32,
        seq: SeqDim,
        mask: MaskKind,
        dtype: Storage,
        tol: CoreDy,
    ) -> OpSpec {
        let mut n = Vec::new();
        let pg = heads / kv;
        let hc = nd(&mut n, Expr::Coord { axis: 1 });
        let ic = nd(&mut n, Expr::Coord { axis: 2 });
        let cc = nd(&mut n, Expr::Coord { axis: 3 });
        let g = if pg == 1 {
            hc
        } else {
            let l = nd(&mut n, Expr::IntLit { int_val: pg as i64 });
            bn(&mut n, BinaryOp::FloorDiv, hc, l)
        };
        let dl = nd(&mut n, Expr::Local { depth: 0 });
        let ji = nd(&mut n, Expr::Local { depth: 2 });
        let qi = md_idx(&mut n, heads, seq, hc, ic, dl);
        let ki = md_idx(&mut n, kv, seq, g, ji, dl);
        let qr = nd(&mut n, Expr::Read { buf: 0, index: qi });
        let kr = nd(&mut n, Expr::Read { buf: 1, index: ki });
        let da = nd(&mut n, Expr::Local { depth: 1 });
        let dt = bn(&mut n, BinaryOp::Mul, qr, kr);
        let ds = bn(&mut n, BinaryOp::Add, da, dt);
        let dz = nd(
            &mut n,
            Expr::RealLit {
                real_val: CoreDy { m: 0, e: 0 },
            },
        );
        let d0 = nd(&mut n, Expr::IntLit { int_val: 0 });
        let d128 = nd(&mut n, Expr::IntLit { int_val: 128 });
        let dot = fold(&mut n, dz, d0, d128, ds);
        let tr = un(&mut n, UnaryOp::ToReal, d128);
        let sq = un(&mut n, UnaryOp::Sqrt, tr);
        let sc = bn(&mut n, BinaryOp::Div, dot, sq);
        let ex = un(&mut n, UnaryOp::Exp, sc);
        let jo = nd(&mut n, Expr::Local { depth: 0 });
        let w = match mask {
            MaskKind::Full => ex,
            MaskKind::Causal => {
                let c = bn(&mut n, BinaryOp::Gt, jo, ic);
                ite(&mut n, c, dz, ex)
            }
            MaskKind::SlidingWindow { window } => {
                let c = bn(&mut n, BinaryOp::Gt, jo, ic);
                let df = bn(&mut n, BinaryOp::Sub, ic, jo);
                let wl = nd(
                    &mut n,
                    Expr::IntLit {
                        int_val: window as i64,
                    },
                );
                let far = bn(&mut n, BinaryOp::Ge, df, wl);
                let or = bn(&mut n, BinaryOp::Or, c, far);
                ite(&mut n, or, dz, ex)
            }
        };
        let vi = md_idx(&mut n, kv, seq, g, jo, cc);
        let vr = nd(&mut n, Expr::Read { buf: 2, index: vi });
        let na = nd(&mut n, Expr::Local { depth: 1 });
        let nt = bn(&mut n, BinaryOp::Mul, w, vr);
        let ns = bn(&mut n, BinaryOp::Add, na, nt);
        let shi = match seq {
            SeqDim::Const(v) => nd(&mut n, Expr::IntLit { int_val: v as i64 }),
            SeqDim::Sym(id, _) => nd(&mut n, Expr::Dim { id }),
        };
        let nf = fold(&mut n, dz, d0, shi, ns);
        let ma = nd(&mut n, Expr::Local { depth: 1 });
        let ms = bn(&mut n, BinaryOp::Add, ma, w);
        let mf = fold(&mut n, dz, d0, shi, ms);
        let root = bn(&mut n, BinaryOp::Div, nf, mf);

        let mut dims = Vec::new();
        if let Batch::Sym(id, b) = batch {
            dims.resize(
                id as usize + 1,
                DimBound {
                    min: 1,
                    max: 1,
                    multiple_of: 1,
                },
            );
            dims[id as usize] = b;
        }
        if let SeqDim::Sym(id, b) = seq {
            if dims.len() <= id as usize {
                dims.resize(
                    id as usize + 1,
                    DimBound {
                        min: 1,
                        max: 1,
                        multiple_of: 1,
                    },
                );
            }
            dims[id as usize] = b;
        }
        if dims.is_empty() {
            dims.push(DimBound {
                min: 1,
                max: 1,
                multiple_of: 1,
            });
        }
        let be = || match batch {
            Batch::Const(v) => Extent::Const { val: v },
            Batch::Sym(dim_id, _) => Extent::Dim { dim_id },
        };
        let se = || match seq {
            SeqDim::Const(v) => Extent::Const { val: v },
            SeqDim::Sym(dim_id, _) => Extent::Dim { dim_id },
        };
        let rng = Some(CoreValueRange {
            lo: CoreDy { m: -1, e: 0 },
            hi: CoreDy { m: 1, e: 0 },
        });
        let mk_b = |dt, hd, value_range| BufferDecl {
            dtype: dt,
            shape: vec![
                be(),
                Extent::Const { val: hd as u64 },
                se(),
                Extent::Const { val: 128 },
            ],
            value_range,
            elem_invariant: None,
        };
        let buffers = vec![
            mk_b(Storage::Bf16, heads, rng),
            mk_b(Storage::Bf16, kv, rng),
            mk_b(Storage::Bf16, kv, rng),
            mk_b(dtype, heads, None),
        ];
        OpSpec {
            domain: Domain {
                dims,
                scalars: Vec::new(),
                buffers,
                constraints: Vec::new(),
            },
            math: Math {
                nodes: n,
                outputs: vec![OutputDef {
                    target: 3,
                    body: root,
                }],
            },
            numerics: Numerics {
                mode: Mode::ExactAlgebraic,
                min_acc_dtype: Storage::F32,
                require_finite: true,
                default_tolerance: Some(TolerancePolicy::Bounded {
                    abs_tol: tol,
                    rel_tol: CoreDy { m: 0, e: 0 },
                    scale: ToleranceScale::Exact,
                }),
                output_tolerance: vec![None; 4],
            },
            effects: Effects {
                access: vec![Access::In, Access::In, Access::In, Access::Out],
                null_slot_protected: vec![false; 4],
            },
        }
    }

    fn emit_dot(
        b: &mut Vec<KernelStmt>,
        kv_r: Reg32,
        seq_op: U32Operand,
        j_r: Reg32,
        i_r: Reg32,
        w_r: Reg32,
        mask: MaskKind,
    ) -> Option<Pred> {
        b.extend([
            mad(r(16), kv_r, seq_op, j_r),
            mw(rd(10), r(16), 256),
            a64(rd(11), rd(1), rd(10)),
            mv(r(17), imm(0)),
            mf_b(f(6), 0),
            lp(
                r(17),
                w_r,
                1,
                p(3),
                vec![
                    mw(rd(12), r(17), 2),
                    a64(rd(13), rd(5), rd(12)),
                    ld16(f(7), h(0), rd(13)),
                    a64(rd(14), rd(11), rd(12)),
                    ld16(f(8), h(1), rd(14)),
                    fma(f(6), f(7), f(8), f(6)),
                ],
            ),
            mulf_c(f(6), f(6), Constant::InvSqrt { n: 128 }, INV_SQRT_128),
        ]);
        match mask {
            MaskKind::Full => None,
            MaskKind::Causal => {
                b.push(setp(p(4), CmpOp::Gt, j_r, reg(i_r)));
                Some(p(4))
            }
            MaskKind::SlidingWindow { window } => {
                b.push(st(KernelInst::SubU32 {
                    dst_r: r(18),
                    lhs_r: i_r,
                    rhs_u32: reg(j_r),
                }));
                b.push(setp(p(4), CmpOp::Ge, r(18), imm(window)));
                Some(p(4))
            }
        }
    }

    fn run_md(spec: &OpSpec, c: MdCfg) -> bool {
        let mut params: Vec<CoreParamDecl> = (0u32..4)
            .map(|id| CoreParamDecl {
                param_id: id,
                name: format!("b_{id}").into_bytes(),
                kind: CoreParamKind::Ptr { buf_id: id },
            })
            .collect();
        let spid = c.seq_dim_id.map(|dim_id| {
            params.push(CoreParamDecl {
                param_id: 4,
                name: b"seq_len".to_vec(),
                kind: CoreParamKind::ScalarDim { dim_id },
            });
            4u32
        });
        let s_ex = match (c.seq_dim_id, c.seq_const) {
            (Some(dim_id), _) => DimExpr::Dim { dim_id },
            (None, Some(v)) => DimExpr::Const { val: v as u64 },
            _ => DimExpr::Const { val: 128 },
        };
        let h_ex = DimExpr::Const {
            val: c.heads as u64,
        };
        let grid = if c.swap_xy {
            [h_ex, s_ex, c.batch_grid]
        } else {
            [s_ex, h_ex, c.batch_grid]
        };
        let launch = CoreLaunch {
            entry_name: b"md_online_reduce".to_vec(),
            target_arch: c.target,
            block: [128, 1, 1],
            grid,
            static_smem_bytes: 0,
            dynamic_smem_bytes: 0,
            max_smem_limit: 48 * 1024,
            maxnreg: None,
            params,
            tensor_maps: Vec::new(),
            shared_regions: Vec::new(),
        };

        let mut body = vec![ldp(rd(0), 0), ldp(rd(1), 1), ldp(rd(2), 2), ldp(rd(3), 3)];
        let seq_op = match spid {
            Some(pid) => {
                body.push(st(KernelInst::LoadParamU32 {
                    dst_r: r(8),
                    param_id: pid,
                }));
                reg(r(8))
            }
            None => imm(c.seq_const.unwrap_or(128)),
        };
        let (ir, hr) = if c.swap_xy {
            (SpecialReg::CtaIdY, SpecialReg::CtaIdX)
        } else {
            (SpecialReg::CtaIdX, SpecialReg::CtaIdY)
        };
        let gsh = (c.heads / c.kv_heads).ilog2();
        let (orb, ocb) = if c.out_dtype == Storage::F32 {
            (512, 4)
        } else {
            (256, 2)
        };
        body.extend([
            rs(r(0), SpecialReg::TidX),
            rs(r(2), ir),
            rs(r(1), hr),
            rs(r(4), SpecialReg::CtaIdZ),
            st(KernelInst::ShrU32 {
                dst_r: r(3),
                src_r: r(1),
                shift: gsh,
            }),
            mad(r(5), r(4), imm(c.heads), r(1)),
            mad(r(6), r(4), imm(c.kv_heads), r(3)),
            mad(r(7), r(5), seq_op, r(2)),
            mw(rd(4), r(7), 256),
            a64(rd(5), rd(0), rd(4)),
            mw(rd(4), r(7), orb),
            a64(rd(6), rd(3), rd(4)),
            mw(rd(7), r(0), 2),
            mw(rd(9), r(0), ocb),
            a64(rd(8), rd(6), rd(9)),
            mv(r(9), imm(128)),
        ]);
        let lim = if spid.is_some() {
            r(8)
        } else {
            body.push(mv(r(10), imm(c.seq_const.unwrap_or(128))));
            r(10)
        };

        let mk_max = |jr: Reg32| {
            let mut b = Vec::new();
            if let Some(mp) = emit_dot(&mut b, r(6), seq_op, jr, r(2), r(9), c.mask) {
                b.push(selp(f(6), F32Operand::Reg { reg: f(0) }, f(6), mp));
            }
            b.push(st(KernelInst::MaxF32 {
                dst_f: f(0),
                lhs_f: f(0),
                rhs_f: f(6),
            }));
            b
        };
        let mk_acc = |jr: Reg32| {
            let mut b = Vec::new();
            let mp = emit_dot(&mut b, r(6), seq_op, jr, r(2), r(9), c.mask);
            b.extend([
                mw(rd(15), r(16), 256),
                a64(rd(16), rd(2), rd(15)),
                a64(rd(17), rd(16), rd(7)),
                ld16(f(5), h(2), rd(17)),
            ]);
            if let Some(pr) = mp {
                b.push(selp(f(6), F32Operand::Reg { reg: f(0) }, f(6), pr));
            }
            b.extend([
                subf(f(6), f(6), f(0)),
                mulf_c(f(6), f(6), Constant::InvLog { n: 2 }, INV_LOG2),
                ex2(f(6), f(6)),
            ]);
            if let Some(pr) = mp {
                b.push(selp(f(6), F32Operand::Bits { bits: 0 }, f(6), pr));
            }
            b.push(fma(f(1), f(6), f(5), f(1)));
            b.push(st(KernelInst::AddRnF32 {
                dst_f: f(2),
                lhs_f: f(2),
                rhs_f32: F32Operand::Reg { reg: f(6) },
            }));
            b
        };

        if let Some(bc) = c.bc {
            body.extend([
                mf_b(f(0), NEG_16),
                mf_b(f(1), 0),
                mf_b(f(2), 0),
                mv(r(11), imm(0)),
            ]);
            let mut ob = vec![st(KernelInst::AddU32 {
                dst_r: r(12),
                lhs_r: r(11),
                rhs_u32: imm(bc),
            })];
            if c.has_min {
                ob.push(st(KernelInst::MinU32 {
                    dst_r: r(12),
                    lhs_r: r(12),
                    rhs_r: lim,
                }));
            }
            ob.extend([
                st(KernelInst::MovF32 {
                    dst_f: f(3),
                    src_f32: F32Operand::Reg { reg: f(0) },
                }),
                mv(r(13), reg(r(11))),
                lp(r(13), r(12), 1, p(0), mk_max(r(13))),
                subf(f(4), f(3), f(0)),
                mulf_c(f(4), f(4), Constant::InvLog { n: 2 }, INV_LOG2),
                ex2(f(4), f(4)),
                mulf_r(f(1), f(1), f(4)),
                mulf_r(f(2), f(2), f(4)),
                mv(r(14), reg(r(11))),
                lp(r(14), r(12), 1, p(1), mk_acc(r(14))),
            ]);
            body.push(lp(r(11), lim, bc, p(2), ob));
        } else {
            body.extend([
                mv(r(13), imm(0)),
                mf_b(f(0), NEG_16),
                lp(r(13), lim, 1, p(0), mk_max(r(13))),
                mv(r(14), imm(0)),
                mf_b(f(1), 0),
                mf_b(f(2), 0),
                lp(r(14), lim, 1, p(1), mk_acc(r(14))),
            ]);
        }
        body.push(st(KernelInst::RcpApproxFtzF32 {
            dst_f: f(2),
            src_f: f(2),
        }));
        body.push(mulf_r(f(1), f(1), f(2)));
        body.push(if c.out_dtype == Storage::F32 {
            st(KernelInst::StGlobalF32 {
                addr_rd: rd(8),
                val_f: f(1),
            })
        } else {
            st(KernelInst::StGlobalF32AsBf16 {
                addr_rd: rd(8),
                tmp_h: h(3),
                val_f: f(1),
            })
        });
        let prog = KernelProgram {
            reg_p_count: 8,
            reg_h_count: 4,
            reg_r_count: 24,
            reg_rd_count: 20,
            reg_f_count: 12,
            body,
        };
        let lowered = lower_ptx(&launch, &prog).expect("lower_ptx failed");
        verify_online_reduce(spec, &prog, &launch, &lowered.lines)
    }

    fn base_md(
        heads: u32,
        kv_heads: u32,
        mask: MaskKind,
        out_dtype: Storage,
        bc: Option<u32>,
    ) -> MdCfg {
        MdCfg {
            target: TargetArch::Sm120,
            swap_xy: false,
            batch_grid: DimExpr::Const { val: 1 },
            heads,
            kv_heads,
            seq_const: None,
            seq_dim_id: Some(0),
            mask,
            out_dtype,
            bc,
            has_min: false,
        }
    }

    #[test]
    fn single_pass_bc_and_group_ratios() {
        let seq = SeqDim::Sym(
            0,
            DimBound {
                min: 64,
                max: 1024,
                multiple_of: 64,
            },
        );
        let spec = build_md_spec(
            Batch::Const(1),
            4,
            2,
            seq,
            MaskKind::Causal,
            Storage::Bf16,
            tol_005(),
        );
        for bc in [16u32, 32, 64] {
            assert!(run_md(
                &spec,
                base_md(4, 2, MaskKind::Causal, Storage::Bf16, Some(bc))
            ));
        }
        for kv in [8u32, 4, 2, 1] {
            let s2 = build_md_spec(
                Batch::Const(1),
                8,
                kv,
                seq,
                MaskKind::Causal,
                Storage::Bf16,
                tol_005(),
            );
            assert!(run_md(
                &s2,
                base_md(8, kv, MaskKind::Causal, Storage::Bf16, Some(32))
            ));
        }
    }

    #[test]
    fn single_pass_tail_clamp_positive_and_negative() {
        let seq = SeqDim::Sym(
            0,
            DimBound {
                min: 17,
                max: 200,
                multiple_of: 1,
            },
        );
        let spec = build_md_spec(
            Batch::Const(1),
            4,
            2,
            seq,
            MaskKind::Causal,
            Storage::Bf16,
            tol_005(),
        );
        let mut cfg = base_md(4, 2, MaskKind::Causal, Storage::Bf16, Some(32));
        cfg.has_min = true;
        assert!(run_md(&spec, cfg));
        cfg.has_min = false;
        assert!(!run_md(&spec, cfg));
    }

    #[test]
    fn single_pass_masks_dtypes_and_s4096_t64_under_005() {
        let seq = SeqDim::Sym(
            0,
            DimBound {
                min: 64,
                max: 4096,
                multiple_of: 64,
            },
        );
        for mask in [
            MaskKind::Causal,
            MaskKind::Full,
            MaskKind::SlidingWindow { window: 32 },
        ] {
            for dt in [Storage::Bf16, Storage::F32] {
                let spec = build_md_spec(Batch::Const(1), 4, 2, seq, mask, dt, tol_005());
                assert!(run_md(&spec, base_md(4, 2, mask, dt, Some(64))));
            }
        }
    }

    #[test]
    fn single_pass_batch_swap_and_two_pass_multidim() {
        let seq = SeqDim::Sym(
            1,
            DimBound {
                min: 32,
                max: 256,
                multiple_of: 32,
            },
        );
        let bsym = Batch::Sym(
            0,
            DimBound {
                min: 1,
                max: 4,
                multiple_of: 1,
            },
        );
        for swap_xy in [false, true] {
            let sc = build_md_spec(
                Batch::Const(2),
                4,
                2,
                SeqDim::Const(128),
                MaskKind::Causal,
                Storage::Bf16,
                tol_005(),
            );
            let mut cc = base_md(4, 2, MaskKind::Causal, Storage::Bf16, Some(32));
            cc.swap_xy = swap_xy;
            cc.batch_grid = DimExpr::Const { val: 2 };
            cc.seq_const = Some(128);
            cc.seq_dim_id = None;
            assert!(run_md(&sc, cc));

            let ss = build_md_spec(bsym, 4, 2, seq, MaskKind::Causal, Storage::F32, tol_005());
            let mut cs = base_md(4, 2, MaskKind::Causal, Storage::F32, Some(32));
            cs.target = TargetArch::Sm90a;
            cs.swap_xy = swap_xy;
            cs.batch_grid = DimExpr::Dim { dim_id: 0 };
            cs.seq_dim_id = Some(1);
            assert!(run_md(&ss, cs));
        }

        let seq2 = SeqDim::Sym(
            0,
            DimBound {
                min: 16,
                max: 512,
                multiple_of: 1,
            },
        );
        for mask in [MaskKind::Full, MaskKind::SlidingWindow { window: 32 }] {
            let spec = build_md_spec(Batch::Const(2), 8, 2, seq2, mask, Storage::F32, tol_005());
            let mut cfg = base_md(8, 2, mask, Storage::F32, None);
            cfg.batch_grid = DimExpr::Const { val: 2 };
            assert!(run_md(&spec, cfg));
        }
    }

    #[test]
    fn budget_and_mask_mismatch_controls() {
        assert!(budget_sufficient(4096, 64, Storage::Bf16, tol_005()));
        assert!(budget_sufficient(4096, 64, Storage::F32, tol_005()));
        assert!(!budget_sufficient(
            4096,
            64,
            Storage::Bf16,
            CoreDy { m: 1, e: -10 }
        ));
        assert!(!budget_sufficient(
            128,
            0,
            Storage::F32,
            CoreDy { m: 1, e: -14 }
        ));

        let seq = SeqDim::Sym(
            0,
            DimBound {
                min: 32,
                max: 256,
                multiple_of: 32,
            },
        );
        let win_spec = build_md_spec(
            Batch::Const(1),
            4,
            2,
            seq,
            MaskKind::SlidingWindow { window: 32 },
            Storage::Bf16,
            tol_005(),
        );
        assert!(!run_md(
            &win_spec,
            base_md(4, 2, MaskKind::Causal, Storage::Bf16, Some(32))
        ));
        assert!(!run_md(
            &win_spec,
            base_md(4, 2, MaskKind::Full, Storage::Bf16, Some(32))
        ));
    }
}
