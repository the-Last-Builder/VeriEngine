//! 1D flattened `[H*S*128]` / `[KV*S*128]` unit tests for `verify_online_reduce`
//! exercising the zero-dim/zero-scalar ABI path across all four Hopper/Blackwell
//! targets, both two-pass reference consumer shapes and single-pass tiled online
//! variants, permuted buffer/register IDs, and all negative control twins.
#[cfg(test)]
mod tests {
    use super::super::reduce::verify_online_reduce;
    use super::super::spec_types::MaskKind;
    use verikernel_format::emit::lower_ptx;
    use verikernel_model::ir::*;
    use verikernel_model::launch::{
        CmpOp, CoreLaunch, CoreParamDecl, CoreParamKind, DimExpr, TargetArch,
    };
    use verimath_model::opspec::{
        Access, BinaryOp, BufferDecl, Domain, Effects, Expr, Extent, Math, Mode, Numerics, OpSpec,
        OutputDef, Storage, TolerancePolicy, ToleranceScale, UnaryOp, ValueId,
    };
    use verimath_model::{CoreDy, CoreValueRange};

    const INV_SQRT_128: u32 = 0x3db5_04f3;
    const INV_LOG2: u32 = 0x3fb8_aa3b;
    const NEG_16: u32 = 0xc180_0000;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Neg {
        None,
        WrongGroup,
        SwapAdjacentV,
        OmitDiagonalMask,
        OmitHalfDot,
        SkipLastTile,
    }

    #[derive(Clone, Copy)]
    struct FlatCfg {
        target: TargetArch,
        heads: u32,
        kv_heads: u32,
        seq_len: u32,
        mask: MaskKind,
        out_dtype: Storage,
        buf_ids: [u32; 4],
        reg_shift: u32,
        bc: Option<u32>,
        neg: Neg,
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

    fn build_flat_spec(
        heads: u32,
        kv: u32,
        s: u32,
        mask: MaskKind,
        dt: Storage,
        tol: CoreDy,
        bufs: [u32; 4],
    ) -> OpSpec {
        let [qb, kb, vb, ob] = bufs;
        let pg = heads / kv;
        let ql = (heads as u64) * (s as u64) * 128;
        let kvl = (kv as u64) * (s as u64) * 128;
        let pairs = (heads as u64) * (s as u64) * (s as u64);

        let mut n = Vec::new();
        let pid = nd(&mut n, Expr::Coord { axis: 0 });
        let tid = nd(&mut n, Expr::IntLit { int_val: s as i64 });
        let qid = bn(&mut n, BinaryOp::FloorDiv, pid, tid);
        let jid = bn(&mut n, BinaryOp::Mod, pid, tid);
        let iid = bn(&mut n, BinaryOp::Mod, qid, tid);
        let hid = bn(&mut n, BinaryOp::FloorDiv, qid, tid);
        let gid = if pg == 1 {
            hid
        } else {
            let pgl = nd(&mut n, Expr::IntLit { int_val: pg as i64 });
            bn(&mut n, BinaryOp::FloorDiv, hid, pgl)
        };
        let gb = bn(&mut n, BinaryOp::Mul, gid, tid);
        let kid = bn(&mut n, BinaryOp::Add, gb, jid);
        let fw = nd(&mut n, Expr::IntLit { int_val: 128 });
        let qbase = bn(&mut n, BinaryOp::Mul, qid, fw);
        let kbase = bn(&mut n, BinaryOp::Mul, kid, fw);
        let qd = nd(&mut n, Expr::Local { depth: 0 });
        let qidx = bn(&mut n, BinaryOp::Add, qbase, qd);
        let kidx = bn(&mut n, BinaryOp::Add, kbase, qd);
        let c0 = nd(&mut n, Expr::Coord { axis: 0 });
        let qr = nd(&mut n, Expr::Read { buf: qb, index: c0 });
        let kr = nd(&mut n, Expr::Read { buf: kb, index: c0 });
        let qat = nd(
            &mut n,
            Expr::At {
                value: qr,
                extent: ql,
                index: qidx,
            },
        );
        let kat = nd(
            &mut n,
            Expr::At {
                value: kr,
                extent: kvl,
                index: kidx,
            },
        );
        let da = nd(&mut n, Expr::Local { depth: 1 });
        let dterm = bn(&mut n, BinaryOp::Mul, qat, kat);
        let dstep = bn(&mut n, BinaryOp::Add, da, dterm);
        let dz = nd(
            &mut n,
            Expr::RealLit {
                real_val: CoreDy { m: 0, e: 0 },
            },
        );
        let d0 = nd(&mut n, Expr::IntLit { int_val: 0 });
        let dot = nd(
            &mut n,
            Expr::Fold {
                init: dz,
                lo: d0,
                hi: fw,
                step: dstep,
            },
        );
        let tr = nd(
            &mut n,
            Expr::Unary {
                unary_op: UnaryOp::ToReal,
                arg: fw,
            },
        );
        let sq = nd(
            &mut n,
            Expr::Unary {
                unary_op: UnaryOp::Sqrt,
                arg: tr,
            },
        );
        let sc = bn(&mut n, BinaryOp::Div, dot, sq);
        let ex = nd(
            &mut n,
            Expr::Unary {
                unary_op: UnaryOp::Exp,
                arg: sc,
            },
        );
        let ch = match mask {
            MaskKind::Full => ex,
            MaskKind::Causal => {
                let c = bn(&mut n, BinaryOp::Gt, jid, iid);
                nd(
                    &mut n,
                    Expr::If {
                        cond: c,
                        then_expr: dz,
                        else_expr: ex,
                    },
                )
            }
            MaskKind::SlidingWindow { window } => {
                let c = bn(&mut n, BinaryOp::Gt, jid, iid);
                let df = bn(&mut n, BinaryOp::Sub, iid, jid);
                let wl = nd(
                    &mut n,
                    Expr::IntLit {
                        int_val: window as i64,
                    },
                );
                let far = bn(&mut n, BinaryOp::Ge, df, wl);
                let or = bn(&mut n, BinaryOp::Or, c, far);
                nd(
                    &mut n,
                    Expr::If {
                        cond: or,
                        then_expr: dz,
                        else_expr: ex,
                    },
                )
            }
        };

        let orow = bn(&mut n, BinaryOp::FloorDiv, c0, fw);
        let comp = bn(&mut n, BinaryOp::Mod, c0, fw);
        let first = bn(&mut n, BinaryOp::Mul, orow, tid);
        let wj = nd(&mut n, Expr::Local { depth: 0 });
        let widx = bn(&mut n, BinaryOp::Add, first, wj);
        let wat = nd(
            &mut n,
            Expr::At {
                value: ch,
                extent: pairs,
                index: widx,
            },
        );
        let keyat = nd(
            &mut n,
            Expr::At {
                value: kid,
                extent: pairs,
                index: widx,
            },
        );
        let vbase = bn(&mut n, BinaryOp::Mul, keyat, fw);
        let vidx = bn(&mut n, BinaryOp::Add, vbase, comp);
        let vr = nd(&mut n, Expr::Read { buf: vb, index: c0 });
        let vat = nd(
            &mut n,
            Expr::At {
                value: vr,
                extent: kvl,
                index: vidx,
            },
        );
        let na = nd(&mut n, Expr::Local { depth: 1 });
        let nterm = bn(&mut n, BinaryOp::Mul, wat, vat);
        let nstep = bn(&mut n, BinaryOp::Add, na, nterm);
        let nf = nd(
            &mut n,
            Expr::Fold {
                init: dz,
                lo: d0,
                hi: tid,
                step: nstep,
            },
        );
        let ma = nd(&mut n, Expr::Local { depth: 1 });
        let mstep = bn(&mut n, BinaryOp::Add, ma, wat);
        let mf = nd(
            &mut n,
            Expr::Fold {
                init: dz,
                lo: d0,
                hi: tid,
                step: mstep,
            },
        );
        let root = bn(&mut n, BinaryOp::Div, nf, mf);

        let rng = Some(CoreValueRange {
            lo: CoreDy { m: -1, e: 0 },
            hi: CoreDy { m: 1, e: 0 },
        });
        let mut buffers = Vec::with_capacity(4);
        let mut access = Vec::with_capacity(4);
        for id in 0u32..4 {
            let (dtype, len, vrng, acc) = if id == qb {
                (Storage::Bf16, ql, rng, Access::In)
            } else if id == kb || id == vb {
                (Storage::Bf16, kvl, rng, Access::In)
            } else {
                (dt, ql, None, Access::Out)
            };
            buffers.push(BufferDecl {
                dtype,
                shape: vec![Extent::Const { val: len }],
                value_range: vrng,
                elem_invariant: None,
            });
            access.push(acc);
        }
        OpSpec {
            domain: Domain {
                dims: Vec::new(),
                scalars: Vec::new(),
                buffers,
                constraints: Vec::new(),
            },
            math: Math {
                nodes: n,
                outputs: vec![OutputDef {
                    target: ob,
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
                access,
                null_slot_protected: vec![false; 4],
            },
        }
    }

    fn emit_dot(
        b: &mut Vec<KernelStmt>,
        sh: u32,
        grp: Reg32,
        seq: u32,
        j_r: Reg32,
        i_r: Reg32,
        w_r: Reg32,
        mask: MaskKind,
    ) -> Option<Pred> {
        b.extend([
            mad(r(sh + 14), grp, imm(seq), j_r),
            mw(rd(sh + 10), r(sh + 14), 256),
            a64(rd(sh + 11), rd(sh + 1), rd(sh + 10)),
            mv(r(sh + 15), imm(0)),
            mf_b(f(sh + 6), 0),
            lp(
                r(sh + 15),
                w_r,
                1,
                p(3),
                vec![
                    mw(rd(sh + 12), r(sh + 15), 2),
                    a64(rd(sh + 13), rd(sh + 5), rd(sh + 12)),
                    ld16(f(sh + 7), h(0), rd(sh + 13)),
                    a64(rd(sh + 14), rd(sh + 11), rd(sh + 12)),
                    ld16(f(sh + 8), h(1), rd(sh + 14)),
                    fma(f(sh + 6), f(sh + 7), f(sh + 8), f(sh + 6)),
                ],
            ),
            mulf_c(
                f(sh + 6),
                f(sh + 6),
                Constant::InvSqrt { n: 128 },
                INV_SQRT_128,
            ),
        ]);
        match mask {
            MaskKind::Full => None,
            MaskKind::Causal => {
                b.push(setp(p(4), CmpOp::Gt, j_r, reg(i_r)));
                Some(p(4))
            }
            MaskKind::SlidingWindow { window } => {
                b.push(st(KernelInst::SubU32 {
                    dst_r: r(sh + 16),
                    lhs_r: i_r,
                    rhs_u32: reg(j_r),
                }));
                b.push(setp(p(4), CmpOp::Ge, r(sh + 16), imm(window)));
                Some(p(4))
            }
        }
    }

    fn run_flat(spec: &OpSpec, c: FlatCfg) -> bool {
        let [qb, kb, vb, ob] = c.buf_ids;
        let sh = c.reg_shift;
        let params: Vec<CoreParamDecl> = (0u32..4)
            .map(|id| CoreParamDecl {
                param_id: id,
                name: format!("p_{id}").into_bytes(),
                kind: CoreParamKind::Ptr { buf_id: id },
            })
            .collect();
        let launch = CoreLaunch {
            entry_name: b"flat1d_online_reduce".to_vec(),
            target_arch: c.target,
            block: [128, 1, 1],
            grid: [
                DimExpr::Const {
                    val: (c.heads as u64) * (c.seq_len as u64),
                },
                DimExpr::Const { val: 1 },
                DimExpr::Const { val: 1 },
            ],
            static_smem_bytes: 0,
            dynamic_smem_bytes: 0,
            max_smem_limit: 48 * 1024,
            maxnreg: None,
            params,
            tensor_maps: Vec::new(),
            shared_regions: Vec::new(),
        };

        let gsh = if c.neg == Neg::WrongGroup {
            2
        } else {
            (c.heads / c.kv_heads).ilog2()
        };
        let (orb, ocb) = if c.out_dtype == Storage::F32 {
            (512, 4)
        } else {
            (256, 2)
        };
        let wimm = if c.neg == Neg::OmitHalfDot { 64 } else { 128 };
        let eimm = if c.neg == Neg::SkipLastTile {
            c.seq_len - 64
        } else {
            c.seq_len
        };

        let mut body = vec![
            st(KernelInst::LoadParamU64 {
                dst_rd: rd(sh),
                param_id: qb,
            }),
            st(KernelInst::LoadParamU64 {
                dst_rd: rd(sh + 1),
                param_id: kb,
            }),
            st(KernelInst::LoadParamU64 {
                dst_rd: rd(sh + 2),
                param_id: vb,
            }),
            st(KernelInst::LoadParamU64 {
                dst_rd: rd(sh + 3),
                param_id: ob,
            }),
            st(KernelInst::ReadSpecial {
                dst_r: r(sh),
                reg: SpecialReg::CtaIdX,
            }),
            st(KernelInst::ReadSpecial {
                dst_r: r(sh + 1),
                reg: SpecialReg::TidX,
            }),
            st(KernelInst::AndB32 {
                dst_r: r(sh + 2),
                src_r: r(sh),
                mask: c.heads - 1,
            }),
            st(KernelInst::ShrU32 {
                dst_r: r(sh + 3),
                src_r: r(sh),
                shift: c.heads.ilog2(),
            }),
            st(KernelInst::ShrU32 {
                dst_r: r(sh + 4),
                src_r: r(sh + 2),
                shift: gsh,
            }),
            mad(r(sh + 5), r(sh + 2), imm(c.seq_len), r(sh + 3)),
            mw(rd(sh + 4), r(sh + 5), 256),
            a64(rd(sh + 5), rd(sh), rd(sh + 4)),
            mw(rd(sh + 4), r(sh + 5), orb),
            a64(rd(sh + 6), rd(sh + 3), rd(sh + 4)),
            mw(rd(sh + 7), r(sh + 1), 2),
            mw(rd(sh + 9), r(sh + 1), ocb),
            a64(rd(sh + 8), rd(sh + 6), rd(sh + 9)),
            mv(r(sh + 6), imm(wimm)),
            mv(r(sh + 7), imm(eimm)),
        ];
        let mi = if c.neg == Neg::OmitDiagonalMask {
            body.push(st(KernelInst::AndB32 {
                dst_r: r(sh + 8),
                src_r: r(sh + 3),
                mask: !63u32,
            }));
            body.push(st(KernelInst::AddU32 {
                dst_r: r(sh + 8),
                lhs_r: r(sh + 8),
                rhs_u32: imm(63),
            }));
            r(sh + 8)
        } else {
            r(sh + 3)
        };

        let (mf, nf, lf, mpf, df, vf, xf) = (
            f(sh),
            f(sh + 1),
            f(sh + 2),
            f(sh + 3),
            f(sh + 4),
            f(sh + 5),
            f(sh + 6),
        );
        let mk_max = |jr: Reg32| {
            let mut b = Vec::new();
            if let Some(mp) = emit_dot(&mut b, sh, r(sh + 4), c.seq_len, jr, mi, r(sh + 6), c.mask)
            {
                b.push(selp(xf, F32Operand::Reg { reg: mf }, xf, mp));
            }
            b.push(st(KernelInst::MaxF32 {
                dst_f: mf,
                lhs_f: mf,
                rhs_f: xf,
            }));
            b
        };
        let mk_acc = |jr: Reg32| {
            let mut b = Vec::new();
            let mp = emit_dot(&mut b, sh, r(sh + 4), c.seq_len, jr, mi, r(sh + 6), c.mask);
            let row = r(sh + 14);
            if c.neg == Neg::SwapAdjacentV {
                b.push(st(KernelInst::XorB32 {
                    dst_r: row,
                    lhs_r: row,
                    rhs_u32: imm(1),
                }));
            }
            b.extend([
                mw(rd(sh + 15), row, 256),
                a64(rd(sh + 16), rd(sh + 2), rd(sh + 15)),
                a64(rd(sh + 17), rd(sh + 16), rd(sh + 7)),
                ld16(vf, h(2), rd(sh + 17)),
            ]);
            if let Some(pr) = mp {
                b.push(selp(xf, F32Operand::Reg { reg: mf }, xf, pr));
            }
            b.extend([
                st(KernelInst::SubRnF32 {
                    dst_f: xf,
                    lhs_f: xf,
                    rhs_f: mf,
                }),
                mulf_c(xf, xf, Constant::InvLog { n: 2 }, INV_LOG2),
                st(KernelInst::Ex2ApproxF32 {
                    dst_f: xf,
                    src_f: xf,
                    ftz: true,
                }),
            ]);
            if let Some(pr) = mp {
                b.push(selp(xf, F32Operand::Bits { bits: 0 }, xf, pr));
            }
            b.push(fma(nf, xf, vf, nf));
            b.push(st(KernelInst::AddRnF32 {
                dst_f: lf,
                lhs_f: lf,
                rhs_f32: F32Operand::Reg { reg: xf },
            }));
            b
        };

        let (tj, tend, j1, j2) = (r(sh + 9), r(sh + 10), r(sh + 11), r(sh + 12));
        if let Some(bc) = c.bc {
            body.extend([
                mf_b(mf, NEG_16),
                mf_b(nf, 0),
                mf_b(lf, 0),
                mv(tj, imm(0)),
                lp(
                    tj,
                    r(sh + 7),
                    bc,
                    p(2),
                    vec![
                        st(KernelInst::AddU32 {
                            dst_r: tend,
                            lhs_r: tj,
                            rhs_u32: imm(bc),
                        }),
                        st(KernelInst::MovF32 {
                            dst_f: mpf,
                            src_f32: F32Operand::Reg { reg: mf },
                        }),
                        mv(j1, reg(tj)),
                        lp(j1, tend, 1, p(0), mk_max(j1)),
                        st(KernelInst::SubRnF32 {
                            dst_f: df,
                            lhs_f: mpf,
                            rhs_f: mf,
                        }),
                        mulf_c(df, df, Constant::InvLog { n: 2 }, INV_LOG2),
                        st(KernelInst::Ex2ApproxF32 {
                            dst_f: df,
                            src_f: df,
                            ftz: true,
                        }),
                        mulf_r(nf, nf, df),
                        mulf_r(lf, lf, df),
                        mv(j2, reg(tj)),
                        lp(j2, tend, 1, p(1), mk_acc(j2)),
                    ],
                ),
            ]);
        } else {
            body.extend([
                mv(j1, imm(0)),
                mf_b(mf, NEG_16),
                lp(j1, r(sh + 7), 1, p(0), mk_max(j1)),
                mv(j2, imm(0)),
                mf_b(nf, 0),
                mf_b(lf, 0),
                lp(j2, r(sh + 7), 1, p(1), mk_acc(j2)),
            ]);
        }
        body.push(st(KernelInst::RcpApproxFtzF32 {
            dst_f: lf,
            src_f: lf,
        }));
        body.push(mulf_r(nf, nf, lf));
        body.push(if c.out_dtype == Storage::F32 {
            st(KernelInst::StGlobalF32 {
                addr_rd: rd(sh + 8),
                val_f: nf,
            })
        } else {
            st(KernelInst::StGlobalF32AsBf16 {
                addr_rd: rd(sh + 8),
                tmp_h: h(3),
                val_f: nf,
            })
        });
        let prog = KernelProgram {
            reg_p_count: 8,
            reg_h_count: 4,
            reg_r_count: sh + 22,
            reg_rd_count: sh + 20,
            reg_f_count: sh + 12,
            body,
        };
        let lowered = lower_ptx(&launch, &prog).expect("lower_ptx failed");
        verify_online_reduce(spec, &prog, &launch, &lowered.lines)
    }

    fn base_flat(target: TargetArch, kv_heads: u32, seq_len: u32, bc: Option<u32>) -> FlatCfg {
        FlatCfg {
            target,
            heads: 4,
            kv_heads,
            seq_len,
            mask: MaskKind::Causal,
            out_dtype: Storage::Bf16,
            buf_ids: [0, 1, 2, 3],
            reg_shift: 0,
            bc,
            neg: Neg::None,
        }
    }

    #[test]
    fn two_pass_reference_shapes_all_targets() {
        for (s, kv) in [(128u32, 1u32), (128, 2), (384, 1), (384, 2)] {
            let spec = build_flat_spec(
                4,
                kv,
                s,
                MaskKind::Causal,
                Storage::Bf16,
                tol_005(),
                [0, 1, 2, 3],
            );
            for arch in [
                TargetArch::Sm90,
                TargetArch::Sm90a,
                TargetArch::Sm120,
                TargetArch::Sm120a,
            ] {
                assert!(run_flat(&spec, base_flat(arch, kv, s, None)));
            }
        }
    }

    #[test]
    fn single_pass_flat1d_targets_and_permuted_ids() {
        let spec = build_flat_spec(
            4,
            2,
            128,
            MaskKind::Causal,
            Storage::Bf16,
            tol_005(),
            [0, 1, 2, 3],
        );
        for arch in [
            TargetArch::Sm90,
            TargetArch::Sm90a,
            TargetArch::Sm120,
            TargetArch::Sm120a,
        ] {
            assert!(run_flat(&spec, base_flat(arch, 2, 128, Some(32))));
        }
        let bufs = [3, 2, 1, 0];
        let win = MaskKind::SlidingWindow { window: 32 };
        let spec_p = build_flat_spec(4, 2, 128, win, Storage::F32, tol_005(), bufs);
        let mut cfg = base_flat(TargetArch::Sm120a, 2, 128, Some(32));
        cfg.mask = win;
        cfg.out_dtype = Storage::F32;
        cfg.buf_ids = bufs;
        cfg.reg_shift = 5;
        assert!(run_flat(&spec_p, cfg));
    }

    #[test]
    fn flat1d_negative_twins_and_tight_tolerance() {
        let spec = build_flat_spec(
            4,
            2,
            128,
            MaskKind::Causal,
            Storage::Bf16,
            tol_005(),
            [0, 1, 2, 3],
        );
        let tight = build_flat_spec(
            4,
            2,
            128,
            MaskKind::Causal,
            Storage::Bf16,
            CoreDy { m: 1, e: -14 },
            [0, 1, 2, 3],
        );
        for bc in [None, Some(32u32)] {
            for neg in [
                Neg::WrongGroup,
                Neg::SwapAdjacentV,
                Neg::OmitDiagonalMask,
                Neg::OmitHalfDot,
                Neg::SkipLastTile,
            ] {
                let mut cfg = base_flat(TargetArch::Sm120, 2, 128, bc);
                cfg.neg = neg;
                assert!(!run_flat(&spec, cfg));
            }
            let mut full = base_flat(TargetArch::Sm120, 2, 128, bc);
            full.mask = MaskKind::Full;
            assert!(!run_flat(&spec, full));
            assert!(!run_flat(&tight, base_flat(TargetArch::Sm120, 2, 128, bc)));
        }
    }
}
