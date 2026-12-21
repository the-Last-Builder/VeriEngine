//! Structured initialization, prologue and steady-state ring for both test targets.
#[cfg(test)]
mod tests {
    use super::super::prefetch_layout::*;
    use verikernel_model::ir::KernelInst::*;
    use verikernel_model::ir::*;
    use verikernel_model::launch::CmpOp;

    fn r(id: u32) -> Reg32 {
        Reg32 { id }
    }

    fn rd(id: u32) -> Reg64 {
        Reg64 { id }
    }

    fn f(id: u32) -> RegF32 {
        RegF32 { id }
    }

    fn pred(id: u32) -> Pred {
        Pred { id }
    }

    fn imm(val: u32) -> U32Operand {
        U32Operand::Imm { val }
    }

    fn reg(reg: Reg32) -> U32Operand {
        U32Operand::Reg { reg }
    }

    fn inst(inst: KernelInst) -> KernelStmt {
        KernelStmt::Inst { site_id: 0, inst }
    }

    fn branch(cond: Pred, then_body: Vec<KernelStmt>) -> KernelStmt {
        KernelStmt::If {
            site_id: 0,
            cond,
            then_body,
            else_body: vec![],
        }
    }

    fn read(dst_r: Reg32, reg: SpecialReg) -> KernelStmt {
        inst(ReadSpecial { dst_r, reg })
    }

    fn add(dst_r: Reg32, lhs_r: Reg32, rhs_u32: U32Operand) -> KernelStmt {
        inst(AddU32 {
            dst_r,
            lhs_r,
            rhs_u32,
        })
    }

    fn mad(dst_r: Reg32, a_r: Reg32, scale: u32, c_r: Reg32) -> KernelStmt {
        inst(MadLoU32 {
            dst_r,
            a_r,
            b_u32: imm(scale),
            c_r,
        })
    }

    fn shl(dst_r: Reg32, src_r: Reg32, shift: u32) -> KernelStmt {
        inst(ShlB32 {
            dst_r,
            src_r,
            shift,
        })
    }

    fn shr(dst_r: Reg32, src_r: Reg32, shift: u32) -> KernelStmt {
        inst(ShrU32 {
            dst_r,
            src_r,
            shift,
        })
    }

    fn and(dst_r: Reg32, src_r: Reg32, mask: u32) -> KernelStmt {
        inst(AndB32 { dst_r, src_r, mask })
    }

    fn compare(dst_p: Pred, op: CmpOp, lhs_r: Reg32, rhs_u32: U32Operand) -> KernelStmt {
        inst(SetpU32 {
            dst_p,
            op,
            lhs_r,
            rhs_u32,
        })
    }

    fn descriptor(dst_rd: Reg64, map: u32) -> KernelStmt {
        inst(LoadParamTensorMap {
            dst_rd,
            param_id: 3 + map,
        })
    }

    fn mov(dst_r: Reg32, val: u32) -> KernelStmt {
        inst(MovU32 {
            dst_r,
            src_u32: imm(val),
        })
    }

    fn bar(addr: Reg32) -> MbarTarget {
        MbarTarget::AddrReg { addr }
    }

    /// Register banks in allocation order. The warp path loads the output pointer first.
    #[derive(Clone, Copy)]
    struct Registers {
        m: Reg32,
        n: Reg32,
        arena: Reg32,
        full: Reg32,
        empty: Reg32,
        desc_a: Reg64,
        desc_b: Reg64,
        scratch: [Reg32; 4],
        iv: Reg32,
        limit: Reg32,
        carry: [Reg32; 5],
        loop_tmp: [Reg32; 4],
        guard: Pred,
        test: Pred,
    }

    impl Registers {
        fn new(cfg: PrefetchLayout) -> Self {
            let (m, arena, first_desc, sc, iv, guard) = if cfg.epi_bar_region.is_some() {
                (3, 5, 0, 8, 12, 2)
            } else {
                (8, 12, 1, 3, 15, 1)
            };
            Self {
                m: r(m),
                n: r(m + 1),
                arena: r(arena),
                full: r(if cfg.epi_bar_region.is_some() { 6 } else { 10 }),
                empty: r(if cfg.epi_bar_region.is_some() { 7 } else { 11 }),
                desc_a: rd(first_desc),
                desc_b: rd(first_desc + 1),
                scratch: [sc, sc + 1, sc + 2, sc + 3].map(r),
                iv: r(iv),
                limit: r(iv + 1),
                carry: [2, 3, 4, 5, 6].map(|off| r(iv + off)),
                loop_tmp: [7, 8, 9, 10].map(|off| r(iv + off)),
                guard: pred(guard),
                test: pred(guard + 1),
            }
        }

        fn slot_bars(self, full: Reg32, empty: Reg32, slot: Reg32) -> [KernelStmt; 3] {
            [
                shl(full, slot, 3),
                add(empty, self.empty, reg(full)),
                add(full, self.full, reg(full)),
            ]
        }

        fn issue(
            self,
            cfg: PrefetchLayout,
            k: Reg32,
            a: Reg32,
            b: Reg32,
            full: Reg32,
        ) -> [KernelStmt; 3] {
            let mbar = bar(full);
            [
                inst(TmaLoadG2S {
                    map_id: 0,
                    desc_rd: self.desc_a,
                    dst_smem: a,
                    coords: vec![k, self.m].into(),
                    mbar,
                }),
                inst(TmaLoadG2S {
                    map_id: 1,
                    desc_rd: self.desc_b,
                    dst_smem: b,
                    coords: vec![k, self.n].into(),
                    mbar,
                }),
                inst(MbarrierArriveExpectTx {
                    target: mbar,
                    tx_bytes: cfg.tx_bytes,
                }),
            ]
        }

        fn advance(self, cfg: PrefetchLayout, slot: Reg32, parity: Reg32) -> [KernelStmt; 5] {
            let [next, flip, ..] = self.loop_tmp;
            [
                add(next, slot, imm(1)),
                compare(self.test, CmpOp::Eq, next, imm(cfg.stages)),
                inst(XorB32 {
                    dst_r: flip,
                    lhs_r: parity,
                    rhs_u32: imm(1),
                }),
                inst(SelpU32 {
                    dst_r: parity,
                    a_u32: reg(flip),
                    b_u32: reg(parity),
                    pred: self.test,
                }),
                inst(SelpU32 {
                    dst_r: slot,
                    a_u32: imm(0),
                    b_u32: reg(next),
                    pred: self.test,
                }),
            ]
        }
    }

    fn initialize(cfg: PrefetchLayout, regs: Registers) -> Vec<KernelStmt> {
        let mut body = Vec::new();
        let descriptors = || [descriptor(regs.desc_a, 0), descriptor(regs.desc_b, 1)];
        if cfg.epi_bar_region.is_none() {
            body.push(inst(LoadParamU64 {
                dst_rd: rd(0),
                param_id: 2,
            }));
            body.extend(descriptors());
        }
        let thread = if cfg.epi_bar_region.is_some() {
            SpecialReg::TidX
        } else {
            SpecialReg::LaneId
        };
        body.extend([
            read(r(0), thread),
            read(r(1), SpecialReg::CtaIdX),
            read(r(2), SpecialReg::CtaIdY),
            inst(MulLoU32 {
                dst_r: regs.m,
                lhs_r: r(2),
                rhs_u32: imm(cfg.tile_m),
            }),
            inst(MulLoU32 {
                dst_r: regs.n,
                lhs_r: r(1),
                rhs_u32: imm(cfg.tile_n),
            }),
        ]);
        let arena = inst(SmemBase {
            dst_r: regs.arena,
            region_id: cfg.arena_region,
        });
        let full = inst(SmemBase {
            dst_r: regs.full,
            region_id: cfg.full_region,
        });
        let empty = inst(SmemBase {
            dst_r: regs.empty,
            region_id: cfg.empty_region,
        });
        body.extend(if cfg.epi_bar_region.is_some() {
            [arena, full, empty]
        } else {
            [full, empty, arena]
        });
        body.push(compare(pred(0), CmpOp::Eq, r(0), imm(0)));
        let mut init = Vec::new();
        if let Some(region_id) = cfg.epi_bar_region {
            init.push(inst(MbarrierInit {
                target: MbarTarget::StaticRegion { region_id },
                expected_arrivals: cfg.num_threads,
            }));
        }
        for slot in 0..cfg.stages {
            for (base, expected_arrivals) in [(regs.full, 1), (regs.empty, cfg.num_threads)] {
                let addr = if slot == 0 {
                    base
                } else {
                    init.push(add(r(1), base, imm(slot * 8)));
                    r(1)
                };
                init.push(inst(MbarrierInit {
                    target: bar(addr),
                    expected_arrivals,
                }));
            }
        }
        init.push(inst(FenceMbarrierInitReleaseCluster));
        body.push(branch(pred(0), init));
        body.push(inst(BarSync));
        if cfg.epi_bar_region.is_some() {
            body.extend(descriptors());
        }
        let mut prologue = Vec::new();
        let [full, empty, a, b] = regs.scratch;
        for slot in 0..cfg.stages - 1 {
            prologue.push(mov(r(1), slot));
            prologue.extend(regs.slot_bars(full, empty, r(1)));
            prologue.extend([
                mov(r(2), slot * cfg.tile_k),
                add(a, regs.arena, imm(slot * cfg.slot_stride)),
                add(b, a, imm(cfg.b_off)),
            ]);
            prologue.extend(regs.issue(cfg, r(2), a, b, full));
        }
        body.push(branch(pred(0), prologue));
        if cfg.epi_bar_region.is_none() {
            body.extend([
                and(r(13), r(0), 15),
                shr(r(1), r(0), 4),
                shl(r(14), r(1), 4),
            ]);
        }
        body
    }

    fn steady_state(cfg: PrefetchLayout, regs: Registers) -> KernelStmt {
        let [cs, cp, ps, pp, kp] = regs.carry;
        let [full, empty, a, b] = regs.loop_tmp;
        let addresses = |slot| {
            [
                mad(a, slot, cfg.slot_stride, regs.arena),
                add(b, a, imm(cfg.b_off)),
            ]
        };
        let mut producer = Vec::from(regs.slot_bars(full, empty, ps));
        producer.push(inst(MbarrierWaitParity {
            target: bar(empty),
            parity: ParityOperand::Reg { reg: pp },
            pred: regs.test,
        }));
        producer.extend(addresses(ps));
        producer.extend(regs.issue(cfg, kp, a, b, full));
        let mut body = vec![
            compare(regs.test, CmpOp::Lt, kp, reg(regs.limit)),
            branch(pred(0), vec![branch(regs.test, producer)]),
        ];
        body.extend(regs.slot_bars(full, empty, cs));
        body.push(inst(MbarrierWaitParity {
            target: bar(full),
            parity: ParityOperand::Reg { reg: cp },
            pred: regs.test,
        }));
        body.extend(addresses(cs));
        cfg.append_test_compute(&mut body, a, b);
        body.push(inst(MbarrierArrive { target: bar(empty) }));
        body.extend(regs.advance(cfg, cs, cp));
        body.extend(regs.advance(cfg, ps, pp));
        body.push(add(kp, kp, imm(cfg.tile_k)));
        KernelStmt::WhileLtU32 {
            site_id: 0,
            iv: regs.iv,
            limit: regs.limit,
            step: cfg.tile_k,
            cond_pred: regs.guard,
            loop_state_u32: regs.carry.to_vec(),
            loop_state_f32: (0..cfg.accumulator_count()).map(f).collect(),
            body,
        }
    }

    // The structured builder assigns source sites in preorder before lowering.
    fn number_sites(stmts: &mut [KernelStmt], next: &mut u32) {
        for stmt in stmts {
            let id = *next;
            *next += 1;
            match stmt {
                KernelStmt::Inst { site_id, .. } => *site_id = id,
                KernelStmt::If {
                    site_id,
                    then_body,
                    else_body,
                    ..
                } => {
                    *site_id = id;
                    number_sites(then_body, next);
                    number_sites(else_body, next);
                }
                KernelStmt::WhileLtU32 { site_id, body, .. } => {
                    *site_id = id;
                    number_sites(body, next);
                }
            }
        }
    }

    impl PrefetchLayout {
        pub(in super::super) fn accumulator_count(self) -> u32 {
            self.tile_m * self.tile_n / self.num_threads
        }

        pub(in super::super) fn test_program(self) -> KernelProgram {
            let cfg = self;
            let regs = Registers::new(cfg);
            let mut body = initialize(cfg, regs);
            let [cs, cp, ps, pp, kp] = regs.carry;
            let depth = cfg.stages - 1;
            body.extend([
                mov(regs.iv, 0),
                mov(regs.limit, cfg.k_val),
                mov(cs, 0),
                mov(cp, 0),
                mov(ps, depth),
                mov(pp, 1),
                mov(kp, depth * cfg.tile_k),
            ]);
            body.extend((0..cfg.accumulator_count()).map(|id| {
                inst(MovF32 {
                    dst_f: f(id),
                    src_f32: F32Operand::Bits { bits: 0 },
                })
            }));
            body.push(steady_state(cfg, regs));
            cfg.append_test_stores(&mut body);
            number_sites(&mut body, &mut 0);
            KernelProgram {
                reg_p_count: regs.test.id + 1,
                reg_h_count: u32::from(cfg.epi_bar_region.is_none()),
                reg_r_count: if cfg.epi_bar_region.is_some() { 24 } else { 46 },
                reg_rd_count: if cfg.epi_bar_region.is_some() { 6 } else { 3 },
                reg_f_count: cfg.accumulator_count(),
                body,
            }
        }
    }
}
