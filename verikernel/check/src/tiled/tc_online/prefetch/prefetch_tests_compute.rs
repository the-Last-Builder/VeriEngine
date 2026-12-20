//! Target-specific test fragments, shared-memory swizzles and output instructions.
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

    fn swizzle(
        body: &mut Vec<KernelStmt>,
        [dst, linear, bits]: [Reg32; 3],
        base: Reg32,
        row: Reg32,
        col: Reg32,
    ) {
        body.extend([
            mad(linear, row, 128, col),
            shr(bits, linear, 7),
            and(bits, bits, 7),
            shl(bits, bits, 4),
            inst(XorB32 {
                dst_r: linear,
                lhs_r: linear,
                rhs_u32: reg(bits),
            }),
            add(dst, base, reg(linear)),
        ]);
    }

    fn wgmma(body: &mut Vec<KernelStmt>, cfg: PrefetchLayout, a: Reg32, b: Reg32) {
        let tmp = r(23);
        for (base, dst) in [(a, rd(2)), (b, rd(3))] {
            body.extend([
                shr(tmp, base, 4),
                and(tmp, tmp, 0x3fff),
                inst(CvtU64U32 {
                    dst_rd: dst,
                    src_r: tmp,
                }),
                inst(OrB64Imm {
                    dst_rd: dst,
                    src_rd: dst,
                    imm64: (1 << 16) | (64 << 32) | (1 << 62),
                }),
            ]);
        }
        body.push(inst(WgmmaFence));
        for k in 0..4 {
            let (desc_a, desc_b) = if k == 0 {
                (rd(2), rd(3))
            } else {
                for (dst_rd, lhs_rd) in [(rd(4), rd(2)), (rd(5), rd(3))] {
                    body.push(inst(AddU64Imm {
                        dst_rd,
                        lhs_rd,
                        imm64: 2 * k,
                    }));
                }
                (rd(4), rd(5))
            };
            body.push(inst(WgmmaMmaAsyncSsBf16 {
                d_regs: (0..cfg.accumulator_count())
                    .map(f)
                    .collect::<Vec<_>>()
                    .into(),
                desc_a,
                desc_b,
                n_dim: cfg.tile_n,
                scale_d: true,
                trans_a: false,
                trans_b: false,
            }));
        }
        body.push(inst(WgmmaCommitGroup));
        body.push(inst(WgmmaWaitGroup { max_pending: 0 }));
    }

    fn tma_stores(body: &mut Vec<KernelStmt>, cfg: PrefetchLayout, region_id: u32) {
        let barrier = MbarTarget::StaticRegion { region_id };
        let [base, row, lane_col, v0, v1, v2, v3, block, col, addr, linear, bits] =
            [1, 2, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17].map(r);
        body.extend([
            descriptor(rd(0), 2),
            add(base, r(5), imm(cfg.epi_off)),
            read(v0, SpecialReg::LaneId),
            and(v1, r(0), 127),
            shr(v1, v1, 5),
            and(v2, v0, 15),
            shr(v3, v0, 4),
            mad(row, v1, 16, v2),
            shl(lane_col, v3, 4),
        ]);
        let vals_r4 = [v0, v1, v2, v3];
        let mut stores = Vec::new();
        for blk in 0..cfg.n_blks {
            let block_base = if blk == 0 {
                base
            } else {
                body.push(add(block, base, imm(blk * cfg.epi_blk_bytes)));
                block
            };
            for chunk in 0..4 {
                for (i, dst_r) in vals_r4.into_iter().enumerate() {
                    let lo = (4 * blk + chunk) * 8 + 2 * i as u32;
                    body.push(inst(CvtRnBf16x2F32 {
                        dst_r,
                        hi_f: f(lo + 1),
                        lo_f: f(lo),
                    }));
                }
                let offset = if chunk == 0 {
                    lane_col
                } else {
                    body.push(add(col, lane_col, imm(chunk * 32)));
                    col
                };
                swizzle(body, [addr, linear, bits], block_base, row, offset);
                body.push(inst(StMatrixX4B16 {
                    addr_r: addr,
                    vals_r4,
                    trans: false,
                }));
            }

            let (n, src_smem) = if blk == 0 {
                (r(4), base)
            } else {
                stores.push(add(v0, r(4), imm(blk * 64)));
                stores.push(add(v1, base, imm(blk * cfg.epi_blk_bytes)));
                (v0, v1)
            };
            stores.push(inst(TmaStoreS2G {
                map_id: 2,
                desc_rd: rd(0),
                coords: vec![n, r(3)].into(),
                src_smem,
            }));
        }
        stores.push(inst(BulkCommitGroup));
        stores.push(inst(BulkWaitGroup {
            max_pending: 0,
            read_only: false,
        }));
        body.extend([
            inst(FenceProxyAsyncSharedCta),
            inst(MbarrierArrive { target: barrier }),
            inst(MbarrierWaitParity {
                target: barrier,
                parity: ParityOperand::Imm { val: 0 },
                pred: pred(1),
            }),
            compare(pred(1), CmpOp::Eq, r(0), imm(0)),
            branch(pred(1), stores),
        ]);
    }

    fn mma(body: &mut Vec<KernelStmt>, a: Reg32, b: Reg32) {
        let [lane_row, lane_col, bits, col, row, addr, linear] =
            [13, 14, 22, 26, 27, 28, 29].map(r);
        let fragment = |panel| [0, 1, 2, 3].map(|i| r(30 + 4 * panel + i));
        for k in 0..4 {
            let offset = if k == 0 {
                lane_col
            } else {
                body.push(add(col, lane_col, imm(32 * k)));
                col
            };
            for panel in 0..4 {
                let row_offset = if panel % 2 == 0 {
                    lane_row
                } else {
                    body.push(add(row, lane_row, imm(16)));
                    row
                };
                let base = if panel < 2 { a } else { b };
                swizzle(body, [addr, linear, bits], base, row_offset, offset);
                body.push(inst(LdMatrixX4B16 {
                    dst_r4: fragment(panel),
                    addr_r: addr,
                    trans: false,
                }));
            }
            for mp in 0..2 {
                for np in 0..4 {
                    let d_f4 = [0, 1, 2, 3].map(|i| f(4 * (4 * mp + np) + i));
                    let pair = fragment(2 + np / 2);
                    let j = (np % 2) as usize;
                    body.push(inst(MmaSyncBf16M16N8K16 {
                        d_f4,
                        a_r4: fragment(mp),
                        b_r2: [pair[j], pair[j + 2]],
                        c_f4: d_f4,
                    }));
                }
            }
        }
    }

    fn scalar_stores(body: &mut Vec<KernelStmt>, size: u32) {
        let [lane, quad, pair, row_base, col_base, rr, cc, flat, m, n] =
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 9].map(r);
        body.extend([
            shr(quad, lane, 2),
            and(pair, lane, 3),
            shl(pair, pair, 1),
            add(row_base, m, reg(quad)),
            add(col_base, n, reg(pair)),
        ]);
        for k in 0..32 {
            let row_offset = 16 * (k / 16) + 8 * ((k % 4) / 2);
            let col_offset = 8 * ((k / 4) % 4) + k % 2;
            let row = if row_offset == 0 {
                row_base
            } else {
                body.push(add(rr, row_base, imm(row_offset)));
                rr
            };
            let col = if col_offset == 0 {
                col_base
            } else {
                body.push(add(cc, col_base, imm(col_offset)));
                cc
            };
            body.extend([
                mad(flat, row, size, col),
                inst(MulWideU32 {
                    dst_rd: rd(1),
                    lhs_r: flat,
                    rhs_u32: imm(2),
                }),
                inst(AddU64 {
                    dst_rd: rd(2),
                    lhs_rd: rd(0),
                    rhs_rd: rd(1),
                }),
                inst(StGlobalF32AsBf16 {
                    addr_rd: rd(2),
                    tmp_h: Reg16 { id: 0 },
                    val_f: f(k),
                }),
            ]);
        }
    }

    impl PrefetchLayout {
        pub(in super::super) fn append_test_compute(
            self,
            body: &mut Vec<KernelStmt>,
            a: Reg32,
            b: Reg32,
        ) {
            if self.epi_bar_region.is_some() {
                wgmma(body, self, a, b);
            } else {
                mma(body, a, b);
            }
        }

        pub(in super::super) fn append_test_stores(self, body: &mut Vec<KernelStmt>) {
            if let Some(region_id) = self.epi_bar_region {
                tma_stores(body, self, region_id);
            } else {
                scalar_stores(body, self.n_val);
            }
        }
    }
}
