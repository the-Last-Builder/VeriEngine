//! Crate-internal unit tests for `verify_warpgroup_pipeline_with_stats` work
//! counters (`WgExtractStats`) and strict `guided_only` mode across all 5
//! dual-warpgroup presets and 4 hint regimes (`valid`, `none`, `N4`, `foreign`).
#[cfg(test)]
mod tests {
    use super::super::{verify_warpgroup_pipeline_with_stats, WgExtractStats};
    use crate::advice;
    use std::sync::Arc;
    use verikernel_format::emit::lower_and_encode_ptx;
    use verikernel_format::hint::{
        HintScope, Hints, Projection, ReadsFrom, ScopedRepresents, TargetSlice, Track, TrackBinding,
    };
    use verikernel_model::ir::*;
    use verikernel_model::launch::{
        CmpOp, CoreLaunch, CoreParamDecl, CoreParamKind, CoreSharedDecl, CoreTensorMapDecl,
        DimExpr, SharedElemKind, SwizzleKind, TargetArch,
    };
    use verimath_model::opspec::{
        Access, BinaryOp, BufferDecl, Domain, Effects, Expr, Extent, Math, Mode, Numerics, OpSpec,
        OutputDef, Storage, TolerancePolicy, ToleranceScale, ValueId,
    };
    use verimath_model::{CoreDy, CoreValueRange};

    #[derive(Clone, Copy)]
    struct Preset {
        label: &'static str,
        cons_wgs: u32,
        stages: u32,
        base_regs: u32,
        prod_regs: u32,
        cons_regs: u32,
        m_val: u64,
        n_val: u64,
        k_val: u64,
        abs_tol_m: i128,
        out_dtype: Storage,
        tma_epi: bool,
        exp_valid_scans: u64,
        exp_none_scans: u64,
        exp_n4_scans: u64,
    }

    fn align_up(x: u32, a: u32) -> u32 {
        (x + a - 1) & !(a - 1)
    }
    fn vid(node: u32) -> ValueId {
        ValueId { node, output: 0 }
    }
    fn inst(site_id: u32, inst: KernelInst) -> KernelStmt {
        KernelStmt::Inst { site_id, inst }
    }
    fn imm(val: u32) -> U32Operand {
        U32Operand::Imm { val }
    }
    fn reg(reg: Reg32) -> U32Operand {
        U32Operand::Reg { reg }
    }

    struct Builder {
        s: u32,
        r: u32,
        rd: u32,
        f: u32,
        h: u32,
        p: u32,
    }

    impl Builder {
        fn new() -> Self {
            Self {
                s: 0,
                r: 0,
                rd: 0,
                f: 0,
                h: 0,
                p: 0,
            }
        }
        fn site(&mut self) -> u32 {
            let x = self.s;
            self.s += 1;
            x
        }
        fn r(&mut self) -> Reg32 {
            let id = self.r;
            self.r += 1;
            Reg32 { id }
        }
        fn rd(&mut self) -> Reg64 {
            let id = self.rd;
            self.rd += 1;
            Reg64 { id }
        }
        fn f(&mut self) -> RegF32 {
            let id = self.f;
            self.f += 1;
            RegF32 { id }
        }
        fn h(&mut self) -> Reg16 {
            let id = self.h;
            self.h += 1;
            Reg16 { id }
        }
        fn p(&mut self) -> Pred {
            let id = self.p;
            self.p += 1;
            Pred { id }
        }
    }

    fn build_spec(pr: Preset) -> (OpSpec, ValueId) {
        let range = Some(CoreValueRange {
            lo: CoreDy { m: -1, e: 0 },
            hi: CoreDy { m: 1, e: 0 },
        });
        let buffers = vec![
            BufferDecl {
                dtype: Storage::Bf16,
                shape: vec![
                    Extent::Const { val: pr.m_val },
                    Extent::Const { val: pr.k_val },
                ],
                value_range: range,
                elem_invariant: None,
            },
            BufferDecl {
                dtype: Storage::Bf16,
                shape: vec![
                    Extent::Const { val: pr.n_val },
                    Extent::Const { val: pr.k_val },
                ],
                value_range: range,
                elem_invariant: None,
            },
            BufferDecl {
                dtype: pr.out_dtype,
                shape: vec![
                    Extent::Const { val: pr.m_val },
                    Extent::Const { val: pr.n_val },
                ],
                value_range: None,
                elem_invariant: None,
            },
        ];
        let nodes = vec![
            Expr::RealLit {
                real_val: CoreDy { m: 0, e: 0 },
            },
            Expr::IntLit { int_val: 0 },
            Expr::IntLit {
                int_val: pr.k_val as i64,
            },
            Expr::Local { depth: 1 },
            Expr::Coord { axis: 0 },
            Expr::Local { depth: 0 },
            Expr::Binary {
                binary_op: BinaryOp::Mul,
                lhs: vid(4),
                rhs: vid(2),
            },
            Expr::Binary {
                binary_op: BinaryOp::Add,
                lhs: vid(6),
                rhs: vid(5),
            },
            Expr::Read {
                buf: 0,
                index: vid(7),
            },
            Expr::Coord { axis: 1 },
            Expr::Binary {
                binary_op: BinaryOp::Mul,
                lhs: vid(9),
                rhs: vid(2),
            },
            Expr::Binary {
                binary_op: BinaryOp::Add,
                lhs: vid(10),
                rhs: vid(5),
            },
            Expr::Read {
                buf: 1,
                index: vid(11),
            },
            Expr::Binary {
                binary_op: BinaryOp::Mul,
                lhs: vid(8),
                rhs: vid(12),
            },
            Expr::Binary {
                binary_op: BinaryOp::Add,
                lhs: vid(3),
                rhs: vid(13),
            },
            Expr::Fold {
                init: vid(0),
                lo: vid(1),
                hi: vid(2),
                step: vid(14),
            },
        ];
        let root = vid(15);
        let spec = OpSpec {
            domain: Domain {
                dims: Vec::new(),
                scalars: Vec::new(),
                buffers,
                constraints: Vec::new(),
            },
            math: Math {
                nodes,
                outputs: vec![OutputDef {
                    target: 2,
                    body: root,
                }],
            },
            effects: Effects {
                access: vec![Access::In, Access::In, Access::Out],
                null_slot_protected: vec![false, false, false],
            },
            numerics: Numerics {
                mode: Mode::ExactAlgebraic,
                min_acc_dtype: Storage::F32,
                require_finite: true,
                default_tolerance: Some(TolerancePolicy::Bounded {
                    abs_tol: CoreDy {
                        m: pr.abs_tol_m,
                        e: 0,
                    },
                    rel_tol: CoreDy { m: 0, e: 0 },
                    scale: ToleranceScale::Exact,
                }),
                output_tolerance: vec![None, None, None],
            },
        };
        (spec, root)
    }

    fn emit_gmma_desc(b: &mut Builder, out: &mut Vec<KernelStmt>, dst: Reg64, smem: Reg32) {
        let tmp = b.r();
        let upper = (1u64 << 16) | (32u64 << 32) | (2u64 << 62);
        out.push(inst(
            b.site(),
            KernelInst::ShrU32 {
                dst_r: tmp,
                src_r: smem,
                shift: 4,
            },
        ));
        out.push(inst(
            b.site(),
            KernelInst::AndB32 {
                dst_r: tmp,
                src_r: tmp,
                mask: 0x3fff,
            },
        ));
        out.push(inst(
            b.site(),
            KernelInst::CvtU64U32 {
                dst_rd: dst,
                src_r: tmp,
            },
        ));
        out.push(inst(
            b.site(),
            KernelInst::OrB64Imm {
                dst_rd: dst,
                src_rd: dst,
                imm64: upper,
            },
        ));
    }

    fn emit_advance(
        b: &mut Builder,
        out: &mut Vec<KernelStmt>,
        slot: Reg32,
        par: Reg32,
        stgs: u32,
    ) {
        let (next_r, flip_r, wrap_p) = (b.r(), b.r(), b.p());
        out.push(inst(
            b.site(),
            KernelInst::AddU32 {
                dst_r: next_r,
                lhs_r: slot,
                rhs_u32: imm(1),
            },
        ));
        out.push(inst(
            b.site(),
            KernelInst::SetpU32 {
                dst_p: wrap_p,
                op: CmpOp::Eq,
                lhs_r: next_r,
                rhs_u32: imm(stgs),
            },
        ));
        out.push(inst(
            b.site(),
            KernelInst::XorB32 {
                dst_r: flip_r,
                lhs_r: par,
                rhs_u32: imm(1),
            },
        ));
        out.push(inst(
            b.site(),
            KernelInst::SelpU32 {
                dst_r: par,
                a_u32: reg(flip_r),
                b_u32: reg(par),
                pred: wrap_p,
            },
        ));
        out.push(inst(
            b.site(),
            KernelInst::SelpU32 {
                dst_r: slot,
                a_u32: imm(0),
                b_u32: reg(next_r),
                pred: wrap_p,
            },
        ));
    }

    struct BuiltFixture {
        spec: OpSpec,
        root: ValueId,
        prog: KernelProgram,
        launch: CoreLaunch,
        top_wg_stmt: u32,
        prod_iv: Reg32,
        cons_iv: Reg32,
        acc0: RegF32,
    }

    fn build_fixture(pr: Preset) -> BuiltFixture {
        let (block_x, cons_threads) = (128 * (1 + pr.cons_wgs), 128 * pr.cons_wgs);
        let (tile_m, tile_n, tile_k) = (64 * pr.cons_wgs, 64u32, 32u32);
        let (a_bytes, b_bytes) = (tile_m * tile_k * 2, tile_n * tile_k * 2);
        let b_off = align_up(a_bytes, 512);
        let arena_align = if pr.tma_epi { 1024u32 } else { 512u32 };
        let slot_stride = align_up(b_off + b_bytes, arena_align);
        let pipe_bytes = pr.stages * slot_stride;
        let (epi_off, arena_bytes) = if pr.tma_epi {
            let off = align_up(pipe_bytes, 1024);
            (off, off + tile_m * tile_n * 2)
        } else {
            (0, pipe_bytes)
        };
        let mut params = vec![
            CoreParamDecl {
                param_id: 0,
                name: b"a".to_vec(),
                kind: CoreParamKind::Ptr { buf_id: 0 },
            },
            CoreParamDecl {
                param_id: 1,
                name: b"b".to_vec(),
                kind: CoreParamKind::Ptr { buf_id: 1 },
            },
            CoreParamDecl {
                param_id: 2,
                name: b"c".to_vec(),
                kind: CoreParamKind::Ptr { buf_id: 2 },
            },
            CoreParamDecl {
                param_id: 3,
                name: b"map_a".to_vec(),
                kind: CoreParamKind::TensorMap { map_id: 0 },
            },
            CoreParamDecl {
                param_id: 4,
                name: b"map_b".to_vec(),
                kind: CoreParamKind::TensorMap { map_id: 1 },
            },
        ];
        let mut tensor_maps = vec![
            CoreTensorMapDecl {
                map_id: 0,
                buf_id: 0,
                box_dims: vec![tile_k, tile_m],
                elem_strides: vec![1, 1],
                swizzle: SwizzleKind::Xor64B,
                oob_zero: true,
            },
            CoreTensorMapDecl {
                map_id: 1,
                buf_id: 1,
                box_dims: vec![tile_k, tile_n],
                elem_strides: vec![1, 1],
                swizzle: SwizzleKind::Xor64B,
                oob_zero: true,
            },
        ];
        let mut shared_regions = vec![
            CoreSharedDecl {
                region_id: 0,
                name: b"full_mbar".to_vec(),
                align_bytes: 16,
                elem_bytes: 1,
                count: 8 * pr.stages,
                is_extern: false,
                elem_kind: SharedElemKind::B8,
            },
            CoreSharedDecl {
                region_id: 1,
                name: b"empty_mbar".to_vec(),
                align_bytes: 16,
                elem_bytes: 1,
                count: 8 * pr.stages,
                is_extern: false,
                elem_kind: SharedElemKind::B8,
            },
        ];
        let mut static_smem_bytes = align_up(8 * pr.stages, 16) + 8 * pr.stages;
        let (epi_bar_reg, arena_reg) = if pr.tma_epi {
            params.push(CoreParamDecl {
                param_id: 5,
                name: b"map_c".to_vec(),
                kind: CoreParamKind::TensorMap { map_id: 2 },
            });
            tensor_maps.push(CoreTensorMapDecl {
                map_id: 2,
                buf_id: 2,
                box_dims: vec![tile_n, tile_m],
                elem_strides: vec![1, 1],
                swizzle: SwizzleKind::Xor128B,
                oob_zero: false,
            });
            shared_regions.push(CoreSharedDecl {
                region_id: 2,
                name: b"epi_mbar".to_vec(),
                align_bytes: 16,
                elem_bytes: 1,
                count: 8,
                is_extern: false,
                elem_kind: SharedElemKind::B8,
            });
            static_smem_bytes = align_up(static_smem_bytes, 16) + 8;
            shared_regions.push(CoreSharedDecl {
                region_id: 3,
                name: b"arena".to_vec(),
                align_bytes: arena_align,
                elem_bytes: 1,
                count: arena_bytes,
                is_extern: true,
                elem_kind: SharedElemKind::B8,
            });
            (Some(2u32), 3u32)
        } else {
            shared_regions.push(CoreSharedDecl {
                region_id: 2,
                name: b"arena".to_vec(),
                align_bytes: arena_align,
                elem_bytes: 1,
                count: arena_bytes,
                is_extern: true,
                elem_kind: SharedElemKind::B8,
            });
            (None, 2u32)
        };
        let launch = CoreLaunch {
            entry_name: pr.label.as_bytes().to_vec(),
            target_arch: TargetArch::Sm90a,
            block: [block_x, 1, 1],
            grid: [
                DimExpr::Const {
                    val: pr.n_val / u64::from(tile_n),
                },
                DimExpr::Const {
                    val: pr.m_val / u64::from(tile_m),
                },
                DimExpr::Const { val: 1 },
            ],
            static_smem_bytes,
            dynamic_smem_bytes: arena_bytes,
            max_smem_limit: 227 * 1024,
            maxnreg: Some(pr.base_regs),
            params,
            tensor_maps,
            shared_regions,
        };

        let mut b = Builder::new();
        let mut body = Vec::new();
        let (tid, cta_n, cta_m, m_base, n_base) = (b.r(), b.r(), b.r(), b.r(), b.r());
        body.push(inst(
            b.site(),
            KernelInst::ReadSpecial {
                dst_r: tid,
                reg: SpecialReg::TidX,
            },
        ));
        body.push(inst(
            b.site(),
            KernelInst::ReadSpecial {
                dst_r: cta_n,
                reg: SpecialReg::CtaIdX,
            },
        ));
        body.push(inst(
            b.site(),
            KernelInst::ReadSpecial {
                dst_r: cta_m,
                reg: SpecialReg::CtaIdY,
            },
        ));
        body.push(inst(
            b.site(),
            KernelInst::MulLoU32 {
                dst_r: m_base,
                lhs_r: cta_m,
                rhs_u32: imm(tile_m),
            },
        ));
        body.push(inst(
            b.site(),
            KernelInst::MulLoU32 {
                dst_r: n_base,
                lhs_r: cta_n,
                rhs_u32: imm(tile_n),
            },
        ));
        let is_leader = b.p();
        body.push(inst(
            b.site(),
            KernelInst::SetpU32 {
                dst_p: is_leader,
                op: CmpOp::Eq,
                lhs_r: tid,
                rhs_u32: imm(0),
            },
        ));

        let mut init_body = Vec::new();
        if let Some(eb) = epi_bar_reg {
            init_body.push(inst(
                b.site(),
                KernelInst::MbarrierInit {
                    target: MbarTarget::StaticRegion { region_id: eb },
                    expected_arrivals: cons_threads,
                },
            ));
        }
        let (fb0, eb0, addr_tmp) = (b.r(), b.r(), b.r());
        init_body.push(inst(
            b.site(),
            KernelInst::SmemBase {
                dst_r: fb0,
                region_id: 0,
            },
        ));
        init_body.push(inst(
            b.site(),
            KernelInst::SmemBase {
                dst_r: eb0,
                region_id: 1,
            },
        ));
        for s in 0..pr.stages {
            let off = s * 8;
            if off == 0 {
                init_body.push(inst(
                    b.site(),
                    KernelInst::MbarrierInit {
                        target: MbarTarget::AddrReg { addr: fb0 },
                        expected_arrivals: 1,
                    },
                ));
                init_body.push(inst(
                    b.site(),
                    KernelInst::MbarrierInit {
                        target: MbarTarget::AddrReg { addr: eb0 },
                        expected_arrivals: cons_threads,
                    },
                ));
            } else {
                init_body.push(inst(
                    b.site(),
                    KernelInst::AddU32 {
                        dst_r: addr_tmp,
                        lhs_r: fb0,
                        rhs_u32: imm(off),
                    },
                ));
                init_body.push(inst(
                    b.site(),
                    KernelInst::MbarrierInit {
                        target: MbarTarget::AddrReg { addr: addr_tmp },
                        expected_arrivals: 1,
                    },
                ));
                init_body.push(inst(
                    b.site(),
                    KernelInst::AddU32 {
                        dst_r: addr_tmp,
                        lhs_r: eb0,
                        rhs_u32: imm(off),
                    },
                ));
                init_body.push(inst(
                    b.site(),
                    KernelInst::MbarrierInit {
                        target: MbarTarget::AddrReg { addr: addr_tmp },
                        expected_arrivals: cons_threads,
                    },
                ));
            }
        }
        init_body.push(inst(b.site(), KernelInst::FenceMbarrierInitReleaseCluster));
        body.push(KernelStmt::If {
            site_id: b.site(),
            cond: is_leader,
            then_body: init_body,
            else_body: Vec::new(),
        });
        body.push(inst(b.site(), KernelInst::BarSync));

        let (arena_base, k_lim, wg_r, is_prod) = (b.r(), b.r(), b.r(), b.p());
        body.push(inst(
            b.site(),
            KernelInst::SmemBase {
                dst_r: arena_base,
                region_id: arena_reg,
            },
        ));
        body.push(inst(
            b.site(),
            KernelInst::MovU32 {
                dst_r: k_lim,
                src_u32: imm(pr.k_val as u32),
            },
        ));
        body.push(inst(
            b.site(),
            KernelInst::ShrU32 {
                dst_r: wg_r,
                src_r: tid,
                shift: 7,
            },
        ));
        body.push(inst(
            b.site(),
            KernelInst::SetpU32 {
                dst_p: is_prod,
                op: CmpOp::Eq,
                lhs_r: wg_r,
                rhs_u32: imm(0),
            },
        ));

        let mut prod_body = vec![inst(
            b.site(),
            KernelInst::SetMaxNReg {
                regs: pr.prod_regs,
                is_inc: false,
            },
        )];
        let mut leader_body = Vec::new();
        let (da_map, db_map, pk, pfb, peb, pslot, ppar) =
            (b.rd(), b.rd(), b.r(), b.r(), b.r(), b.r(), b.r());
        leader_body.push(inst(
            b.site(),
            KernelInst::LoadParamTensorMap {
                dst_rd: da_map,
                param_id: 3,
            },
        ));
        leader_body.push(inst(
            b.site(),
            KernelInst::LoadParamTensorMap {
                dst_rd: db_map,
                param_id: 4,
            },
        ));
        leader_body.push(inst(
            b.site(),
            KernelInst::MovU32 {
                dst_r: pk,
                src_u32: imm(0),
            },
        ));
        leader_body.push(inst(
            b.site(),
            KernelInst::SmemBase {
                dst_r: pfb,
                region_id: 0,
            },
        ));
        leader_body.push(inst(
            b.site(),
            KernelInst::SmemBase {
                dst_r: peb,
                region_id: 1,
            },
        ));
        leader_body.push(inst(
            b.site(),
            KernelInst::MovU32 {
                dst_r: pslot,
                src_u32: imm(0),
            },
        ));
        leader_body.push(inst(
            b.site(),
            KernelInst::MovU32 {
                dst_r: ppar,
                src_u32: imm(1),
            },
        ));
        let mut ploop = Vec::new();
        let (pf_slot, pe_slot, pa_sm, pb_sm, pwait_p) = (b.r(), b.r(), b.r(), b.r(), b.p());
        ploop.push(inst(
            b.site(),
            KernelInst::ShlB32 {
                dst_r: pf_slot,
                src_r: pslot,
                shift: 3,
            },
        ));
        ploop.push(inst(
            b.site(),
            KernelInst::AddU32 {
                dst_r: pe_slot,
                lhs_r: peb,
                rhs_u32: reg(pf_slot),
            },
        ));
        ploop.push(inst(
            b.site(),
            KernelInst::AddU32 {
                dst_r: pf_slot,
                lhs_r: pfb,
                rhs_u32: reg(pf_slot),
            },
        ));
        ploop.push(inst(
            b.site(),
            KernelInst::MbarrierWaitParity {
                target: MbarTarget::AddrReg { addr: pe_slot },
                parity: ParityOperand::Reg { reg: ppar },
                pred: pwait_p,
            },
        ));
        ploop.push(inst(
            b.site(),
            KernelInst::MadLoU32 {
                dst_r: pa_sm,
                a_r: pslot,
                b_u32: imm(slot_stride),
                c_r: arena_base,
            },
        ));
        ploop.push(inst(
            b.site(),
            KernelInst::AddU32 {
                dst_r: pb_sm,
                lhs_r: pa_sm,
                rhs_u32: imm(b_off),
            },
        ));
        ploop.push(inst(
            b.site(),
            KernelInst::TmaLoadG2S {
                map_id: 0,
                desc_rd: da_map,
                coords: Arc::new(vec![pk, m_base]),
                dst_smem: pa_sm,
                mbar: MbarTarget::AddrReg { addr: pf_slot },
            },
        ));
        ploop.push(inst(
            b.site(),
            KernelInst::TmaLoadG2S {
                map_id: 1,
                desc_rd: db_map,
                coords: Arc::new(vec![pk, n_base]),
                dst_smem: pb_sm,
                mbar: MbarTarget::AddrReg { addr: pf_slot },
            },
        ));
        ploop.push(inst(
            b.site(),
            KernelInst::MbarrierArriveExpectTx {
                target: MbarTarget::AddrReg { addr: pf_slot },
                tx_bytes: a_bytes + b_bytes,
            },
        ));
        emit_advance(&mut b, &mut ploop, pslot, ppar, pr.stages);
        let pcond_p = b.p();
        leader_body.push(KernelStmt::WhileLtU32 {
            site_id: b.site(),
            iv: pk,
            limit: k_lim,
            step: tile_k,
            cond_pred: pcond_p,
            loop_state_u32: vec![pslot, ppar],
            loop_state_f32: Vec::new(),
            body: ploop,
        });
        prod_body.push(KernelStmt::If {
            site_id: b.site(),
            cond: is_leader,
            then_body: leader_body,
            else_body: Vec::new(),
        });

        let mut cons_body = vec![inst(
            b.site(),
            KernelInst::SetMaxNReg {
                regs: pr.cons_regs,
                is_inc: true,
            },
        )];
        let (wg_m_off, wg_m_base, a_wg_off) = if pr.cons_wgs > 1 {
            let (cwg, moff, wmb, aoff) = (b.r(), b.r(), b.r(), b.r());
            cons_body.push(inst(
                b.site(),
                KernelInst::SubU32 {
                    dst_r: cwg,
                    lhs_r: wg_r,
                    rhs_u32: imm(1),
                },
            ));
            cons_body.push(inst(
                b.site(),
                KernelInst::ShlB32 {
                    dst_r: moff,
                    src_r: cwg,
                    shift: 6,
                },
            ));
            cons_body.push(inst(
                b.site(),
                KernelInst::AddU32 {
                    dst_r: wmb,
                    lhs_r: m_base,
                    rhs_u32: reg(moff),
                },
            ));
            cons_body.push(inst(
                b.site(),
                KernelInst::MulLoU32 {
                    dst_r: aoff,
                    lhs_r: cwg,
                    rhs_u32: imm(64 * tile_k * 2),
                },
            ));
            (Some(moff), wmb, Some(aoff))
        } else {
            (None, m_base, None)
        };
        let accs: Vec<RegF32> = (0..32).map(|_| b.f()).collect();
        for &a in &accs {
            cons_body.push(inst(
                b.site(),
                KernelInst::MovF32 {
                    dst_f: a,
                    src_f32: F32Operand::Bits { bits: 0 },
                },
            ));
        }
        let (ck, cfb, ceb, cslot, cpar) = (b.r(), b.r(), b.r(), b.r(), b.r());
        cons_body.push(inst(
            b.site(),
            KernelInst::MovU32 {
                dst_r: ck,
                src_u32: imm(0),
            },
        ));
        cons_body.push(inst(
            b.site(),
            KernelInst::SmemBase {
                dst_r: cfb,
                region_id: 0,
            },
        ));
        cons_body.push(inst(
            b.site(),
            KernelInst::SmemBase {
                dst_r: ceb,
                region_id: 1,
            },
        ));
        cons_body.push(inst(
            b.site(),
            KernelInst::MovU32 {
                dst_r: cslot,
                src_u32: imm(0),
            },
        ));
        cons_body.push(inst(
            b.site(),
            KernelInst::MovU32 {
                dst_r: cpar,
                src_u32: imm(0),
            },
        ));

        let mut cloop = Vec::new();
        let (cf_slot, ce_slot, ca_slot, cb_sm, cwait_p) = (b.r(), b.r(), b.r(), b.r(), b.p());
        cloop.push(inst(
            b.site(),
            KernelInst::ShlB32 {
                dst_r: cf_slot,
                src_r: cslot,
                shift: 3,
            },
        ));
        cloop.push(inst(
            b.site(),
            KernelInst::AddU32 {
                dst_r: ce_slot,
                lhs_r: ceb,
                rhs_u32: reg(cf_slot),
            },
        ));
        cloop.push(inst(
            b.site(),
            KernelInst::AddU32 {
                dst_r: cf_slot,
                lhs_r: cfb,
                rhs_u32: reg(cf_slot),
            },
        ));
        cloop.push(inst(
            b.site(),
            KernelInst::MbarrierWaitParity {
                target: MbarTarget::AddrReg { addr: cf_slot },
                parity: ParityOperand::Reg { reg: cpar },
                pred: cwait_p,
            },
        ));
        cloop.push(inst(
            b.site(),
            KernelInst::MadLoU32 {
                dst_r: ca_slot,
                a_r: cslot,
                b_u32: imm(slot_stride),
                c_r: arena_base,
            },
        ));
        let ca_sm = match a_wg_off {
            Some(off) => {
                let r = b.r();
                cloop.push(inst(
                    b.site(),
                    KernelInst::AddU32 {
                        dst_r: r,
                        lhs_r: ca_slot,
                        rhs_u32: reg(off),
                    },
                ));
                r
            }
            None => ca_slot,
        };
        cloop.push(inst(
            b.site(),
            KernelInst::AddU32 {
                dst_r: cb_sm,
                lhs_r: ca_slot,
                rhs_u32: imm(b_off),
            },
        ));
        let (da0, db0, da1, db1) = (b.rd(), b.rd(), b.rd(), b.rd());
        emit_gmma_desc(&mut b, &mut cloop, da0, ca_sm);
        emit_gmma_desc(&mut b, &mut cloop, db0, cb_sm);
        cloop.push(inst(b.site(), KernelInst::WgmmaFence));
        cloop.push(inst(
            b.site(),
            KernelInst::WgmmaMmaAsyncSsBf16 {
                n_dim: 64,
                d_regs: Arc::new(accs.clone()),
                desc_a: da0,
                desc_b: db0,
                scale_d: true,
                trans_a: false,
                trans_b: false,
            },
        ));
        cloop.push(inst(
            b.site(),
            KernelInst::AddU64Imm {
                dst_rd: da1,
                lhs_rd: da0,
                imm64: 2,
            },
        ));
        cloop.push(inst(
            b.site(),
            KernelInst::AddU64Imm {
                dst_rd: db1,
                lhs_rd: db0,
                imm64: 2,
            },
        ));
        cloop.push(inst(
            b.site(),
            KernelInst::WgmmaMmaAsyncSsBf16 {
                n_dim: 64,
                d_regs: Arc::new(accs.clone()),
                desc_a: da1,
                desc_b: db1,
                scale_d: true,
                trans_a: false,
                trans_b: false,
            },
        ));
        cloop.push(inst(b.site(), KernelInst::WgmmaCommitGroup));
        cloop.push(inst(
            b.site(),
            KernelInst::WgmmaWaitGroup { max_pending: 0 },
        ));
        cloop.push(inst(
            b.site(),
            KernelInst::MbarrierArrive {
                target: MbarTarget::AddrReg { addr: ce_slot },
            },
        ));
        emit_advance(&mut b, &mut cloop, cslot, cpar, pr.stages);
        let ccond_p = b.p();
        cons_body.push(KernelStmt::WhileLtU32 {
            site_id: b.site(),
            iv: ck,
            limit: k_lim,
            step: tile_k,
            cond_pred: ccond_p,
            loop_state_u32: vec![cslot, cpar],
            loop_state_f32: accs.clone(),
            body: cloop,
        });

        if pr.tma_epi {
            let desc_c = b.rd();
            cons_body.push(inst(
                b.site(),
                KernelInst::LoadParamTensorMap {
                    dst_rd: desc_c,
                    param_id: 5,
                },
            ));
            let (epi_base, lane, wg_tid, warp, lo16, hi16, wrow, lcol) =
                (b.r(), b.r(), b.r(), b.r(), b.r(), b.r(), b.r(), b.r());
            cons_body.push(inst(
                b.site(),
                KernelInst::AddU32 {
                    dst_r: epi_base,
                    lhs_r: arena_base,
                    rhs_u32: imm(epi_off),
                },
            ));
            cons_body.push(inst(
                b.site(),
                KernelInst::ReadSpecial {
                    dst_r: lane,
                    reg: SpecialReg::LaneId,
                },
            ));
            cons_body.push(inst(
                b.site(),
                KernelInst::AndB32 {
                    dst_r: wg_tid,
                    src_r: tid,
                    mask: 127,
                },
            ));
            cons_body.push(inst(
                b.site(),
                KernelInst::ShrU32 {
                    dst_r: warp,
                    src_r: wg_tid,
                    shift: 5,
                },
            ));
            cons_body.push(inst(
                b.site(),
                KernelInst::AndB32 {
                    dst_r: lo16,
                    src_r: lane,
                    mask: 15,
                },
            ));
            cons_body.push(inst(
                b.site(),
                KernelInst::ShrU32 {
                    dst_r: hi16,
                    src_r: lane,
                    shift: 4,
                },
            ));
            cons_body.push(inst(
                b.site(),
                KernelInst::MadLoU32 {
                    dst_r: wrow,
                    a_r: warp,
                    b_u32: imm(16),
                    c_r: lo16,
                },
            ));
            let st_row = match wg_m_off {
                Some(off) => {
                    let r = b.r();
                    cons_body.push(inst(
                        b.site(),
                        KernelInst::AddU32 {
                            dst_r: r,
                            lhs_r: off,
                            rhs_u32: reg(wrow),
                        },
                    ));
                    r
                }
                None => wrow,
            };
            cons_body.push(inst(
                b.site(),
                KernelInst::ShlB32 {
                    dst_r: lcol,
                    src_r: hi16,
                    shift: 4,
                },
            ));
            let (v0, v1, v2, v3, col_r, st_addr) = (b.r(), b.r(), b.r(), b.r(), b.r(), b.r());
            for ch in 0..4usize {
                let bi = ch * 8;
                cons_body.push(inst(
                    b.site(),
                    KernelInst::CvtRnBf16x2F32 {
                        dst_r: v0,
                        hi_f: accs[bi + 1],
                        lo_f: accs[bi],
                    },
                ));
                cons_body.push(inst(
                    b.site(),
                    KernelInst::CvtRnBf16x2F32 {
                        dst_r: v1,
                        hi_f: accs[bi + 3],
                        lo_f: accs[bi + 2],
                    },
                ));
                cons_body.push(inst(
                    b.site(),
                    KernelInst::CvtRnBf16x2F32 {
                        dst_r: v2,
                        hi_f: accs[bi + 5],
                        lo_f: accs[bi + 4],
                    },
                ));
                cons_body.push(inst(
                    b.site(),
                    KernelInst::CvtRnBf16x2F32 {
                        dst_r: v3,
                        hi_f: accs[bi + 7],
                        lo_f: accs[bi + 6],
                    },
                ));
                let col_b = if ch == 0 {
                    lcol
                } else {
                    cons_body.push(inst(
                        b.site(),
                        KernelInst::AddU32 {
                            dst_r: col_r,
                            lhs_r: lcol,
                            rhs_u32: imm((ch as u32) * 32),
                        },
                    ));
                    col_r
                };
                let (lin, swz) = (b.r(), b.r());
                cons_body.push(inst(
                    b.site(),
                    KernelInst::MadLoU32 {
                        dst_r: lin,
                        a_r: st_row,
                        b_u32: imm(tile_n * 2),
                        c_r: col_b,
                    },
                ));
                cons_body.push(inst(
                    b.site(),
                    KernelInst::ShrU32 {
                        dst_r: swz,
                        src_r: lin,
                        shift: 7,
                    },
                ));
                cons_body.push(inst(
                    b.site(),
                    KernelInst::AndB32 {
                        dst_r: swz,
                        src_r: swz,
                        mask: 7,
                    },
                ));
                cons_body.push(inst(
                    b.site(),
                    KernelInst::ShlB32 {
                        dst_r: swz,
                        src_r: swz,
                        shift: 4,
                    },
                ));
                cons_body.push(inst(
                    b.site(),
                    KernelInst::XorB32 {
                        dst_r: lin,
                        lhs_r: lin,
                        rhs_u32: reg(swz),
                    },
                ));
                cons_body.push(inst(
                    b.site(),
                    KernelInst::AddU32 {
                        dst_r: st_addr,
                        lhs_r: epi_base,
                        rhs_u32: reg(lin),
                    },
                ));
                cons_body.push(inst(
                    b.site(),
                    KernelInst::StMatrixX4B16 {
                        addr_r: st_addr,
                        vals_r4: [v0, v1, v2, v3],
                        trans: false,
                    },
                ));
            }
            let eb = epi_bar_reg.expect("epi bar region");
            let (ew_p, cl_p) = (b.p(), b.p());
            cons_body.push(inst(b.site(), KernelInst::FenceProxyAsyncSharedCta));
            cons_body.push(inst(
                b.site(),
                KernelInst::MbarrierArrive {
                    target: MbarTarget::StaticRegion { region_id: eb },
                },
            ));
            cons_body.push(inst(
                b.site(),
                KernelInst::MbarrierWaitParity {
                    target: MbarTarget::StaticRegion { region_id: eb },
                    parity: ParityOperand::Imm { val: 0 },
                    pred: ew_p,
                },
            ));
            cons_body.push(inst(
                b.site(),
                KernelInst::SetpU32 {
                    dst_p: cl_p,
                    op: CmpOp::Eq,
                    lhs_r: tid,
                    rhs_u32: imm(128),
                },
            ));
            let s2g_body = vec![
                inst(
                    b.site(),
                    KernelInst::TmaStoreS2G {
                        map_id: 2,
                        desc_rd: desc_c,
                        coords: Arc::new(vec![n_base, m_base]),
                        src_smem: epi_base,
                    },
                ),
                inst(b.site(), KernelInst::BulkCommitGroup),
                inst(
                    b.site(),
                    KernelInst::BulkWaitGroup {
                        max_pending: 0,
                        read_only: false,
                    },
                ),
            ];
            cons_body.push(KernelStmt::If {
                site_id: b.site(),
                cond: cl_p,
                then_body: s2g_body,
                else_body: Vec::new(),
            });
        } else {
            let out_ptr = b.rd();
            cons_body.push(inst(
                b.site(),
                KernelInst::LoadParamU64 {
                    dst_rd: out_ptr,
                    param_id: 2,
                },
            ));
            let (lane, wg_tid, warp, quad, lmod4, pair, lrow, rbase, cbase) = (
                b.r(),
                b.r(),
                b.r(),
                b.r(),
                b.r(),
                b.r(),
                b.r(),
                b.r(),
                b.r(),
            );
            cons_body.push(inst(
                b.site(),
                KernelInst::ReadSpecial {
                    dst_r: lane,
                    reg: SpecialReg::LaneId,
                },
            ));
            cons_body.push(inst(
                b.site(),
                KernelInst::AndB32 {
                    dst_r: wg_tid,
                    src_r: tid,
                    mask: 127,
                },
            ));
            cons_body.push(inst(
                b.site(),
                KernelInst::ShrU32 {
                    dst_r: warp,
                    src_r: wg_tid,
                    shift: 5,
                },
            ));
            cons_body.push(inst(
                b.site(),
                KernelInst::ShrU32 {
                    dst_r: quad,
                    src_r: lane,
                    shift: 2,
                },
            ));
            cons_body.push(inst(
                b.site(),
                KernelInst::AndB32 {
                    dst_r: lmod4,
                    src_r: lane,
                    mask: 3,
                },
            ));
            cons_body.push(inst(
                b.site(),
                KernelInst::ShlB32 {
                    dst_r: pair,
                    src_r: lmod4,
                    shift: 1,
                },
            ));
            cons_body.push(inst(
                b.site(),
                KernelInst::MadLoU32 {
                    dst_r: lrow,
                    a_r: warp,
                    b_u32: imm(16),
                    c_r: quad,
                },
            ));
            cons_body.push(inst(
                b.site(),
                KernelInst::AddU32 {
                    dst_r: rbase,
                    lhs_r: wg_m_base,
                    rhs_u32: reg(lrow),
                },
            ));
            cons_body.push(inst(
                b.site(),
                KernelInst::AddU32 {
                    dst_r: cbase,
                    lhs_r: n_base,
                    rhs_u32: reg(pair),
                },
            ));
            let elem_bytes = match pr.out_dtype {
                Storage::F32 => 4u32,
                _ => 2u32,
            };
            let (row_r, col_r, flat_r, off_rd, addr_rd) = (b.r(), b.r(), b.r(), b.rd(), b.rd());
            let tmp_h = if pr.out_dtype == Storage::Bf16 {
                Some(b.h())
            } else {
                None
            };
            for (i, &acc_f) in accs.iter().enumerate() {
                let (ro, co) = (
                    8 * (((i % 4) / 2) as u32),
                    8 * ((i / 4) as u32) + ((i % 2) as u32),
                );
                let ri = if ro == 0 {
                    rbase
                } else {
                    cons_body.push(inst(
                        b.site(),
                        KernelInst::AddU32 {
                            dst_r: row_r,
                            lhs_r: rbase,
                            rhs_u32: imm(ro),
                        },
                    ));
                    row_r
                };
                let ci = if co == 0 {
                    cbase
                } else {
                    cons_body.push(inst(
                        b.site(),
                        KernelInst::AddU32 {
                            dst_r: col_r,
                            lhs_r: cbase,
                            rhs_u32: imm(co),
                        },
                    ));
                    col_r
                };
                cons_body.push(inst(
                    b.site(),
                    KernelInst::MadLoU32 {
                        dst_r: flat_r,
                        a_r: ri,
                        b_u32: imm(pr.n_val as u32),
                        c_r: ci,
                    },
                ));
                cons_body.push(inst(
                    b.site(),
                    KernelInst::MulWideU32 {
                        dst_rd: off_rd,
                        lhs_r: flat_r,
                        rhs_u32: imm(elem_bytes),
                    },
                ));
                cons_body.push(inst(
                    b.site(),
                    KernelInst::AddU64 {
                        dst_rd: addr_rd,
                        lhs_rd: out_ptr,
                        rhs_rd: off_rd,
                    },
                ));
                match tmp_h {
                    None => cons_body.push(inst(
                        b.site(),
                        KernelInst::StGlobalF32 {
                            addr_rd,
                            val_f: acc_f,
                        },
                    )),
                    Some(th) => cons_body.push(inst(
                        b.site(),
                        KernelInst::StGlobalF32AsBf16 {
                            addr_rd,
                            val_f: acc_f,
                            tmp_h: th,
                        },
                    )),
                }
            }
        }

        body.push(KernelStmt::If {
            site_id: b.site(),
            cond: is_prod,
            then_body: prod_body,
            else_body: cons_body,
        });
        let top_wg_stmt = (body.len() - 1) as u32;
        let prog = KernelProgram {
            reg_r_count: b.r,
            reg_rd_count: b.rd,
            reg_f_count: b.f,
            reg_h_count: b.h,
            reg_p_count: b.p,
            body,
        };
        let (spec, root) = build_spec(pr);
        BuiltFixture {
            spec,
            root,
            prog,
            launch,
            top_wg_stmt,
            prod_iv: pk,
            cons_iv: ck,
            acc0: accs[0],
        }
    }

    #[test]
    fn warpgroup_with_stats_guided_only_and_ablation_counters() {
        let presets = [
            Preset {
                label: "wg256_global_2stage",
                cons_wgs: 1,
                stages: 2,
                base_regs: 128,
                prod_regs: 40,
                cons_regs: 216,
                m_val: 128,
                n_val: 128,
                k_val: 320,
                abs_tol_m: 4,
                out_dtype: Storage::F32,
                tma_epi: false,
                exp_valid_scans: 459,
                exp_none_scans: 470,
                exp_n4_scans: 473,
            },
            Preset {
                label: "wg256_global_bf16_2stage",
                cons_wgs: 1,
                stages: 2,
                base_regs: 128,
                prod_regs: 40,
                cons_regs: 216,
                m_val: 128,
                n_val: 128,
                k_val: 320,
                abs_tol_m: 4,
                out_dtype: Storage::Bf16,
                tma_epi: false,
                exp_valid_scans: 459,
                exp_none_scans: 470,
                exp_n4_scans: 473,
            },
            Preset {
                label: "wg384_global_3stage",
                cons_wgs: 2,
                stages: 3,
                base_regs: 168,
                prod_regs: 40,
                cons_regs: 232,
                m_val: 256,
                n_val: 128,
                k_val: 480,
                abs_tol_m: 6,
                out_dtype: Storage::F32,
                tma_epi: false,
                exp_valid_scans: 480,
                exp_none_scans: 491,
                exp_n4_scans: 494,
            },
            Preset {
                label: "wg256_tma_epilogue_2stage",
                cons_wgs: 1,
                stages: 2,
                base_regs: 128,
                prod_regs: 40,
                cons_regs: 216,
                m_val: 128,
                n_val: 128,
                k_val: 320,
                abs_tol_m: 4,
                out_dtype: Storage::Bf16,
                tma_epi: true,
                exp_valid_scans: 345,
                exp_none_scans: 356,
                exp_n4_scans: 359,
            },
            Preset {
                label: "wg384_tma_epilogue_3stage",
                cons_wgs: 2,
                stages: 3,
                base_regs: 168,
                prod_regs: 40,
                cons_regs: 232,
                m_val: 256,
                n_val: 128,
                k_val: 480,
                abs_tol_m: 6,
                out_dtype: Storage::Bf16,
                tma_epi: true,
                exp_valid_scans: 367,
                exp_none_scans: 378,
                exp_n4_scans: 381,
            },
        ];
        for pr in presets {
            let f = build_fixture(pr);
            let (ast, _ptx) = lower_and_encode_ptx(&f.launch, &f.prog).expect("lower fixture");
            let (s_tag, p_tag, l_tag) = (b"spec", b"prog", b"launch");
            let scoped = [ScopedRepresents {
                statement: f.top_wg_stmt,
                scope: HintScope::TopLevel,
                result: f.acc0,
                value: f.root,
                slice: TargetSlice::RecurrencePrefix { iv: f.cons_iv },
            }];
            let rf_good = [ReadsFrom {
                consumer_statement: f.top_wg_stmt,
                consumer_scope: HintScope::TopLevel,
                producer_statement: f.top_wg_stmt,
                producer_scope: HintScope::TopLevel,
                generation_stride: 1,
                generation_offset: 0,
            }];
            let rf_bad = [ReadsFrom {
                generation_stride: 2,
                generation_offset: 1,
                ..rf_good[0]
            }];
            let bindings = [
                TrackBinding::Register {
                    reg: f.acc0,
                    projection: Projection::Ideal,
                },
                TrackBinding::SpecValue { value: f.root },
            ];
            let nodes = [
                Expr::Scalar { id: 0 },
                Expr::Scalar { id: 1 },
                Expr::Binary {
                    binary_op: BinaryOp::Eq,
                    lhs: vid(0),
                    rhs: vid(1),
                },
            ];
            let tracks = [Track {
                loop_statement: f.top_wg_stmt,
                bindings: &bindings,
                nodes: &nodes,
                root: vid(2),
            }];
            let h_valid = Hints {
                contract: s_tag,
                program: p_tag,
                launch: l_tag,
                observations: &[],
                scoped: &scoped,
                reads_from: &rf_good,
                tracks: &tracks,
            };
            let h_bad = Hints {
                reads_from: &rf_bad,
                ..h_valid
            };
            let h_foreign = Hints {
                contract: b"other",
                program: p_tag,
                launch: l_tag,
                observations: &[],
                scoped: &scoped,
                reads_from: &rf_good,
                tracks: &tracks,
            };

            let rf_wrong_stmt = [ReadsFrom {
                consumer_statement: 0,
                producer_statement: 0,
                ..rf_good[0]
            }];
            let h_wrong_stmt = Hints {
                reads_from: &rf_wrong_stmt,
                ..h_valid
            };
            let scoped_wrong_iv = [ScopedRepresents {
                slice: TargetSlice::RecurrencePrefix { iv: f.prod_iv },
                ..scoped[0]
            }];
            let h_wrong_iv = Hints {
                scoped: &scoped_wrong_iv,
                ..h_valid
            };
            let p_valid = advice::plan(s_tag, p_tag, l_tag, Some(&h_valid), &f.spec, &f.prog);
            let p_none = advice::plan(s_tag, p_tag, l_tag, None, &f.spec, &f.prog);
            let p_n4 = advice::plan(s_tag, p_tag, l_tag, Some(&h_bad), &f.spec, &f.prog);
            let p_for = advice::plan(s_tag, p_tag, l_tag, Some(&h_foreign), &f.spec, &f.prog);
            let p_wrong = advice::plan(s_tag, p_tag, l_tag, Some(&h_wrong_stmt), &f.spec, &f.prog);
            let p_wrong_iv = advice::plan(s_tag, p_tag, l_tag, Some(&h_wrong_iv), &f.spec, &f.prog);
            assert!(
                p_wrong_iv.issue.is_some(),
                "{}: cross-branch IV hint is rejected by advice::plan",
                pr.label
            );
            let p_poison_iv = advice::Plan {
                observations: Vec::new(),
                scoped: scoped_wrong_iv.to_vec(),
                reads_from: rf_good.to_vec(),
                tracks: vec![advice::TrackPlan {
                    loop_statement: f.top_wg_stmt,
                    bindings: bindings.to_vec(),
                    nodes: nodes.to_vec(),
                    root: vid(2),
                }],
                issue: None,
            };
            let (body_n, flat_n) = (f.prog.body.len() as u64, ast.lines.len() as u64);
            assert!(pr.exp_valid_scans > flat_n);

            let (ok_vg, st_vg) = verify_warpgroup_pipeline_with_stats(
                &f.spec, &f.prog, &f.launch, &ast, &p_valid, true,
            );
            assert!(ok_vg, "{}: valid guided_only must pass", pr.label);
            assert_eq!(
                st_vg,
                WgExtractStats {
                    used_hint_split: true,
                    used_hint_reads_from: true,
                    used_hint_scoped: true,
                    used_hint_track: true,
                    stmt_scans: pr.exp_valid_scans,
                    fallback_scans: 0,
                },
                "{}: exact valid loop-iteration count mismatch",
                pr.label
            );
            for (name, plan, exp_g) in [
                ("none", &p_none, 0u64),
                ("N4", &p_n4, 3u64),
                ("foreign", &p_for, 0u64),
                ("wrong_stmt", &p_wrong, 0u64),
                ("wrong_iv", &p_wrong_iv, 0u64),
            ] {
                let (ok_g, st_g) = verify_warpgroup_pipeline_with_stats(
                    &f.spec, &f.prog, &f.launch, &ast, plan, true,
                );
                assert!(!ok_g, "{}: {name} guided_only must not pass", pr.label);
                assert_eq!(st_g.fallback_scans, 0);
                assert_eq!(
                    st_g.stmt_scans, exp_g,
                    "{}: {name} guided_only scan count",
                    pr.label
                );
            }

            let (ok_vf, st_vf) = verify_warpgroup_pipeline_with_stats(
                &f.spec, &f.prog, &f.launch, &ast, &p_valid, false,
            );
            assert!(ok_vf && st_vf == st_vg);
            for (name, plan, exp_f) in [
                ("none", &p_none, pr.exp_none_scans),
                ("N4", &p_n4, pr.exp_n4_scans),
                ("foreign", &p_for, pr.exp_none_scans),
                ("wrong_stmt", &p_wrong, pr.exp_none_scans),
                ("wrong_iv", &p_wrong_iv, pr.exp_none_scans),
            ] {
                let (ok_f, st_f) = verify_warpgroup_pipeline_with_stats(
                    &f.spec, &f.prog, &f.launch, &ast, plan, false,
                );
                assert!(ok_f, "{}: {name} fallback must pass", pr.label);
                assert_eq!(st_f.fallback_scans, 1);
                assert_eq!(
                    st_f.stmt_scans, exp_f,
                    "{}: {name} fallback scan count",
                    pr.label
                );
                assert!(
                    st_f.stmt_scans > st_vf.stmt_scans
                        && st_f.stmt_scans - st_vf.stmt_scans >= body_n - 3,
                    "{}: {name} expected real fallback scan overhead (fallback={} vs guided={})",
                    pr.label,
                    st_f.stmt_scans,
                    st_vf.stmt_scans
                );
            }

            // Poisoned RecurrencePrefix { iv } on an issue-free Plan: inspect_hints accepts,
            // guided extraction fails cleanly on guided_only=true, and guided_only=false
            // recovers via unhinted fallback (Strong Hint Erasure).
            let (ok_pg, st_pg) = verify_warpgroup_pipeline_with_stats(
                &f.spec,
                &f.prog,
                &f.launch,
                &ast,
                &p_poison_iv,
                true,
            );
            assert!(
                !ok_pg,
                "{}: poisoned IV must fail guided_only=true",
                pr.label
            );
            assert!(
                st_pg.used_hint_split
                    && st_pg.used_hint_reads_from
                    && st_pg.used_hint_scoped
                    && st_pg.used_hint_track
                    && st_pg.fallback_scans == 0
                    && st_pg.stmt_scans > 3,
                "{}: poisoned IV should have entered guided extraction before failing ({st_pg:?})",
                pr.label
            );
            let (ok_pf, st_pf) = verify_warpgroup_pipeline_with_stats(
                &f.spec,
                &f.prog,
                &f.launch,
                &ast,
                &p_poison_iv,
                false,
            );
            assert!(
                ok_pf,
                "{}: poisoned IV must pass via fallback under Strong Hint Erasure",
                pr.label
            );
            assert_eq!(st_pf.fallback_scans, 1);
            assert!(st_pf.stmt_scans > st_pg.stmt_scans && st_pf.stmt_scans > st_vf.stmt_scans);
        }
    }
}
