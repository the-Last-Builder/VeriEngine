//! CPU checks for four fixed 4096-cubed launches and eight invalid instruction streams.
#[cfg(test)]
mod tests {
    use super::super::prefetch_layout::*;
    use super::super::prefetch_plan::*;
    use super::super::prefetch_verify::*;
    use crate::tiled::prelude::*;
    use verikernel_format::emit::lower_ptx;
    use verikernel_model::ir::*;
    use verikernel_model::launch::*;
    use verimath_model::opspec::*;
    use verimath_model::{CoreDy, CoreValueRange};

    const SIZE: u32 = 4096;

    // The expected layout drives both the structured program and the launch.
    // The checker must recover this layout from the lowered instructions.
    fn preset(target: TargetArch, tile_n: u32, stages: u32) -> PrefetchLayout {
        let hopper = target == TargetArch::Sm90a;
        let tile_m = if hopper { 64 } else { 32 };
        let slot_stride = (tile_m + tile_n) * 128;
        PrefetchLayout {
            num_threads: if hopper { 128 } else { 32 },
            stages,
            tile_m,
            tile_n,
            tile_k: 64,
            k_steps: 4,
            m_val: SIZE,
            n_val: SIZE,
            k_val: SIZE,
            full_region: 0,
            empty_region: 1,
            arena_region: if hopper { 3 } else { 2 },
            epi_bar_region: hopper.then_some(2),
            a_bytes: tile_m * 128,
            b_bytes: tile_n * 128,
            b_off: tile_m * 128,
            slot_stride,
            tx_bytes: slot_stride,
            epi_off: if hopper { stages * slot_stride } else { 0 },
            epi_blk_bytes: if hopper { 8192 } else { 0 },
            n_blks: tile_n / 64,
            a_map_id: 0,
            b_map_id: 1,
            c_map_id: if hopper { 2 } else { 0 },
            a_param_id: 3,
            b_param_id: 4,
            c_param_id: if hopper { 5 } else { 0 },
            lhs_buf: 0,
            rhs_buf: 1,
            out_buf: 2,
        }
    }

    fn launch(layout: PrefetchLayout, target_arch: TargetArch, maxnreg: Option<u32>) -> CoreLaunch {
        let mut params: Vec<_> = (0..3)
            .map(|buf_id| CoreParamDecl {
                param_id: buf_id,
                name: format!("arg_{buf_id}").into_bytes(),
                kind: CoreParamKind::Ptr { buf_id },
            })
            .collect();
        let mut rows = vec![layout.tile_m, layout.tile_n];
        if layout.epi_bar_region.is_some() {
            rows.push(layout.tile_m);
        }
        let mut tensor_maps = Vec::new();
        for (index, height) in rows.into_iter().enumerate() {
            let map_id = index as u32;
            params.push(CoreParamDecl {
                param_id: map_id + 3,
                name: format!("arg_{}", 3 + map_id).into_bytes(),
                kind: CoreParamKind::TensorMap { map_id },
            });
            tensor_maps.push(CoreTensorMapDecl {
                map_id,
                buf_id: map_id,
                box_dims: vec![64, height],
                elem_strides: vec![1, 1],
                swizzle: SwizzleKind::Xor128B,
                oob_zero: true,
            });
        }
        let dynamic_smem_bytes =
            layout.stages * layout.slot_stride + layout.n_blks * layout.epi_blk_bytes;
        let mut static_smem_bytes = 0u32;
        let mut sizes = vec![layout.stages * 8; 2];
        if layout.epi_bar_region.is_some() {
            sizes.push(8);
        }
        let shared_regions = sizes
            .into_iter()
            .chain([dynamic_smem_bytes])
            .enumerate()
            .map(|(index, count)| {
                let region_id = index as u32;
                let is_extern = region_id == layout.arena_region;
                if !is_extern {
                    static_smem_bytes = static_smem_bytes.next_multiple_of(16) + count;
                }
                CoreSharedDecl {
                    region_id,
                    name: format!("smem_{region_id}").into_bytes(),
                    align_bytes: if is_extern { 1024 } else { 16 },
                    elem_bytes: 1,
                    count,
                    is_extern,
                    elem_kind: SharedElemKind::B8,
                }
            })
            .collect();
        CoreLaunch {
            entry_name: b"prefetched".to_vec(),
            target_arch,
            grid: [SIZE / layout.tile_n, SIZE / layout.tile_m, 1]
                .map(|v| DimExpr::Const { val: v.into() }),
            block: [layout.num_threads, 1, 1],
            static_smem_bytes,
            dynamic_smem_bytes,
            max_smem_limit: static_smem_bytes.next_multiple_of(1024) + dynamic_smem_bytes,
            maxnreg,
            params,
            tensor_maps,
            shared_regions,
        }
    }

    /// Fold over the shared inner axis with row-major input offsets.
    fn specification() -> OpSpec {
        let mut nodes = Vec::new();
        let mut node = |expr| {
            let id = ValueId {
                node: nodes.len() as u32,
                output: 0,
            };
            nodes.push(expr);
            id
        };
        let zero = CoreDy { m: 0, e: 0 };
        let init = node(Expr::RealLit { real_val: zero });
        let lo = node(Expr::IntLit { int_val: 0 });
        let hi = node(Expr::Length { buf: 0, axis: 1 });
        let k = node(Expr::Local { depth: 0 });
        let acc = node(Expr::Local { depth: 1 });
        let [lhs, rhs] = [0, 1].map(|buf| {
            let row = node(Expr::Coord { axis: buf });
            let stride = node(Expr::Length { buf, axis: 1 });
            let base = node(Expr::Binary {
                binary_op: BinaryOp::Mul,
                lhs: row,
                rhs: stride,
            });
            let index = node(Expr::Binary {
                binary_op: BinaryOp::Add,
                lhs: base,
                rhs: k,
            });
            node(Expr::Read { buf, index })
        });
        let product = node(Expr::Binary {
            binary_op: BinaryOp::Mul,
            lhs,
            rhs,
        });
        let step = node(Expr::Binary {
            binary_op: BinaryOp::Add,
            lhs: acc,
            rhs: product,
        });
        let body = node(Expr::Fold { init, lo, hi, step });
        let range = Some(CoreValueRange {
            lo: CoreDy { m: -1, e: 0 },
            hi: CoreDy { m: 1, e: 0 },
        });
        let buffer = |value_range| BufferDecl {
            dtype: Storage::Bf16,
            shape: vec![
                Extent::Const { val: SIZE.into() },
                Extent::Const { val: SIZE.into() },
            ],
            value_range,
            elem_invariant: None,
        };
        OpSpec {
            domain: Domain {
                dims: vec![],
                scalars: vec![],
                constraints: vec![],
                buffers: vec![buffer(range), buffer(range), buffer(None)],
            },
            math: Math {
                nodes,
                outputs: vec![OutputDef { target: 2, body }],
            },
            numerics: Numerics {
                mode: Mode::ExactAlgebraic,
                min_acc_dtype: Storage::F32,
                require_finite: true,
                default_tolerance: Some(TolerancePolicy::Bounded {
                    abs_tol: CoreDy { m: 48, e: 0 },
                    rel_tol: zero,
                    scale: ToleranceScale::Exact,
                }),
                output_tolerance: vec![None; 3],
            },
            effects: Effects {
                access: vec![Access::In, Access::In, Access::Out],
                null_slot_protected: vec![false; 3],
            },
        }
    }

    fn check(launch: CoreLaunch, prog: &KernelProgram, expected: bool) -> Option<PrefetchPlan> {
        let ptx = lower_ptx(&launch, prog).expect("lower structured program");
        let spec = specification();
        // Mutations must reach the specific checker with a valid ABI and program.
        assert!(check_abi_valid(&spec, prog, &launch, &ptx.lines));
        assert!(check_program_valid(prog, &launch, &ptx));
        assert_eq!(
            verify_prefetched_contraction(&spec, prog, &launch, &ptx),
            expected
        );
        assert_eq!(check_prefetched_contraction(&spec, prog, &launch), expected);
        check_prefetched_contraction_plan(&spec, prog, &launch, &ptx)
    }

    fn accepted(target: TargetArch, tile_n: u32, stages: u32, maxnreg: Option<u32>) {
        let layout = preset(target, tile_n, stages);
        let plan = check(
            launch(layout, target, maxnreg),
            &layout.test_program(),
            true,
        )
        .expect("expected a checked plan");
        assert_eq!(plan.lay, layout);
        assert_eq!(plan.pro_slots.len(), (stages - 1) as usize);
        match plan.flavor {
            PrefetchFlavor::WgmmaTmaEpi {
                epi_store_sites, ..
            } => {
                assert_eq!(target, TargetArch::Sm90a);
                assert_eq!(epi_store_sites.len() as u32, tile_n / 64);
            }
            PrefetchFlavor::MmaScalarEpi { store_sites, .. } => {
                assert_eq!(target, TargetArch::Sm120a);
                assert_eq!(store_sites.len(), 32);
            }
        }
    }

    #[test]
    fn sm90a_64x128x64_p3() {
        accepted(TargetArch::Sm90a, 128, 3, Some(128));
    }

    #[test]
    fn sm90a_64x128x64_p4() {
        accepted(TargetArch::Sm90a, 128, 4, Some(128));
    }

    #[test]
    fn sm90a_64x256x64_p4() {
        accepted(TargetArch::Sm90a, 256, 4, None);
    }

    #[test]
    fn sm120a_32x32x64_p3() {
        accepted(TargetArch::Sm120a, 32, 3, Some(128));
    }

    fn rejected(target: TargetArch, change: impl FnOnce(&mut Vec<KernelStmt>)) {
        let tile_n = if target == TargetArch::Sm90a { 128 } else { 32 };
        let layout = preset(target, tile_n, 3);
        let mut prog = layout.test_program();
        change(&mut prog.body);
        assert!(check(launch(layout, target, Some(128)), &prog, false).is_none());
    }

    fn loop_body(body: &mut [KernelStmt]) -> &mut Vec<KernelStmt> {
        body.iter_mut()
            .find_map(|stmt| match stmt {
                KernelStmt::WhileLtU32 { body, .. } => Some(body),
                _ => None,
            })
            .expect("counted loop")
    }

    #[test]
    fn wrong_barrier_count() {
        rejected(TargetArch::Sm90a, |body| {
            let count = body
                .iter_mut()
                .find_map(|stmt| match stmt {
                    KernelStmt::If { then_body, .. } => {
                        then_body.iter_mut().find_map(|stmt| match stmt {
                            KernelStmt::Inst {
                                inst:
                                    KernelInst::MbarrierInit {
                                        target: MbarTarget::AddrReg { .. },
                                        expected_arrivals,
                                    },
                                ..
                            } if *expected_arrivals == 128 => Some(expected_arrivals),
                            _ => None,
                        })
                    }
                    _ => None,
                })
                .expect("empty barrier");
            *count = 127;
        });
    }

    #[test]
    fn short_prologue() {
        rejected(TargetArch::Sm120a, |body| {
            let slots = body
                .iter_mut()
                .find_map(|stmt| match stmt {
                    KernelStmt::If { then_body, .. }
                        if matches!(
                            then_body.last(),
                            Some(KernelStmt::Inst {
                                inst: KernelInst::MbarrierArriveExpectTx { .. },
                                ..
                            })
                        ) =>
                    {
                        Some(then_body)
                    }
                    _ => None,
                })
                .expect("prologue");
            let first = slots
                .iter()
                .position(|stmt| {
                    matches!(
                        stmt,
                        KernelStmt::Inst {
                            inst: KernelInst::MbarrierArriveExpectTx { .. },
                            ..
                        }
                    )
                })
                .expect("first prefetched slot");
            assert!(first + 1 < slots.len());
            slots.truncate(first + 1);
        });
    }

    #[test]
    fn missing_proxy_fence() {
        rejected(TargetArch::Sm90a, |body| {
            let idx = body
                .iter()
                .position(|stmt| {
                    matches!(
                        stmt,
                        KernelStmt::Inst {
                            inst: KernelInst::FenceProxyAsyncSharedCta,
                            ..
                        }
                    )
                })
                .expect("epilogue fence");
            body.remove(idx);
        });
    }

    #[test]
    fn wait_leaves_one_group_pending() {
        rejected(TargetArch::Sm90a, |body| {
            let pending = loop_body(body)
                .iter_mut()
                .find_map(|stmt| match stmt {
                    KernelStmt::Inst {
                        inst: KernelInst::WgmmaWaitGroup { max_pending },
                        ..
                    } => Some(max_pending),
                    _ => None,
                })
                .expect("warpgroup wait");
            assert_eq!(*pending, 0);
            *pending = 1;
        });
    }

    #[test]
    fn wrong_swizzle_mask() {
        rejected(TargetArch::Sm120a, |body| {
            let mask = loop_body(body)
                .iter_mut()
                .find_map(|stmt| match stmt {
                    KernelStmt::Inst {
                        inst: KernelInst::AndB32 { mask, .. },
                        ..
                    } if *mask == 7 => Some(mask),
                    _ => None,
                })
                .expect("swizzle bits");
            *mask = 3;
        });
    }

    #[test]
    fn wrong_accumulator() {
        rejected(TargetArch::Sm120a, |body| {
            let val = body
                .iter_mut()
                .find_map(|stmt| match stmt {
                    KernelStmt::Inst {
                        inst: KernelInst::StGlobalF32AsBf16 { val_f, .. },
                        ..
                    } => Some(val_f),
                    _ => None,
                })
                .expect("scalar store");
            assert_eq!(val.id, 0);
            val.id = 1;
        });
    }

    #[test]
    fn wrong_swizzle_xor_operand() {
        rejected(TargetArch::Sm90a, |body| {
            let rhs = body
                .iter_mut()
                .find_map(|stmt| match stmt {
                    KernelStmt::Inst {
                        inst: KernelInst::XorB32 { rhs_u32, .. },
                        ..
                    } => Some(rhs_u32),
                    _ => None,
                })
                .expect("output swizzle");
            assert!(matches!(rhs, U32Operand::Reg { .. }));
            *rhs = U32Operand::Imm { val: 16 };
        });
    }

    #[test]
    fn reordered_warpgroup_accumulators() {
        rejected(TargetArch::Sm90a, |body| {
            let regs = loop_body(body)
                .iter_mut()
                .find_map(|stmt| match stmt {
                    KernelStmt::Inst {
                        inst: KernelInst::WgmmaMmaAsyncSsBf16 { d_regs, .. },
                        ..
                    } => Some(d_regs),
                    _ => None,
                })
                .expect("warpgroup issue");
            std::sync::Arc::make_mut(regs).swap(0, 1);
        });
    }
}
