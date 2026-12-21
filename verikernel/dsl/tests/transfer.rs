#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

mod word;

use verikernel::{CmpOp, Error, Launch, Reg64, SwizzleKind, TargetArch, build};
use verikernel_format::{
    emit::lower_and_encode_ptx, freeze_launch, freeze_program, freeze_spec, read_launch,
    read_program, read_spec,
};
use verikernel_model::ir::{FlatPtxLine, KernelInst};
use verikernel_model::launch::{CoreParamKind, CoreTensorMapDecl};
use verimath::{Contract, Int, Real, Tensor, Value, function};

#[function(outputs(y))]
fn copy(x: Value<Real, 2>) -> Value<Real, 2> {
    x
}

#[test]
fn frozen_transfer_keeps_pointer_abi_map_binding_and_wait_retry() {
    let t = Tensor::f32([32, 32]);
    let op = copy::freeze(copy::Tensors { x: t, y: t }, Contract::exact_bits()).unwrap();
    for target in [
        TargetArch::Sm90,
        TargetArch::Sm90a,
        TargetArch::Sm120,
        TargetArch::Sm120a,
    ] {
        let candidate = build(&op, Launch::scalar("arg_2", target), |k, op| {
            let ports = op.ports();
            // Declare in reverse port order and load in reverse declaration order.
            let out = k.tensor_map(ports.y, [8, 4], [1, 1], SwizzleKind::Linear, false)?;
            let input = k.tensor_map(ports.x, [8, 8], [1, 2], SwizzleKind::Xor32B, true)?;
            let [a, b, c] = [k.rd()?, k.rd()?, k.rd()?];
            k.ld_param_u64(a, ports.y)?;
            let input = k.ld_param_tensor_map(b, input)?;
            let out = k.ld_param_tensor_map(c, out)?;
            let tile = k.shared_b8(128)?;
            let ready = k.shared_b8(8)?;
            let [base, addr, x, y] = [k.r()?, k.r()?, k.r()?, k.r()?];
            let tile = k.smem_base(base, tile)?;
            let addr = k.smem_base(addr, ready)?;
            let x = k.mov_u32(x, 0)?;
            let y = k.mov_u32(y, 1)?;
            k.mbarrier_init(ready, 1)?;
            k.fence_mbarrier_init_release_cluster()?;
            k.fence_proxy_async_shared_cta()?;
            k.mbarrier_arrive_expect_tx(addr, 128)?;
            k.tma_load_g2s(tile, input, [y, x], ready)?;
            let p = k.pred()?;
            let done = k.mbarrier_wait_parity(p, ready, 0)?;
            k.if_else(done, |k| k.mbarrier_arrive(ready), |_| Ok(()))?;
            k.mbarrier_wait_parity(p, addr, y)?;
            k.fence_proxy_async_shared_cta()?;
            k.tma_store_s2g(out, [x, y], tile)?;
            k.bulk_commit_group()?;
            k.bulk_wait_group_read(1)?;
            k.bulk_wait_group(0)
        })
        .unwrap();
        let (s, p, l) = candidate.frames();
        let spec = read_spec(s).unwrap();
        let program = read_program(p).unwrap();
        let launch = read_launch(l).unwrap();
        assert_eq!(freeze_spec(&spec).unwrap(), s);
        assert_eq!(freeze_program(&program).unwrap(), p);
        assert_eq!(freeze_launch(&launch).unwrap(), l);
        assert_eq!(launch.target_arch, target);
        assert_eq!(
            launch
                .params
                .iter()
                .map(|p| (p.param_id, p.kind))
                .collect::<Vec<_>>(),
            [
                (0, CoreParamKind::Ptr { buf_id: 0 }),
                (1, CoreParamKind::Ptr { buf_id: 1 }),
                (2, CoreParamKind::TensorMap { map_id: 0 }),
                (3, CoreParamKind::TensorMap { map_id: 1 }),
            ]
        );
        assert_eq!(
            launch.tensor_maps,
            [
                CoreTensorMapDecl {
                    map_id: 0,
                    buf_id: 1,
                    box_dims: vec![8, 4],
                    elem_strides: vec![1, 1],
                    swizzle: SwizzleKind::Linear,
                    oob_zero: false
                },
                CoreTensorMapDecl {
                    map_id: 1,
                    buf_id: 0,
                    box_dims: vec![8, 8],
                    elem_strides: vec![1, 2],
                    swizzle: SwizzleKind::Xor32B,
                    oob_zero: true
                },
            ]
        );
        let (flat, bytes) = lower_and_encode_ptx(&launch, &program).unwrap();
        use FlatPtxLine::Inst;
        assert!(flat.lines.iter().any(|line| matches!(
            line,
            Inst {
                inst: KernelInst::TmaLoadG2S {
                    map_id: 1,
                    desc_rd: Reg64 { id: 1 },
                    ..
                }
            }
        )));
        assert!(flat.lines.iter().any(|line| matches!(
            line,
            Inst {
                inst: KernelInst::TmaStoreS2G {
                    map_id: 0,
                    desc_rd: Reg64 { id: 2 },
                    ..
                }
            }
        )));
        let retries = flat.lines.windows(3).filter(|window| {
            matches!(window, [
                FlatPtxLine::Label { id },
                Inst { inst: KernelInst::MbarrierWaitParity { pred, .. } },
                FlatPtxLine::BranchIf { pred: cond, negated: true, target_label },
            ] if id == target_label && pred == cond)
        });
        assert_eq!(retries.count(), 2);
        let text = String::from_utf8(bytes).unwrap();
        for fragment in [
            ".entry arg_2(.param .u64 arg_0, .param .u64 arg_1, .param .align 64 .b8 arg_2_[128], .param .align 64 .b8 arg_3[128])",
            "ld.param.u64 %rd0, [arg_1];",
            "cvta.param.u64 %rd1, arg_3;",
            "cvta.param.u64 %rd2, arg_2_;",
            "mbarrier.init.shared::cta.b64 [smem_1], 1;\n    fence.mbarrier_init.release.cluster;\n    fence.proxy.async.shared::cta;",
            "mbarrier.arrive.expect_tx.shared::cta.b64 _, [%r1], 128;",
            "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%r0], [%rd1, {%r3, %r2}], [smem_1];",
            "mbarrier.try_wait.parity.shared::cta.b64 %p0, [smem_1], 0;\n    @!%p0 bra ",
            "mbarrier.arrive.shared::cta.b64 _, [smem_1];",
            "mbarrier.try_wait.parity.shared::cta.b64 %p0, [%r1], %r3;\n    @!%p0 bra ",
            "cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group [%rd2, {%r2, %r3}], [%r0];",
            "cp.async.bulk.commit_group;\n    cp.async.bulk.wait_group.read 1;\n    cp.async.bulk.wait_group 0;",
        ] {
            assert!(text.contains(fragment), "{fragment}\n{text}");
        }
    }
}

#[function(outputs(y))]
fn six_axes(x: Value<Real, 6>) -> Value<Real, 6> {
    x
}

#[test]
fn buffer_rank_above_five_is_not_a_tensor_map() {
    let t = Tensor::bf16([2; 6]);
    let op = six_axes::freeze(six_axes::Tensors { x: t, y: t }, Contract::exact_bits()).unwrap();
    let result = build(&op, Launch::scalar("rank", TargetArch::Sm120a), |k, op| {
        k.tensor_map(op.ports().x, [2; 6], [1; 6], SwizzleKind::Linear, false)?;
        Ok(())
    });
    assert!(matches!(result, Err(Error::InvalidTensorMapShape)));
}

#[test]
fn invalid_operands_do_not_append_or_rebind() {
    let t = Tensor::f32([16, 16]);
    let op = copy::freeze(copy::Tensors { x: t, y: t }, Contract::exact_bits()).unwrap();
    let candidate = build(&op, Launch::scalar("stale", TargetArch::Sm90), |k, op| {
        let x = op.ports().x;
        for (dims, strides) in [
            ([0, 1], [1, 1]),
            ([1, 257], [1, 1]),
            ([1, 1], [0, 1]),
            ([1, 1], [1, 9]),
        ] {
            assert_eq!(
                k.tensor_map(x, dims, strides, SwizzleKind::Linear, true)
                    .unwrap_err(),
                Error::InvalidTensorMapShape
            );
        }
        let map = k.tensor_map(x, [8, 8], [1, 1], SwizzleKind::Linear, true)?;
        let short = k.shared_b8(4)?;
        let ready = k.shared_b8(8)?;
        let rd = k.rd()?;
        let old = k.ld_param_tensor_map(rd, map)?;
        let desc = k.ld_param_tensor_map(rd, map)?;
        let r = k.r()?;
        let stale = k.smem_base(r, ready)?;
        let addr = k.smem_base(r, ready)?;
        let p = k.pred()?;
        let cond = k.setp_u32(p, CmpOp::Eq, addr, 0)?;
        assert_eq!(k.mbarrier_init(short, 1), Err(Error::ShortBarrierRegion));
        assert_eq!(k.mbarrier_init(addr, 0), Err(Error::InvalidArrivalCount(0)));
        assert_eq!(
            k.mbarrier_arrive_expect_tx(addr, 1 << 20),
            Err(Error::InvalidTransactionSize(1 << 20))
        );
        assert_eq!(
            k.mbarrier_wait_parity(p, addr, 2).unwrap_err(),
            Error::InvalidParity(2)
        );
        assert_eq!(k.bulk_wait_group_read(8), Err(Error::InvalidBulkPending(8)));
        for result in [
            k.tma_store_s2g(old, [addr; 2], addr),
            k.tma_load_g2s(addr, old, [addr; 2], addr),
            k.tma_load_g2s(addr, desc, [addr, stale], addr),
            k.tma_load_g2s(addr, desc, [addr; 2], stale),
            k.tma_load_g2s(stale, desc, [addr; 2], addr),
            k.tma_store_s2g(desc, [stale, addr], addr),
            k.tma_store_s2g(desc, [addr; 2], stale),
            k.mbarrier_init(stale, 1),
            k.mbarrier_arrive(stale),
            k.mbarrier_arrive_expect_tx(stale, 16),
            k.mbarrier_wait_parity(p, stale, 0).map(drop),
            k.mbarrier_wait_parity(p, ready, stale).map(drop),
        ] {
            assert!(matches!(result, Err(Error::Superseded { .. })));
        }
        let mut escaped = None;
        let failed = k.if_else(
            cond,
            |k| {
                escaped = Some(k.ld_param_tensor_map(rd, map)?);
                k.mbarrier_wait_parity(p, addr, 0)?;
                k.tensor_map(x, [8, 8], [1, 1], SwizzleKind::Linear, false)?;
                Ok(())
            },
            |_| Ok(()),
        );
        assert_eq!(failed, Err(Error::NestedTensorMapDeclaration));
        k.if_else(
            cond,
            |k| {
                k.ld_param_tensor_map(rd, map)?;
                assert_eq!(
                    k.tma_store_s2g(escaped.unwrap(), [addr; 2], addr),
                    Err(Error::OutOfScope)
                );
                Ok(())
            },
            |k| k.tma_load_g2s(addr, desc, [addr; 2], addr),
        )?;
        assert_eq!(
            k.tma_store_s2g(desc, [addr; 2], addr),
            Err(Error::OutOfScope)
        );
        Ok(())
    })
    .unwrap();
    let (_, p, l) = candidate.frames();
    let l = read_launch(l).unwrap();
    assert_eq!((l.tensor_maps.len(), l.params.len()), (1, 3));
    assert_eq!(read_program(p).unwrap().body.len(), 6);
}

#[function(outputs(c))]
fn gemm_contract(a: Value<Real, 2>, b: Value<Real, 2>, k_dim: Value<Int, 0>) -> Value<Real, 2> {
    let _ = (b, k_dim);
    a
}

fn assemble_without_spills(arch: &str, bytes: &[u8]) {
    use std::io::Write;
    use std::process::{Command, Stdio};

    let text = std::str::from_utf8(bytes).unwrap();
    assert!(text.contains(&format!(".target {arch}\n")), "{text}");
    let mut child = Command::new("ptxas")
        .arg(format!("-arch={arch}"))
        .args([
            "--warn-on-spills",
            "--warn-on-local-memory-usage",
            "--warning-as-error",
            "-v",
            "-o",
            "/dev/null",
            "-",
        ])
        .stdin(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("ptxas is required for generated PTX");
    child.stdin.take().unwrap().write_all(bytes).unwrap();
    let output = child.wait_with_output().unwrap();
    let log = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "ptxas {arch}: {log}\n{text}");
    assert!(
        log.contains("0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads"),
        "ptxas {arch} reported spills: {log}"
    );
}

#[test]
fn scalar_dim_params_symbolic_grid_and_extern_shared_round_trip() {
    use verikernel::{DimExpr, LaunchConfig, MbarrierRing};
    use verimath::{Int, Storage};

    let tile = Tensor::bf16([256, 128]);
    let op = gemm_contract::freeze(
        gemm_contract::Tensors {
            a: tile,
            b: tile,
            k_dim: Tensor::<Int, 0>::new(Storage::U32, []),
            c: tile,
        },
        Contract::exact_bits(),
    )
    .unwrap();

    // Negative launch-config controls: zero divisor, bad maxnreg, excess dynamic smem.
    let bad_grid = LaunchConfig::new(
        "bad_grid",
        TargetArch::Sm120a,
        [
            DimExpr::CdivConst {
                dim_id: 0,
                divisor: 0,
            },
            DimExpr::Const { val: 1 },
            DimExpr::Const { val: 1 },
        ],
        [32, 1, 1],
    );
    assert_eq!(
        build(&op, bad_grid, |_, _| Ok(())).err(),
        Some(Error::InvalidGridExpr)
    );
    assert_eq!(
        build(
            &op,
            Launch::scalar("bad_reg", TargetArch::Sm120a).with_maxnreg(20),
            |_, _| Ok(())
        )
        .err(),
        Some(Error::InvalidMaxNReg(20))
    );
    assert_eq!(
        build(
            &op,
            Launch::scalar("bad_reg2", TargetArch::Sm120a).with_maxnreg(36),
            |_, _| Ok(())
        )
        .err(),
        Some(Error::InvalidMaxNReg(36))
    );
    assert_eq!(
        build(
            &op,
            Launch::scalar("too_big", TargetArch::Sm120a).with_dynamic_smem(102_400),
            |_, _| Ok(())
        )
        .err(),
        Some(Error::Capacity)
    );

    // Positive symbolic grid + scalar param + >48 KiB dynamic shared arena + negative scope controls.
    let config = LaunchConfig::new(
        "dyn_tile",
        TargetArch::Sm90a,
        [
            DimExpr::CdivConst {
                dim_id: 0,
                divisor: 64,
            },
            DimExpr::DivConst {
                dim_id: 0,
                divisor: 128,
            },
            DimExpr::Dim { dim_id: 0 },
        ],
        [128, 1, 1],
    )
    .with_dynamic_smem(73_728)
    .with_maxnreg(168);

    let candidate = build(&op, config, |k, op| {
        let ports = op.ports();
        assert_eq!(
            k.extern_shared_b8(0, 128).err(),
            Some(Error::EmptySharedRegion)
        );
        assert_eq!(
            k.extern_shared_b8(128, 24).err(),
            Some(Error::InvalidSharedAlignment(24))
        );
        assert_eq!(k.extern_shared_b8(73_729, 128).err(), Some(Error::Capacity));
        let mut arena = k.shared_arena(73_728, 1024)?;
        assert_eq!(
            k.extern_shared_b8(1024, 1024).err(),
            Some(Error::DuplicateExternShared)
        );
        assert_eq!(
            arena.alloc(1024, 2048).err(),
            Some(Error::InvalidSharedAlignment(2048))
        );
        let a_slice = arena.alloc(49_152, 1024)?;
        let b_slice = arena.alloc(24_576, 1024)?;
        assert_eq!(arena.alloc(16, 16).err(), Some(Error::Capacity));
        assert_eq!(
            (a_slice.offset(), b_slice.offset(), arena.used()),
            (0, 49_152, 73_728)
        );

        let ring = MbarrierRing::declare(k, 3)?;
        let map_a = k.tensor_map_2d(ports.a, [64, 64], SwizzleKind::Xor128B, false)?;
        let desc_a = k.rd()?;
        let desc_a = k.ld_param_tensor_map(desc_a, map_a)?;
        let (r_k, r_lim, r_a, r_b) = (k.r()?, k.r()?, k.r()?, k.r()?);
        let k_dim = k.ld_param_u32(r_k, ports.k_dim)?;
        let cap = k.mov_u32(r_lim, 256)?;
        let lim = k.min_u32(r_lim, k_dim, cap)?;
        let a_addr = a_slice.addr(k, r_a)?;
        let b_addr = b_slice.addr(k, r_b)?;
        let p = k.pred()?;
        let cond = k.setp_u32(p, CmpOp::Eq, lim, 0)?;
        let picked = k.selp_u32(r_k, a_addr, b_addr, cond)?;
        assert_eq!(
            k.if_then(cond, |k| k.extern_shared_b8(128, 128).map(drop)),
            Err(Error::NestedSharedDeclaration)
        );
        k.setmaxnreg_dec(40)?;
        k.setmaxnreg_inc(88)?;
        assert_eq!(k.setmaxnreg_inc(16), Err(Error::InvalidMaxNReg(16)));
        assert_eq!(k.setmaxnreg_dec(44), Err(Error::InvalidMaxNReg(44)));
        let zero = k.r()?;
        let zero = k.mov_u32(zero, 0)?;
        k.if_then(cond, |k| {
            ring.init(k, 1, 256)?;
            k.tma_load_g2s(picked, desc_a, [zero, zero], ring.full_region())
        })
    })
    .unwrap();

    let (_, p, l) = candidate.frames();
    let launch = read_launch(l).unwrap();
    let program = read_program(p).unwrap();
    assert_eq!(freeze_launch(&launch).unwrap(), l);
    assert_eq!(freeze_program(&program).unwrap(), p);
    assert_eq!(launch.grid, config.grid);
    assert_eq!(launch.dynamic_smem_bytes, 73_728);
    assert_eq!(launch.maxnreg, Some(168));
    assert_eq!(
        launch
            .params
            .iter()
            .map(|p| (p.param_id, p.kind))
            .collect::<Vec<_>>(),
        [
            (0, CoreParamKind::Ptr { buf_id: 0 }),
            (1, CoreParamKind::Ptr { buf_id: 1 }),
            (2, CoreParamKind::Ptr { buf_id: 2 }),
            (3, CoreParamKind::ScalarDim { dim_id: 0 }),
            (4, CoreParamKind::TensorMap { map_id: 0 }),
        ]
    );
    let (_, bytes) = lower_and_encode_ptx(&launch, &program).unwrap();
    let text = std::str::from_utf8(&bytes).unwrap();
    for fragment in [
        ".extern .shared .align 1024 .b8 smem_0[];",
        ".entry dyn_tile(.param .u64 arg_0, .param .u64 arg_1, .param .u64 arg_2, .param .u32 arg_3, .param .align 64 .b8 arg_4[128])",
        ".maxnreg 168",
        "ld.param.u32 %r0, [arg_3];",
        "min.u32 %r1, %r0, %r1;",
        "selp.u32 %r0, %r2, %r3, %p0;",
        "setmaxnreg.dec.sync.aligned.u32 40;",
        "setmaxnreg.inc.sync.aligned.u32 88;",
    ] {
        assert!(text.contains(fragment), "{fragment}\n{text}");
    }

    // setmaxnreg is rejected on non-accelerated targets Sm90 / Sm120.
    for target in [TargetArch::Sm90, TargetArch::Sm120] {
        assert_eq!(
            build(&op, Launch::scalar("no_setmax", target), |k, _| {
                k.setmaxnreg_dec(40)
            })
            .err(),
            Some(Error::UnsupportedSetMaxNRegTarget(target))
        );
    }
}

#[test]
fn sota_blackwell_multi_slot_tma_mma_gemm_assembles_without_spills() {
    use verikernel::{DimExpr, LaunchConfig, MbarrierRing, SpecialReg};
    use verimath::{Int, Storage};

    const SLOTS: u32 = 2;
    const BOX_BYTES: u32 = 128 * 128; // 128 rows x 64 BF16 = 16 KiB per box
    const ARENA_BYTES: u32 = (2 * SLOTS + SLOTS) * BOX_BYTES; // 96 KiB (> 48 KiB!)

    let tile = Tensor::bf16([256, 128]);
    let op = gemm_contract::freeze(
        gemm_contract::Tensors {
            a: tile,
            b: tile,
            k_dim: Tensor::<Int, 0>::new(Storage::U32, []),
            c: tile,
        },
        Contract::exact_bits(),
    )
    .unwrap();

    let config = LaunchConfig::new(
        "blackwell_tma_mma_gemm",
        TargetArch::Sm120a,
        [
            DimExpr::CdivConst {
                dim_id: 0,
                divisor: 128,
            },
            DimExpr::CdivConst {
                dim_id: 0,
                divisor: 256,
            },
            DimExpr::Const { val: 1 },
        ],
        [384, 1, 1],
    )
    .with_dynamic_smem(ARENA_BYTES);

    let candidate = build(&op, config, |k, op| {
        let ports = op.ports();
        let mut arena = k.shared_arena(ARENA_BYTES, 1024)?;
        let a_slice = arena.alloc(2 * SLOTS * BOX_BYTES, 1024)?;
        let b_slice = arena.alloc(SLOTS * BOX_BYTES, 1024)?;
        let ring = MbarrierRing::declare(k, SLOTS)?;

        let map_a = k.tensor_map_2d(ports.a, [64, 128], SwizzleKind::Xor128B, false)?;
        let map_b = k.tensor_map_2d(ports.b, [64, 128], SwizzleKind::Xor128B, false)?;
        let map_c = k.tensor_map_2d(ports.c, [64, 64], SwizzleKind::Xor128B, false)?;
        let (da_r, db_r, dc_r) = (k.rd()?, k.rd()?, k.rd()?);
        let desc_a = k.ld_param_tensor_map(da_r, map_a)?;
        let desc_b = k.ld_param_tensor_map(db_r, map_b)?;
        let desc_c = k.ld_param_tensor_map(dc_r, map_c)?;
        let k_dim_r = k.r()?;
        let k_dim = k.ld_param_u32(k_dim_r, ports.k_dim)?;

        let (tid_r, lane_r, warp_r, x_r, y_r) = (k.r()?, k.r()?, k.r()?, k.r()?, k.r()?);
        let tid = k.read_special(tid_r, SpecialReg::TidX)?;
        let lane = k.read_special(lane_r, SpecialReg::LaneId)?;
        let warp = k.shr_u32(warp_r, tid, 5)?;
        let warp_in_group = k.and_b32(warp_r, warp, 3)?;
        let cta_x = k.read_special(x_r, SpecialReg::CtaIdX)?;
        let cta_y = k.read_special(y_r, SpecialReg::CtaIdY)?;
        let n_coord = k.shl_b32(x_r, cta_x, 7)?;
        let m_coord = k.shl_b32(y_r, cta_y, 8)?;
        let bottom_m_r = k.r()?;
        let bottom_m = k.add_u32(bottom_m_r, m_coord, 128)?;

        let (a_base_r, b_base_r) = (k.r()?, k.r()?);
        let a_base = a_slice.addr(k, a_base_r)?;
        let b_base = b_slice.addr(k, b_base_r)?;

        let leader_p = k.pred()?;
        let leader = k.setp_u32(leader_p, CmpOp::Eq, tid, 0)?;
        k.if_then(leader, |k| ring.init(k, 1, 256))?;
        k.bar_sync()?;

        let acc_regs: [_; 32] = std::array::from_fn(|_| k.f32().unwrap());
        let mut init_acc = Vec::with_capacity(32);
        for reg in acc_regs {
            init_acc.push(k.mov_f32(reg, 0)?);
        }
        let init_acc: [_; 32] = init_acc.try_into().unwrap();

        k.warpgroup_specialize(
            tid,
            |k| {
                let k_iv_r = k.r()?;
                let k_iv = k.mov_u32(k_iv_r, 0)?;
                ring.producer_loop(k, k_iv, k_dim, 64, [], |k, k_coord, slot, full_mb, []| {
                    k.if_then(leader, |k| {
                        let (a_off_r, b_off_r, top_r, bot_r) = (k.r()?, k.r()?, k.r()?, k.r()?);
                        let a_off = k.shl_b32(a_off_r, slot, 15)?;
                        let b_off = k.shl_b32(b_off_r, slot, 14)?;
                        let top = k.add_u32(top_r, a_base, a_off)?;
                        let bot = k.add_u32(bot_r, top, BOX_BYTES)?;
                        let b_dst = k.add_u32(b_off_r, b_base, b_off)?;
                        k.mbarrier_arrive_expect_tx(full_mb, 3 * BOX_BYTES)?;
                        k.tma_load_g2s(top, desc_a, [k_coord, m_coord], full_mb)?;
                        k.tma_load_g2s(bot, desc_a, [k_coord, bottom_m], full_mb)?;
                        k.tma_load_g2s(b_dst, desc_b, [k_coord, n_coord], full_mb)
                    })?;
                    Ok([])
                })?;
                Ok(())
            },
            |k, wg| {
                let (grp_r, half_r, wn_r, wm_r) = (k.r()?, k.r()?, k.r()?, k.r()?);
                let grp = k.shr_u32(grp_r, wg, 1)?;
                let half = k.shr_u32(half_r, warp_in_group, 1)?;
                let warp_n = k.and_b32(wn_r, warp_in_group, 1)?;
                let warp_m = k.mad_lo_u32(wm_r, grp, 2, half)?;
                let (l16_r, l8_r, b4_r, b3_r) = (k.r()?, k.r()?, k.r()?, k.r()?);
                let low16 = k.and_b32(l16_r, lane, 15)?;
                let low8 = k.and_b32(l8_r, lane, 7)?;
                let bit4 = k.shr_u32(b4_r, lane, 4)?;
                let quad = k.shr_u32(b3_r, lane, 3)?;
                let bit3 = k.and_b32(b3_r, quad, 1)?;
                let (acol_r, bcol_r, blane_r, arow_r, brow_r) =
                    (k.r()?, k.r()?, k.r()?, k.r()?, k.r()?);
                let a_col = k.shl_b32(acol_r, bit4, 4)?;
                let b_col = k.shl_b32(bcol_r, bit3, 4)?;
                let b_lane = k.mad_lo_u32(blane_r, bit4, 8, low8)?;
                let a_row = k.mad_lo_u32(arow_r, warp_m, 64, low16)?;
                let b_row = k.mad_lo_u32(brow_r, warp_n, 64, b_lane)?;

                let k_iv_r = k.r()?;
                let k_iv = k.mov_u32(k_iv_r, 0)?;
                let (_, acc) = ring.consumer_loop(
                    k,
                    k_iv,
                    k_dim,
                    64,
                    init_acc,
                    |k, _, slot, empty_mb, mut acc| {
                        let (a_off_r, b_off_r, a_slot_r, b_slot_r) =
                            (k.r()?, k.r()?, k.r()?, k.r()?);
                        let a_off = k.shl_b32(a_off_r, slot, 15)?;
                        let b_off = k.shl_b32(b_off_r, slot, 14)?;
                        let a_slot = k.add_u32(a_slot_r, a_base, a_off)?;
                        let b_slot = k.add_u32(b_slot_r, b_base, b_off)?;
                        let (a_ptr_r, b_ptr_r, sub_r) = (k.r()?, k.r()?, k.r()?);
                        let a_swz = k.swizzled_smem_addr(
                            a_ptr_r,
                            a_slot,
                            a_row,
                            a_col,
                            128,
                            SwizzleKind::Xor128B,
                        )?;
                        let b_swz = k.swizzled_smem_addr(
                            b_ptr_r,
                            b_slot,
                            b_row,
                            b_col,
                            128,
                            SwizzleKind::Xor128B,
                        )?;
                        let a_frags = [k.r()?, k.r()?, k.r()?, k.r()?];
                        let b_frags = [k.r()?, k.r()?, k.r()?, k.r()?];
                        for sub in 0..4u32 {
                            let a_addr = if sub == 0 {
                                a_swz
                            } else {
                                k.xor_b32(sub_r, a_swz, sub * 32)?
                            };
                            let lhs = k.ldmatrix_x4_b16(a_frags, a_addr, false)?;
                            let b_addr = if sub == 0 {
                                b_swz
                            } else {
                                k.xor_b32(sub_r, b_swz, sub * 32)?
                            };
                            let rhs = k.ldmatrix_x4_b16(b_frags, b_addr, false)?;
                            for tile_idx in 0..8usize {
                                let base = tile_idx * 4;
                                let b_pair = if tile_idx.is_multiple_of(2) {
                                    [rhs[0], rhs[1]]
                                } else {
                                    [rhs[2], rhs[3]]
                                };
                                let c = [acc[base], acc[base + 1], acc[base + 2], acc[base + 3]];
                                let dst = c.map(|d| d.reg());
                                let d = k.mma_sync_bf16_m16n8k16(dst, lhs, b_pair, c)?;
                                acc[base..base + 4].copy_from_slice(&d);
                            }
                        }
                        k.mbarrier_arrive(empty_mb)?;
                        Ok(acc)
                    },
                )?;

                // Epilogue: pack BF16 pairs and stmatrix into swizzled shared staging buffer.
                let (tile_r, row_r, col_r, st_r) = (k.r()?, k.r()?, k.r()?, k.r()?);
                let tile_id = k.mad_lo_u32(tile_r, grp, 4, warp_in_group)?;
                let ep_row = k.mad_lo_u32(row_r, tile_id, 64, low16)?;
                let ep_col = k.shl_b32(col_r, bit4, 4)?;
                let st_base =
                    k.swizzled_smem_addr(st_r, a_base, ep_row, ep_col, 128, SwizzleKind::Xor128B)?;
                let pk_regs = [k.r()?, k.r()?, k.r()?, k.r()?];
                for strip in 0..4usize {
                    let mut packed = Vec::with_capacity(4);
                    for (pair, &dst_reg) in pk_regs.iter().enumerate() {
                        let lo = strip * 8 + pair * 2;
                        packed.push(k.cvt_rn_bf16x2_f32(dst_reg, acc[lo + 1], acc[lo])?);
                    }
                    let packed: [_; 4] = packed.try_into().unwrap();
                    let addr = if strip == 0 {
                        st_base
                    } else {
                        k.xor_b32(col_r, st_base, (strip as u32) * 32)?
                    };
                    k.stmatrix_x4_b16(addr, packed, false)?;
                }
                Ok(())
            },
        )?;

        k.bar_sync()?;
        k.fence_proxy_async_shared_cta()?;
        k.if_then(leader, |k| {
            let (rn_r, r_r, s_r) = (k.r()?, k.r()?, k.r()?);
            let right_n = k.add_u32(rn_r, n_coord, 64)?;
            for band in 0..4u32 {
                let row = if band == 0 {
                    m_coord
                } else {
                    k.add_u32(r_r, m_coord, band * 64)?
                };
                let left = if band == 0 {
                    a_base
                } else {
                    k.add_u32(s_r, a_base, band * 16_384)?
                };
                k.tma_store_s2g(desc_c, [n_coord, row], left)?;
                let right = k.add_u32(s_r, a_base, band * 16_384 + 8_192)?;
                k.tma_store_s2g(desc_c, [right_n, row], right)?;
            }
            k.bulk_commit_group()?;
            k.bulk_wait_group(0)
        })
    })
    .unwrap();

    let (_, p, l) = candidate.frames();
    let launch = read_launch(l).unwrap();
    let program = read_program(p).unwrap();
    let (_, bytes) = lower_and_encode_ptx(&launch, &program).unwrap();
    assemble_without_spills("sm_120a", &bytes);
}

#[test]
fn swizzled_smem_addr_modes_and_negative_controls() {
    let t = Tensor::bf16([16, 16]);
    let op = copy::freeze(copy::Tensors { x: t, y: t }, Contract::exact_bits()).unwrap();

    let candidate = build(
        &op,
        Launch {
            entry: "swizzle_modes",
            target: TargetArch::Sm120a,
            grid: [1, 1, 1],
            block: [32, 1, 1],
        },
        |k, _| {
            let smem = k.shared_b8_aligned(1024, 1024)?;
            let (base_r, row_r, col_r, out_r) = (k.r()?, k.r()?, k.r()?, k.r()?);
            let base = k.smem_base(base_r, smem)?;
            let row = k.mov_u32(row_r, 3u32)?;
            let col = k.mov_u32(col_r, 16u32)?;

            // All 5 swizzle kinds emit cleanly, including dst == base.reg() aliasing.
            let _ = k.swizzled_smem_addr(out_r, base, row, col, 16, SwizzleKind::Linear)?;
            let _ = k.swizzled_smem_addr(out_r, base, row, col, 64, SwizzleKind::Pad16B)?;
            let _ = k.swizzled_smem_addr(out_r, base, row, col, 32, SwizzleKind::Xor32B)?;
            let _ = k.swizzled_smem_addr(out_r, base, row, col, 64, SwizzleKind::Xor64B)?;
            let _ = k.swizzled_smem_addr(out_r, base, row, col, 128, SwizzleKind::Xor128B)?;

            // Invalid strides rejected for every swizzle mode.
            for (kind, bad_stride) in [
                (SwizzleKind::Linear, 0),
                (SwizzleKind::Linear, 8),
                (SwizzleKind::Pad16B, 32),
                (SwizzleKind::Xor32B, 16),
                (SwizzleKind::Xor64B, 32),
                (SwizzleKind::Xor128B, 64),
            ] {
                assert_eq!(
                    k.swizzled_smem_addr(out_r, base, row, col, bad_stride, kind)
                        .err(),
                    Some(Error::InvalidSwizzleStride(bad_stride))
                );
            }

            // Superseded source register rejected cleanly.
            let stale = row;
            let row2 = k.add_u32(row_r, row, 1u32)?;
            assert!(matches!(
                k.swizzled_smem_addr(out_r, base, stale, col, 128, SwizzleKind::Xor128B),
                Err(Error::Superseded { .. })
            ));

            // In-place aliasing dst == base.reg() works (superseding base afterwards).
            let aliased =
                k.swizzled_smem_addr(base_r, base, row2, col, 128, SwizzleKind::Xor128B)?;
            assert!(matches!(
                k.add_u32(out_r, base, 0u32),
                Err(Error::Superseded { .. })
            ));
            let _ = k.add_u32(out_r, aliased, 0u32)?;

            // Outer register cannot be overwritten inside a loop.
            let (lim_r, iv_r) = (k.r()?, k.r()?);
            let lim = k.mov_u32(lim_r, 2u32)?;
            let iv0 = k.mov_u32(iv_r, 0u32)?;
            let _ = k.while_lt_u32(iv0, lim, 1, ([], []), |k, iv, ([], [])| {
                assert_eq!(
                    k.swizzled_smem_addr(out_r, aliased, iv, col, 128, SwizzleKind::Xor128B)
                        .err(),
                    Some(Error::LoopInvariant)
                );
                Ok(([], []))
            })?;
            Ok(())
        },
    )
    .unwrap();

    let (_, p, l) = candidate.frames();
    let launch = read_launch(l).unwrap();
    let program = read_program(p).unwrap();
    let (_, bytes) = lower_and_encode_ptx(&launch, &program).unwrap();
    let text = String::from_utf8(bytes).unwrap();
    assert!(text.contains("mad.lo.u32"));
    assert!(text.contains("shr.u32"));
    assert!(text.contains("and.b32"));
    assert!(text.contains("xor.b32"));

    // Verify exact Swizzle<B,4,3> address arithmetic (tile-relative XOR before `+ base`,
    // including non-atom-aligned `base = 16`) by evaluating the emitted instruction sequence.
    for (kind, pitch, mask, base_val, row_val, col_val) in [
        (SwizzleKind::Linear, 16u32, 0u32, 16u32, 5u32, 0u32),
        (SwizzleKind::Pad16B, 64u32, 0u32, 16u32, 3u32, 16u32),
        (SwizzleKind::Xor32B, 32u32, 1u32, 16u32, 4u32, 0u32),
        (SwizzleKind::Xor32B, 32u32, 1u32, 256u32, 7u32, 16u32),
        (SwizzleKind::Xor64B, 64u32, 3u32, 16u32, 5u32, 32u32),
        (SwizzleKind::Xor64B, 64u32, 3u32, 512u32, 7u32, 48u32),
        (SwizzleKind::Xor128B, 128u32, 7u32, 16u32, 1u32, 0u32),
        (SwizzleKind::Xor128B, 128u32, 7u32, 1024u32, 6u32, 96u32),
    ] {
        let sub = build(
            &op,
            Launch {
                entry: "swizzle_eval",
                target: TargetArch::Sm120a,
                grid: [1, 1, 1],
                block: [32, 1, 1],
            },
            |k, _| {
                let (b_r, r_r, c_r, out_r) = (k.r()?, k.r()?, k.r()?, k.r()?);
                let b = k.mov_u32(b_r, base_val)?;
                let r = k.mov_u32(r_r, row_val)?;
                let c = k.mov_u32(c_r, col_val)?;
                let _ = k.swizzled_smem_addr(out_r, b, r, c, pitch, kind)?;
                Ok(())
            },
        )
        .unwrap();
        let (_, prog_bytes, _) = sub.frames();
        let prog = read_program(prog_bytes).unwrap();
        let mut regs = vec![0u32; prog.reg_r_count as usize];
        let eval_op = |regs: &[u32], op: verikernel_model::ir::U32Operand| match op {
            verikernel_model::ir::U32Operand::Reg { reg } => regs[reg.id as usize],
            verikernel_model::ir::U32Operand::Imm { val } => val,
        };
        for stmt in &prog.body {
            if let verikernel_model::ir::KernelStmt::Inst { inst, .. } = stmt {
                match inst {
                    KernelInst::MovU32 { dst_r, src_u32 } => {
                        regs[dst_r.id as usize] = eval_op(&regs, *src_u32);
                    }
                    KernelInst::MadLoU32 {
                        dst_r,
                        a_r,
                        b_u32,
                        c_r,
                    } => {
                        regs[dst_r.id as usize] = regs[a_r.id as usize]
                            .wrapping_mul(eval_op(&regs, *b_u32))
                            .wrapping_add(regs[c_r.id as usize]);
                    }
                    KernelInst::AddU32 {
                        dst_r,
                        lhs_r,
                        rhs_u32,
                    } => {
                        regs[dst_r.id as usize] =
                            regs[lhs_r.id as usize].wrapping_add(eval_op(&regs, *rhs_u32));
                    }
                    KernelInst::ShrU32 {
                        dst_r,
                        src_r,
                        shift,
                    } => regs[dst_r.id as usize] = regs[src_r.id as usize] >> *shift,
                    KernelInst::ShlB32 {
                        dst_r,
                        src_r,
                        shift,
                    } => regs[dst_r.id as usize] = regs[src_r.id as usize] << *shift,
                    KernelInst::AndB32 { dst_r, src_r, mask } => {
                        regs[dst_r.id as usize] = regs[src_r.id as usize] & *mask;
                    }
                    KernelInst::XorB32 {
                        dst_r,
                        lhs_r,
                        rhs_u32,
                    } => {
                        regs[dst_r.id as usize] =
                            regs[lhs_r.id as usize] ^ eval_op(&regs, *rhs_u32);
                    }
                    other => panic!("unexpected swizzle inst: {other:?}"),
                }
            }
        }
        let eff_pitch = if kind == SwizzleKind::Pad16B {
            pitch + 16
        } else {
            pitch
        };
        let off = row_val * eff_pitch + col_val;
        let expected = base_val + (off ^ (((off >> 7) & mask) << 4));
        assert_eq!(regs[3], expected, "mismatch for {kind:?} base={base_val}");
    }
}

#[test]
fn standalone_unverified_builder_and_op_bound_abi_isolation() {
    let op = copy::freeze(
        copy::Tensors {
            x: Tensor::f32([16, 16]),
            y: Tensor::f32([16, 16]),
        },
        Contract::exact_bits(),
    )
    .unwrap();
    let sub = build(
        &op,
        Launch::scalar("op_bound_check", TargetArch::Sm120a),
        |k, _| {
            let (rd, r) = (k.rd()?, k.r()?);
            assert_eq!(k.param_u64(rd, "out").unwrap_err(), Error::OpBoundAbi);
            assert_eq!(k.param_u32(r, "n").unwrap_err(), Error::OpBoundAbi);
            assert_eq!(
                k.param_tensor_map("tmap_x", [16, 16], [1, 1], SwizzleKind::Linear, false)
                    .unwrap_err(),
                Error::OpBoundAbi
            );
            Ok(())
        },
    )
    .unwrap();
    let ptx = String::from_utf8(sub.ptx_bytes().unwrap()).unwrap();
    assert!(ptx.contains(".visible .entry op_bound_check"));

    let preview = verikernel::build_unverified(
        Launch {
            entry: "standalone_tma",
            target: TargetArch::Sm90a,
            grid: [1, 1, 1],
            block: [128, 1, 1],
        }
        .with_maxnreg(128),
        |k| {
            let mut arena = k.shared_arena(16_384, 128)?;
            let slice = arena.alloc(8_192, 128)?;
            let ring = verikernel::MbarrierRing::declare(k, 2)?;
            let (out_r, n_r, desc_r) = (k.rd()?, k.r()?, k.rd()?);
            let _out = k.param_u64(out_r, "out")?;
            let n = k.param_u32(n_r, "n")?;
            let map =
                k.param_tensor_map("tmap_a", [64, 64], [1, 1], SwizzleKind::Xor128B, false)?;
            let _desc = k.ld_param_tensor_map(desc_r, map)?;
            let base_r = k.r()?;
            let _base = slice.addr(k, base_r)?;

            // Reject duplicate, invalid, label-reserved, and nested standalone params.
            let extra_r = k.r()?;
            assert_eq!(
                k.param_u32(extra_r, "n").unwrap_err(),
                Error::InvalidParamName
            );
            assert_eq!(
                k.param_u32(extra_r, "").unwrap_err(),
                Error::InvalidParamName
            );
            assert_eq!(
                k.param_u32(extra_r, "1bad").unwrap_err(),
                Error::InvalidParamName
            );
            assert_eq!(
                k.param_u32(extra_r, "L_0").unwrap_err(),
                Error::InvalidParamName
            );
            assert_eq!(
                k.param_u32(extra_r, "standalone_tma").unwrap_err(),
                Error::InvalidParamName
            );
            let p_r = k.pred()?;
            let p = k.setp_u32(p_r, CmpOp::Eq, n, 0)?;
            k.if_then(p, |k| {
                let nested_r = k.r()?;
                assert_eq!(
                    k.param_u32(nested_r, "inner").unwrap_err(),
                    Error::NestedParamDeclaration
                );
                assert_eq!(
                    k.param_tensor_map("inner_map", [16, 16], [1, 1], SwizzleKind::Linear, false)
                        .unwrap_err(),
                    Error::NestedTensorMapDeclaration
                );
                ring.init(k, 1, 128)
            })?;
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(preview.static_smem_bytes(), 32);
    assert_eq!(preview.dynamic_smem_bytes(), 16_384);
    assert!(preview.ptx_text().contains(".param .u64 out"));
    assert!(preview.ptx_text().contains(".param .u32 n"));
    assert!(
        preview
            .ptx_text()
            .contains(".param .align 64 .b8 tmap_a[128]")
    );
    assert!(preview.ptx_text().contains(".maxnreg 128"));
}
