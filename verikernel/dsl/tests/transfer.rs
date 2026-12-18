#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

use verikernel::{CmpOp, Error, Launch, Reg64, SwizzleKind, TargetArch, build};
use verikernel_format::{
    emit::lower_and_encode_ptx, freeze_launch, freeze_program, freeze_spec, read_launch,
    read_program, read_spec,
};
use verikernel_model::ir::{FlatPtxLine, KernelInst};
use verikernel_model::launch::{CoreParamKind, CoreTensorMapDecl};
use verimath::{Contract, Real, Tensor, Value, function};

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
