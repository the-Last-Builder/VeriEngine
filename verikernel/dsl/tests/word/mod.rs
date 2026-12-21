//! Integer word transfers, mailbox accesses, `rsqrt` and peer pointer tables.
use verikernel::{Error, Launch, TargetArch, build, build_unverified};
use verikernel_format::{freeze_launch, freeze_program, read_launch, read_program};
use verikernel_model::ir::{KernelInst, KernelStmt, Reg32, Reg64};
use verikernel_model::launch::CoreParamKind;
use verimath::{Contract, Int, Real, Storage, Tensor, Value, function};

#[function(outputs(y))]
fn copy(x: Value<Real, 1>) -> Value<Real, 1> {
    x
}

#[function(outputs(y))]
fn gather(x: Value<Real, 1>, idx: Value<Int, 1>) -> Value<Real, 1> {
    x.at(idx)
}

#[function(outputs(y))]
fn copy_int(x: Value<Int, 1>) -> Value<Int, 1> {
    x
}

fn launch(entry: &str, target: TargetArch) -> Launch<'_> {
    Launch {
        entry,
        target,
        grid: [1, 1, 1],
        block: [32, 1, 1],
    }
}

#[test]
fn standalone_word_mailbox_and_rsqrt_builders_emit_exact_rows() {
    for target in [TargetArch::Sm90a, TargetArch::Sm120a] {
        let preview = build_unverified(launch("word_access", target), |k| {
            let (data_r, peers_r, flag_r) = (k.rd()?, k.rd()?, k.rd()?);
            let data = k.param_u64(data_r, "data")?;
            let peers = k.param_peer_ptr_table(peers_r, "peers", 8)?;
            let flag = k.param_u64(flag_r, "flag")?;
            let (base_r, word_r, seen_r) = (k.rd()?, k.r()?, k.r()?);
            let base = k.ld_global_u64(base_r, peers)?;
            let word = k.ld_global_u32(word_r, data)?;
            k.st_global_u32(base, word)?;
            k.st_release_sys_global_u32(flag, word)?;
            let seen = k.ld_acquire_sys_global_u32(seen_r, flag)?;
            k.st_global_u32(data, seen)?;
            let (x_r, y_r) = (k.f32()?, k.f32()?);
            let x = k.ld_global_f32(x_r, data)?;
            let y = k.rsqrt_approx_ftz_f32(y_r, x)?;
            k.st_global_f32(data, y)
        })
        .unwrap();
        let ptx = preview.ptx_text();
        for row in [
            ".param .u64 data, .param .u64 peers, .param .u64 flag",
            "    ld.global.u64 %rd3, [%rd1];\n",
            "    ld.global.u32 %r0, [%rd0];\n",
            "    st.global.u32 [%rd3], %r0;\n",
            "    st.release.sys.global.u32 [%rd2], %r0;\n",
            "    ld.acquire.sys.global.u32 %r1, [%rd2];\n",
            "    st.global.u32 [%rd0], %r1;\n",
            "    rsqrt.approx.ftz.f32 %f1, %f0;\n",
        ] {
            assert!(ptx.contains(row), "missing {row:?} in\n{ptx}");
        }
    }
}

#[test]
fn op_bound_peer_table_binds_the_port_buffer_after_ordinary_arguments() {
    let t = Tensor::f32([32]);
    let op = copy::freeze(copy::Tensors { x: t, y: t }, Contract::exact_bits()).unwrap();
    let candidate = build(&op, launch("peer_copy", TargetArch::Sm120a), |k, op| {
        let ports = op.ports();
        let (table_r, base_r, word_r) = (k.rd()?, k.rd()?, k.r()?);
        let table = k.peer_ptr_table(table_r, ports.y, 4)?;
        let base = k.ld_global_u64(base_r, table)?;
        let word = k.ld_global_u32(word_r, base)?;
        k.st_global_u32(base, word)
    })
    .unwrap();
    let (_, p, l) = candidate.frames();
    let launch = read_launch(l).unwrap();
    let program = read_program(p).unwrap();
    assert_eq!(freeze_launch(&launch).unwrap(), l);
    assert_eq!(freeze_program(&program).unwrap(), p);
    assert_eq!(
        launch
            .params
            .iter()
            .map(|p| (p.param_id, p.name.as_slice(), p.kind))
            .collect::<Vec<_>>(),
        [
            (0, &b"arg_0"[..], CoreParamKind::Ptr { buf_id: 0 }),
            (1, &b"arg_1"[..], CoreParamKind::Ptr { buf_id: 1 }),
            (
                2,
                &b"arg_2"[..],
                CoreParamKind::PeerPtrTable {
                    buf_id: 1,
                    rank_count: 4,
                },
            ),
        ]
    );
    let insts: Vec<KernelInst> = program
        .body
        .into_iter()
        .map(|stmt| match stmt {
            KernelStmt::Inst { inst, .. } => inst,
            other => panic!("unexpected statement {other:?}"),
        })
        .collect();
    assert_eq!(
        insts,
        [
            KernelInst::LoadParamU64 {
                dst_rd: Reg64 { id: 0 },
                param_id: 2,
            },
            KernelInst::LdGlobalU64 {
                dst_rd: Reg64 { id: 1 },
                addr_rd: Reg64 { id: 0 },
            },
            KernelInst::LdGlobalU32 {
                dst_r: Reg32 { id: 0 },
                addr_rd: Reg64 { id: 1 },
            },
            KernelInst::StGlobalU32 {
                addr_rd: Reg64 { id: 1 },
                val_r: Reg32 { id: 0 },
            },
        ]
    );
    let ptx = String::from_utf8(candidate.ptx_bytes().unwrap()).unwrap();
    assert!(ptx.contains(".param .u64 arg_2"), "{ptx}");
}

#[test]
fn peer_table_declarations_reject_empty_tables_nesting_and_wrong_mode() {
    let t = Tensor::f32([32]);
    let op = copy::freeze(copy::Tensors { x: t, y: t }, Contract::exact_bits()).unwrap();
    build(&op, launch("peer_errors", TargetArch::Sm90a), |k, op| {
        let x = op.ports().x;
        let rd = k.rd()?;
        assert_eq!(
            k.peer_ptr_table(rd, x, 0).unwrap_err(),
            Error::InvalidRankCount(0)
        );
        assert_eq!(
            k.param_peer_ptr_table(rd, "peers", 2).unwrap_err(),
            Error::OpBoundAbi
        );
        let (n_r, p_r) = (k.r()?, k.pred()?);
        let n = k.mov_u32(n_r, 1)?;
        let p = k.setp_u32(p_r, verikernel::CmpOp::Eq, n, 0)?;
        k.if_then(p, |k| {
            let inner = k.rd()?;
            assert_eq!(
                k.peer_ptr_table(inner, x, 2).unwrap_err(),
                Error::NestedParamDeclaration
            );
            Ok(())
        })
    })
    .unwrap();
    build_unverified(launch("peer_names", TargetArch::Sm120a), |k| {
        let rd = k.rd()?;
        k.param_peer_ptr_table(rd, "peers", 1)?;
        assert_eq!(
            k.param_peer_ptr_table(rd, "peers", 1).unwrap_err(),
            Error::InvalidParamName
        );
        assert_eq!(
            k.param_peer_ptr_table(rd, "other", 0).unwrap_err(),
            Error::InvalidRankCount(0)
        );
        Ok(())
    })
    .unwrap();
}

#[test]
fn stale_float_source_is_rejected_by_rsqrt() {
    build_unverified(launch("rsqrt_stale", TargetArch::Sm120a), |k| {
        let (x_r, y_r) = (k.f32()?, k.f32()?);
        let ptr_r = k.rd()?;
        let ptr = k.param_u64(ptr_r, "data")?;
        let old = k.ld_global_f32(x_r, ptr)?;
        k.ld_global_f32(x_r, ptr)?;
        assert!(matches!(
            k.rsqrt_approx_ftz_f32(y_r, old),
            Err(Error::Superseded { .. })
        ));
        Ok(())
    })
    .unwrap();
}

#[test]
fn integer_index_buffer_drives_an_f32_gather() {
    let op = gather::freeze(
        gather::Tensors {
            x: Tensor::f32([64]),
            idx: Tensor::new(Storage::U32, [32]),
            y: Tensor::f32([32]),
        },
        Contract::exact_bits(),
    )
    .unwrap();
    for target in [TargetArch::Sm90a, TargetArch::Sm120a] {
        let candidate = build(&op, launch("gather", target), |k, op| {
            let ports = op.ports();
            let (x_r, idx_r, y_r) = (k.rd()?, k.rd()?, k.rd()?);
            let x = k.ld_param_u64(x_r, ports.x)?;
            let idx = k.ld_param_u64(idx_r, ports.idx)?;
            let y = k.ld_param_u64(y_r, ports.y)?;
            let (row_r, off_r, src_r, dst_r) = (k.r()?, k.rd()?, k.rd()?, k.rd()?);
            let row = k.ld_global_u32(row_r, idx)?;
            let off = k.mul_wide_u32(off_r, row, 4)?;
            let src = k.add_u64(src_r, x, off)?;
            let v_r = k.f32()?;
            let v = k.ld_global_f32(v_r, src)?;
            let dst = k.add_u64(dst_r, y, off)?;
            k.st_global_f32(dst, v)
        })
        .unwrap();
        let (_, _, l) = candidate.frames();
        let launch = read_launch(l).unwrap();
        assert_eq!(
            launch.params.iter().map(|p| p.kind).collect::<Vec<_>>(),
            [0, 1, 2].map(|buf_id| CoreParamKind::Ptr { buf_id })
        );
        let ptx = String::from_utf8(candidate.ptx_bytes().unwrap()).unwrap();
        for row in [
            "    ld.param.u64 %rd1, [arg_1];\n",
            "    ld.global.u32 %r0, [%rd1];\n",
            "    mul.wide.u32 %rd3, %r0, 4;\n",
            "    ld.global.f32 %f0, [%rd4];\n",
        ] {
            assert!(ptx.contains(row), "missing {row:?} in\n{ptx}");
        }
    }
}

#[test]
fn integer_word_ports_have_pointers_but_narrow_integers_do_not() {
    for storage in [Storage::U32, Storage::I32] {
        let t = Tensor::new(storage, [16]);
        let op =
            copy_int::freeze(copy_int::Tensors { x: t, y: t }, Contract::exact_bits()).unwrap();
        let candidate = build(&op, launch("int_ports", TargetArch::Sm120a), |k, op| {
            let ports = op.ports();
            let (x_r, y_r, w_r) = (k.rd()?, k.rd()?, k.r()?);
            let x = k.ld_param_u64(x_r, ports.x)?;
            let y = k.ld_param_u64(y_r, ports.y)?;
            let w = k.ld_global_u32(w_r, x)?;
            k.st_global_u32(y, w)
        })
        .unwrap();
        let ptx = String::from_utf8(candidate.ptx_bytes().unwrap()).unwrap();
        assert!(ptx.contains("    ld.global.u32 %r0, [%rd0];\n"), "{ptx}");
        assert!(ptx.contains("    st.global.u32 [%rd1], %r0;\n"), "{ptx}");
    }
    for storage in [Storage::U8, Storage::U16, Storage::U64] {
        let t = Tensor::new(storage, [16]);
        let op =
            copy_int::freeze(copy_int::Tensors { x: t, y: t }, Contract::exact_bits()).unwrap();
        let result = build(&op, launch("unsupported", TargetArch::Sm90a), |k, op| {
            let rd = k.rd()?;
            k.ld_param_u64(rd, op.ports().x).map(drop)
        });
        assert_eq!(
            result.err(),
            Some(Error::UnsupportedPointerStorage(storage))
        );
    }
}
