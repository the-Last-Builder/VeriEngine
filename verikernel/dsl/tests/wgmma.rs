#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

use verikernel::{
    Error, Kernel, Launch, Reg32, Reg64, RegF32, Result, SpecialReg, Submission, TargetArch,
    WgmmaAcc::{InPlace, New},
    build,
};
use verikernel_format::{encode_ptx, read_launch, read_program};
use verikernel_model::ir::{KernelInst, KernelStmt};
use verimath::{Contract, Int, Real, Tensor, Value, function};

#[function(outputs(y))]
fn copy(x: Value<Real, 1>) -> Value<Real, 1> {
    x
}

fn author(
    target: TargetArch,
    body: impl for<'k> FnOnce(&mut Kernel<'k>) -> Result<()>,
) -> Submission {
    let t = Tensor::f32([128]);
    let op = copy::freeze(copy::Tensors { x: t, y: t }, Contract::exact_bits()).unwrap();
    let launch = Launch {
        entry: "group",
        target,
        grid: [1; 3],
        block: [128, 1, 1],
    };
    build(&op, launch, |k, _| body(k)).unwrap()
}

#[test]
fn shared_and_register_issues_preserve_descriptor_bits_and_fragment_order() {
    // Two unswizzled K-major BF16 tiles. The next 8 columns begin 128
    // bytes later, and the next 8 rows 256 bytes later, in 16-byte units.
    const STRIDES: u64 = (8 << 16) | (16 << 32);
    let candidate = author(TargetArch::Sm90a, |k| {
        let tile = k.shared_b8(4096)?;
        let [base, offset, addr, tmp] = [k.r()?, k.r()?, k.r()?, k.r()?];
        let base = k.smem_base(base, tile)?;
        let tid = k.read_special(offset, SpecialReg::TidX)?;
        let row = k.shl_b32(offset, tid, 4)?;
        let addr_a = k.add_u32(addr, base, row)?;
        let ones = k.mov_u32(tmp, 0x3f80_3f80)?;
        k.stmatrix_x4_b16(addr_a, [ones; 4], false)?;
        let addr_b = k.add_u32(offset, addr_a, 2048)?;
        k.stmatrix_x4_b16(addr_b, [ones; 4], false)?;
        k.fence_proxy_async_shared_cta()?;
        k.bar_sync()?;
        let [p, q, s, t] = [k.r()?, k.r()?, k.r()?, k.r()?];
        let [a0, a1, a2, a3] = k.ldmatrix_x4_b16([p, q, s, t], addr_a, false)?;
        let (a, b) = (k.rd()?, k.rd()?);
        let masked = k.and_b32(tmp, base, 0x3ffff)?;
        let start = k.shr_u32(tmp, masked, 4)?;
        let start = k.cvt_u64_u32(a, start)?;
        let desc_a = k.or_b64_imm(a, start, STRIDES)?;
        let desc_b = k.add_u64_imm(b, desc_a, 2048 / 16)?;
        let [x, y, z, w] = [k.f32()?, k.f32()?, k.f32()?, k.f32()?];
        k.wgmma_fence()?;
        let first = k.wgmma_mma_async_ss_bf16(New([w, x, z, y]), desc_a, desc_b, false, false)?;
        k.wgmma_commit_group()?;
        let last = k.wgmma_mma_async_rs_bf16(InPlace(first), [a0, a2, a1, a3], desc_b, false)?;
        k.wgmma_commit_group()?;
        k.wgmma_wait_group(1)?;
        k.wgmma_wait_group(0)?;
        k.cvt_rn_bf16x2_f32(tmp, last[3], last[0])?;
        Ok(())
    });
    let (_, p, l) = candidate.frames();
    let p = read_program(p).unwrap();
    let l = read_launch(l).unwrap();
    assert_eq!(l.block, [128, 1, 1]);
    assert_eq!(l.static_smem_bytes, 4096);
    assert_eq!(
        (
            p.reg_p_count,
            p.reg_h_count,
            p.reg_r_count,
            p.reg_rd_count,
            p.reg_f_count
        ),
        (0, 0, 8, 2, 4)
    );
    let r = |id| Reg32 { id };
    let rd = |id| Reg64 { id };
    let f = |id| RegF32 { id };
    let d = [3, 0, 2, 1].map(f);
    use KernelInst::*;
    assert_eq!(
        p.body[2],
        KernelStmt::Inst {
            site_id: 2,
            inst: ShlB32 {
                dst_r: r(1),
                src_r: r(1),
                shift: 4
            }
        }
    );
    let expected = [
        FenceProxyAsyncSharedCta,
        BarSync,
        LdMatrixX4B16 {
            dst_r4: [4, 5, 6, 7].map(r),
            addr_r: r(2),
            trans: false,
        },
        AndB32 {
            dst_r: r(3),
            src_r: r(0),
            mask: 0x3ffff,
        },
        ShrU32 {
            dst_r: r(3),
            src_r: r(3),
            shift: 4,
        },
        CvtU64U32 {
            dst_rd: rd(0),
            src_r: r(3),
        },
        OrB64Imm {
            dst_rd: rd(0),
            src_rd: rd(0),
            imm64: STRIDES,
        },
        AddU64Imm {
            dst_rd: rd(1),
            lhs_rd: rd(0),
            imm64: 128,
        },
        WgmmaFence,
        WgmmaMmaAsyncSsBf16 {
            d_regs: d.to_vec().into(),
            desc_a: rd(0),
            desc_b: rd(1),
            n_dim: 8,
            scale_d: false,
            trans_a: false,
            trans_b: false,
        },
        WgmmaCommitGroup,
        WgmmaMmaAsyncRsBf16 {
            d_regs: d.to_vec().into(),
            a_r4: [4, 6, 5, 7].map(r),
            desc_b: rd(1),
            n_dim: 8,
            scale_d: true,
            trans_b: false,
        },
        WgmmaCommitGroup,
        WgmmaWaitGroup { max_pending: 1 },
        WgmmaWaitGroup { max_pending: 0 },
        CvtRnBf16x2F32 {
            dst_r: r(3),
            hi_f: f(1),
            lo_f: f(3),
        },
    ];
    assert_eq!(
        p.body[8..],
        expected
            .into_iter()
            .enumerate()
            .map(|(i, inst)| KernelStmt::Inst {
                site_id: 8 + i as u32,
                inst
            })
            .collect::<Vec<_>>()
    );
    let text = String::from_utf8(encode_ptx(&l, &p).unwrap()).unwrap();
    assert!(text.contains("fence.proxy.async.shared::cta;"));
    assert!(text.contains("shl.b32 %r1, %r1, 4;"));
    assert!(text.contains("cvt.u64.u32 %rd0, %r3;"));
    assert!(text.contains("or.b64 %rd0, %rd0, 0x0000001000080000;"));
    assert!(text.contains(concat!(
        "    wgmma.fence.sync.aligned;\n",
        "    wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%f3, %f0, %f2, %f1}, %rd0, %rd1, 0, 1, 1, 0, 0;\n",
        "    wgmma.commit_group.sync.aligned;\n",
        "    wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%f3, %f0, %f2, %f1}, {%r4, %r6, %r5, %r7}, %rd1, 1, 1, 1, 0;\n",
        "    wgmma.commit_group.sync.aligned;\n",
        "    wgmma.wait_group.sync.aligned 1;\n",
        "    wgmma.wait_group.sync.aligned 0;\n",
    )));
}

#[test]
fn non_power_of_two_and_full_width_issues_keep_all_slots_and_transposes() {
    fn check<const D: usize>() {
        let candidate = author(TargetArch::Sm90a, |k| {
            let (r, rd) = (k.r()?, k.rd()?);
            let word = k.mov_u32(r, 0)?;
            let desc = k.cvt_u64_u32(rd, word)?;
            let mut dst = std::array::from_fn::<_, D, _>(|_| k.f32().unwrap());
            dst.reverse();
            let first = k.wgmma_mma_async_rs_bf16(New(dst), [word; 4], desc, true)?;
            let last = k.wgmma_mma_async_ss_bf16(InPlace(first), desc, desc, true, false)?;
            k.wgmma_commit_group()?;
            k.wgmma_wait_group(7)?;
            k.wgmma_wait_group(0)?;
            k.cvt_rn_bf16x2_f32(r, last[0], last[D - 1])?;
            Ok(())
        });
        let (_, p, l) = candidate.frames();
        let p = read_program(p).unwrap();
        let l = read_launch(l).unwrap();
        let n = 2 * D as u32;
        let dst: Vec<_> = (0..D as u32).rev().map(|id| RegF32 { id }).collect();
        use KernelInst::*;
        assert!(matches!(&p.body[2..], [
            KernelStmt::Inst { inst: WgmmaMmaAsyncRsBf16 { d_regs: a, n_dim: m, scale_d: false, trans_b: true, .. }, .. },
            KernelStmt::Inst { inst: WgmmaMmaAsyncSsBf16 { d_regs: b, n_dim: k, scale_d: true, trans_a: true, trans_b: false, .. }, .. },
            _, KernelStmt::Inst { inst: WgmmaWaitGroup { max_pending: 7 }, .. }, _,
            KernelStmt::Inst { inst: CvtRnBf16x2F32 { hi_f, lo_f, .. }, .. },
        ] if *m == n && *k == n && a.as_ref() == &dst && b.as_ref() == &dst && *hi_f == dst[0] && *lo_f == dst[D - 1]));
        let text = String::from_utf8(encode_ptx(&l, &p).unwrap()).unwrap();
        assert_eq!(
            text.matches(&format!(".m64n{n}k16.f32.bf16.bf16 ")).count(),
            2
        );
    }
    check::<12>();
    check::<124>();
    check::<128>();
}

#[test]
fn rejected_operands_preserve_current_definitions_and_next_site() {
    let candidate = author(TargetArch::Sm90a, |k| {
        let (r, rd) = (k.r()?, k.rd()?);
        let stale_word = k.mov_u32(r, 0)?;
        let word = k.shl_b32(r, stale_word, 4)?;
        let stale_desc = k.cvt_u64_u32(rd, word)?;
        let desc = k.or_b64_imm(rd, stale_desc, 0x8000_0000_0000_0000)?;
        let dst = [k.f32()?, k.f32()?, k.f32()?, k.f32()?];
        let old = k.wgmma_mma_async_ss_bf16(New(dst), desc, desc, false, false)?;
        let d = k.wgmma_mma_async_rs_bf16(InPlace(old), [word; 4], desc, false)?;
        let stale = |definition| Error::Superseded {
            definition,
            replacement: definition + 1,
        };
        assert_eq!(k.cvt_u64_u32(rd, stale_word).unwrap_err(), stale(0));
        assert_eq!(k.or_b64_imm(rd, stale_desc, 0).unwrap_err(), stale(2));
        let mut late = d;
        late[3] = old[3];
        assert_eq!(
            k.wgmma_mma_async_ss_bf16(InPlace(late), desc, desc, false, false)
                .unwrap_err(),
            stale(4)
        );
        let mut dup = dst;
        dup[3] = dst[0];
        assert_eq!(
            k.wgmma_mma_async_ss_bf16(New(dup), desc, desc, false, false)
                .unwrap_err(),
            Error::DuplicateDestination
        );
        let mut dup = d;
        dup[3] = d[0];
        assert_eq!(
            k.wgmma_mma_async_rs_bf16(InPlace(dup), [word; 4], desc, false)
                .unwrap_err(),
            Error::DuplicateDestination
        );
        assert_eq!(
            k.wgmma_mma_async_ss_bf16(InPlace(d), desc, stale_desc, false, false)
                .unwrap_err(),
            stale(2)
        );
        assert_eq!(
            k.wgmma_mma_async_rs_bf16(InPlace(d), [word, word, word, stale_word], desc, false)
                .unwrap_err(),
            stale(0)
        );
        assert_eq!(
            k.wgmma_mma_async_rs_bf16(InPlace(d), [word; 4], stale_desc, false)
                .unwrap_err(),
            stale(2)
        );
        for n in [8, u32::MAX] {
            assert_eq!(
                k.wgmma_wait_group(n).unwrap_err(),
                Error::InvalidWgmmaPending(n)
            );
        }
        assert_eq!(
            k.wgmma_mma_async_ss_bf16(New([]), desc, desc, false, false)
                .unwrap_err(),
            Error::InvalidWgmmaSlots(0)
        );
        assert_eq!(
            k.wgmma_mma_async_rs_bf16(InPlace([d[0]; 6]), [word; 4], desc, true)
                .unwrap_err(),
            Error::InvalidWgmmaSlots(6)
        );
        assert_eq!(
            k.wgmma_mma_async_ss_bf16(New([dst[0]; 132]), desc, desc, true, true)
                .unwrap_err(),
            Error::InvalidWgmmaSlots(132)
        );
        k.wgmma_mma_async_ss_bf16(InPlace(d), desc, desc, false, false)?;
        Ok(())
    });
    assert!(matches!(
        read_program(candidate.frames().1).unwrap().body.last(),
        Some(KernelStmt::Inst {
            site_id: 6,
            inst: KernelInst::WgmmaMmaAsyncSsBf16 { scale_d: true, .. }
        })
    ));
}

#[test]
fn only_sm90a_accepts_wgmma_but_proxy_fence_is_independent() {
    for target in [TargetArch::Sm90, TargetArch::Sm120, TargetArch::Sm120a] {
        let candidate = author(target, |k| {
            let (r, rd) = (k.r()?, k.rd()?);
            let word = k.mov_u32(r, 0)?;
            let desc = k.cvt_u64_u32(rd, word)?;
            let d = New([k.f32()?, k.f32()?, k.f32()?, k.f32()?]);
            let error = Error::UnsupportedWgmmaTarget(target);
            assert_eq!(k.wgmma_fence(), Err(error));
            assert_eq!(k.wgmma_commit_group(), Err(error));
            assert_eq!(k.wgmma_wait_group(0), Err(error));
            assert_eq!(
                k.wgmma_mma_async_ss_bf16(d, desc, desc, false, false)
                    .unwrap_err(),
                error
            );
            assert_eq!(
                k.wgmma_mma_async_rs_bf16(d, [word; 4], desc, false)
                    .unwrap_err(),
                error
            );
            k.fence_proxy_async_shared_cta()
        });
        assert!(matches!(
            read_program(candidate.frames().1).unwrap().body.as_slice(),
            [
                _,
                _,
                KernelStmt::Inst {
                    site_id: 2,
                    inst: KernelInst::FenceProxyAsyncSharedCta
                }
            ]
        ));
    }
}

#[test]
fn failed_loop_restores_all_slots_and_reused_sites_do_not_revive_body_results() {
    let candidate = author(TargetArch::Sm90a, |k| {
        let (i, n, rd) = (k.r()?, k.r()?, k.rd()?);
        let iv = k.mov_u32(i, 0)?;
        let limit = k.mov_u32(n, 2)?;
        let desc = k.cvt_u64_u32(rd, iv)?;
        let dst = [k.f32()?, k.f32()?, k.f32()?, k.f32()?];
        let init = k.wgmma_mma_async_ss_bf16(New(dst), desc, desc, false, false)?;
        let invariant = k.f32()?;
        let mut escaped = None;
        let err = k
            .while_lt_u32(iv, limit, 1, ([], init), |k, _, ([], head)| {
                let next = k.wgmma_mma_async_ss_bf16(InPlace(head), desc, desc, false, false)?;
                escaped = Some(next);
                let mut wrong = next;
                wrong.swap(2, 3);
                Ok(([], wrong))
            })
            .unwrap_err();
        assert_eq!(err, Error::InvalidLoopState);
        let (_, ([], exit)) = k.while_lt_u32(iv, limit, 1, ([], init), |k, _, ([], head)| {
            let mut bad = dst;
            bad[3] = invariant;
            assert_eq!(
                k.wgmma_mma_async_ss_bf16(New(bad), desc, desc, false, false)
                    .unwrap_err(),
                Error::LoopInvariant
            );
            let next = k.wgmma_mma_async_ss_bf16(InPlace(head), desc, desc, false, false)?;
            let mut late = next;
            late[3] = escaped.unwrap()[3];
            assert_eq!(
                k.wgmma_mma_async_ss_bf16(InPlace(late), desc, desc, false, false)
                    .unwrap_err(),
                Error::OutOfScope
            );
            Ok(([], next))
        })?;
        k.wgmma_mma_async_ss_bf16(InPlace(exit), desc, desc, false, false)?;
        Ok(())
    });
    let p = read_program(candidate.frames().1).unwrap();
    assert_eq!(p.reg_p_count, 1);
    assert!(
        matches!(&p.body[4..], [KernelStmt::WhileLtU32 { site_id: 4, body, .. }, KernelStmt::Inst { site_id: 6, .. }] if matches!(body.as_slice(), [KernelStmt::Inst { site_id: 5, inst: KernelInst::WgmmaMmaAsyncSsBf16 { scale_d: true, .. } }]))
    );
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
fn gmma_descriptor_swizzle_helpers_and_negative_controls() {
    use verikernel::SwizzleKind;

    let candidate = author(TargetArch::Sm90a, |k| {
        let tile = k.shared_b8_aligned(4096, 128)?;
        let (r, rd) = (k.r()?, k.rd()?);
        let base = k.smem_base(r, tile)?;
        assert_eq!(
            k.gmma_smem_desc(rd, base, SwizzleKind::Pad16B).unwrap_err(),
            Error::UnsupportedWgmmaSwizzle(SwizzleKind::Pad16B)
        );
        let mut last = None;
        for swizzle in [
            SwizzleKind::Linear,
            SwizzleKind::Xor32B,
            SwizzleKind::Xor64B,
            SwizzleKind::Xor128B,
        ] {
            let desc = k.gmma_smem_desc(rd, base, swizzle)?;
            assert_eq!(
                k.gmma_desc_add_byte_offset(rd, desc, 12).unwrap_err(),
                Error::UnalignedDescriptorOffset(12)
            );
            last = Some(k.gmma_desc_add_byte_offset(rd, desc, 32)?);
        }
        let desc = last.unwrap();
        let d = New([k.f32()?, k.f32()?, k.f32()?, k.f32()?]);
        k.wgmma_fence()?;
        k.wgmma_mma_async_ss_bf16(d, desc, desc, false, false)?;
        k.wgmma_commit_group()?;
        k.wgmma_wait_group(0)
    });
    let (_, p, l) = candidate.frames();
    let text =
        String::from_utf8(encode_ptx(&read_launch(l).unwrap(), &read_program(p).unwrap()).unwrap())
            .unwrap();
    for imm in [
        "0x0000001000080000", // Linear
        "0xc000001000010000", // Xor32B
        "0x8000002000010000", // Xor64B
        "0x4000004000010000", // Xor128B
    ] {
        assert!(text.contains(imm), "missing {imm} in:\n{text}");
    }
    assert!(text.contains("add.u64 %rd0, %rd0, 2;"), "{text}");

    // Non-Sm90a rejects gmma_smem_desc and gmma_desc_add_byte_offset.
    for target in [TargetArch::Sm90, TargetArch::Sm120, TargetArch::Sm120a] {
        author(target, |k| {
            let (r, rd) = (k.r()?, k.rd()?);
            let w = k.mov_u32(r, 0)?;
            let d = k.cvt_u64_u32(rd, w)?;
            assert_eq!(
                k.gmma_smem_desc(rd, w, SwizzleKind::Xor128B).unwrap_err(),
                Error::UnsupportedWgmmaTarget(target)
            );
            assert_eq!(
                k.gmma_desc_add_byte_offset(rd, d, 32).unwrap_err(),
                Error::UnsupportedWgmmaTarget(target)
            );
            Ok(())
        });
    }
}

#[function(outputs(c))]
fn hopper_gemm_spec(a: Value<Real, 2>, b: Value<Real, 2>, k_dim: Value<Int, 0>) -> Value<Real, 2> {
    let _ = (b, k_dim);
    a
}

#[test]
fn sota_hopper_multi_slot_tma_wgmma_gemm_assembles_without_spills() {
    use verikernel::{CmpOp, DimExpr, LaunchConfig, MbarrierRing, SwizzleKind};
    use verimath::{Int, Storage};

    const SLOTS: u32 = 3;
    const BOX_BYTES: u32 = 64 * 128; // 64 rows x 64 BF16 = 8 KiB
    const ARENA_BYTES: u32 = (2 * SLOTS + SLOTS) * BOX_BYTES; // 72 KiB (> 48 KiB!)

    let tile = Tensor::bf16([256, 128]);
    let op = hopper_gemm_spec::freeze(
        hopper_gemm_spec::Tensors {
            a: tile,
            b: tile,
            k_dim: Tensor::<Int, 0>::new(Storage::U32, []),
            c: tile,
        },
        Contract::exact_bits(),
    )
    .unwrap();

    let config = LaunchConfig::new(
        "hopper_tma_wgmma_gemm",
        TargetArch::Sm90a,
        [
            DimExpr::CdivConst {
                dim_id: 0,
                divisor: 64,
            },
            DimExpr::CdivConst {
                dim_id: 0,
                divisor: 128,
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
        let out_top = k.shared_b8_aligned(BOX_BYTES, 1024)?;
        let out_bot = k.shared_b8_aligned(BOX_BYTES, 1024)?;
        let ring = MbarrierRing::declare(k, SLOTS)?;

        let map_a = k.tensor_map_2d(ports.a, [64, 64], SwizzleKind::Xor128B, false)?;
        let map_b = k.tensor_map_2d(ports.b, [64, 64], SwizzleKind::Xor128B, false)?;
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
        let wg_warp = k.and_b32(warp_r, warp, 3)?;
        let cta_x = k.read_special(x_r, SpecialReg::CtaIdX)?;
        let cta_y = k.read_special(y_r, SpecialReg::CtaIdY)?;
        let n_coord = k.shl_b32(x_r, cta_x, 6)?;
        let m_coord = k.shl_b32(y_r, cta_y, 7)?;
        let bot_m_r = k.r()?;
        let bot_m = k.add_u32(bot_m_r, m_coord, 64)?;
        let (a_base_r, b_base_r) = (k.r()?, k.r()?);
        let a_base = a_slice.addr(k, a_base_r)?;
        let b_base = b_slice.addr(k, b_base_r)?;

        let leader_p = k.pred()?;
        let leader = k.setp_u32(leader_p, CmpOp::Eq, tid, 0)?;
        k.if_then(leader, |k| ring.init(k, 1, 256))?;
        k.bar_sync()?;

        #[derive(Clone, Copy)]
        struct HopperConsumerCtx<'k> {
            ring: MbarrierRing<'k>,
            k_dim: verikernel::Def<'k, Reg32>,
            a_base: verikernel::Def<'k, Reg32>,
            b_base: verikernel::Def<'k, Reg32>,
            lane: verikernel::Def<'k, Reg32>,
            wg_warp: verikernel::Def<'k, Reg32>,
        }
        fn run_hopper_consumer<'k>(
            k: &mut Kernel<'k>,
            ctx: HopperConsumerCtx<'k>,
            a_half_offset: u32,
            out_region: verikernel::SharedB8<'k>,
        ) -> Result<()> {
            k.setmaxnreg_inc(88)?;
            let mut acc_init = Vec::with_capacity(32);
            for _ in 0..32 {
                let r = k.f32()?;
                acc_init.push(k.mov_f32(r, 0)?);
            }
            let acc_init: [_; 32] = acc_init.try_into().unwrap();
            let k_iv_r = k.r()?;
            let k_iv = k.mov_u32(k_iv_r, 0)?;
            let (_, acc) = ctx.ring.consumer_loop(
                k,
                k_iv,
                ctx.k_dim,
                64,
                acc_init,
                |k, _, slot, empty_mb, mut d| {
                    let (a_off_r, b_off_r, a_slot_r, b_slot_r) = (k.r()?, k.r()?, k.r()?, k.r()?);
                    let a_off = k.shl_b32(a_off_r, slot, 14)?;
                    let b_off = k.shl_b32(b_off_r, slot, 13)?;
                    let top = k.add_u32(a_slot_r, ctx.a_base, a_off)?;
                    let a_addr = if a_half_offset == 0 {
                        top
                    } else {
                        k.add_u32(a_slot_r, top, a_half_offset)?
                    };
                    let b_addr = k.add_u32(b_slot_r, ctx.b_base, b_off)?;
                    let (da_r, db_r, sub_a_r, sub_b_r) = (k.rd()?, k.rd()?, k.rd()?, k.rd()?);
                    let da = k.gmma_smem_desc(da_r, a_addr, SwizzleKind::Xor128B)?;
                    let db = k.gmma_smem_desc(db_r, b_addr, SwizzleKind::Xor128B)?;
                    k.wgmma_fence()?;
                    for sub in 0..4u32 {
                        let sa = if sub == 0 {
                            da
                        } else {
                            k.gmma_desc_add_byte_offset(sub_a_r, da, sub * 32)?
                        };
                        let sb = if sub == 0 {
                            db
                        } else {
                            k.gmma_desc_add_byte_offset(sub_b_r, db, sub * 32)?
                        };
                        d = k.wgmma_mma_async_ss_bf16(InPlace(d), sa, sb, false, false)?;
                    }
                    k.wgmma_commit_group()?;
                    k.wgmma_wait_group(0)?;
                    k.mbarrier_arrive(empty_mb)?;
                    Ok(d)
                },
            )?;

            // Epilogue: 4-warp 64x64 BF16 Xor128B stmatrix store to static output tile.
            let (base_r, lr8_r, lm_r, lmr_r, lmc_r, row_r, col_r, st_r) = (
                k.r()?,
                k.r()?,
                k.r()?,
                k.r()?,
                k.r()?,
                k.r()?,
                k.r()?,
                k.r()?,
            );
            let out_base = k.smem_base(base_r, out_region)?;
            let lr8 = k.and_b32(lr8_r, ctx.lane, 7)?;
            let lm = k.shr_u32(lm_r, ctx.lane, 3)?;
            let lmr = k.and_b32(lmr_r, lm, 1)?;
            let lmc = k.shr_u32(lmc_r, lm, 1)?;
            let riw = k.mad_lo_u32(row_r, lmr, 8, lr8)?;
            let wrow = k.mad_lo_u32(row_r, ctx.wg_warp, 16, riw)?;
            let col_bytes = k.mul_lo_u32(col_r, lmc, 16)?;
            let st_base =
                k.swizzled_smem_addr(st_r, out_base, wrow, col_bytes, 128, SwizzleKind::Xor128B)?;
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
        }
        let ctx = HopperConsumerCtx {
            ring,
            k_dim,
            a_base,
            b_base,
            lane,
            wg_warp,
        };

        k.warpgroup_specialize(
            tid,
            |k| {
                k.setmaxnreg_dec(40)?;
                let k_iv_r = k.r()?;
                let k_iv = k.mov_u32(k_iv_r, 0)?;
                ring.producer_loop(k, k_iv, k_dim, 64, [], |k, k_coord, slot, full_mb, []| {
                    k.if_then(leader, |k| {
                        let (a_off_r, b_off_r, top_r, bot_r) = (k.r()?, k.r()?, k.r()?, k.r()?);
                        let a_off = k.shl_b32(a_off_r, slot, 14)?;
                        let b_off = k.shl_b32(b_off_r, slot, 13)?;
                        let top = k.add_u32(top_r, a_base, a_off)?;
                        let bot = k.add_u32(bot_r, top, BOX_BYTES)?;
                        let b_dst = k.add_u32(b_off_r, b_base, b_off)?;
                        k.mbarrier_arrive_expect_tx(full_mb, 3 * BOX_BYTES)?;
                        k.tma_load_g2s(top, desc_a, [k_coord, m_coord], full_mb)?;
                        k.tma_load_g2s(bot, desc_a, [k_coord, bot_m], full_mb)?;
                        k.tma_load_g2s(b_dst, desc_b, [k_coord, n_coord], full_mb)
                    })?;
                    Ok([])
                })?;
                Ok(())
            },
            |k, wg| {
                let upper_p = k.pred()?;
                let upper = k.setp_u32(upper_p, CmpOp::Eq, wg, 1)?;
                k.if_else(
                    upper,
                    |k| run_hopper_consumer(k, ctx, 0, out_top),
                    |k| run_hopper_consumer(k, ctx, BOX_BYTES, out_bot),
                )
            },
        )?;

        k.bar_sync()?;
        k.fence_proxy_async_shared_cta()?;
        k.if_then(leader, |k| {
            let (t_r, b_r) = (k.r()?, k.r()?);
            let top = k.smem_base(t_r, out_top)?;
            let bot = k.smem_base(b_r, out_bot)?;
            k.tma_store_s2g(desc_c, [n_coord, m_coord], top)?;
            k.tma_store_s2g(desc_c, [n_coord, bot_m], bot)?;
            k.bulk_commit_group()?;
            k.bulk_wait_group(0)
        })
    })
    .unwrap();

    let (_, p, l) = candidate.frames();
    let launch = read_launch(l).unwrap();
    let program = read_program(p).unwrap();
    let bytes = encode_ptx(&launch, &program).unwrap();
    assemble_without_spills("sm_90a", &bytes);
}

#[function(outputs(o))]
fn gqa_contract(
    q: Value<Real, 4>,
    k: Value<Real, 4>,
    v: Value<Real, 4>,
    seq_len: Value<Int, 0>,
) -> Value<Real, 4> {
    let _ = (k, v, seq_len);
    q
}

#[test]
fn sota_tiled_online_softmax_gqa_assembles_without_spills() {
    use verikernel::{CmpOp, Constant, DimExpr, LaunchConfig, MbarrierRing, Source, SwizzleKind};
    use verimath::{Int, Storage};

    const SLOTS: u32 = 2;
    const TILE: u32 = 64 * 64 * 2; // 8 KiB per 64x64 BF16 tile
    const SLAB: u32 = 4 * TILE; // 32 KiB per Q or K+V slab
    const ARENA_BYTES: u32 = (1 + SLOTS) * SLAB; // 96 KiB (> 48 KiB!)

    let q_tensor = Tensor::bf16([1, 4, 128, 128]);
    let kv_tensor = Tensor::bf16([1, 1, 128, 128]);
    let op = gqa_contract::freeze(
        gqa_contract::Tensors {
            q: q_tensor,
            k: kv_tensor,
            v: kv_tensor,
            seq_len: Tensor::<Int, 0>::new(Storage::U32, []),
            o: q_tensor,
        },
        Contract::exact_bits(),
    )
    .unwrap();

    for (target, arch, align) in [
        (TargetArch::Sm90a, "sm_90a", 1024u32),
        (TargetArch::Sm120a, "sm_120a", 1024u32),
    ] {
        let hopper = target == TargetArch::Sm90a;
        let mut config = LaunchConfig::new(
            "tiled_online_softmax_gqa",
            target,
            [
                DimExpr::CdivConst {
                    dim_id: 0,
                    divisor: 128,
                },
                DimExpr::Const { val: 4 },
                DimExpr::Const { val: 1 },
            ],
            [384, 1, 1],
        )
        .with_dynamic_smem(ARENA_BYTES);
        if !hopper {
            config = config.with_maxnreg(168);
        }

        let candidate = build(&op, config, |k, op| {
            let ports = op.ports();
            let mut arena = k.shared_arena(ARENA_BYTES, align)?;
            let q_slice = arena.alloc(SLAB, align)?;
            let kv_slice = arena.alloc(SLOTS * SLAB, align)?;
            let out_tiles = if hopper {
                Some([
                    k.shared_b8_aligned(TILE, 1024)?,
                    k.shared_b8_aligned(TILE, 1024)?,
                    k.shared_b8_aligned(TILE, 1024)?,
                    k.shared_b8_aligned(TILE, 1024)?,
                ])
            } else {
                None
            };
            let q_ready = k.shared_b8(8)?;
            let ring = MbarrierRing::declare(k, SLOTS)?;

            let map_q =
                k.tensor_map(ports.q, [64, 64, 1, 1], [1; 4], SwizzleKind::Xor128B, false)?;
            let map_k =
                k.tensor_map(ports.k, [64, 64, 1, 1], [1; 4], SwizzleKind::Xor128B, false)?;
            let map_v =
                k.tensor_map(ports.v, [64, 64, 1, 1], [1; 4], SwizzleKind::Xor128B, false)?;
            let map_o =
                k.tensor_map(ports.o, [64, 64, 1, 1], [1; 4], SwizzleKind::Xor128B, false)?;
            let (dq_r, dk_r, dv_r, do_r) = (k.rd()?, k.rd()?, k.rd()?, k.rd()?);
            let desc_q = k.ld_param_tensor_map(dq_r, map_q)?;
            let desc_k = k.ld_param_tensor_map(dk_r, map_k)?;
            let desc_v = k.ld_param_tensor_map(dv_r, map_v)?;
            let desc_o = k.ld_param_tensor_map(do_r, map_o)?;
            let seq_r = k.r()?;
            let seq_len = k.ld_param_u32(seq_r, ports.seq_len)?;

            let (tid_r, lane_r, warp_r, x_r, y_r, z_r) =
                (k.r()?, k.r()?, k.r()?, k.r()?, k.r()?, k.r()?);
            let tid = k.read_special(tid_r, SpecialReg::TidX)?;
            let lane = k.read_special(lane_r, SpecialReg::LaneId)?;
            let warp = k.shr_u32(warp_r, tid, 5)?;
            let wg_warp = k.and_b32(warp_r, warp, 3)?;
            let tile_idx = k.read_special(x_r, SpecialReg::CtaIdX)?;
            let head = k.read_special(y_r, SpecialReg::CtaIdY)?;
            let batch = k.read_special(z_r, SpecialReg::CtaIdZ)?;
            let (kvh_r, row_r, bot_r, end_r, lim_r, c0_r, c64_r) =
                (k.r()?, k.r()?, k.r()?, k.r()?, k.r()?, k.r()?, k.r()?);
            let kv_head = k.shr_u32(kvh_r, head, 2)?;
            let q_row = k.shl_b32(row_r, tile_idx, 7)?;
            let q_bot = k.add_u32(bot_r, q_row, 64)?;
            let end = k.add_u32(end_r, q_row, 128)?;
            let limit = k.min_u32(lim_r, seq_len, end)?;
            let col0 = k.mov_u32(c0_r, 0)?;
            let col64 = k.mov_u32(c64_r, 64)?;
            let (q_base_r, kv_base_r) = (k.r()?, k.r()?);
            let q_base = q_slice.addr(k, q_base_r)?;
            let kv_base = kv_slice.addr(k, kv_base_r)?;

            let leader_p = k.pred()?;
            let leader = k.setp_u32(leader_p, CmpOp::Eq, tid, 0)?;
            k.if_then(leader, |k| {
                k.mbarrier_init(q_ready, 1)?;
                ring.init(k, 1, 256)
            })?;
            k.bar_sync()?;
            k.if_then(leader, |k| {
                k.mbarrier_arrive_expect_tx(q_ready, SLAB)?;
                let tmp = k.r()?;
                for (i, (c, r)) in [(col0, q_row), (col64, q_row), (col0, q_bot), (col64, q_bot)]
                    .into_iter()
                    .enumerate()
                {
                    let addr = if i == 0 {
                        q_base
                    } else {
                        k.add_u32(tmp, q_base, (i as u32) * TILE)?
                    };
                    k.tma_load_g2s(addr, desc_q, [c, r, head, batch], q_ready)?;
                }
                Ok(())
            })?;
            let q_wait_p = k.pred()?;
            k.mbarrier_wait_parity(q_wait_p, q_ready, 0)?;

            k.warpgroup_specialize(
                tid,
                |k| {
                    if hopper {
                        k.setmaxnreg_dec(40)?;
                    }
                    let key_iv_r = k.r()?;
                    let key_iv = k.mov_u32(key_iv_r, 0)?;
                    ring.producer_loop(k, key_iv, limit, 64, [], |k, key, slot, full_mb, []| {
                        k.if_then(leader, |k| {
                            let (off_r, base_r, addr_r) = (k.r()?, k.r()?, k.r()?);
                            let off = k.shl_b32(off_r, slot, 15)?;
                            let slab = k.add_u32(base_r, kv_base, off)?;
                            k.mbarrier_arrive_expect_tx(full_mb, SLAB)?;
                            for i in 0..4u32 {
                                let addr = if i == 0 {
                                    slab
                                } else {
                                    k.add_u32(addr_r, slab, i * TILE)?
                                };
                                let col = if i.is_multiple_of(2) { col0 } else { col64 };
                                let desc = if i < 2 { desc_k } else { desc_v };
                                k.tma_load_g2s(addr, desc, [col, key, kv_head, batch], full_mb)?;
                            }
                            Ok(())
                        })?;
                        Ok([])
                    })?;
                    Ok(())
                },
                |k, wg| {
                    if hopper {
                        k.setmaxnreg_inc(168)?;
                    }
                    // Carry running online-softmax state (max0, sum0, max1, sum1) + 32 output accs.
                    let mut state_init = Vec::with_capacity(36);
                    for i in 0..4usize {
                        let r = k.f32()?;
                        let bits = if i.is_multiple_of(2) {
                            (-1e30_f32).to_bits()
                        } else {
                            0
                        };
                        state_init.push(k.mov_f32(r, bits)?);
                    }
                    for _ in 0..32 {
                        let r = k.f32()?;
                        state_init.push(k.mov_f32(r, 0)?);
                    }
                    let state_init: [_; 36] = state_init.try_into().unwrap();
                    let (lr_r, lc_r, qrow_r, l16_r, b4_r) =
                        (k.r()?, k.r()?, k.r()?, k.r()?, k.r()?);
                    let lane_row = k.shr_u32(lr_r, lane, 2)?;
                    let pair = k.and_b32(lc_r, lane, 3)?;
                    let lane_col = k.shl_b32(lc_r, pair, 1)?;
                    let wg_row = k.mad_lo_u32(qrow_r, wg_warp, 16, lane_row)?;
                    let q_row_id = k.add_u32(qrow_r, q_row, wg_row)?;
                    let low16 = k.and_b32(l16_r, lane, 15)?;
                    let bit4 = k.shr_u32(b4_r, lane, 4)?;
                    let key_iv_r = k.r()?;
                    let key_iv = k.mov_u32(key_iv_r, 0)?;

                    let (_, state) = ring.consumer_loop(
                        k,
                        key_iv,
                        limit,
                        64,
                        state_init,
                        |k, key, slot, empty_mb, mut carry| {
                            let (off_r, slab_r) = (k.r()?, k.r()?);
                            let off = k.shl_b32(off_r, slot, 15)?;
                            let slab = k.add_u32(slab_r, kv_base, off)?;
                            let (k_lo_r, v_lo_r) = (k.r()?, k.r()?);
                            let k_lo = k.mov_u32(k_lo_r, slab)?;
                            let v_lo = k.add_u32(v_lo_r, slab, 2 * TILE)?;

                            // QK^T score tile (32 f32 regs per thread).
                            let mut scores = Vec::with_capacity(32);
                            for _ in 0..32 {
                                let r = k.f32()?;
                                scores.push(k.mov_f32(r, 0)?);
                            }
                            let mut scores: [_; 32] = scores.try_into().unwrap();
                            if hopper {
                                let (dq_d, dk_d, sa_r, sb_r) = (k.rd()?, k.rd()?, k.rd()?, k.rd()?);
                                let dq = k.gmma_smem_desc(dq_d, q_base, SwizzleKind::Xor128B)?;
                                let dk = k.gmma_smem_desc(dk_d, k_lo, SwizzleKind::Xor128B)?;
                                k.wgmma_fence()?;
                                for sub in 0..4u32 {
                                    let sa = if sub == 0 {
                                        dq
                                    } else {
                                        k.gmma_desc_add_byte_offset(sa_r, dq, sub * 32)?
                                    };
                                    let sb = if sub == 0 {
                                        dk
                                    } else {
                                        k.gmma_desc_add_byte_offset(sb_r, dk, sub * 32)?
                                    };
                                    scores = k.wgmma_mma_async_ss_bf16(
                                        InPlace(scores),
                                        sa,
                                        sb,
                                        false,
                                        false,
                                    )?;
                                }
                                k.wgmma_commit_group()?;
                                k.wgmma_wait_group(0)?;
                            } else {
                                let (q_col_r, q_swz_r, k_swz_r) = (k.r()?, k.r()?, k.r()?);
                                let q_col = k.shl_b32(q_col_r, bit4, 4)?;
                                let q_addr = k.swizzled_smem_addr(
                                    q_swz_r,
                                    q_base,
                                    low16,
                                    q_col,
                                    128,
                                    SwizzleKind::Xor128B,
                                )?;
                                let k_addr = k.swizzled_smem_addr(
                                    k_swz_r,
                                    k_lo,
                                    low16,
                                    q_col,
                                    128,
                                    SwizzleKind::Xor128B,
                                )?;
                                let q_regs = [k.r()?, k.r()?, k.r()?, k.r()?];
                                let qf = k.ldmatrix_x4_b16(q_regs, q_addr, false)?;
                                let k_regs = [k.r()?, k.r()?, k.r()?, k.r()?];
                                let kf = k.ldmatrix_x4_b16(k_regs, k_addr, false)?;
                                for col in 0..8usize {
                                    let base = col * 4;
                                    let c = [
                                        scores[base],
                                        scores[base + 1],
                                        scores[base + 2],
                                        scores[base + 3],
                                    ];
                                    let d = k.mma_sync_bf16_m16n8k16(
                                        c.map(|v| v.reg()),
                                        qf,
                                        [kf[0], kf[1]],
                                        c,
                                    )?;
                                    scores[base..base + 4].copy_from_slice(&d);
                                }
                            }

                            // Scale by 1/sqrt(128) and apply causal mask.
                            let (k_pos_r, k_col_r, mask_p) = (k.r()?, k.r()?, k.pred()?);
                            let k_first = k.add_u32(k_pos_r, key, lane_col)?;
                            let scale = Source::Rounded {
                                value: Constant::InvSqrt { n: 128 },
                                bits: 0x3db5_04f3,
                            };
                            let log2e = Source::Rounded {
                                value: Constant::InvLog { n: 2 },
                                bits: 0x3fb8_aa3b,
                            };
                            for (i, s) in scores.iter_mut().enumerate() {
                                let scaled = k.mul_rn_f32(s.reg(), *s, scale)?;
                                let k_col = k.add_u32(k_col_r, k_first, (i as u32) * 2)?;
                                let masked = k.setp_u32(mask_p, CmpOp::Gt, k_col, q_row_id)?;
                                *s = k.selp_f32(
                                    scaled.reg(),
                                    (-1e20_f32).to_bits(),
                                    scaled,
                                    masked,
                                )?;
                            }

                            // Online softmax max/exp/sum for row 0 & row 1 with butterfly shuffles.
                            let (tmp_f, peer_f, max_f) = (k.f32()?, k.f32()?, k.f32()?);
                            let alpha_regs = [k.f32()?, k.f32()?];
                            let mut alphas = Vec::with_capacity(2);
                            for (r_idx, &alpha_r) in alpha_regs.iter().enumerate() {
                                let old_max = carry[r_idx * 2];
                                let old_sum = carry[r_idx * 2 + 1];
                                let mut m = scores[r_idx * 2];
                                for col in 1..8usize {
                                    m = k.max_f32(tmp_f, m, scores[col * 4 + r_idx * 2])?;
                                }
                                for delta in [2u32, 1] {
                                    let peer = k.shfl_bfly_f32(peer_f, m, delta)?;
                                    m = k.max_f32(tmp_f, m, peer)?;
                                }
                                let cand_max = k.max_f32(max_f, old_max, m)?;
                                let diff_m = k.sub_rn_f32(tmp_f, old_max, cand_max)?;
                                let new_max = k.mov_f32(old_max.reg(), cand_max)?;
                                let exp_in = k.mul_rn_f32(tmp_f, diff_m, log2e)?;
                                let alpha = k.ex2_approx_ftz_f32(alpha_r, exp_in)?;
                                let mut tile_sum = k.mov_f32(tmp_f, 0)?;
                                for col in 0..8usize {
                                    let idx = col * 4 + r_idx * 2;
                                    let d0 =
                                        k.sub_rn_f32(scores[idx].reg(), scores[idx], new_max)?;
                                    let e0 = k.mul_rn_f32(d0.reg(), d0, log2e)?;
                                    let w0 = k.ex2_approx_ftz_f32(e0.reg(), e0)?;
                                    scores[idx] = w0;
                                    tile_sum = k.add_rn_f32(tmp_f, tile_sum, w0)?;
                                }
                                let new_sum =
                                    k.fma_rn_f32(old_sum.reg(), old_sum, alpha, tile_sum)?;
                                carry[r_idx * 2] = new_max;
                                carry[r_idx * 2 + 1] = new_sum;
                                alphas.push(alpha);
                            }

                            // Rescale running output accumulators by alpha.
                            for col in 0..8usize {
                                let base = 4 + col * 4;
                                for j in 0..4usize {
                                    let alpha = alphas[j / 2];
                                    carry[base + j] = k.mul_rn_f32(
                                        carry[base + j].reg(),
                                        carry[base + j],
                                        alpha,
                                    )?;
                                }
                            }

                            // Pack softmax weights to BF16x2 and accumulate PV.
                            let pk_r = [k.r()?, k.r()?, k.r()?, k.r()?];
                            let mut pk = Vec::with_capacity(4);
                            for j in 0..4usize {
                                pk.push(k.cvt_rn_bf16x2_f32(
                                    pk_r[j],
                                    scores[j * 2 + 1],
                                    scores[j * 2],
                                )?);
                            }
                            let pk: [_; 4] = pk.try_into().unwrap();
                            let out_slice: [_; 32] = carry[4..36].try_into().unwrap();
                            let updated_out = if hopper {
                                let dv_d = k.rd()?;
                                let dv = k.gmma_smem_desc(dv_d, v_lo, SwizzleKind::Xor128B)?;
                                k.wgmma_fence()?;
                                let d =
                                    k.wgmma_mma_async_rs_bf16(InPlace(out_slice), pk, dv, true)?;
                                k.wgmma_commit_group()?;
                                k.wgmma_wait_group(0)?;
                                d
                            } else {
                                let (v_col_r, v_swz_r) = (k.r()?, k.r()?);
                                let v_col = k.shl_b32(v_col_r, bit4, 4)?;
                                let v_addr = k.swizzled_smem_addr(
                                    v_swz_r,
                                    v_lo,
                                    low16,
                                    v_col,
                                    128,
                                    SwizzleKind::Xor128B,
                                )?;
                                let v_regs = [k.r()?, k.r()?, k.r()?, k.r()?];
                                let vf = k.ldmatrix_x4_b16(v_regs, v_addr, true)?;
                                let mut d_all = out_slice;
                                for col in 0..8usize {
                                    let base = col * 4;
                                    let c = [
                                        d_all[base],
                                        d_all[base + 1],
                                        d_all[base + 2],
                                        d_all[base + 3],
                                    ];
                                    let d = k.mma_sync_bf16_m16n8k16(
                                        c.map(|v| v.reg()),
                                        pk,
                                        [vf[0], vf[1]],
                                        c,
                                    )?;
                                    d_all[base..base + 4].copy_from_slice(&d);
                                }
                                d_all
                            };
                            carry[4..36].copy_from_slice(&updated_out);
                            k.mbarrier_arrive(empty_mb)?;
                            Ok(carry)
                        },
                    )?;

                    // Normalize by reciprocal of running sum and stage output via stmatrix.
                    let inv0 = k.rcp_approx_ftz_f32(state[1].reg(), state[1])?;
                    let inv1 = k.rcp_approx_ftz_f32(state[3].reg(), state[3])?;
                    let mut norm = Vec::with_capacity(32);
                    for (i, &v) in state[4..36].iter().enumerate() {
                        let inv = if (i % 4) < 2 { inv0 } else { inv1 };
                        norm.push(k.mul_rn_f32(v.reg(), v, inv)?);
                    }
                    let (dst_base_r, col_r, st_r) = (k.r()?, k.r()?, k.r()?);
                    let dst_base = if let Some(tiles) = out_tiles {
                        let is_wg1_p = k.pred()?;
                        let is_wg1 = k.setp_u32(is_wg1_p, CmpOp::Eq, wg, 1)?;
                        let b0 = k.smem_base(dst_base_r, tiles[0])?;
                        let b2 = k.r()?;
                        let b2 = k.smem_base(b2, tiles[2])?;
                        k.selp_u32(dst_base_r, b0, b2, is_wg1)?
                    } else {
                        q_base
                    };
                    let col_bytes = k.shl_b32(col_r, bit4, 4)?;
                    let st_base = k.swizzled_smem_addr(
                        st_r,
                        dst_base,
                        low16,
                        col_bytes,
                        128,
                        SwizzleKind::Xor128B,
                    )?;
                    let pk_regs = [k.r()?, k.r()?, k.r()?, k.r()?];
                    for strip in 0..4usize {
                        let mut packed = Vec::with_capacity(4);
                        for (pair, &dst_reg) in pk_regs.iter().enumerate() {
                            let lo = strip * 8 + pair * 2;
                            packed.push(k.cvt_rn_bf16x2_f32(dst_reg, norm[lo + 1], norm[lo])?);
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
                let addr_r = k.r()?;
                for (i, (c, r)) in [(col0, q_row), (col64, q_row), (col0, q_bot), (col64, q_bot)]
                    .into_iter()
                    .enumerate()
                {
                    let addr = if let Some(tiles) = out_tiles {
                        k.smem_base(addr_r, tiles[i])?
                    } else if i == 0 {
                        q_base
                    } else {
                        k.add_u32(addr_r, q_base, (i as u32) * TILE)?
                    };
                    k.tma_store_s2g(desc_o, [c, r, head, batch], addr)?;
                }
                k.bulk_commit_group()?;
                k.bulk_wait_group(0)
            })
        })
        .unwrap();

        let (_, p, l) = candidate.frames();
        let launch = read_launch(l).unwrap();
        let program = read_program(p).unwrap();
        let bytes = encode_ptx(&launch, &program).unwrap();
        assemble_without_spills(arch, &bytes);
    }
}
