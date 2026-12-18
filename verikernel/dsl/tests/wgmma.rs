#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

use verikernel::{
    Error, Kernel, Launch, Reg32, Reg64, RegF32, Result, SpecialReg, Submission, TargetArch,
    WgmmaAcc::{InPlace, New},
    build,
};
use verikernel_format::{encode_ptx, read_launch, read_program};
use verikernel_model::ir::{KernelInst, KernelStmt};
use verimath::{Contract, Real, Tensor, Value, function};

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
