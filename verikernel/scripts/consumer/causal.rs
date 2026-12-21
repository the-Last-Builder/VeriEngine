//! Offline structural controls, independent of the checked artifact path.
use verikernel::{
    CmpOp, Constant, Def, Kernel, Launch, Reg32, Reg64, RegF32, Result, Source, SpecialReg,
    Submission, TargetArch, build,
};
use verikernel_check::{Verdict, verify};
use verikernel_format::{emit::lower_and_encode_ptx, read_launch, read_program};
use verimath::{Input, Output, Port, Real};

const WIDTH: u32 = 128;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Case {
    Causal,
    WrongGroup,
    SwapAdjacentV,
    OmitDiagonalMask,
    OmitHalfDot,
    SkipLastTile,
}

fn word<'k>(k: &mut Kernel<'k>, n: u32) -> Result<Def<'k, Reg32>> {
    let r = k.r()?;
    k.mov_u32(r, n)
}

fn float<'k>(k: &mut Kernel<'k>, bits: u32) -> Result<Def<'k, RegF32>> {
    let f = k.f32()?;
    k.mov_f32(f, bits)
}

fn row_address<'k>(
    k: &mut Kernel<'k>,
    base: Def<'k, Reg64>,
    row: Def<'k, Reg32>,
) -> Result<Def<'k, Reg64>> {
    let bytes = k.rd()?;
    let offset = k.mul_wide_u32(bytes, row, 2 * WIDTH)?;
    k.add_u64(bytes, base, offset)
}

fn load<'k>(
    k: &mut Kernel<'k>,
    row: Def<'k, Reg64>,
    offset: Def<'k, Reg64>,
) -> Result<Def<'k, RegF32>> {
    let (addr, value) = (k.rd()?, k.f32()?);
    let addr = k.add_u64(addr, row, offset)?;
    k.ld_global_bf16_to_f32(value, addr)
}

fn scaled_dot<'k>(
    k: &mut Kernel<'k>,
    query: Def<'k, Reg64>,
    key: Def<'k, Reg64>,
    width: Def<'k, Reg32>,
) -> Result<Def<'k, RegF32>> {
    let d = word(k, 0)?;
    let zero = float(k, 0)?;
    let (_, ([], [dot])) = k.while_lt_u32(d, width, 1, ([], [zero]), |k, d, ([], [acc])| {
        let bytes = k.rd()?;
        let offset = k.mul_wide_u32(bytes, d, 2)?;
        let q = load(k, query, offset)?;
        let key = load(k, key, offset)?;
        Ok(([], [k.fma_rn_f32(acc.reg(), q, key, acc)?]))
    })?;
    k.mul_rn_f32(
        dot.reg(),
        dot,
        Source::Rounded {
            value: Constant::InvSqrt { n: WIDTH },
            bits: 0x3db5_04f3,
        },
    )
}

fn row<'k>(
    k: &mut Kernel<'k>,
    sequence: u32,
    kv_heads: u32,
    case: Case,
    [q, keys, values]: [Port<'k, Input, Real, 1>; 3],
    out: Port<'k, Output, Real, 1>,
) -> Result<Def<'k, RegF32>> {
    let (q_ptr, k_ptr, v_ptr, o_ptr) = (k.rd()?, k.rd()?, k.rd()?, k.rd()?);
    let q = k.ld_param_u64(q_ptr, q)?;
    let keys = k.ld_param_u64(k_ptr, keys)?;
    let values = k.ld_param_u64(v_ptr, values)?;
    let out = k.ld_param_u64(o_ptr, out)?;

    // CTAs interleave heads; all four buffers are head-major.
    let (cta, tid, head, i, group, query) = (k.r()?, k.r()?, k.r()?, k.r()?, k.r()?, k.r()?);
    let cta = k.read_special(cta, SpecialReg::CtaIdX)?;
    let tid = k.read_special(tid, SpecialReg::TidX)?;
    let head = k.and_b32(head, cta, 3)?;
    let i = k.shr_u32(i, cta, 2)?;
    let shift = if case == Case::WrongGroup {
        2
    } else {
        (4 / kv_heads).ilog2()
    };
    let group = k.shr_u32(group, head, shift)?;
    let query = k.mad_lo_u32(query, head, sequence, i)?;
    let q = row_address(k, q, query)?;
    let out = row_address(k, out, query)?;
    let component = k.rd()?;
    let component = k.mul_wide_u32(component, tid, 2)?;
    let out = k.add_u64(o_ptr, out, component)?;

    let last = if case == Case::OmitDiagonalMask {
        // Allow the entire 64-key diagonal tile, even for query zero.
        let tile = k.r()?;
        let first = k.and_b32(tile, i, !63u32)?;
        k.add_u32(tile, first, 63)?
    } else {
        i
    };
    let width = word(
        k,
        if case == Case::OmitHalfDot {
            WIDTH / 2
        } else {
            WIDTH
        },
    )?;
    let end = word(
        k,
        if case == Case::SkipLastTile {
            sequence - 64
        } else {
            sequence
        },
    )?;
    let score = |k: &mut Kernel<'k>, j: Def<'k, Reg32>| -> Result<_> {
        let (row, mask) = (k.r()?, k.pred()?);
        let row = k.mad_lo_u32(row, group, sequence, j)?;
        let key = row_address(k, keys, row)?;
        let scaled = scaled_dot(k, q, key, width)?;
        let masked = k.setp_u32(mask, CmpOp::Gt, j, last)?;
        Ok((row, scaled, masked))
    };

    let start = word(k, 0)?;
    let sentinel = float(k, 0xc180_0000)?; // -16, below -128/sqrt(128)
    let (_, ([], [max])) =
        k.while_lt_u32(start, end, 1, ([], [sentinel]), |k, j, ([], [max])| {
            let (_, x, masked) = score(k, j)?;
            let present = k.selp_f32(x.reg(), max, x, masked)?;
            Ok(([], [k.max_f32(max.reg(), max, present)?]))
        })?;

    let start = word(k, 0)?;
    let sums = ([], [float(k, 0)?, float(k, 0)?]);
    let (_, ([], [num, mass])) =
        k.while_lt_u32(start, end, 1, sums, |k, j, ([], [num, mass])| {
            let (row, x, masked) = score(k, j)?;
            let row = if case == Case::SwapAdjacentV {
                k.xor_b32(row.reg(), row, 1)?
            } else {
                row
            };
            // V is read even for masked keys. Only the common weight is zeroed.
            let value_row = row_address(k, values, row)?;
            let v = load(k, value_row, component)?;
            let present = k.selp_f32(x.reg(), max, x, masked)?;
            let centered = k.sub_rn_f32(x.reg(), present, max)?;
            let base_two = k.mul_rn_f32(
                x.reg(),
                centered,
                Source::Rounded {
                    value: Constant::InvLog { n: 2 },
                    bits: 0x3fb8_aa3b,
                },
            )?;
            let exp = k.ex2_approx_ftz_f32(x.reg(), base_two)?;
            let w = k.selp_f32(x.reg(), 0, exp, masked)?;
            let num = k.fma_rn_f32(num.reg(), w, v, num)?;
            let mass = k.add_rn_f32(mass.reg(), mass, w)?;
            Ok(([], [num, mass]))
        })?;
    let inverse = k.rcp_approx_ftz_f32(mass.reg(), mass)?;
    let result = k.mul_rn_f32(num.reg(), num, inverse)?;
    k.st_global_f32_as_bf16(out, result)?;
    Ok(result)
}

fn observe(candidate: &Submission, name: &str, case: Case) {
    let (s, p, l) = candidate.frames();
    for hints in [None, Some(&candidate.hints())] {
        let guided = hints.is_some();
        match verify(s, p, l, hints).verdict {
            Verdict::Invalid(e) => panic!("{name} {case:?} invalid: {e:?}"),
            Verdict::Pass(_) => {
                assert_eq!(case, Case::Causal, "{name} guided={guided}: twin passed");
                println!("{name} {case:?} guided={guided}: Pass");
            }
            Verdict::Fail(w) => {
                assert_ne!(case, Case::Causal, "{name} guided={guided}: {w:?}");
                println!("{name} {case:?} guided={guided}: Fail({w:?})");
            }
            Verdict::Inconclusive(r) => {
                println!("{name} {case:?} guided={guided}: Inconclusive({r:?})")
            }
        }
    }
}

fn controls(sequence: u32, kv_heads: u32, submit: impl Fn(Launch<'_>, Case) -> Submission) {
    for (target, arch) in [
        (TargetArch::Sm90, "sm_90"),
        (TargetArch::Sm90a, "sm_90a"),
        (TargetArch::Sm120, "sm_120"),
        (TargetArch::Sm120a, "sm_120a"),
    ] {
        let name = format!("s{sequence}_kv{kv_heads}.{arch}");
        let launch = Launch {
            entry: "causal_gqa",
            target,
            grid: [4 * u64::from(sequence), 1, 1],
            block: [WIDTH, 1, 1],
        };
        let candidate = submit(launch, Case::Causal);
        observe(&candidate, &name, Case::Causal);
        let (s, p, l) = candidate.frames();
        let (_, bytes) =
            lower_and_encode_ptx(&read_launch(l).unwrap(), &read_program(p).unwrap()).unwrap();
        std::fs::write(format!("unverified-causal/{name}.ptx"), bytes).unwrap();
        for case in [
            Case::WrongGroup,
            Case::SwapAdjacentV,
            Case::OmitDiagonalMask,
            Case::OmitHalfDot,
            Case::SkipLastTile,
        ] {
            if case == Case::WrongGroup && kv_heads == 1 {
                continue;
            }
            let twin = submit(launch, case);
            let (spec, program, launch) = twin.frames();
            assert_eq!((spec, launch), (s, l));
            assert_ne!(program, p);
            observe(&twin, &name, case);
        }
    }
}

pub(super) fn assemble_controls() {
    // Each reference has its own generated port types. Share only the physical schedule.
    macro_rules! shape {
        ($reference:ident, $sequence:literal, $kv:literal) => {{
            let spec = attention::$reference::freeze().unwrap();
            controls($sequence, $kv, |launch, case| {
                build(&spec, launch, |k, op| {
                    let p = op.ports();
                    let result = row(k, $sequence, $kv, case, [p.q, p.k, p.v], p.o)?;
                    // A scalar suggestion for coordinate zero, not a grid relation.
                    k.hint(result).represents(op.math().o, [0]);
                    Ok(())
                })
                .unwrap()
            });
        }};
    }
    shape!(s128_kv1, 128, 1);
    shape!(s128_kv2, 128, 2);
    shape!(s384_kv1, 384, 1);
    shape!(s384_kv2, 384, 2);
}
