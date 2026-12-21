//! Operand tags and register sequences. Fixed fragments have no count field.
use crate::wire::*;
use verikernel_model::ir::*;
use verikernel_model::launch::CmpOp;
use vstd::prelude::*;

verus! {

pub open spec fn special(v: SpecialReg, t: Seq<u8>) -> Seq<u8> {
    match v {
        SpecialReg::TidX => tag(0, t),
        SpecialReg::TidY => tag(1, t),
        SpecialReg::TidZ => tag(2, t),
        SpecialReg::LaneId => tag(3, t),
        SpecialReg::CtaIdX => tag(4, t),
        SpecialReg::CtaIdY => tag(5, t),
        SpecialReg::CtaIdZ => tag(6, t),
        SpecialReg::NCtaIdX => tag(7, t),
        SpecialReg::NCtaIdY => tag(8, t),
        SpecialReg::NCtaIdZ => tag(9, t),
    }
}

pub(super) fn put_special(out: &mut Vec<u8>, v: SpecialReg, Ghost(t): Ghost<Seq<u8>>) -> (r: Result<
    (),
    WireError,
>)
    ensures
        written(old(out)@, final(out)@, special(v, t), t, true, r.is_ok()),
{
    match v {
        SpecialReg::TidX => { put_tag(out, 0, Ghost(t)) },
        SpecialReg::TidY => { put_tag(out, 1, Ghost(t)) },
        SpecialReg::TidZ => { put_tag(out, 2, Ghost(t)) },
        SpecialReg::LaneId => { put_tag(out, 3, Ghost(t)) },
        SpecialReg::CtaIdX => { put_tag(out, 4, Ghost(t)) },
        SpecialReg::CtaIdY => { put_tag(out, 5, Ghost(t)) },
        SpecialReg::CtaIdZ => { put_tag(out, 6, Ghost(t)) },
        SpecialReg::NCtaIdX => { put_tag(out, 7, Ghost(t)) },
        SpecialReg::NCtaIdY => { put_tag(out, 8, Ghost(t)) },
        SpecialReg::NCtaIdZ => { put_tag(out, 9, Ghost(t)) },
    }
}

pub(super) fn get_special(s: &[u8]) -> (r: Result<(SpecialReg, &[u8]), WireError>)
    ensures
        r is Ok ==> s@ == special(r->Ok_0.0, r->Ok_0.1@),
        forall|v: SpecialReg, t: Seq<u8>| s@ == #[trigger] special(v, t) ==> decoded(r, v, t),
{
    let (b, s) = get_tag(s)?;
    match b {
        0 => { Ok((SpecialReg::TidX, s)) },
        1 => { Ok((SpecialReg::TidY, s)) },
        2 => { Ok((SpecialReg::TidZ, s)) },
        3 => { Ok((SpecialReg::LaneId, s)) },
        4 => { Ok((SpecialReg::CtaIdX, s)) },
        5 => { Ok((SpecialReg::CtaIdY, s)) },
        6 => { Ok((SpecialReg::CtaIdZ, s)) },
        7 => { Ok((SpecialReg::NCtaIdX, s)) },
        8 => { Ok((SpecialReg::NCtaIdY, s)) },
        9 => { Ok((SpecialReg::NCtaIdZ, s)) },
        _ => Err(WireError::InvalidTag),
    }
}

pub open spec fn cmp(v: CmpOp, t: Seq<u8>) -> Seq<u8> {
    match v {
        CmpOp::Eq => tag(0, t),
        CmpOp::Ne => tag(1, t),
        CmpOp::Lt => tag(2, t),
        CmpOp::Le => tag(3, t),
        CmpOp::Gt => tag(4, t),
        CmpOp::Ge => tag(5, t),
    }
}

pub(super) fn put_cmp(out: &mut Vec<u8>, v: CmpOp, Ghost(t): Ghost<Seq<u8>>) -> (r: Result<
    (),
    WireError,
>)
    ensures
        written(old(out)@, final(out)@, cmp(v, t), t, true, r.is_ok()),
{
    match v {
        CmpOp::Eq => { put_tag(out, 0, Ghost(t)) },
        CmpOp::Ne => { put_tag(out, 1, Ghost(t)) },
        CmpOp::Lt => { put_tag(out, 2, Ghost(t)) },
        CmpOp::Le => { put_tag(out, 3, Ghost(t)) },
        CmpOp::Gt => { put_tag(out, 4, Ghost(t)) },
        CmpOp::Ge => { put_tag(out, 5, Ghost(t)) },
    }
}

pub(super) fn get_cmp(s: &[u8]) -> (r: Result<(CmpOp, &[u8]), WireError>)
    ensures
        r is Ok ==> s@ == cmp(r->Ok_0.0, r->Ok_0.1@),
        forall|v: CmpOp, t: Seq<u8>| s@ == #[trigger] cmp(v, t) ==> decoded(r, v, t),
{
    let (b, s) = get_tag(s)?;
    match b {
        0 => { Ok((CmpOp::Eq, s)) },
        1 => { Ok((CmpOp::Ne, s)) },
        2 => { Ok((CmpOp::Lt, s)) },
        3 => { Ok((CmpOp::Le, s)) },
        4 => { Ok((CmpOp::Gt, s)) },
        5 => { Ok((CmpOp::Ge, s)) },
        _ => Err(WireError::InvalidTag),
    }
}

pub open spec fn mbar(v: MbarTarget, t: Seq<u8>) -> Seq<u8> {
    match v {
        MbarTarget::StaticRegion { region_id } => tag(0, word(region_id, t)),
        MbarTarget::AddrReg { addr } => tag(1, word(addr.id, t)),
    }
}

pub(super) fn put_mbar(out: &mut Vec<u8>, v: MbarTarget, Ghost(t): Ghost<Seq<u8>>) -> (r: Result<
    (),
    WireError,
>)
    ensures
        written(old(out)@, final(out)@, mbar(v, t), t, true, r.is_ok()),
{
    match v {
        MbarTarget::StaticRegion { region_id } => {
            put_tag(out, 0, Ghost(word(region_id, t)))?;
            put_word(out, region_id, Ghost(t))
        },
        MbarTarget::AddrReg { addr } => {
            put_tag(out, 1, Ghost(word(addr.id, t)))?;
            put_word(out, addr.id, Ghost(t))
        },
    }
}

pub(super) fn get_mbar(s: &[u8]) -> (r: Result<(MbarTarget, &[u8]), WireError>)
    ensures
        r is Ok ==> s@ == mbar(r->Ok_0.0, r->Ok_0.1@),
        forall|v: MbarTarget, t: Seq<u8>| s@ == #[trigger] mbar(v, t) ==> decoded(r, v, t),
{
    let (b, s) = get_tag(s)?;
    match b {
        0 => {
            let (region_id, s) = get_word(s)?;
            Ok((MbarTarget::StaticRegion { region_id }, s))
        },
        1 => {
            let (addr, s) = get_word(s)?;
            Ok((MbarTarget::AddrReg { addr: Reg32 { id: addr } }, s))
        },
        _ => Err(WireError::InvalidTag),
    }
}

pub open spec fn parity(v: ParityOperand, t: Seq<u8>) -> Seq<u8> {
    match v {
        ParityOperand::Imm { val } => tag(0, word(val, t)),
        ParityOperand::Reg { reg } => tag(1, word(reg.id, t)),
    }
}

pub(super) fn put_parity(out: &mut Vec<u8>, v: ParityOperand, Ghost(t): Ghost<Seq<u8>>) -> (r:
    Result<(), WireError>)
    ensures
        written(old(out)@, final(out)@, parity(v, t), t, true, r.is_ok()),
{
    match v {
        ParityOperand::Imm { val } => {
            put_tag(out, 0, Ghost(word(val, t)))?;
            put_word(out, val, Ghost(t))
        },
        ParityOperand::Reg { reg } => {
            put_tag(out, 1, Ghost(word(reg.id, t)))?;
            put_word(out, reg.id, Ghost(t))
        },
    }
}

pub(super) fn get_parity(s: &[u8]) -> (r: Result<(ParityOperand, &[u8]), WireError>)
    ensures
        r is Ok ==> s@ == parity(r->Ok_0.0, r->Ok_0.1@),
        forall|v: ParityOperand, t: Seq<u8>| s@ == #[trigger] parity(v, t) ==> decoded(r, v, t),
{
    let (b, s) = get_tag(s)?;
    match b {
        0 => {
            let (val, s) = get_word(s)?;
            Ok((ParityOperand::Imm { val }, s))
        },
        1 => {
            let (reg, s) = get_word(s)?;
            Ok((ParityOperand::Reg { reg: Reg32 { id: reg } }, s))
        },
        _ => Err(WireError::InvalidTag),
    }
}

pub open spec fn u32_operand(v: U32Operand, t: Seq<u8>) -> Seq<u8> {
    match v {
        U32Operand::Reg { reg } => tag(0, word(reg.id, t)),
        U32Operand::Imm { val } => tag(1, word(val, t)),
    }
}

pub(super) fn put_u32_operand(out: &mut Vec<u8>, v: U32Operand, Ghost(t): Ghost<Seq<u8>>) -> (r:
    Result<(), WireError>)
    ensures
        written(old(out)@, final(out)@, u32_operand(v, t), t, true, r.is_ok()),
{
    match v {
        U32Operand::Reg { reg } => {
            put_tag(out, 0, Ghost(word(reg.id, t)))?;
            put_word(out, reg.id, Ghost(t))
        },
        U32Operand::Imm { val } => {
            put_tag(out, 1, Ghost(word(val, t)))?;
            put_word(out, val, Ghost(t))
        },
    }
}

pub(super) fn get_u32_operand(s: &[u8]) -> (r: Result<(U32Operand, &[u8]), WireError>)
    ensures
        r is Ok ==> s@ == u32_operand(r->Ok_0.0, r->Ok_0.1@),
        forall|v: U32Operand, t: Seq<u8>| s@ == #[trigger] u32_operand(v, t) ==> decoded(r, v, t),
{
    let (b, s) = get_tag(s)?;
    match b {
        0 => {
            let (reg, s) = get_word(s)?;
            Ok((U32Operand::Reg { reg: Reg32 { id: reg } }, s))
        },
        1 => {
            let (val, s) = get_word(s)?;
            Ok((U32Operand::Imm { val }, s))
        },
        _ => Err(WireError::InvalidTag),
    }
}

pub open spec fn f32_operand(v: F32Operand, t: Seq<u8>) -> Seq<u8> {
    match v {
        F32Operand::Reg { reg } => tag(0, word(reg.id, t)),
        F32Operand::Bits { bits } => tag(1, word(bits, t)),
        F32Operand::Rounded { value: Constant::InvSqrt { n }, bits } => tag(
            2,
            word(n, word(bits, t)),
        ),
        F32Operand::Rounded { value: Constant::InvLog { n }, bits } => tag(
            3,
            word(n, word(bits, t)),
        ),
    }
}

pub(super) fn put_f32_operand(out: &mut Vec<u8>, v: F32Operand, Ghost(t): Ghost<Seq<u8>>) -> (r:
    Result<(), WireError>)
    ensures
        written(old(out)@, final(out)@, f32_operand(v, t), t, true, r.is_ok()),
{
    match v {
        F32Operand::Reg { reg } => {
            put_tag(out, 0, Ghost(word(reg.id, t)))?;
            put_word(out, reg.id, Ghost(t))
        },
        F32Operand::Bits { bits } => {
            put_tag(out, 1, Ghost(word(bits, t)))?;
            put_word(out, bits, Ghost(t))
        },
        F32Operand::Rounded { value, bits } => {
            let (tag, n) = match value {
                Constant::InvSqrt { n } => (2u8, n),
                Constant::InvLog { n } => (3u8, n),
            };
            put_tag(out, tag, Ghost(word(n, word(bits, t))))?;
            put_word(out, n, Ghost(word(bits, t)))?;
            put_word(out, bits, Ghost(t))
        },
    }
}

pub(super) fn get_f32_operand(s: &[u8]) -> (r: Result<(F32Operand, &[u8]), WireError>)
    ensures
        r is Ok ==> s@ == f32_operand(r->Ok_0.0, r->Ok_0.1@),
        forall|v: F32Operand, t: Seq<u8>| s@ == #[trigger] f32_operand(v, t) ==> decoded(r, v, t),
{
    let (b, s) = get_tag(s)?;
    match b {
        0 => {
            let (reg, s) = get_word(s)?;
            Ok((F32Operand::Reg { reg: RegF32 { id: reg } }, s))
        },
        1 => {
            let (bits, s) = get_word(s)?;
            Ok((F32Operand::Bits { bits }, s))
        },
        2 | 3 => {
            let (n, s) = get_word(s)?;
            let (bits, s) = get_word(s)?;
            let value = if b == 2 {
                Constant::InvSqrt { n }
            } else {
                Constant::InvLog { n }
            };
            Ok((F32Operand::Rounded { value, bits }, s))
        },
        _ => Err(WireError::InvalidTag),
    }
}

#[verifier::opaque]
pub open spec fn r2(v: [Reg32; 2], t: Seq<u8>) -> Seq<u8> {
    word(v[0].id, word(v[1].id, t))
}

pub(super) fn put_r2(out: &mut Vec<u8>, v: [Reg32; 2], Ghost(t): Ghost<Seq<u8>>) -> (r: Result<
    (),
    WireError,
>)
    ensures
        written(old(out)@, final(out)@, r2(v, t), t, true, r.is_ok()),
{
    proof {
        reveal(r2);
    }
    put_word(out, v[0].id, Ghost(word(v[1].id, t)))?;
    put_word(out, v[1].id, Ghost(t))
}

pub(super) fn get_r2(s: &[u8]) -> (r: Result<([Reg32; 2], &[u8]), WireError>)
    ensures
        r is Ok ==> s@ == r2(r->Ok_0.0, r->Ok_0.1@),
        forall|v: [Reg32; 2], t: Seq<u8>| s@ == #[trigger] r2(v, t) ==> decoded(r, v, t),
{
    proof {
        reveal(r2);
    }
    let ghost input = s@;
    let (id0, s) = get_word(s)?;
    let (id1, s) = get_word(s)?;
    let result = [Reg32 { id: id0 }, Reg32 { id: id1 }];
    assert forall|v: [Reg32; 2], t: Seq<u8>| input == #[trigger] r2(v, t) implies result == v by {
        assert(result =~= v);
    }
    Ok((result, s))
}

#[verifier::opaque]
pub open spec fn r4(v: [Reg32; 4], t: Seq<u8>) -> Seq<u8> {
    word(v[0].id, word(v[1].id, word(v[2].id, word(v[3].id, t))))
}

pub(super) fn put_r4(out: &mut Vec<u8>, v: [Reg32; 4], Ghost(t): Ghost<Seq<u8>>) -> (r: Result<
    (),
    WireError,
>)
    ensures
        written(old(out)@, final(out)@, r4(v, t), t, true, r.is_ok()),
{
    proof {
        reveal(r4);
    }
    put_word(out, v[0].id, Ghost(word(v[1].id, word(v[2].id, word(v[3].id, t)))))?;
    put_word(out, v[1].id, Ghost(word(v[2].id, word(v[3].id, t))))?;
    put_word(out, v[2].id, Ghost(word(v[3].id, t)))?;
    put_word(out, v[3].id, Ghost(t))
}

pub(super) fn get_r4(s: &[u8]) -> (r: Result<([Reg32; 4], &[u8]), WireError>)
    ensures
        r is Ok ==> s@ == r4(r->Ok_0.0, r->Ok_0.1@),
        forall|v: [Reg32; 4], t: Seq<u8>| s@ == #[trigger] r4(v, t) ==> decoded(r, v, t),
{
    proof {
        reveal(r4);
    }
    let ghost input = s@;
    let (id0, s) = get_word(s)?;
    let (id1, s) = get_word(s)?;
    let (id2, s) = get_word(s)?;
    let (id3, s) = get_word(s)?;
    let result = [Reg32 { id: id0 }, Reg32 { id: id1 }, Reg32 { id: id2 }, Reg32 { id: id3 }];
    assert forall|v: [Reg32; 4], t: Seq<u8>| input == #[trigger] r4(v, t) implies result == v by {
        assert(result =~= v);
    }
    Ok((result, s))
}

#[verifier::opaque]
pub open spec fn f4(v: [RegF32; 4], t: Seq<u8>) -> Seq<u8> {
    word(v[0].id, word(v[1].id, word(v[2].id, word(v[3].id, t))))
}

pub(super) fn put_f4(out: &mut Vec<u8>, v: [RegF32; 4], Ghost(t): Ghost<Seq<u8>>) -> (r: Result<
    (),
    WireError,
>)
    ensures
        written(old(out)@, final(out)@, f4(v, t), t, true, r.is_ok()),
{
    proof {
        reveal(f4);
    }
    put_word(out, v[0].id, Ghost(word(v[1].id, word(v[2].id, word(v[3].id, t)))))?;
    put_word(out, v[1].id, Ghost(word(v[2].id, word(v[3].id, t))))?;
    put_word(out, v[2].id, Ghost(word(v[3].id, t)))?;
    put_word(out, v[3].id, Ghost(t))
}

pub(super) fn get_f4(s: &[u8]) -> (r: Result<([RegF32; 4], &[u8]), WireError>)
    ensures
        r is Ok ==> s@ == f4(r->Ok_0.0, r->Ok_0.1@),
        forall|v: [RegF32; 4], t: Seq<u8>| s@ == #[trigger] f4(v, t) ==> decoded(r, v, t),
{
    proof {
        reveal(f4);
    }
    let ghost input = s@;
    let (id0, s) = get_word(s)?;
    let (id1, s) = get_word(s)?;
    let (id2, s) = get_word(s)?;
    let (id3, s) = get_word(s)?;
    let result = [RegF32 { id: id0 }, RegF32 { id: id1 }, RegF32 { id: id2 }, RegF32 { id: id3 }];
    assert forall|v: [RegF32; 4], t: Seq<u8>| input == #[trigger] f4(v, t) implies result == v by {
        assert(result =~= v);
    }
    Ok((result, s))
}

#[verifier::opaque]
pub open spec fn regs(v: Seq<Reg32>, t: Seq<u8>) -> Seq<u8> {
    word(v.len() as u32, items(v, |x: Reg32, t: Seq<u8>| word(x.id, t), t))
}

pub(super) fn put_regs(out: &mut Vec<u8>, v: &[Reg32], Ghost(t): Ghost<Seq<u8>>) -> (r: Result<
    (),
    WireError,
>)
    ensures
        written(old(out)@, final(out)@, regs(v@, t), t, v@.len() <= MAX_BYTES, r.is_ok()),
{
    proof {
        reveal(regs);
    }
    let ghost f = |x: Reg32, t: Seq<u8>| word(x.id, t);
    put_count(out, v.len(), Ghost(items(v@, f, t)))?;
    let mut i = 0;
    assert(v@.skip(0) =~= v@);
    while i < v.len()
        invariant
            f == (|x: Reg32, t: Seq<u8>| word(x.id, t)),
            i <= v.len() <= MAX_BYTES,
            out@.len() <= MAX_BYTES,
            old(out)@ + regs(v@, t) == out@ + items(v@.skip(i as int), f, t),
        decreases v.len() - i,
    {
        proof {
            next_item(v@, i as int, f, t);
        }
        put_word(out, v[i].id, Ghost(items(v@.skip(i + 1), f, t)))?;
        i += 1;
    }
    Ok(())
}

pub(super) fn get_regs(s: &[u8]) -> (r: Result<(Vec<Reg32>, &[u8]), WireError>)
    ensures
        r is Ok ==> r->Ok_0.0@.len() <= MAX_BYTES && s@ == regs(r->Ok_0.0@, r->Ok_0.1@),
        forall|v: Seq<Reg32>, t: Seq<u8>|
            v.len() <= MAX_BYTES && s@ == #[trigger] regs(v, t) ==> r is Ok && v == r->Ok_0.0@
                && r->Ok_0.1@ == t,
{
    proof {
        reveal(regs);
    }
    let ghost f = |x: Reg32, t: Seq<u8>| word(x.id, t);
    let (n, body) = get_count(s)?;
    let mut rest = body;
    let mut out = Vec::<Reg32>::new();
    assert forall|v: Seq<Reg32>| #[trigger] v.skip(0) == v by {
        assert(v.skip(0) =~= v);
    }
    while out.len() < n
        invariant
            f == (|x: Reg32, t: Seq<u8>| word(x.id, t)),
            out@.len() <= n <= MAX_BYTES,
            s@ == word(n as u32, body@),
            body@ == items(out@, f, rest@),
            forall|v: Seq<Reg32>, t: Seq<u8>|
                v.len() <= MAX_BYTES && s@ == #[trigger] regs(v, t) ==> {
                    &&& v.len() == n
                    &&& rest@ == items(v.skip(out@.len() as int), f, t)
                    &&& forall|j: int| 0 <= j < out@.len() ==> v[j] == out@[j]
                },
        decreases n - out.len(),
    {
        let ghost prev = out@;
        assert forall|v: Seq<Reg32>, t: Seq<u8>|
            v.len() <= MAX_BYTES && s@ == #[trigger] regs(v, t) implies rest@ == word(
            v[prev.len() as int].id,
            items(v.skip(prev.len() as int + 1), f, t),
        ) by {
            next_item(v, prev.len() as int, f, t);
        }
        let (id, tail) = get_word(rest)?;
        let x = Reg32 { id };
        proof {
            push_item(prev, x, f, tail@);
        }
        out.push(x);
        rest = tail;
    }
    assert forall|v: Seq<Reg32>, t: Seq<u8>|
        v.len() <= MAX_BYTES && s@ == #[trigger] regs(v, t) implies v == out@ && rest@ == t by {
        assert(v =~= out@);
    }
    Ok((out, rest))
}

#[verifier::opaque]
pub open spec fn floats(v: Seq<RegF32>, t: Seq<u8>) -> Seq<u8> {
    word(v.len() as u32, items(v, |x: RegF32, t: Seq<u8>| word(x.id, t), t))
}

pub(super) fn put_floats(out: &mut Vec<u8>, v: &[RegF32], Ghost(t): Ghost<Seq<u8>>) -> (r: Result<
    (),
    WireError,
>)
    ensures
        written(old(out)@, final(out)@, floats(v@, t), t, v@.len() <= MAX_BYTES, r.is_ok()),
{
    proof {
        reveal(floats);
    }
    let ghost f = |x: RegF32, t: Seq<u8>| word(x.id, t);
    put_count(out, v.len(), Ghost(items(v@, f, t)))?;
    let mut i = 0;
    assert(v@.skip(0) =~= v@);
    while i < v.len()
        invariant
            f == (|x: RegF32, t: Seq<u8>| word(x.id, t)),
            i <= v.len() <= MAX_BYTES,
            out@.len() <= MAX_BYTES,
            old(out)@ + floats(v@, t) == out@ + items(v@.skip(i as int), f, t),
        decreases v.len() - i,
    {
        proof {
            next_item(v@, i as int, f, t);
        }
        put_word(out, v[i].id, Ghost(items(v@.skip(i + 1), f, t)))?;
        i += 1;
    }
    Ok(())
}

pub(super) fn get_floats(s: &[u8]) -> (r: Result<(Vec<RegF32>, &[u8]), WireError>)
    ensures
        r is Ok ==> r->Ok_0.0@.len() <= MAX_BYTES && s@ == floats(r->Ok_0.0@, r->Ok_0.1@),
        forall|v: Seq<RegF32>, t: Seq<u8>|
            v.len() <= MAX_BYTES && s@ == #[trigger] floats(v, t) ==> r is Ok && v == r->Ok_0.0@
                && r->Ok_0.1@ == t,
{
    proof {
        reveal(floats);
    }
    let ghost f = |x: RegF32, t: Seq<u8>| word(x.id, t);
    let (n, body) = get_count(s)?;
    let mut rest = body;
    let mut out = Vec::<RegF32>::new();
    assert forall|v: Seq<RegF32>| #[trigger] v.skip(0) == v by {
        assert(v.skip(0) =~= v);
    }
    while out.len() < n
        invariant
            f == (|x: RegF32, t: Seq<u8>| word(x.id, t)),
            out@.len() <= n <= MAX_BYTES,
            s@ == word(n as u32, body@),
            body@ == items(out@, f, rest@),
            forall|v: Seq<RegF32>, t: Seq<u8>|
                v.len() <= MAX_BYTES && s@ == #[trigger] floats(v, t) ==> {
                    &&& v.len() == n
                    &&& rest@ == items(v.skip(out@.len() as int), f, t)
                    &&& forall|j: int| 0 <= j < out@.len() ==> v[j] == out@[j]
                },
        decreases n - out.len(),
    {
        let ghost prev = out@;
        assert forall|v: Seq<RegF32>, t: Seq<u8>|
            v.len() <= MAX_BYTES && s@ == #[trigger] floats(v, t) implies rest@ == word(
            v[prev.len() as int].id,
            items(v.skip(prev.len() as int + 1), f, t),
        ) by {
            next_item(v, prev.len() as int, f, t);
        }
        let (id, tail) = get_word(rest)?;
        let x = RegF32 { id };
        proof {
            push_item(prev, x, f, tail@);
        }
        out.push(x);
        rest = tail;
    }
    assert forall|v: Seq<RegF32>, t: Seq<u8>|
        v.len() <= MAX_BYTES && s@ == #[trigger] floats(v, t) implies v == out@ && rest@ == t by {
        assert(v =~= out@);
    }
    Ok((out, rest))
}

} // verus!
