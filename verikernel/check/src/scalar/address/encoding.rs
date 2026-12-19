//! A shared byte address stays relative through the issuing thread's actual
//! shift, mask, widen and OR. No placement, register number or site is fixed.
use super::*;
use crate::model_proofs::operational::core::*;
use verikernel_model::launch::placement::descriptor::*;
use verikernel_model::launch::placement::*;

verus! {

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum Field {
    Masked,
    Shifted,
    Start,
}

pub(super) open spec fn bits_at(addr: int, field: Field) -> int {
    match field {
        Field::Masked => addr % 262144,
        Field::Shifted => addr / 16,
        Field::Start => (addr % 262144) / 16,
    }
}

fn project(l: &CoreLaunch, bank: &mut AddrBank, inst: &KernelInst) -> (ok: bool)
    ensures
        ok ==> shared::transfer(l, old(bank), final(bank), *inst),
        !ok ==> *final(bank) == *old(bank),
{
    hide(binding);
    hide(placement::admissible);
    let (dst, src, shift) = match inst {
        KernelInst::ShrU32 { dst_r, src_r, shift: 4 } => (*dst_r, *src_r, true),
        KernelInst::AndB32 { dst_r, src_r, .. } => (*dst_r, *src_r, false),
        _ => return false,
    };
    let (region, offset, field) = match slot(bank, src) {
        Some(Slot::Shared { region, offset }) => {
            if offset >= 262144 || offset % 16 != 0 {
                return false;
            }
            if shift {
                (region, offset, Field::Shifted)
            } else if matches!(inst, KernelInst::AndB32 { mask: 262143, .. }) {
                (region, offset, Field::Masked)
            } else {
                return false;
            }
        },
        Some(Slot::Encoded { region, offset, field: Field::Masked }) if shift => {
            (region, offset, Field::Start)
        },
        Some(
            Slot::Encoded { region, offset, field: Field::Shifted },
        ) if matches!(inst,
            KernelInst::AndB32 { mask: 16383, .. }) => (
            region,
            offset,
            Field::Start,
        ),
        _ => return false,
    };
    if !write_r(bank, dst, Slot::Encoded { region, offset, field }) {
        return false;
    }
    proof {
        assert forall|s: &OpSpec, p: Placement, ctx: ThreadContext, pre: ThreadState| #[trigger]
            placed(s, l, p, old(bank), ctx, pre) && placement::admissible(l, p) implies {
            let x = binding(l, p, region)->Some_0.base + offset;
            let t = spec_set_r(pre, dst.id, bits_at(x, field));
            &&& spec_exec_inst(*inst, ctx, pre) == Ok(t)
            &&& placed(s, l, p, bank, ctx, t)
        } by {
            let x = binding(l, p, region)->Some_0.base + offset;
            assert(x < 4294967296);
            bits::lemma_start(x as u32);
        }
    }
    true
}

/// An OR that cannot write any start bit commutes with every legal relocation.
proof fn lemma_or(base: u32, relative: u64, mask: u64)
    requires
        mask % 16384 == 0,
    ensures
        0 <= placed_word(base, relative as int) < 18446744073709551616,
        (placed_word(base, relative as int) as u64 | mask) as int == placed_word(
            base,
            (relative | mask) as int,
        ),
{
    let x = placed_word(base, relative as int);
    assert(0 <= x < 18446744073709551616);
    let a = x as u64;
    assert(a / 16384 == relative / 16384);
    assert((a | mask) / 16384 == (relative | mask) / 16384) by (bit_vector)
        requires
            a / 16384 == relative / 16384,
    ;
    assert((a | mask) % 16384 == a % 16384) by (bit_vector)
        requires
            mask % 16384 == 0,
    ;
    assert((relative | mask) % 16384 == relative % 16384) by (bit_vector)
        requires
            mask % 16384 == 0,
    ;
}

/// A wide descriptor write preserves every unrelated binding. Prove this
/// frame independently of the instruction that produced the relative bits.
proof fn lemma_store(
    s: &OpSpec,
    l: &CoreLaunch,
    p: Placement,
    before: &AddrBank,
    after: &AddrBank,
    ctx: ThreadContext,
    pre: ThreadState,
    dst: Reg64,
    region: u32,
    relative: u64,
)
    requires
        placed(s, l, p, before, ctx, pre),
        binding(l, p, region) is Some,
        dst.id < before.rd@.len(),
        after.r@ == before.r@,
        after.p@ == before.p@,
        after.rd@ == before.rd@.update(dst.id as int, Some(Wide::Descriptor { region, relative })),
    ensures
        placed(
            s,
            l,
            p,
            after,
            ctx,
            spec_set_rd(
                pre,
                dst.id,
                placed_word(binding(l, p, region)->Some_0.base, relative as int),
            ),
        ),
{
    hide(binding);
    hide(placed_word);
}

pub(super) fn step(l: &CoreLaunch, bank: &mut AddrBank, inst: &KernelInst) -> (ok: bool)
    ensures
        ok ==> shared::transfer(l, old(bank), final(bank), *inst),
        !ok ==> *final(bank) == *old(bank),
{
    hide(binding);
    hide(placement::admissible);
    let (dst, region, relative) = match inst {
        KernelInst::CvtU64U32 { dst_rd, src_r } => {
            let Some(Slot::Encoded { region, offset, field: Field::Start }) = slot(
                bank,
                *src_r,
            ) else { return false };
            (*dst_rd, region, (offset / 16) as u64)
        },
        KernelInst::OrB64Imm { dst_rd, src_rd, imm64 } => {
            if src_rd.id as usize >= bank.rd.len() || *imm64 % 16384 != 0 {
                return false;
            }
            let Some(Wide::Descriptor { region, relative }) = bank.rd[src_rd.id as usize] else {
                return false
            };
            (*dst_rd, region, relative | *imm64)
        },
        _ => return project(l, bank, inst),
    };
    if dst.id as usize >= bank.rd.len() {
        return false;
    }
    bank.rd.set(dst.id as usize, Some(Wide::Descriptor { region, relative }));
    proof {
        assert forall|s: &OpSpec, p: Placement, ctx: ThreadContext, pre: ThreadState| #[trigger]
            placed(s, l, p, old(bank), ctx, pre) && placement::admissible(l, p) implies {
            let base = binding(l, p, region)->Some_0.base;
            let t = spec_set_rd(pre, dst.id, placed_word(base, relative as int));
            &&& spec_exec_inst(*inst, ctx, pre) == Ok(t)
            &&& placed(s, l, p, bank, ctx, t)
        } by {
            let base = binding(l, p, region)->Some_0.base;
            if let KernelInst::OrB64Imm { src_rd, imm64, .. } = *inst {
                let w = old(bank).rd@[src_rd.id as int]->Some_0->Descriptor_relative;
                lemma_or(base, w, imm64);
                lemma_exec_or_b64_imm(
                    ctx,
                    pre,
                    dst,
                    src_rd,
                    placed_word(base, w as int) as u64,
                    imm64,
                );
            }
            lemma_store(s, l, p, old(bank), bank, ctx, pre, dst, region, relative);
        }
    }
    true
}

} // verus!
