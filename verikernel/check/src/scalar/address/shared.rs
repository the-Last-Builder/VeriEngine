//! Shared symbols are relative until the caller supplies a placement. Installs
//! reflect an already committed write; only `step` evaluates an instruction.
use super::*;
use crate::model_proofs::launch_placement::placement::*;
use verikernel_format::emit::find_shared_decl;
use verikernel_model::launch::placement::*;
use verikernel_model::launch::SharedElemKind;

verus! {

spec fn inside(l: &CoreLaunch, region: u32, offset: u32) -> bool {
    exists|i: int| #[trigger]
        names(l.shared_regions@, region, i) && offset < l.shared_regions@[i].count
}

fn in_bounds(l: &CoreLaunch, region: u32, offset: u32, width: u32) -> (ok: bool)
    ensures
        ok ==> inside(l, region, offset),
        ok ==> exists|i: int| #[trigger]
            names(l.shared_regions@, region, i) && offset + width <= l.shared_regions@[i].count,
{
    let Some(d) = find_shared_decl(l, region) else { return false };
    if d.is_extern || !matches!(d.elem_kind, SharedElemKind::B8) || d.elem_bytes != 1
        || d.align_bytes != 16 || width == 0 || offset as u64 + width as u64 > d.count as u64 {
        return false;
    }
    proof {
        let i = choose|i: int|
            0 <= i < l.shared_regions@.len() && #[trigger] l.shared_regions@[i] == *d;
        assert(names(l.shared_regions@, region, i));
    }
    true
}

proof fn lemma_inside(l: &CoreLaunch, p: Placement, region: u32, offset: u32) -> (i: int)
    requires
        admissible(l, p),
        inside(l, region, offset),
    ensures
        names(l.shared_regions@, region, i),
        ({
            let r = binding(l, p, region);
            &&& r is Some
            &&& r->Some_0.base == p.origin + p.offsets[i]
            &&& offset < r->Some_0.bytes
            &&& r->Some_0.base + offset < 4294967296
        }),
{
    let i = choose|i: int| #[trigger]
        names(l.shared_regions@, region, i) && offset < l.shared_regions@[i].count;
    crate::model_proofs::launch_placement::placement::lemma_binding(l, p, i);
    i
}

spec fn written(before: &AddrBank, after: &AddrBank, dst: Reg32, w: Slot) -> bool {
    &&& dst.id < before.r@.len()
    &&& after.r@ == before.r@.update(dst.id as int, Some(w))
    &&& after.rd == before.rd && after.p == before.p
}

pub closed spec fn base_write(
    l: &CoreLaunch,
    before: &AddrBank,
    after: &AddrBank,
    dst: Reg32,
    region: u32,
) -> bool {
    inside(l, region, 0) && written(before, after, dst, Slot::Shared { region, offset: 0 })
}

/// Mirror the destination of `SmemBase`. A region ID is not a table index.
pub fn install_base(l: &CoreLaunch, bank: &mut AddrBank, dst: Reg32, region: u32) -> (ok: bool)
    ensures
        ok ==> base_write(l, old(bank), final(bank), dst, region),
        !ok ==> *final(bank) == *old(bank),
{
    in_bounds(l, region, 0, 1) && write_r(bank, dst, Slot::Shared { region, offset: 0 })
}

pub proof fn lemma_base(
    s: &OpSpec,
    l: &CoreLaunch,
    p: Placement,
    before: &AddrBank,
    after: &AddrBank,
    ctx: ThreadContext,
    pre: ThreadState,
    dst: Reg32,
    region: u32,
) -> (i: int)
    requires
        admissible(l, p),
        placed(s, l, p, before, ctx, pre),
        base_write(l, before, after, dst, region),
    ensures
        names(l.shared_regions@, region, i),
        dst.id < pre.r.len(),
        binding(l, p, region) is Some,
        binding(l, p, region)->Some_0.base == p.origin + p.offsets[i],
        placed(s, l, p, after, ctx, spec_set_r(pre, dst.id, p.origin + p.offsets[i])),
{
    lemma_inside(l, p, region, 0)
}

pub closed spec fn spec_r_len(bank: &AddrBank) -> nat {
    bank.r@.len()
}

/// Preflight all destinations of a multi-register write before changing any tag.
pub fn r_len(bank: &AddrBank) -> (n: usize)
    ensures
        n == spec_r_len(bank),
{
    bank.r.len()
}

pub closed spec fn packed_write(before: &AddrBank, after: &AddrBank, dst: Reg32) -> bool {
    written(before, after, dst, Slot::Packed)
}

/// Invalidate any prior integer or address without materializing the packed bits.
pub fn install_packed(bank: &mut AddrBank, dst: Reg32) -> (ok: bool)
    ensures
        ok == (dst.id < spec_r_len(old(bank))),
        spec_r_len(final(bank)) == spec_r_len(old(bank)),
        ok ==> packed_write(old(bank), final(bank), dst),
        !ok ==> *final(bank) == *old(bank),
{
    write_r(bank, dst, Slot::Packed)
}

pub proof fn lemma_packed(
    s: &OpSpec,
    l: &CoreLaunch,
    p: Placement,
    before: &AddrBank,
    after: &AddrBank,
    ctx: ThreadContext,
    pre: ThreadState,
    dst: Reg32,
    bits: int,
)
    requires
        placed(s, l, p, before, ctx, pre),
        packed_write(before, after, dst),
    ensures
        dst.id < pre.r.len(),
        placed(s, l, p, after, ctx, spec_set_r(pre, dst.id, bits)),
{
}

pub closed spec fn resolves(bank: &AddrBank, reg: Reg32, region: u32, offset: u32) -> bool {
    reg.id < bank.r@.len() && bank.r@[reg.id as int] == Some(Slot::Shared { region, offset })
}

/// Resolve a nonempty byte span inside one declaration. The instruction owns alignment.
pub fn relative(l: &CoreLaunch, bank: &AddrBank, reg: Reg32, width: u32) -> (out: Option<
    (u32, u32),
>)
    ensures
        out is Some ==> resolves(bank, reg, out->Some_0.0, out->Some_0.1),
        out is Some ==> exists|i: int| #[trigger]
            names(l.shared_regions@, out->Some_0.0, i) && out->Some_0.1 + width
                <= l.shared_regions@[i].count,
{
    match slot(bank, reg) {
        Some(Slot::Shared { region, offset }) if in_bounds(l, region, offset, width) => Some(
            (region, offset),
        ),
        _ => None,
    }
}

pub proof fn lemma_relative(
    s: &OpSpec,
    l: &CoreLaunch,
    p: Placement,
    bank: &AddrBank,
    ctx: ThreadContext,
    pre: ThreadState,
    reg: Reg32,
    region: u32,
    offset: u32,
)
    requires
        placed(s, l, p, bank, ctx, pre),
        resolves(bank, reg, region, offset),
    ensures
        ({
            let r = binding(l, p, region);
            &&& r is Some
            &&& offset < r->Some_0.bytes
            &&& r->Some_0.base + offset < 4294967296
            &&& spec_current_r(pre, reg) == Ok(r->Some_0.base + offset)
        }),
{
}

pub open spec fn transfer(
    l: &CoreLaunch,
    before: &AddrBank,
    after: &AddrBank,
    inst: KernelInst,
) -> bool {
    &&& (inst is MovU32 || inst is AddU32 || inst is MadLoU32 || inst is AndB32 || inst is ShrU32
        || inst is CvtU64U32 || inst is OrB64Imm)
    &&& forall|v: IdealValues, pre: ThreadState| #[trigger] ideal_transfer(inst, pre, v) == Some(v)
    &&& forall|s: &OpSpec, p: Placement, ctx: ThreadContext, pre: ThreadState| #[trigger]
        placed(s, l, p, before, ctx, pre) && admissible(l, p) ==> {
            let result = spec_exec_inst(inst, ctx, pre);
            &&& result is Ok
            &&& placed(s, l, p, after, ctx, result->Ok_0)
            &&& result->Ok_0 == (ThreadState { r: result->Ok_0.r, rd: result->Ok_0.rd, ..pre })
        }
}

/// Only exact integers may supply a displacement. Defer the placement-specific
/// no-wrap argument until the final relative byte has been checked.
fn compute(bank: &AddrBank, inst: &KernelInst) -> (out: Option<(Reg32, u32, u32)>)
    ensures
        out is Some ==> {
            let (dst, region, offset) = out->Some_0;
            &&& (*inst is MovU32 || *inst is AddU32 || *inst is MadLoU32)
            &&& forall|v: IdealValues, pre: ThreadState| #[trigger]
                ideal_transfer(*inst, pre, v) == Some(v)
            &&& forall|
                s: &OpSpec,
                l: &CoreLaunch,
                p: Placement,
                ctx: ThreadContext,
                pre: ThreadState,
            | #[trigger]
                placed(s, l, p, bank, ctx, pre) ==> {
                    let addr = binding(l, p, region)->Some_0.base + offset;
                    spec_wrap32(addr) == addr ==> spec_exec_inst(*inst, ctx, pre) == spec_commit_r(
                        pre,
                        dst,
                        Ok(addr),
                    )
                }
        },
{
    hide(binding);
    let (dst, region, start, delta) = match inst {
        KernelInst::MovU32 { dst_r, src_u32: U32Operand::Reg { reg } } => {
            let Slot::Shared { region, offset } = slot(bank, *reg)? else { return None };
            (*dst_r, region, offset, 0)
        },
        KernelInst::AddU32 { dst_r, lhs_r, rhs_u32 } => match slot(bank, *lhs_r)? {
            Slot::Shared { region, offset } => (*dst_r, region, offset, read_r(bank, *rhs_u32)?),
            Slot::Integer(n) => {
                let U32Operand::Reg { reg } = rhs_u32 else { return None };
                let Slot::Shared { region, offset } = slot(bank, *reg)? else { return None };
                (*dst_r, region, offset, n)
            },
            Slot::Packed | Slot::Encoded { .. } => return None,
        },
        KernelInst::MadLoU32 { dst_r, a_r, b_u32, c_r } => {
            let (a, b) = operands(bank, *a_r, *b_u32)?;
            let Slot::Shared { region, offset } = slot(bank, *c_r)? else { return None };
            (*dst_r, region, offset, a.checked_mul(b)?)
        },
        _ => return None,
    };
    Some((dst, region, start.checked_add(delta)?))
}

/// Read all sources before replacing any alias, and reject a displacement
/// outside its source region even if another symbol is adjacent.
pub fn step(l: &CoreLaunch, bank: &mut AddrBank, inst: &KernelInst) -> (ok: bool)
    ensures
        ok ==> transfer(l, old(bank), final(bank), *inst),
        !ok ==> *final(bank) == *old(bank),
{
    hide(spec_exec_inst);
    hide(ideal_transfer);
    hide(binding);
    hide(admissible);
    if matches!(inst, KernelInst::AndB32 { .. } | KernelInst::ShrU32 { .. }
        | KernelInst::CvtU64U32 { .. } | KernelInst::OrB64Imm { .. }) {
        return encoding::step(l, bank, inst);
    }
    let Some((dst, region, offset)) = compute(bank, inst) else { return false };
    if !in_bounds(l, region, offset, 1) {
        return false;
    }
    proof {
        assert forall|p: Placement| #[trigger] admissible(l, p) implies {
            let r = binding(l, p, region);
            &&& r is Some
            &&& offset < r->Some_0.bytes
            &&& r->Some_0.base + offset < 4294967296
            &&& spec_wrap32(r->Some_0.base + offset) == r->Some_0.base + offset
        } by {
            lemma_inside(l, p, region, offset);
            let n = binding(l, p, region)->Some_0.base + offset;
            vstd::arithmetic::div_mod::lemma_small_mod(n as nat, 4294967296);
        }
    }
    write_r(bank, dst, Slot::Shared { region, offset })
}

// One relative byte, two permitted origins and two declaration orders. The
// upper placement ends exactly at 2^32. Neither raw value fits the other map.
proof fn placement_control(l: &CoreLaunch, bank: &AddrBank)
    requires
        static_shared(l),
        l.shared_regions@.len() == 2,
        l.shared_regions@[0].count == 16,
        l.shared_regions@[1].count == 16,
        l.max_smem_limit >= 32,
        bank.r@ == seq![Some(Slot::Shared { region: l.shared_regions@[0].region_id, offset: 15 })],
{
    let high = Placement { origin: 4294967264, offsets: seq![16nat, 0nat] };
    let low = Placement { origin: 64, offsets: seq![0nat, 16nat] };
    assert(sizes(l) =~= seq![16nat, 16nat]);
    assert(admissible(l, high) && admissible(l, low));
    lemma_binding(l, high, 0);
    lemma_binding(l, low, 0);
    let last = seq![Some(4294967295int)];
    let first = seq![Some(79int)];
    assert(shared_values(l, high, bank, last));
    assert(shared_values(l, low, bank, first));
    assert(bank.r@[0] == Some(Slot::Shared { region: l.shared_regions@[0].region_id, offset: 15 }));
    assert(!shared_values(l, high, bank, first));
    assert(!shared_values(l, low, bank, last));
}

} // verus!
