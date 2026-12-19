//! Align a fetched shared symbol inside its declaration, not relative to the
//! CTA origin. The two integer operations are ordinary warp rounds.
use super::*;
use crate::satisfaction::grouped::barrier::transaction::{self, tile};
use vstd::arithmetic::power2::*;

mod controls;

verus! {

// Each remaining mask bit is one after the seven low zero bits are dropped.
proof fn high_bits(a: int, bits: nat)
    requires
        0 <= a < pow2(bits),
    ensures
        spec_and_low(a, pow2(bits) - 1, bits) == a,
    decreases bits,
{
    if bits == 0 {
        reveal(vstd::arithmetic::power::pow);
        assert(pow2(0) == 1) by (compute);
    } else {
        lemma_pow2_unfold(bits);
        high_bits(a / 2, (bits - 1) as nat);
    }
}

pub open spec fn aligned_base(base: int) -> int {
    spec_and_b32(spec_wrap32(base + 127), !127u32)
}

proof fn alignment(base: int)
    requires
        0 <= base && base + 127 < 4294967296,
        base % 16 == 0,
    ensures
        spec_wrap32(base + 127) == base + 127,
        aligned_base(base) == ((base + 127) / 128) * 128,
        aligned_base(base) % 128 == 0,
        base <= aligned_base(base) <= base + 112,
        base % 128 == 0 ==> aligned_base(base) == base,
{
    let a = base + 127;
    assert(!127u32 == 4294967168u32) by (bit_vector);
    assert(spec_and_low(a, 4294967168, 32) == 128 * spec_and_low(a / 128, 33554431, 25)) by {
        reveal_with_fuel(spec_and_low, 8);
    }
    reveal(vstd::arithmetic::power::pow);
    assert(pow2(25) == 33554432) by (compute);
    high_bits(a / 128, 25);
    assert(aligned_base(base) == 128 * (a / 128));
    assert((aligned_base(base) - base) % 16 == 0);
}

spec fn bias(r: Reg32) -> FlatPtxLine {
    FlatPtxLine::Inst {
        inst: KernelInst::AddU32 { dst_r: r, lhs_r: r, rhs_u32: U32Operand::Imm { val: 127 } },
    }
}

spec fn mask(r: Reg32) -> FlatPtxLine {
    FlatPtxLine::Inst { inst: KernelInst::AndB32 { dst_r: r, src_r: r, mask: !127u32 } }
}

// Establish the entire round, including ideal transport and absence of events.
proof fn integer_round(
    lines: Seq<FlatPtxLine>,
    c: Seq<ThreadContext>,
    n: nat,
    pre: WarpState,
    r: Reg32,
    input: int,
    output: int,
) -> (post: WarpState)
    requires
        participants(c),
        full(pre),
        warp_ready(lines, pre.threads),
        pre.threads[0].pc + 1 < lines.len(),
        forall|k: int| 0 <= k < 32 ==> spec_current_r(#[trigger] pre.threads[k], r) == Ok(input),
        ({
            let line = lines[pre.threads[0].pc as int];
            ||| line == bias(r) && output == spec_wrap32(input + 127)
            ||| line == mask(r) && output == spec_and_b32(input, !127u32)
        }),
    ensures
        ordinary(lines, c, n, pre, post),
        full(post),
        warp_ready(lines, post.threads),
        post.ideals == pre.ideals && post.traces == pre.traces,
        forall|k: int|
            0 <= k < 32 ==> {
                let s = pre.threads[k];
                let t = #[trigger] post.threads[k];
                &&& t == spec_with_pc(spec_set_r(s, r.id, output), s.pc + 1)
                &&& spec_current_r(t, r) == Ok(output)
                &&& spec_state_well_formed(t) && spec_same_register_shape(s, t)
            },
{
    let threads = Seq::new(
        32,
        |k: int|
            {
                let s = pre.threads[k];
                spec_with_pc(spec_set_r(s, r.id, output), s.pc + 1)
            },
    );
    let post = WarpState { threads, ..pre };
    assert forall|k: int| 0 <= k < 32 implies {
        let s = pre.threads[k];
        let t = #[trigger] threads[k];
        &&& spec_step(lines, c[k], s) == StepOutcome::Next(t)
        &&& spec_state_well_formed(t) && spec_same_register_shape(s, t)
        &&& spec_current_r(t, r) == Ok(output)
    } by {
        let s = pre.threads[k];
        assert(s.pc == pre.threads[0].pc);
        assert(r.id < s.r.len());
        lemma_step_result_well_formed(lines, c[k], s);
    }
    assert(ordinary(lines, c, n, pre, post));
    post
}

pub ghost struct Steps {
    pub symbol: WarpState,
    pub biased: WarpState,
    pub masked: WarpState,
    pub post: WarpState,
}

/// Starting at a participating warp's shared-symbol fetch at round `n`,
/// derive both live operands for a 512-byte transfer and its 8-byte barrier.
/// Neither declaration order nor the linker's order is prescribed.
pub proof fn lemma_aligned_operands(
    l: &CoreLaunch,
    p: Placement,
    lines: Seq<FlatPtxLine>,
    c: Seq<ThreadContext>,
    n: nat,
    pre: WarpState,
    i: int,
    j: int,
    dst: Reg32,
    bar: Reg32,
) -> (steps: Steps)
    requires
        admissible(l, p),
        0 <= i < l.shared_regions@.len() && 0 <= j < l.shared_regions@.len() && i != j,
        l.shared_regions@[i].count >= 624 && l.shared_regions@[j].count >= 8,
        participants(c) && c[0].target_arch == l.target_arch,
        full(pre) && warp_ready(lines, pre.threads),
        dst.id != bar.id,
        forall|k: int|
            0 <= k < 32 ==> {
                let s = #[trigger] pre.threads[k];
                dst.id < s.r.len() && bar.id < s.r.len()
            },
        ({
            let pc = pre.threads[0].pc as int;
            &&& pc + 3 < lines.len()
            &&& lines[pc] == (FlatPtxLine::Inst {
                inst: KernelInst::SmemBase {
                    dst_r: dst,
                    region_id: l.shared_regions@[i].region_id,
                },
            })
            &&& lines[pc + 1] == (FlatPtxLine::Inst {
                inst: KernelInst::AddU32 {
                    dst_r: dst,
                    lhs_r: dst,
                    rhs_u32: U32Operand::Imm { val: 127 },
                },
            })
            &&& lines[pc + 2] == (FlatPtxLine::Inst {
                inst: KernelInst::AndB32 { dst_r: dst, src_r: dst, mask: !127u32 },
            })
            &&& lines[pc + 3] == (FlatPtxLine::Inst {
                inst: KernelInst::SmemBase {
                    dst_r: bar,
                    region_id: l.shared_regions@[j].region_id,
                },
            })
        }),
    ensures
        smem_base_step(l, p, lines, c, pre) == Some(steps.symbol),
        ordinary(lines, c, n + 1, steps.symbol, steps.biased),
        ordinary(lines, c, n + 2, steps.biased, steps.masked),
        smem_base_step(l, p, lines, c, steps.masked) == Some(steps.post),
        full(steps.post),
        warp_ready(lines, steps.symbol.threads),
        warp_ready(lines, steps.biased.threads),
        warp_ready(lines, steps.masked.threads),
        steps.symbol.ideals == pre.ideals && steps.symbol.traces == pre.traces,
        steps.biased.ideals == pre.ideals && steps.biased.traces == pre.traces,
        steps.masked.ideals == pre.ideals && steps.masked.traces == pre.traces,
        steps.post.ideals == pre.ideals && steps.post.traces == pre.traces,
        pre.threads[0].pc + 4 < lines.len() ==> warp_ready(lines, steps.post.threads),
        ({
            let base = p.origin + p.offsets[i];
            let a = aligned_base(base);
            let b = p.origin + p.offsets[j];
            let id = l.shared_regions@[j].region_id;
            &&& a == ((base + 127) / 128) * 128 && a % 128 == 0 && base <= a <= base + 112
            &&& base % 128 == 0 ==> a == base
            &&& tile::contains(l, p, l.shared_regions@[i].region_id, a, 512)
            &&& tile::in_region(l, p, a, 512) && a + 512 <= 4294967296
            &&& transaction::covers(l, p, id, b) && b % 8 == 0 && b + 8 <= 4294967296
            &&& a + 512 <= b || b + 8 <= a
            &&& forall|k: int|
                0 <= k < 32 ==> {
                    let s = pre.threads[k];
                    let t = #[trigger] steps.post.threads[k];
                    &&& spec_current_r(steps.symbol.threads[k], dst) == Ok(base)
                    &&& spec_current_r(steps.biased.threads[k], dst) == Ok(base + 127)
                    &&& spec_current_r(steps.masked.threads[k], dst) == Ok(a)
                    &&& spec_current_r(t, dst) == Ok(a) && spec_current_r(t, bar) == Ok(b)
                    &&& transaction::resolve_target(l, p, t, MbarTarget::AddrReg { addr: bar })
                        == Some(b)
                    &&& transaction::resolve_target(
                        l,
                        p,
                        t,
                        MbarTarget::StaticRegion { region_id: id },
                    ) == Some(b)
                    &&& spec_state_well_formed(t) && spec_same_register_shape(s, t)
                    &&& t == spec_with_pc(spec_set_r(spec_set_r(s, dst.id, a), bar.id, b), s.pc + 4)
                }
        }),
{
    hide(ordinary);
    hide(smem_base_step);
    hide(spec_state_well_formed);
    hide(transaction::resolve_target);
    let x = lemma_binding(l, p, i);
    let y = lemma_binding(l, p, j);
    let id = l.shared_regions@[j].region_id;
    assert(l.shared_regions@[i].region_id != id);
    lemma_disjoint(l, p, l.shared_regions@[i].region_id, id, x, y);
    let base = x.base as int;
    let a = aligned_base(base);
    alignment(base);
    assert(tile::contains(l, p, l.shared_regions@[i].region_id, a, 512));
    let symbol = lemma_smem_base(l, p, lines, c, pre, i, dst);
    let biased = integer_round(lines, c, n + 1, symbol, dst, base, base + 127);
    let masked = integer_round(lines, c, n + 2, biased, dst, base + 127, a);
    let post = lemma_smem_base(l, p, lines, c, masked, j, bar);
    assert forall|k: int| 0 <= k < 32 implies {
        let s = pre.threads[k];
        let t = #[trigger] post.threads[k];
        &&& t == spec_with_pc(spec_set_r(spec_set_r(s, dst.id, a), bar.id, y.base as int), s.pc + 4)
        &&& transaction::resolve_target(l, p, t, MbarTarget::AddrReg { addr: bar }) == Some(
            y.base as int,
        )
        &&& transaction::resolve_target(l, p, t, MbarTarget::StaticRegion { region_id: id })
            == Some(y.base as int)
    } by {
        let s = pre.threads[k];
        let t = post.threads[k];
        assert(masked.threads[k].r =~= spec_set_r(s, dst.id, a).r);
        transaction::lemma_same_object(l, p, id, y, t, bar);
    }
    Steps { symbol, biased, masked, post }
}

} // verus!
