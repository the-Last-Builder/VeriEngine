//! Only a parameter, immediate address addition or table load can change
//! an address register. The only possible jump is to the closing label.
use crate::model_proofs::operational_events::*;
use crate::model_proofs::operational_state::*;
use verikernel_model::footprint::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use vstd::prelude::*;

verus! {

pub open spec fn site(ln: Seq<FlatPtxLine>, k: nat) -> bool {
    k < ln.len() && match ln[k as int] {
        FlatPtxLine::Inst { inst } => {
            ||| inst is LoadParamU64 || inst is AddU64Imm || inst is LdGlobalU64
            ||| inst is MovU32 || inst is SetpU32 || inst is SelpU32
            ||| inst is StReleaseSysGlobalU32 || inst is LdAcquireSysGlobalU32
            ||| inst is LdGlobalBf16ToF32 || inst is StGlobalF32AsBf16 || inst is AddRnF32
        },
        FlatPtxLine::BranchIf { .. } => true,
        FlatPtxLine::Label { .. } => k + 2 == ln.len(),
        _ => false,
    }
}

#[verifier::opaque]
pub open spec fn linear(ln: Seq<FlatPtxLine>, past: Seq<ThreadState>) -> bool {
    forall|k: nat| k < past.len() ==> (#[trigger] past[k as int]).pc == k && site(ln, k)
}

pub proof fn append(ln: Seq<FlatPtxLine>, past: Seq<ThreadState>, s: ThreadState)
    requires
        linear(ln, past),
        site(ln, s.pc),
        s.pc == past.len(),
    ensures
        linear(ln, past.push(s)),
{
    reveal(linear);
    assert forall|k: nat| k <= past.len() implies (#[trigger] past.push(s)[k as int]).pc == k
        && site(ln, k) by {
        if k < past.len() {
            assert(past[k as int].pc == k);
        }
    }
}

pub open spec fn straight(ln: Seq<FlatPtxLine>) -> bool {
    &&& ln.len() >= 2
    &&& ln[ln.len() - 1] == FlatPtxLine::Ret
    &&& ln[ln.len() - 2] == (FlatPtxLine::Label { id: 1 })
    &&& forall|k: nat| k + 1 < ln.len() ==> #[trigger] site(ln, k)
}

/// In particular, the instruction set cannot supply a non-initial
/// eight-byte table word via a store.
pub proof fn fields(ln: Seq<FlatPtxLine>, ctx: ThreadContext, s: ThreadState, e: MemoryEvent)
    requires
        spec_step_mem_event(ln, ctx, s, e.step_index) == Some(e),
    ensures
        spec_matches_attempt(ln, s, e.step_index, e),
        e.is_write ==> e.width == 2 || e.width == 4,
        !e.is_write ==> spec_bytes_initialized(s.mem, e.addr, e.width) && spec_access_bytes(
            s.mem,
            e.addr,
            e.width,
        ) == e.bytes,
{
    hide(spec_step);
    lemma_step_mem_event_fields(ln, ctx, s, e.step_index, e);
    let line = ln[s.pc as int];
    match line {
        FlatPtxLine::Inst { inst: KernelInst::LdGlobalBf16ToF32 { .. } } => {},
        FlatPtxLine::Inst { inst: KernelInst::StGlobalF32AsBf16 { .. } } => {},
        FlatPtxLine::Inst { inst: KernelInst::LdGlobalF32 { .. } } => {},
        FlatPtxLine::Inst { inst: KernelInst::StGlobalF32 { .. } } => {},
        _ => {
            if !e.is_write {
                assert(spec_first_uninit_byte(s.mem, e.addr, e.width) == None);
                lemma_first_uninit_byte_none_iff_initialized(s.mem, e.addr, e.width);
            }
        },
    }
}

proof fn table(ln: Seq<FlatPtxLine>, ctx: ThreadContext, a: ThreadState, b: ThreadState)
    requires
        a.pc == b.pc < ln.len(),
        a.rd == b.rd,
        ln[a.pc as int] matches FlatPtxLine::Inst { inst: KernelInst::LdGlobalU64 { .. } },
        spec_is_next(ln, ctx, a),
        spec_is_next(ln, ctx, b),
        spec_step_mem_event(ln, ctx, a, a.pc)->Some_0.bytes == spec_step_mem_event(
            ln,
            ctx,
            b,
            b.pc,
        )->Some_0.bytes,
    ensures
        spec_next_state(ln, ctx, a).rd == spec_next_state(ln, ctx, b).rd,
{
    let addr = spec_step_mem_event(ln, ctx, a, a.pc)->Some_0.addr;
    let u = word::spec_load_bytes(a.mem, addr, 8);
    let v = word::spec_load_bytes(b.mem, addr, 8);
    assert(u == v);
    assert(u[0] == v[0] && u[1] == v[1] && u[2] == v[2] && u[3] == v[3]);
    assert(u[4] == v[4] && u[5] == v[5] && u[6] == v[6] && u[7] == v[7]);
    assert(word::spec_load_u64_le(a.mem, addr) == word::spec_load_u64_le(b.mem, addr));
}

pub proof fn advance(ln: Seq<FlatPtxLine>, ctx: ThreadContext, a: ThreadState, b: ThreadState)
    requires
        straight(ln),
        a.pc == b.pc,
        a.pc + 1 < ln.len(),
        a.rd == b.rd,
        spec_is_next(ln, ctx, a),
        spec_is_next(ln, ctx, b),
        ln[a.pc as int] matches FlatPtxLine::Inst { inst: KernelInst::LdGlobalU64 { .. } }
            ==> spec_step_mem_event(ln, ctx, a, a.pc)->Some_0.bytes == spec_step_mem_event(
            ln,
            ctx,
            b,
            b.pc,
        )->Some_0.bytes,
    ensures
        spec_next_state(ln, ctx, a).rd == spec_next_state(ln, ctx, b).rd,
        spec_next_state(ln, ctx, b).pc == a.pc + 1 || spec_next_state(ln, ctx, b).pc + 2
            == ln.len(),
{
    assert(site(ln, a.pc));
    match ln[a.pc as int] {
        FlatPtxLine::BranchIf { target_label, .. } => {
            if let Some(j) = spec_find_label(ln, target_label) {
                lemma_find_label_sound(ln, target_label, j);
                assert(j + 1 < ln.len());
                assert(site(ln, j));
            }
        },
        FlatPtxLine::Inst { inst } => match inst {
            KernelInst::LdGlobalU64 { .. } => table(ln, ctx, a, b),
            KernelInst::StGlobalF32AsBf16 { .. } => {},
            KernelInst::LdGlobalBf16ToF32 { .. } => {},
            KernelInst::AddRnF32 { .. } => {},
            KernelInst::LdAcquireSysGlobalU32 { .. } => {},
            KernelInst::StReleaseSysGlobalU32 { .. } => {},
            _ => {},
        },
        _ => {},
    }
}

} // verus!
