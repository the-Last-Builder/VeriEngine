//! Operational memory-event provenance and completeness lemmas.
use crate::model_proofs::operational_state::*;
use verikernel_model::ir::*;
use verikernel_model::launch::CmpOp;
use verikernel_model::launch::TargetArch;
use verikernel_model::machine::*;
use verikernel_model::operational::*;
use vstd::prelude::*;

verus! {

// ============================================================================
// 11b. Memory Event Soundness & Provenance Lemmas
// ============================================================================
pub(crate) proof fn lemma_u32_le_bytes_shape(word: int)
    ensures
        spec_u32_le_bytes(word).len() == 4,
        forall|i: int|
            0 <= i < 4 ==> 0 <= spec_u32_le_bytes(word)[i] && spec_u32_le_bytes(word)[i] < 256,
{
    broadcast use vstd::seq::group_seq_lemmas;

    vstd::arithmetic::div_mod::lemma_mod_bound(word, 256);
    vstd::arithmetic::div_mod::lemma_mod_bound(word / 256, 256);
    vstd::arithmetic::div_mod::lemma_mod_bound(word / 65536, 256);
    vstd::arithmetic::div_mod::lemma_mod_bound(word / 16777216, 256);
    assert(spec_u32_le_bytes(word).len() == 4);
    assert forall|i: int| 0 <= i < 4 implies 0 <= spec_u32_le_bytes(word)[i] && spec_u32_le_bytes(
        word,
    )[i] < 256 by {
        if i == 0 {
            assert(spec_u32_le_bytes(word)[i] == word % 256);
        } else if i == 1 {
            assert(spec_u32_le_bytes(word)[i] == (word / 256) % 256);
        } else if i == 2 {
            assert(spec_u32_le_bytes(word)[i] == (word / 65536) % 256);
        } else {
            assert(spec_u32_le_bytes(word)[i] == (word / 16777216) % 256);
        }
    }
}

pub(crate) proof fn lemma_mem_bytes_le_shape(mem: Map<int, int>, addr: int)
    ensures
        spec_mem_bytes_le(mem, addr).len() == 4,
        forall|i: int|
            0 <= i < 4 ==> 0 <= spec_mem_bytes_le(mem, addr)[i] && spec_mem_bytes_le(mem, addr)[i]
                < 256,
{
    broadcast use vstd::seq::group_seq_lemmas;

    vstd::arithmetic::div_mod::lemma_mod_bound(mem[addr], 256);
    vstd::arithmetic::div_mod::lemma_mod_bound(mem[addr + 1], 256);
    vstd::arithmetic::div_mod::lemma_mod_bound(mem[addr + 2], 256);
    vstd::arithmetic::div_mod::lemma_mod_bound(mem[addr + 3], 256);
    assert(spec_mem_bytes_le(mem, addr).len() == 4);
    assert forall|i: int| 0 <= i < 4 implies 0 <= spec_mem_bytes_le(mem, addr)[i]
        && spec_mem_bytes_le(mem, addr)[i] < 256 by {
        if i == 0 {
            assert(spec_mem_bytes_le(mem, addr)[i] == mem[addr] % 256);
        } else if i == 1 {
            assert(spec_mem_bytes_le(mem, addr)[i] == mem[addr + 1] % 256);
        } else if i == 2 {
            assert(spec_mem_bytes_le(mem, addr)[i] == mem[addr + 2] % 256);
        } else {
            assert(spec_mem_bytes_le(mem, addr)[i] == mem[addr + 3] % 256);
        }
    }
}

pub proof fn lemma_step_mem_event_fields(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
    step_index: nat,
    e: MemoryEvent,
)
    requires
        spec_step_mem_event(lines, ctx, s, step_index) == Some(e),
    ensures
        e.step_index == step_index,
        spec_mem_event_fields(lines, ctx, s, step_index, e),
{
    hide(verikernel_model::hardware::scalar::cvt_rn_bf16_f32);
    hide(verikernel_model::hardware::scalar::cvt_f32_bf16);
    match lines[s.pc as int] {
        FlatPtxLine::Inst { inst: KernelInst::LdGlobalBf16ToF32 { dst_f, tmp_h, addr_rd } } => {
            crate::model_proofs::operational::bf16::lemma_load(
                ctx,
                s,
                dst_f,
                tmp_h,
                addr_rd,
                step_index,
            );
            assert forall|i: int| 0 <= i < e.width implies 0 <= #[trigger] e.bytes[i] < 256 by {
                assert(i == 0 || i == 1);
            }
        },
        FlatPtxLine::Inst { inst: KernelInst::StGlobalF32AsBf16 { addr_rd, tmp_h, val_f } } => {
            crate::model_proofs::operational::bf16::lemma_store_effects(
                ctx,
                s,
                addr_rd,
                tmp_h,
                val_f,
                step_index,
            );
            assert forall|i: int| 0 <= i < e.width implies 0 <= #[trigger] e.bytes[i] < 256 by {
                assert(i == 0 || i == 1);
            }
        },
        FlatPtxLine::Inst { inst: KernelInst::LdGlobalF32 { dst_f, addr_rd } } => {
            // The event guard required Next. Work backward through commit to
            // exclude every load error, then turn the failed search for a hole
            // into positive evidence for all four byte lookups.
            assert(spec_load_global_f32(s, addr_rd) is Ok);
            assert(spec_first_uninit_byte(s.mem, e.addr, 4) == None);
            lemma_first_uninit_byte_none_iff_initialized(s.mem, e.addr, 4);
            lemma_mem_bytes_le_shape(s.mem, e.addr);
        },
        FlatPtxLine::Inst { inst: KernelInst::StGlobalF32 { addr_rd, val_f } } => {
            match spec_current_f(s, val_f) {
                Ok(word) => lemma_u32_le_bytes_shape(word),
                Err(_) => {},
            }
        },
        _ => {},
    }
}

/// Completeness as well as soundness: every successful global access produces an event.
pub proof fn lemma_step_mem_event_iff_access(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
    step_index: nat,
)
    ensures
        (spec_step_mem_event(lines, ctx, s, step_index) is Some) <==> (spec_is_next(lines, ctx, s)
            && s.pc < lines.len() && spec_fetched_access(lines[s.pc as int]) is Some),
{
    if s.pc < lines.len() {
        match lines[s.pc as int] {
            FlatPtxLine::Inst { inst: KernelInst::LdGlobalBf16ToF32 { .. } } => {},
            FlatPtxLine::Inst { inst: KernelInst::StGlobalF32AsBf16 { .. } } => {},
            FlatPtxLine::Inst { inst: KernelInst::LdGlobalF32 { .. } } => {},
            FlatPtxLine::Inst { inst: KernelInst::StGlobalF32 { .. } } => {},
            _ => {},
        }
    }
}

pub(crate) proof fn lemma_collect_trace_events_provenance_from(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
    step_base: nat,
    n: nat,
)
    ensures
        spec_trace_events_have_provenance(
            lines,
            ctx,
            s,
            step_base,
            n,
            spec_collect_trace_events_from(lines, ctx, s, step_base, n),
        ),
    decreases n,
{
    hide(spec_step);
    hide(spec_step_mem_event);
    hide(spec_mem_event_fields);
    let events = spec_collect_trace_events_from(lines, ctx, s, step_base, n);
    if n > 0 && spec_is_next(lines, ctx, s) {
        let t = spec_next_state(lines, ctx, s);
        assert(spec_step(lines, ctx, s) == StepOutcome::Next(t));
        let rest = spec_collect_trace_events_from(lines, ctx, t, step_base + 1, (n - 1) as nat);
        lemma_collect_trace_events_provenance_from(lines, ctx, t, step_base + 1, (n - 1) as nat);
        let head = spec_step_mem_event(lines, ctx, s, step_base);
        // Removing the first step always shifts the time origin by one but
        // shifts list positions by offset (zero or one). Inducting with an
        // arbitrary step_base keeps the tail's recorded step numbers intact.
        let offset: int = if head is Some {
            1
        } else {
            0
        };
        if let Some(e) = head {
            lemma_step_mem_event_fields(lines, ctx, s, step_base, e);
            assert(events == seq![e] + rest);
        } else {
            assert(events == rest);
        }
        assert(events.len() == offset + rest.len());
        assert forall|i: int| 0 <= i < events.len() implies {
            let e = #[trigger] events[i];
            let pre = spec_trace_state_after(lines, ctx, s, (e.step_index - step_base) as nat);
            &&& step_base <= e.step_index < step_base + n
            &&& spec_step_mem_event(lines, ctx, pre, e.step_index) == Some(e)
            &&& forall|j: int|
                i < j < events.len() ==> e.step_index < #[trigger] events[j].step_index
        } by {
            let e = events[i];
            if i < offset {
                assert(e.step_index == step_base);
            } else {
                assert(0 <= i - offset < rest.len());
                // Naming the tail lookup instantiates the induction hypothesis
                // for that event. Its lower bound justifies subtracting the
                // new origin before converting the replay length to nat.
                assert(e == rest[i - offset]);
                assert(step_base + 1 <= e.step_index);
                assert(spec_trace_state_after(lines, ctx, s, (e.step_index - step_base) as nat)
                    == spec_trace_state_after(
                    lines,
                    ctx,
                    t,
                    (e.step_index - (step_base + 1)) as nat,
                ));
            }
            assert forall|j: int| i < j < events.len() implies e.step_index
                < #[trigger] events[j].step_index by {
                // Since j > i, j is always in the tail. For a head event the
                // tail's lower bound suffices; otherwise use its strict order.
                assert(0 <= j - offset < rest.len());
                assert(events[j] == rest[j - offset]);
            }
        }
    }
}

/// Each recorded event identifies a distinct successful step, its pre-state operands
/// and its committed update.
pub proof fn lemma_trace_events_provenance(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s0: ThreadState,
    n: nat,
    events: Seq<MemoryEvent>,
)
    requires
        spec_trace_events(lines, ctx, s0, n, events),
    ensures
        spec_trace_events_have_provenance(lines, ctx, s0, 0, n, events),
        forall|i: int|
            0 <= i < events.len() ==> {
                let e = #[trigger] events[i];
                let pre = spec_trace_state_after(lines, ctx, s0, e.step_index);
                spec_mem_event_fields(lines, ctx, pre, e.step_index, e)
            },
{
    hide(spec_step_mem_event);
    hide(spec_mem_event_fields);
    lemma_collect_trace_events_provenance_from(lines, ctx, s0, 0, n);
    assert forall|i: int| 0 <= i < events.len() implies {
        let e = #[trigger] events[i];
        let pre = spec_trace_state_after(lines, ctx, s0, e.step_index);
        spec_mem_event_fields(lines, ctx, pre, e.step_index, e)
    } by {
        let e = events[i];
        let pre = spec_trace_state_after(lines, ctx, s0, e.step_index);
        lemma_step_mem_event_fields(lines, ctx, pre, e.step_index, e);
    }
}

// Induct on the distance k to the chosen step, not its unknown list position.
// Increasing step_base and decreasing k preserves the absolute timestamp.
// Only a preceding access shifts the witness index in the returned sequence.
/// The converse: even a store of unchanged bytes cannot be omitted from a finite trace.
pub(crate) proof fn lemma_collect_trace_events_complete(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
    step_base: nat,
    n: nat,
    k: nat,
    e: MemoryEvent,
    outcome: StepOutcome,
)
    requires
        spec_trace_ends(lines, ctx, s, n, outcome),
        k < n,
        spec_step_mem_event(lines, ctx, spec_trace_state_after(lines, ctx, s, k), step_base + k)
            == Some(e),
    ensures
        spec_collect_trace_events_from(lines, ctx, s, step_base, n).contains(e),
    decreases k,
{
    hide(spec_step);
    hide(spec_step_mem_event);
    let events = spec_collect_trace_events_from(lines, ctx, s, step_base, n);
    let t = spec_next_state(lines, ctx, s);
    assert(spec_step(lines, ctx, s) == StepOutcome::Next(t));
    if k == 0 {
        assert(spec_step_mem_event(lines, ctx, s, step_base) == Some(e));
        assert(events.len() > 0 && events[0] == e);
    } else {
        let rest = spec_collect_trace_events_from(lines, ctx, t, step_base + 1, (n - 1) as nat);
        lemma_collect_trace_events_complete(
            lines,
            ctx,
            t,
            step_base + 1,
            (n - 1) as nat,
            (k - 1) as nat,
            e,
            outcome,
        );
        if let Some(head) = spec_step_mem_event(lines, ctx, s, step_base) {
            assert(events == seq![head] + rest);
            let i = choose|i: int| 0 <= i < rest.len() && rest[i] == e;
            assert(i + 1 < events.len() && events[i + 1] == e);
        }
    }
}

/// No committed memory event from the successful prefix is missing from the trace.
pub proof fn lemma_trace_events_complete(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s0: ThreadState,
    n: nat,
    events: Seq<MemoryEvent>,
    k: nat,
    e: MemoryEvent,
)
    requires
        spec_trace_events(lines, ctx, s0, n, events),
        k < n,
        spec_step_mem_event(lines, ctx, spec_trace_state_after(lines, ctx, s0, k), k) == Some(e),
    ensures
        events.contains(e),
{
    lemma_collect_trace_events_complete(
        lines,
        ctx,
        s0,
        0,
        n,
        k,
        e,
        spec_trace_outcome(lines, ctx, s0, n),
    );
}

/// A valid store emits a write with its actual operand bytes, independently of whether
/// any memory byte changes.
pub proof fn lemma_write_event_from_store_operands(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
    step_index: nat,
    addr_rd: Reg64,
    val_f: RegF32,
    addr: int,
    word: int,
)
    requires
        s.pc < lines.len(),
        lines[s.pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::StGlobalF32 { addr_rd, val_f },
        }),
        spec_current_rd(s, addr_rd) == Ok(addr),
        spec_current_f(s, val_f) == Ok(word),
        0 <= addr && addr + 4 <= 18446744073709551616,
        addr % 4 == 0,
    ensures
        spec_step_mem_event(lines, ctx, s, step_index) == Some(
            MemoryEvent {
                step_index,
                pc: s.pc,
                is_write: true,
                addr,
                width: 4,
                bytes: spec_u32_le_bytes(word),
            },
        ),
        match spec_step(lines, ctx, s) {
            StepOutcome::Next(t) => t.mem =~= spec_store_u32_le(s.mem, addr, word),
            _ => false,
        },
{
    assert(spec_store_global_f32(s, addr_rd, val_f) is Ok);
}

} // verus!
