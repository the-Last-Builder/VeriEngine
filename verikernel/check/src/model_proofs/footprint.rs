//! Verified proof lemmas for `verikernel_model::footprint`.
use crate::model_proofs::operational::core::*;
use verikernel_model::footprint::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use vstd::prelude::*;

verus! {

/// Each reached state of a returning trace either steps or returns.
pub(crate) proof fn lemma_trace_position(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    reference: ThreadState,
    n: nat,
    end: ThreadState,
    k: nat,
)
    requires
        spec_trace_ends(lines, ctx, reference, n, StepOutcome::Terminated(end)),
        k <= n,
    ensures
        if k < n {
            spec_is_next(lines, ctx, spec_trace_state_after(lines, ctx, reference, k))
        } else {
            spec_is_terminated(lines, ctx, spec_trace_state_after(lines, ctx, reference, k))
        },
    decreases k,
{
    hide(spec_exec_inst);
    if k > 0 {
        let next = spec_next_state(lines, ctx, reference);
        lemma_trace_position(lines, ctx, next, (n - 1) as nat, end, (k - 1) as nat);
    }
}

/// At any candidate view, including its last one, the corresponding isolated
/// event covers the attempted access. Committed data need not be the same.
pub proof fn lemma_access_prefix(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    n: nat,
    states: Seq<ThreadState>,
    k: nat,
)
    requires
        spec_trace_ends(
            lines,
            ctx,
            init,
            n,
            StepOutcome::Terminated(spec_trace_state_after(lines, ctx, init, n)),
        ),
        spec_candidate_prefix(lines, ctx, init, states),
        k < states.len(),
        k <= n,
        spec_same_private(states[k as int], spec_trace_state_after(lines, ctx, init, k)),
    ensures
        ({
            let s = states[k as int];
            let reference = spec_trace_state_after(lines, ctx, init, k);
            let candidate = ctx;
            let committed = spec_step_mem_event(lines, candidate, s, k);
            &&& s.pc < lines.len()
            &&& spec_is_next(lines, ctx, reference) == (k < n)
            &&& spec_is_terminated(lines, candidate, s) == (k == n)
            &&& match spec_step_mem_event(lines, ctx, reference, k) {
                Some(e) => {
                    &&& k < n
                    &&& spec_collect_trace_events(lines, ctx, init, n).contains(e)
                    &&& spec_matches_attempt(lines, s, k, e)
                    &&& committed matches Some(c) ==> {
                        &&& c.step_index == e.step_index && c.pc == e.pc
                        &&& c.is_write == e.is_write && c.addr == e.addr && c.width == e.width
                    }
                },
                None => {
                    &&& committed is None
                    &&& spec_fetched_access(lines[s.pc as int]) is None
                },
            }
        }),
{
    hide(spec_exec_inst);
    hide(spec_trace_state_after);
    let end = spec_trace_state_after(lines, ctx, init, n);
    lemma_trace_position(lines, ctx, init, n, end, k);
    let reference = spec_trace_state_after(lines, ctx, init, k);
    lemma_step_mem_event_iff_access(lines, ctx, reference, k);
    lemma_step_mem_event_iff_access(lines, ctx, states[k as int], k);
    if let Some(e) = spec_step_mem_event(lines, ctx, reference, k) {
        lemma_trace_ends_events_adequate_unique(lines, ctx, init, n, StepOutcome::Terminated(end));
        lemma_trace_events_complete(
            lines,
            ctx,
            init,
            n,
            spec_collect_trace_events(lines, ctx, init, n),
            k,
            e,
        );
    }
}

/// For replay with the same choices, only the bytes of the current load matter.
/// A store needs no prior contents, including at the destination.
#[verifier::rlimit(30)]
pub proof fn lemma_replay_step(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    reference: ThreadState,
    view: ThreadState,
    k: nat,
)
    requires
        spec_same_private(view, reference),
        spec_is_next(lines, ctx, reference),
        spec_step_mem_event(lines, ctx, reference, k) matches Some(e) ==> !e.is_write ==> {
            &&& spec_bytes_initialized(view.mem, e.addr, e.width)
            &&& spec_access_bytes(view.mem, e.addr, e.width) == e.bytes
        },
    ensures
        spec_is_next(lines, ctx, view),
        spec_same_private(
            spec_next_state(lines, ctx, view),
            spec_next_state(lines, ctx, reference),
        ),
        spec_step_mem_event(lines, ctx, view, k) == spec_step_mem_event(lines, ctx, reference, k),
{
    if let FlatPtxLine::Inst { inst } = lines[reference.pc as int] {
        if let KernelInst::LdGlobalF32 { addr_rd, .. } = inst {
            let addr = spec_current_rd(reference, addr_rd)->Ok_0;
            assert(spec_mem_bytes_le(view.mem, addr) == spec_mem_bytes_le(reference.mem, addr));
            assert(spec_load_u32_le(view.mem, addr) == spec_load_u32_le(reference.mem, addr));
            lemma_first_uninit_byte_none_iff_initialized(view.mem, addr, 4);
        } else if let KernelInst::LdGlobalBf16ToF32 { addr_rd, .. } = inst {
            let addr = spec_current_rd(reference, addr_rd)->Ok_0;
            assert(spec_access_bytes(view.mem, addr, 2) == spec_access_bytes(
                reference.mem,
                addr,
                2,
            ));
            assert(spec_load_u16_le(view.mem, addr) == spec_load_u16_le(reference.mem, addr));
            lemma_first_uninit_byte_none_iff_initialized(view.mem, addr, 2);
        } else if let KernelInst::LdGlobalU64 { addr_rd, .. } = inst {
            let addr = spec_current_rd(reference, addr_rd)->Ok_0;
            let (u, v) = (
                spec_access_bytes(view.mem, addr, 8),
                spec_access_bytes(reference.mem, addr, 8),
            );
            assert(u[0] == v[0] && u[1] == v[1] && u[2] == v[2] && u[3] == v[3]);
            assert(u[4] == v[4] && u[5] == v[5] && u[6] == v[6] && u[7] == v[7]);
            assert(word::spec_load_u64_le(view.mem, addr) == word::spec_load_u64_le(
                reference.mem,
                addr,
            ));
            lemma_first_uninit_byte_none_iff_initialized(view.mem, addr, 8);
        } else if inst is LdGlobalU32 || inst is LdAcquireSysGlobalU32 {
            let addr = spec_current_rd(reference, word::spec_access(inst)->Some_0.0)->Ok_0;
            assert(spec_mem_bytes_le(view.mem, addr) == spec_mem_bytes_le(reference.mem, addr));
            assert(spec_load_u32_le(view.mem, addr) == spec_load_u32_le(reference.mem, addr));
            lemma_first_uninit_byte_none_iff_initialized(view.mem, addr, 4);
        } else if scalar::spec_scalar_dst(inst) is Some {
            reveal(scalar::spec_scalar_result);
            assert(scalar::spec_scalar_result(inst, ctx.target_arch, view)
                == scalar::spec_scalar_result(inst, ctx.target_arch, reference));
        }
    }
}

} // verus!
