//! Verified proof lemmas for `verikernel_model::footprint`.
use crate::model_proofs::operational::core::*;
use verikernel_model::footprint::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use vstd::prelude::*;

verus! {

pub(crate) proof fn lemma_float_write(
    a: ThreadState,
    b: ThreadState,
    dst: RegF32,
    x: Result<int, StepFault>,
    y: Result<int, StepFault>,
)
    requires
        spec_same_control(a, b),
        spec_commit_f(a, dst, x) is Ok,
        spec_commit_f(b, dst, y) is Ok,
    ensures
        spec_same_control(spec_commit_f(a, dst, x)->Ok_0, spec_commit_f(b, dst, y)->Ok_0),
{
    let u = spec_commit_f(a, dst, x)->Ok_0;
    let v = spec_commit_f(b, dst, y)->Ok_0;
    assert forall|i: int| 0 <= i < u.f.len() implies (#[trigger] u.f[i] is Some) == (
    v.f[i] is Some) by {
        if i != dst.id {
            assert((a.f[i] is Some) == (b.f[i] is Some));
        }
    }
}

// Successful conversions change data, but not which register entries are
// present. Prove the update once without bringing either numerical profile
// or a physical memory image into the quantifier over the bank.
pub(crate) proof fn lemma_bank(a: Seq<Option<int>>, b: Seq<Option<int>>, i: int, x: int, y: int)
    requires
        a.len() == b.len(),
        0 <= i < a.len(),
        forall|j: int| 0 <= j < a.len() ==> (#[trigger] a[j] is Some) == (b[j] is Some),
    ensures
        ({
            let u = a.update(i, Some(x));
            let v = b.update(i, Some(y));
            forall|j: int| 0 <= j < u.len() ==> (#[trigger] u[j] is Some) == (v[j] is Some)
        }),
{
    let u = a.update(i, Some(x));
    let v = b.update(i, Some(y));
    assert forall|j: int| 0 <= j < u.len() implies (#[trigger] u[j] is Some) == (v[j] is Some) by {
        if j != i {
            assert((a[j] is Some) == (b[j] is Some));
        }
    }
}

pub(crate) proof fn lemma_pair_control(
    inst: KernelInst,
    ctx: ThreadContext,
    choices: spec_fn(nat) -> int,
    a: ThreadState,
    b: ThreadState,
)
    requires
        inst is LdGlobalBf16ToF32 || inst is StGlobalF32AsBf16,
        spec_same_control(a, b),
        spec_exec_inst(inst, spec_with_choices(ctx, choices), a) is Ok,
        spec_exec_inst(inst, ctx, b) is Ok,
    ensures
        spec_same_control(
            spec_exec_inst(inst, spec_with_choices(ctx, choices), a)->Ok_0,
            spec_exec_inst(inst, ctx, b)->Ok_0,
        ),
{
    hide(verikernel_model::hardware::scalar::cvt_f32_bf16);
    hide(verikernel_model::hardware::scalar::cvt_rn_bf16_f32);
    hide(scalar::spec_resolve_scalar);
    let u = spec_exec_inst(inst, spec_with_choices(ctx, choices), a)->Ok_0;
    let v = spec_exec_inst(inst, ctx, b)->Ok_0;
    match inst {
        KernelInst::LdGlobalBf16ToF32 { dst_f, tmp_h, .. } => {
            let d = dst_f.id as int;
            let h = tmp_h.id as int;
            lemma_bank(a.f, b.f, d, u.f[d]->Some_0, v.f[d]->Some_0);
            lemma_bank(a.h, b.h, h, u.h[h]->Some_0, v.h[h]->Some_0);
        },
        KernelInst::StGlobalF32AsBf16 { tmp_h, .. } => {
            let h = tmp_h.id as int;
            lemma_bank(a.h, b.h, h, u.h[h]->Some_0, v.h[h]->Some_0);
        },
        _ => {},
    }
}

pub(crate) proof fn lemma_instruction_control(
    inst: KernelInst,
    ctx: ThreadContext,
    choices: spec_fn(nat) -> int,
    a: ThreadState,
    b: ThreadState,
)
    requires
        spec_same_control(a, b),
        spec_exec_inst(inst, spec_with_choices(ctx, choices), a) is Ok,
        spec_exec_inst(inst, ctx, b) is Ok,
    ensures
        spec_same_control(
            spec_exec_inst(inst, spec_with_choices(ctx, choices), a)->Ok_0,
            spec_exec_inst(inst, ctx, b)->Ok_0,
        ),
{
    hide(scalar::spec_scalar_word);
    hide(bf16::spec_load);
    hide(bf16::spec_store);
    hide(spec_load_u16_le);
    hide(spec_load_u32_le);
    hide(spec_store_u32_le);
    hide(spec_read_special);
    hide(spec_wrap32);
    hide(spec_wrap64);
    hide(spec_shl_iter);
    hide(spec_shr_iter);
    hide(spec_and_low);
    hide(spec_xor_low);
    hide(spec_load_global_f32);
    hide(spec_read_f32_operand);
    hide(spec_eval_selp_f32);
    match inst {
        KernelInst::MovF32 { dst_f, src_f32 } => lemma_float_write(
            a,
            b,
            dst_f,
            spec_read_f32_operand(src_f32, a.f),
            spec_read_f32_operand(src_f32, b.f),
        ),
        KernelInst::SelpF32 { dst_f, a_f32, b_f, pred } => lemma_float_write(
            a,
            b,
            dst_f,
            spec_eval_selp_f32(a, a_f32, b_f, pred),
            spec_eval_selp_f32(b, a_f32, b_f, pred),
        ),
        KernelInst::LdGlobalF32 { dst_f, addr_rd } => lemma_float_write(
            a,
            b,
            dst_f,
            spec_load_global_f32(a, addr_rd),
            spec_load_global_f32(b, addr_rd),
        ),
        KernelInst::LdGlobalBf16ToF32 { .. }
        | KernelInst::StGlobalF32AsBf16 { .. } => lemma_pair_control(inst, ctx, choices, a, b),
        _ => if let Some(dst) = scalar::spec_scalar_dst(inst) {
            lemma_float_write(
                ThreadState { scalar_ordinal: a.scalar_ordinal + 1, ..a },
                ThreadState { scalar_ordinal: b.scalar_ordinal + 1, ..b },
                dst,
                scalar::spec_scalar_word(inst, spec_with_choices(ctx, choices), a),
                scalar::spec_scalar_word(inst, ctx, b),
            );
        },
    }
}

pub(crate) proof fn lemma_step_control(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    choices: spec_fn(nat) -> int,
    a: ThreadState,
    b: ThreadState,
)
    requires
        spec_same_control(a, b),
        spec_is_next(lines, spec_with_choices(ctx, choices), a),
        spec_is_next(lines, ctx, b),
    ensures
        spec_same_control(
            spec_next_state(lines, spec_with_choices(ctx, choices), a),
            spec_next_state(lines, ctx, b),
        ),
{
    hide(spec_exec_inst);
    match lines[a.pc as int] {
        FlatPtxLine::Inst { inst } => lemma_instruction_control(inst, ctx, choices, a, b),
        FlatPtxLine::BranchIf { pred, .. } => {
            assert(spec_current_p(a, pred) == spec_current_p(b, pred));
        },
        _ => {},
    }
}

/// Induct on local steps, not PCs: a back edge revisits the same code with new registers.
pub(crate) proof fn lemma_control_suffix(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    choices: spec_fn(nat) -> int,
    states: Seq<ThreadState>,
    init: ThreadState,
    i: nat,
    k: nat,
    reference: ThreadState,
    n: nat,
    end: ThreadState,
)
    requires
        spec_candidate_prefix(lines, spec_with_choices(ctx, choices), init, states),
        i + k < states.len(),
        spec_same_control(states[i as int], reference),
        spec_trace_ends(lines, ctx, reference, n, StepOutcome::Terminated(end)),
    ensures
        k <= n,
        spec_same_control(states[(i + k) as int], spec_trace_state_after(lines, ctx, reference, k)),
        if k < n {
            spec_is_next(lines, ctx, spec_trace_state_after(lines, ctx, reference, k))
        } else {
            spec_is_terminated(lines, ctx, spec_trace_state_after(lines, ctx, reference, k))
        },
    decreases k,
{
    hide(spec_exec_inst);
    if k > 0 {
        let s = states[i as int];
        let candidate = spec_with_choices(ctx, choices);
        assert(spec_is_next(lines, candidate, s));
        assert(n > 0) by {
            if n == 0 {
                assert(lines[reference.pc as int] is Ret);
                assert(!spec_is_next(lines, candidate, s));
            }
        }
        let next = spec_next_state(lines, ctx, reference);
        lemma_step_control(lines, ctx, choices, s, reference);
        assert(spec_same_control(states[(i + 1) as int], next));
        lemma_control_suffix(
            lines,
            ctx,
            choices,
            states,
            init,
            i + 1,
            (k - 1) as nat,
            next,
            (n - 1) as nat,
            end,
        );
    }
}

/// At any candidate view, including its last one, the corresponding isolated
/// event covers the attempted access. Committed data need not be the same.
pub proof fn lemma_access_prefix(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    n: nat,
    choices: spec_fn(nat) -> int,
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
        spec_candidate_prefix(lines, spec_with_choices(ctx, choices), init, states),
        k < states.len(),
    ensures
        k <= n,
        ({
            let s = states[k as int];
            let reference = spec_trace_state_after(lines, ctx, init, k);
            let candidate = spec_with_choices(ctx, choices);
            let committed = spec_step_mem_event(lines, candidate, s, k);
            &&& spec_same_control(s, reference)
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
    lemma_control_suffix(lines, ctx, choices, states, init, 0, k, init, n, end);
    let reference = spec_trace_state_after(lines, ctx, init, k);
    lemma_step_mem_event_iff_access(lines, ctx, reference, k);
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
        } else if scalar::spec_scalar_dst(inst) is Some {
            reveal(scalar::spec_scalar_result);
            assert(scalar::spec_scalar_result(inst, ctx.target_arch, view)
                == scalar::spec_scalar_result(inst, ctx.target_arch, reference));
        }
    }
}

} // verus!
