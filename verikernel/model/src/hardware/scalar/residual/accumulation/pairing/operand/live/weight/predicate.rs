//! The activity premise concerns the integer comparison inputs. Derive
//! the predicate bit by executing its definition, then frame it to Ex2.
use super::*;

verus! {

pub open spec fn writes(line: FlatPtxLine, p: Pred) -> bool {
    line matches FlatPtxLine::Inst { inst: KernelInst::SetpU32 { dst_p, .. } } && dst_p == p
}

pub open spec fn aligned(r: Run, def: nat, end: nat, p: Pred, active: bool) -> bool {
    let s = r.before(def);
    &&& def < end
    &&& s.pc < r.lines.len()
    &&& r.lines[s.pc as int] matches FlatPtxLine::Inst {
        inst: KernelInst::SetpU32 { dst_p, op, lhs_r, rhs_u32 },
    } && {
        &&& dst_p == p
        &&& spec_current_r(s, lhs_r) matches Ok(x) && spec_read_u32_operand(
            rhs_u32,
            s.r,
        ) matches Ok(y) && spec_cmp(op, x, y) == !active
    }
    &&& forall|j: nat| def < j < end ==> !writes(r.lines[#[trigger] r.before(j).pc as int], p)
}

proof fn frame_step(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
    t: ThreadState,
    p: Pred,
)
    requires
        spec_step(lines, ctx, s) == StepOutcome::Next(t),
        !writes(lines[s.pc as int], p),
    ensures
        spec_current_p(t, p) == spec_current_p(s, p),
{
    hide(crate::operational::scalar::spec_scalar_word);
    hide(spec_find_label);
    hide(spec_load_global_f32);
    hide(spec_eval_selp_f32);
    hide(spec_read_f32_operand);
    hide(spec_first_uninit_byte);
    hide(cvt_f32_bf16);
    hide(crate::operational::scalar::spec_resolve_scalar);
    if let FlatPtxLine::Inst { inst } = lines[s.pc as int] {
        if let KernelInst::SetpU32 { dst_p, .. } = inst {
            assert(dst_p.id != p.id);
        } else {
            assert(t.p == s.p);
        }
    }
}

pub proof fn lemma_aligned(r: Run, def: nat, end: nat, p: Pred, active: bool, j: nat)
    requires
        aligned(r, def, end, p, active),
        trace::path(r, end + 1),
        def < j <= end,
    ensures
        spec_current_p(r.before(j), p) == Ok(!active),
    decreases j - def,
{
    hide(spec_trace_state_after);
    let i = (j - 1) as nat;
    assert(spec_step(r.lines, r.ctx, r.before(i)) == StepOutcome::Next(r.before(j)));
    if i == def {
        assert(r.before(j).p == r.before(i).p.update(p.id as int, Some(!active)));
    } else {
        lemma_aligned(r, def, end, p, active, i);
        frame_step(r.lines, r.ctx, r.before(i), r.before(j), p);
    }
}

} // verus!
