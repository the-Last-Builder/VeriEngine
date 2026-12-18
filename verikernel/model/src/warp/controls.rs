//! Concrete preloaded lane states for the aliased fragment example, not a kernel trace.
//!
//! `sample_steps` holds the instruction, input and target fixed but constructs
//! two different successors. `blocked_steps` separates malformed state, absent
//! operands and nonfinite data. These are proofs about the transition relation,
//! not evidence that hardware produces either result or reaches these states.
use super::*;
use crate::launch::TargetArch;
use verimath_model::number::*;

verus! {

// Match fragments::sample_r and sample_f in ThreadState's integer banks.
// The first four F slots serve as both C and D. Slot 4 is initialized but
// outside D, so its preservation can be checked independently.
spec fn lanes() -> Seq<ThreadState> {
    let one = Some(0x3f800000int);
    let s = ThreadState {
        r: seq![Some(0x40003f80int), Some(0x3f803f80int)],
        f: seq![one, one, one, one, Some(0x40000000int)],
        ..spec_initial_state_for_counts(0, 0, 2, 0, 5, Map::empty())
    };
    Seq::new(32, |_: int| s)
}

// The baseline dot is 29 (0x41e80000). At this exponent one F32 ulp is
// 2^-19. The enclosure also permits the next word up, but not 30.
proof fn sample_cell()
    ensures
        ({
            let dot = mma_dot(sample_inst(false, false), sample_r(), sample_f(), 0, 0);
            &&& dot.permits(TargetArch::Sm120, 0x41e80001)
            &&& !dot.permits(TargetArch::Sm120, 0x41f00000)
        }),
{
    reveal(vstd::arithmetic::power::pow);
    reveal(dy_to_rat);
    reveal(dy_int_to_rat);
    reveal(rat_le);
    reveal(rat_lt);
    reveal(rat_add);
    reveal(rat_sub);
    reveal(rat_abs);
    reveal(rat_mul);
    assert(mma_dot(sample_inst(false, false), sample_r(), sample_f(), 0, 0).permits(
        TargetArch::Sm120,
        0x41e80001,
    )) by (compute_only);
    assert(!mma_dot(sample_inst(false, false), sample_r(), sample_f(), 0, 0).permits(
        TargetArch::Sm120,
        0x41f00000,
    )) by (compute_only);
}

// cd_coord(0, 0) is (0, 0). Replace only that lane/position and recheck
// the entire write: the other 127 entries still have their original proof.
proof fn alternative() -> (alt: Seq<Seq<(RegF32, u32)>>)
    ensures
        mma_sync(
            TargetArch::Sm120,
            sample_inst(false, false),
            sample_r(),
            sample_f(),
            MmaResult::Writes(alt),
        ),
        alt[0][0] == (RegF32 { id: 0 }, 0x41e80001u32),
{
    let inst = sample_inst(false, false);
    lemma_sample_warp();
    sample_cell();
    let w = sample_writes(0x41e80000);
    let alt = w.update(0, w[0].update(0, (RegF32 { id: 0 }, 0x41e80001u32)));
    assert forall|l: int, i: int| 0 <= l < 32 && 0 <= i < 4 implies {
        let (row, col) = cd_coord(l, i);
        let (dst, bits) = #[trigger] alt[l][i];
        &&& alt[l].len() == 4 && dst == inst->MmaSyncBf16M16N8K16_d_f4[i]
        &&& mma_dot(inst, sample_r(), sample_f(), row, col).permits(TargetArch::Sm120, bits)
    } by {
        if l != 0 || i != 0 {
            assert(alt[l][i] == w[l][i]);
        }
    }
    alt
}

proof fn sample_steps(base: ThreadContext) {
    let ctx = ThreadContext { target_arch: TargetArch::Sm120, ..base };
    let inst = sample_inst(false, false);
    let lines = seq![FlatPtxLine::Inst { inst }, FlatPtxLine::Ret];
    let pre = lanes();
    assert(at_mma(lines, pre));
    assert(r_bank(pre) =~~= sample_r());
    assert(f_bank(pre) =~~= sample_f());
    lemma_sample_warp();
    let w = sample_writes(0x41e80000);
    lemma_mma_commit(lines, ctx, pre, w);
    let post = commit(pre, w);
    assert(pre[0].f[0] == Some(0x3f800000int) && post[0].f[0] == Some(0x41e80000int));
    assert(post[31].pc == 1 && post[31].f[3] == Some(0x41e80000int) && post[31].f[4]
        == pre[31].f[4]);
    // PC 1 points at Ret. NotMma leaves it to the caller; it does not
    // consume the return. Both alternatives below start again from pre.
    assert(mma_step(lines, ctx, post, MmaStep::NotMma));
    let alt = alternative();
    lemma_mma_commit(lines, ctx, pre, alt);
    assert(commit(pre, alt)[0].f[0] == Some(0x41e80001int));
    assert(commit(pre, alt) != post);
    // One forbidden cell refutes this proposed Next regardless of the
    // witness used to justify it. It does not make the input Unsupported.
    let wrong = post.update(0, spec_set_f(post[0], 0, 0x41f00000));
    assert(!mma_step(lines, ctx, pre, MmaStep::Next(wrong))) by {
        if mma_step(lines, ctx, pre, MmaStep::Next(wrong)) {
            sample_cell();
            lemma_mma_cell(lines, ctx, pre, wrong, 0, 0);
        }
    }
}

proof fn blocked_steps(ctx: ThreadContext) {
    let inst = sample_inst(false, false);
    let lines = seq![FlatPtxLine::Inst { inst }, FlatPtxLine::Ret];
    let pre = lanes();
    let s = pre[31];
    assert(mma_step(lines, ctx, pre.take(31), MmaStep::Unsupported));
    let mismatch = pre.update(31, spec_with_pc(s, 1));
    assert(mismatch[31].pc != mismatch[0].pc);
    assert(mma_step(lines, ctx, mismatch, MmaStep::Unsupported));
    assert(mma_step(Seq::empty(), ctx, pre, MmaStep::Unsupported));
    // Low 32 bits alone would encode 1.0. The extra high bit violates the
    // machine invariant before dispatch, even though all PCs still agree.
    let invalid = pre.update(31, spec_set_f(s, 0, 0x13f800000));
    assert(f_bank(invalid)[31][0] == None);
    assert(invalid[31].pc == 0 && !spec_state_well_formed(invalid[31]));
    assert(mma_step(lines, ctx, invalid, MmaStep::Unsupported));
    // In contrast, None is a well-formed uninitialized slot. Dispatch
    // succeeds, but A needs that slot, so no complete write can use it.
    let missing = pre.update(31, ThreadState { r: s.r.update(0, None), ..s });
    assert(at_mma(lines, missing));
    assert(!readable(r_bank(missing), 31, inst->MmaSyncBf16M16N8K16_a_r4[0].id));
    assert(!mma_operands(inst, r_bank(missing), f_bank(missing)));
    assert(mma_step(lines, ctx, missing, MmaStep::Unsupported));
    // Valid words, but one nonfinite C rules out every joint result.
    let nan = pre.update(0, spec_set_f(pre[0], 0, 0x7fc00000));
    assert(at_mma(lines, nan));
    let r = r_bank(nan);
    let f = f_bank(nan);
    assert(mma_operands(inst, r, f));
    reveal(vstd::arithmetic::power::pow);
    assert(!verimath_model::opspec::Storage::F32.finite(0x7fc00000)) by (compute_only);
    assert forall|w| !mma_writes(ctx.target_arch, inst, r, f, w) by {
        if mma_writes(ctx.target_arch, inst, r, f, w) {
            lemma_mma_output(ctx.target_arch, inst, r, f, w, 0, 0);
            assert(mma_dot(inst, r, f, 0, 0).c == 0x7fc00000u32);
        }
    }
    assert(mma_step(lines, ctx, nan, MmaStep::Unsupported));
    lemma_mma_step_total(lines, ctx, nan);
    assert(!exists|post| mma_step(lines, ctx, nan, MmaStep::Next(post)));
}

} // verus!
