//! Operational state equivalence, trace determinism, and initialization lemmas.
use verikernel_model::ir::*;
use verikernel_model::launch::CmpOp;
use verikernel_model::launch::TargetArch;
use verikernel_model::machine::*;
use verikernel_model::operational::*;
use vstd::prelude::*;

verus! {

// ============================================================================
// 9. Sound Step Lemmas
// ============================================================================
// The relations compare a proposed state or outcome to a computed one. To
// compare two proposals, reverse the first comparison and compose through the
// computed value. The fault cases retain payloads such as the missing byte.
pub(crate) proof fn lemma_state_eq_refl(a: ThreadState)
    ensures
        spec_state_eq(a, a),
{
    broadcast use vstd::map::group_map_lemmas, vstd::seq::group_seq_lemmas;

    assert(a.mem =~= a.mem);
    assert(a.r =~= a.r);
    assert(a.rd =~= a.rd);
    assert(a.f =~= a.f);
    assert(a.p =~= a.p);
    assert(a.h =~= a.h);
}

pub(crate) proof fn lemma_state_eq_sym(a: ThreadState, b: ThreadState)
    requires
        spec_state_eq(a, b),
    ensures
        spec_state_eq(b, a),
{
    broadcast use vstd::map::group_map_lemmas, vstd::seq::group_seq_lemmas;

    assert(a.mem =~= b.mem);
    assert(b.mem =~= a.mem);
    assert(a.r =~= b.r);
    assert(b.r =~= a.r);
    assert(a.rd =~= b.rd);
    assert(b.rd =~= a.rd);
    assert(a.f =~= b.f);
    assert(b.f =~= a.f);
    assert(a.p =~= b.p);
    assert(b.p =~= a.p);
    assert(a.h =~= b.h);
    assert(b.h =~= a.h);
}

pub(crate) proof fn lemma_state_eq_trans(a: ThreadState, b: ThreadState, c: ThreadState)
    requires
        spec_state_eq(a, b),
        spec_state_eq(b, c),
    ensures
        spec_state_eq(a, c),
{
    broadcast use vstd::map::group_map_lemmas, vstd::seq::group_seq_lemmas;

    assert(a.mem =~= c.mem);
    assert(a.r =~= c.r);
    assert(a.rd =~= c.rd);
    assert(a.f =~= c.f);
    assert(a.p =~= c.p);
    assert(a.h =~= c.h);
}

pub(crate) proof fn lemma_fault_eq_refl(a: StepFault)
    ensures
        spec_fault_eq(a, a),
{
    match a {
        StepFault::PcOutOfBounds => {},
        StepFault::MissingLabel { .. } => {},
        StepFault::OperandOutOfRange { .. } => {},
        StepFault::UninitializedRegister { .. } => {},
        StepFault::UnboundParam { .. } => {},
        StepFault::UnsupportedInstruction => {},
        StepFault::ExceptionalScalar | StepFault::UnsupportedScalar => {},
        StepFault::MisalignedAccess { .. } => {},
        StepFault::AddressOutOfRange { .. } => {},
        StepFault::UninitializedRead { .. } => {},
    }
}

pub(crate) proof fn lemma_fault_eq_sym(a: StepFault, b: StepFault)
    requires
        spec_fault_eq(a, b),
    ensures
        spec_fault_eq(b, a),
{
    match a {
        StepFault::PcOutOfBounds => {
            assert(b == StepFault::PcOutOfBounds);
        },
        StepFault::MissingLabel { .. } => {},
        StepFault::OperandOutOfRange { .. } => {},
        StepFault::UninitializedRegister { .. } => {},
        StepFault::UnboundParam { .. } => {},
        StepFault::UnsupportedInstruction => {},
        StepFault::ExceptionalScalar | StepFault::UnsupportedScalar => {},
        StepFault::MisalignedAccess { .. } => {},
        StepFault::AddressOutOfRange { .. } => {},
        StepFault::UninitializedRead { .. } => {},
    }
}

pub(crate) proof fn lemma_fault_eq_trans(a: StepFault, b: StepFault, c: StepFault)
    requires
        spec_fault_eq(a, b),
        spec_fault_eq(b, c),
    ensures
        spec_fault_eq(a, c),
{
    match a {
        StepFault::PcOutOfBounds => {
            assert(b == StepFault::PcOutOfBounds);
        },
        StepFault::MissingLabel { .. } => {},
        StepFault::OperandOutOfRange { .. } => {},
        StepFault::UninitializedRegister { .. } => {},
        StepFault::UnboundParam { .. } => {},
        StepFault::UnsupportedInstruction => {},
        StepFault::ExceptionalScalar | StepFault::UnsupportedScalar => {},
        StepFault::MisalignedAccess { .. } => {},
        StepFault::AddressOutOfRange { .. } => {},
        StepFault::UninitializedRead { .. } => {},
    }
}

pub(crate) proof fn lemma_outcome_eq_refl(o: StepOutcome)
    ensures
        spec_outcome_eq(o, o),
{
    match o {
        StepOutcome::Next(s) => lemma_state_eq_refl(s),
        StepOutcome::Terminated(s) => lemma_state_eq_refl(s),
        StepOutcome::Faulted(s, f) => {
            lemma_state_eq_refl(s);
            lemma_fault_eq_refl(f);
        },
    }
}

pub(crate) proof fn lemma_outcome_eq_sym(a: StepOutcome, b: StepOutcome)
    requires
        spec_outcome_eq(a, b),
    ensures
        spec_outcome_eq(b, a),
{
    match a {
        StepOutcome::Next(sa) => match b {
            StepOutcome::Next(sb) => lemma_state_eq_sym(sa, sb),
            _ => {},
        },
        StepOutcome::Terminated(sa) => match b {
            StepOutcome::Terminated(sb) => lemma_state_eq_sym(sa, sb),
            _ => {},
        },
        StepOutcome::Faulted(sa, fa) => match b {
            StepOutcome::Faulted(sb, fb) => {
                lemma_state_eq_sym(sa, sb);
                lemma_fault_eq_sym(fa, fb);
            },
            _ => {},
        },
    }
}

pub(crate) proof fn lemma_outcome_eq_trans(a: StepOutcome, b: StepOutcome, c: StepOutcome)
    requires
        spec_outcome_eq(a, b),
        spec_outcome_eq(b, c),
    ensures
        spec_outcome_eq(a, c),
{
    match a {
        StepOutcome::Next(sa) => match b {
            StepOutcome::Next(sb) => match c {
                StepOutcome::Next(sc) => lemma_state_eq_trans(sa, sb, sc),
                _ => {},
            },
            _ => {},
        },
        StepOutcome::Terminated(sa) => match b {
            StepOutcome::Terminated(sb) => match c {
                StepOutcome::Terminated(sc) => lemma_state_eq_trans(sa, sb, sc),
                _ => {},
            },
            _ => {},
        },
        StepOutcome::Faulted(sa, fa) => match b {
            StepOutcome::Faulted(sb, fb) => match c {
                StepOutcome::Faulted(sc, fc) => {
                    lemma_state_eq_trans(sa, sb, sc);
                    lemma_fault_eq_trans(fa, fb, fc);
                },
                _ => {},
            },
            _ => {},
        },
    }
}

// Fixing ctx fixes the entire request stream. Both witnesses must follow
// the same computed successor at each positive length. This does not supply
// an endpoint or compare endpoints under different streams.
/// A trace of a fixed length has at most one terminal or fault outcome.
pub proof fn lemma_trace_ends_deterministic(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s0: ThreadState,
    n: nat,
    o1: StepOutcome,
    o2: StepOutcome,
)
    requires
        spec_trace_ends(lines, ctx, s0, n, o1),
        spec_trace_ends(lines, ctx, s0, n, o2),
    ensures
        spec_outcome_eq(o1, o2),
    decreases n,
{
    if n == 0 {
        let o = spec_step(lines, ctx, s0);
        match o {
            StepOutcome::Next(_) => {},
            _ => {
                assert(spec_outcome_eq(o, o1));
                assert(spec_outcome_eq(o, o2));
                lemma_outcome_eq_sym(o, o1);
                lemma_outcome_eq_trans(o1, o, o2);
            },
        }
    } else {
        let o = spec_step(lines, ctx, s0);
        match o {
            StepOutcome::Next(s1) => {
                lemma_trace_ends_deterministic(lines, ctx, s1, (n - 1) as nat, o1, o2);
            },
            _ => {},
        }
    }
}

/// If a fixed-length trace ends in `outcome`, it also ends in the deterministic outcome
/// selected by `spec_trace_outcome`.
pub proof fn lemma_trace_ends_with_outcome_fn(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
    n: nat,
    outcome: StepOutcome,
)
    requires
        spec_trace_ends(lines, ctx, s, n, outcome),
    ensures
        spec_trace_ends(lines, ctx, s, n, spec_trace_outcome(lines, ctx, s, n)),
    decreases n,
{
    if n == 0 {
        let o = spec_step(lines, ctx, s);
        match o {
            StepOutcome::Next(_) => {},
            _ => {
                lemma_outcome_eq_refl(o);
            },
        }
    } else {
        match spec_step(lines, ctx, s) {
            StepOutcome::Next(s1) => {
                lemma_trace_ends_with_outcome_fn(lines, ctx, s1, (n - 1) as nat, outcome);
            },
            _ => {},
        }
    }
}

/// Every finite trace accepted by `spec_trace_ends` determines exactly one event sequence
/// via `spec_collect_trace_events`, which satisfies `spec_trace_events`; any other sequence
/// satisfying `spec_trace_events` for the same inputs is equal to it.
pub proof fn lemma_trace_ends_events_adequate_unique(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s0: ThreadState,
    n: nat,
    outcome: StepOutcome,
)
    requires
        spec_trace_ends(lines, ctx, s0, n, outcome),
    ensures
        spec_trace_events(lines, ctx, s0, n, spec_collect_trace_events(lines, ctx, s0, n)),
        forall|events: Seq<MemoryEvent>|
            spec_trace_events(lines, ctx, s0, n, events) ==> events == spec_collect_trace_events(
                lines,
                ctx,
                s0,
                n,
            ),
        spec_outcome_eq(spec_trace_outcome(lines, ctx, s0, n), outcome),
{
    // First show spec_trace_outcome passes the exact-length test.
    // Sequence uniqueness then follows from equality to the same collector;
    // determinacy ties that endpoint to the supplied outcome, even for faults.
    lemma_trace_ends_with_outcome_fn(lines, ctx, s0, n, outcome);
    lemma_trace_ends_deterministic(
        lines,
        ctx,
        s0,
        n,
        spec_trace_outcome(lines, ctx, s0, n),
        outcome,
    );
}

/// A run cannot reach a non-Next outcome at two different lengths.
pub(crate) proof fn lemma_trace_length_unique(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
    n: nat,
    m: nat,
    a: StepOutcome,
    b: StepOutcome,
)
    requires
        spec_trace_ends(lines, ctx, s, n, a),
        spec_trace_ends(lines, ctx, s, m, b),
    ensures
        n == m,
    decreases n,
{
    // If exactly one count were zero the same fetch would have to stop and
    // advance. Otherwise strip a shared Next until both counts reach zero.
    if n > 0 && m > 0 {
        match spec_step(lines, ctx, s) {
            StepOutcome::Next(t) => lemma_trace_length_unique(
                lines,
                ctx,
                t,
                (n - 1) as nat,
                (m - 1) as nat,
                a,
                b,
            ),
            _ => {},
        }
    }
}

/// Determinacy does not depend on a caller choosing the same trace length.
pub proof fn lemma_trace_events_unique(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s0: ThreadState,
    n: nat,
    m: nat,
    events1: Seq<MemoryEvent>,
    events2: Seq<MemoryEvent>,
)
    requires
        spec_trace_events(lines, ctx, s0, n, events1),
        spec_trace_events(lines, ctx, s0, m, events2),
    ensures
        n == m,
        events1 == events2,
{
    lemma_trace_length_unique(
        lines,
        ctx,
        s0,
        n,
        m,
        spec_trace_outcome(lines, ctx, s0, n),
        spec_trace_outcome(lines, ctx, s0, m),
    );
}

/// A lookup returning `Some(idx)` points to an actual `Label` line with the requested id.
pub proof fn lemma_find_label_from_sound(lines: Seq<FlatPtxLine>, target: u32, idx: nat, found: nat)
    requires
        spec_find_label_from(lines, target, idx) == Some(found),
    ensures
        idx <= found < lines.len(),
        lines[found as int] == (FlatPtxLine::Label { id: target }),
    decreases lines.len() - idx,
{
    if idx >= lines.len() {
    } else {
        match lines[idx as int] {
            FlatPtxLine::Label { id } => {
                if id == target {
                    assert(found == idx);
                } else {
                    lemma_find_label_from_sound(lines, target, (idx + 1) as nat, found);
                }
            },
            _ => {
                lemma_find_label_from_sound(lines, target, (idx + 1) as nat, found);
            },
        }
    }
}

pub proof fn lemma_find_label_sound(lines: Seq<FlatPtxLine>, target: u32, found: nat)
    requires
        spec_find_label(lines, target) == Some(found),
    ensures
        found < lines.len(),
        lines[found as int] == (FlatPtxLine::Label { id: target }),
{
    lemma_find_label_from_sound(lines, target, 0, found);
}

/// Completeness: if the sequence contains a label with id `target`, lookup finds one.
pub proof fn lemma_find_label_from_complete(
    lines: Seq<FlatPtxLine>,
    target: u32,
    idx: nat,
    present: nat,
)
    requires
        idx <= present < lines.len(),
        lines[present as int] == (FlatPtxLine::Label { id: target }),
    ensures
        spec_find_label_from(lines, target, idx) is Some,
    decreases lines.len() - idx,
{
    if idx >= lines.len() {
    } else {
        if idx == present {
            assert(lines[idx as int] == (FlatPtxLine::Label { id: target }));
        } else {
            match lines[idx as int] {
                FlatPtxLine::Label { id } => {
                    if id == target {
                    } else {
                        lemma_find_label_from_complete(lines, target, (idx + 1) as nat, present);
                    }
                },
                _ => {
                    lemma_find_label_from_complete(lines, target, (idx + 1) as nat, present);
                },
            }
        }
    }
}

/// `spec_first_uninit_byte` returns `None` exactly when all requested bytes are initialized.
pub proof fn lemma_first_uninit_byte_none_iff_initialized(mem: Map<int, int>, addr: int, width: nat)
    ensures
        (spec_first_uninit_byte(mem, addr, width) is None) <==> spec_bytes_initialized(
            mem,
            addr,
            width,
        ),
    decreases width,
{
    if width == 0 {
    } else if !mem.dom().contains(addr) {
        assert(spec_first_uninit_byte(mem, addr, width) == Some(addr));
    } else {
        lemma_first_uninit_byte_none_iff_initialized(mem, addr + 1, (width - 1) as nat);
    }
}

/// Initial thread state is well formed whenever the initial byte map is well formed.
pub proof fn lemma_initial_state_well_formed(prog: &KernelProgram, mem: Map<int, int>)
    requires
        spec_mem_well_formed(mem),
    ensures
        spec_state_well_formed(spec_initial_state_for_program(prog, mem)),
        spec_state_reg_counts_match(spec_initial_state_for_program(prog, mem), prog),
{
    broadcast use vstd::seq::group_seq_lemmas;

    let s = spec_initial_state_for_program(prog, mem);
    assert(s.h.len() == prog.reg_h_count as nat);
    assert(s.r.len() == prog.reg_r_count as nat);
    assert(s.rd.len() == prog.reg_rd_count as nat);
    assert(s.f.len() == prog.reg_f_count as nat);
    assert forall|i: int| 0 <= i < s.h.len() implies match #[trigger] s.h[i] {
        Some(v) => 0 <= v && v < 65536,
        None => true,
    } by {
        assert(s.h[i] is None);
    }
    assert forall|i: int| 0 <= i < s.r.len() implies match #[trigger] s.r[i] {
        Some(v) => 0 <= v && v < 4294967296,
        None => true,
    } by {
        assert(s.r[i] is None);
    }
    assert forall|i: int| 0 <= i < s.rd.len() implies match #[trigger] s.rd[i] {
        Some(v) => 0 <= v && v < 18446744073709551616,
        None => true,
    } by {
        assert(s.rd[i] is None);
    }
    assert forall|i: int| 0 <= i < s.f.len() implies match #[trigger] s.f[i] {
        Some(v) => 0 <= v && v < 4294967296,
        None => true,
    } by {
        assert(s.f[i] is None);
    }
}

} // verus!
