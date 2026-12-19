//! One CTA's physical `mbarrier` operands and one lowered parity-wait attempt.
//! Addresses name storage, not dynamic generations. `ready` is the result of
//! this try only; the service must justify it for the returned address and bit.
use crate::ir::*;
use crate::launch::placement::{self, Placement};
use crate::launch::*;
use crate::machine::*;
use crate::operational::*;
use crate::warp::matrix::SharedRange;
use vstd::prelude::*;

pub mod operation;
pub mod phase;
pub mod publication;
pub mod tile;

verus! {

/// The entire `.b64` object must lie in one bound static byte array. In
/// particular neither alignment padding nor the launch budget supplies bytes.
pub open spec fn covers(l: &CoreLaunch, p: Placement, id: u32, a: int) -> bool {
    match placement::binding(l, p, id) {
        Some(r) => r.base <= a && a + 8 <= r.base + r.bytes,
        None => false,
    }
}

/// Absolute CTA byte address. A symbol names the base, whereas a register
/// can also name an aligned interior object in the same placement.
pub open spec fn resolve_target(
    l: &CoreLaunch,
    p: Placement,
    s: ThreadState,
    target: MbarTarget,
) -> Option<int> {
    match target {
        MbarTarget::StaticRegion { region_id } => match placement::binding(l, p, region_id) {
            Some(r) if r.bytes >= 8 => Some(r.base as int),
            _ => None,
        },
        MbarTarget::AddrReg { addr } => match spec_current_r(s, addr) {
            Ok(a) if a % 8 == 0 && (exists|id: u32| covers(l, p, id, a)) => Some(a),
            _ => None,
        },
    }
}

pub proof fn lemma_resolved(
    l: &CoreLaunch,
    p: Placement,
    s: ThreadState,
    target: MbarTarget,
    a: int,
) -> (id: u32)
    requires
        resolve_target(l, p, s, target) == Some(a),
    ensures
        placement::admissible(l, p),
        covers(l, p, id, a),
        0 <= a && a % 8 == 0 && a + 8 <= 4294967296,
        match target {
            MbarTarget::StaticRegion { region_id } => id == region_id && a == placement::binding(
                l,
                p,
                id,
            )->Some_0.base,
            MbarTarget::AddrReg { addr } => spec_current_r(s, addr) == Ok(a),
        },
{
    let id = match target {
        MbarTarget::StaticRegion { region_id } => region_id,
        MbarTarget::AddrReg { .. } => choose|id: u32| covers(l, p, id, a),
    };
    assert(covers(l, p, id, a));
    placement::lemma_bound_region(l, p, id, placement::binding(l, p, id)->Some_0);
    id
}

/// No assumption that the indirect operand still contains an earlier base.
pub proof fn lemma_same_object(
    l: &CoreLaunch,
    p: Placement,
    id: u32,
    r: SharedRange,
    s: ThreadState,
    addr: Reg32,
)
    requires
        placement::binding(l, p, id) == Some(r),
        r.bytes >= 8,
    ensures
        resolve_target(l, p, s, MbarTarget::StaticRegion { region_id: id }) == Some(r.base as int),
        resolve_target(l, p, s, MbarTarget::AddrReg { addr }) == Some(r.base as int)
            <==> spec_current_r(s, addr) == Ok(r.base as int),
{
    placement::lemma_bound_region(l, p, id, r);
    assert(covers(l, p, id, r.base as int));
}

// Separation follows from alignment alone, even for two interior addresses
// in the same region. No comparison of placement slots is needed.
proof fn aligned_barrier_words(a: int, b: int)
    requires
        a % 8 == 0,
        b % 8 == 0,
    ensures
        a == b || a + 8 <= b || b + 8 <= a,
{
}

pub proof fn lemma_disjoint_or_identical(
    l: &CoreLaunch,
    p: Placement,
    s: ThreadState,
    x: MbarTarget,
    t: ThreadState,
    y: MbarTarget,
    a: int,
    b: int,
)
    requires
        resolve_target(l, p, s, x) == Some(a),
        resolve_target(l, p, t, y) == Some(b),
    ensures
        a == b || a + 8 <= b || b + 8 <= a,
{
    lemma_resolved(l, p, s, x, a);
    lemma_resolved(l, p, t, y, b);
    aligned_barrier_words(a, b);
}

/// Do not truncate a register or immediate to its low bit.
pub open spec fn resolve_parity(s: ThreadState, parity: ParityOperand) -> Option<int> {
    let value = match parity {
        ParityOperand::Imm { val } => Ok(val as int),
        ParityOperand::Reg { reg } => spec_current_r(s, reg),
    };
    match value {
        Ok(bit) if bit == 0 || bit == 1 => Some(bit),
        _ => None,
    }
}

pub ghost struct Attempt {
    pub address: int,
    pub parity: int,
    pub post: ThreadState,
}

/// Fetch just the try instruction. This is the only non-scalar transition
/// in the retry sequence. A rejected attempt supplies no successor.
pub open spec fn try_wait(
    l: &CoreLaunch,
    p: Placement,
    lines: Seq<FlatPtxLine>,
    s: ThreadState,
    ready: bool,
) -> Option<Attempt> {
    if s.pc >= lines.len() || !spec_state_well_formed(s) {
        None
    } else {
        match lines[s.pc as int] {
            FlatPtxLine::Inst { inst: KernelInst::MbarrierWaitParity { target, parity, pred } } => {
                match (
                    resolve_target(l, p, s, target),
                    resolve_parity(s, parity),
                    spec_commit_p(s, pred, Ok(ready)),
                ) {
                    (Some(address), Some(bit), Ok(t)) => Some(
                        Attempt { address, parity: bit, post: spec_with_pc(t, s.pc + 1) },
                    ),
                    _ => None,
                }
            },
            _ => None,
        }
    }
}

/// Check the actual retry PC as well as the printed label ID. In particular
/// a duplicate earlier label cannot redirect a failed try elsewhere.
pub open spec fn wait_layout(lines: Seq<FlatPtxLine>, pc: nat) -> bool {
    &&& pc + 2 < lines.len()
    &&& match (lines[pc as int], lines[pc as int + 1]) {
        (
            FlatPtxLine::Label { id },
            FlatPtxLine::Inst { inst: KernelInst::MbarrierWaitParity { pred, .. } },
        ) => {
            &&& lines[pc as int + 2] == (FlatPtxLine::BranchIf {
                pred,
                negated: true,
                target_label: id,
            })
            &&& spec_find_label(lines, id) == Some(pc)
        },
        _ => false,
    }
}

/// Also applies inside nested control flow: the label counter need not be the PC.
pub proof fn lemma_lowered_wait(
    before: Seq<FlatPtxLine>,
    body: Seq<KernelStmt>,
    after: Seq<FlatPtxLine>,
    start: nat,
)
    requires
        body.len() > 0,
        body[0] is Inst && body[0]->Inst_inst is MbarrierWaitParity,
        start < u32::MAX,
        spec_labels_unique(before + spec_lower_body(body, start) + after),
    ensures
        ({
            let lines = before + spec_lower_body(body, start) + after;
            &&& wait_layout(lines, before.len())
            &&& lines[before.len() as int] == (FlatPtxLine::Label { id: start as u32 })
            &&& lines[before.len() as int + 1] == (FlatPtxLine::Inst { inst: body[0]->Inst_inst })
        }),
{
    let lines = before + spec_lower_body(body, start) + after;
    let id = start as u32;
    lemma_find_label_from_complete(lines, id, 0, before.len());
    lemma_find_label_sound(lines, id, spec_find_label(lines, id)->Some_0);
}

/// Compose two ordinary steps around exactly one try, starting at the label.
/// This is not an atomicity requirement on service of those three lines.
pub open spec fn retry(
    l: &CoreLaunch,
    p: Placement,
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
    ready: bool,
) -> Option<Attempt> {
    if ctx.target_arch != l.target_arch || !wait_layout(lines, s.pc) {
        None
    } else {
        match spec_step(lines, ctx, s) {
            StepOutcome::Next(t) => match try_wait(l, p, lines, t, ready) {
                Some(x) => match spec_step(lines, ctx, x.post) {
                    StepOutcome::Next(post) => Some(Attempt { post, ..x }),
                    _ => None,
                },
                None => None,
            },
            _ => None,
        }
    }
}

/// Both outcomes write the destination even if its old value disagreed or
/// was uninitialized. Invalid operands fault before either branch outcome.
pub proof fn lemma_retry(
    l: &CoreLaunch,
    p: Placement,
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
    ready: bool,
    target: MbarTarget,
    parity: ParityOperand,
    pred: Pred,
)
    requires
        wait_layout(lines, s.pc),
        lines[s.pc as int + 1] == (FlatPtxLine::Inst {
            inst: KernelInst::MbarrierWaitParity { target, parity, pred },
        }),
    ensures
        ({
            let t = spec_with_pc(s, s.pc + 1);
            let address = resolve_target(l, p, s, target);
            let bit = resolve_parity(s, parity);
            let result = retry(l, p, lines, ctx, s, ready);
            &&& spec_step(lines, ctx, s) == StepOutcome::Next(t)
            &&& spec_step(lines, ctx, t) is Faulted
            &&& result is Some <==> (ctx.target_arch == l.target_arch && spec_state_well_formed(s)
                && pred.id < s.p.len() && address is Some && bit is Some)
            &&& if let Some(x) = result {
                let u = spec_with_pc(spec_set_p(s, pred.id, ready), s.pc + 2);
                let v = x.post;
                &&& address == Some(x.address) && bit == Some(x.parity)
                &&& try_wait(l, p, lines, t, ready) == Some(Attempt { post: u, ..x })
                &&& spec_step(lines, ctx, u) == StepOutcome::Next(v)
                &&& v == spec_with_pc(
                    u,
                    if ready {
                        s.pc + 3
                    } else {
                        s.pc
                    },
                )
                &&& spec_current_p(v, pred) == Ok(ready)
                &&& v.p == s.p.update(pred.id as int, Some(ready))
                &&& v.r == s.r && v.h == s.h && v.rd == s.rd && v.f == s.f
                &&& v.mem == s.mem && v.scalar_ordinal == s.scalar_ordinal
                &&& spec_state_well_formed(v) && spec_same_register_shape(s, v)
            } else {
                ctx.target_arch == l.target_arch ==> try_wait(l, p, lines, t, ready) is None
            }
        }),
{
    hide(spec_exec_inst);
    let t = spec_with_pc(s, s.pc + 1);
    lemma_unsupported_inst_faults(lines[s.pc as int + 1]->Inst_inst, ctx, t);
    assert(spec_step(lines, ctx, s) == StepOutcome::Next(t));
    if pred.id < s.p.len() {
        let u = spec_with_pc(spec_set_p(s, pred.id, ready), s.pc + 2);
        assert(spec_current_p(u, pred) == Ok(ready));
        assert(spec_step(lines, ctx, u) == StepOutcome::Next(
            spec_with_pc(
                u,
                if ready {
                    s.pc + 3
                } else {
                    s.pc
                },
            ),
        ));
    }
}

// The caller supplies Vec storage only. Prove placement, resolution, and
// both control-flow outcomes rather than assuming an admissible example.
spec fn example(l: &CoreLaunch, n: u32) -> bool {
    let ds = l.shared_regions@;
    &&& l.entry_name@ == seq![b'k'] && l.params@.len() == 0
    &&& l.target_arch == TargetArch::Sm90a
    &&& l.static_smem_bytes == n && l.max_smem_limit == 64 && l.dynamic_smem_bytes == 0
    &&& ds.len() == 1
    &&& ds[0].region_id == 91 && ds[0].name@ == seq![b'x'] && ds[0].count == n
    &&& !ds[0].is_extern && ds[0].align_bytes == 16 && ds[0].elem_bytes == 1
    &&& ds[0].elem_kind == SharedElemKind::B8
}

proof fn placed(l: &CoreLaunch, n: u32) -> (p: Placement)
    requires
        example(l, n),
        1 <= n <= 48,
    ensures
        placement::binding(l, p, 91) == Some(SharedRange { base: 80, bytes: n as nat }),
{
    reveal_with_fuel(placement::declared_bytes, 2);
    let p = Placement { origin: 64, offsets: seq![16nat] };
    assert(placement::sizes(l) =~= seq![n as nat]);
    assert(placement::admissible(l, p));
    placement::lemma_binding(l, p, 0);
    p
}

proof fn short_symbol(l: &CoreLaunch)
    requires
        example(l, 7),
{
    let p = placed(l, 7);
    let s = spec_initial_state_for_counts(0, 0, 0, 0, 0, Map::empty());
    assert(resolve_target(l, p, s, MbarTarget::StaticRegion { region_id: 91 }) is None);
}

proof fn address_controls(l: &CoreLaunch)
    requires
        example(l, 23),
{
    let p = placed(l, 23);
    let s = spec_initial_state_for_counts(0, 0, 1, 0, 0, Map::empty());
    let addr = Reg32 { id: 0 };
    let indirect = MbarTarget::AddrReg { addr };
    let direct = MbarTarget::StaticRegion { region_id: 91 };
    assert(resolve_target(l, p, s, indirect) is None);
    assert(resolve_target(l, p, s, MbarTarget::StaticRegion { region_id: 0 }) is None);
    assert(resolve_target(l, p, s, direct) == Some(80int));
    assert(covers(l, p, 91, 80) && covers(l, p, 91, 88));
    assert(resolve_target(l, p, spec_set_r(s, 0, 80), indirect) == Some(80int));
    let other = spec_set_r(s, 0, 88);
    assert(resolve_target(l, p, other, indirect) == Some(88int));
    assert(resolve_target(l, p, other, indirect) != resolve_target(l, p, other, direct));
    assert forall|id: u32, a: int| #[trigger] covers(l, p, id, a) implies 80 <= a && a + 8
        <= 103 by {
        placement::lemma_bound_region(l, p, id, placement::binding(l, p, id)->Some_0);
    }
    assert(resolve_target(l, p, spec_set_r(s, 0, 72), indirect) is None);
    assert(resolve_target(l, p, spec_set_r(s, 0, 84), indirect) is None);
    assert(resolve_target(l, p, spec_set_r(s, 0, 96), indirect) is None);
    assert(resolve_target(l, p, spec_set_r(s, 0, 104), indirect) is None);
}

proof fn retry_controls(l: &CoreLaunch, ctx: ThreadContext)
    requires
        example(l, 23),
        ctx.target_arch == l.target_arch,
{
    hide(spec_exec_inst);
    let p = placed(l, 23);
    let pred = Pred { id: 0 };
    let parity = ParityOperand::Reg { reg: Reg32 { id: 0 } };
    let target = MbarTarget::StaticRegion { region_id: 91 };
    let inst = KernelInst::MbarrierWaitParity { target, parity, pred };
    let body = seq![KernelStmt::Inst { site_id: 7, inst }];
    let lines = spec_lower_body(body, 3) + seq![FlatPtxLine::Ret];
    reveal_with_fuel(spec_lower_body, 2);
    assert(spec_labels_unique(lines));
    lemma_lowered_wait(Seq::empty(), body, seq![FlatPtxLine::Ret], 3);
    let init = spec_initial_state_for_counts(1, 0, 1, 0, 0, Map::empty());
    assert(resolve_parity(init, ParityOperand::Imm { val: 0 }) == Some(0int));
    assert(resolve_parity(init, ParityOperand::Imm { val: 2 }) is None);
    assert(resolve_parity(init, parity) is None);
    assert(retry(l, p, lines, ctx, init, true) is None);
    assert(retry(l, p, lines, ctx, spec_set_r(init, 0, 3), false) is None);
    let s = spec_set_r(init, 0, 1);
    assert(spec_state_well_formed(s));
    lemma_retry(l, p, lines, ctx, s, false, target, parity, pred);
    let back = retry(l, p, lines, ctx, s, false);
    assert(back == Some(Attempt { address: 80, parity: 1, post: spec_set_p(s, 0, false) }));
    let t = back->Some_0.post;
    lemma_retry(l, p, lines, ctx, t, true, target, parity, pred);
    let done = retry(l, p, lines, ctx, t, true);
    assert(done == Some(
        Attempt { address: 80, parity: 1, post: spec_with_pc(spec_set_p(t, 0, true), 3) },
    ));
    assert(lines[done->Some_0.post.pc as int] is Ret);
    assert(retry(l, p, lines, ctx, ThreadState { p: Seq::empty(), ..s }, true) is None);
    let bad = lines.update(2, FlatPtxLine::BranchIf { pred, negated: true, target_label: 4 });
    assert(retry(l, p, bad, ctx, s, true) is None);
}

} // verus!
