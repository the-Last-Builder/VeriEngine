//! Equal words do not license a different register, write, or source cell.
use super::*;

verus! {

// Includes swapping adjacent rows of V, also when either key is masked.
proof fn swapped(
    r: Run,
    e: weighted::Environment,
    row: grouped::Row,
    b: Inputs,
    s: Schedule,
    f: Fold,
    j: int,
    other: int,
)
    requires
        r.bound(e),
        row.legal(),
        0 <= j < row.time,
        0 <= other < row.time,
        j != other,
        live::original(r, e, f.loads[j], Cell { buf: b.v, index: row.position(other) }),
    ensures
        !f.wired(r, e, row, b, s),
{
    hide(Run::bound);
    hide(live::original);
    hide(live::load);
    hide(Fold::carries);
    hide(trace::clear);
    if f.wired(r, e, row, b, s) {
        grouped::lemma_domains(row, j, 0);
        grouped::lemma_domains(row, other, 0);
        assert(row.position(j) != row.position(other));
        let a = Cell { buf: b.v, index: row.position(j) };
        let c = Cell { buf: b.v, index: row.position(other) };
        assert(f.sites[j].consumes(r, e, f.loads[j], a, s.visits[j]));
        input::lemma_distinct(r, e, a, c, f.loads[j], f.loads[j]);
    }
}

// Substituting zero for V or omitting its read is not justified by a
// zero selected weight. The load must precede even the masked select.
proof fn masked(
    r: Run,
    e: weighted::Environment,
    row: grouped::Row,
    b: Inputs,
    s: Schedule,
    f: Fold,
    j: int,
)
    requires
        0 <= j < row.time,
        row.i() < j,
        f.loads[j] >= s.visits[j].at || r.event(f.loads[j]) is None,
    ensures
        !f.wired(r, e, row, b, s),
{
    hide(Run::event);
    hide(live::load);
    hide(Fold::carries);
    hide(trace::clear);
    hide(ownership::event_at);
    if f.wired(r, e, row, b, s) {
        assert(f.sites[j].consumes(
            r,
            e,
            f.loads[j],
            Cell { buf: b.v, index: row.position(j) },
            s.visits[j],
        ));
    }
}

proof fn clobber(r: Run, e: weighted::Environment, site: Site, load: nat, c: Cell, v: Visit, k: nat)
    requires
        k < site.at,
        ({
            let dst = trace::destination(r.lines[r.before(k).pc as int]);
            (v.result().at < k && dst == Some(v.result().reg)) || (load < k && dst == Some(
                site.regs.value,
            ))
        }),
    ensures
        !site.consumes(r, e, load, c, v),
{
    hide(spec_trace_state_after);
    hide(trace::destination);
    hide(live::original);
}

proof fn wrong_weight(
    r: Run,
    e: weighted::Environment,
    site: Site,
    load: nat,
    c: Cell,
    v: Visit,
    prior: Pair,
)
    requires
        (r.lines[r.before(site.at).pc as int] matches FlatPtxLine::Inst {
            inst: KernelInst::FmaRnF32 { a_f, .. },
        } && a_f != v.result().reg) || (r.lines[r.before(site.at).pc as int
            + 1] matches FlatPtxLine::Inst {
            inst: KernelInst::AddRnF32 { rhs_f32: F32Operand::Reg { reg }, .. },
        } && reg != v.result().reg),
    ensures
        !(site.consumes(r, e, load, c, v) && site.row(r).ready(r.lines, r.before(site.at), prior)),
{
    hide(spec_trace_state_after);
    hide(live::load);
    hide(live::original);
    hide(trace::clear);
}

} // verus!
