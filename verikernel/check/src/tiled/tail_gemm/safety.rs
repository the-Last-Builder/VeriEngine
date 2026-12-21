//! Lift the safety checks for every scalar and converged collective transition.
//! The extra commits and partial wait are enabled for the entire CTA.
use super::scalar_frame::*;
use super::simulation::*;
use crate::tiled::pipeline::cta_wf::*;

verus! {

pub open spec fn aligned_safe(b: Block, d: Change, z: Sync, h: nat) -> bool {
    &&& b.ctx.len() == 128 && d.valid() && d.b.scheduled()
    &&& d.synced(z, h) && cta_threads_well_formed(z.y)
    &&& b.safe(d.a, z.x)
}

proof fn individual(b: Block, d: Change, z: Sync, h: nat, t: int)
    requires
        aligned_safe(b, d, z, h),
        0 <= t < 128,
    ensures
        ({
            let th = z.y.threads[t];
            &&& th.pc < d.b.lines.len() && spec_state_well_formed(th)
            &&& match d.b.lines[th.pc as int] {
                FlatPtxLine::Ret => true,
                line if line_in_scope(line, CollectiveScope::Block) || line_in_scope(
                    line,
                    CollectiveScope::Warp,
                ) || line_in_scope(line, CollectiveScope::Warpgroup) => true,
                _ => exists|v: CtaState| #[trigger]
                    cta_step_single_thread(
                        &b.s,
                        &b.l,
                        &b.inp,
                        b.place(),
                        d.b.lines,
                        b.ctx,
                        z.y,
                        v,
                        t,
                    ),
            }
        }),
{
    let r = d.a;
    let x = z.x;
    let pc = x.threads[t].pc;
    reveal(cta_state_safe);
    r.classify(pc);
    if h != 0 {
        assert(z.y.threads[t].pc == h);
        d.b.classify(h);
        assert(line_in_scope(d.b.at(h), CollectiveScope::Warpgroup));
    } else {
        assert(!r.inside(pc));
        let line = r.at(pc);
        assert(line == d.b.at(pc));
        if !(line is Ret || line_in_scope(line, CollectiveScope::Block) || line_in_scope(
            line,
            CollectiveScope::Warpgroup,
        )) {
            let u = choose|u: CtaState| #[trigger]
                cta_step_single_thread(&b.s, &b.l, &b.inp, b.place(), r.lines, b.ctx, x, u, t);
            let a = Single { b, d, z, u, t };
            a.transfer();
            let v = choose|v: CtaState| #[trigger] a.matches(v);
            assert(cta_step_single_thread(
                &b.s,
                &b.l,
                &b.inp,
                b.place(),
                d.b.lines,
                b.ctx,
                z.y,
                v,
                t,
            ));
        }
    }
}

proof fn collective(b: Block, d: Change, z: Sync, h: nat, i: nat)
    requires
        aligned_safe(b, d, z, h),
        i < d.b.lines.len(),
        poised(z.y, i),
        line_in_scope(d.b.at(i), CollectiveScope::Warpgroup),
    ensures
        exists|v: CtaState| #[trigger]
            cta_step_warpgroup(&b.l, b.svc, b.c, b.place(), d.b.lines, z.y, v, 0, i),
{
    let r = d.a;
    let x = z.x;
    reveal(cta_state_safe);
    assert(z.y.threads[0].pc == i);
    if r.extra(i) {
        if h == 0 {
            assert(!d.b.inside(i));
            assert(false);
        }
        assert(i == h);
        z.reverse(d, h);
        let v = d.b.early(z.y, i);
        d.flip().extra_step(b, z.flip(), i, v);
        assert(cta_step_warpgroup(&b.l, b.svc, b.c, b.place(), d.b.lines, z.y, v, 0, i));
    } else {
        r.classify(i);
        assert(r.at(i) == d.b.at(i));
        assert(x.threads[0].pc == i);
        reveal(spec_setmaxnreg_inc_wait_safe);
        let g0 = 0int;
        assert forall|t: int| 0 <= t < 128 implies (#[trigger] x.threads[128 * g0 + t]).pc == i by {
            assert(x.threads[t].pc == i);
        }
        assert(!spec_setmaxnreg_inc_wait_safe(&b.l, r.lines, x, b.ctx.len(), g0, i));
        assert(exists|u: CtaState| #[trigger]
            cta_step_warpgroup(&b.l, b.svc, b.c, b.place(), d.a.lines, x, u, g0, i));
        let u = choose|u: CtaState| #[trigger]
            cta_step_warpgroup(&b.l, b.svc, b.c, b.place(), d.a.lines, x, u, 0, i);
        d.match_group(b, z, u, h, i);
        let p = choose|p: (CtaState, Epoch, nat)| #[trigger] d.paired_step(b, z, u, i, p);
        assert(cta_step_warpgroup(&b.l, b.svc, b.c, b.place(), d.b.lines, z.y, p.0, 0, i));
    }
}

pub proof fn safety(b: Block, d: Change, z: Sync, h: nat)
    requires
        aligned_safe(b, d, z, h),
    ensures
        b.safe(d.b, z.y),
{
    let r = d.b;
    let x = z.x;
    let y = z.y;
    reveal(cta_state_safe);

    assert forall|i: nat| i < r.lines.len() implies !line_in_scope(
        #[trigger] r.at(i),
        CollectiveScope::Warp,
    ) by {
        r.classify(i);
    }
    assert forall|t: int| 0 <= t < 128 implies {
        let th = #[trigger] y.threads[t];
        &&& th.pc < r.lines.len() && spec_state_well_formed(th)
        &&& !line_in_scope(r.at(th.pc), CollectiveScope::Warp)
        &&& !(r.at(th.pc) is Inst && r.at(th.pc)->Inst_inst is BulkWaitGroup)
        &&& match r.lines[th.pc as int] {
            FlatPtxLine::Ret => true,
            line if line_in_scope(line, CollectiveScope::Block) || line_in_scope(
                line,
                CollectiveScope::Warp,
            ) || line_in_scope(line, CollectiveScope::Warpgroup) => true,
            _ => exists|v: CtaState| #[trigger]
                cta_step_single_thread(&b.s, &b.l, &b.inp, b.place(), r.lines, b.ctx, y, v, t),
        }
    } by {
        individual(b, d, z, h, t);
        r.classify(y.threads[t].pc);
    }
    assert forall|g: int| 0 <= g && 32 * g + 32 <= 128 implies !line_in_scope(
        r.at((#[trigger] y.threads[32 * g]).pc),
        CollectiveScope::Warp,
    ) by {
        r.classify(y.threads[32 * g].pc);
    }
    assert forall|g: int| 0 <= g && 128 * g + 128 <= 128 implies {
        let i = (#[trigger] y.threads[128 * g]).pc;
        (i < r.lines.len() && line_in_scope(r.lines[i as int], CollectiveScope::Warpgroup) && (
        forall|t: int| 0 <= t < 128 ==> (#[trigger] y.threads[128 * g + t]).pc == i)) ==> (exists|
            v: CtaState,
        | #[trigger]
            cta_step_warpgroup(&b.l, b.svc, b.c, b.place(), r.lines, y, v, g, i))
    } by {
        let i = y.threads[128 * g].pc;
        assert(g == 0);
        if i < r.lines.len() && line_in_scope(r.at(i), CollectiveScope::Warpgroup) && (forall|
            t: int,
        |
            0 <= t < 128 ==> (#[trigger] y.threads[128 * g + t]).pc == i) {
            assert forall|t: int| 0 <= t < 128 implies (#[trigger] y.threads[t]).pc == i by {
                assert(y.threads[128 * g + t].pc == i);
            }
            collective(b, d, z, h, i);
        }
    }
    let pc = y.threads[0].pc;
    if pc < r.lines.len() && poised(y, pc) {
        if line_in_scope(r.at(pc), CollectiveScope::Warpgroup) {
            collective(b, d, z, h, pc);
        }
        if r.at(pc) == (FlatPtxLine::Inst { inst: KernelInst::BarSync }) {
            r.classify(pc);
            r.classify(y.threads[0].pc);
            assert(!r.inside(pc));
            assert(h == 0);
            assert(d.a.at(pc) == r.at(pc));
        }
    }
}

} // verus!
