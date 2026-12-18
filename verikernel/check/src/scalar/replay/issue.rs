//! Service one reached warp. The first stop in a sweep fixes the barrier PC
//! (or retirement); subsequent warps must reach that same stop before release.
use super::{
    banks::Warp,
    fragments::shared::{events, Shared},
    witness::*,
    *,
};
use verikernel_model::satisfaction::{
    grid::{cta, joint},
    grouped::realization::*,
};
use verimath_check::graph::formula::*;

verus! {

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Cursor {
    pub g: usize,
    pub barrier: Option<usize>,
}

impl Cursor {
    pub(super) open spec fn boundary(self) -> Option<Option<nat>> {
        if self.g == 0 {
            None
        } else {
            Some(
                match self.barrier {
                    Some(pc) => Some(pc as nat),
                    None => None,
                },
            )
        }
    }
}

spec fn transfer(
    k: &Prepared,
    u: int,
    a: &Warp,
    d: &Warp,
    before: &Shared,
    after: &Shared,
    epoch: usize,
    cur: Cursor,
    next: Cursor,
) -> bool {
    let pc = a.pc;
    &&& pc < k.module.lines@.len()
    &&& match k.module.lines@[pc as int] {
        FlatPtxLine::Ret => {
            &&& cur.g == 0 || cur.barrier is None
            &&& next.g == cur.g + 1 && next.barrier is None
            &&& *d == *a && *after == *before
        },
        FlatPtxLine::Inst { inst: KernelInst::BarSync } => {
            &&& cur.g == 0 || cur.barrier == Some(pc)
            &&& next.g == cur.g + 1 && next.barrier == Some(pc)
            &&& *after == *before
            &&& d.lanes@ == a.lanes@ && d.pairs@ == a.pairs@ && d.coords == a.coords
            &&& d.pc == pc + 1 && d.steps == a.steps + 1
        },
        FlatPtxLine::Inst {
            inst: KernelInst::LdMatrixX4B16 { .. }
            | KernelInst::StMatrixX4B16 { .. },
        } => {
            &&& next == cur
            &&& issue_memory::transfer(k, a, d, before, after, epoch)
        },
        _ => next == cur && *after == *before && issued::transfer(k, u, a, d),
    }
}

fn advance(
    guide: &mut Guide,
    k: &Prepared,
    a: &mut Warp,
    shared: &mut Shared,
    epoch: usize,
    cur: Cursor,
    Ghost(c): Ghost<int>,
) -> (out: Result<Cursor, Stop>)
    requires
        old(guide).sound(&k.contract),
        k.jumps.bound(k.module.lines@),
        old(shared).valid(),
        positioned(&k.launch, c, cur.g as int, old(a)),
        cur.g < usize::MAX,
    ensures
        final(guide).sound(&k.contract),
        out is Ok ==> {
            &&& final(shared).valid()
            &&& positioned(&k.launch, c, cur.g as int, final(a))
            &&& transfer(
                k,
                ordinal(&k.launch, c, cur.g as int),
                old(a),
                final(a),
                old(shared),
                final(shared),
                epoch,
                cur,
                out->Ok_0,
            )
        },
{
    let pc = a.pc;
    if pc >= k.module.lines.len() {
        return Err(Stop::MissingReturn);
    }
    match &k.module.lines[pc] {
        FlatPtxLine::Ret => {
            if cur.g != 0 && cur.barrier.is_some() {
                return Err(Stop::Barrier { pc, expected: cur.barrier });
            }
            Ok(Cursor { g: cur.g + 1, barrier: None })
        },
        FlatPtxLine::Inst { inst: KernelInst::BarSync } => {
            if cur.g != 0 && !matches!(cur.barrier, Some(first) if first == pc) {
                return Err(Stop::Barrier { pc, expected: cur.barrier });
            }
            if a.steps == usize::MAX {
                return Err(Stop::Budget { pc, steps: a.steps });
            }
            a.pc += 1;
            a.steps += 1;
            Ok(Cursor { g: cur.g + 1, barrier: Some(pc) })
        },
        FlatPtxLine::Inst {
            inst: KernelInst::LdMatrixX4B16 { .. }
            | KernelInst::StMatrixX4B16 { .. },
        } => {
            issue_memory::advance(k, a, shared, epoch)?;
            Ok(cur)
        },
        _ => {
            issued::advance(guide, k, a, Ghost(ordinal(&k.launch, c, cur.g as int)))?;
            Ok(cur)
        },
    }
}

/// The register projection, shared events and execution cursor all refer to
/// the same successor. No independent choices for individual projections.
proof fn lemma_issue(
    k: &Prepared,
    c: int,
    ws: Seq<Warp>,
    d: &Warp,
    before: &Shared,
    after: &Shared,
    epoch: usize,
    cur: Cursor,
    next: Cursor,
    done: Seq<int>,
    x: Invocation,
)
    requires
        running(k, c, ws, before, epoch, cur.g as int, cur.boundary(), done),
        cur.g < ws.len(),
        x.valid(k),
        transfer(
            k,
            ordinal(&k.launch, c, cur.g as int),
            &ws[cur.g as int],
            d,
            before,
            after,
            epoch,
            cur,
            next,
        ),
    ensures
        reached(
            k,
            c,
            ws.update(cur.g as int, *d),
            after,
            epoch,
            next.g as int,
            next.boundary(),
            done.push(cur.g as int),
            x,
        ),
{
    hide(execute);
    hide(service::fresh);
    hide(events::represents);
    hide(Warp::ready);
    hide(f32_binding);
    hide(kernel_lines);
    hide(static_f32);
    hide(issue_memory::transfer);
    hide(positioned);
    let g = cur.g as int;
    let a = &ws[g];
    let l = &k.launch;
    let b = x.block(k, c);
    let u = ordinal(l, c, g);
    let p = x.place;
    let q = x.requests;
    let inp = &x.inp;
    let end = cur.boundary();
    assert(reached(k, c, ws, before, epoch, g, end, done, x));
    let z = execute(l, p, b, q, done)->Some_0;
    cta::lemma_extent(l, c, grid_contexts(l, x.base, x.choices));
    assert(b.contexts.len() == 32 * b.warps && b.warps == ws.len());
    let contexts = joint::members(b.contexts, g);
    lemma_context(k, c, x, g);
    assert(a.ready(&k.contract, inp, l, p, contexts, z.xs[g].group.warp, z.views[g]));
    let t = match k.module.lines@[a.pc as int] {
        FlatPtxLine::Ret => arrival::lemma_return(
            k,
            b,
            g,
            u,
            a,
            inp,
            x.mem,
            p,
            q,
            done,
            epoch as nat,
            end,
            z,
            contexts,
        ),
        FlatPtxLine::Inst { inst: KernelInst::BarSync } => arrival::lemma_barrier(
            k,
            b,
            g,
            u,
            a,
            d,
            inp,
            x.mem,
            p,
            q,
            done,
            epoch as nat,
            end,
            z,
            contexts,
        ),
        FlatPtxLine::Inst {
            inst: KernelInst::LdMatrixX4B16 { .. }
            | KernelInst::StMatrixX4B16 { .. },
        } => issue_memory::lemma_step(k, b, g, a, d, before, after, inp, p, q, done, epoch, end, z),
        _ => issued::lemma_step(k, b, g, u, a, d, inp, x.mem, p, q, done, epoch as nat, end, z),
    };
    assert(execute(l, p, b, q, done.push(g)) == Some(t));
    assert(epochs::frontier(b, t.xs, epoch as nat, next.g as int, next.boundary()));
    service::lemma_frame(b, l, p, q, done, g, z, t);
    assert(events::represents(l, p, after.view(), t.seen, epoch, old_at(inp)));
    let updated = ws.update(g, *d);
    assert forall|h: int| 0 <= h < updated.len() implies {
        let w = #[trigger] updated[h];
        &&& w.steps == t.xs[h].group.round
        &&& w.ready(
            &k.contract,
            inp,
            l,
            p,
            joint::members(b.contexts, h),
            t.xs[h].group.warp,
            t.views[h],
        )
    } by {
        if h != g {
            assert(updated[h] == ws[h]);
            assert(h < b.warps);
            assert(t.xs[h] == z.xs[h]);
            assert(t.views[h] == z.views[h]);
        }
    }
    assert(projected(k, c, x, updated, t));
}

pub(super) fn serve(
    guide: &mut Guide,
    k: &Prepared,
    ws: &mut Vec<Warp>,
    shared: &mut Shared,
    epoch: usize,
    cur: Cursor,
    Ghost(c): Ghost<int>,
    Ghost(done): Ghost<Seq<int>>,
) -> (out: Result<Cursor, Stop>)
    requires
        old(guide).sound(&k.contract),
        cur.g < old(ws)@.len(),
        running(k, c, old(ws)@, old(shared), epoch, cur.g as int, cur.boundary(), done),
    ensures
        final(guide).sound(&k.contract),
        out is Ok ==> {
            let next = out->Ok_0;
            &&& final(ws)@.len() == old(ws)@.len()
            &&& running(
                k,
                c,
                final(ws)@,
                final(shared),
                epoch,
                next.g as int,
                next.boundary(),
                done.push(cur.g as int),
            )
        },
{
    hide(reached);
    hide(Invocation::valid);
    hide(positioned);
    hide(issue_memory::transfer);
    let next = advance(guide, k, &mut ws[cur.g], shared, epoch, cur, Ghost(c))?;
    proof {
        let g = cur.g as int;
        assert(ws@ == old(ws)@.update(g, ws@[g]));
        assert forall|h: int| 0 <= h < ws.len() implies positioned(
            &k.launch,
            c,
            h,
            &(#[trigger] ws@[h]),
        ) by {
            if h != g {
                assert(ws@[h] == old(ws)@[h]);
            }
        }
        assert forall|x: Invocation| x.valid(k) implies #[trigger] reached(
            k,
            c,
            ws@,
            shared,
            epoch,
            next.g as int,
            next.boundary(),
            done.push(g),
            x,
        ) by {
            lemma_issue(k, c, old(ws)@, &ws@[g], old(shared), shared, epoch, cur, next, done, x);
        }
    }
    Ok(next)
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use crate::scalar::{
        prepare,
        tests::{inputs, program},
    };
    use verikernel_format::{freeze_launch, freeze_program, freeze_spec};
    use verikernel_model::launch::TargetArch;

    fn two_warps() -> Prepared {
        let (s, mut l) = inputs(TargetArch::Sm90a);
        l.block[0] = 64;
        let mut k = prepare(
            &freeze_spec(&s).unwrap(),
            &freeze_program(&program(Vec::new())).unwrap(),
            &freeze_launch(&l).unwrap(),
        )
        .unwrap();
        k.module.lines = vec![
            FlatPtxLine::Inst {
                inst: KernelInst::BarSync,
            },
            FlatPtxLine::Inst {
                inst: KernelInst::BarSync,
            },
            FlatPtxLine::Ret,
        ];
        k.jumps = control::build(&k.module.lines).unwrap();
        k
    }

    #[test]
    fn different_barrier_or_early_return_cannot_complete_a_sweep() {
        let k = two_warps();
        for (first, second, expected) in [(0, 1, Some(0)), (1, 2, Some(1)), (2, 0, None)] {
            let (mut ws, mut shared) = begin(&k, 0).unwrap();
            ws[0].pc = first;
            ws[1].pc = second;
            let mut guide = Guide::empty();
            let cur = serve(
                &mut guide,
                &k,
                &mut ws,
                &mut shared,
                0,
                Cursor {
                    g: 0,
                    barrier: None,
                },
                Ghost::assume_new(),
                Ghost::assume_new(),
            )
            .unwrap();
            assert_eq!(
                cur,
                Cursor {
                    g: 1,
                    barrier: expected
                }
            );
            assert_eq!(
                (ws[0].pc, ws[0].steps),
                if first == 2 { (2, 0) } else { (first + 1, 1) }
            );
            assert_eq!(
                serve(
                    &mut guide,
                    &k,
                    &mut ws,
                    &mut shared,
                    0,
                    cur,
                    Ghost::assume_new(),
                    Ghost::assume_new()
                ),
                Err(Stop::Barrier {
                    pc: second,
                    expected
                })
            );
            assert_eq!((ws[1].pc, ws[1].steps), (second, 0));
        }
    }

    #[test]
    fn barrier_overflow_does_not_retire_the_warp() {
        let k = two_warps();
        let (mut ws, mut shared) = begin(&k, 0).unwrap();
        ws[0].steps = usize::MAX;
        assert_eq!(
            serve(
                &mut Guide::empty(),
                &k,
                &mut ws,
                &mut shared,
                0,
                Cursor {
                    g: 0,
                    barrier: None
                },
                Ghost::assume_new(),
                Ghost::assume_new()
            ),
            Err(Stop::Budget {
                pc: 0,
                steps: usize::MAX
            })
        );
        assert_eq!(ws[0].pc, 0);
    }
}
