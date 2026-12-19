//! Any unstopped warp may issue, but only the first may extend the stopped
//! prefix. All stops must agree on the barrier PC (or retirement).
use super::{
    banks::Warp,
    fragments::shared::{events, Key, Shared},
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
    active: usize,
    next: Cursor,
    keys: Option<Vec<Key>>,
) -> bool {
    let pc = a.pc;
    &&& pc < k.module.lines@.len()
    &&& match k.module.lines@[pc as int] {
        FlatPtxLine::Ret => {
            &&& keys is None
            &&& active == cur.g
            &&& cur.g == 0 || cur.barrier is None
            &&& next.g == cur.g + 1 && next.barrier is None
            &&& *d == *a && *after == *before
        },
        FlatPtxLine::Inst { inst: KernelInst::BarSync } => {
            &&& keys is None
            &&& active == cur.g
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
            &&& keys is Some
            &&& issue_memory::transfer(k, a, d, before, after, epoch, keys->Some_0@)
        },
        _ => keys is None && next == cur && *after == *before && issued::transfer(k, u, a, d),
    }
}

fn advance(
    guide: &mut Guide,
    k: &Prepared,
    a: &mut Warp,
    shared: &mut Shared,
    epoch: usize,
    cur: Cursor,
    active: usize,
    Ghost(c): Ghost<int>,
) -> (out: Result<(Cursor, Option<Vec<Key>>), Stop>)
    requires
        old(guide).sound(&k.contract),
        k.jumps.bound(k.module.lines@),
        old(shared).valid(),
        positioned(&k.launch, c, active as int, old(a)),
        cur.g <= active < usize::MAX,
    ensures
        final(guide).sound(&k.contract),
        out is Ok ==> {
            &&& final(shared).valid()
            &&& positioned(&k.launch, c, active as int, final(a))
            &&& transfer(
                k,
                ordinal(&k.launch, c, active as int),
                old(a),
                final(a),
                old(shared),
                final(shared),
                epoch,
                cur,
                active,
                out->Ok_0.0,
                out->Ok_0.1,
            )
        },
{
    let pc = a.pc;
    if pc >= k.module.lines.len() {
        return Err(Stop::MissingReturn);
    }
    let line = &k.module.lines[pc];
    if active != cur.g
        && matches!(line, FlatPtxLine::Ret | FlatPtxLine::Inst { inst: KernelInst::BarSync }) {
        return Err(Stop::Control { pc });
    }
    match line {
        FlatPtxLine::Ret => {
            if cur.g != 0 && cur.barrier.is_some() {
                return Err(Stop::Barrier { pc, expected: cur.barrier });
            }
            Ok((Cursor { g: cur.g + 1, barrier: None }, None))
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
            Ok((Cursor { g: cur.g + 1, barrier: Some(pc) }, None))
        },
        FlatPtxLine::Inst {
            inst: KernelInst::LdMatrixX4B16 { .. }
            | KernelInst::StMatrixX4B16 { .. },
        } => {
            let keys = issue_memory::advance(k, a, shared, epoch)?;
            Ok((cur, Some(keys)))
        },
        _ => {
            issued::advance(guide, k, a, Ghost(ordinal(&k.launch, c, active as int)))?;
            Ok((cur, None))
        },
    }
}

/// The returned providers describe the publication at the old physical round.
pub(super) open spec fn recorded(
    k: &Prepared,
    c: int,
    done: Seq<int>,
    g: int,
    pc: usize,
    keys: Option<Vec<Key>>,
    x: Invocation,
) -> bool {
    let l = &k.launch;
    let b = x.block(k, c);
    let p = x.place;
    let q = x.requests;
    let pre = execute(l, p, b, q, done);
    let post = execute(l, p, b, q, done.push(g));
    let z = pre->Some_0;
    let t = post->Some_0;
    let line = k.module.lines@[pc as int];
    &&& pre is Some && post is Some
    &&& service(l, p, b, q, z, g) == Some(t)
    &&& match keys {
        Some(rows) => {
            let i = (g, z.xs[g].group.round);
            &&& t.seen.dom().contains(i)
            &&& matrix::effect(l, p, line, rows@, t.seen[i])
        },
        None => {
            &&& t.seen == z.seen
            &&& !(line matches FlatPtxLine::Inst {
                inst: KernelInst::LdMatrixX4B16 { .. }
                | KernelInst::StMatrixX4B16 { .. },
            })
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
    active: usize,
    next: Cursor,
    keys: Option<Vec<Key>>,
    done: Seq<int>,
    x: Invocation,
)
    requires
        running(k, c, ws, before, epoch, cur.g as int, cur.boundary(), done),
        cur.g <= active < ws.len(),
        x.valid(k),
        transfer(
            k,
            ordinal(&k.launch, c, active as int),
            &ws[active as int],
            d,
            before,
            after,
            epoch,
            cur,
            active,
            next,
            keys,
        ),
    ensures
        recorded(k, c, done, active as int, ws[active as int].pc, keys, x),
        reached(
            k,
            c,
            ws.update(active as int, *d),
            after,
            epoch,
            next.g as int,
            next.boundary(),
            done.push(active as int),
            x,
        ),
{
    hide(execute);
    hide(service::fresh);
    hide(events::represents);
    hide(Warp::ready);
    hide(cells::binding);
    hide(kernel_lines);
    hide(static_vectors);
    hide(issue_memory::transfer);
    hide(positioned);
    let front = cur.g as int;
    let g = active as int;
    let a = &ws[g];
    let l = &k.launch;
    let b = x.block(k, c);
    let u = ordinal(l, c, g);
    let p = x.place;
    let q = x.requests;
    let inp = &x.inp;
    let end = cur.boundary();
    assert(reached(k, c, ws, before, epoch, front, end, done, x));
    let z = execute(l, p, b, q, done)->Some_0;
    crate::model_proofs::satisfaction_grid::cta::lemma_extent(
        l,
        c,
        grid_contexts(l, x.base, x.choices),
    );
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
        } => issue_memory::lemma_step(
            k,
            b,
            front,
            g,
            a,
            d,
            before,
            after,
            inp,
            p,
            q,
            done,
            epoch,
            end,
            z,
            keys->Some_0@,
        ),
        _ => issued::lemma_step(
            k,
            b,
            front,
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
        ),
    };
    assert(execute(l, p, b, q, done.push(g)) == Some(t));
    assert(epochs::frontier(b, t.xs, epoch as nat, next.g as int, next.boundary()));
    service::lemma_frame(b, l, p, q, g, z, t);
    assert(events::represents(l, p, after.view(), t.seen, epoch, old_at(&k.contract, inp)));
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
    active: usize,
    Ghost(c): Ghost<int>,
    Ghost(done): Ghost<Seq<int>>,
) -> (out: Result<(Cursor, Option<Vec<Key>>), Stop>)
    requires
        old(guide).sound(&k.contract),
        cur.g <= active < old(ws)@.len(),
        running(k, c, old(ws)@, old(shared), epoch, cur.g as int, cur.boundary(), done),
    ensures
        final(guide).sound(&k.contract),
        out is Ok ==> {
            let (next, keys) = out->Ok_0;
            let pc = old(ws)@[active as int].pc;
            &&& pc < k.module.lines@.len()
            &&& forall|x: Invocation|
                x.valid(k) ==> #[trigger] recorded(k, c, done, active as int, pc, keys, x)
            &&& final(ws)@.len() == old(ws)@.len()
            &&& final(ws)@ == old(ws)@.update(active as int, final(ws)@[active as int])
            &&& active != cur.g ==> next == cur
            &&& running(
                k,
                c,
                final(ws)@,
                final(shared),
                epoch,
                next.g as int,
                next.boundary(),
                done.push(active as int),
            )
        },
{
    hide(reached);
    hide(Invocation::valid);
    hide(positioned);
    hide(issue_memory::transfer);
    hide(recorded);
    let (next, keys) = advance(guide, k, &mut ws[active], shared, epoch, cur, active, Ghost(c))?;
    proof {
        let g = active as int;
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
        assert forall|x: Invocation| #[trigger] x.valid(k) implies {
            &&& reached(k, c, ws@, shared, epoch, next.g as int, next.boundary(), done.push(g), x)
            &&& recorded(k, c, done, g, old(ws)@[g].pc, keys, x)
        } by {
            lemma_issue(
                k,
                c,
                old(ws)@,
                &ws@[g],
                old(shared),
                shared,
                epoch,
                cur,
                active,
                next,
                keys,
                done,
                x,
            );
        }
    }
    Ok((next, keys))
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
    use verikernel_model::launch::{CmpOp, CoreSharedDecl, SharedElemKind, TargetArch};

    fn two_warps(p: KernelProgram) -> Prepared {
        let (s, mut l) = inputs(TargetArch::Sm90a);
        l.block[0] = 64;
        prepare(
            &freeze_spec(&s).unwrap(),
            &freeze_program(&p).unwrap(),
            &freeze_launch(&l).unwrap(),
        )
        .unwrap()
    }

    #[test]
    fn serve_returns_provider_rows_before_load_overwrites_address() {
        let (s, mut l) = inputs(TargetArch::Sm90a);
        l.block[0] = 32;
        l.static_smem_bytes = 512;
        l.shared_regions.push(CoreSharedDecl {
            region_id: 7,
            name: b"tile".to_vec(),
            align_bytes: 16,
            elem_bytes: 1,
            count: 512,
            is_extern: false,
            elem_kind: SharedElemKind::B8,
        });
        let base = Reg32 { id: 0 };
        let addr = Reg32 { id: 1 };
        let f = RegF32 { id: 0 };
        let vals = [2, 3, 4, 5].map(|id| Reg32 { id });
        let mut ops = vec![
            KernelInst::SmemBase {
                dst_r: base,
                region_id: 7,
            },
            KernelInst::ReadSpecial {
                dst_r: addr,
                reg: SpecialReg::TidX,
            },
            KernelInst::ShlB32 {
                dst_r: addr,
                src_r: addr,
                shift: 4,
            },
            KernelInst::AddU32 {
                dst_r: addr,
                lhs_r: base,
                rhs_u32: U32Operand::Reg { reg: addr },
            },
            KernelInst::MovF32 {
                dst_f: f,
                src_f32: F32Operand::Bits {
                    bits: 1.0f32.to_bits(),
                },
            },
        ];
        ops.extend(vals.map(|dst_r| KernelInst::CvtRnBf16x2F32 {
            dst_r,
            hi_f: f,
            lo_f: f,
        }));
        let store = ops.len();
        ops.extend([
            KernelInst::StMatrixX4B16 {
                addr_r: addr,
                vals_r4: vals,
                trans: false,
            },
            KernelInst::BarSync,
            KernelInst::LdMatrixX4B16 {
                addr_r: addr,
                dst_r4: [addr, vals[0], vals[1], vals[2]],
                trans: false,
            },
        ]);
        let mut p = program(ops);
        p.reg_r_count = 6;
        let k = prepare(
            &freeze_spec(&s).unwrap(),
            &freeze_program(&p).unwrap(),
            &freeze_launch(&l).unwrap(),
        )
        .unwrap();
        let (mut ws, mut shared) = begin(&k, 0).unwrap();
        let mut guide = Guide::empty();
        let cur = Cursor {
            g: 0,
            barrier: None,
        };
        let expected: Vec<_> = (0..32).map(|i| (7, 16 * i)).collect();
        for pc in 0..=store + 2 {
            let (next, keys) = serve(
                &mut guide,
                &k,
                &mut ws,
                &mut shared,
                usize::from(pc > store + 1),
                cur,
                0,
                Ghost::assume_new(),
                Ghost::assume_new(),
            )
            .unwrap();
            if pc == store || pc == store + 2 {
                assert_eq!(keys.unwrap(), expected);
            } else {
                assert_eq!(keys, None);
            }
            assert_eq!(next.barrier, (pc == store + 1).then_some(pc));
        }
    }

    #[test]
    fn peer_uses_its_own_pc_round_and_thread_coordinates() {
        let tid = Reg32 { id: 0 };
        let pred = Pred { id: 0 };
        let mut p = program(vec![
            KernelInst::ReadSpecial {
                dst_r: tid,
                reg: SpecialReg::TidX,
            },
            KernelInst::SetpU32 {
                dst_p: pred,
                op: CmpOp::Lt,
                lhs_r: tid,
                rhs_u32: U32Operand::Imm { val: 48 },
            },
        ]);
        p.reg_p_count = 1;
        let k = two_warps(p);
        let (mut ws, mut shared) = begin(&k, 0).unwrap();
        let cur = Cursor {
            g: 0,
            barrier: None,
        };
        let mut guide = Guide::empty();
        for _ in 0..2 {
            assert_eq!(
                serve(
                    &mut guide,
                    &k,
                    &mut ws,
                    &mut shared,
                    0,
                    cur,
                    1,
                    Ghost::assume_new(),
                    Ghost::assume_new(),
                ),
                Ok((cur, None))
            );
        }
        assert_eq!((ws[0].pc, ws[0].steps), (0, 0));
        assert_eq!((ws[1].pc, ws[1].steps), (2, 2));
        for i in 0..32 {
            assert_eq!(address::predicate(&ws[0].lanes[i].addr, pred), None);
            assert_eq!(address::predicate(&ws[1].lanes[i].addr, pred), Some(i < 16));
        }
    }

    #[test]
    fn peer_cannot_arrive_or_retire_for_the_leader() {
        for insts in [vec![KernelInst::BarSync], vec![]] {
            let k = two_warps(program(insts));
            let (mut ws, mut shared) = begin(&k, 0).unwrap();
            assert_eq!(
                serve(
                    &mut Guide::empty(),
                    &k,
                    &mut ws,
                    &mut shared,
                    0,
                    Cursor {
                        g: 0,
                        barrier: None,
                    },
                    1,
                    Ghost::assume_new(),
                    Ghost::assume_new(),
                ),
                Err(Stop::Control { pc: 0 })
            );
            assert_eq!((ws[0].pc, ws[0].steps), (0, 0));
            assert_eq!((ws[1].pc, ws[1].steps), (0, 0));
        }
    }

    #[test]
    fn different_barrier_or_early_return_cannot_complete_a_sweep() {
        let k = two_warps(program(vec![KernelInst::BarSync, KernelInst::BarSync]));
        for (first, second, expected) in [(0, 1, Some(0)), (1, 2, Some(1)), (2, 0, None)] {
            let (mut ws, mut shared) = begin(&k, 0).unwrap();
            ws[0].pc = first;
            ws[1].pc = second;
            let mut guide = Guide::empty();
            let (cur, keys) = serve(
                &mut guide,
                &k,
                &mut ws,
                &mut shared,
                0,
                Cursor {
                    g: 0,
                    barrier: None,
                },
                0,
                Ghost::assume_new(),
                Ghost::assume_new(),
            )
            .unwrap();
            assert_eq!(keys, None);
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
                    1,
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
        let k = two_warps(program(vec![KernelInst::BarSync, KernelInst::BarSync]));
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
                0,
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
