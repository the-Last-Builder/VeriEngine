//! Move a retired CTA's lane images into physical thread order. The service
//! log and the shared image are needed only to prove the common endpoint.
use super::{banks::Warp, fragments::shared::Shared, witness::Invocation, *};
use verikernel_model::launch::placement::{self, Placement};
use verikernel_model::satisfaction::{
    grid::{cta, joint},
    grouped::realization::*,
};

verus! {

spec fn extracted(ws: Seq<Warp>, rows: Seq<Run>, count: int) -> bool {
    &&& rows.len() == 32 * count
    &&& forall|h: int|
        0 <= h < count ==> (#[trigger] ws[h]).extracted(rows.subrange(32 * h, 32 * h + 32))
}

fn drain(mut ws: Vec<Warp>) -> (out: Result<Vec<Run>, Stop>)
    requires
        32 * ws.len() <= usize::MAX,
    ensures
        out is Ok ==> extracted(ws@, out->Ok_0@, ws.len() as int),
{
    let ghost before = ws@;
    let mut rows = Vec::with_capacity(32 * ws.len());
    let mut g = 0usize;
    while g < ws.len()
        invariant
            g <= ws.len() == before.len(),
            forall|h: int| g <= h < ws.len() ==> #[trigger] ws@[h] == before[h],
            extracted(before, rows@, g as int),
        decreases ws.len() - g,
    {
        let ghost prefix = rows@;
        ws[g].finish(&mut rows)?;
        proof {
            assert forall|h: int| 0 <= h <= g implies (#[trigger] before[h]).extracted(
                rows@.subrange(32 * h, 32 * h + 32),
            ) by {
                if h < g {
                    assert(rows@.subrange(32 * h, 32 * h + 32) =~= prefix.subrange(
                        32 * h,
                        32 * h + 32,
                    ));
                }
            }
        }
        g += 1;
    }
    Ok(rows)
}

// Project exactly the completed physical warps. Neither the shared image
// nor the service timeline participates in the row subrange proof.
proof fn lemma_project_rows(
    k: &Prepared,
    c: int,
    x: Invocation,
    ws: Seq<Warp>,
    rows: Seq<Run>,
    r: cta::Return,
)
    requires
        ws.len() == cta::warps(&k.launch),
        witness::projected(k, c, x, ws, r.end),
        extracted(ws, rows, ws.len() as int),
    ensures
        block::represents(&k.contract, &k.launch, &x.inp, x.block(k, c).contexts, rows, r),
{
    hide(Invocation::block);
    hide(Warp::ready);
    hide(group::represents);
    let l = &k.launch;
    let b = x.block(k, c);
    let z = r.end;
    assert forall|h: int| 0 <= h < cta::warps(l) implies {
        let y = (#[trigger] z.xs[h]).group;
        &&& group::represents(
            &k.contract,
            &x.inp,
            joint::members(b.contexts, h),
            rows.subrange(32 * h, 32 * h + 32),
            y.warp,
        )
        &&& rows[32 * h].steps == y.round
        &&& forall|i: int| 0 <= i < 32 ==> (#[trigger] rows[32 * h + i]).steps == rows[32 * h].steps
    } by {
        let part = rows.subrange(32 * h, 32 * h + 32);
        ws[h].lemma_finish(
            &k.contract,
            &x.inp,
            l,
            x.place,
            joint::members(b.contexts, h),
            z.xs[h].group.warp,
            z.views[h],
            part,
        );
        assert(part[0] == rows[32 * h]);
        assert forall|i: int| 0 <= i < 32 implies (#[trigger] rows[32 * h + i]).steps == rows[32
            * h].steps by {
            assert(part[i] == rows[32 * h + i]);
        }
    }
    assert(block::represents(&k.contract, l, &x.inp, b.contexts, rows, r));
}

proof fn lemma_return(
    k: &Prepared,
    c: int,
    ws: Seq<Warp>,
    shared: &Shared,
    epoch: usize,
    done: Seq<int>,
    rows: Seq<Run>,
    x: Invocation,
)
    requires
        witness::running(k, c, ws, shared, epoch, ws.len() as int, Some(None), done),
        extracted(ws, rows, ws.len() as int),
        x.valid(k),
        monitor::safe(k, c, done, x),
    ensures
        block::returned_for(
            &k.contract,
            &k.program,
            &k.launch,
            &x.inp,
            x.block(k, c).contexts,
            x.mem,
            x.place,
            x.requests,
            rows,
        ),
{
    hide(execute);
    hide(block::represents);
    hide(dispatch::timeline::ordered);
    hide(trace);
    hide(Warp::ready);
    hide(cells::binding);
    hide(placement::admissible);
    hide(fragments::shared::events::represents);
    hide(service::fresh);
    hide(kernel_lines);
    hide(spec_initial_state_for_program);
    let l = &k.launch;
    let b = x.block(k, c);
    assert(witness::reached(k, c, ws, shared, epoch, ws.len() as int, Some(None), done, x));
    let z = execute(l, x.place, b, x.requests, done)->Some_0;
    epochs::lemma_finished(b, z.xs, epoch as nat);
    let r = cta::Return { done, end: z };
    assert(cta::returned(l, &k.program, b.contexts, x.mem, x.place, x.requests, r));
    lemma_project_rows(k, c, x, ws, rows, r);
}

pub(super) fn finish(
    Ghost(k): Ghost<&Prepared>,
    Ghost(c): Ghost<u64>,
    ws: Vec<Warp>,
    Ghost(shared): Ghost<&Shared>,
    Ghost(epoch): Ghost<usize>,
    Ghost(done): Ghost<Seq<int>>,
) -> (out: Result<Vec<Run>, Stop>)
    requires
        witness::running(k, c as int, ws@, shared, epoch, ws.len() as int, Some(None), done),
        forall|x: Invocation| x.valid(k) ==> #[trigger] monitor::safe(k, c as int, done, x),
    ensures
        out is Ok ==> block::returned(&k.contract, &k.program, &k.launch, c as int, out->Ok_0@),
{
    hide(witness::reached);
    hide(cells::binding);
    hide(placement::admissible);
    hide(block::returned_for);
    let ghost before = ws@;
    let rows = drain(ws)?;
    proof {
        let s = &k.contract;
        let l = &k.launch;
        assert forall|t: int| 0 <= t < rows.len() implies (#[trigger] rows@[t]).writes@.len()
            == rows@[t].values@.len() by {
            let h = t / 32;
            let part = rows@.subrange(32 * h, 32 * h + 32);
            assert(before[h].extracted(part));
            assert(part[t % 32] == rows@[t]);
        }
        assert forall|
            inp: InputState,
            base: ThreadContext,
            mem: Map<int, int>,
            choices: spec_fn(nat, nat) -> int,
            place: Placement,
            q: Requests,
        |
            cells::binding(s, &inp, l.params@, base, mem) && placement::admissible(
                l,
                place,
            ) implies #[trigger] block::returned_for(
            s,
            &k.program,
            l,
            &inp,
            cta::members(l, grid_contexts(l, base, choices), c as int),
            mem,
            place,
            q,
            rows@,
        ) by {
            let x = Invocation { inp, base, mem, choices, place, requests: q };
            assert(monitor::safe(k, c as int, done, x));
            lemma_return(k, c as int, before, shared, epoch, done, rows@, x);
        }
    }
    Ok(rows)
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use crate::scalar::{
        prepare,
        tests::{inputs, program},
    };
    use verikernel_format::{
        launch::freeze_launch, operator::freeze_spec, program::freeze_program,
    };
    use verikernel_model::{
        ir::KernelInst::*,
        launch::{CmpOp, TargetArch},
    };
    use verimath_model::opspec::Extent;

    fn copy() -> Prepared {
        let (mut s, mut l) = inputs(TargetArch::Sm90a);
        l.block[0] = 64;
        for b in &mut s.domain.buffers {
            b.shape[0] = Extent::Const { val: 64 };
        }
        let tid = Reg32 { id: 0 };
        let offset = Reg64 { id: 0 };
        let ptr = Reg64 { id: 1 };
        let f = RegF32 { id: 0 };
        let pred = Pred { id: 0 };
        let mut p = program(vec![
            ReadSpecial {
                dst_r: tid,
                reg: SpecialReg::TidX,
            },
            MulWideU32 {
                dst_rd: offset,
                lhs_r: tid,
                rhs_u32: U32Operand::Imm { val: 4 },
            },
            LoadParamU64 {
                dst_rd: ptr,
                param_id: 0,
            },
            AddU64 {
                dst_rd: ptr,
                lhs_rd: ptr,
                rhs_rd: offset,
            },
            LdGlobalF32 {
                dst_f: f,
                addr_rd: ptr,
            },
            LoadParamU64 {
                dst_rd: ptr,
                param_id: 1,
            },
            AddU64 {
                dst_rd: ptr,
                lhs_rd: ptr,
                rhs_rd: offset,
            },
            StGlobalF32 {
                addr_rd: ptr,
                val_f: f,
            },
            SetpU32 {
                dst_p: pred,
                op: CmpOp::Lt,
                lhs_r: tid,
                rhs_u32: U32Operand::Imm { val: 32 },
            },
        ]);
        p.reg_p_count = 1;
        p.body.push(KernelStmt::If {
            site_id: 70,
            cond: pred,
            then_body: vec![KernelStmt::Inst {
                site_id: 71,
                inst: MovU32 {
                    dst_r: tid,
                    src_u32: U32Operand::Imm { val: 0 },
                },
            }],
            else_body: vec![],
        });
        prepare(
            &freeze_spec(&s).unwrap(),
            &freeze_program(&p).unwrap(),
            &freeze_launch(&l).unwrap(),
        )
        .unwrap()
    }

    #[test]
    fn retired_warps_move_lane_images_with_their_own_rounds() {
        let k = copy();
        let (mut ws, mut shared) = witness::begin(&k, 0).unwrap();
        let mut guide = Guide::empty();
        let mut cur = issue::Cursor {
            g: 0,
            barrier: None,
        };
        while cur.g < ws.len() {
            let (next, keys) = issue::serve(
                &mut guide,
                &k,
                &mut ws,
                &mut shared,
                0,
                cur,
                cur.g,
                Ghost::assume_new(),
                Ghost::assume_new(),
            )
            .unwrap();
            assert_eq!(keys, None);
            cur = next;
        }
        assert!(cur.barrier.is_none());
        let rounds = [ws[0].steps, ws[1].steps];
        assert_ne!(rounds[0], rounds[1]);
        let images: Vec<_> = ws
            .iter()
            .flat_map(|w| &w.lanes)
            .map(|a| (a.writes.as_ptr(), a.values.as_ptr()))
            .collect();
        let rows = finish(
            Ghost::assume_new(),
            Ghost::assume_new(),
            ws,
            Ghost::assume_new(),
            Ghost::assume_new(),
            Ghost::assume_new(),
        )
        .unwrap();
        assert_eq!(rows.len(), 64);
        for (i, row) in rows.iter().enumerate() {
            assert_eq!(row.steps, rounds[i / 32]);
            assert_eq!((row.writes.as_ptr(), row.values.as_ptr()), images[i]);
            assert_eq!(
                row.writes,
                [Cell {
                    buffer: 1,
                    index: i as u32
                }]
            );
            assert_eq!(row.values.len(), 1);
            assert_eq!(
                row.values[0].ideal.variable,
                Some(Cell {
                    buffer: 0,
                    index: i as u32
                })
            );
        }
    }

    #[test]
    fn malformed_second_warp_does_not_return_a_partial_block() {
        let k = copy();
        let (mut ws, _) = witness::begin(&k, 0).unwrap();
        ws[1].lanes.pop();
        assert_eq!(drain(ws).err(), Some(Stop::Control { pc: 0 }));
        let (mut ws, _) = witness::begin(&k, 0).unwrap();
        ws[1].lanes[31].writes.push(Cell {
            buffer: 1,
            index: 63,
        });
        assert_eq!(drain(ws).err(), Some(Stop::Memory { pc: 0 }));
    }
}
