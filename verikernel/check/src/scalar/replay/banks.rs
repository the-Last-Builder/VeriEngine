//! Physical lane order is shared by the scalar and packed projections.
use super::*;
use fragments::values;
use verikernel_model::launch::placement::Placement;
use verikernel_model::satisfaction::grid::joint;
use verikernel_model::warp::rounds::{
    self,
    words::{self, Packed},
    WarpState,
};
use verimath_check::graph::formula::*;

verus! {

pub(super) struct Warp {
    pub lanes: Vec<State>,
    pub pairs: Vec<Vec<Option<[Float; 2]>>>,
    pub coords: [ThreadCoords; 32],
    pub pc: usize,
    pub steps: usize,
}

fn empty_row(n: u32) -> (row: Vec<Option<[Float; 2]>>)
    ensures
        row@ == Seq::new(n as nat, |_: int| None),
{
    let mut row = Vec::with_capacity(n as usize);
    while row.len() < n as usize
        invariant
            row.len() <= n,
            forall|j: int| 0 <= j < row.len() ==> #[trigger] row@[j] == None,
        decreases n - row.len(),
    {
        row.push(None);
    }
    assert(row@ =~= Seq::new(n as nat, |_: int| None));
    row
}

impl Warp {
    pub(super) open spec fn ready(
        &self,
        s: &OpSpec,
        inp: &InputState,
        l: &CoreLaunch,
        p: Placement,
        contexts: Seq<ThreadContext>,
        w: WarpState,
        views: Seq<Packed>,
    ) -> bool {
        &&& self.lanes@.len() == 32
        &&& contexts.len() == 32
        &&& rounds::full(w)
        &&& self.pairs@.len() == 32 && views.len() == 32
        &&& forall|bank: &[Vec<Option<[Float; 2]>>]| #[trigger]
            bank@ == self.pairs@ ==> values::represents(bank, w, views, old_at(s, inp))
        &&& forall|i: int|
            #![trigger self.lanes@[i]]
            #![trigger w.threads[i]]
            0 <= i < 32 ==> {
                let a = self.lanes@[i];
                let t = w.threads[i];
                &&& self.coords@[i] == contexts[i].coords
                &&& self.pc == t.pc
                &&& spec_state_well_formed(t)
                &&& a.represents(s, inp, contexts[i], t, w.ideals[i], w.traces[i])
                &&& address::placed(s, l, p, &a.addr, contexts[i], t)
            }
    }

    pub(super) open spec fn initial(&self, k: &Prepared, g: int) -> bool {
        let l = &k.launch;
        let p = &k.program;
        &&& grid_geometry(l) && l.block[0] % 32 == 0 && 0 <= g && g * 32 + 32 <= grid_threads(l)
        &&& self.pc == 0 && self.steps == 0
        &&& self.lanes@.len() == 32 && self.pairs@.len() == 32
        &&& forall|i: int|
            0 <= i < 32 ==> #[trigger] self.coords@[i] == thread_coords(l, (g * 32 + i) as nat)
        &&& forall|i: int|
            0 <= i < 32 ==> #[trigger] self.pairs@[i]@ == Seq::new(
                p.reg_r_count as nat,
                |_: int| None,
            )
        &&& forall|i: int|
            0 <= i < 32 ==> {
                let a = #[trigger] self.lanes@[i];
                &&& address::blank(&a.addr, p.reg_r_count, p.reg_rd_count, p.reg_p_count)
                &&& static_vectors(&k.contract) ==> a.prefix(
                    &k.contract,
                    p,
                    l,
                    self.coords@[i],
                    0,
                    0,
                )
            }
    }

    pub(super) fn new(k: &Prepared, g: u64) -> (out: Result<Self, Stop>)
        ensures
            out is Ok ==> out->Ok_0.initial(k, g as int),
    {
        let (lanes, coords) = group::initialize(k, g)?;
        let n = k.program.reg_r_count;
        let mut pairs = Vec::<Vec<Option<[Float; 2]>>>::with_capacity(32);
        while pairs.len() < 32
            invariant
                pairs@.len() <= 32,
                forall|i: int|
                    0 <= i < pairs@.len() ==> #[trigger] pairs@[i]@ == Seq::new(
                        n as nat,
                        |_: int| None,
                    ),
            decreases 32 - pairs.len(),
        {
            pairs.push(empty_row(n));
        }
        Ok(Warp { lanes, pairs, coords, pc: 0, steps: 0 })
    }

    pub(super) proof fn lemma_start(
        &self,
        k: &Prepared,
        g: int,
        inp: &InputState,
        base: ThreadContext,
        mem: Map<int, int>,
        choices: spec_fn(nat, nat) -> int,
        p: Placement,
    )
        requires
            self.initial(k, g),
            static_vectors(&k.contract),
            cells::binding(&k.contract, inp, k.launch.params@, base, mem),
        ensures
            self.ready(
                &k.contract,
                inp,
                &k.launch,
                p,
                joint::members(grid_contexts(&k.launch, base, choices), g),
                rounds::start(spec_initial_state_for_program(&k.program, mem)),
                words::start(),
            ),
    {
        hide(cells::binding);
        hide(State::represents);
        hide(address::placed);
        let s = &k.contract;
        let l = &k.launch;
        let prog = &k.program;
        crate::model_proofs::satisfaction_grid::joint::lemma_members(l, base, choices, g);
        let contexts = joint::members(grid_contexts(l, base, choices), g);
        lemma_grid_initial_state(s, prog, l, inp, base, mem);
        let init = spec_initial_state_for_program(prog, mem);
        assert forall|i: int| 0 <= i < 32 implies {
            let a = #[trigger] self.lanes@[i];
            &&& self.coords@[i] == contexts[i].coords
            &&& a.represents(s, inp, contexts[i], init, empty_ideal(), Seq::empty())
            &&& address::placed(s, l, p, &a.addr, contexts[i], init)
        } by {
            let a = self.lanes@[i];
            let t = (g * 32 + i) as nat;
            assert(contexts[i] == grid_context(l, base, t, choices));
            lemma_grid_context_binding(s, l, inp, base, mem, t, choices, base.scalar_choices);
            assert(cells::binding(s, inp, l.params@, contexts[i], mem));
            assert(a.prefix(s, prog, l, self.coords@[i], 0, 0));
            address::lemma_empty(
                s,
                &a.addr,
                contexts[i],
                init,
                prog.reg_r_count,
                prog.reg_rd_count,
                prog.reg_p_count,
            );
        }
    }

    pub(super) open spec fn extracted(&self, rows: Seq<Run>) -> bool {
        &&& rows.len() == 32
        &&& forall|i: int|
            #![trigger rows[i]]
            0 <= i < 32 ==> group::extracted(&self.lanes@[i], &rows[i], self.steps)
    }

    pub(super) fn finish(&mut self, rows: &mut Vec<Run>) -> (out: Result<(), Stop>)
        ensures
            out is Ok ==> {
                let n = old(rows)@.len() as int;
                &&& final(rows)@.len() == n + 32
                &&& final(rows)@.take(n) == old(rows)@
                &&& old(self).extracted(final(rows)@.subrange(n, n + 32))
            },
    {
        if self.lanes.len() != 32 || self.pairs.len() != 32 {
            return Err(Stop::Control { pc: self.pc });
        }
        let mut lanes = Vec::new();
        core::mem::swap(&mut self.lanes, &mut lanes);
        group::finish(lanes, self.steps, self.pc, rows)
    }

    pub(super) proof fn lemma_finish(
        &self,
        s: &OpSpec,
        inp: &InputState,
        l: &CoreLaunch,
        p: Placement,
        contexts: Seq<ThreadContext>,
        w: WarpState,
        views: Seq<Packed>,
        rows: Seq<Run>,
    )
        requires
            self.ready(s, inp, l, p, contexts, w, views),
            self.extracted(rows),
        ensures
            group::represents(s, inp, contexts, rows, w),
    {
        hide(coverage::tracking);
        hide(image::represented);
        hide(registers::represented);
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use crate::scalar::{
        float, prepare,
        tests::{inputs, program},
    };
    use verikernel_format::{
        launch::freeze_launch, operator::freeze_spec, program::freeze_program,
    };
    use verikernel_model::launch::TargetArch;

    fn prepared() -> Prepared {
        let (s, l) = inputs(TargetArch::Sm90a);
        let p = program(vec![KernelInst::LoadParamU64 {
            dst_rd: Reg64 { id: 0 },
            param_id: 1,
        }]);
        prepare(
            &freeze_spec(&s).unwrap(),
            &freeze_program(&p).unwrap(),
            &freeze_launch(&l).unwrap(),
        )
        .unwrap()
    }

    #[test]
    fn last_global_warp_preserves_lane_order_and_moves_outputs() {
        let mut k = prepared();
        k.launch.grid[0] = DimExpr::Const { val: 2 };
        k.launch.block[0] = 64;
        let mut warp = Warp::new(&k, 3).unwrap();
        assert_eq!((warp.pc, warp.steps), (0, 0));
        assert_eq!(warp.pairs.len(), 32);
        for (i, a) in warp.lanes.iter_mut().enumerate() {
            let c = warp.coords[i];
            assert_eq!((c.cta_x, c.tid_x, c.lane_id), (1, 32 + i as u32, i as u32));
            assert!(matches!(warp.pairs[i].as_slice(), [None]));
            let cell = Cell {
                buffer: 1,
                index: i as u32,
            };
            a.writes.push(cell);
            a.values.push(float::input(cell, None));
        }
        warp.steps = 9;
        let values = warp.lanes[31].values.as_ptr();
        let mut rows = Vec::new();
        warp.finish(&mut rows).unwrap();
        assert_eq!(rows[31].values.as_ptr(), values);
        for (i, row) in rows.iter().enumerate() {
            assert_eq!(row.steps, 9);
            assert_eq!(
                row.writes,
                [Cell {
                    buffer: 1,
                    index: i as u32
                }]
            );
        }
    }

    #[test]
    fn rejects_invalid_ordinals_and_geometry_before_lane_arithmetic() {
        let mut k = prepared();
        for (count, width, g) in [
            (1, 32, 1),
            (1, 32, 1 << 59),
            (1, 32, u64::MAX),
            (2, 33, 0),
            (1, 0, 0),
            (u64::MAX, 32, 0),
        ] {
            k.launch.grid[0] = DimExpr::Const { val: count };
            k.launch.block[0] = width;
            assert_eq!(Warp::new(&k, g).err(), Some(Stop::Control { pc: 0 }));
        }
    }
}
