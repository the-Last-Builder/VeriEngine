//! Resolve the runtime row count, launch coordinates and bases in each lane.
use super::coordinates::*;
use super::domain::*;
use super::ownership::*;
use crate::model_proofs::operational::core::*;
use crate::tiled::tail_gemm::{grid::*, index::*, op::*, trace::*};

verus! {

impl Work {
    pub open spec fn reading(self, z: Trace) -> bool {
        &&& self.ec().trace_at(z)
        &&& spec_state_reg_counts_match(z.st, &self.g.p)
        &&& self.g.reads(z.ev) && z.st.mem == self.g.mem
        &&& z.iv.words == Map::<int, Cut>::empty()
    }

    pub open spec fn indices(self, z: Trace) -> bool {
        let x = self.x();
        let r = x.row;
        &&& z.st.r[0] == Some(r.rows())
        &&& z.st.r[1] == Some(r.i)
        &&& z.st.r[2] == Some(r.h)
        &&& z.st.r[3] == Some(x.z())
        &&& z.st.r[4] == Some(r.c)
    }

    pub open spec fn base(self, z: Trace, d: u32) -> bool {
        z.st.rd[d as int] == Some(self.g.base_ptr(d))
    }
}

pub proof fn parameters(l: Work)
    requires
        l.ready(),
    ensures
        spec_mem_well_formed(l.g.mem),
        ({
            let u = l.ec().ctx;
            let c = u.coords;
            let x = l.x();
            let n = l.k.count() as u32;
            &&& c.cta_x == x.row.i && c.cta_y == x.row.h && c.cta_z == x.z() && c.tid_x == x.row.c
            &&& u.params_u64 == l.g.base.params_u64
            &&& u.params_u32.dom().contains(n) && u.params_u32[n] == x.row.rows()
            &&& forall|b: u32| b < n ==> #[trigger] u.params_u64.dom().contains(b)
        }),
{
    reveal(Grid::wf);
    reveal(gen_grid::binding);
    let g = l.g;
    let k = l.k;
    let t = l.t;
    let n = k.count() as u32;
    locations(l);
    grid_size(g, k);
    encode(g.inp, k, t);
    assert(gen_grid::thread_coords(&g.l, &g.inp, t as nat) == l.ec().ctx.coords);
    assert(g.l.params@[n as int].kind == (CoreParamKind::ScalarDim { dim_id: 0 }));
    assert forall|b: u32| b < n implies #[trigger] l.ec().ctx.params_u64.dom().contains(b) by {
        assert(gen_grid::buffer_interval(&g.s, &g.l, &g.inp, g.base, b));
    }
}

proof fn launch(l: Work) -> (z: Trace)
    requires
        l.ready(),
    ensures
        l.reading(z),
        l.indices(z),
        z.st.pc == 5,
{
    reveal(Stage::code);
    parameters(l);
    locations(l);
    let ec = l.ec();
    let g = l.g;
    let x = l.x();
    lemma_initial_state_well_formed(&g.p, g.mem);
    let z = initial(ec);
    let z = index(ec, z, Op::Param(0, l.k.count() as u32), 0, x.row.rows());
    let z = index(ec, z, Op::Special(1, SpecialReg::CtaIdX), 1, x.row.i);
    let z = index(ec, z, Op::Special(2, SpecialReg::CtaIdY), 2, x.row.h);
    let z = index(ec, z, Op::Special(3, SpecialReg::CtaIdZ), 3, x.z());
    index(ec, z, Op::Special(4, SpecialReg::TidX), 4, x.row.c)
}

pub proof fn enter(l: Work) -> (z: Trace)
    requires
        l.ready(),
    ensures
        l.reading(z),
        l.indices(z),
        l.base(z, 0),
        l.base(z, 1),
        l.base(z, 2),
        l.base(z, 3),
        l.k is Merge ==> z.st.pc == 9,
        !(l.k is Merge) ==> z.st.pc == 11 && l.base(z, 4) && l.base(z, 5),
{
    reveal(Stage::code);
    reveal(super::program::pointers);
    reveal(super::merge_code::bases);
    parameters(l);
    let ec = l.ec();
    let g = l.g;
    let z = launch(l);
    let z = pointer(ec, z, Op::Pointer(0, 0), 0, g.base_ptr(0));
    let z = pointer(ec, z, Op::Pointer(1, 1), 1, g.base_ptr(1));
    let z = pointer(ec, z, Op::Pointer(2, 2), 2, g.base_ptr(2));
    let z = pointer(ec, z, Op::Pointer(3, 3), 3, g.base_ptr(3));
    if l.k is Merge {
        z
    } else {
        let z = pointer(ec, z, Op::Pointer(4, 4), 4, g.base_ptr(4));
        pointer(ec, z, Op::Pointer(5, 5), 5, g.base_ptr(5))
    }
}

} // verus!
