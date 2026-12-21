//! Relate each computed address to an aligned interval in the binding.
use super::grid::*;
use super::index::*;
use crate::model_proofs::operational::core::*;

verus! {

impl Grid {
    pub open spec fn bits(self, x: Cell) -> int {
        old_bits(&self.inp, x.b as int, x.pos)
    }

    pub open spec fn base_ptr(self, b: u32) -> int {
        self.base.params_u64[b] as int
    }

    pub open spec fn reading(self, z: Trace, x: Cell, a: u32) -> bool {
        &&& self.wf()
        &&& self.input(x)
        &&& z.st.mem == self.mem
        &&& z.iv.words == Map::<int, Cut>::empty()
        &&& self.reads(z.ev)
        &&& ready(z, a)
        &&& ptr(z, a) == self.addr(x)
    }

    pub open spec fn extended(self, z: Trace, x: Cell, u: Trace) -> bool {
        &&& self.reads(u.ev)
        &&& exists|e: MemoryEvent| u.ev == z.ev.push(e) && !e.is_write && self.at(e, x)
    }
}

proof fn within(sh: Shape, p: Shape)
    requires
        inside(sh, p),
    ensures
        0 <= offset(sh, p) < size(sh),
    decreases sh.len(),
{
    if sh.len() > 0 {
        let q = sh.skip(1);
        let r = p.skip(1);
        within(q, r);
        assert(0 <= p[0] * size(q) + offset(q, r) < sh[0] * size(q)) by (nonlinear_arith)
            requires
                0 <= p[0] < sh[0],
                0 <= offset(q, r) < size(q),
        ;
    }
}

pub proof fn span(g: Grid, x: Cell)
    requires
        g.wf(),
        g.cell(x),
    ensures
        g.base.params_u64.dom().contains(x.b),
        element::transferable(g.dtype(x)),
        0 <= g.base_ptr(x.b) <= g.addr(x),
        g.addr(x) + element::width(g.dtype(x)) <= 18446744073709551616,
        g.addr(x) % element::width(g.dtype(x)) as int == 0,
{
    reveal(Grid::wf);
    reveal(gen_grid::binding);
    assert(gen_grid::buffer_interval(&g.s, &g.l, &g.inp, g.base, x.b));
    within(buffer_shape(&g.s, &g.inp, x.b as int), x.pos);
    let w = element::width(g.dtype(x));
    assert(w == 2 || w == 4);
    if w == 2 {
    } else {
    }
}

pub proof fn readable(g: Grid, z: Trace, x: Cell, a: u32)
    requires
        g.reading(z, x, a),
    ensures
        0 <= g.addr(x),
        g.addr(x) + element::width(g.dtype(x)) <= 18446744073709551616,
        g.addr(x) % element::width(g.dtype(x)) as int == 0,
        spec_first_uninit_byte(z.st.mem, g.addr(x), element::width(g.dtype(x))) == None,
        spec_bytes_initialized(z.st.mem, g.addr(x), element::width(g.dtype(x))),
        element::load(g.dtype(x), z.st.mem, g.addr(x)) == g.bits(x),
{
    reveal(Grid::wf);
    reveal(gen_grid::binding);
    span(g, x);
    assert(gen_grid::cell(&g.s, &g.inp, x.b, x.pos));
    assert(readable_buffer(&g.s, x.b as int));
    lemma_first_uninit_byte_none_iff_initialized(z.st.mem, g.addr(x), element::width(g.dtype(x)));
}

pub proof fn append(g: Grid, z: Trace, x: Cell, u: Trace, e: MemoryEvent)
    requires
        g.reads(z.ev),
        g.input(x),
        g.at(e, x),
        !e.is_write,
        u.ev == z.ev.push(e),
    ensures
        g.extended(z, x, u),
{
    assert forall|i: int| 0 <= i < u.ev.len() implies !(#[trigger] u.ev[i]).is_write && exists|
        y: Cell,
    |
        g.input(y) && g.at(u.ev[i], y) by {
        if i == z.ev.len() {
            assert(g.at(u.ev[i], x));
        } else {
            assert(z.ev[i] == u.ev[i]);
        }
    }
}

} // verus!
