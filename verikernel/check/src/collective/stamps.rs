//! Make the observer's choice of per-cell stamps explicit. A write can
//! use any positive stamp. Every reader of that write uses the same one.
use super::cell::*;
use super::history::*;
use super::profiles::*;
use verikernel_model::coherence::sys::*;
use vstd::prelude::*;

verus! {

impl Comparison {
    pub open spec fn writes(self, w: SysLoc, c: Cell) -> bool {
        present(self.run.h, w) && access(self.run.h, w).event.is_write && self.s.cell(w) == c
    }

    pub open spec fn tagged(self) -> History {
        History {
            tags: |c: Cell|
                {
                    let w = choose|w: SysLoc| #[trigger] self.writes(w, c);
                    if self.writes(w, c) {
                        (access(self.run.h, w).stamp - 1) as nat
                    } else {
                        0nat
                    }
                },
            ..self.s
        }
    }
}

proof fn tag(v: Comparison, x: SysLoc)
    requires
        v.valid(),
        v.addresses(),
        v.writes(x, v.s.cell(x)),
    ensures
        1 + (v.tagged().tags)(v.s.cell(x)) == access(v.run.h, x).stamp,
{
    let s = v.s;
    let c = s.cell(x);
    let w = choose|w: SysLoc| #[trigger] v.writes(w, c);
    assert(v.shape(w) && v.shape(x));
    lookup(s, w);
    lookup(s, x);
    one_writer(s, w, x);
    assert(access(v.run.h, x).stamp > 0);
}

proof fn number(v: Comparison, x: SysLoc)
    requires
        v.valid(),
        v.addresses(),
        v.equal(),
        present(v.run.h, x),
    ensures
        access(v.tagged().h(), x) == access(v.run.h, x),
{
    let s = v.s;
    let h = v.run.h;
    assert(v.shape(x));
    lookup(s, x);
    lookup(v.tagged(), x);
    if access(h, x).stamp > 0 {
        if access(h, x).event.is_write {
            tag(v, x);
        } else {
            let w = choose|w: SysLoc| #[trigger] write_source(h, x, w);
            assert(v.shape(w));
            same(s, x, w);
            tag(v, w);
        }
    }
}

pub proof fn number_history(v: Comparison)
    requires
        v.valid(),
        v.addresses(),
        v.equal(),
    ensures
        v.tagged().valid(),
        v.tagged().a == v.s.a,
        v.tagged().h() == v.run.h,
{
    let h = v.run.h;
    let g = v.tagged().h();
    assert forall|r: int| 0 <= r < h.len() implies #[trigger] h[r] == g[r] by {
        assert(v.rows(r));
        assert forall|i: int| 0 <= i < h[r][0].len() implies #[trigger] h[r][0][i]
            == g[r][0][i] by {
            number(v, at(r, i));
        }
        assert(h[r][0] =~= g[r][0]);
        assert(h[r] =~= g[r]);
    }
    assert(h =~= g);
}

} // verus!
