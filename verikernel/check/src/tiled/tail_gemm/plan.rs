//! Relate launch geometry, parameter order, virtual registers and schedule.
use super::geometry::*;
use super::grid::*;
use super::schedule::*;
use vstd::arithmetic::div_mod::*;

verus! {

#[derive(Copy,Clone)]
pub struct Plan {
    pub n: u32,
    pub k: u32,
    pub end: u32,
    pub splits: u32,
    pub single_warp: bool,
}

impl Plan {
    pub open spec fn height(self) -> u32 {
        if self.single_warp {
            1u32
        } else {
            4u32
        }
    }

    pub open spec fn tile(self, inp: InputState) -> Tile {
        Tile {
            m: (inp.dims)(0),
            n: self.n as int,
            splits: self.splits as int,
            height: self.height() as int,
        }
    }

    pub open spec fn params(self) -> u32 {
        if self.k == 0 {
            2u32
        } else {
            3u32
        }
    }

    pub open spec fn launch(self, l: &CoreLaunch) -> bool {
        let q = self.params();
        &&& l.block[0] == 32 && l.block[1] == self.height() && l.block[2] == 1
        &&& l.grid[0] == (DimExpr::Const { val: (self.n / 32) as u64 })
        &&& l.grid[1] == if self.single_warp {
            DimExpr::Dim { dim_id: 0 }
        } else {
            DimExpr::CdivConst { dim_id: 0, divisor: 4 }
        }
        &&& l.grid[2] == (DimExpr::Const { val: self.splits as u64 })
        &&& l.params@.len() == q + 1
        &&& l.params@[q as int].kind == (CoreParamKind::ScalarDim { dim_id: 0 })
    }

    pub open spec fn room(self, p: &KernelProgram) -> bool {
        if self.k == 0 {
            p.reg_p_count >= 1 && p.reg_r_count >= 10 && p.reg_rd_count >= 5 && p.reg_f_count >= 2
        } else {
            p.reg_p_count >= 3 && p.reg_h_count >= 1 && p.reg_r_count >= 14 && p.reg_rd_count >= 9
                && p.reg_f_count >= 3
        }
    }

    #[verifier::opaque]
    pub open spec fn code(self, ls: Seq<FlatPtxLine>) -> bool {
        &&& entry(ls, self.params(), self.height())
        &&& if self.k == 0 {
            join(ls, self) && ls.len() == 26
        } else {
            dot(ls, self) && ls.len() == 49
        }
    }

    pub(super) fn matches(self, l: &CoreLaunch, p: &KernelProgram, ls: &[FlatPtxLine]) -> (ok: bool)
        requires
            self.k <= 155648,
        ensures
            ok ==> self.launch(l) && self.room(p) && self.code(ls@),
    {
        proof {
            reveal(Plan::code);
        }
        let q = if self.k == 0 {
            2u32
        } else {
            3u32
        };
        let gx = (self.n / 32) as u64;
        let DimExpr::Const { val: x } = l.grid[0] else {
            return false;
        };
        let DimExpr::Const { val: z } = l.grid[2] else {
            return false;
        };
        let height = if self.single_warp {
            if !matches!(l.grid[1],DimExpr::Dim{dim_id:0}) {
                return false;
            }
            1u32
        } else {
            if !matches!(l.grid[1],DimExpr::CdivConst{dim_id:0,divisor:4}) {
                return false;
            }
            4u32
        };
        if l.block[0] != 32 || l.block[1] != height || l.block[2] != 1 || x != gx || z
            != self.splits as u64 || l.params.len() != q as usize + 1
            || !matches!(l.params[q as usize].kind,CoreParamKind::ScalarDim{dim_id:0})
            || !check_entry(ls, q, height) {
            return false;
        }
        if self.k == 0 {
            p.reg_p_count >= 1 && p.reg_r_count >= 10 && p.reg_rd_count >= 5 && p.reg_f_count >= 2
                && ls.len() == 26 && check_join(ls, self)
        } else {
            p.reg_p_count >= 3 && p.reg_h_count >= 1 && p.reg_r_count >= 14 && p.reg_rd_count >= 9
                && p.reg_f_count >= 3 && ls.len() == 49 && check_dot(ls, self)
        }
    }
}

pub ghost struct Lane {
    pub g: Grid,
    pub plan: Plan,
    pub t: int,
}

impl Lane {
    pub open spec fn h(self) -> Tile {
        self.plan.tile(self.g.inp)
    }

    pub open spec fn point(self) -> Point {
        self.h().point(self.t)
    }

    pub open spec fn ec(self) -> Context {
        self.g.lane(self.t)
    }

    pub open spec fn active(self) -> bool {
        self.point().row < self.h().m
    }

    pub open spec fn dst(self) -> Cell {
        Cell { b: (self.plan.params() - 1) as u32, pos: self.h().pos(self.point()) }
    }

    pub open spec fn launched(self) -> bool {
        &&& self.g.wf()
        &&& self.h().valid()
        &&& self.plan.launch(&self.g.l)
        &&& self.plan.room(&self.g.p)
        &&& self.plan.code(self.g.lines())
        &&& self.g.s.domain.dims@.len() > 0
        &&& self.g.s.domain.buffers@.len() == self.plan.params()
        &&& 0 <= self.t < self.h().count()
        &&& spec_labels_unique(self.g.lines())
    }
}

pub proof fn size_of_grid(g: Grid, p: Plan)
    requires
        p.launch(&g.l),
        p.tile(g.inp).valid(),
    ensures
        g.ctxs().len() == p.tile(g.inp).count(),
        gen_grid::grid_extent_at(&g.l, &g.inp, 0) == p.tile(g.inp).gx(),
        gen_grid::grid_extent_at(&g.l, &g.inp, 1) == p.tile(g.inp).gy(),
        gen_grid::grid_extent_at(&g.l, &g.inp, 2) == p.splits,
        gen_grid::block_threads(&g.l) == p.tile(g.inp).threads(),
{
    tile_limits(p.tile(g.inp));
}

pub proof fn coords(l: Lane)
    requires
        l.launched(),
    ensures
        l.h().contains(l.point()),
        ({
            let c = l.ec().ctx.coords;
            &&& c.cta_z == l.point().split
            &&& c.cta_y * l.h().height + c.tid_y == l.point().row
            &&& c.cta_x * 32 + c.tid_x == l.point().col
        }),
        l.ec().ctx.params_u64 == l.g.base.params_u64,
        l.ec().ctx.params_u32.dom().contains(l.plan.params()),
        l.ec().ctx.params_u32[l.plan.params()] == l.h().m,
{
    reveal(Grid::wf);
    reveal(gen_grid::binding);
    let g = l.g;
    let h = l.h();
    let t = l.t;
    let a = h.gx();
    let b = h.gy();
    tile_limits(h);
    size_of_grid(g, l.plan);
    encode(h, t);
    assert(0 < a * b) by (nonlinear_arith)
        requires
            0 < a,
            0 < b,
    ;
    assert(0 <= t / h.threads() % a < a) by {
        lemma_mod_bound(t / h.threads(), a);
    }
    assert(0 <= t / h.threads() / a % b < b) by {
        lemma_mod_bound(t / h.threads() / a, b);
    }
    assert(gen_grid::thread_coords(&g.l, &g.inp, t as nat) == l.ec().ctx.coords);
    let c = l.ec().ctx.coords;
    if l.plan.single_warp {
        assert(h.height == 1 && h.threads() == 32);
        assert(c.tid_y == 0);
    } else {
        assert(h.height == 4 && h.threads() == 128);
        assert(c.tid_y == t % 128 / 32);
    }
    assert(c.cta_y == t / h.threads() / a % b);
    assert(c.cta_x == t / h.threads() % a);
    assert(c.cta_z == t / h.threads() / (a * b));
}

} // verus!
