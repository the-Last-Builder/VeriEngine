//! The consumer shares one accumulator across four K updates. The first
//! two are committed separately. A wait exposes capacity for the last pair.
use verikernel_model::ir::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

pub open spec fn wait_one_line() -> FlatPtxLine {
    FlatPtxLine::Inst { inst: KernelInst::WgmmaWaitGroup { max_pending: 1 } }
}

pub open spec fn identity(r: Reg64) -> FlatPtxLine {
    FlatPtxLine::Inst { inst: KernelInst::AddU64Imm { dst_rd: r, lhs_rd: r, imm64: 0 } }
}

pub open spec fn commit() -> FlatPtxLine {
    FlatPtxLine::Inst { inst: KernelInst::WgmmaCommitGroup }
}

pub open spec fn drain() -> FlatPtxLine {
    FlatPtxLine::Inst { inst: KernelInst::WgmmaWaitGroup { max_pending: 0 } }
}

pub open spec fn fence() -> FlatPtxLine {
    FlatPtxLine::Inst { inst: KernelInst::WgmmaFence }
}

pub open spec fn ordinary_site(l: FlatPtxLine) -> bool {
    &&& !line_in_scope(l, CollectiveScope::Warp)
    &&& !line_in_scope(l, CollectiveScope::Warpgroup)
    &&& l is Inst ==> {
        let inst = l->Inst_inst;
        !(inst is TmaStoreS2G || inst is BulkCommitGroup || inst is BulkWaitGroup
            || inst is FenceProxyAsyncSharedCta)
    }
}

pub open spec fn update(l: FlatPtxLine, base: FlatPtxLine) -> bool {
    &&& l is Inst && l->Inst_inst is WgmmaMmaAsyncSsBf16
    &&& wgmma_scale_d(l->Inst_inst)
    &&& wgmma_d_regs(l->Inst_inst) == wgmma_d_regs(base->Inst_inst)
    &&& wgmma_n_dim(l->Inst_inst) == wgmma_n_dim(base->Inst_inst)
}

pub ghost struct Ring {
    pub lines: Seq<FlatPtxLine>,
    pub j: nat,
    pub k: nat,
}

impl Ring {
    pub open spec fn at(self, i: nat) -> FlatPtxLine {
        self.lines[i as int]
    }

    pub open spec fn entry(self) -> nat {
        (self.j - 4) as nat
    }

    pub open spec fn first(self) -> FlatPtxLine {
        self.at(self.entry())
    }

    pub open spec fn ids(self) -> Set<u32> {
        regf32_seq_set(wgmma_d_regs(self.first()->Inst_inst))
    }

    pub open spec fn width(self) -> int {
        wgmma_n_dim(self.first()->Inst_inst)
    }

    pub open spec fn scheduled(self) -> bool {
        self.at(self.j) == wait_one_line()
    }

    pub open spec fn inside(self, i: nat) -> bool {
        self.entry() <= i <= self.k
    }

    pub open spec fn extra(self, i: nat) -> bool {
        i + 3 == self.j || i + 1 == self.j || i == self.j
    }

    pub open spec fn issue(self, i: nat) -> bool {
        i == self.entry() || i + 2 == self.j || i == self.j + 1 || i == self.j + 2
    }

    pub open spec fn site(self, i: nat) -> bool {
        let l = self.at(i);
        if i + 1 == self.entry() {
            l == fence()
        } else if self.extra(i) {
            if self.scheduled() {
                l == (if i == self.j {
                    wait_one_line()
                } else {
                    commit()
                })
            } else {
                exists|r: Reg64| l == #[trigger] identity(r)
            }
        } else if self.issue(i) {
            update(l, self.first())
        } else if i + 1 == self.k {
            l == commit()
        } else if i == self.k {
            l == drain()
        } else {
            ordinary_site(l)
        }
    }

    pub open spec fn valid(self) -> bool {
        &&& 5 <= self.j && self.j + 4 == self.k && self.k < self.lines.len()
        &&& forall|i: nat| i < self.lines.len() ==> #[trigger] self.site(i)
    }

    pub proof fn classify(self, i: nat)
        requires
            self.valid(),
            i < self.lines.len(),
        ensures
            !line_in_scope(self.at(i), CollectiveScope::Warp),
            !(self.at(i) is Inst && (self.at(i)->Inst_inst is TmaStoreS2G || self.at(
                i,
            )->Inst_inst is BulkCommitGroup || self.at(i)->Inst_inst is BulkWaitGroup || self.at(
                i,
            )->Inst_inst is SetMaxNReg || self.at(i)->Inst_inst is FenceProxyAsyncSharedCta
                || self.at(i)->Inst_inst is WgmmaMmaAsyncRsBf16)),
            self.inside(i) || i + 1 == self.entry() ==> self.at(i) is Inst,
            line_in_scope(self.at(i), CollectiveScope::Warpgroup) == (i + 1 == self.entry() || (
            self.inside(i) && (!self.extra(i) || self.scheduled()))),
            self.at(i) == fence() <==> i + 1 == self.entry(),
            self.at(i) == drain() <==> i == self.k,
            self.at(i) == commit() <==> i + 1 == self.k || (self.scheduled() && self.extra(i) && i
                != self.j),
            self.at(i) == wait_one_line() <==> i == self.j && self.scheduled(),
            self.at(i) is Inst && self.at(i)->Inst_inst is WgmmaMmaAsyncSsBf16 <==> self.issue(i),
    {
        assert(self.site(i));
    }

    pub proof fn budget(self)
        requires
            self.valid(),
        ensures
            !has_setmaxnreg(self.lines),
    {
        reveal(has_setmaxnreg_site);
        assert forall|i: int| 0 <= i < self.lines.len() implies !((#[trigger] self.lines[i]) is Inst
            && self.lines[i]->Inst_inst is SetMaxNReg) by {
            self.classify(i as nat);
        }
    }
}

pub ghost struct Change {
    pub a: Ring,
    pub b: Ring,
}

impl Change {
    pub open spec fn valid(self) -> bool {
        &&& self.a.valid() && self.b.valid()
        &&& self.a.j == self.b.j && self.a.k == self.b.k
        &&& self.a.scheduled() != self.b.scheduled()
        &&& self.a.lines.len() == self.b.lines.len()
        &&& forall|i: nat|
            i < self.a.lines.len() && !self.a.extra(i) ==> #[trigger] self.a.at(i) == self.b.at(i)
    }

    pub open spec fn flip(self) -> Self {
        Change { a: self.b, b: self.a }
    }

    pub proof fn reverse(self)
        requires
            self.valid(),
        ensures
            self.flip().valid(),
    {
        assert forall|i: nat|
            i < self.b.lines.len() && !self.b.extra(i) implies #[trigger] self.b.at(i) == self.a.at(
            i,
        ) by {
            assert(self.a.at(i) == self.b.at(i));
        }
    }
}

} // verus!
