//! One runtime query length, shared by all inputs, outputs and both calls.
use crate::tiled::tail_gemm::grid::*;
use verimath_model::opspec::{BufferDecl, Extent};
use verimath_model::{CoreDy, CoreValueRange};

verus! {

#[derive(Clone,Copy)]
pub enum Layout {
    Query,
    Block,
    Table,
    Lengths,
    Partial,
    Stats,
}

pub open spec fn c(n: u64) -> Extent {
    Extent::Const { val: n }
}

impl Layout {
    pub open spec fn axes(self) -> Seq<Extent> {
        let r = Extent::Dim { dim_id: 0 };
        match self {
            Layout::Query => seq![c(2), c(4), r, c(128)],
            Layout::Block => seq![c(512), c(2), c(16), c(128)],
            Layout::Table => seq![c(2), c(256)],
            Layout::Lengths => seq![c(2)],
            Layout::Partial => seq![c(2), c(2), c(4), r, c(128)],
            Layout::Stats => seq![c(2), c(2), c(4), r],
        }
    }

    pub open spec fn shape(self, m: int) -> Shape {
        match self {
            Layout::Query => seq![2int, 4int, m, 128int],
            Layout::Block => seq![512int, 2int, 16int, 128int],
            Layout::Table => seq![2int, 256int],
            Layout::Lengths => seq![2int],
            Layout::Partial => seq![2int, 2int, 4int, m, 128int],
            Layout::Stats => seq![2int, 2int, 4int, m],
        }
    }

    pub(super) fn check(self, a: &[Extent]) -> (ok: bool)
        ensures
            ok ==> a@ == self.axes(),
    {
        let ok = match self {
            Layout::Query => a.len() == 4 && matches!(a[0],Extent::Const{val:2})
                && matches!(a[1],Extent::Const{val:4}) && matches!(a[2],Extent::Dim{dim_id:0})
                && matches!(a[3],Extent::Const{val:128}),
            Layout::Block => a.len() == 4 && matches!(a[0],Extent::Const{val:512})
                && matches!(a[1],Extent::Const{val:2}) && matches!(a[2],Extent::Const{val:16})
                && matches!(a[3],Extent::Const{val:128}),
            Layout::Lengths => a.len() == 1 && matches!(a[0],Extent::Const{val:2}),
            Layout::Table => a.len() == 2 && matches!(a[0],Extent::Const{val:2})
                && matches!(a[1],Extent::Const{val:256}),
            Layout::Partial | Layout::Stats => (if matches!(self,Layout::Partial) {
                a.len() == 5 && matches!(a[4],Extent::Const{val:128})
            } else {
                a.len() == 4
            }) && matches!(a[0],Extent::Const{val:2}) && matches!(a[1],Extent::Const{val:2})
                && matches!(a[2],Extent::Const{val:4}) && matches!(a[3],Extent::Dim{dim_id:0}),
        };
        proof {
            if ok {
                assert(a@ =~= self.axes());
            }
        }
        ok
    }

    pub proof fn instantiate(self, env: spec_fn(u32) -> int)
        requires
            1 <= env(0) <= 128,
        ensures
            shape(self.axes(), env) == self.shape(env(0)),
            positive(self.shape(env(0))),
            1 <= self.shape(env(0)).len() <= 5,
            size(self.shape(env(0))) <= 2097152,
    {
        let sh = self.shape(env(0));
        assert(1 <= sh.len() <= 5);
        volume(sh);
        match self {
            Layout::Query => {
                assert(size(sh) <= 2097152) by (nonlinear_arith)
                    requires
                        1 <= env(0) <= 128,
                        sh[0] as nat == 2,
                        sh[1] as nat == 4,
                        sh[2] as nat == env(0),
                        sh[3] as nat == 128,
                        size(sh) == (sh[0] as nat) * ((sh[1] as nat) * ((sh[2] as nat) * ((
                        sh[3] as nat)))),
                ;
            },
            Layout::Block => {
                assert(size(sh) <= 2097152) by (nonlinear_arith)
                    requires
                        1 <= env(0) <= 128,
                        sh[0] as nat == 512,
                        sh[1] as nat == 2,
                        sh[2] as nat == 16,
                        sh[3] as nat == 128,
                        size(sh) == (sh[0] as nat) * ((sh[1] as nat) * ((sh[2] as nat) * ((
                        sh[3] as nat)))),
                ;
            },
            Layout::Table => {
                assert(size(sh) <= 2097152) by (nonlinear_arith)
                    requires
                        1 <= env(0) <= 128,
                        sh[0] as nat == 2,
                        sh[1] as nat == 256,
                        size(sh) == (sh[0] as nat) * ((sh[1] as nat)),
                ;
            },
            Layout::Lengths => {
                assert(size(sh) <= 2097152) by (nonlinear_arith)
                    requires
                        1 <= env(0) <= 128,
                        sh[0] as nat == 2,
                        size(sh) == (sh[0] as nat),
                ;
            },
            Layout::Partial => {
                assert(size(sh) <= 2097152) by (nonlinear_arith)
                    requires
                        1 <= env(0) <= 128,
                        sh[0] as nat == 2,
                        sh[1] as nat == 2,
                        sh[2] as nat == 4,
                        sh[3] as nat == env(0),
                        sh[4] as nat == 128,
                        size(sh) == (sh[0] as nat) * ((sh[1] as nat) * ((sh[2] as nat) * ((
                        sh[3] as nat) * ((sh[4] as nat))))),
                ;
            },
            Layout::Stats => {
                assert(size(sh) <= 2097152) by (nonlinear_arith)
                    requires
                        1 <= env(0) <= 128,
                        sh[0] as nat == 2,
                        sh[1] as nat == 2,
                        sh[2] as nat == 4,
                        sh[3] as nat == env(0),
                        size(sh) == (sh[0] as nat) * ((sh[1] as nat) * ((sh[2] as nat) * ((
                        sh[3] as nat)))),
                ;
            },
        }
        assert(sh =~= shape(self.axes(), env)) by {
            assert forall|i: int| 0 <= i < sh.len() implies sh[i] == shape(self.axes(), env)[i] by {
                assert(i == 0 || i == 1 || i == 2 || i == 3 || i == 4);
            }
        }
        assert forall|i: int| 0 <= i < sh.len() implies #[trigger] sh[i] > 0 by {
            assert(i == 0 || i == 1 || i == 2 || i == 3 || i == 4);
        }
    }
}

proof fn volume(sh: Shape)
    requires
        1 <= sh.len() <= 5,
    ensures
        sh.len() == 1 ==> size(sh) == sh[0] as nat,
        sh.len() == 2 ==> size(sh) == (sh[0] as nat) * (sh[1] as nat),
        sh.len() == 4 ==> size(sh) == (sh[0] as nat) * ((sh[1] as nat) * ((sh[2] as nat) * ((
        sh[3] as nat)))),
        sh.len() == 5 ==> size(sh) == (sh[0] as nat) * ((sh[1] as nat) * ((sh[2] as nat) * ((
        sh[3] as nat) * ((sh[4] as nat))))),
        sh.len() == 3 ==> size(sh) == (sh[0] as nat) * ((sh[1] as nat) * ((sh[2] as nat))),
    decreases sh.len(),
{
    let rest = sh.skip(1);
    assert(rest.len() + 1 == sh.len());
    if rest.len() > 0 {
        volume(rest);
    } else {
        assert(size(rest) == 1);
        assert(size(sh) == (sh[0] as nat) * size(rest));
        assert(size(sh) == (sh[0] as nat) * 1nat);
    }
    assert(size(sh) == (sh[0] as nat) * size(rest));
    if sh.len() == 2 {
        assert(rest[0] == sh[1]);
    }
    if sh.len() >= 3 {
        assert(rest[0] == sh[1] && rest[1] == sh[2]);
        if sh.len() >= 4 {
            assert(rest[2] == sh[3]);
        }
        if sh.len() == 5 {
            assert(rest[3] == sh[4]);
        }
    }
}

pub open spec fn interval(lo: i128, hi: i128) -> CoreValueRange {
    CoreValueRange { lo: CoreDy { m: lo, e: 0 }, hi: CoreDy { m: hi, e: 0 } }
}

pub open spec fn scaled_range() -> CoreValueRange {
    CoreValueRange { lo: CoreDy { m: -1i128, e: -3i64 }, hi: CoreDy { m: 1, e: -3i64 } }
}

pub open spec fn matches_tensor(
    b: &BufferDecl,
    x: Layout,
    d: Storage,
    r: Option<CoreValueRange>,
) -> bool {
    b.shape@ == x.axes() && b.dtype == d && b.value_range == r && b.elem_invariant is None
}

fn same(a: CoreDy, b: CoreDy) -> (ok: bool)
    ensures
        ok == (a == b),
{
    a.m == b.m && a.e == b.e
}

pub(super) fn tensor(b: &BufferDecl, x: Layout, d: Storage, r: Option<CoreValueRange>) -> (ok: bool)
    ensures
        ok ==> matches_tensor(b, x, d, r),
{
    if !x.check(&b.shape) || b.elem_invariant.is_some()
        || !matches!((b.dtype,d),
        (Storage::Bf16,Storage::Bf16)|(Storage::U32,Storage::U32)|(Storage::F32,Storage::F32)) {
        return false;
    }
    match (b.value_range, r) {
        (None, None) => true,
        (Some(v), Some(w)) => same(v.lo, w.lo) && same(v.hi, w.hi),
        _ => false,
    }
}

pub(super) fn span(lo: i128, hi: i128) -> (r: Option<CoreValueRange>)
    ensures
        r == Some(interval(lo, hi)),
{
    Some(CoreValueRange { lo: CoreDy { m: lo, e: 0 }, hi: CoreDy { m: hi, e: 0 } })
}

} // verus!
