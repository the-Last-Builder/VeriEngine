//! Erase selected commits and waits in the reference program. Structured
//! lowering preserves labels and the PCs of all memory and arithmetic events.
use super::sites::*;
use verikernel_model::ir::*;
use verikernel_model::machine::*;
use vstd::prelude::*;

verus! {

pub open spec fn equivalent(a: FlatPtxLine, b: FlatPtxLine) -> bool {
    a == b || ((a == commit() || a == wait_one_line()) && exists|r: Reg64|
        b == #[trigger] identity(r))
}

pub open spec fn replaced(a: Seq<FlatPtxLine>, b: Seq<FlatPtxLine>) -> bool {
    &&& a.len() == b.len()
    &&& forall|i: int| 0 <= i < a.len() ==> #[trigger] equivalent(a[i], b[i])
}

pub proof fn compose(a: Seq<FlatPtxLine>, b: Seq<FlatPtxLine>, c: Seq<FlatPtxLine>)
    requires
        replaced(a, b),
        replaced(b, c),
    ensures
        replaced(a, c),
{
    assert forall|i: int| 0 <= i < a.len() implies #[trigger] equivalent(a[i], c[i]) by {
        assert(equivalent(a[i], b[i]));
        assert(equivalent(b[i], c[i]));
    }
}

pub proof fn surround(
    a: Seq<FlatPtxLine>,
    b: Seq<FlatPtxLine>,
    left: Seq<FlatPtxLine>,
    right: Seq<FlatPtxLine>,
)
    requires
        replaced(a, b),
    ensures
        replaced(left + a + right, left + b + right),
{
    let x = left + a + right;
    let y = left + b + right;
    assert forall|i: int| 0 <= i < x.len() implies #[trigger] equivalent(x[i], y[i]) by {
        if left.len() <= i < left.len() + a.len() {
            assert(equivalent(a[i - left.len()], b[i - left.len()]));
        } else {
            assert(x[i] == y[i]);
        }
    }
}

pub open spec fn rewrite(a: Seq<KernelStmt>, b: Seq<KernelStmt>) -> bool {
    &&& spec_label_need(a) == spec_label_need(b)
    &&& forall|n: nat| replaced(#[trigger] spec_lower_body(a, n), spec_lower_body(b, n))
}

proof fn first(a: Seq<KernelStmt>, n: nat)
    requires
        a.len() > 0,
    ensures
        spec_label_need(a) == spec_label_need(seq![a[0]]) + spec_label_need(a.skip(1)),
        spec_lower_body(a, n) == spec_lower_body(seq![a[0]], n) + spec_lower_body(
            a.skip(1),
            n + spec_label_need(seq![a[0]]),
        ),
{
    broadcast use Seq::add_empty_right;

    assert(seq![a[0]].skip(1) =~= Seq::empty());
    reveal_with_fuel(spec_label_need, 2);
    reveal_with_fuel(spec_lower_body, 2);

}

pub proof fn replace(a: Seq<KernelStmt>, b: Seq<KernelStmt>, i: int)
    requires
        0 <= i < a.len(),
        b == a.update(i, b[i]),
        rewrite(seq![a[i]], seq![b[i]]),
    ensures
        rewrite(a, b),
    decreases i,
{
    first(a, 0);
    first(b, 0);
    if i == 0 {
        assert(a.skip(1) =~= b.skip(1));
    } else {
        assert(b.skip(1) =~= a.skip(1).update(i - 1, b[i]));
        replace(a.skip(1), b.skip(1), i - 1);
    }
    assert(spec_label_need(a) == spec_label_need(b));
    assert forall|n: nat| replaced(#[trigger] spec_lower_body(a, n), spec_lower_body(b, n)) by {
        first(a, n);
        first(b, n);
        let x = spec_lower_body(seq![a[0]], n);
        let y = spec_lower_body(seq![b[0]], n);
        let k = n + spec_label_need(seq![a[0]]);
        let u = spec_lower_body(a.skip(1), k);
        let v = spec_lower_body(b.skip(1), k);
        if i == 0 {
            surround(x, y, seq![], u);
            assert(seq![] + x + u =~= x + u);
            assert(seq![] + y + u =~= y + u);
        } else {
            surround(u, v, x, seq![]);
            assert(x + u + seq![] =~= x + u);
            assert(x + v + seq![] =~= x + v);
        }
    }
}

pub(super) fn compare(lines: &[FlatPtxLine], j: usize, k: usize, Ghost(a): Ghost<Ring>) -> (ok:
    bool)
    requires
        a.valid(),
        a.scheduled(),
        j == a.j,
        k == a.k,
        replaced(a.lines, lines@),
    ensures
        ok ==> (Change { a, b: Ring { lines: lines@, ..a } }).valid(),
{
    if !matches!(lines[k-1],FlatPtxLine::Inst{inst: KernelInst::WgmmaCommitGroup})
        || !matches!(lines[j-3],FlatPtxLine::Inst{inst: KernelInst::AddU64Imm{..}})
        || !matches!(lines[j-1],FlatPtxLine::Inst{inst: KernelInst::AddU64Imm{..}})
        || !matches!(lines[j],FlatPtxLine::Inst{inst: KernelInst::AddU64Imm{..}}) {
        return false;
    }
    proof {
        let b = Ring { lines: lines@, ..a };
        assert forall|i: nat| i < a.lines.len() && !a.extra(i) implies #[trigger] a.at(i) == b.at(
            i,
        ) by {
            assert(equivalent(a.at(i), b.at(i)));
            a.classify(i);
        }
        assert(a.first() == b.first());
        assert forall|i: nat| i < lines@.len() implies #[trigger] b.site(i) by {
            assert(a.site(i));
            assert(equivalent(a.at(i), b.at(i)));
            if a.extra(i) {
                assert(b.at(i) != a.at(i));
            } else {
                assert(a.at(i) == b.at(i));
            }
        }
    }
    true
}

} // verus!
