//! Compute a byte offset in a wide register before adding the bound
//! pointer. The same rule applies to a direct coordinate or a loaded index.
use super::code::*;
use super::layout::*;
use super::trace::*;
use super::*;

verus! {

pub open spec fn base(h: Grid, a: Run, b: u32) -> bool {
    a.d(b, h.c().params_u64[b] as int)
}

pub open spec fn pair(a: Run, tmp: u32, index: u32, bytes: u32, ptr: u32) -> bool {
    &&& a.has(Op::Wide(tmp, index, bytes))
    &&& at(a.lines(), a.pc() as int + 1, Op::Plus(tmp, ptr, tmp))
}

pub proof fn compute(h: Grid, a: Run, x: Location, tmp: u32, index: u32) -> (b: Run)
    requires
        h.bound(),
        a.valid(),
        h.valid(x),
        a.r(index, flat(h, x)),
        base(h, a, x.b),
        tmp != x.b,
        tmp < a.s().rd.len(),
        pair(a, tmp, index, x.width(&h.s) as u32, x.b),
    ensures
        b.after(a, 2),
        b.d(tmp, h.addr(x)),
        b.v() == a.v(),
        b.ev() == a.ev(),
        b.s() == spec_with_pc(spec_set_rd(a.s(), tmp, h.addr(x)), a.pc() + 2),
{
    hide(Op::line);
    address(h, x);
    let k = x.width(&h.s) as u32;
    if k == 2 {
        assert(0 <= flat(h, x) * 2 <= u64::MAX);
    } else {
        assert(k == 4);
    }
    assert(0 <= a.val(index) * k <= u64::MAX);
    vstd::arithmetic::mul::lemma_mul_is_commutative(flat(h, x), k as int);
    let m = integer::wide(a, tmp, index, k);
    assert(m.ptr(x.b) + m.ptr(tmp) == h.addr(x));
    let b = integer::plus(m, tmp, x.b, tmp);
    assert(b.s().rd =~= a.s().rd.update(tmp as int, Some(h.addr(x))));
    b
}

pub open spec fn params(a: Run, i: u32) -> bool {
    &&& i <= a.s().rd.len()
    &&& forall|j: u32| j < i ==> #[trigger] a.d(j, a.ctx().params_u64[j] as int)
}

pub open spec fn prefix(lines: Seq<FlatPtxLine>, n: u32) -> bool {
    forall|j: u32| j < n ==> #[trigger] at(lines, j as int, Op::Ptr(j, j))
}

pub fn check(lines: &[FlatPtxLine], n: u32) -> (ok: bool)
    ensures
        ok ==> prefix(lines@, n),
{
    let mut i = 0u32;
    while i < n
        invariant
            i <= n,
            prefix(lines@, i),
        decreases n - i,
    {
        if !compare::check(lines, i as usize, Op::Ptr(i, i)) {
            return false;
        }
        i += 1;
    }
    true
}

pub proof fn pointers(a: Run, n: u32) -> (b: Run)
    requires
        a.valid(),
        a.pc() == 0,
        prefix(a.lines(), n),
        n <= a.s().rd.len(),
        forall|j: u32| j < n ==> #[trigger] a.ctx().params_u64.dom().contains(j),
    ensures
        b.after(a, n as nat),
        params(b, n),
        b.pc() == n,
        b.v() == a.v(),
        b.ev() == a.ev(),
        spec_same_register_shape(b.s(), a.s()),
        b.s().mem == a.s().mem,
    decreases n,
{
    hide(Op::line);
    if n == 0 {
        a
    } else {
        let k = (n - 1) as u32;
        let m = pointers(a, k);
        assert(at(a.lines(), k as int, Op::Ptr(k, k)));
        let b = integer::pointer(m, k, k);
        assert forall|j: u32| j < n implies #[trigger] b.d(j, b.ctx().params_u64[j] as int) by {
            if j < k {
                assert(m.d(j, m.ctx().params_u64[j] as int));
            }
        }
        b
    }
}

pub proof fn begin(h: Grid, t: int, n: u32) -> (b: Run)
    requires
        h.bound(),
        0 <= t < h.contexts().len(),
        prefix(h.lines(), n),
        n <= h.s.domain.buffers@.len(),
        n <= h.p.reg_rd_count,
    ensures
        b.valid(),
        b.src == initial(h, t),
        b.pc() == n,
        b.n == n,
        params(b, n),
        b.ctx().params_u64 == h.c().params_u64,
        b.ctx().target_arch == h.l.target_arch,
        b.ctx().coords == g::thread_coords(&h.l, &h.inp, t as nat),
        b.ev().len() == 0,
        b.v() == empty_ideal(),
        b.s().mem == h.mem,
        spec_state_reg_counts_match(b.s(), &h.p),
{
    reveal(g::binding);
    let a = start(initial(h, t));
    crate::model_proofs::operational_state::lemma_initial_state_well_formed(&h.p, h.mem);
    assert(a.ctx().params_u64 == h.c().params_u64);
    assert forall|j: u32| j < n implies #[trigger] a.ctx().params_u64.dom().contains(j) by {
        assert(g::buffer_interval(&h.s, &h.l, &h.inp, h.c(), j));
    }
    pointers(a, n)
}

} // verus!
