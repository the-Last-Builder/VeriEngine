//! Resolve all 32 row providers against one placed declaration. This deliberately
//! excludes transfers spanning declarations, even adjacent ones. Participation at
//! the same dynamic visit and the visible CTA images still come from the caller.
use super::*;
use crate::warp::matrix::values::*;
use crate::warp::matrix::*;

mod controls;

verus! {

pub open spec fn covers(
    l: &CoreLaunch,
    p: Placement,
    pre: WarpState,
    addr: Reg32,
    id: u32,
) -> bool {
    match binding(l, p, id) {
        Some(r) => valid_rows(r, pre, addr),
        None => false,
    }
}

pub open spec fn resolve(l: &CoreLaunch, p: Placement, pre: WarpState, addr: Reg32) -> Option<
    SharedRange,
> {
    if full(pre) && (exists|id: u32| covers(l, p, pre, addr, id)) {
        let id = choose|id: u32| covers(l, p, pre, addr, id);
        binding(l, p, id)
    } else {
        None
    }
}

/// Even one common byte determines the declaration, regardless of symbol order.
pub proof fn lemma_unique(
    l: &CoreLaunch,
    p: Placement,
    a: u32,
    b: u32,
    x: SharedRange,
    y: SharedRange,
    byte: int,
)
    requires
        binding(l, p, a) == Some(x),
        binding(l, p, b) == Some(y),
        x.base <= byte < x.base + x.bytes,
        y.base <= byte < y.base + y.bytes,
    ensures
        a == b,
        x == y,
{
    if a != b {
        lemma_disjoint(l, p, a, b, x, y);
    }
}

pub proof fn lemma_resolve(
    l: &CoreLaunch,
    p: Placement,
    pre: WarpState,
    addr: Reg32,
    r: SharedRange,
) -> (i: int)
    requires
        resolve(l, p, pre, addr) == Some(r),
    ensures
        full(pre),
        valid_rows(r, pre, addr),
        admissible(l, p),
        0 <= i < l.shared_regions@.len(),
        binding(l, p, l.shared_regions@[i].region_id) == Some(r),
        spec_find_shared_decl(l, l.shared_regions@[i].region_id) == Some(l.shared_regions@[i]),
        r.base == p.origin + p.offsets[i] && r.bytes == l.shared_regions@[i].count,
{
    let id = choose|id: u32| covers(l, p, pre, addr, id);
    lemma_bound_region(l, p, id, r)
}

/// Any covering binding is the one returned: the two candidate ranges must
/// contain the same first byte from lane zero's actual source register.
pub proof fn lemma_resolves(
    l: &CoreLaunch,
    p: Placement,
    pre: WarpState,
    addr: Reg32,
    id: u32,
    r: SharedRange,
)
    requires
        full(pre),
        binding(l, p, id) == Some(r),
        valid_rows(r, pre, addr),
    ensures
        resolve(l, p, pre, addr) == Some(r),
{
    assert(covers(l, p, pre, addr, id));
    let other = choose|b: u32| covers(l, p, pre, addr, b);
    let s = binding(l, p, other)->Some_0;
    assert(valid_rows(s, pre, addr));
    assert(r.base <= rows(pre, addr)[0] && s.base <= rows(pre, addr)[0]);
    lemma_unique(l, p, id, other, r, s, rows(pre, addr)[0]);
}

pub open spec fn address(line: FlatPtxLine) -> Option<Reg32> {
    match line {
        FlatPtxLine::Inst { inst: KernelInst::StMatrixX4B16 { addr_r, .. } }
        | FlatPtxLine::Inst { inst: KernelInst::LdMatrixX4B16 { addr_r, .. } } => Some(addr_r),
        _ => None,
    }
}

pub open spec fn step(
    l: &CoreLaunch,
    p: Placement,
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    pre: WarpState,
    shared: Map<int, u16>,
    v: MatrixValues,
) -> Option<ValueTransfer> {
    if !participants(contexts) || contexts[0].target_arch != l.target_arch || !warp_ready(
        lines,
        pre.threads,
    ) {
        None
    } else {
        match address(lines[pre.threads[0].pc as int]) {
            Some(addr) => match resolve(l, p, pre, addr) {
                Some(r) => matrix_value_step(lines, contexts, r, pre, shared, v),
                None => None,
            },
            None => None,
        }
    }
}

/// Recover the original joint transition, including the exact physical image,
/// footprints and register updates, without choosing a second execution.
pub proof fn lemma_step(
    l: &CoreLaunch,
    p: Placement,
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    pre: WarpState,
    shared: Map<int, u16>,
    v: MatrixValues,
    out: ValueTransfer,
) -> (result: (int, Reg32, SharedRange))
    requires
        step(l, p, lines, contexts, pre, shared, v) == Some(out),
    ensures
        admissible(l, p),
        participants(contexts) && contexts[0].target_arch == l.target_arch,
        full(pre) && warp_ready(lines, pre.threads),
        ({
            let (i, addr, r) = result;
            &&& address(lines[pre.threads[0].pc as int]) == Some(addr)
            &&& resolve(l, p, pre, addr) == Some(r) && valid_rows(r, pre, addr)
            &&& 0 <= i < l.shared_regions@.len()
            &&& binding(l, p, l.shared_regions@[i].region_id) == Some(r)
            &&& spec_find_shared_decl(l, l.shared_regions@[i].region_id) == Some(
                l.shared_regions@[i],
            )
            &&& r.base == p.origin + p.offsets[i] && r.bytes == l.shared_regions@[i].count
            &&& matrix_value_step(lines, contexts, r, pre, shared, v) == Some(out)
            &&& matrix_step(lines, contexts, r, pre, shared) == Some(out.physical)
        }),
{
    let addr = address(lines[pre.threads[0].pc as int])->Some_0;
    let r = resolve(l, p, pre, addr)->Some_0;
    let i = lemma_resolve(l, p, pre, addr, r);
    (i, addr, r)
}

pub proof fn lemma_dispatch(
    l: &CoreLaunch,
    p: Placement,
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    pre: WarpState,
    shared: Map<int, u16>,
    v: MatrixValues,
    id: u32,
    r: SharedRange,
    out: ValueTransfer,
)
    requires
        binding(l, p, id) == Some(r),
        matrix_value_step(lines, contexts, r, pre, shared, v) == Some(out),
        contexts[0].target_arch == l.target_arch,
    ensures
        step(l, p, lines, contexts, pre, shared, v) == Some(out),
{
    let line = lines[pre.threads[0].pc as int];
    assert(address(line) is Some);
    let addr = address(line)->Some_0;
    assert(valid_rows(r, pre, addr));
    lemma_resolves(l, p, pre, addr, id, r);
}

} // verus!
