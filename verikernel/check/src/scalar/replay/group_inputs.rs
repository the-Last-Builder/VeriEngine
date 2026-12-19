//! A staged result must be supported by initialized operands in the four
//! actual old warps. Recover even the RS lanes that did not own the output
//! without requiring an old D value when scale-D is disabled.
use super::banks::Warp;
use super::fragments::{exchange, values};
use super::group_dot;
use super::operand_rows;
use super::*;
use crate::model_proofs::warp_descriptor::operands::*;
use crate::scalar::tensor::warpgroup::Fragments;
use verikernel_model::fragments::warpgroup as layout;
use verikernel_model::launch::placement::Placement;
use verikernel_model::warp::descriptor::issue as effect;
use verikernel_model::warp::descriptor::issue::*;
use verikernel_model::warp::descriptor::operands::*;
use verikernel_model::warp::{matrix, product};
use verimath_check::graph::formula::*;

verus! {

pub(super) open spec fn decoded(f: &Fragments, op: KernelInst) -> bool {
    &&& f.destinations() == destinations(op) && f.destinations().no_duplicates()
    &&& f.width() == width(op) && f.accumulates() == accumulates(op)
    &&& match op {
        KernelInst::WgmmaMmaAsyncSsBf16 { .. } => f.sources() is None,
        KernelInst::WgmmaMmaAsyncRsBf16 { a_r4, .. } => f.sources() == Some(a_r4@),
        _ => false,
    }
}

/// The flattened contexts use group-local rank. The physical and packed
/// images retain the warp partition used by ordinary instruction replay.
pub(super) open spec fn banks_at(
    s: &OpSpec,
    l: &CoreLaunch,
    p: Placement,
    inp: &InputState,
    contexts: Seq<ThreadContext>,
    warps: Seq<Warp>,
    x: Image,
) -> bool {
    &&& contexts.len() == 128 && warps.len() == 4
    &&& x.warps.len() == 4 && x.packed.len() == 4
    &&& forall|g: int|
        0 <= g < 4 ==> (#[trigger] warps[g]).ready(
            s,
            inp,
            l,
            p,
            contexts.subrange(32 * g, 32 * g + 32),
            x.warps[g],
            x.packed[g],
        )
}

pub(super) proof fn lemma_placed(
    s: &OpSpec,
    l: &CoreLaunch,
    p: Placement,
    inp: &InputState,
    contexts: Seq<ThreadContext>,
    warps: Seq<Warp>,
    x: Image,
)
    requires
        banks_at(s, l, p, inp, contexts, warps, x),
    ensures
        effect::shape(x),
        operand_rows::placed(s, l, p, warps, contexts, snapshot(x)),
        forall|t: int|
            0 <= t < 128 ==> {
                let a = #[trigger] snapshot(x).threads[t];
                &&& a == x.warps[t / 32].threads[t % 32]
                &&& spec_state_well_formed(a)
                &&& registers::represented(
                    warps[t / 32].lanes@[t % 32].bank@,
                    old_at(s, inp),
                    a,
                    x.warps[t / 32].ideals[t % 32],
                )
            },
{
    hide(registers::represented);
    assert forall|g: int| 0 <= g < 4 implies {
        &&& verikernel_model::warp::rounds::full(#[trigger] x.warps[g])
        &&& x.warps[g].threads.len() == 32 && x.packed[g].len() == 32
    } by {
        assert(warps[g].ready(
            s,
            inp,
            l,
            p,
            contexts.subrange(32 * g, 32 * g + 32),
            x.warps[g],
            x.packed[g],
        ));
    }
    assert(effect::shape(x));
    assert forall|t: int| 0 <= t < 128 implies {
        let a = #[trigger] snapshot(x).threads[t];
        &&& a == x.warps[t / 32].threads[t % 32]
        &&& spec_state_well_formed(a)
        &&& registers::represented(
            warps[t / 32].lanes@[t % 32].bank@,
            old_at(s, inp),
            a,
            x.warps[t / 32].ideals[t % 32],
        )
        &&& address::placed(s, l, p, &warps[t / 32].lanes@[t % 32].addr, contexts[t], a)
    } by {
        let g = t / 32;
        let cs = contexts.subrange(32 * g, 32 * g + 32);
        assert(warps[g].ready(s, inp, l, p, cs, x.warps[g], x.packed[g]));
        assert(cs[t % 32] == contexts[t]);
    }
}

pub(super) open spec fn sampled(
    l: &CoreLaunch,
    p: Placement,
    x: Image,
    op: KernelInst,
    a: &[[Float; 8]],
    b: &[[Float; 8]],
    original: spec_fn(Cell) -> real,
) -> bool {
    let s = snapshot(x);
    &&& forall|r: int, k: int|
        op is WgmmaMmaAsyncSsBf16 && 0 <= r < 64 && 0 <= k < 16 ==> exchange::shared_cell(
            x.shared,
            x.values,
            #[trigger] a_key(l, p, s, op, r, k),
            a[2 * r + k / 8][k % 8],
            original,
        )
    &&& forall|c: int, k: int|
        0 <= c < width(op) && 0 <= k < 16 ==> exchange::shared_cell(
            x.shared,
            x.values,
            #[trigger] b_key(l, p, s, op, c, k),
            b[2 * c + k / 8][k % 8],
            original,
        )
}

proof fn lemma_footprint_initialized(
    l: &CoreLaunch,
    p: Placement,
    x: Image,
    op: KernelInst,
    a: &[[Float; 8]],
    b: &[[Float; 8]],
    original: spec_fn(Cell) -> real,
)
    requires
        addressable(l, p, snapshot(x), op),
        sampled(l, p, x, op, a, b, original),
    ensures
        footprint(l, p, snapshot(x), op).subset_of(x.shared.dom()),
        footprint(l, p, snapshot(x), op).subset_of(x.values.dom()),
{
    hide(footprint);
    let s = snapshot(x);
    assert forall|h: int| #[trigger]
        footprint(l, p, s, op).contains(h) implies x.shared.dom().contains(h)
        && x.values.dom().contains(h) by {
        let (r, c, k) = lemma_footprint(l, p, s, op, h);
        if h == b_key(l, p, s, op, c, k) {
            assert(exchange::shared_cell(x.shared, x.values, h, b[2 * c + k / 8][k % 8], original));
        } else {
            assert(h == a_key(l, p, s, op, r, k));
            assert(exchange::shared_cell(x.shared, x.values, h, a[2 * r + k / 8][k % 8], original));
        }
    }
}

/// A successful dot for any column in each A row used all sixteen k
/// coordinates. Invert the layout to recover each packed register, including
/// words in lanes other than the one producing that result.
proof fn lemma_rs_slot(
    l: &CoreLaunch,
    x: Image,
    warps: &[Warp],
    f: &Fragments,
    a: &[[Float; 8]],
    b: &[[Float; 8]],
    results: Seq<Float>,
    original: spec_fn(Cell) -> real,
    regs: Seq<Reg32>,
    t: int,
    j: int,
)
    requires
        effect::shape(x),
        group_dot::staged(l.target_arch, f, warps, a, b, results),
        f.sources() == Some(regs),
        0 <= t < 128,
        0 <= j < 4,
        exists|bank: &[Vec<Option<[Float; 2]>>]| #[trigger]
            bank@ == warps[t / 32].pairs@ && values::represents(
                bank,
                x.warps[t / 32],
                x.packed[t / 32],
                original,
            ),
    ensures
        spec_current_r(x.warps[t / 32].threads[t % 32], regs[j]) is Ok,
        product::packed_pair(x.packed[t / 32][t % 32], regs[j].id),
{
    let (row, k) = layout::a_coord(t, j, 0);
    crate::model_proofs::fragments::warpgroup::lemma_a_coord(t, j, 0);
    let (u, i) = layout::d_slot(row, 0);
    crate::model_proofs::fragments::warpgroup::lemma_d_slot(f.width(), row, 0);
    group_dot::lemma_cell(l.target_arch, f, warps, a, b, results, u, i);
    let r = results[u * (f.width() / 2) + i];
    let bank = choose|bank: &[Vec<Option<[Float; 2]>>]| #[trigger]
        bank@ == warps[t / 32].pairs@ && values::represents(
            bank,
            x.warps[t / 32],
            x.packed[t / 32],
            original,
        );
    let (src, _, _) = group_dot::bound::lemma_operands(l.target_arch, f, warps, a, b, u, i, r);
    assert(group_dot::register_at(warps, regs, row, k, src[k]));
    let pair = bank[t % 32]@[regs[j].id as int]->Some_0;
    values::lemma_source(
        bank,
        x.warps[t / 32],
        x.packed[t / 32],
        original,
        regs,
        (t % 32, j, 0),
        src[k],
    );
    values::lemma_source(
        bank,
        x.warps[t / 32],
        x.packed[t / 32],
        original,
        regs,
        (t % 32, j, 1),
        pair[1],
    );
}

proof fn lemma_old_d(
    l: &CoreLaunch,
    x: Image,
    warps: &[Warp],
    f: &Fragments,
    a: &[[Float; 8]],
    b: &[[Float; 8]],
    results: Seq<Float>,
    original: spec_fn(Cell) -> real,
    t: int,
    i: int,
)
    requires
        group_dot::staged(l.target_arch, f, warps, a, b, results),
        0 <= t < 128,
        0 <= i < f.width() / 2,
        registers::represented(
            warps[t / 32].lanes@[t % 32].bank@,
            original,
            snapshot(x).threads[t],
            x.warps[t / 32].ideals[t % 32],
        ),
    ensures
        ({
            let d = f.destinations()[i];
            let pre = snapshot(x).threads[t];
            &&& d.id < pre.f.len()
            &&& f.accumulates() ==> spec_current_f(pre, d) is Ok
            &&& f.accumulates() ==> ideal_reg(pre, x.warps[t / 32].ideals[t % 32], d) is Some
        }),
{
    group_dot::lemma_cell(l.target_arch, f, warps, a, b, results, t, i);
    let d = f.destinations()[i];
    let bank = warps[t / 32].lanes@[t % 32].bank@;
    if f.accumulates() {
        assert(bank[d.id as int] is Some);
        registers::lemma_read(
            bank,
            original,
            snapshot(x).threads[t],
            x.warps[t / 32].ideals[t % 32],
            d,
            bank[d.id as int]->Some_0,
        );
    }
}

pub(super) open spec fn packed_at(
    warps: &[Warp],
    x: Image,
    original: spec_fn(Cell) -> real,
) -> bool {
    forall|g: int|
        #![trigger warps[g]]
        0 <= g < 4 ==> exists|bank: &[Vec<Option<[Float; 2]>>]| #[trigger]
            bank@ == warps[g].pairs@ && values::represents(bank, x.warps[g], x.packed[g], original)
}

pub(super) proof fn lemma_defined(
    s: &OpSpec,
    l: &CoreLaunch,
    p: Placement,
    inp: &InputState,
    contexts: Seq<ThreadContext>,
    x: Image,
    op: KernelInst,
    warps: &[Warp],
    f: &Fragments,
    a: &[[Float; 8]],
    b: &[[Float; 8]],
    results: Seq<Float>,
)
    requires
        banks_at(s, l, p, inp, contexts, warps@, x),
        addressable(l, p, snapshot(x), op),
        decoded(f, op),
        matrix::valid_shared(x.shared),
        sampled(l, p, x, op, a, b, old_at(s, inp)),
        packed_at(warps, x, old_at(s, inp)),
        group_dot::staged(l.target_arch, f, warps, a, b, results),
    ensures
        effect::defined(l, p, x, op),
        group_dot::bound::inputs(l, p, x, op, warps, f, a, b, old_at(s, inp)),
{
    hide(operand_rows::placed);
    hide(ideal_reg);
    hide(product::packed_pair);
    hide(operand_rows::placed);
    hide(registers::represented);
    hide(group_dot::cell);
    lemma_placed(s, l, p, inp, contexts, warps@, x);
    lemma_footprint_initialized(l, p, x, op, a, b, old_at(s, inp));
    let snap = snapshot(x);
    let d = destinations(op);
    assert(spec_wgmma_bf16_shape(width(op) as u32, d.len()));
    assert forall|t: int, i: int|
        #![trigger spec_current_f(snap.threads[t],d[i])]
        #![trigger ideal_reg(snap.threads[t],x.warps[t/32].ideals[t%32],d[i])]
        0 <= t < 128 && 0 <= i < d.len() implies {
        &&& d[i].id < snap.threads[t].f.len()
        &&& accumulates(op) ==> spec_current_f(snap.threads[t], d[i]) is Ok
        &&& accumulates(op) ==> ideal_reg(
            snap.threads[t],
            x.warps[t / 32].ideals[t % 32],
            d[i],
        ) is Some
    } by {
        lemma_old_d(l, x, warps, f, a, b, results, old_at(s, inp), t, i);
    }
    match op {
        KernelInst::WgmmaMmaAsyncRsBf16 { a_r4, .. } => {
            assert forall|t: int, j: int|
                0 <= t < 128 && 0 <= j < 4 implies #[trigger] spec_current_r(
                snap.threads[t],
                a_r4[j],
            ) is Ok by {
                lemma_rs_slot(l, x, warps, f, a, b, results, old_at(s, inp), a_r4@, t, j);
            }
            assert forall|t: int, j: int|
                0 <= t < 128 && 0 <= j < 4 implies #[trigger] product::packed_pair(
                x.packed[t / 32][t % 32],
                a_r4[j].id,
            ) by {
                lemma_rs_slot(l, x, warps, f, a, b, results, old_at(s, inp), a_r4@, t, j);
            }
            assert(ready(l, p, snap, op));
            assert(effect::defined(l, p, x, op));
        },
        _ => {
            assert(ready(l, p, snap, op));
            assert(effect::defined(l, p, x, op));
        },
    }
    assert forall|g: int, j: int| 0 <= g < 4 && 0 <= j < 32 implies registers::represented(
        (#[trigger] warps[g].lanes@[j]).bank@,
        old_at(s, inp),
        x.warps[g].threads[j],
        x.warps[g].ideals[j],
    ) by {
        let t = 32 * g + j;
        assert(snap.threads[t] == x.warps[g].threads[j]);
    }
}

/// Feasibility comes from the actual staged cells, not from choosing one
/// convenient hardware outcome. Keep the request arbitrary.
pub(super) proof fn lemma_progress(
    l: &CoreLaunch,
    p: Placement,
    x: Image,
    op: KernelInst,
    warps: &[Warp],
    f: &Fragments,
    a: &[[Float; 8]],
    b: &[[Float; 8]],
    original: spec_fn(Cell) -> real,
    results: Seq<Float>,
    request: Request,
)
    requires
        group_dot::bound::inputs(l, p, x, op, warps, f, a, b, original),
        group_dot::staged(l.target_arch, f, warps, a, b, results),
    ensures
        effect::response(l, p, x, op, request) is Some,
{
    hide(dot);
    hide(effect::defined);
    hide(group_dot::cell);
    let s = snapshot(x);
    assert forall|row: int, col: int|
        0 <= row < 64 && 0 <= col < width(
            op,
        ) implies verikernel_model::fragments::mma_cell_feasible(
        l.target_arch,
        #[trigger] dot(l, p, s, op, row, col),
    ) by {
        crate::model_proofs::fragments::warpgroup::lemma_d_slot(f.width(), row, col);
        let (t, i) = layout::d_slot(row, col);
        group_dot::lemma_cell(l.target_arch, f, warps, a, b, results, t, i);
        group_dot::bound::lemma_cell(
            l,
            p,
            x,
            op,
            warps,
            f,
            a,
            b,
            original,
            t,
            i,
            results[t * (f.width() / 2) + i],
        );
    }
    crate::model_proofs::warp_descriptor::issue::lemma_progress(l, p, x, op, request);
}

} // verus!
