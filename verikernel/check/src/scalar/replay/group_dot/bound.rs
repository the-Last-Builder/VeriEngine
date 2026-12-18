//! Bind a staged WGMMA cell to the old issue image. The same gathered values
//! must cover every physical reply, not just a selected joint write.
use super::super::fragments::{exchange, values};
use super::*;
use crate::scalar::float::packed::*;
use verikernel_model::fragments;
use verikernel_model::hardware::tensor::Bf16Dot;
use verikernel_model::ideal::*;
use verikernel_model::launch::{placement::Placement, CoreLaunch};
use verikernel_model::warp::descriptor::{issue, operands::*};
use verimath_check::graph::formula::*;
use verimath_check::numerics::affine;
use verimath_model::opspec::semantics::InputState;

verus! {

/// Each sampled half is interpreted at its own descriptor address. For RS
/// use the packed slice of the actual source warp, not the destination lane.
pub(in crate::scalar::replay) open spec fn inputs(
    l: &CoreLaunch,
    p: Placement,
    x: issue::Image,
    op: KernelInst,
    warps: &[Warp],
    f: &Fragments,
    a: &[[Float; 8]],
    b: &[[Float; 8]],
    inp: &InputState,
) -> bool {
    let s = issue::snapshot(x);
    let at = old_at(inp);
    &&& issue::defined(l, p, x, op)
    &&& shape(l.target_arch, f, warps, a, b)
    &&& f.width() == width(op) && f.destinations() == destinations(op)
    &&& f.accumulates() == accumulates(op)
    &&& forall|g: int, lane: int|
        0 <= g < 4 && 0 <= lane < 32 ==> registers::represented(
            (#[trigger] warps[g].lanes@[lane]).bank@,
            inp,
            x.warps[g].threads[lane],
            x.warps[g].ideals[lane],
        )
    &&& match op {
        KernelInst::WgmmaMmaAsyncSsBf16 { .. } => {
            &&& f.sources() is None
            &&& forall|row: int, k: int|
                0 <= row < 64 && 0 <= k < 16 ==> exchange::shared_cell(
                    x.shared,
                    x.values,
                    #[trigger] a_key(l, p, s, op, row, k),
                    a[2 * row + k / 8][k % 8],
                    at,
                )
        },
        KernelInst::WgmmaMmaAsyncRsBf16 { a_r4, .. } => {
            &&& f.sources() == Some(a_r4@)
            &&& forall|g: int|
                #![trigger warps[g]]
                0 <= g < 4 ==> exists|bank: &[Vec<Option<[Float; 2]>>]| #[trigger]
                    bank@ == warps[g].pairs@ && values::represents(
                        bank,
                        x.warps[g],
                        x.packed[g],
                        at,
                    )
        },
        _ => false,
    }
    &&& forall|col: int, k: int|
        0 <= col < width(op) && 0 <= k < 16 ==> exchange::shared_cell(
            x.shared,
            x.values,
            #[trigger] b_key(l, p, s, op, col, k),
            b[2 * col + k / 8][k % 8],
            at,
        )
}

/// Extract the gathered sources before any claim about physical readiness.
pub(in crate::scalar::replay) proof fn lemma_operands(
    arch: TargetArch,
    f: &Fragments,
    warps: &[Warp],
    a: &[[Float; 8]],
    b: &[[Float; 8]],
    thread: int,
    slot: int,
    value: Float,
) -> (w: (Seq<Float>, Seq<Float>, Float))
    requires
        cell(arch, f, warps, a, b, thread, slot, value),
    ensures
        ({
            let (u, v, c) = w;
            let (row, col) = layout::d_coord(thread, slot);
            let bank = warps[thread / 32].lanes@[thread % 32].bank@;
            &&& tensor::dot_correct(arch, u, v, c, value)
            &&& if f.accumulates() {
                bank[f.destinations()[slot].id as int] == Some(c)
            } else {
                zero(c)
            }
            &&& match f.sources() {
                Some(regs) => forall|k: int|
                    0 <= k < 16 ==> register_at(warps, regs, row, k, #[trigger] u[k]),
                None => shared_line(a, row, u),
            }
            &&& shared_line(b, col, v)
        }),
{
    hide(tensor::dot_correct);
    hide(register_at);
    hide(zero);
    hide(shared_line);
    let (row, col) = layout::d_coord(thread, slot);
    let bank = warps[thread / 32].lanes@[thread % 32].bank@;
    choose|u: Seq<Float>, v: Seq<Float>, c: Float|
        {
            &&& #[trigger] tensor::dot_correct(arch, u, v, c, value)
            &&& if f.accumulates() {
                bank[f.destinations()[slot].id as int] == Some(c)
            } else {
                zero(c)
            }
            &&& match f.sources() {
                Some(regs) => forall|k: int|
                    0 <= k < 16 ==> register_at(warps, regs, row, k, #[trigger] u[k]),
                None => shared_line(a, row, u),
            }
            &&& shared_line(b, col, v)
        }
}

// Tensor products and issue products use different magnitude bookkeeping.
// Only the real projections must agree in the old accumulator's ideal sum.
proof fn lemma_sum(n: nat, f: spec_fn(int) -> Number, g: spec_fn(int) -> Number)
    requires
        forall|k: int| 0 <= k < n ==> #[trigger] f(k).x == #[trigger] g(k).x,
    ensures
        sum(n, f).x == sum(n, g).x,
    decreases n,
{
    if n > 0 {
        lemma_sum((n - 1) as nat, f, g);
        assert(f(n - 1).x == g(n - 1).x);
    }
}

pub(in crate::scalar::replay) proof fn lemma_cell(
    l: &CoreLaunch,
    p: Placement,
    x: issue::Image,
    op: KernelInst,
    warps: &[Warp],
    f: &Fragments,
    a: &[[Float; 8]],
    b: &[[Float; 8]],
    inp: &InputState,
    thread: int,
    slot: int,
    value: Float,
)
    requires
        inputs(l, p, x, op, warps, f, a, b, inp),
        cell(l.target_arch, f, warps, a, b, thread, slot, value),
    ensures
        ({
            let (row, col) = layout::d_coord(thread, slot);
            let words = dot(l, p, issue::snapshot(x), op, row, col);
            let ideal = issue::ideal(l, p, x, op, row, col);
            &&& affine::eval(value.ideal, old_at(inp)) == ideal
            &&& words.has_headroom(l.target_arch)
            &&& fragments::mma_cell_feasible(l.target_arch, words)
            &&& forall|d: u32| #[trigger]
                words.permits(l.target_arch, d) ==> models(
                    value,
                    old_at(inp),
                    d as int,
                    Some(ideal),
                )
        }),
{
    hide(Bf16Dot::has_headroom);
    hide(Bf16Dot::permits);
    hide(ready);
    hide(dot);
    hide(issue::product);
    hide(ideal_reg);
    hide(registers::represented);
    hide(values::represents);
    hide(layout::d_coord);
    hide(layout::d_slot);
    hide(layout::a_slot);
    let arch = l.target_arch;
    let at = old_at(inp);
    let s = issue::snapshot(x);
    let (row, col) = layout::d_coord(thread, slot);
    let words = dot(l, p, s, op, row, col);
    let w = x.warps[thread / 32];
    let lane = thread % 32;
    let bank = warps[thread / 32].lanes@[lane].bank@;
    let reg = f.destinations()[slot];
    let (u, v, c) = lemma_operands(arch, f, warps, a, b, thread, slot, value);
    layout::lemma_d_coord(f.width(), thread, slot);
    issue::lemma_term(l, p, x, op, row, col, 0);
    if f.accumulates() {
        assert(s.threads[thread] == w.threads[lane]);
        registers::lemma_read(bank, inp, w.threads[lane], w.ideals[lane], reg, c);
    } else {
        assert(models(c, at, 0, Some(0real)));
    }
    assert(models(c, at, words.c as int, Some(affine::eval(c.ideal, at))));
    assert forall|k: int|
        #![trigger words.a[k]]
        #![trigger words.b[k]]
        #![trigger issue::product(l, p, x, op, row, col, k)]
        0 <= k < 16 implies {
        &&& bf16_models(u[k], at, words.a[k], affine::eval(u[k].ideal, at))
        &&& bf16_models(v[k], at, words.b[k], affine::eval(v[k].ideal, at))
        &&& issue::product(l, p, x, op, row, col, k) == affine::eval(u[k].ideal, at) * affine::eval(
            v[k].ideal,
            at,
        )
    } by {
        issue::lemma_term(l, p, x, op, row, col, k);
        if let KernelInst::WgmmaMmaAsyncRsBf16 { a_r4, .. } = op {
            let (t, i, h) = layout::a_slot(row, k);
            let g = t / 32;
            assert(register_at(warps, a_r4@, row, k, u[k]));
            let pairs = choose|pairs: &[Vec<Option<[Float; 2]>>]| #[trigger]
                pairs@ == warps[g].pairs@ && values::represents(pairs, x.warps[g], x.packed[g], at);
            values::lemma_source(pairs, x.warps[g], x.packed[g], at, a_r4@, (t % 32, i, h), u[k]);
        }
    }
    assert(tensor::operands(u, v, c, at, words));
    lemma_sum(
        16,
        |k: int| exact(affine::eval(u[k].ideal, at)).times(exact(affine::eval(v[k].ideal, at))),
        |k: int| exact(issue::product(l, p, x, op, row, col, k)),
    );
    assert(tensor::ideal(u, v, c, 16, at) == issue::ideal(l, p, x, op, row, col));
}

} // verus!
