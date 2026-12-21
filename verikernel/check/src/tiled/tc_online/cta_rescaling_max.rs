//! Butterfly maxima over a lane, a pair of lanes, and a four-lane row.
use super::cta_ctx::*;
use super::cta_rescaling_lane::*;
use super::shfl_aux::*;
use verikernel_model::hardware::scalar::*;
use verikernel_model::launch::*;
use verimath_check::model_proofs::analysis::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

pub proof fn lemma_max_singleton(ctx: TcCtaCtx, x: RescalingLane, k: (int, int))
    requires
        score_at(ctx, x, k).bounded(),
    ensures
        maximum_over(ctx, x, ISet::empty().insert(k), score_at(ctx, x, k)),
{
    assert(ISet::empty().insert(k).contains(k));
}

pub proof fn lemma_max_greater(
    ctx: TcCtaCtx,
    x: RescalingLane,
    s: ISet<(int, int)>,
    m: Maximum,
    b: Maximum,
)
    requires
        maximum_over(ctx, x, s, m),
        b.covers(m),
    ensures
        forall|k: (int, int)| #[trigger] s.contains(k) ==> b.covers(score_at(ctx, x, k)),
{
    assert forall|k: (int, int)| #[trigger] s.contains(k) implies b.covers(score_at(ctx, x, k)) by {
        assert(m.covers(score_at(ctx, x, k)));
    }
}

pub proof fn lemma_max_join(
    ctx: TcCtaCtx,
    x: RescalingLane,
    arch: TargetArch,
    left: (ISet<(int, int)>, Maximum),
    right: (ISet<(int, int)>, Maximum),
) -> (out: Maximum)
    requires
        maximum_over(ctx, x, left.0, left.1),
        maximum_over(ctx, x, right.0, right.1),
    ensures
        max_f32(arch, left.1.word, right.1.word) == ScalarResult::Finite(set![out.word]),
        out.ideal == cut_max(left.1.ideal, right.1.ideal),
        maximum_over(ctx, x, left.0.union(right.0), out),
{
    let (s, a) = left;
    let (z, b) = right;
    let f = Storage::F32;
    let w = lemma_max_f32_comm(arch, a.word, b.word);
    lemma_cut_max_props(a.ideal, b.ideal);
    let out = Maximum { word: w, ideal: cut_max(a.ideal, b.ideal) };
    lemma_max_greater(ctx, x, s, a, out);
    lemma_max_greater(ctx, x, z, b, out);
    let k = choose|k: (int, int)| #[trigger]
        s.contains(k) && f.decode(score_at(ctx, x, k).word) == f.decode(a.word);
    let l = choose|k: (int, int)| #[trigger]
        z.contains(k) && f.decode(score_at(ctx, x, k).word) == f.decode(b.word);
    let r = choose|k: (int, int)| #[trigger] s.contains(k) && score_at(ctx, x, k).ideal == a.ideal;
    let v = choose|k: (int, int)| #[trigger] z.contains(k) && score_at(ctx, x, k).ideal == b.ideal;
    assert(s.union(z).contains(k) && s.union(z).contains(l));
    assert(s.union(z).contains(r) && s.union(z).contains(v));
    out
}

pub proof fn lemma_local_max_next(
    ctx: TcCtaCtx,
    x: RescalingLane,
    arch: TargetArch,
    t: int,
    n: int,
    m: Maximum,
) -> (out: Maximum)
    requires
        2 <= n < ctx.geo().s_reg_count(),
        ({
            let i = if n == 2 {
                1int
            } else {
                n
            };
            &&& score_at(ctx, x, (t, i)).bounded()
            &&& tc_lane_max_ok(ctx, x, t, tc_s_row_bit(i), n, m.word, m.ideal)
        }),
    ensures
        ({
            let i = if n == 2 {
                1int
            } else {
                n
            };
            let v = score_at(ctx, x, (t, i));
            &&& max_f32(arch, m.word, v.word) == ScalarResult::Finite(set![out.word])
            &&& out.ideal == cut_max(m.ideal, v.ideal)
            &&& tc_lane_max_ok(ctx, x, t, tc_s_row_bit(i), n + 1, out.word, out.ideal)
            &&& max_domain(t, 1, 1 - tc_s_row_bit(i), n) == max_domain(
                t,
                1,
                1 - tc_s_row_bit(i),
                n + 1,
            )
        }),
{
    let i = if n == 2 {
        1int
    } else {
        n
    };
    let r = tc_s_row_bit(i);
    let s = max_domain(t, 1, r, n);
    lemma_max_singleton(ctx, x, (t, i));
    assert(s.union(ISet::empty().insert((t, i))) =~= max_domain(t, 1, r, n + 1));
    assert(max_domain(t, 1, 1 - r, n) =~= max_domain(t, 1, 1 - r, n + 1));
    lemma_max_join(ctx, x, arch, (s, m), (ISet::empty().insert((t, i)), score_at(ctx, x, (t, i))))
}

pub proof fn lemma_butterfly_max(
    ctx: TcCtaCtx,
    x: RescalingLane,
    arch: TargetArch,
    t: int,
    params: (int, int),
    inputs: (Maximum, Maximum),
) -> (out: Maximum)
    requires
        ({
            let (rb, w) = params;
            let (a, b) = inputs;
            let n = ctx.geo().s_reg_count() as int;
            let peer = if w == 1 {
                t - t % 2 + (1 - t % 2)
            } else {
                4 * (t / 4) + (t % 4 + 2) % 4
            };
            &&& w == 1 || w == 2
            &&& maximum_over(
                ctx,
                x,
                max_domain(
                    if w == 1 {
                        t
                    } else {
                        2 * (t / 2)
                    },
                    w,
                    rb,
                    n,
                ),
                a,
            )
            &&& maximum_over(
                ctx,
                x,
                max_domain(
                    if w == 1 {
                        peer
                    } else {
                        2 * (peer / 2)
                    },
                    w,
                    rb,
                    n,
                ),
                b,
            )
        }),
    ensures
        ({
            let (rb, w) = params;
            let (a, b) = inputs;
            let n = ctx.geo().s_reg_count() as int;
            &&& max_f32(arch, a.word, b.word) == ScalarResult::Finite(set![out.word])
            &&& out.ideal == cut_max(a.ideal, b.ideal)
            &&& maximum_over(
                ctx,
                x,
                max_domain(
                    if w == 1 {
                        2 * (t / 2)
                    } else {
                        4 * (t / 4)
                    },
                    2 * w,
                    rb,
                    n,
                ),
                out,
            )
        }),
{
    hide(maximum_over);
    let (rb, w) = params;
    let (a, b) = inputs;
    let n = ctx.geo().s_reg_count() as int;
    let peer = if w == 1 {
        t - t % 2 + (1 - t % 2)
    } else {
        4 * (t / 4) + (t % 4 + 2) % 4
    };
    let s = max_domain(
        if w == 1 {
            t
        } else {
            2 * (t / 2)
        },
        w,
        rb,
        n,
    );
    let z = max_domain(
        if w == 1 {
            peer
        } else {
            2 * (peer / 2)
        },
        w,
        rb,
        n,
    );
    if w == 1 {
        assert(s.union(z) =~= max_domain(2 * (t / 2), 2, rb, n));
    } else {
        assert(s.union(z) =~= max_domain(4 * (t / 4), 4, rb, n));
    }
    lemma_max_join(ctx, x, arch, (s, a), (z, b))
}

pub proof fn lemma_max_agreement(
    ctx: TcCtaCtx,
    x: RescalingLane,
    s: ISet<(int, int)>,
    a: Maximum,
    b: Maximum,
)
    requires
        maximum_over(ctx, x, s, a),
        maximum_over(ctx, x, s, b),
    ensures
        a.ideal == b.ideal,
        Storage::F32.decode(a.word) == Storage::F32.decode(b.word),
{
    lemma_order(a.ideal, b.ideal);
    let f = Storage::F32;
    let k = choose|k: (int, int)| #[trigger]
        s.contains(k) && f.decode(score_at(ctx, x, k).word) == f.decode(a.word);
    let l = choose|k: (int, int)| #[trigger]
        s.contains(k) && f.decode(score_at(ctx, x, k).word) == f.decode(b.word);
    let r = choose|k: (int, int)| #[trigger] s.contains(k) && score_at(ctx, x, k).ideal == a.ideal;
    let v = choose|k: (int, int)| #[trigger] s.contains(k) && score_at(ctx, x, k).ideal == b.ideal;
    assert(b.covers(score_at(ctx, x, k)) && a.covers(score_at(ctx, x, l)));
    assert(b.covers(score_at(ctx, x, r)) && a.covers(score_at(ctx, x, v)));
}

} // verus!
