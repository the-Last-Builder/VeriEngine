//! Verified proof lemmas for `satisfaction::grouped::realization::timeline`.
pub mod timeline {
    use crate::model_proofs::satisfaction_realization::dispatch::*;
    use verikernel_model::dispatch::*;
    use verikernel_model::effects::element::ownership as cells;
    use verikernel_model::effects::*;
    use verikernel_model::geometry::*;
    use verikernel_model::global_effects::*;
    use verikernel_model::hardware::*;
    use verikernel_model::ideal::grid::*;
    use verikernel_model::ideal::*;
    use verikernel_model::interference::*;
    use verikernel_model::ir::*;
    use verikernel_model::launch::placement;
    use verikernel_model::launch::placement::Placement;
    use verikernel_model::launch::CoreLaunch;
    use verikernel_model::launch::CoreParamKind;
    use verikernel_model::launch::DimExpr;
    use verikernel_model::machine::*;
    use verikernel_model::operational::*;
    use verikernel_model::satisfaction::grid::joint;
    use verikernel_model::satisfaction::grid::joint::*;
    use verikernel_model::satisfaction::grid::*;
    use verikernel_model::satisfaction::grouped;
    use verikernel_model::satisfaction::grouped::barrier::service::*;
    use verikernel_model::satisfaction::grouped::barrier::*;
    use verikernel_model::satisfaction::grouped::publication::*;
    use verikernel_model::satisfaction::grouped::realization::dispatch::timeline::*;
    use verikernel_model::satisfaction::grouped::realization::dispatch::*;
    use verikernel_model::satisfaction::grouped::realization::*;
    use verikernel_model::satisfaction::grouped::visibility::*;
    use verikernel_model::satisfaction::grouped::work;
    use verikernel_model::satisfaction::grouped::work::choices::Request;
    use verikernel_model::satisfaction::grouped::work::Reply;
    use verikernel_model::satisfaction::grouped::*;
    use verikernel_model::satisfaction::*;
    use verikernel_model::warp;
    use verikernel_model::warp::matrix::values::MatrixValues;
    use verikernel_model::warp::matrix::*;
    use verikernel_model::warp::retirement;
    use verikernel_model::warp::retirement::proxy;
    use verikernel_model::warp::retirement::proxy::History;
    use verikernel_model::warp::retirement::proxy::Site;
    use verikernel_model::warp::rounds;
    use verikernel_model::warp::rounds::words;
    use verikernel_model::warp::rounds::words::Packed;
    use verikernel_model::warp::rounds::WarpState;
    use verikernel_model::warp::shuffle;
    use verimath_model::analysis::Cut;
    use verimath_model::opspec::expr::*;
    use verimath_model::opspec::semantics::*;
    use verimath_model::opspec::tensor::*;
    use verimath_model::opspec::value::*;
    use verimath_model::opspec::Expr;
    use verimath_model::opspec::Mode;
    use verimath_model::opspec::OpSpec;
    use verimath_model::opspec::Storage;
    use verimath_model::opspec::TolerancePolicy;
    use verimath_model::opspec::ToleranceScale;
    use verimath_model::CoreDy;
    use vstd::arithmetic::div_mod::*;
    use vstd::arithmetic::mul::*;
    use vstd::arithmetic::power2::*;
    use vstd::prelude::*;

    verus! {

pub proof fn lemma_shape(b: Cta, h: int, path: Seq<Local>, seen: Map<Issue, Access>)
    ensures
        ({
            let s = stream(b, h, path, seen);
            &&& s.ops.len() == s.rows.len() == s.sites.len() <= path.len()
        }),
    decreases path.len(),
{
    hide(row_starts);
    hide(stamp);
    if path.len() > 0 {
        lemma_shape(b, h, path.drop_last(), seen);
    }
}

/// Before a ready warp has retired, its recorded rounds are strictly older
/// than its next key. Later publications cannot rewrite previous attempts.
pub(crate) proof fn lemma_prior(
    b: Cta,
    h: int,
    path: Seq<Local>,
    ev: Map<Issue, Access>,
    g: int,
    n: nat,
    e: Option<Access>,
)
    requires
        g == h ==> path.len() <= n,
        forall|j: int| 0 <= j < path.len() ==> (#[trigger] path[j]).group.round == j,
    ensures
        stream(b, h, path, ev) == stream(b, h, path, publish(ev, (g, n), e)),
    decreases path.len(),
{
    hide(append);
    if path.len() > 0 {
        assert(path.last().group.round == path.len() - 1);
        assert forall|j: int| 0 <= j < path.drop_last().len() implies (
        #[trigger] path.drop_last()[j]).group.round == j by {
            assert(path[j] == path.drop_last()[j]);
        }
        lemma_prior(b, h, path.drop_last(), ev, g, n, e);
    }
}

pub proof fn lemma_start(b: Cta, z: Live)
    requires
        z.xs.len() == b.warps,
        forall|h: int| 0 <= h < z.xs.len() ==> (#[trigger] z.xs[h]) == start(b.init),
    ensures
        stamped(b, run::empty(z)),
        histories(b, run::empty(z)) == Seq::new(b.warps, |_: int| blank()),
{
    assert(histories(b, run::empty(z)) =~= Seq::new(b.warps, |_: int| blank()));
}

pub(crate) proof fn lemma_length(b: Cta, r: run::Trace, g: int, y: Live, h: int)
    requires
        verikernel_model::satisfaction::grouped::realization::dispatch::timeline::aligned(r),
        0 <= h < r.paths.len(),
        y.xs.len() == r.live.xs.len(),
        member(b, r.live, g, y, h),
    ensures
        ({
            let p = run::record(b, r, g, y).paths[h];
            let a = y.xs[h].group;
            &&& p.len() == a.round + if a.status is Retired {
                1int
            } else {
                0int
            }
            &&& forall|j: int| 0 <= j < p.len() ==> (#[trigger] p[j]).group.round == j
        }),
{
    hide(grouped::terminal);
    hide(warpgroup::width);
    hide(fixed);
    hide(released);
    let p = run::record(b, r, g, y).paths[h];
    let prior = r.paths[h];
    assert forall|j: int| 0 <= j < p.len() implies (#[trigger] p[j]).group.round == j by {
        if j < prior.len() {
            assert(p[j] == prior[j]);
        }
    }
}

/// Extend the canonical projected streams by the *actual* selected range,
/// with no callback, observed data value or eventual-success assumption.
pub proof fn lemma_step(
    l: &CoreLaunch,
    p: Placement,
    b: Cta,
    q: Requests,
    r: run::Trace,
    g: int,
    y: Live,
)
    requires
        coherent(r.live),
        stamped(b, r),
        apply(l, p, b, q, r.live, g) == Some(y),
        forall|h: int|
            0 <= h < r.live.xs.len() && g <= h < g + warpgroup::width(b, r.live.xs, g)
                ==> stampable(b, h, #[trigger] r.live.xs[h]),
    ensures
        stamped(b, run::record(b, r, g, y)),
        coherent(y),
        histories(b, run::record(b, r, g, y)).len() == histories(b, r).len() == r.live.xs.len(),
        forall|h: int| 0 <= h < r.live.xs.len() ==> #[trigger] projection(b, r, g, y, h),
{
    hide(apply);
    hide(append);
    hide(stampable);
    hide(grouped::terminal);
    hide(separated);
    hide(clear);
    hide(fixed);
    hide(released);
    hide(warpgroup::together);
    let z = r.live;
    let t = run::record(b, r, g, y);
    let n = warpgroup::width(b, z.xs, g);
    lemma_frame(l, p, b, q, z, g, y);
    let i = (g, z.xs[g].group.round);
    assert forall|h: int| 0 <= h < t.paths.len() implies {
        let p = #[trigger] t.paths[h];
        let a = y.xs[h].group;
        &&& p.len() == a.round + if a.status is Retired {
            1int
        } else {
            0int
        }
        &&& forall|j: int| 0 <= j < p.len() ==> (#[trigger] p[j]).group.round == j
    } by {
        assert(member(b, z, g, y, h));
        lemma_length(b, r, g, y, h);
    }
    assert forall|h: int, j: int|
        0 <= h < t.paths.len() && 0 <= j < t.paths[h].len() implies stampable(
        b,
        h,
        #[trigger] t.paths[h][j],
    ) by {
        if j < r.paths[h].len() {
            assert(t.paths[h][j] == r.paths[h][j]);
        }
    }
    assert(stamped(b, t));
    assert forall|h: int| 0 <= h < z.xs.len() implies #[trigger] projection(b, r, g, y, h) by {
        let x = z.xs[h];
        let path = r.paths[h];
        assert(member(b, z, g, y, h));
        lemma_prior(b, h, path, z.seen, g, i.1, y.seen.get(i));
        if g <= h < g + n {
            lemma_shape(b, h, path, z.seen);
            assert(!z.seen.dom().contains((h, x.group.round)));
            assert(t.paths[h].drop_last() =~= path);
            assert(t.paths[h].last() == x);
        }
    }
}

} // verus!
}

pub mod timeline_extension {
    use crate::model_proofs::satisfaction_realization::dispatch::*;
    use crate::model_proofs::satisfaction_realization::timeline::*;
    use verikernel_model::dispatch::*;
    use verikernel_model::effects::element::ownership as cells;
    use verikernel_model::effects::*;
    use verikernel_model::geometry::*;
    use verikernel_model::global_effects::*;
    use verikernel_model::hardware::*;
    use verikernel_model::ideal::grid::*;
    use verikernel_model::ideal::*;
    use verikernel_model::interference::*;
    use verikernel_model::ir::*;
    use verikernel_model::launch::placement;
    use verikernel_model::launch::placement::Placement;
    use verikernel_model::launch::CoreLaunch;
    use verikernel_model::launch::CoreParamKind;
    use verikernel_model::launch::DimExpr;
    use verikernel_model::machine::*;
    use verikernel_model::operational::*;
    use verikernel_model::satisfaction::grid::joint;
    use verikernel_model::satisfaction::grid::joint::*;
    use verikernel_model::satisfaction::grid::*;
    use verikernel_model::satisfaction::grouped;
    use verikernel_model::satisfaction::grouped::barrier::service::*;
    use verikernel_model::satisfaction::grouped::barrier::*;
    use verikernel_model::satisfaction::grouped::publication::*;
    use verikernel_model::satisfaction::grouped::realization::dispatch::timeline::extension::*;
    use verikernel_model::satisfaction::grouped::realization::dispatch::timeline::*;
    use verikernel_model::satisfaction::grouped::realization::dispatch::*;
    use verikernel_model::satisfaction::grouped::realization::*;
    use verikernel_model::satisfaction::grouped::visibility::*;
    use verikernel_model::satisfaction::grouped::work;
    use verikernel_model::satisfaction::grouped::work::choices::Request;
    use verikernel_model::satisfaction::grouped::work::Reply;
    use verikernel_model::satisfaction::grouped::*;
    use verikernel_model::satisfaction::*;
    use verikernel_model::warp;
    use verikernel_model::warp::matrix::values::MatrixValues;
    use verikernel_model::warp::matrix::*;
    use verikernel_model::warp::retirement;
    use verikernel_model::warp::retirement::proxy;
    use verikernel_model::warp::retirement::proxy::History;
    use verikernel_model::warp::retirement::proxy::Site;
    use verikernel_model::warp::retirement::proxy::*;
    use verikernel_model::warp::rounds;
    use verikernel_model::warp::rounds::words;
    use verikernel_model::warp::rounds::words::Packed;
    use verikernel_model::warp::rounds::WarpState;
    use verikernel_model::warp::shuffle;
    use verimath_model::analysis::Cut;
    use verimath_model::opspec::expr::*;
    use verimath_model::opspec::semantics::*;
    use verimath_model::opspec::tensor::*;
    use verimath_model::opspec::value::*;
    use verimath_model::opspec::Expr;
    use verimath_model::opspec::Mode;
    use verimath_model::opspec::OpSpec;
    use verimath_model::opspec::Storage;
    use verimath_model::opspec::TolerancePolicy;
    use verimath_model::opspec::ToleranceScale;
    use verimath_model::CoreDy;
    use vstd::arithmetic::div_mod::*;
    use vstd::arithmetic::mul::*;
    use vstd::arithmetic::power2::*;
    use vstd::prelude::*;

    verus! {

pub proof fn lemma_self(b: Cta, r: run::Trace)
    ensures
        extends(histories(b, r), histories(b, r)),
{
    hide(stream);
    let hs = histories(b, r);
    assert forall|h: int| 0 <= h < hs.len() implies #[trigger] prefix(hs[h], hs[h]) by {
        lemma_shape(b, h, r.paths[h], r.live.seen);
        let a = hs[h];
        let n = a.ops.len() as int;
        assert(a.ops.take(n) =~= a.ops);
        assert(a.sites.take(n) =~= a.sites);
        assert(a.rows.take(n) =~= a.rows);
    }
}

pub proof fn lemma_transitive(ps: Seq<History>, ns: Seq<History>, hs: Seq<History>)
    requires
        extends(ps, ns),
        extends(ns, hs),
    ensures
        extends(ps, hs),
{
    assert forall|h: int| 0 <= h < ps.len() implies #[trigger] prefix(ps[h], hs[h]) by {
        assert(prefix(ps[h], ns[h]));
        assert(prefix(ns[h], hs[h]));
        let i = ps[h].ops.len() as int;
        assert(hs[h].ops.take(i) =~= ps[h].ops);
        assert(hs[h].sites.take(i) =~= ps[h].sites);
        assert(hs[h].rows.take(i) =~= ps[h].rows);
    }
}

/// The count and barrier generation come from the same physical fetch.
/// Control-flow lines consume a round but do not consume a register slot.
pub(crate) proof fn lemma_member(
    l: &CoreLaunch,
    p: Placement,
    b: Cta,
    q: Requests,
    r: run::Trace,
    g: int,
    y: Live,
    h: int,
)
    requires
        apply(l, p, b, q, r.live, g) == Some(y),
        0 <= h < r.live.xs.len(),
        member(b, r.live, g, y, h),
        projection(b, r, g, y, h),
        g <= h < g + warpgroup::width(b, r.live.xs, g) ==> stampable(b, h, r.live.xs[h])
            && warp::rounds::full(r.live.xs[h].group.warp),
    ensures
        grew(b, r, g, y, h),
{
    hide(histories);
    hide(stamp);
    hide(row_starts);
    hide(released);
    hide(packet::service);
    hide(grouped::terminal);
    hide(grouped::attempt);
    hide(words::advance);
    hide(safe_issue);
    hide(response);
    hide(warp::warp_ready);
    let z = r.live;
    if g <= h < g + warpgroup::width(b, z.xs, g) {
        if packet::handles(b, g, z.xs[g]) {
            crate::model_proofs::satisfaction_realization::packet_frame::lemma_frame(
                l,
                p,
                b,
                q,
                z,
                g,
                y,
                h,
                0,
            );
            assert(fetch(b, r, h) != (FlatPtxLine::Inst { inst: KernelInst::BarSync }));
        } else {
            assert(h == g);
            let x = z.xs[h];
            if fetch(b, r, h) == (FlatPtxLine::Inst { inst: KernelInst::BarSync }) {
                assert(at_barrier(
                    b.lines,
                    verikernel_model::satisfaction::grid::joint::members(b.contexts, g),
                    x.group.warp,
                ));
            }
        }
    }
}

/// A new attempt is necessarily at the leader's real stamp. This implication
/// is over the entire successor, including readers and aliases, not only over
/// those keys for which an implementation chose to request evidence.
pub proof fn lemma_growth(
    l: &CoreLaunch,
    p: Placement,
    b: Cta,
    q: Requests,
    r: run::Trace,
    g: int,
    y: Live,
)
    requires
        coherent(r.live),
        stamped(b, r),
        apply(l, p, b, q, r.live, g) == Some(y),
        forall|h: int|
            0 <= h < r.live.xs.len() && g <= h < g + warpgroup::width(b, r.live.xs, g)
                ==> stampable(b, h, #[trigger] r.live.xs[h]) && warp::rounds::full(
                r.live.xs[h].group.warp,
            ),
    ensures
        coherent(y),
        stamped(b, run::record(b, r, g, y)),
        0 <= g && g + warpgroup::width(b, r.live.xs, g) <= r.live.xs.len() == y.xs.len(),
        histories(b, r).len() == r.live.xs.len(),
        forall|h: int| 0 <= h < r.live.xs.len() ==> #[trigger] grew(b, r, g, y, h),
        extends(histories(b, r), histories(b, run::record(b, r, g, y))),
        forall|a: u32, s: Site| #[trigger]
            attempted(histories(b, run::record(b, r, g, y)), a, s) ==> attempted(
                histories(b, r),
                a,
                s,
            ) || (s == site(b, r, g) && row_starts(event(r, g, y)).contains(a)),
{
    hide(apply);
    hide(stampable);
    hide(warpgroup::ready);
    hide(warpgroup::width);
    hide(stream);
    hide(clear);
    hide(member);
    hide(coherent);
    hide(stamped);
    let z = r.live;
    let t = run::record(b, r, g, y);
    let ps = histories(b, r);
    let ns = histories(b, t);
    lemma_frame(l, p, b, q, z, g, y);
    lemma_step(l, p, b, q, r, g, y);
    assert forall|h: int| 0 <= h < z.xs.len() implies #[trigger] grew(b, r, g, y, h) by {
        assert(projection(b, r, g, y, h));
        lemma_member(l, p, b, q, r, g, y, h);
    }
    assert forall|h: int| 0 <= h < ps.len() implies #[trigger] prefix(ps[h], ns[h]) by {
        lemma_shape(b, h, r.paths[h], z.seen);
        lemma_shape(b, h, t.paths[h], y.seen);
        assert(projection(b, r, g, y, h));
        let n = ps[h].ops.len() as int;
        assert(ns[h].ops.take(n) =~= ps[h].ops);
        assert(ns[h].sites.take(n) =~= ps[h].sites);
        assert(ns[h].rows.take(n) =~= ps[h].rows);
    }
    assert forall|a: u32, s: Site| #[trigger] attempted(ns, a, s) implies attempted(ps, a, s) || (s
        == site(b, r, g) && row_starts(event(r, g, y)).contains(a)) by {
        let h = s.warp as int;
        let n = ps[h].ops.len() as int;
        assert(projection(b, r, g, y, h));
        assert(prefix(ps[h], ns[h]));
        if s.index < n {
            assert(ps[h].sites[s.index as int] == s);
            assert(ps[h].rows[s.index as int] == ns[h].rows[s.index as int]);
        } else {
            assert(s.index == n);
            assert(ns[h].sites[n] == site(b, r, h));
            assert(h == g);
        }
    }
}

/// An arbitrary extension must preserve the identity, instruction and
/// complete attempted row set of this selection, including empty followers.
pub proof fn lemma_lookup(
    b: Cta,
    r: run::Trace,
    g: int,
    y: Live,
    h: int,
    hs: Seq<History>,
    inst: KernelInst,
)
    requires
        histories(b, r).len() == r.live.xs.len(),
        extends(histories(b, run::record(b, r, g, y)), hs),
        0 <= g <= h < g + warpgroup::width(b, r.live.xs, g) <= r.live.xs.len(),
        grew(b, r, g, y, h),
        fetch(b, r, h) == (FlatPtxLine::Inst { inst }),
    ensures
        ({
            let s = site(b, r, h);
            let e = if h == g {
                event(r, g, y)
            } else {
                None
            };
            &&& s.warp == h && s.index == histories(b, r)[h].ops.len()
            &&& at(hs[h], s) && hs[h].ops[s.index as int] == inst
            &&& forall|a: u32| #[trigger] attempted(hs, a, s) <==> row_starts(e).contains(a)
        }),
{
    hide(stream);
    hide(warp::warp_ready);
    hide(warpgroup::width);
    hide(row_starts);
    let t = run::record(b, r, g, y);
    let ns = histories(b, t);
    let s = site(b, r, h);
    let i = s.index as int;
    let pre_hist = histories(b, r)[h];
    lemma_shape(b, h, r.paths[h], r.live.seen);
    assert(i == pre_hist.ops.len() == pre_hist.sites.len() == pre_hist.rows.len());
    assert(prefix(ns[h], hs[h]));
    let e = if h == g {
        event(r, g, y)
    } else {
        None
    };
    assert(s.warp == h);
    assert(i < ns[h].ops.len() <= hs[h].ops.len());
    assert(ns[h].sites[i] == s);
    assert(hs[h].sites[i] == ns[h].sites[i]);
    assert(ns[h].ops[i] == inst);
    assert(hs[h].ops[i] == ns[h].ops[i]);
    assert(ns[h].rows[i] == row_starts(e));
    assert(hs[h].rows[i] == ns[h].rows[i]);
    assert(at(hs[h], s));
    assert forall|a: u32| #[trigger] attempted(hs, a, s) <==> row_starts(e).contains(a) by {}
}

} // verus!
}
