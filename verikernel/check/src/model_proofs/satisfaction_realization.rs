//! Verified proof lemmas for `satisfaction_realization` declarative specifications.
pub use super::satisfaction_realization_history::{history, history_transition};
pub use super::satisfaction_realization_packet::{packet, packet_frame};
pub use super::satisfaction_realization_timeline::{timeline, timeline_extension};

pub mod realization {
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
    use verikernel_model::launch::CoreLaunch;
    use verikernel_model::launch::CoreParamKind;
    use verikernel_model::launch::DimExpr;
    use verikernel_model::machine::*;
    use verikernel_model::operational::*;
    use verikernel_model::satisfaction::grid::joint;
    use verikernel_model::satisfaction::grid::joint::*;
    use verikernel_model::satisfaction::grid::*;
    use verikernel_model::satisfaction::grouped::barrier::service::*;
    use verikernel_model::satisfaction::grouped::barrier::*;
    use verikernel_model::satisfaction::grouped::publication::*;
    use verikernel_model::satisfaction::grouped::realization::*;
    use verikernel_model::satisfaction::grouped::visibility::*;
    use verikernel_model::satisfaction::grouped::work;
    use verikernel_model::satisfaction::grouped::work::choices::Request;
    use verikernel_model::satisfaction::grouped::work::Reply;
    use verikernel_model::satisfaction::grouped::*;
    use verikernel_model::satisfaction::*;
    use verikernel_model::warp::matrix::values::MatrixValues;
    use verikernel_model::warp::matrix::*;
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

pub proof fn lemma_select(
    l: &CoreLaunch,
    p: placement::Placement,
    b: Cta,
    q: Requests,
    s: Seq<int>,
    g: int,
)
    ensures
        execute(l, p, b, q, s.push(g)) == match execute(l, p, b, q, s) {
            Some(z) => dispatch::apply(l, p, b, q, z, g),
            None => None,
        },
        trace(l, p, b, q, s.push(g)) == match trace(l, p, b, q, s) {
            Some(r) => match dispatch::apply(l, p, b, q, r.live, g) {
                Some(y) => Some(dispatch::run::record(b, r, g, y)),
                None => None,
            },
            None => None,
        },
{
    hide(placement::admissible);
    hide(fixed);
    hide(initial);
    hide(dispatch::apply);
    assert(s.push(g).drop_last() =~= s);
    assert(s.push(g).last() == g);
}

} // verus!
}

pub mod dispatch {
    use crate::model_proofs::satisfaction_grouped::publication::*;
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
    use verikernel_model::satisfaction::grouped::realization::dispatch::*;
    use verikernel_model::satisfaction::grouped::realization::*;
    use verikernel_model::satisfaction::grouped::visibility::*;
    use verikernel_model::satisfaction::grouped::work;
    use verikernel_model::satisfaction::grouped::work::choices::Request;
    use verikernel_model::satisfaction::grouped::work::Reply;
    use verikernel_model::satisfaction::grouped::*;
    use verikernel_model::satisfaction::*;
    use verikernel_model::warp::matrix::values::MatrixValues;
    use verikernel_model::warp::matrix::*;
    use verikernel_model::warp::retirement;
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

/// An ordinary response cannot consume a proxy or warpgroup instruction.
pub proof fn lemma_ordinary(
    l: &CoreLaunch,
    p: Placement,
    b: Cta,
    q: Requests,
    z: Live,
    g: int,
    y: Live,
)
    requires
        service(l, p, b, q, z, g) == Some(y),
    ensures
        !packet::handles(b, g, z.xs[g]),
        apply(l, p, b, q, z, g) == Some(y),
{
    hide(packet::service);
    hide(verikernel_model::satisfaction::grouped::barrier::eligible);
    hide(safe_issue);
    hide(step);
    hide(words::advance);
    hide(at_work);
    hide(work::evaluate);
    hide(placement::admissible);
    hide(placement::matrix::step);
    hide(placement::smem_base_step);
    hide(verikernel_model::hardware::scalar::packed::step);
    hide(verikernel_model::warp::product::round);
    hide(bits);
    hide(ideals);
    let x = z.xs[g];
    if packet::handles(b, g, x) {
        reveal(at_work);
        let k = x.visits.len();
        let r = response(l, p, b, g, x, z.views[g], z.seen, q)->Some_0;
        crate::model_proofs::satisfaction_grouped::work::lemma_effect(
            l,
            p,
            b,
            g,
            x,
            bits(z.seen, k),
            MatrixValues { packed: z.views[g], shared: ideals(z.seen, k) },
            q((g, x.group.round)),
            r,
        );
    }
}

pub(crate) proof fn lemma_update(
    l: &CoreLaunch,
    p: Placement,
    b: Cta,
    q: Requests,
    z: Live,
    g: int,
    y: Live,
)
    requires
        coherent(z),
        apply(l, p, b, q, z, g) == Some(y),
    ensures
        warpgroup::ready(b, z.xs, g),
        0 <= g && g + warpgroup::width(b, z.xs, g) <= z.xs.len(),
        y.xs.len() == z.xs.len() && y.views.len() == z.views.len(),
        forall|h: int| 0 <= h < z.xs.len() ==> #[trigger] member(b, z, g, y, h),
{
    hide(packet::service);
    hide(packet::bound);
    hide(packet::fetched);
    hide(response);
    hide(safe_issue);
    hide(words::advance);
    hide(at_work);
    hide(at_barrier);
    hide(grouped::terminal);
    hide(grouped::advances);
    hide(separated);
    hide(fixed);
    hide(released);
    hide(warpgroup::collective);
    if packet::handles(b, g, z.xs[g]) {
        crate::model_proofs::satisfaction_realization::packet_frame::lemma_selection(
            l,
            p,
            b,
            q,
            z,
            g,
            y,
        );
        crate::model_proofs::satisfaction_realization::packet_frame::lemma_frame(
            l,
            p,
            b,
            q,
            z,
            g,
            y,
            g,
            0,
        );
        assert forall|h: int| 0 <= h < z.xs.len() implies #[trigger] member(b, z, g, y, h) by {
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
            if g <= h < g + warpgroup::width(b, z.xs, g) {
                assert(verikernel_model::satisfaction::grouped::barrier::eligible(b, z.xs, h));
            }
        }
    } else {
        assert(warpgroup::width(b, z.xs, g) == 1);
        assert forall|h: int| 0 <= h < z.xs.len() implies #[trigger] member(b, z, g, y, h) by {
            if h == g && at_barrier(
                b.lines,
                verikernel_model::satisfaction::grid::joint::members(b.contexts, g),
                z.xs[g].group.warp,
            ) {
                let v = z.xs[g].visits;
                assert forall|j: int| 0 <= j < v.len() implies #[trigger] y.xs[g].visits[j]
                    == v[j] by {}
            }
        }
    }
}

pub(crate) proof fn lemma_event(
    l: &CoreLaunch,
    p: Placement,
    b: Cta,
    q: Requests,
    z: Live,
    g: int,
    y: Live,
)
    requires
        apply(l, p, b, q, z, g) == Some(y),
        !z.seen.dom().contains((g, z.xs[g].group.round)),
    ensures
        ({
            let i = (g, z.xs[g].group.round);
            let k = z.xs[g].visits.len();
            &&& y.seen == publish(z.seen, i, y.seen.get(i))
            &&& y.seen.get(i) matches Some(e) ==> e.generation == k && clear(
                z.seen,
                k,
                e.reads,
                e.writes.dom(),
            )
        }),
{
    hide(packet::service);
    hide(packet::handles);
    hide(verikernel_model::satisfaction::grouped::barrier::eligible);
    hide(step);
    hide(words::advance);
    hide(at_work);
    hide(work::evaluate);
    hide(work::choices::allowed);
    hide(placement::matrix::step);
    hide(placement::admissible);
    hide(footprint_at);
    hide(clear);
    hide(bits);
    hide(ideals);
    hide(separated);
    let x = z.xs[g];
    let k = x.visits.len();
    if packet::handles(b, g, x) {
        crate::model_proofs::satisfaction_realization::packet_frame::lemma_event(
            l,
            p,
            b,
            q,
            z,
            g,
            y,
        );
        let op = packet::fetched(b, x);
        if retirement::issue(op) {
            let e = packet::access(l, p, z, g, op);
            assert(e.writes.dom() =~= Set::<int>::empty());
        }
    } else if at_work(b, g, x) {
        let r = response(l, p, b, g, x, z.views[g], z.seen, q)->Some_0;
        crate::model_proofs::satisfaction_grouped::work::lemma_effect(
            l,
            p,
            b,
            g,
            x,
            bits(z.seen, k),
            MatrixValues { packed: z.views[g], shared: ideals(z.seen, k) },
            q((g, x.group.round)),
            r,
        );
        assert(y.seen.get((g, x.group.round)) == r.event);
    }
}

pub proof fn lemma_frame(
    l: &CoreLaunch,
    p: Placement,
    b: Cta,
    q: Requests,
    z: Live,
    g: int,
    y: Live,
)
    requires
        coherent(z),
        apply(l, p, b, q, z, g) == Some(y),
    ensures
        warpgroup::ready(b, z.xs, g),
        coherent(y),
        0 <= g && g + warpgroup::width(b, z.xs, g) <= z.xs.len(),
        warpgroup::width(b, z.xs, g) == 1 || warpgroup::width(b, z.xs, g) == 4,
        y.xs.len() == z.xs.len() && y.views.len() == z.views.len(),
        forall|h: int| 0 <= h < z.xs.len() ==> #[trigger] member(b, z, g, y, h),
        ({
            let i = (g, z.xs[g].group.round);
            let k = z.xs[g].visits.len();
            &&& !z.seen.dom().contains(i)
            &&& y.seen == publish(z.seen, i, y.seen.get(i))
            &&& y.seen.get(i) matches Some(e) ==> e.generation == k && clear(
                z.seen,
                k,
                e.reads,
                e.writes.dom(),
            )
            &&& bits(z.seen, k) == bits(y.seen, k) && ideals(z.seen, k) == ideals(y.seen, k)
        }),
{
    hide(apply);
    hide(warpgroup::ready);
    hide(warpgroup::together);
    hide(grouped::terminal);
    hide(verikernel_model::satisfaction::grouped::barrier::eligible);
    hide(separated);
    hide(clear);
    hide(bits);
    hide(ideals);
    lemma_update(l, p, b, q, z, g, y);
    let i = (g, z.xs[g].group.round);
    let k = z.xs[g].visits.len();
    assert(!z.seen.dom().contains(i));
    lemma_event(l, p, b, q, z, g, y);
    if let Some(e) = y.seen.get(i) {
        lemma_add(z.seen, i, e);
        lemma_images(z.seen, y.seen, k);
    }
    assert forall|j: Issue| #[trigger] y.seen.dom().contains(j) implies 0 <= j.0 < y.xs.len() && j.1
        < y.xs[j.0].group.round by {
        if j != i {
            assert(z.seen.dom().contains(j));
        }
        assert(member(b, z, g, y, j.0));
    }
}

} // verus!
}

pub mod outcome {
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
    use verikernel_model::satisfaction::grouped::realization::dispatch as physical;
    use verikernel_model::satisfaction::grouped::realization::history;
    use verikernel_model::satisfaction::grouped::realization::outcome::*;
    use verikernel_model::satisfaction::grouped::realization::*;
    use verikernel_model::satisfaction::grouped::visibility::*;
    use verikernel_model::satisfaction::grouped::work;
    use verikernel_model::satisfaction::grouped::work::choices::Request;
    use verikernel_model::satisfaction::grouped::work::Reply;
    use verikernel_model::satisfaction::grouped::*;
    use verikernel_model::satisfaction::*;
    use verikernel_model::warp::matrix::values::MatrixValues;
    use verikernel_model::warp::matrix::*;
    use verikernel_model::warp::rounds;
    use verikernel_model::warp::rounds::memory;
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

pub proof fn lemma_project(
    b: Cta,
    g: int,
    ws: Seq<WarpState>,
    x: grouped::Group,
    lane: int,
    a: int,
) -> (last: Option<int>)
    requires
        memory::history(
            b.lines,
            verikernel_model::satisfaction::grid::joint::members(b.contexts, g),
            b.init,
            ws,
        ),
        ws.len() == x.round + 1,
        ws.last() == x.warp,
        spec_state_well_formed(b.init),
        0 <= lane < 32,
    ensures
        lane_memory(b, x, lane, a, last),
        last matches Some(i) ==> memory::history_store_source(
            b.lines,
            verikernel_model::satisfaction::grid::joint::members(b.contexts, g),
            ws,
            lane,
            i,
            x.warp.traces[lane][i],
            x.warp.ideals[lane].words.get(a),
        ),
{
    hide(memory::history);
    hide(memory::history_store_source);
    hide(trace_byte_effect);
    crate::model_proofs::warp_rounds::memory::lemma_history_lane_memory(
        b.lines,
        verikernel_model::satisfaction::grid::joint::members(b.contexts, g),
        b.init,
        ws,
        x.round,
        lane,
        a,
    )
}

/// Match committed snapshots to the recorded service prestates, including
/// nonleader rounds. A terminal service adds a record but not a round.
pub(crate) proof fn lemma_recorded(
    l: &CoreLaunch,
    p: placement::Placement,
    b: Cta,
    q: Requests,
    s: Seq<int>,
    t: physical::run::Trace,
    g: int,
) -> (ws: Seq<WarpState>)
    requires
        physical::run::steps(l, p, b, q, physical::run::empty(initial(b)), s) == Some(t),
        0 <= g < b.warps,
    ensures
        t.live.xs.len() == t.paths.len() == b.warps,
        memory::history(
            b.lines,
            verikernel_model::satisfaction::grid::joint::members(b.contexts, g),
            b.init,
            ws,
        ),
        ({
            let x = t.live.xs[g].group;
            &&& !(x.status is Fault)
            &&& ws.len() == x.round + 1 && ws.last() == x.warp
            &&& t.paths[g].len() == x.round + if x.status is Retired {
                1int
            } else {
                0int
            }
            &&& forall|k: int|
                0 <= k < x.round ==> {
                    let pre = (#[trigger] t.paths[g][k]).group;
                    pre.round == k && pre.warp == ws[k]
                }
        }),
    decreases s.len(),
{
    hide(memory::history);
    hide(packet::handles);
    hide(packet::service);
    hide(service);
    hide(grouped::terminal);
    hide(rounds::ordinary);
    hide(memory::transparent);
    hide(warpgroup::width);
    if s.len() == 0 {
        let ws = seq![rounds::start(b.init)];
        reveal(memory::history);
        ws
    } else {
        let r = physical::run::steps(
            l,
            p,
            b,
            q,
            physical::run::empty(initial(b)),
            s.drop_last(),
        )->Some_0;
        let prior = lemma_recorded(l, p, b, q, s.drop_last(), r, g);
        let y = t.live;
        let h = s.last();
        crate::model_proofs::satisfaction_realization::history_transition::lemma_step(
            l,
            p,
            b,
            q,
            r.live,
            h,
            y,
            g,
        );
        let ws = crate::model_proofs::satisfaction_realization::history_transition::lemma_extend(
            l,
            p,
            b,
            q,
            r.live,
            h,
            y,
            g,
            prior,
        );
        assert forall|k: int| 0 <= k < y.xs[g].group.round implies {
            let pre = (#[trigger] t.paths[g][k]).group;
            pre.round == k && pre.warp == ws[k]
        } by {
            if k < r.live.xs[g].group.round {
                assert(t.paths[g][k] == r.paths[g][k]);
                assert(ws[k] == prior[k]);
            } else {
                assert(k == r.live.xs[g].group.round);
                assert(t.paths[g][k] == r.live.xs[g]);
                assert(ws[k] == prior.last());
            }
        }
        ws
    }
}

/// The final lane's global bytes and ordered accesses, before any grid merge.
/// `last` identifies the last store starting at `a`, if there was one.
pub proof fn lemma_lane_memory(
    l: &CoreLaunch,
    p: placement::Placement,
    b: Cta,
    q: Requests,
    done: Seq<int>,
    end: Live,
    g: int,
    lane: int,
    a: int,
) -> (last: Option<int>)
    requires
        execute(l, p, b, q, done) == Some(end),
        grouped::finished(groups(end.xs)),
        spec_state_well_formed(b.init),
        0 <= g < b.warps,
        0 <= lane < 32,
    ensures
        end.xs.len() == b.warps,
        lane_memory(b, end.xs[g].group, lane, a, last),
        last matches Some(i) ==> logged_source(
            b,
            trace(l, p, b, q, done)->Some_0,
            g,
            lane,
            i,
            end.xs[g].group.warp.traces[lane][i],
            end.xs[g].group.warp.ideals[lane].words.get(a),
        ),
{
    hide(physical::run::steps);
    hide(memory::history);
    hide(memory::store_source_at);
    hide(rounds::ordinary);
    hide(placement::admissible);
    hide(fixed);
    let t = trace(l, p, b, q, done)->Some_0;
    let ws = lemma_recorded(l, p, b, q, done, t, g);
    let x = end.xs[g].group;
    let last = lemma_project(b, g, ws, x, lane, a);
    if let Some(i) = last {
        let k = x.warp.traces[lane][i].step_index as int;
        assert(k < x.round);
        assert(t.paths[g][k].group.warp == ws[k]);
    }
    last
}

} // verus!
}
