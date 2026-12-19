//! Verified proof lemmas for `satisfaction::grouped::realization::history`.
pub mod history {
    use crate::model_proofs::satisfaction_grouped::barrier::*;
    use verikernel_model::dispatch::*;
    use verikernel_model::effects::element::ownership as cells;
    use verikernel_model::effects::*;
    use verikernel_model::footprint::*;
    use verikernel_model::geometry::*;
    use verikernel_model::global_effects::*;
    use verikernel_model::hardware::*;
    use verikernel_model::ideal::grid::*;
    use verikernel_model::ideal::*;
    use verikernel_model::interference::*;
    use verikernel_model::ir::FlatPtxLine;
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
    use verikernel_model::satisfaction::grouped::realization::history::*;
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

pub(crate) proof fn lemma_shuffle(lines: Seq<FlatPtxLine>, pre: WarpState, post: WarpState)
    requires
        rounds::collective(lines, pre, post),
    ensures
        memory::transparent(pre, post),
{
    hide(shuffle::shuffle_step);
    hide(shuffle::ideal_shuffle_step);
    assert forall|lane: int| 0 <= lane < 32 implies {
        let t = #[trigger] post.threads[lane];
        &&& spec_state_well_formed(t)
        &&& t.mem == pre.threads[lane].mem
        &&& post.ideals[lane].words == pre.ideals[lane].words
    } by {
        crate::model_proofs::warp::shuffle::lemma_shuffle_lane(
            lines,
            pre.threads,
            post.threads,
            lane,
        );
        crate::model_proofs::warp::shuffle::lemma_ideal_shuffle_lane(
            lines,
            pre.threads,
            post.threads,
            pre.ideals,
            post.ideals,
            lane,
        );
    }
}

pub(crate) proof fn lemma_work_frame(
    l: &CoreLaunch,
    p: placement::Placement,
    b: Cta,
    g: int,
    x: Local,
    packed: Seq<Packed>,
    events: Map<Issue, Access>,
    q: Requests,
    y: Reply,
)
    requires
        at_work(b, g, x),
        response(l, p, b, g, x, packed, events, q) == Some(y),
    ensures
        memory::transparent(x.group.warp, y.warp),
{
    hide(work::evaluate);
    hide(bits);
    hide(ideals);
    let k = x.visits.len();
    crate::model_proofs::satisfaction_grouped::work_frame::lemma_frame(
        l,
        p,
        b,
        g,
        x,
        bits(events, k),
        MatrixValues { packed, shared: ideals(events, k) },
        q((g, x.group.round)),
        y,
    );
}

/// Dispatch outside work uses the same barrier, scalar, shuffle and Ret
/// rules on a live state as on a local path.
pub(crate) proof fn lemma_nonwork(b: Cta, g: int, x: Local)
    requires
        x.group.status is Ready,
        !at_work(b, g, x),
        !(step(b, g, x).group.status is Fault),
    ensures
        ({
            let c = verikernel_model::satisfaction::grid::joint::members(b.contexts, g);
            let pre = x.group;
            let post = step(b, g, x).group;
            if post.status is Retired {
                &&& grouped::terminal(b.lines, c, pre.warp)
                &&& post.round == pre.round && post.warp == pre.warp
            } else {
                &&& post.status is Ready && post.round == pre.round + 1
                &&& rounds::ordinary(b.lines, c, pre.round, pre.warp, post.warp)
                    || memory::transparent(pre.warp, post.warp)
            }
        }),
{
    hide(grouped::terminal);
    hide(at_work);
    hide(at_barrier);
    hide(rounds::ordinary);
    hide(rounds::collective);
    let c = verikernel_model::satisfaction::grid::joint::members(b.contexts, g);
    let pre = x.group.warp;
    let post = step(b, g, x).group;
    if at_barrier(b.lines, c, pre) {
        lemma_arrival(b, g, x);
        reveal(at_barrier);
    } else if !(post.status is Retired) {
        assert(grouped::advances(b.lines, c, x.group, post.warp));
        if rounds::collective(b.lines, pre, post.warp) {
            lemma_shuffle(b.lines, pre, post.warp);
        }
    }
}

} // verus!
}

pub mod history_transition {
    use crate::model_proofs::satisfaction_realization::history::*;
    use verikernel_model::dispatch::*;
    use verikernel_model::effects::element::ownership as cells;
    use verikernel_model::effects::*;
    use verikernel_model::footprint::*;
    use verikernel_model::geometry::*;
    use verikernel_model::global_effects::*;
    use verikernel_model::hardware::*;
    use verikernel_model::ideal::grid::*;
    use verikernel_model::ideal::*;
    use verikernel_model::interference::*;
    use verikernel_model::ir::FlatPtxLine;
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
    use verikernel_model::satisfaction::grouped::realization::dispatch::run;
    use verikernel_model::satisfaction::grouped::realization::history::*;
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

/// A joint issue, control or proxy fence changes no lane's global image.
pub(crate) proof fn lemma_packet_frame(
    l: &CoreLaunch,
    p: placement::Placement,
    b: Cta,
    q: Requests,
    z: Live,
    g: int,
    y: Live,
    h: int,
)
    requires
        packet::service(l, p, b, q, z, g) == Some(y),
        g <= h < g + warpgroup::width(b, z.xs, g),
    ensures
        memory::transparent(z.xs[h].group.warp, y.xs[h].group.warp),
{
    hide(packet::service);
    hide(packet::bound);
    hide(warpgroup::ready);
    hide(warpgroup::width);
    hide(fixed);
    hide(verikernel_model::warp::warp_ready);
    crate::model_proofs::satisfaction_realization::packet_frame::lemma_selection(
        l,
        p,
        b,
        q,
        z,
        g,
        y,
    );
    assert(at_work(b, h, z.xs[h]));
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
    let pre = z.xs[h].group.warp;
    let post = y.xs[h].group.warp;
    assert forall|lane: int| 0 <= lane < 32 implies {
        let t = #[trigger] post.threads[lane];
        &&& spec_state_well_formed(t)
        &&& t.mem == pre.threads[lane].mem
        &&& post.ideals[lane].words == pre.ideals[lane].words
    } by {
        crate::model_proofs::satisfaction_realization::packet_frame::lemma_frame(
            l,
            p,
            b,
            q,
            z,
            g,
            y,
            h,
            lane,
        );
    }
}

/// Every selected member commits one round except a retiring leader. A
/// nonmember cannot change state, even when the leader services four warps.
pub proof fn lemma_step(
    l: &CoreLaunch,
    p: placement::Placement,
    b: Cta,
    q: Requests,
    z: Live,
    g: int,
    y: Live,
    h: int,
)
    requires
        if packet::handles(b, g, z.xs[g]) {
            packet::service(l, p, b, q, z, g) == Some(y)
        } else {
            verikernel_model::satisfaction::grouped::realization::service(l, p, b, q, z, g) == Some(
                y,
            )
        },
        0 <= h < z.xs.len(),
        !(z.xs[h].group.status is Fault),
    ensures
        warpgroup::ready(b, z.xs, g),
        y.xs.len() == z.xs.len() == b.warps,
        y.views.len() == z.views.len() == z.xs.len(),
        !grouped::finished(groups(z.xs)),
        grouped::finished(groups(y.xs)) ==> grouped::terminal(
            b.lines,
            verikernel_model::satisfaction::grid::joint::members(b.contexts, g),
            z.xs[g].group.warp,
        ),
        ({
            let pre = z.xs[h].group;
            let post = y.xs[h].group;
            let c = verikernel_model::satisfaction::grid::joint::members(b.contexts, h);
            &&& !(post.status is Fault)
            &&& if g <= h < g + warpgroup::width(b, z.xs, g) {
                &&& pre.status is Ready
                &&& if post.status is Retired {
                    &&& h == g && grouped::terminal(b.lines, c, pre.warp)
                    &&& post.round == pre.round && post.warp == pre.warp
                } else {
                    &&& post.status is Ready && post.round == pre.round + 1
                    &&& rounds::ordinary(b.lines, c, pre.round, pre.warp, post.warp)
                        || memory::transparent(pre.warp, post.warp)
                }
            } else {
                post == pre && post.warp == pre.warp
            }
        }),
{
    hide(packet::service);
    hide(warpgroup::together);
    hide(fixed);
    hide(released);
    hide(safe_issue);
    hide(at_work);
    hide(response);
    hide(step);
    hide(words::advance);
    hide(grouped::terminal);
    hide(rounds::ordinary);
    hide(memory::transparent);
    let x = z.xs[g];
    if packet::handles(b, g, x) {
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
            lemma_packet_frame(l, p, b, q, z, g, y, h);
        }
    } else if at_work(b, g, x) {
        let reply = response(l, p, b, g, x, z.views[g], z.seen, q)->Some_0;
        lemma_work_frame(l, p, b, g, x, z.views[g], z.seen, q, reply);
    } else {
        lemma_nonwork(b, g, x);
    }
    assert(groups(z.xs)[g].status is Ready);
    assert(groups(y.xs)[g] == y.xs[g].group);
}

/// A snapshot is appended for a committed round, never for a terminal
/// fetch or another warp's service. Earlier event indices remain valid.
pub proof fn lemma_extend(
    l: &CoreLaunch,
    p: placement::Placement,
    b: Cta,
    q: Requests,
    z: Live,
    g: int,
    y: Live,
    h: int,
    ws: Seq<WarpState>,
) -> (next: Seq<WarpState>)
    requires
        if packet::handles(b, g, z.xs[g]) {
            packet::service(l, p, b, q, z, g) == Some(y)
        } else {
            verikernel_model::satisfaction::grouped::realization::service(l, p, b, q, z, g) == Some(
                y,
            )
        },
        0 <= h < z.xs.len(),
        !(z.xs[h].group.status is Fault),
        memory::history(
            b.lines,
            verikernel_model::satisfaction::grid::joint::members(b.contexts, h),
            b.init,
            ws,
        ),
        ws.len() == z.xs[h].group.round + 1,
        ws.last() == z.xs[h].group.warp,
    ensures
        y.xs.len() == z.xs.len(),
        !(y.xs[h].group.status is Fault),
        memory::history(
            b.lines,
            verikernel_model::satisfaction::grid::joint::members(b.contexts, h),
            b.init,
            next,
        ),
        next.len() == y.xs[h].group.round + 1,
        next.last() == y.xs[h].group.warp,
        y.xs[h].group.status is Retired ==> next == ws,
        next == if y.xs[h].group.round == z.xs[h].group.round {
            ws
        } else {
            ws.push(y.xs[h].group.warp)
        },
{
    hide(packet::handles);
    hide(packet::service);
    hide(verikernel_model::satisfaction::grouped::realization::service);
    hide(warpgroup::ready);
    hide(warpgroup::width);
    hide(grouped::finished);
    hide(grouped::terminal);
    hide(rounds::ordinary);
    hide(memory::transparent);
    lemma_step(l, p, b, q, z, g, y, h);
    let pre = z.xs[h].group;
    let post = y.xs[h].group;
    if post.round == pre.round {
        ws
    } else {
        let next = ws.push(post.warp);
        let c = verikernel_model::satisfaction::grid::joint::members(b.contexts, h);
        assert forall|i: int| 0 <= i && i + 1 < next.len() implies {
            let u = #[trigger] next[i];
            let v = next[i + 1];
            rounds::ordinary(b.lines, c, i as nat, u, v) || memory::transparent(u, v)
        } by {
            if i + 1 < ws.len() {
                assert(next[i] == ws[i]);
            } else {
                assert(i == pre.round && next[i] == pre.warp && next[i + 1] == post.warp);
            }
        }
        next
    }
}

} // verus!
}
