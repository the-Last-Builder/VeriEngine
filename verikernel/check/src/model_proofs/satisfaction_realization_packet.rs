//! Verified proof lemmas for `satisfaction::grouped::realization::packet`.
pub mod packet {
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
    use verikernel_model::satisfaction::grouped::barrier::*;
    use verikernel_model::satisfaction::grouped::publication::*;
    use verikernel_model::satisfaction::grouped::realization::packet::*;
    use verikernel_model::satisfaction::grouped::realization::Live;
    use verikernel_model::satisfaction::grouped::realization::Requests;
    use verikernel_model::satisfaction::grouped::work::choices;
    use verikernel_model::satisfaction::grouped::Group;
    use verikernel_model::satisfaction::grouped::*;
    use verikernel_model::satisfaction::*;
    use verikernel_model::warp::descriptor::issue;
    use verikernel_model::warp::descriptor::operands;
    use verikernel_model::warp::matrix::*;
    use verikernel_model::warp::retirement;
    use verikernel_model::warp::rounds;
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

pub proof fn lemma_control(l: &CoreLaunch, p: Placement, b: Cta, q: Requests, z: Live, g: int)
    requires
        warpgroup::ready(b, z.xs, g),
        handles(b, g, z.xs[g]),
        bound(l, p, b, z, g),
        !retirement::issue(fetched(b, z.xs[g])),
        retirement::valid_wait(fetched(b, z.xs[g])),
    ensures
        service(l, p, b, q, z, g) == Some(control(b, z, g)),
{
    hide(warpgroup::ready);
    hide(bound);
    hide(handles);
    hide(control);
    hide(issue::response);
}

/// Any successful descriptor response, including a replacement for a
/// malformed preference, determines the entire successor.
pub proof fn lemma_issue(
    l: &CoreLaunch,
    p: Placement,
    b: Cta,
    q: Requests,
    z: Live,
    g: int,
    y: issue::Image,
)
    requires
        warpgroup::ready(b, z.xs, g),
        handles(b, g, z.xs[g]),
        bound(l, p, b, z, g),
        retirement::issue(fetched(b, z.xs[g])),
        !z.seen.dom().contains((g, z.xs[g].group.round)),
        clear(
            z.seen,
            z.xs[g].visits.len(),
            access(l, p, z, g, fetched(b, z.xs[g])).reads,
            Set::empty(),
        ),
        ({
            let op = fetched(b, z.xs[g]);
            issue::response(l, p, image(z, g), op, banks::request(z, g, op, q)) == Some(y)
        }),
    ensures
        service(l, p, b, q, z, g) == Some(
            advance(z, g, y.warps, Some(access(l, p, z, g, fetched(b, z.xs[g])))),
        ),
{
    hide(warpgroup::ready);
    hide(bound);
    hide(handles);
    hide(image);
    hide(clear);
    hide(advance);
    hide(banks::request);
    hide(operands::addressable);
    hide(operands::footprint);
    hide(operands::writes);
    hide(issue::response);
    hide(issue::post);
    let op = fetched(b, z.xs[g]);
    crate::model_proofs::warp_descriptor::issue::lemma_response(
        l,
        p,
        image(z, g),
        op,
        banks::request(z, g, op, q),
        y,
    );
}

/// Recover a joint legal write from the actual successful selection. No
/// assumption that the member preferences matched an allowed result.
pub proof fn lemma_extract(
    l: &CoreLaunch,
    p: Placement,
    b: Cta,
    q: Requests,
    z: Live,
    g: int,
    u: Live,
) -> (v: issue::Request)
    requires
        service(l, p, b, q, z, g) == Some(u),
        retirement::issue(fetched(b, z.xs[g])),
    ensures
        warpgroup::ready(b, z.xs, g) && warpgroup::together(b, g, z.xs[g]),
        bound(l, p, b, z, g),
        !z.seen.dom().contains((g, z.xs[g].group.round)),
        ({
            let op = fetched(b, z.xs[g]);
            let x = image(z, g);
            let e = access(l, p, z, g, op);
            let w = banks::request(z, g, op, q);
            let y = issue::post(l, p, x, op, v);
            &&& clear(z.seen, e.generation, e.reads, Set::empty())
            &&& issue::defined(l, p, x, op) && operands::writes(l, p, issue::snapshot(x), op, v)
            &&& operands::writes(l, p, issue::snapshot(x), op, w) ==> v == w
            &&& issue::response(l, p, x, op, w) == Some(y)
            &&& u == advance(z, g, y.warps, Some(e))
        }),
{
    hide(warpgroup::ready);
    hide(warpgroup::together);
    hide(bound);
    hide(image);
    hide(access);
    hide(clear);
    hide(advance);
    hide(banks::request);
    hide(operands::addressable);
    hide(operands::writes);
    hide(issue::defined);
    hide(issue::response);
    hide(issue::post);
    let op = fetched(b, z.xs[g]);
    let w = banks::request(z, g, op, q);
    let y = issue::response(l, p, image(z, g), op, w)->Some_0;
    crate::model_proofs::warp_descriptor::issue::lemma_response(l, p, image(z, g), op, w, y)
}

} // verus!
}

pub mod packet_frame {
    use crate::model_proofs::satisfaction_grouped::publication::*;
    use crate::model_proofs::satisfaction_realization::packet::*;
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
    use verikernel_model::satisfaction::grouped::barrier::*;
    use verikernel_model::satisfaction::grouped::publication::*;
    use verikernel_model::satisfaction::grouped::realization::packet::*;
    use verikernel_model::satisfaction::grouped::realization::Live;
    use verikernel_model::satisfaction::grouped::realization::Requests;
    use verikernel_model::satisfaction::grouped::work::choices;
    use verikernel_model::satisfaction::grouped::Group;
    use verikernel_model::satisfaction::grouped::*;
    use verikernel_model::satisfaction::*;
    use verikernel_model::warp::descriptor::issue;
    use verikernel_model::warp::descriptor::operands;
    use verikernel_model::warp::matrix::*;
    use verikernel_model::warp::retirement;
    use verikernel_model::warp::rounds;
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

pub proof fn lemma_selection(
    l: &CoreLaunch,
    p: Placement,
    b: Cta,
    q: Requests,
    z: Live,
    g: int,
    u: Live,
)
    requires
        service(l, p, b, q, z, g) == Some(u),
    ensures
        warpgroup::ready(b, z.xs, g) && handles(b, g, z.xs[g]),
        bound(l, p, b, z, g),
        ({
            let op = fetched(b, z.xs[g]);
            let n = warpgroup::width(b, z.xs, g);
            &&& retirement::valid_wait(op)
            &&& 0 <= g && g + n <= z.xs.len()
            &&& if op is FenceProxyAsyncSharedCta {
                n == 1
            } else {
                n == 4 && warpgroup::leader(g) == g && warpgroup::collective(op)
            }
            &&& !retirement::issue(op) ==> u == control(b, z, g)
            &&& forall|h: int|
                g <= h < g + n ==> {
                    let x = #[trigger] z.xs[h];
                    &&& verikernel_model::satisfaction::grouped::barrier::eligible(b, z.xs, h)
                        && at_work(b, h, x)
                    &&& warpgroup::site(x) == warpgroup::site(z.xs[g]) && fetched(b, x) == op
                }
        }),
{
    hide(at_work);
    hide(bound);
    hide(control);
    hide(image);
    hide(access);
    hide(advance);
    hide(clear);
    hide(banks::request);
    hide(operands::addressable);
    hide(issue::response);
    let n = warpgroup::width(b, z.xs, g);
    assert forall|h: int| g <= h < g + n implies {
        let x = #[trigger] z.xs[h];
        &&& verikernel_model::satisfaction::grouped::barrier::eligible(b, z.xs, h) && at_work(
            b,
            h,
            x,
        )
        &&& warpgroup::site(x) == warpgroup::site(z.xs[g]) && fetched(b, x) == fetched(b, z.xs[g])
    } by {
        if h != g {
            assert(warpgroup::together(b, h, z.xs[h]));
        }
    }
}

/// One new read-only event on issue, none on controls. An ordered prefix
/// stays separated, and the released image cannot change under this step.
pub proof fn lemma_event(
    l: &CoreLaunch,
    p: Placement,
    b: Cta,
    q: Requests,
    z: Live,
    g: int,
    u: Live,
)
    requires
        service(l, p, b, q, z, g) == Some(u),
    ensures
        ({
            let op = fetched(b, z.xs[g]);
            let k = z.xs[g].visits.len();
            let i = (g, z.xs[g].group.round);
            &&& if retirement::issue(op) {
                let e = access(l, p, z, g, op);
                &&& !z.seen.dom().contains(i) && u.seen == z.seen.insert(i, e)
                &&& clear(z.seen, k, e.reads, Set::empty())
                &&& e.reads.subset_of(bits(z.seen, k).dom())
            } else {
                u.seen == z.seen
            }
            &&& separated(z.seen) ==> separated(u.seen) && bits(u.seen, k) == bits(z.seen, k)
                && ideals(u.seen, k) == ideals(z.seen, k)
        }),
{
    hide(service);
    hide(warpgroup::ready);
    hide(handles);
    hide(bound);
    hide(at_work);
    hide(operands::footprint);
    hide(operands::writes);
    hide(operands::addressable);
    hide(issue::response);
    hide(issue::post);
    hide(banks::request);
    hide(clear);
    hide(separated);
    hide(bits);
    hide(ideals);
    let op = fetched(b, z.xs[g]);
    if retirement::issue(op) {
        lemma_extract(l, p, b, q, z, g, u);
        let e = access(l, p, z, g, op);
        let i = (g, z.xs[g].group.round);
        assert(u.seen == z.seen.insert(i, e));
        if separated(z.seen) {
            assert(e.writes.dom() =~= Set::<int>::empty());
            lemma_add(z.seen, i, e);
            lemma_images(z.seen, u.seen, e.generation);
        }
    } else {
        lemma_selection(l, p, b, q, z, g, u);
    }
}

/// The same lane-local frame for any warp and lane, including nonmembers.
/// Only an actual issue can change F words and their ideal overrides.
pub proof fn lemma_frame(
    l: &CoreLaunch,
    p: Placement,
    b: Cta,
    q: Requests,
    z: Live,
    g: int,
    u: Live,
    h: int,
    a: int,
)
    requires
        service(l, p, b, q, z, g) == Some(u),
        0 <= h < z.xs.len(),
        0 <= a < 32,
    ensures
        u.xs.len() == z.xs.len() && u.views == z.views,
        ({
            let x = z.xs[h];
            let y = u.xs[h];
            let op = fetched(b, z.xs[g]);
            &&& y.visits == x.visits && y.group.status == x.group.status
            &&& if g <= h < g + warpgroup::width(b, z.xs, g) {
                let w = x.group.warp;
                let v = y.group.warp;
                let s = w.threads[a];
                let t = v.threads[a];
                &&& y.group.round == x.group.round + 1 && y.group.status is Ready
                &&& s.pc == z.xs[g].group.warp.threads[0].pc < b.lines.len()
                &&& b.lines[s.pc as int] == (FlatPtxLine::Inst { inst: op })
                &&& rounds::full(v) && v.traces == w.traces && v.ideals[a].words
                    == w.ideals[a].words
                &&& spec_state_well_formed(t) && spec_same_register_shape(s, t)
                &&& t.pc == s.pc + 1 && t.scalar_ordinal == s.scalar_ordinal && t.mem == s.mem
                &&& t.h == s.h && t.r == s.r && t.rd == s.rd && t.p == s.p
                &&& !retirement::issue(op) ==> t == spec_with_pc(s, s.pc + 1) && v.ideals
                    == w.ideals
                &&& forall|id: int|
                    0 <= id < s.f.len() && (id > u32::MAX || !issue::ids(op).contains(id as u32))
                        ==> #[trigger] t.f[id] == s.f[id]
                &&& forall|id: u32|
                    !issue::ids(op).contains(id) ==> #[trigger] v.ideals[a].regs.get(id)
                        == w.ideals[a].regs.get(id)
            } else {
                y == x
            }
        }),
{
    hide(service);
    hide(warpgroup::ready);
    hide(warpgroup::collective);
    hide(fixed);
    hide(verikernel_model::satisfaction::grouped::barrier::eligible);
    hide(bound);
    hide(access);
    hide(clear);
    hide(operands::writes);
    hide(issue::ids);
    hide(issue::defined);
    hide(issue::response);
    hide(issue::post);
    hide(banks::request);
    hide(bits);
    hide(ideals);
    lemma_selection(l, p, b, q, z, g, u);
    let op = fetched(b, z.xs[g]);
    let n = warpgroup::width(b, z.xs, g);
    if g <= h < g + n {
        let x = z.xs[h];
        assert(at_work(b, h, x));
        assert(x.group.warp.threads[a].pc == x.group.warp.threads[0].pc);
    }
    if retirement::issue(op) {
        let v = lemma_extract(l, p, b, q, z, g, u);
        let j = if g <= h < g + 4 {
            h - g
        } else {
            0int
        };
        crate::model_proofs::warp_descriptor::issue::lemma_frame(
            l,
            p,
            image(z, g),
            op,
            v,
            32 * j + a,
        );
        assert((32 * j + a) / 32 == j && (32 * j + a) % 32 == a);
    }
}

} // verus!
}
