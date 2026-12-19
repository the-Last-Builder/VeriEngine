//! Verified proof lemmas for `satisfaction::grouped::work`.
pub mod work {
    use crate::model_proofs::satisfaction_grouped::publication::*;
    use crate::model_proofs::warp_matrix::values::*;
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
    use verikernel_model::satisfaction::grouped::barrier::*;
    use verikernel_model::satisfaction::grouped::publication::*;
    use verikernel_model::satisfaction::grouped::work::*;
    use verikernel_model::satisfaction::grouped::*;
    use verikernel_model::satisfaction::*;
    use verikernel_model::warp::matrix::values::*;
    use verikernel_model::warp::matrix::*;
    use verikernel_model::warp::rounds;
    use verikernel_model::warp::rounds::words;
    use verikernel_model::warp::rounds::words::*;
    use verikernel_model::warp::rounds::WarpState;
    use verikernel_model::warp::rounds::*;
    use verikernel_model::warp::shuffle;
    use verimath_model::analysis::Cut;
    use verimath_model::opspec::expr::*;
    use verimath_model::opspec::semantics::*;
    use verimath_model::opspec::tensor::*;
    use verimath_model::opspec::value::*;
    use verimath_model::opspec::Access;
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

/// A record exists exactly on an x4 instruction. Its reads and writes
/// use the old physical addresses, even on a load into its address register.
pub proof fn lemma_effect(
    l: &CoreLaunch,
    p: placement::Placement,
    b: Cta,
    g: int,
    x: Local,
    shared: Map<int, u16>,
    v: MatrixValues,
    want: choices::Request,
    y: Reply,
)
    requires
        evaluate(l, p, b, g, x, shared, v, want) == Some(y),
    ensures
        at_work(b, g, x),
        placement::admissible(l, p),
        v.packed.len() == 32,
        verikernel_model::satisfaction::grid::joint::members(b.contexts, g)[0].target_arch
            == l.target_arch,
        ({
            let w = x.group.warp;
            let line = b.lines[w.threads[0].pc as int];
            let inst = line->Inst_inst;
            let c = verikernel_model::satisfaction::grid::joint::members(b.contexts, g);
            &&& match y.event {
                Some(e) => {
                    let t = placement::matrix::step(l, p, b.lines, c, w, shared, v);
                    &&& t is Some && t->Some_0.physical.warp == y.warp && t->Some_0.values.packed
                        == y.packed
                    &&& e == record(x.visits.len(), t->Some_0.physical, t->Some_0.values.shared)
                    &&& e.generation == x.visits.len() && (e.reads, e.writes.dom()) == footprint_at(
                        inst,
                        w,
                    )
                    &&& e.reads.subset_of(shared.dom()) && placement::matrix::address(line) is Some
                    &&& forall|a: int| #[trigger]
                        e.writes.dom().contains(a) ==> {
                            &&& 0 <= a && a % 2 == 0 && a + 2 <= 4294967296
                            &&& t->Some_0.physical.shared.get(a) == Some(e.writes[a].0)
                            &&& t->Some_0.values.shared.get(a) == Some(e.writes[a].1)
                        }
                },
                None => {
                    &&& placement::matrix::address(line) is None
                    &&& if inst is SmemBase {
                        placement::smem_base_step(l, p, b.lines, c, w) == Some(y.warp) && y.packed
                            == words::advance(b.lines, w, v.packed)
                    } else {
                        choices::allowed(b.lines, c, w, v.packed, y)
                    }
                },
            }
        }),
{
    hide(spec_state_well_formed);
    hide(placement::admissible);
    hide(placement::matrix::step);
    hide(placement::smem_base_step);
    hide(choices::resolve);
    hide(verikernel_model::hardware::scalar::packed::step);
    hide(verikernel_model::warp::product::round);
    hide(words::advance);
    hide(verikernel_model::warp::matrix::matrix_step);
    hide(matrix_value_step);
    hide(footprint_at);
    let c = verikernel_model::satisfaction::grid::joint::members(b.contexts, g);
    let w = x.group.warp;
    let line = b.lines[w.threads[0].pc as int];
    if placement::matrix::address(line) is Some {
        let t = placement::matrix::step(l, p, b.lines, c, w, shared, v)->Some_0;
        let (_, _, r) = crate::model_proofs::launch_placement::matrix::lemma_step(
            l,
            p,
            b.lines,
            c,
            w,
            shared,
            v,
            t,
        );
        assert(t.physical.writes.subset_of(t.values.shared.dom())) by {
            reveal(matrix_value_step);
            reveal(verikernel_model::warp::matrix::matrix_step);
            if let FlatPtxLine::Inst {
                inst: KernelInst::StMatrixX4B16 { addr_r, vals_r4, trans },
            } = line {
                lemma_store_values(b.lines, c, r, w, shared, v, t, addr_r, vals_r4, trans, 0, 0, 0);
            }
        }
        lemma_record(b.lines, c, r, w, shared, t.physical, t.values.shared, x.visits.len());
    } else {
        crate::model_proofs::satisfaction_grouped::work_choices::lemma_resolve(
            b.lines,
            c,
            w,
            v.packed,
            want,
        );
    }
}

} // verus!
}

pub mod work_choices {
    use verikernel_model::dispatch::*;
    use verikernel_model::effects::element::ownership as cells;
    use verikernel_model::effects::*;
    use verikernel_model::geometry::*;
    use verikernel_model::global_effects::*;
    use verikernel_model::hardware::scalar::packed;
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
    use verikernel_model::satisfaction::grouped::barrier::*;
    use verikernel_model::satisfaction::grouped::publication::*;
    use verikernel_model::satisfaction::grouped::work::choices::*;
    use verikernel_model::satisfaction::grouped::work::*;
    use verikernel_model::satisfaction::grouped::*;
    use verikernel_model::satisfaction::*;
    use verikernel_model::warp::matrix::values::*;
    use verikernel_model::warp::matrix::*;
    use verikernel_model::warp::product;
    use verikernel_model::warp::rounds;
    use verikernel_model::warp::rounds::words;
    use verikernel_model::warp::rounds::words::*;
    use verikernel_model::warp::rounds::WarpState;
    use verikernel_model::warp::rounds::*;
    use verikernel_model::warp::shuffle;
    use verimath_model::analysis::Cut;
    use verimath_model::opspec::expr::*;
    use verimath_model::opspec::semantics::*;
    use verimath_model::opspec::tensor::*;
    use verimath_model::opspec::value::*;
    use verimath_model::opspec::Access;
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

pub proof fn lemma_resolve(
    lines: Seq<FlatPtxLine>,
    c: Seq<ThreadContext>,
    w: WarpState,
    v: Seq<Packed>,
    want: Request,
)
    ensures
        match resolve(lines, c, w, v, want) {
            Some(y) => allowed(lines, c, w, v, y),
            None => forall|y: Reply| !(#[trigger] allowed(lines, c, w, v, y)),
        },
{
    hide(allowed);
    hide(bank);
}

pub proof fn lemma_progress(
    lines: Seq<FlatPtxLine>,
    c: Seq<ThreadContext>,
    w: WarpState,
    v: Seq<Packed>,
    want: Request,
)
    requires
        ready(lines, c, w, v),
    ensures
        resolve(lines, c, w, v, want) is Some,
        allowed(lines, c, w, v, resolve(lines, c, w, v, want)->Some_0),
{
    hide(resolve);
    hide(packed::ready);
    hide(packed::step);
    hide(product::ready);
    hide(product::round);
    let (warp, after) = match lines[w.threads[0].pc as int] {
        FlatPtxLine::Inst {
            inst: KernelInst::CvtRnBf16x2F32 { dst_r, hi_f, lo_f },
        } => crate::model_proofs::hardware_packed::lemma_progress(
            lines,
            c,
            w,
            v,
            dst_r,
            hi_f,
            lo_f,
        ),
        _ => (crate::model_proofs::warp::product::lemma_progress(lines, c, w, v), v),
    };
    lemma_resolve(lines, c, w, v, want);
    assert(allowed(lines, c, w, v, Reply { warp, packed: after, event: None }));
}

} // verus!
}

pub mod work_frame {
    use crate::model_proofs::satisfaction_grouped::work::*;
    use crate::model_proofs::warp_matrix::values::*;
    use verikernel_model::dispatch::*;
    use verikernel_model::effects::element::ownership as cells;
    use verikernel_model::effects::*;
    use verikernel_model::geometry::*;
    use verikernel_model::global_effects::*;
    use verikernel_model::hardware::scalar::packed;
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
    use verikernel_model::satisfaction::grouped::barrier::*;
    use verikernel_model::satisfaction::grouped::publication::*;
    use verikernel_model::satisfaction::grouped::work::frame::*;
    use verikernel_model::satisfaction::grouped::work::*;
    use verikernel_model::satisfaction::grouped::*;
    use verikernel_model::satisfaction::*;
    use verikernel_model::warp::matrix;
    use verikernel_model::warp::matrix::values::*;
    use verikernel_model::warp::matrix::*;
    use verikernel_model::warp::product;
    use verikernel_model::warp::rounds;
    use verikernel_model::warp::rounds::words;
    use verikernel_model::warp::rounds::words::*;
    use verikernel_model::warp::rounds::WarpState;
    use verikernel_model::warp::rounds::*;
    use verikernel_model::warp::shuffle;
    use verimath_model::analysis::Cut;
    use verimath_model::opspec::expr::*;
    use verimath_model::opspec::semantics::*;
    use verimath_model::opspec::tensor::*;
    use verimath_model::opspec::value::*;
    use verimath_model::opspec::Access;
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

pub proof fn lemma_frame(
    l: &CoreLaunch,
    p: placement::Placement,
    b: Cta,
    g: int,
    x: Local,
    shared: Map<int, u16>,
    v: MatrixValues,
    want: choices::Request,
    y: Reply,
)
    requires
        evaluate(l, p, b, g, x, shared, v, want) == Some(y),
    ensures
        full(y.warp),
        y.packed.len() == 32,
        y.warp.traces == x.group.warp.traces,
        forall|i: int|
            0 <= i < 32 ==> {
                let w = x.group.warp;
                let inst = b.lines[w.threads[0].pc as int]->Inst_inst;
                let s = w.threads[i];
                let t = #[trigger] y.warp.threads[i];
                &&& spec_state_well_formed(t) && spec_same_register_shape(s, t)
                &&& t.mem == s.mem && t.scalar_ordinal == s.scalar_ordinal && t.pc == s.pc + 1
                &&& t.p == s.p && t.rd == s.rd && t.h == s.h
                &&& y.warp.ideals[i].words == w.ideals[i].words
                &&& !(inst is MmaSyncBf16M16N8K16) ==> t.f == s.f && y.warp.ideals[i].regs
                    == w.ideals[i].regs
                &&& forall|id: int|
                    0 <= id < s.r.len() && !defines_r(inst, id) ==> #[trigger] t.r[id] == s.r[id]
                &&& forall|k: (u32, int)|
                    !defines_r(inst, k.0 as int) ==> #[trigger] y.packed[i].get(k)
                        == v.packed[i].get(k)
            },
{
    hide(evaluate);
    hide(spec_state_well_formed);
    hide(placement::admissible);
    hide(placement::binding);
    hide(placement::matrix::step);
    hide(matrix_value_step);
    hide(matrix::matrix_step);
    hide(packed::ready);
    hide(packed::response);
    hide(packed::project);
    hide(product::ideal_inputs);
    hide(product::ideal_commit);
    hide(verikernel_model::warp::mma_step);
    hide(verikernel_model::warp::at_mma);
    lemma_effect(l, p, b, g, x, shared, v, want, y);
    let c = verikernel_model::satisfaction::grid::joint::members(b.contexts, g);
    let w = x.group.warp;
    let lines = b.lines;
    let inst = lines[w.threads[0].pc as int]->Inst_inst;
    // The global shape is available at the fetched prestate. Consumers
    // select an arbitrary lane from the result, not from that prestate.
    assert forall|i: int|
        #![trigger w.threads[i]]
        #![trigger y.warp.threads[i]]
        0 <= i < 32 implies {
        let s = w.threads[i];
        &&& full(y.warp) && y.packed.len() == 32 && y.warp.traces == w.traces
        &&& {
            let t = y.warp.threads[i];
            &&& spec_state_well_formed(t) && spec_same_register_shape(s, t)
            &&& t.mem == s.mem && t.scalar_ordinal == s.scalar_ordinal && t.pc == s.pc + 1
            &&& t.p == s.p && t.rd == s.rd && t.h == s.h
            &&& y.warp.ideals[i].words == w.ideals[i].words
            &&& !(inst is MmaSyncBf16M16N8K16) ==> t.f == s.f && y.warp.ideals[i].regs
                == w.ideals[i].regs
            &&& forall|id: int|
                0 <= id < s.r.len() && !defines_r(inst, id) ==> #[trigger] t.r[id] == s.r[id]
            &&& forall|k: (u32, int)|
                !defines_r(inst, k.0 as int) ==> #[trigger] y.packed[i].get(k) == v.packed[i].get(k)
        }
    } by {
        let s = w.threads[i];
        assert(s.pc == w.threads[0].pc);
        if y.event is Some {
            let out = placement::matrix::step(l, p, lines, c, w, shared, v)->Some_0;
            let (_, _, r) = crate::model_proofs::launch_placement::matrix::lemma_step(
                l,
                p,
                lines,
                c,
                w,
                shared,
                v,
                out,
            );
            match inst {
                KernelInst::StMatrixX4B16 { addr_r, vals_r4, trans } => {
                    crate::model_proofs::warp_matrix::matrix::lemma_store_frame(
                        lines,
                        c,
                        r,
                        w,
                        shared,
                        out.physical,
                        addr_r,
                        vals_r4,
                        trans,
                    );
                    lemma_store_values(
                        lines,
                        c,
                        r,
                        w,
                        shared,
                        v,
                        out,
                        addr_r,
                        vals_r4,
                        trans,
                        i,
                        0,
                        0,
                    );
                    assert(y.warp.threads[i] == spec_with_pc(s, s.pc + 1));
                    reveal(spec_state_well_formed);
                },
                KernelInst::LdMatrixX4B16 { addr_r, dst_r4, trans } => {
                    crate::model_proofs::warp_matrix::matrix::lemma_load_word(
                        lines,
                        c,
                        r,
                        w,
                        shared,
                        out.physical,
                        addr_r,
                        dst_r4,
                        trans,
                        i,
                        0,
                    );
                    lemma_load_values(
                        lines,
                        c,
                        r,
                        w,
                        shared,
                        v,
                        out,
                        addr_r,
                        dst_r4,
                        trans,
                        i,
                        0,
                        0,
                    );
                },
                _ => {},
            }
        } else {
            match inst {
                KernelInst::SmemBase { dst_r, region_id } => {
                    let range = placement::binding(l, p, region_id)->Some_0;
                    let index =
                        crate::model_proofs::launch_placement::placement::lemma_bound_region(
                        l,
                        p,
                        region_id,
                        range,
                    );
                    crate::model_proofs::launch_placement::placement::lemma_smem_base(
                        l,
                        p,
                        lines,
                        c,
                        w,
                        index,
                        dst_r,
                    );
                    assert(y.packed[i] == v.packed[i].remove((dst_r.id, 0int)).remove(
                        (dst_r.id, 1int),
                    ));
                },
                KernelInst::CvtRnBf16x2F32 { dst_r, hi_f, lo_f } => {
                    crate::model_proofs::hardware_packed::lemma_lane(
                        lines,
                        c,
                        w,
                        v.packed,
                        dst_r,
                        hi_f,
                        lo_f,
                        y.warp,
                        y.packed,
                        i,
                    );
                    assert(dst_r.id < s.r.len()) by {
                        reveal(packed::ready);
                    }
                },
                _ => {
                    crate::model_proofs::warp::product::lemma_frame(
                        lines,
                        c,
                        w,
                        v.packed,
                        y.warp,
                        y.packed,
                        i,
                    );
                },
            }
        }
    }
}

} // verus!
}
