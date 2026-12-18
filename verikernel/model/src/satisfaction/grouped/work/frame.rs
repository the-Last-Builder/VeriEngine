//! A successful work fetch advances all lanes without changing their global images.
use super::*;
use crate::hardware::scalar::packed;
use crate::warp::{matrix, product};

verus! {

/// Physical R destinations of a work fetch, including address aliases on x4 loads.
pub open spec fn defines_r(inst: KernelInst, id: int) -> bool {
    match inst {
        KernelInst::SmemBase { dst_r, .. } | KernelInst::CvtRnBf16x2F32 { dst_r, .. } => id
            == dst_r.id,
        KernelInst::LdMatrixX4B16 { dst_r4: d, .. } => id == d[0].id || id == d[1].id || id
            == d[2].id || id == d[3].id,
        _ => false,
    }
}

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
    hide(crate::warp::mma_step);
    hide(crate::warp::at_mma);
    lemma_effect(l, p, b, g, x, shared, v, want, y);
    let c = super::super::members(b.contexts, g);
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
            let (_, _, r) = placement::matrix::lemma_step(l, p, lines, c, w, shared, v, out);
            match inst {
                KernelInst::StMatrixX4B16 { addr_r, vals_r4, trans } => {
                    matrix::lemma_store_frame(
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
                    matrix::lemma_load_word(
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
                    let index = placement::lemma_bound_region(l, p, region_id, range);
                    placement::lemma_smem_base(l, p, lines, c, w, index, dst_r);
                    assert(y.packed[i] == v.packed[i].remove((dst_r.id, 0int)).remove(
                        (dst_r.id, 1int),
                    ));
                },
                KernelInst::CvtRnBf16x2F32 { dst_r, hi_f, lo_f } => {
                    packed::lemma_lane(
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
                    product::lemma_frame(lines, c, w, v.packed, y.warp, y.packed, i);
                },
            }
        }
    }
}

} // verus!
