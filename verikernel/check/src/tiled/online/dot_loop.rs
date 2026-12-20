//! Inductive inner-loop execution proof for the 128-wide BF16 dot product,
//! threaded through `OnlineStepCtx` and opaque `online_trace_at`.
use super::dot::*;
use super::dot_match::*;
use super::spec_types::*;
use super::steps::*;
use super::steps_mem::*;
use crate::model_proofs::hardware::scalar::*;
use crate::model_proofs::hardware_inner_product::inner_product as hw_ip_proof;
use crate::tiled::ctx::*;
use verikernel_model::counted_loop::*;
use verikernel_model::hardware::scalar::inner_product as hw_ip;
use verikernel_model::hardware::scalar::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::TargetArch;
use verikernel_model::machine::*;
use verikernel_model::operational::*;
use verikernel_model::scalar::*;
use verimath_check::model_proofs::analysis::*;
use verimath_model::analysis::Cut;
use verimath_model::number::*;
use verimath_model::opspec::Storage;
use verimath_model::rounding::*;
use vstd::arithmetic::mul::*;
use vstd::prelude::*;

verus! {

proof fn lemma_history_prefix(w: hw_ip::Operands, arch: TargetArch, n: int, h: Seq<int>, d: int)
    requires
        0 <= d <= n,
        w.history(arch, 0, n, h),
    ensures
        h.len() == n + 1,
        h[0] == 0,
        w.history(arch, 0, d, h.take(d + 1)),
        d < n ==> w.step(arch, d, h[d]).allows(h[d + 1]),
    decreases n,
{
    if n == 0 {
        assert(h.take(1) =~= h);
    } else if d == n {
        lemma_history_prefix(w, arch, n - 1, h.drop_last(), n - 1);
        assert(h.take(n + 1) =~= h);
    } else {
        lemma_history_prefix(w, arch, n - 1, h.drop_last(), d);
        assert(h.drop_last().take(d + 1) =~= h.take(d + 1));
    }
}

proof fn lemma_dot_inner_loads(
    oc: OnlineStepCtx,
    db: DotBlock,
    mask_kind: MaskKind,
    q_row: int,
    k_row: int,
    d: int,
    tr0: OnlineTraceAt,
) -> (tr6: OnlineTraceAt)
    requires
        spec_labels_unique(oc.lines),
        db.valid_in(oc.lines, mask_kind),
        oc.view.valid(),
        0 <= q_row < (oc.view.batch_prod * oc.view.heads * oc.view.seq_len) as int,
        0 <= k_row < (oc.view.batch_prod * oc.view.kv_heads * oc.view.seq_len) as int,
        0 <= d < 128,
        oc.trace_at(tr0),
        tr0.st.pc == db.start_pc as nat + 5,
        tr0.st.mem == oc.view.mem,
        tr0.iv.words == Map::<int, Cut>::empty(),
        db.d_r.id < tr0.st.r.len() && db.width_r.id < tr0.st.r.len(),
        db.q_row_rd.id < tr0.st.rd.len() && db.k_row_rd.id < tr0.st.rd.len() && db.off_rd.id
            < tr0.st.rd.len() && db.q_addr_rd.id < tr0.st.rd.len() && db.k_addr_rd.id
            < tr0.st.rd.len(),
        db.dot_f.id < tr0.st.f.len() && db.q_f.id < tr0.st.f.len() && db.k_f.id < tr0.st.f.len(),
        db.q_tmp_h.id < tr0.st.h.len() && db.k_tmp_h.id < tr0.st.h.len(),
        db.loop_p.id < tr0.st.p.len(),
        tr0.st.r[db.d_r.id as int] == Some(d),
        tr0.st.r[db.width_r.id as int] == Some(128),
        tr0.st.rd[db.q_row_rd.id as int] == Some(oc.view.q_base + 2 * (q_row * 128)),
        tr0.st.rd[db.k_row_rd.id as int] == Some(oc.view.k_base + 2 * (k_row * 128)),
        oc.view.all_reads_valid(tr0.ev),
    ensures
        ({
            let pre = tr0.st;
            let v0 = tr0.iv;
            let s6 = tr6.st;
            let v6 = tr6.iv;
            let ev6 = tr6.ev;
            let q_bits = (oc.view.q_bits)(q_row * 128 + d);
            let k_bits = (oc.view.k_bits)(k_row * 128 + d);
            &&& tr6.k == tr0.k + 8
            &&& oc.trace_at(tr6)
            &&& s6.pc == db.start_pc as nat + 13
            &&& s6.mem == oc.view.mem && s6.h.len() == pre.h.len()
            &&& v6.words == Map::<int, Cut>::empty()
            &&& s6.r == pre.r && s6.rd.len() == pre.rd.len() && s6.f.len() == pre.f.len()
                && s6.p.len() == pre.p.len()
            &&& s6.f[db.q_f.id as int] == Some(q_bits * 65536)
            &&& s6.f[db.k_f.id as int] == Some(k_bits * 65536)
            &&& s6.f[db.dot_f.id as int] == pre.f[db.dot_f.id as int]
            &&& ideal_reg(s6, v6, db.dot_f) == ideal_reg(pre, v0, db.dot_f)
            &&& (forall|id: int|
                0 <= id < pre.rd.len() && !db.clobbers_rd(id as u32) ==> s6.rd[id] == pre.rd[id])
            &&& (forall|id: int|
                0 <= id < pre.f.len() && !db.clobbers_f(id as u32) ==> s6.f[id] == pre.f[id])
            &&& (forall|id: int|
                0 <= id < pre.p.len() && id != db.loop_p.id as int ==> s6.p[id] == pre.p[id])
            &&& (forall|id: u32|
                !db.clobbers_f(id) ==> #[trigger] v6.regs.get(id) == v0.regs.get(id))
            &&& s6.rd[db.k_row_rd.id as int] == pre.rd[db.k_row_rd.id as int]
            &&& oc.view.all_reads_valid(ev6)
            &&& Storage::Bf16.finite(q_bits) && Storage::Bf16.finite(k_bits)
            &&& v6.regs.get(db.q_f.id) == None && v6.regs.get(db.k_f.id) == None
        }),
{
    reveal(DotBlock::valid_in);
    reveal(ThreadMemView::valid);
    let view = oc.view;
    let ec = oc.exec();
    let pc = db.start_pc as nat;
    let cl = CountedLoop {
        header: pc + 5,
        latch: pc + 14,
        label: db.l_head,
        iv: db.d_r,
        limit: db.width_r,
        cond_pred: db.loop_p,
        step: 1,
    };
    let tr1 = lemma_header_enter(ec, cl, tr0, d, 128);
    let tr2 = lemma_step_mul_wide(ec, tr1, db.off_rd, db.d_r, 2, d);

    let q_idx = q_row * 128 + d;
    let k_idx = k_row * 128 + d;
    assert(0 <= q_idx < view.q_elems() as int && 0 <= k_idx < view.kv_elems() as int)
        by (nonlinear_arith)
        requires
            0 <= q_row < (view.batch_prod * view.heads * view.seq_len) as int,
            0 <= k_row < (view.batch_prod * view.kv_heads * view.seq_len) as int,
            0 <= d < 128,
            q_idx == q_row * 128 + d,
            k_idx == k_row * 128 + d,
            view.q_elems() == view.batch_prod * view.heads * view.seq_len * 128,
            view.kv_elems() == view.batch_prod * view.kv_heads * view.seq_len * 128,
    ;
    let q_addr = view.q_base + 2 * q_idx;
    let k_addr = view.k_base + 2 * k_idx;
    let qa_l = if db.q_add_comm {
        db.off_rd
    } else {
        db.q_row_rd
    };
    let qa_r = if db.q_add_comm {
        db.q_row_rd
    } else {
        db.off_rd
    };
    let qa_lv = if db.q_add_comm {
        d * 2
    } else {
        view.q_base + 2 * (q_row * 128)
    };
    let qa_rv = if db.q_add_comm {
        view.q_base + 2 * (q_row * 128)
    } else {
        d * 2
    };
    let tr3 = lemma_step_add_u64(ec, tr2, db.q_addr_rd, qa_l, qa_r, qa_lv, qa_rv);

    let q_bits = (view.q_bits)(q_idx);
    let tr4 = lemma_step_ld_bf16(ec, tr3, db.q_f, db.q_tmp_h, db.q_addr_rd, q_addr);
    assert(view.all_reads_valid(tr4.ev)) by {
        assert(view.read_event_valid(tr4.ev.last()));
    }

    let ka_l = if db.k_add2_comm {
        db.off_rd
    } else {
        db.k_row_rd
    };
    let ka_r = if db.k_add2_comm {
        db.k_row_rd
    } else {
        db.off_rd
    };
    let ka_lv = if db.k_add2_comm {
        d * 2
    } else {
        view.k_base + 2 * (k_row * 128)
    };
    let ka_rv = if db.k_add2_comm {
        view.k_base + 2 * (k_row * 128)
    } else {
        d * 2
    };
    let tr5 = lemma_step_add_u64(ec, tr4, db.k_addr_rd, ka_l, ka_r, ka_lv, ka_rv);

    let k_bits = (view.k_bits)(k_idx);
    let tr6 = lemma_step_ld_bf16(ec, tr5, db.k_f, db.k_tmp_h, db.k_addr_rd, k_addr);
    assert(view.all_reads_valid(tr6.ev)) by {
        assert(view.read_event_valid(tr6.ev.last()));
    }
    tr6
}

proof fn lemma_dot_inner_iter(
    oc: OnlineStepCtx,
    db: DotBlock,
    mask_kind: MaskKind,
    q_row: int,
    k_row: int,
    d: int,
    tr0: OnlineTraceAt,
) -> (tr_end: OnlineTraceAt)
    requires
        spec_labels_unique(oc.lines),
        db.valid_in(oc.lines, mask_kind),
        oc.view.valid(),
        0 <= q_row < (oc.view.batch_prod * oc.view.heads * oc.view.seq_len) as int,
        0 <= k_row < (oc.view.batch_prod * oc.view.kv_heads * oc.view.seq_len) as int,
        0 <= d < 128,
        oc.trace_at(tr0),
        tr0.st.pc == db.start_pc as nat + 5,
        tr0.st.mem == oc.view.mem,
        tr0.iv.words == Map::<int, Cut>::empty(),
        db.d_r.id < tr0.st.r.len() && db.width_r.id < tr0.st.r.len(),
        db.q_row_rd.id < tr0.st.rd.len() && db.k_row_rd.id < tr0.st.rd.len() && db.off_rd.id
            < tr0.st.rd.len() && db.q_addr_rd.id < tr0.st.rd.len() && db.k_addr_rd.id
            < tr0.st.rd.len(),
        db.dot_f.id < tr0.st.f.len() && db.q_f.id < tr0.st.f.len() && db.k_f.id < tr0.st.f.len(),
        db.q_tmp_h.id < tr0.st.h.len() && db.k_tmp_h.id < tr0.st.h.len(),
        db.loop_p.id < tr0.st.p.len(),
        tr0.st.r[db.d_r.id as int] == Some(d),
        tr0.st.r[db.width_r.id as int] == Some(128),
        tr0.st.rd[db.q_row_rd.id as int] == Some(oc.view.q_base + 2 * (q_row * 128)),
        tr0.st.rd[db.k_row_rd.id as int] == Some(oc.view.k_base + 2 * (k_row * 128)),
        tr0.st.f[db.dot_f.id as int] == Some(
            oc.view.dot_history(oc.ctx.target_arch, q_row, k_row)[d],
        ),
        ideal_reg(tr0.st, tr0.iv, db.dot_f) == Some(
            Cut::point(oc.view.factors(q_row, k_row).prefix(0, d).x),
        ),
        oc.view.all_reads_valid(tr0.ev),
    ensures
        ({
            let pre = tr0.st;
            let v0 = tr0.iv;
            let end = tr_end.st;
            let vend = tr_end.iv;
            let evend = tr_end.ev;
            let h = oc.view.dot_history(oc.ctx.target_arch, q_row, k_row);
            &&& tr_end.k == tr0.k + 11
            &&& oc.trace_at(tr_end)
            &&& end.pc == db.start_pc as nat + 5
            &&& end.mem == oc.view.mem && end.h.len() == pre.h.len()
            &&& vend.words == Map::<int, Cut>::empty()
            &&& end.r.len() == pre.r.len() && end.rd.len() == pre.rd.len() && end.f.len()
                == pre.f.len() && end.p.len() == pre.p.len()
            &&& end.r[db.d_r.id as int] == Some(d + 1)
            &&& end.f[db.dot_f.id as int] == Some(h[d + 1])
            &&& ideal_reg(end, vend, db.dot_f) == Some(
                Cut::point(oc.view.factors(q_row, k_row).prefix(0, d + 1).x),
            )
            &&& (forall|id: int|
                0 <= id < pre.r.len() && id != db.d_r.id as int ==> end.r[id] == pre.r[id])
            &&& (forall|id: int|
                0 <= id < pre.rd.len() && !db.clobbers_rd(id as u32) ==> end.rd[id] == pre.rd[id])
            &&& (forall|id: int|
                0 <= id < pre.f.len() && !db.clobbers_f(id as u32) ==> end.f[id] == pre.f[id])
            &&& (forall|id: int|
                0 <= id < pre.p.len() && id != db.loop_p.id as int ==> end.p[id] == pre.p[id])
            &&& (forall|id: u32|
                !db.clobbers_f(id) ==> #[trigger] vend.regs.get(id) == v0.regs.get(id))
            &&& end.rd[db.k_row_rd.id as int] == pre.rd[db.k_row_rd.id as int]
            &&& oc.view.all_reads_valid(evend)
        }),
{
    let view = oc.view;
    let ec = oc.exec();
    let arch = oc.ctx.target_arch;
    let xs = view.factors(q_row, k_row);
    let w = view.operands(q_row, k_row);
    let h = view.dot_history(arch, q_row, k_row);
    lemma_canonical_dot_score(view, arch, q_row, k_row);
    lemma_history_prefix(w, arch, 128, h, d);
    hw_ip_proof::lemma_prefix(arch, w, xs, 0, d, h.take(d + 1));
    let next_w = hw_ip_proof::lemma_next(arch, w, xs, 0, d, h[d]);
    assert(h[d + 1] == next_w);

    let tr6 = lemma_dot_inner_loads(oc, db, mask_kind, q_row, k_row, d, tr0);
    let s6 = tr6.st;
    let v6 = tr6.iv;
    let pc = db.start_pc as nat;
    let q_bits = (view.q_bits)(q_row * 128 + d);
    let k_bits = (view.k_bits)(k_row * 128 + d);
    let qw = q_bits * 65536;
    let kw = k_bits * 65536;
    let cl = CountedLoop {
        header: pc + 5,
        latch: pc + 14,
        label: db.l_head,
        iv: db.d_r,
        limit: db.width_r,
        cond_pred: db.loop_p,
        step: 1,
    };

    let fma_inst = oc.lines[pc as int + 13]->Inst_inst;
    reveal(DotBlock::valid_in);
    let fma_res = fma_rn_f32(arch, qw, kw, h[d]);
    assert(fma_res.allows(next_w));
    assert(spec_scalar_result(fma_inst, arch, s6) == Ok(fma_res)) by {
        reveal(spec_scalar_result);
        if db.fma_comm {
            let xa = binary_value(Storage::F32, qw);
            let xb = binary_value(Storage::F32, kw);
            reveal(rat_mul);
            lemma_mul_is_commutative(xb.num, xa.num);
            lemma_mul_is_commutative(xb.den as int, xa.den as int);
            assert(rat_mul(xb, xa) == rat_mul(xa, xb));
            broadcast use crate::model_proofs::hardware::scalar::lemma_from_codes;

        }
    }
    let next_cut = Cut::point(xs.prefix(0, d + 1).x);
    assert(ideal_transfer(fma_inst, s6, v6) == Some(write_ideal_reg(v6, db.dot_f, Some(next_cut))))
        by {
        let ql = (xs.left)(d);
        let kr = (xs.right)(d);
        lemma_widen_value(q_bits);
        lemma_widen_value(k_bits);
        assert(xs.prefix(0, d + 1).x == xs.prefix(0, d).x + ql * kr);
        ring::lemma_mul_points(ql, kr);
        ring::lemma_mul_points(kr, ql);
        addition::lemma_add_points(ql * kr, xs.prefix(0, d).x);
        addition::lemma_add_points(kr * ql, xs.prefix(0, d).x);
        assert(kr * ql + xs.prefix(0, d).x == xs.prefix(0, d).x + ql * kr) by (nonlinear_arith);
    }
    let tr7 = lemma_step_scalar_arith(ec, tr6, fma_inst, db.dot_f, fma_res, next_cut);
    let w7 = spec_scalar_word(fma_inst, oc.ctx, s6)->Ok_0;
    assert(w7 == next_w);

    let tr8 = lemma_latch_back(ec, cl, tr7, d, 128);
    assert forall|id: u32| !db.clobbers_f(id) implies #[trigger] tr8.iv.regs.get(id)
        == tr0.iv.regs.get(id) by {
        assert(v6.regs.get(id) == tr0.iv.regs.get(id));
    }
    tr8
}

pub(super) proof fn lemma_dot_inner_loop(
    oc: OnlineStepCtx,
    db: DotBlock,
    mask_kind: MaskKind,
    q_row: int,
    k_row: int,
    d: int,
    tr0: OnlineTraceAt,
) -> (tr_end: OnlineTraceAt)
    requires
        spec_labels_unique(oc.lines),
        db.valid_in(oc.lines, mask_kind),
        oc.view.valid(),
        0 <= q_row < (oc.view.batch_prod * oc.view.heads * oc.view.seq_len) as int,
        0 <= k_row < (oc.view.batch_prod * oc.view.kv_heads * oc.view.seq_len) as int,
        0 <= d <= 128,
        oc.trace_at(tr0),
        tr0.st.pc == db.start_pc as nat + 5,
        tr0.st.mem == oc.view.mem,
        tr0.iv.words == Map::<int, Cut>::empty(),
        db.d_r.id < tr0.st.r.len() && db.width_r.id < tr0.st.r.len(),
        db.q_row_rd.id < tr0.st.rd.len() && db.k_row_rd.id < tr0.st.rd.len() && db.off_rd.id
            < tr0.st.rd.len() && db.q_addr_rd.id < tr0.st.rd.len() && db.k_addr_rd.id
            < tr0.st.rd.len(),
        db.dot_f.id < tr0.st.f.len() && db.q_f.id < tr0.st.f.len() && db.k_f.id < tr0.st.f.len(),
        db.q_tmp_h.id < tr0.st.h.len() && db.k_tmp_h.id < tr0.st.h.len(),
        db.loop_p.id < tr0.st.p.len(),
        tr0.st.r[db.d_r.id as int] == Some(0),
        tr0.st.r[db.width_r.id as int] == Some(128),
        tr0.st.rd[db.q_row_rd.id as int] == Some(oc.view.q_base + 2 * (q_row * 128)),
        tr0.st.rd[db.k_row_rd.id as int] == Some(oc.view.k_base + 2 * (k_row * 128)),
        tr0.st.f[db.dot_f.id as int] == Some(0),
        ideal_reg(tr0.st, tr0.iv, db.dot_f) == Some(Cut::point(0real)),
        oc.view.all_reads_valid(tr0.ev),
    ensures
        ({
            let pre = tr0.st;
            let v0 = tr0.iv;
            let end = tr_end.st;
            let vend = tr_end.iv;
            let evend = tr_end.ev;
            let h = oc.view.dot_history(oc.ctx.target_arch, q_row, k_row);
            &&& tr_end.k == tr0.k + (11 * d) as nat
            &&& oc.trace_at(tr_end)
            &&& end.pc == db.start_pc as nat + 5
            &&& end.mem == oc.view.mem && end.h.len() == pre.h.len()
            &&& vend.words == Map::<int, Cut>::empty()
            &&& end.r.len() == pre.r.len() && end.rd.len() == pre.rd.len() && end.f.len()
                == pre.f.len() && end.p.len() == pre.p.len()
            &&& end.r[db.d_r.id as int] == Some(d)
            &&& end.f[db.dot_f.id as int] == Some(h[d])
            &&& ideal_reg(end, vend, db.dot_f) == Some(
                Cut::point(oc.view.factors(q_row, k_row).prefix(0, d).x),
            )
            &&& (forall|id: int|
                0 <= id < pre.r.len() && id != db.d_r.id as int ==> end.r[id] == pre.r[id])
            &&& (forall|id: int|
                0 <= id < pre.rd.len() && !db.clobbers_rd(id as u32) ==> end.rd[id] == pre.rd[id])
            &&& (forall|id: int|
                0 <= id < pre.f.len() && !db.clobbers_f(id as u32) ==> end.f[id] == pre.f[id])
            &&& (forall|id: int|
                0 <= id < pre.p.len() && id != db.loop_p.id as int ==> end.p[id] == pre.p[id])
            &&& (forall|id: u32|
                !db.clobbers_f(id) ==> #[trigger] vend.regs.get(id) == v0.regs.get(id))
            &&& end.rd[db.k_row_rd.id as int] == pre.rd[db.k_row_rd.id as int]
            &&& oc.view.all_reads_valid(evend)
        }),
    decreases d,
{
    reveal(DotBlock::valid_in);
    if d == 0 {
        lemma_canonical_dot_score(oc.view, oc.ctx.target_arch, q_row, k_row);
        lemma_history_prefix(
            oc.view.operands(q_row, k_row),
            oc.ctx.target_arch,
            128,
            oc.view.dot_history(oc.ctx.target_arch, q_row, k_row),
            0,
        );
        tr0
    } else {
        let mid = lemma_dot_inner_loop(oc, db, mask_kind, q_row, k_row, d - 1, tr0);
        lemma_dot_inner_iter(oc, db, mask_kind, q_row, k_row, d - 1, mid)
    }
}

} // verus!
