//! Inductive inner-loop execution proof for the 128-wide BF16 dot product.
use super::dot::*;
use super::dot_match::*;
use super::spec_types::*;
use super::steps::*;
use super::steps_mem::*;
use crate::model_proofs::hardware::scalar::*;
use crate::model_proofs::hardware_inner_product::inner_product as hw_ip_proof;
use verikernel_model::counted_loop::*;
use verikernel_model::hardware::scalar::inner_product as hw_ip;
use verikernel_model::hardware::scalar::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::{CmpOp, TargetArch};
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
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    view: ThreadMemView,
    db: DotBlock,
    mask_kind: MaskKind,
    q_row: int,
    k_row: int,
    d: int,
    k0: nat,
    pre: ThreadState,
    v0: IdealValues,
    ev0: Seq<MemoryEvent>,
) -> (out: (ThreadState, IdealValues, Seq<MemoryEvent>))
    requires
        spec_labels_unique(lines),
        db.valid_in(lines, mask_kind),
        view.valid(),
        0 <= q_row < (view.batch_prod * view.heads * view.seq_len) as int,
        0 <= k_row < (view.batch_prod * view.kv_heads * view.seq_len) as int,
        0 <= d < 128,
        spec_state_well_formed(pre),
        pre.pc == db.start_pc as nat + 5,
        pre.mem == view.mem,
        v0.words == Map::<int, Cut>::empty(),
        db.d_r.id < pre.r.len() && db.width_r.id < pre.r.len(),
        db.q_row_rd.id < pre.rd.len() && db.k_row_rd.id < pre.rd.len() && db.off_rd.id
            < pre.rd.len() && db.q_addr_rd.id < pre.rd.len() && db.k_addr_rd.id < pre.rd.len(),
        db.dot_f.id < pre.f.len() && db.q_f.id < pre.f.len() && db.k_f.id < pre.f.len(),
        db.q_tmp_h.id < pre.h.len() && db.k_tmp_h.id < pre.h.len(),
        db.loop_p.id < pre.p.len(),
        pre.r[db.d_r.id as int] == Some(d),
        pre.r[db.width_r.id as int] == Some(128),
        pre.rd[db.q_row_rd.id as int] == Some(view.q_base + 2 * (q_row * 128)),
        pre.rd[db.k_row_rd.id as int] == Some(view.k_base + 2 * (k_row * 128)),
        next_prefix(lines, ctx, init, k0, pre),
        ideal_after(lines, ctx, init, k0) == Some(v0),
        spec_collect_trace_events(lines, ctx, init, k0) == ev0,
        view.all_reads_valid(ev0),
    ensures
        ({
            let (s6, v6, ev6) = out;
            let q_bits = (view.q_bits)(q_row * 128 + d);
            let k_bits = (view.k_bits)(k_row * 128 + d);
            &&& next_prefix(lines, ctx, init, k0 + 8, s6)
            &&& spec_trace_state_after(lines, ctx, init, k0 + 8) == s6
            &&& ideal_after(lines, ctx, init, k0 + 8) == Some(v6)
            &&& spec_collect_trace_events(lines, ctx, init, k0 + 8) == ev6
            &&& spec_state_well_formed(s6)
            &&& s6.pc == db.start_pc as nat + 13
            &&& s6.mem == view.mem && s6.h.len() == pre.h.len()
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
            &&& view.all_reads_valid(ev6)
            &&& Storage::Bf16.finite(q_bits) && Storage::Bf16.finite(k_bits)
            &&& v6.regs.get(db.q_f.id) == None && v6.regs.get(db.k_f.id) == None
        }),
{
    hide(spec_labels_unique);
    hide(spec_step);
    hide(spec_trace_state_after);
    hide(spec_collect_trace_events);
    hide(ideal_after);
    hide(next_prefix);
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
    lemma_header_enter(lines, ctx, cl, init, k0, pre, v0, ev0, d, 128);
    let s1 = spec_with_pc(spec_set_p(pre, db.loop_p.id, true), pc + 8);
    lemma_step_mul_wide(lines, ctx, init, k0 + 3, s1, v0, ev0, db.off_rd, db.d_r, 2, d);
    let s2 = spec_with_pc(spec_set_rd(s1, db.off_rd.id, d * 2), pc + 9);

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
    lemma_step_add_u64(
        lines,
        ctx,
        init,
        k0 + 4,
        s2,
        v0,
        ev0,
        db.q_addr_rd,
        qa_l,
        qa_r,
        qa_lv,
        qa_rv,
    );
    let s3 = spec_with_pc(spec_set_rd(s2, db.q_addr_rd.id, q_addr), pc + 10);

    let q_bits = (view.q_bits)(q_idx);
    let qw = q_bits * 65536;
    lemma_step_ld_bf16(
        lines,
        ctx,
        init,
        k0 + 5,
        s3,
        v0,
        ev0,
        db.q_f,
        db.q_tmp_h,
        db.q_addr_rd,
        q_addr,
    );
    let s4 = spec_with_pc(
        ThreadState {
            h: s3.h.update(db.q_tmp_h.id as int, Some(q_bits)),
            f: s3.f.update(db.q_f.id as int, Some(qw)),
            ..s3
        },
        pc + 11,
    );
    let v4 = write_ideal_reg(v0, db.q_f, None);
    let ev4 = ev0.push(
        MemoryEvent {
            step_index: k0 + 5,
            pc: pc + 10,
            is_write: false,
            addr: q_addr,
            width: 2,
            bytes: seq![view.mem[q_addr] % 256, view.mem[q_addr + 1] % 256],
        },
    );
    assert(view.all_reads_valid(ev4)) by {
        assert(view.read_event_valid(ev4.last()));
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
    lemma_step_add_u64(
        lines,
        ctx,
        init,
        k0 + 6,
        s4,
        v4,
        ev4,
        db.k_addr_rd,
        ka_l,
        ka_r,
        ka_lv,
        ka_rv,
    );
    let s5 = spec_with_pc(spec_set_rd(s4, db.k_addr_rd.id, k_addr), pc + 12);

    let k_bits = (view.k_bits)(k_idx);
    let kw = k_bits * 65536;
    lemma_step_ld_bf16(
        lines,
        ctx,
        init,
        k0 + 7,
        s5,
        v4,
        ev4,
        db.k_f,
        db.k_tmp_h,
        db.k_addr_rd,
        k_addr,
    );
    let s6 = spec_with_pc(
        ThreadState {
            h: s5.h.update(db.k_tmp_h.id as int, Some(k_bits)),
            f: s5.f.update(db.k_f.id as int, Some(kw)),
            ..s5
        },
        pc + 13,
    );
    let v6 = write_ideal_reg(v4, db.k_f, None);
    let ev6 = ev4.push(
        MemoryEvent {
            step_index: k0 + 7,
            pc: pc + 12,
            is_write: false,
            addr: k_addr,
            width: 2,
            bytes: seq![view.mem[k_addr] % 256, view.mem[k_addr + 1] % 256],
        },
    );
    assert(view.all_reads_valid(ev6)) by {
        assert(view.read_event_valid(ev6.last()));
    }
    (s6, v6, ev6)
}

proof fn lemma_dot_inner_iter(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    view: ThreadMemView,
    db: DotBlock,
    mask_kind: MaskKind,
    q_row: int,
    k_row: int,
    d: int,
    k0: nat,
    pre: ThreadState,
    v0: IdealValues,
    ev0: Seq<MemoryEvent>,
) -> (out: (ThreadState, IdealValues, Seq<MemoryEvent>))
    requires
        spec_labels_unique(lines),
        db.valid_in(lines, mask_kind),
        view.valid(),
        0 <= q_row < (view.batch_prod * view.heads * view.seq_len) as int,
        0 <= k_row < (view.batch_prod * view.kv_heads * view.seq_len) as int,
        0 <= d < 128,
        spec_state_well_formed(pre),
        pre.pc == db.start_pc as nat + 5,
        pre.mem == view.mem,
        v0.words == Map::<int, Cut>::empty(),
        db.d_r.id < pre.r.len() && db.width_r.id < pre.r.len(),
        db.q_row_rd.id < pre.rd.len() && db.k_row_rd.id < pre.rd.len() && db.off_rd.id
            < pre.rd.len() && db.q_addr_rd.id < pre.rd.len() && db.k_addr_rd.id < pre.rd.len(),
        db.dot_f.id < pre.f.len() && db.q_f.id < pre.f.len() && db.k_f.id < pre.f.len(),
        db.q_tmp_h.id < pre.h.len() && db.k_tmp_h.id < pre.h.len(),
        db.loop_p.id < pre.p.len(),
        pre.r[db.d_r.id as int] == Some(d),
        pre.r[db.width_r.id as int] == Some(128),
        pre.rd[db.q_row_rd.id as int] == Some(view.q_base + 2 * (q_row * 128)),
        pre.rd[db.k_row_rd.id as int] == Some(view.k_base + 2 * (k_row * 128)),
        pre.f[db.dot_f.id as int] == Some(view.dot_history(ctx.target_arch, q_row, k_row)[d]),
        ideal_reg(pre, v0, db.dot_f) == Some(Cut::point(view.factors(q_row, k_row).prefix(0, d).x)),
        next_prefix(lines, ctx, init, k0, pre),
        ideal_after(lines, ctx, init, k0) == Some(v0),
        spec_collect_trace_events(lines, ctx, init, k0) == ev0,
        view.all_reads_valid(ev0),
    ensures
        ({
            let (end, vend, evend) = out;
            let h = view.dot_history(ctx.target_arch, q_row, k_row);
            &&& next_prefix(lines, ctx, init, k0 + 11, end)
            &&& spec_trace_state_after(lines, ctx, init, k0 + 11) == end
            &&& ideal_after(lines, ctx, init, k0 + 11) == Some(vend)
            &&& spec_collect_trace_events(lines, ctx, init, k0 + 11) == evend
            &&& spec_state_well_formed(end)
            &&& end.pc == db.start_pc as nat + 5
            &&& end.mem == view.mem && end.h.len() == pre.h.len()
            &&& vend.words == Map::<int, Cut>::empty()
            &&& end.r.len() == pre.r.len() && end.rd.len() == pre.rd.len() && end.f.len()
                == pre.f.len() && end.p.len() == pre.p.len()
            &&& end.r[db.d_r.id as int] == Some(d + 1)
            &&& end.f[db.dot_f.id as int] == Some(h[d + 1])
            &&& ideal_reg(end, vend, db.dot_f) == Some(
                Cut::point(view.factors(q_row, k_row).prefix(0, d + 1).x),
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
            &&& view.all_reads_valid(evend)
        }),
{
    hide(spec_labels_unique);
    hide(spec_step);
    hide(spec_trace_state_after);
    hide(spec_collect_trace_events);
    hide(ideal_after);
    hide(next_prefix);
    hide(ThreadMemView::valid);
    hide(spec_mem_well_formed);
    let arch = ctx.target_arch;
    let xs = view.factors(q_row, k_row);
    let w = view.operands(q_row, k_row);
    let h = view.dot_history(arch, q_row, k_row);
    lemma_canonical_dot_score(view, arch, q_row, k_row);
    lemma_history_prefix(w, arch, 128, h, d);
    hw_ip_proof::lemma_prefix(arch, w, xs, 0, d, h.take(d + 1));
    let next_w = hw_ip_proof::lemma_next(arch, w, xs, 0, d, h[d]);
    assert(h[d + 1] == next_w);

    let (s6, v6, ev6) = lemma_dot_inner_loads(
        lines,
        ctx,
        init,
        view,
        db,
        mask_kind,
        q_row,
        k_row,
        d,
        k0,
        pre,
        v0,
        ev0,
    );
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

    let fma_inst = lines[pc as int + 13]->Inst_inst;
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
    let v7 = write_ideal_reg(v6, db.dot_f, Some(next_cut));
    lemma_step_scalar_arith(
        lines,
        ctx,
        init,
        k0 + 8,
        s6,
        v6,
        ev6,
        fma_inst,
        db.dot_f,
        fma_res,
        next_cut,
    );
    let w7 = spec_scalar_word(fma_inst, ctx, s6)->Ok_0;
    assert(w7 == next_w);
    let s7 = spec_with_pc(
        ThreadState {
            scalar_ordinal: s6.scalar_ordinal + 1,
            ..spec_set_f(s6, db.dot_f.id, next_w)
        },
        pc + 14,
    );

    lemma_latch_back(lines, ctx, cl, init, k0 + 9, s7, v7, ev6, d, 128);
    let s8 = spec_with_pc(spec_set_r(s7, db.d_r.id, d + 1), pc + 5);
    assert forall|id: u32| !db.clobbers_f(id) implies #[trigger] v7.regs.get(id) == v0.regs.get(
        id,
    ) by {
        assert(v6.regs.get(id) == v0.regs.get(id));
    }
    (s8, v7, ev6)
}

pub(super) proof fn lemma_dot_inner_loop(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    view: ThreadMemView,
    db: DotBlock,
    mask_kind: MaskKind,
    q_row: int,
    k_row: int,
    d: int,
    k0: nat,
    pre: ThreadState,
    v0: IdealValues,
    ev0: Seq<MemoryEvent>,
) -> (out: (ThreadState, IdealValues, Seq<MemoryEvent>))
    requires
        spec_labels_unique(lines),
        db.valid_in(lines, mask_kind),
        view.valid(),
        0 <= q_row < (view.batch_prod * view.heads * view.seq_len) as int,
        0 <= k_row < (view.batch_prod * view.kv_heads * view.seq_len) as int,
        0 <= d <= 128,
        spec_state_well_formed(pre),
        pre.pc == db.start_pc as nat + 5,
        pre.mem == view.mem,
        v0.words == Map::<int, Cut>::empty(),
        db.d_r.id < pre.r.len() && db.width_r.id < pre.r.len(),
        db.q_row_rd.id < pre.rd.len() && db.k_row_rd.id < pre.rd.len() && db.off_rd.id
            < pre.rd.len() && db.q_addr_rd.id < pre.rd.len() && db.k_addr_rd.id < pre.rd.len(),
        db.dot_f.id < pre.f.len() && db.q_f.id < pre.f.len() && db.k_f.id < pre.f.len(),
        db.q_tmp_h.id < pre.h.len() && db.k_tmp_h.id < pre.h.len(),
        db.loop_p.id < pre.p.len(),
        pre.r[db.d_r.id as int] == Some(0),
        pre.r[db.width_r.id as int] == Some(128),
        pre.rd[db.q_row_rd.id as int] == Some(view.q_base + 2 * (q_row * 128)),
        pre.rd[db.k_row_rd.id as int] == Some(view.k_base + 2 * (k_row * 128)),
        pre.f[db.dot_f.id as int] == Some(0),
        ideal_reg(pre, v0, db.dot_f) == Some(Cut::point(0real)),
        next_prefix(lines, ctx, init, k0, pre),
        spec_trace_state_after(lines, ctx, init, k0) == pre,
        ideal_after(lines, ctx, init, k0) == Some(v0),
        spec_collect_trace_events(lines, ctx, init, k0) == ev0,
        view.all_reads_valid(ev0),
    ensures
        ({
            let (end, vend, evend) = out;
            let h = view.dot_history(ctx.target_arch, q_row, k_row);
            let k_end = k0 + (11 * d) as nat;
            &&& next_prefix(lines, ctx, init, k_end, end)
            &&& spec_trace_state_after(lines, ctx, init, k_end) == end
            &&& ideal_after(lines, ctx, init, k_end) == Some(vend)
            &&& spec_collect_trace_events(lines, ctx, init, k_end) == evend
            &&& spec_state_well_formed(end)
            &&& end.pc == db.start_pc as nat + 5
            &&& end.mem == view.mem && end.h.len() == pre.h.len()
            &&& vend.words == Map::<int, Cut>::empty()
            &&& end.r.len() == pre.r.len() && end.rd.len() == pre.rd.len() && end.f.len()
                == pre.f.len() && end.p.len() == pre.p.len()
            &&& end.r[db.d_r.id as int] == Some(d)
            &&& end.f[db.dot_f.id as int] == Some(h[d])
            &&& ideal_reg(end, vend, db.dot_f) == Some(
                Cut::point(view.factors(q_row, k_row).prefix(0, d).x),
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
            &&& view.all_reads_valid(evend)
        }),
    decreases d,
{
    hide(spec_labels_unique);
    hide(spec_step);
    hide(spec_trace_state_after);
    hide(spec_collect_trace_events);
    hide(ideal_after);
    hide(next_prefix);
    if d == 0 {
        lemma_canonical_dot_score(view, ctx.target_arch, q_row, k_row);
        lemma_history_prefix(
            view.operands(q_row, k_row),
            ctx.target_arch,
            128,
            view.dot_history(ctx.target_arch, q_row, k_row),
            0,
        );
        (pre, v0, ev0)
    } else {
        let (mid, vmid, evmid) = lemma_dot_inner_loop(
            lines,
            ctx,
            init,
            view,
            db,
            mask_kind,
            q_row,
            k_row,
            d - 1,
            k0,
            pre,
            v0,
            ev0,
        );
        lemma_dot_inner_iter(
            lines,
            ctx,
            init,
            view,
            db,
            mask_kind,
            q_row,
            k_row,
            d - 1,
            k0 + (11 * (d - 1)) as nat,
            mid,
            vmid,
            evmid,
        )
    }
}

} // verus!
