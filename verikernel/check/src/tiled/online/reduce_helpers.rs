//! Shared byte-span, coordinate/offset inverse, pointwise `thread_run_ok`
//! projections, and `ThreadMemView` <-> `row_samples` alignment lemmas used by
//! `reduce_grid`, `reduce_return`, and `reduce_return_static`.
use super::dot_match::*;
use super::err::*;
use super::loop_max::*;
use super::prologue_sym::*;
use super::reduce_grid::*;
use super::single_pass::*;
use super::single_pass_match::SinglePassProg;
use super::spec::*;
use super::spec_eval::*;
use super::spec_types::*;
use super::two_pass::*;
use crate::model_proofs::hardware::scalar::*;
use crate::tiled::contraction_eval::*;
use verikernel_model::effects::element;
use verikernel_model::effects::*;
use verikernel_model::global_effects::*;
use verikernel_model::ideal::*;
use verikernel_model::interference::*;
use verikernel_model::ir::*;
use verikernel_model::launch::CoreLaunch;
use verikernel_model::machine::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::{general, *};
use verimath_check::verigraph::lemmas::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::{Access, Mode, OpSpec, Storage, TolerancePolicy};
use verimath_model::CoreDy;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

pub(super) proof fn lemma_load_eq_on_span(
    d: Storage,
    m1: Map<int, int>,
    m2: Map<int, int>,
    addr: int,
)
    requires
        element::transferable(d),
        m1.dom().contains(addr) && m1[addr] == m2[addr],
        m1.dom().contains(addr + 1) && m1[addr + 1] == m2[addr + 1],
        element::width(d) == 4 ==> m1.dom().contains(addr + 2) && m1[addr + 2] == m2[addr + 2]
            && m1.dom().contains(addr + 3) && m1[addr + 3] == m2[addr + 3],
    ensures
        spec_bytes_initialized(m1, addr, element::width(d)),
        element::load(d, m1, addr) == element::load(d, m2, addr),
{
    reveal_with_fuel(spec_bytes_initialized, 5);
}

/// Arbitrary-rank inverse of `coord(sh, idx)`: `offset(sh, coord(sh, idx)) == idx`,
/// and for 1D shapes `coord(sh, idx) =~= seq![idx]`.
pub(super) proof fn lemma_offset_of_coord(sh: Shape, idx: int)
    requires
        sh.len() >= 1,
        positive(sh),
        0 <= idx < size(sh) as int,
    ensures
        inside(sh, coord(sh, idx)),
        offset(sh, coord(sh, idx)) == idx,
        sh.len() == 1 ==> coord(sh, idx) =~= seq![idx],
    decreases sh.len(),
{
    lemma_coord_inside(sh, idx);
    let cs = coord(sh, idx);
    lemma_horner_eq_offset(sh, cs);
    if sh.len() == 1 {
        assert(sh[0] > 0);
        assert(sh.skip(1) =~= Seq::<int>::empty());
        reveal_with_fuel(size, 2);
        assert(size(sh.skip(1)) == 1);
        assert(size(sh) == (sh[0] as nat) * size(sh.skip(1)));
        assert((sh[0] as nat) * 1nat == sh[0] as nat);
        assert(size(sh) == sh[0] as nat);
        lemma_div_basics(idx);
        lemma_small_mod(idx as nat, sh[0] as nat);
        assert(cs =~= seq![idx]);
        assert(horner_flat(sh, cs) == idx);
    } else {
        lemma_coord_drop_last(sh, idx);
        lemma_size_drop_last(sh);
        let dsh = sh.drop_last();
        let last = sh.last();
        lemma_fundamental_div_mod(idx, last);
        lemma_mod_bound(idx, last);
        assert(0 <= idx / last < size(dsh) as int) by (nonlinear_arith)
            requires
                0 <= idx < (size(dsh) as int) * last,
                last > 0,
                idx == last * (idx / last) + idx % last,
                0 <= idx % last < last,
        ;
        lemma_offset_of_coord(dsh, idx / last);
        lemma_horner_eq_offset(dsh, cs.drop_last());
        assert(horner_flat(sh, cs) == horner_flat(dsh, cs.drop_last()) * last + cs.last());
        assert((idx / last) * last + idx % last == idx) by (nonlinear_arith)
            requires
                idx == last * (idx / last) + idx % last,
        ;
    }
}

proof fn lemma_flat_dot_eq_view_dot(
    inp: &InputState,
    q_buf: int,
    k_buf: int,
    q_sh: Shape,
    k_sh: Shape,
    view: ThreadMemView,
    q_row: int,
    k_row: int,
    d_end: nat,
)
    requires
        forall|d: int|
            0 <= d < d_end ==> #[trigger] (view.q_bits)(q_row * 128 + d) == old_bits(
                inp,
                q_buf,
                coord(q_sh, q_row * 128 + d),
            ) && (view.k_bits)(k_row * 128 + d) == old_bits(
                inp,
                k_buf,
                coord(k_sh, k_row * 128 + d),
            ),
    ensures
        flat_dot_real(inp, q_buf, k_buf, q_sh, k_sh, q_row, k_row, d_end) == view.factors(
            q_row,
            k_row,
        ).prefix(0, d_end as int).x,
    decreases d_end,
{
    if d_end > 0 {
        lemma_flat_dot_eq_view_dot(
            inp,
            q_buf,
            k_buf,
            q_sh,
            k_sh,
            view,
            q_row,
            k_row,
            (d_end - 1) as nat,
        );
    }
}

pub(super) proof fn lemma_view_matches_row_samples(
    s: &OpSpec,
    sp: &OnlineReduceSpec,
    inp: &InputState,
    base: ThreadContext,
    mem: Map<int, int>,
    b_prod: nat,
    b_flat: int,
    head: int,
    i: int,
    comp: int,
)
    requires
        sp.valid(s),
        input_valid(s, inp),
        0 <= b_flat < b_prod as int,
        0 <= head < sp.heads as int,
        0 <= i < sp.seq_dim.eval(inp),
        0 <= comp < 128,
        size(buffer_shape(s, inp, sp.v_buf as int)) == b_prod * (sp.kv_heads as nat) * (
        sp.seq_dim.eval(inp) as nat) * 128,
    ensures
        ({
            let view = build_view(s, sp, inp, base, mem, b_prod);
            let seq_len = sp.seq_dim.eval(inp);
            let q_row = (b_flat * (sp.heads as int) + head) * seq_len + i;
            let kv_head = b_flat * (sp.kv_heads as int) + head / (sp.per_group as int);
            view_samples(view, q_row, kv_head, sp.mask, i, comp) == row_samples(
                s,
                inp,
                sp,
                b_flat,
                head,
                i,
                comp,
            )
        }),
{
    reveal(OnlineReduceSpec::valid);
    reveal(view_samples);
    let view = build_view(s, sp, inp, base, mem, b_prod);
    let seq_len = sp.seq_dim.eval(inp);
    let q_sh = buffer_shape(s, inp, sp.q_buf as int);
    let k_sh = buffer_shape(s, inp, sp.k_buf as int);
    let v_sh = buffer_shape(s, inp, sp.v_buf as int);
    let q_row = (b_flat * (sp.heads as int) + head) * seq_len + i;
    let group = head / (sp.per_group as int);
    let kv_head = b_flat * (sp.kv_heads as int) + group;
    let vs = view_samples(view, q_row, kv_head, sp.mask, i, comp);
    let rs = row_samples(s, inp, sp, b_flat, head, i, comp);
    assert(vs.scores =~= rs.scores) by {
        assert forall|j: int| 0 <= j < seq_len implies vs.scores[j] == rs.scores[j] by {
            let k_row = kv_head * seq_len + j;
            lemma_flat_dot_eq_view_dot(
                inp,
                sp.q_buf as int,
                sp.k_buf as int,
                q_sh,
                k_sh,
                view,
                q_row,
                k_row,
                128,
            );
        }
    }
    assert(vs.active =~= rs.active);
    assert(vs.values =~= rs.values) by {
        assert(buffer_input_ok(s, inp, sp.v_buf as int));
        assert(positive(v_sh));
        lemma_fundamental_div_mod(head, sp.per_group as int);
        lemma_mod_bound(head, sp.per_group as int);
        assert(0 <= group < sp.kv_heads as int) by (nonlinear_arith)
            requires
                0 <= head < sp.heads as int,
                sp.heads as int == (sp.kv_heads as int) * (sp.per_group as int),
                sp.per_group > 0,
                head == (sp.per_group as int) * group + head % (sp.per_group as int),
                0 <= head % (sp.per_group as int) < sp.per_group as int,
        ;
        assert forall|j: int| 0 <= j < seq_len implies vs.values[j] == rs.values[j] by {
            let k_row = kv_head * seq_len + j;
            let idx = k_row * 128 + comp;
            assert(0 <= idx < size(v_sh) as int) by (nonlinear_arith)
                requires
                    0 <= b_flat < b_prod as int,
                    0 <= group < sp.kv_heads as int,
                    0 <= j < seq_len,
                    0 <= comp < 128,
                    kv_head == b_flat * (sp.kv_heads as int) + group,
                    k_row == kv_head * seq_len + j,
                    idx == k_row * 128 + comp,
                    size(v_sh) == b_prod * (sp.kv_heads as nat) * (seq_len as nat) * 128,
            ;
            lemma_coord_inside(v_sh, idx);
            let bits = (view.v_bits)(idx);
            assert(tensor_bits(inp, sp.v_buf as int, coord(v_sh, idx)) == bits);
            assert(Storage::Bf16.finite(bits));
            lemma_widen_value(bits);
        }
    }
}

/// Pointwise extraction of termination + ideal-fold existence from `thread_run_ok`.
pub(super) proof fn lemma_thread_run_outcome(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    view: ThreadMemView,
    mask: MaskKind,
    abs_tol: CoreDy,
    q_row: int,
    kv_head: int,
    i_val: int,
    comp: int,
    n: nat,
)
    requires
        thread_run_ok(lines, ctx, init, view, mask, abs_tol, q_row, kv_head, i_val, comp, n),
    ensures
        spec_trace_ends(
            lines,
            ctx,
            init,
            n,
            StepOutcome::Terminated(spec_trace_state_after(lines, ctx, init, n)),
        ),
        ideal_after(lines, ctx, init, n) is Some,
{
    reveal(thread_run_ok);
}

/// Pointwise extraction of read/write event structure from `thread_run_ok`
/// without exposing `Cut`, `fold`, or `OpSpec` into grid-level quantifiers.
pub(super) proof fn lemma_thread_run_events(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    view: ThreadMemView,
    mask: MaskKind,
    abs_tol: CoreDy,
    q_row: int,
    kv_head: int,
    i_val: int,
    comp: int,
    n: nat,
)
    requires
        thread_run_ok(lines, ctx, init, view, mask, abs_tol, q_row, kv_head, i_val, comp, n),
    ensures
        ({
            let out_w = element::width(view.out_dtype) as int;
            let out_addr = view.out_base + out_w * (q_row * 128 + comp);
            let end = spec_trace_state_after(lines, ctx, init, n);
            let ev = spec_collect_trace_events(lines, ctx, init, n);
            &&& ev.len() >= 1
            &&& view.all_reads_valid(ev.drop_last())
            &&& ev.last().is_write && ev.last().addr == out_addr && ev.last().width == out_w
            &&& ev.last().bytes.len() == out_w
            &&& (forall|k: int| 0 <= k < out_w ==> ev.last().bytes[k] == end.mem[out_addr + k])
        }),
{
    reveal(thread_run_ok);
}

/// Pointwise extraction of output ideal word and value bound from `thread_run_ok`.
pub(super) proof fn lemma_thread_run_values(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    view: ThreadMemView,
    mask: MaskKind,
    abs_tol: CoreDy,
    q_row: int,
    kv_head: int,
    i_val: int,
    comp: int,
    n: nat,
)
    requires
        thread_run_ok(lines, ctx, init, view, mask, abs_tol, q_row, kv_head, i_val, comp, n),
    ensures
        ({
            let out_w = element::width(view.out_dtype) as int;
            let out_addr = view.out_base + out_w * (q_row * 128 + comp);
            let end = spec_trace_state_after(lines, ctx, init, n);
            let u = ideal_after(lines, ctx, init, n);
            let xs = view_samples(view, q_row, kv_head, mask, i_val, comp);
            let exact0 = xs.fold(0, view.seq_len as int, Cut::point(0real));
            let y = exact0.numerator.div(exact0.mass);
            let out_bits = element::load(view.out_dtype, end.mem, out_addr);
            &&& u is Some
            &&& u->Some_0.words == Map::<int, Cut>::empty().insert(out_addr, y)
            &&& exact0.normalized() == Some(y)
            &&& y.wf()
            &&& view.out_dtype.finite(out_bits)
            &&& Cut::point(view.out_dtype.decode(out_bits)).sub(y).abs().le(
                Cut::point(real_dy(abs_tol)),
            )
        }),
{
    reveal(thread_run_ok);
}

/// Single-thread dispatch wrapper keeping `OnlineProg::valid_for` out of grid `forall|t|`.
pub(super) proof fn lemma_run_one_thread(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    view: ThreadMemView,
    prog: &OnlineProg,
    env: PrologueEnv,
    p: &KernelProgram,
    mask: MaskKind,
    s_max: u32,
    seq_mult: u64,
    abs_tol: CoreDy,
)
    requires
        spec_labels_unique(lines),
        view.valid(),
        env.matches_view(view, ctx),
        mask.well_formed(),
        seq_mult > 0 && (view.seq_len as int) % (seq_mult as int) == 0,
        0 < view.seq_len as int <= s_max as int <= 65536,
        real_dy(online_budget_dy(s_max, prog.t_max(), view.out_dtype)) <= real_dy(abs_tol),
        spec_state_well_formed(init),
        init.pc == 0 && init.mem == view.mem,
        init.r.len() == p.reg_r_count as nat && init.rd.len() == p.reg_rd_count as nat
            && init.f.len() == p.reg_f_count as nat && init.h.len() == p.reg_h_count as nat
            && init.p.len() == p.reg_p_count as nat,
        prog.valid_for(env, lines, mask, s_max, seq_mult, p),
    ensures
        ({
            let (b, h, i, comp) = env.layout.thread_coords_tuple(view, ctx);
            let q_row = (b * (view.heads as int) + h) * (view.seq_len as int) + i;
            let kv_head = b * (view.kv_heads as int) + h / (view.per_group as int);
            exists|n: nat| #[trigger]
                thread_run_ok(lines, ctx, init, view, mask, abs_tol, q_row, kv_head, i, comp, n)
        }),
{
    hide(SinglePassProg::valid_in);
    hide(TwoPassProg::valid_in);
    hide(PrologueEnv::matches_view);
    reveal(OnlineProg::valid_for);
    match *prog {
        OnlineProg::Single(ref spr) => {
            let _n = lemma_exec_single_pass(
                lines,
                ctx,
                init,
                view,
                spr,
                mask,
                s_max,
                seq_mult,
                abs_tol,
            );
        },
        OnlineProg::Two(ref tpr) => {
            let _n = lemma_exec_two_pass(lines, ctx, init, view, tpr, mask, s_max, abs_tol);
        },
    }
}

/// Extract non-quantified scalar facts from `sp.valid(s)` so grid-level lemmas
/// can keep `OnlineReduceSpec::valid` hidden.
pub(super) proof fn lemma_spec_basic_facts(s: &OpSpec, sp: &OnlineReduceSpec, inp: &InputState)
    requires
        sp.valid(s),
        input_valid(s, inp),
    ensures
        s.numerics.mode == Mode::ExactAlgebraic,
        s.math.outputs@.len() == 1 && s.math.outputs@[0].target == sp.out_buf
            && s.math.outputs@[0].body == sp.root,
        (sp.out_dtype is Bf16 || sp.out_dtype is F32),
        sp.mask.well_formed(),
        sp.heads > 0 && sp.kv_heads > 0 && sp.per_group > 0,
        sp.heads as int == (sp.kv_heads as int) * (sp.per_group as int),
        sp.seq_dim.multiple() > 0 && sp.seq_dim.eval(inp) > 0,
        sp.seq_dim.eval(inp) % (sp.seq_dim.multiple() as int) == 0,
        (sp.q_buf as int) < s.domain.buffers@.len(),
        (sp.k_buf as int) < s.domain.buffers@.len(),
        (sp.v_buf as int) < s.domain.buffers@.len(),
        (sp.out_buf as int) < s.domain.buffers@.len(),
        sp.out_buf != sp.q_buf && sp.out_buf != sp.k_buf && sp.out_buf != sp.v_buf,
        buffer_dtype_at(s, sp.q_buf as int) == Storage::Bf16,
        buffer_dtype_at(s, sp.k_buf as int) == Storage::Bf16,
        buffer_dtype_at(s, sp.v_buf as int) == Storage::Bf16,
        buffer_dtype_at(s, sp.out_buf as int) == sp.out_dtype,
        access_at(s, sp.out_buf as int) == Some(Access::Out),
        !null_slot_protected_at(s, sp.out_buf as int),
        forall|pos: Shape| !#[trigger] protected_location(s, sp.out_buf as int, pos),
        forall|bi: int|
            0 <= bi < s.domain.buffers@.len() && bi != sp.out_buf as int ==> (#[trigger] access_at(
                s,
                bi,
            )) == Some(Access::In) && readable_buffer(s, bi) && (forall|pos: Shape| #[trigger]
                protected_location(s, bi, pos)),
        resolved_policy(s, sp.out_buf as int) == Some(
            TolerancePolicy::Bounded { abs_tol: sp.abs_tol, rel_tol: sp.rel_tol, scale: sp.scale },
        ),
        real_dy(sp.abs_tol) >= 0real && real_dy(sp.rel_tol) >= 0real,
        acc_dtype_ok(Storage::F32, s.numerics.min_acc_dtype),
{
    reveal(OnlineReduceSpec::valid);
    assert(acc_dtype_ok(Storage::F32, s.numerics.min_acc_dtype)) by {
        reveal(spec_valid);
        assert(s.numerics.min_acc_dtype.is_acc_float());
    }
}

/// Pointwise extraction of `eval_expr` equivalence on one output coordinate `pos`
/// so image proofs can keep `OnlineReduceSpec::valid` hidden.
pub(super) proof fn lemma_out_expr_eval_at(
    s: &OpSpec,
    sp: &OnlineReduceSpec,
    inp: &InputState,
    pos: Shape,
)
    requires
        sp.valid(s),
        input_valid(s, inp),
        inside(buffer_shape(s, inp, sp.out_buf as int), pos),
    ensures
        ({
            let (bf, h, i, comp) = split_out_coord(sp, inp, pos);
            let xs = row_samples(s, inp, sp, bf, h, i, comp);
            let exact0 = xs.fold(0, sp.seq_dim.eval(inp), Cut::point(0real));
            let y = exact0.numerator.div(exact0.mass);
            let ev = eval_expr(s, inp, pos, Seq::empty(), &sp.root);
            &&& ev == out_expr_eval(s, inp, pos)
            &&& exact0.normalized() == Some(y)
            &&& y.wf() && y.abs().le(Cut::point(1real))
            &&& verimath_model::opspec::expr::weighted::denotes(ev, y)
            &&& verimath_model::opspec::value::reference_value_defined(sp.out_dtype, ev)
        }),
{
    reveal(OnlineReduceSpec::valid);
}

proof fn lemma_offset_lt_size(sh: Shape, p: Shape)
    requires
        inside(sh, p),
    ensures
        0 <= offset(sh, p) < size(sh) as int,
    decreases sh.len(),
{
    if sh.len() > 0 {
        let s1 = sh.skip(1);
        let p1 = p.skip(1);
        assert(inside(s1, p1));
        lemma_offset_lt_size(s1, p1);
        let sz1 = size(s1) as int;
        let off1 = offset(s1, p1);
        assert(0 <= p[0] * sz1 + off1 < sh[0] * sz1) by (nonlinear_arith)
            requires
                0 <= p[0] < sh[0],
                0 <= off1 < sz1,
        ;
    }
}

/// Pointwise extraction of input-buffer disjointness from `out_buf` and initial
/// memory load for one non-output cell `(bi, pos)`, keeping `general::binding`
/// opaque inside `lemma_general_effects`.
#[verifier::rlimit(80)]
pub(super) proof fn lemma_general_input_cell_disjoint(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    base: ThreadContext,
    mem: Map<int, int>,
    sp: &OnlineReduceSpec,
    bi: u32,
    pos: Shape,
)
    requires
        sp.valid(s),
        general::binding(s, l, inp, base, mem),
        (bi as int) < s.domain.buffers@.len(),
        bi != sp.out_buf,
        inside(buffer_shape(s, inp, bi as int), pos),
    ensures
        ({
            let d = buffer_dtype_at(s, bi as int);
            let dw = element::width(d) as int;
            let a0 = general::cell_address(s, inp, base, bi, pos);
            let out_w = element::width(sp.out_dtype) as int;
            let out_base = base.params_u64[sp.out_buf] as int;
            let out_end = out_base + out_w * (size(buffer_shape(s, inp, sp.out_buf as int)) as int);
            &&& element::transferable(d)
            &&& (bi == sp.q_buf || bi == sp.k_buf || bi == sp.v_buf ==> d is Bf16)
            &&& (a0 + dw <= out_base || out_end <= a0)
            &&& spec_bytes_initialized(mem, a0, dw as nat)
            &&& element::load(d, mem, a0) == old_bits(inp, bi as int, pos)
            &&& (forall|k: int| 0 <= k < dw ==> #[trigger] mem.dom().contains(a0 + k))
            &&& (element::integer(d) ==> forall|
                gc: OnlineGridCtx,
                ns: Seq<nat>,
                after: Map<int, int>,
                a: int,
            |
                #![trigger grid_completion(gc.mem, after, gc.traces(ns)), after.dom().contains(a)]
                #![trigger grid_completion(gc.mem, after, gc.traces(ns)), after[a]]
                a0 <= a < a0 + dw && gc.mem == mem && ns.len() == gc.ctxs().len()
                    && grid_completion(gc.mem, after, gc.traces(ns)) && gc.all_threads_ok(ns)
                    && gc.view().out_base == out_base && gc.view().out_dtype == sp.out_dtype
                    && gc.view().q_elems() == size(buffer_shape(s, inp, sp.out_buf as int)) && (
                forall|t: int|
                    0 <= t < gc.ctxs().len() ==> {
                        let v = gc.view();
                        let (b, h, i, c) = gc.env.layout.thread_coords_tuple(
                            v,
                            #[trigger] gc.ctxs()[t],
                        );
                        0 <= b < v.batch_prod && 0 <= h < v.heads && 0 <= i < v.seq_len && 0 <= c
                            < 128
                    }) ==> after.dom().contains(a) && after[a] == mem[a])
        }),
{
    reveal(OnlineReduceSpec::valid);
    reveal(general::binding);
    assert(general::buffer_interval(s, l, inp, base, bi));
    assert(general::buffer_interval(s, l, inp, base, sp.out_buf));
    let d = buffer_dtype_at(s, bi as int);
    let dw = element::width(d) as int;
    let a0 = general::cell_address(s, inp, base, bi, pos);
    let sh = buffer_shape(s, inp, bi as int);
    let o_sh = buffer_shape(s, inp, sp.out_buf as int);
    let out_w = element::width(sp.out_dtype) as int;
    let out_base = base.params_u64[sp.out_buf] as int;
    let out_end = out_base + out_w * (size(o_sh) as int);
    let _ = (base.params_u64[bi], base.params_u64[sp.out_buf]);
    assert(general::cell(s, inp, bi, pos));
    assert(readable_buffer(s, bi as int));
    lemma_offset_lt_size(sh, pos);
    assert(dw == (if d is Bf16 {
        2int
    } else {
        4int
    }));
    assert(out_w == (if sp.out_dtype is Bf16 {
        2int
    } else {
        4int
    }));
    assert(general::buffer_end(s, inp, base, sp.out_buf) == out_end);
    let off = offset(sh, pos);
    assert(base.params_u64[bi] as int <= a0 && a0 + dw <= general::buffer_end(s, inp, base, bi))
        by (nonlinear_arith)
        requires
            0 <= off < size(sh) as int,
            dw > 0,
            a0 == base.params_u64[bi] as int + dw * off,
            general::buffer_end(s, inp, base, bi) == base.params_u64[bi] as int + dw * (size(
                sh,
            ) as int),
    ;
    reveal_with_fuel(spec_bytes_initialized, 5);
    assert(mem.dom().contains(a0) && mem.dom().contains(a0 + 1));
    if dw == 4 {
        assert(mem.dom().contains(a0 + 2) && mem.dom().contains(a0 + 3));
    }
    assert(forall|k: int| 0 <= k < dw ==> #[trigger] mem.dom().contains(a0 + k));
    assert(a0 + dw <= out_base || out_end <= a0);
    assert(o_sh == buffer_shape(s, inp, sp.out_buf as int));
    if element::integer(d) {
        // An extra integer input is outside the output span just like a floating input.
        // Every thread writes only its last event, within that span.
        assert forall|gc: OnlineGridCtx, ns: Seq<nat>, after: Map<int, int>, a: int|
            #![trigger grid_completion(gc.mem, after, gc.traces(ns)), after.dom().contains(a)]
            #![trigger grid_completion(gc.mem, after, gc.traces(ns)), after[a]]
            a0 <= a < a0 + dw && gc.mem == mem && ns.len() == gc.ctxs().len() && grid_completion(
                gc.mem,
                after,
                gc.traces(ns),
            ) && gc.all_threads_ok(ns) && gc.view().out_base == out_base && gc.view().out_dtype
                == sp.out_dtype && gc.view().q_elems() == size(
                buffer_shape(s, inp, sp.out_buf as int),
            ) && (forall|t: int|
                0 <= t < gc.ctxs().len() ==> {
                    let v = gc.view();
                    let (b, h, i, c) = gc.env.layout.thread_coords_tuple(
                        v,
                        #[trigger] gc.ctxs()[t],
                    );
                    0 <= b < v.batch_prod && 0 <= h < v.heads && 0 <= i < v.seq_len && 0 <= c < 128
                }) implies after.dom().contains(a) && after[a] == mem[a] by {
            let traces = gc.traces(ns);
            let v = gc.view();
            assert(grid_byte_effect(gc.mem, after, traces, a));
            assert forall|t: int| !#[trigger] thread_writes_byte(traces, t, a) by {
                if thread_writes_byte(traces, t, a) {
                    let m = choose|m: int|
                        occurrence(traces, t, m) && writes_byte(#[trigger] traces[t][m], a);
                    let (b, h, i, c) = gc.env.layout.thread_coords_tuple(v, gc.ctxs()[t]);
                    let row = (b * (v.heads as int) + h) * (v.seq_len as int) + i;
                    lemma_thread_run_events(
                        gc.lines(),
                        gc.ctxs()[t],
                        gc.init(),
                        v,
                        gc.sp.mask,
                        gc.sp.abs_tol,
                        row,
                        b * (v.kv_heads as int) + h / (v.per_group as int),
                        i,
                        c,
                        ns[t],
                    );
                    if m < traces[t].len() - 1 {
                        assert(v.read_event_valid(traces[t].drop_last()[m]));
                    }
                    assert(m == traces[t].len() - 1);
                    assert(0 <= row * 128 + c < v.q_elems()) by (nonlinear_arith)
                        requires
                            0 <= b < v.batch_prod,
                            0 <= h < v.heads,
                            0 <= i < v.seq_len,
                            0 <= c < 128,
                            row == (b * (v.heads as int) + h) * (v.seq_len as int) + i,
                            v.q_elems() == v.batch_prod * v.heads * v.seq_len * 128,
                    ;
                    assert(out_base <= a < out_end);
                }
            }
            assert(mem.dom().contains(a0 + (a - a0)));
            assert(byte_unchanged(gc.mem, after, a));
        }
    }
}

/// Pure byte-level load equality between `after` and one thread's final `end_mem`
/// over the span `[out_addr, out_addr + width(d))` written by `traces[t][m]`.
pub(super) proof fn lemma_cell_after_eq_end_mem(
    d: Storage,
    mem: Map<int, int>,
    after: Map<int, int>,
    traces: Seq<Seq<MemoryEvent>>,
    end_mem: Map<int, int>,
    t: int,
    m: int,
    out_addr: int,
)
    requires
        d is Bf16 || d is F32,
        grid_completion(mem, after, traces),
        0 <= t < traces.len(),
        traces[t].len() >= 1 && m == traces[t].len() - 1,
        traces[t][m].is_write && traces[t][m].addr == out_addr && traces[t][m].width
            == element::width(d) as int,
        traces[t][m].bytes.len() == element::width(d) as int,
        forall|k: int|
            0 <= k < element::width(d) as int ==> traces[t][m].bytes[k] == end_mem[out_addr + k],
    ensures
        spec_bytes_initialized(after, out_addr, element::width(d)),
        element::load(d, after, out_addr) == element::load(d, end_mem, out_addr),
{
    let out_w = element::width(d) as int;
    assert(out_w == (if d is Bf16 {
        2int
    } else {
        4int
    }));
    assert(occurrence(traces, t, m));
    assert(writes_byte(traces[t][m], out_addr) && thread_writes_byte(traces, t, out_addr)
        && latest_store(traces, t, m, out_addr) && grid_byte_effect(mem, after, traces, out_addr)
        && traces[t][m].bytes[0] == end_mem[out_addr]);
    assert(writes_byte(traces[t][m], out_addr + 1) && thread_writes_byte(traces, t, out_addr + 1)
        && latest_store(traces, t, m, out_addr + 1) && grid_byte_effect(
        mem,
        after,
        traces,
        out_addr + 1,
    ) && traces[t][m].bytes[1] == end_mem[out_addr + 1]);
    if d is F32 {
        assert(writes_byte(traces[t][m], out_addr + 2) && thread_writes_byte(
            traces,
            t,
            out_addr + 2,
        ) && latest_store(traces, t, m, out_addr + 2) && grid_byte_effect(
            mem,
            after,
            traces,
            out_addr + 2,
        ) && traces[t][m].bytes[2] == end_mem[out_addr + 2]);
        assert(writes_byte(traces[t][m], out_addr + 3) && thread_writes_byte(
            traces,
            t,
            out_addr + 3,
        ) && latest_store(traces, t, m, out_addr + 3) && grid_byte_effect(
            mem,
            after,
            traces,
            out_addr + 3,
        ) && traces[t][m].bytes[3] == end_mem[out_addr + 3]);
    }
    lemma_load_eq_on_span(d, after, end_mem, out_addr);
}

/// Pure constructor lemma for `ThreadMemView::valid`, isolated from `OpSpec` / `binding`.
pub(super) proof fn lemma_intro_view_valid(view: ThreadMemView)
    requires
        (view.out_dtype is Bf16 || view.out_dtype is F32),
        view.batch_prod > 0 && view.heads > 0 && view.kv_heads > 0 && view.per_group > 0,
        view.heads == view.kv_heads * view.per_group,
        0 < view.seq_len <= 65536,
        view.batch_prod * view.heads * view.seq_len <= 16_777_216,
        0 <= view.q_base && view.q_base % 2 == 0 && view.q_base + 2 * (view.q_elems() as int)
            <= 18446744073709551616,
        0 <= view.k_base && view.k_base % 2 == 0 && view.k_base + 2 * (view.kv_elems() as int)
            <= 18446744073709551616,
        0 <= view.v_base && view.v_base % 2 == 0 && view.v_base + 2 * (view.kv_elems() as int)
            <= 18446744073709551616,
        0 <= view.out_base && view.out_base % (element::width(view.out_dtype) as int) == 0
            && view.out_base + (element::width(view.out_dtype) as int) * (view.q_elems() as int)
            <= 18446744073709551616,
        spec_mem_well_formed(view.mem),
        forall|a: int|
            view.q_base <= a < view.q_base + 2 * (view.q_elems() as int) && (a - view.q_base) % 2
                == 0 ==> #[trigger] spec_bytes_initialized(view.mem, a, 2),
        forall|idx: int|
            0 <= idx < view.q_elems() as int ==> {
                let a = view.q_base + 2 * idx;
                let b = #[trigger] (view.q_bits)(idx);
                element::load(Storage::Bf16, view.mem, a) == b && Storage::Bf16.finite(b) && abs(
                    Storage::Bf16.decode(b),
                ) <= 1real
            },
        forall|a: int|
            view.k_base <= a < view.k_base + 2 * (view.kv_elems() as int) && (a - view.k_base) % 2
                == 0 ==> #[trigger] spec_bytes_initialized(view.mem, a, 2),
        forall|idx: int|
            0 <= idx < view.kv_elems() as int ==> {
                let a = view.k_base + 2 * idx;
                let b = #[trigger] (view.k_bits)(idx);
                element::load(Storage::Bf16, view.mem, a) == b && Storage::Bf16.finite(b) && abs(
                    Storage::Bf16.decode(b),
                ) <= 1real
            },
        forall|a: int|
            view.v_base <= a < view.v_base + 2 * (view.kv_elems() as int) && (a - view.v_base) % 2
                == 0 ==> #[trigger] spec_bytes_initialized(view.mem, a, 2),
        forall|idx: int|
            0 <= idx < view.kv_elems() as int ==> {
                let a = view.v_base + 2 * idx;
                let b = #[trigger] (view.v_bits)(idx);
                element::load(Storage::Bf16, view.mem, a) == b && Storage::Bf16.finite(b) && abs(
                    Storage::Bf16.decode(b),
                ) <= 1real
            },
    ensures
        view.valid(),
{
    reveal(ThreadMemView::valid);
}

} // verus!
