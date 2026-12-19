//! Ideal-image and write-effect proofs (`lemma_general_image`,
//! `lemma_general_effects`) for `!static_abi_launch`.
use super::dot_match::*;
use super::err::*;
use super::loop_max::*;
use super::prologue_sym::*;
use super::reduce_grid::*;
use super::reduce_helpers::*;
use super::spec::*;
use super::spec_eval::*;
use super::spec_types::*;
use crate::model_proofs::interference::*;
use crate::tiled::contraction_eval::*;
use verikernel_model::effects::element;
use verikernel_model::effects::*;
use verikernel_model::global_effects::*;
use verikernel_model::ideal::grid::*;
use verikernel_model::ideal::*;
use verikernel_model::interference::*;
use verikernel_model::ir::*;
use verikernel_model::launch::CoreLaunch;
use verikernel_model::machine::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::{general, *};
use verimath_model::analysis::Cut;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::{quantity, *};
use verimath_model::opspec::{Access, OpSpec, Storage};
use vstd::prelude::*;

verus! {

proof fn lemma_general_image_at_pos(
    s: &OpSpec,
    sp: &OnlineReduceSpec,
    inp: &InputState,
    base: ThreadContext,
    mem: Map<int, int>,
    lines: Seq<FlatPtxLine>,
    init: ThreadState,
    ctxs: Seq<ThreadContext>,
    ns: Seq<nat>,
    after: Map<int, int>,
    words: Map<int, Cut>,
    view: ThreadMemView,
    b_prod: nat,
    t: int,
    pos: Shape,
)
    requires
        sp.valid(s),
        input_valid(s, inp),
        view == build_view(s, sp, inp, base, mem, b_prod),
        ctxs.len() > 0 && ns.len() == ctxs.len() && 0 <= t < ctxs.len(),
        ctxs[0].params_u64 == base.params_u64 && ctxs[t].params_u64 == base.params_u64,
        base.params_u64.dom().contains(sp.out_buf),
        base.params_u64[sp.out_buf] as int % (element::width(sp.out_dtype) as int) == 0,
        init.mem == mem,
        grid_ideal_completion(lines, ctxs, init, ns, after, words),
        inside(buffer_shape(s, inp, sp.out_buf as int), pos),
        size(buffer_shape(s, inp, sp.v_buf as int)) == b_prod * (sp.kv_heads as nat) * (
        sp.seq_dim.eval(inp) as nat) * 128,
        ({
            let (bf, h, i, comp) = split_out_coord(sp, inp, pos);
            let q_row = (bf * (view.heads as int) + h) * (view.seq_len as int) + i;
            let kv_head = bf * (view.kv_heads as int) + h / (view.per_group as int);
            &&& 0 <= bf < b_prod as int && 0 <= h < sp.heads as int && 0 <= i < sp.seq_dim.eval(inp)
                && 0 <= comp < 128
            &&& offset(buffer_shape(s, inp, sp.out_buf as int), pos) == q_row * 128 + comp
            &&& thread_run_ok(
                lines,
                ctxs[t],
                init,
                view,
                sp.mask,
                sp.abs_tol,
                q_row,
                kv_head,
                i,
                comp,
                ns[t],
            )
        }),
    ensures
        ({
            let traces = isolated_traces(lines, ctxs, init, ns);
            let obs = general::observation(s, inp, ctxs[0], after, traces, Storage::F32);
            let ev = eval_expr(s, inp, pos, Seq::empty(), &sp.root);
            let out_addr = general::cell_address(s, inp, ctxs[0], sp.out_buf, pos);
            &&& reference_value_defined(sp.out_dtype, ev)
            &&& quantity::agrees(
                ev,
                ideal_cell(
                    ThreadState { mem: after, ..init },
                    IdealValues { words, ..empty_ideal() },
                    sp.out_dtype,
                    out_addr,
                ),
            )
            &&& output_value_ok(s, inp, &obs, sp.out_buf as int, pos, &sp.root)
        }),
{
    hide(spec_step);
    hide(spec_trace_state_after);
    hide(spec_collect_trace_events);
    hide(spec_trace_ends);
    hide(ideal_after);
    hide(OnlineReduceSpec::valid);
    hide(input_valid);
    hide(thread_run_ok);
    lemma_spec_basic_facts(s, sp, inp);
    let traces = isolated_traces(lines, ctxs, init, ns);
    let obs = general::observation(s, inp, ctxs[0], after, traces, Storage::F32);
    let out_w = element::width(sp.out_dtype) as int;
    let o_sh = buffer_shape(s, inp, sp.out_buf as int);
    let (bf, h, i, comp) = split_out_coord(sp, inp, pos);
    let q_row = (bf * (view.heads as int) + h) * (view.seq_len as int) + i;
    let kv_head = bf * (view.kv_heads as int) + h / (view.per_group as int);
    lemma_thread_run_events(
        lines,
        ctxs[t],
        init,
        view,
        sp.mask,
        sp.abs_tol,
        q_row,
        kv_head,
        i,
        comp,
        ns[t],
    );
    lemma_thread_run_values(
        lines,
        ctxs[t],
        init,
        view,
        sp.mask,
        sp.abs_tol,
        q_row,
        kv_head,
        i,
        comp,
        ns[t],
    );
    let out_addr = general::cell_address(s, inp, ctxs[0], sp.out_buf, pos);
    let end_t = spec_trace_state_after(lines, ctxs[t], init, ns[t]);
    let m = traces[t].len() - 1;
    assert(out_w == (if sp.out_dtype is Bf16 {
        2int
    } else {
        4int
    }));
    assert(traces[t][m].addr == out_addr);
    assert(out_addr % out_w == 0) by (nonlinear_arith)
        requires
            base.params_u64[sp.out_buf] as int % out_w == 0,
            out_w == 2 || out_w == 4,
            out_addr == base.params_u64[sp.out_buf] as int + out_w * offset(o_sh, pos),
    ;
    lemma_cell_after_eq_end_mem(sp.out_dtype, mem, after, traces, end_t.mem, t, m, out_addr);
    lemma_view_matches_row_samples(s, sp, inp, base, mem, b_prod, bf, h, i, comp);
    lemma_out_expr_eval_at(s, sp, inp, pos);
    let xs = row_samples(s, inp, sp, bf, h, i, comp);
    let exact0 = xs.fold(0, sp.seq_dim.eval(inp), Cut::point(0real));
    let y = exact0.numerator.div(exact0.mass);
    assert(supplied_override(lines, ctxs, init, ns, out_addr, y));
    assert(words.contains_pair(out_addr, y));
    assert(words.get(out_addr) == Some(y));
    assert(ideal_cell(
        ThreadState { mem: after, ..init },
        IdealValues { words, ..empty_ideal() },
        sp.out_dtype,
        out_addr,
    ) == Some(y));
    let ev = out_expr_eval(s, inp, pos);
    let out_bits = element::load(sp.out_dtype, after, out_addr);
    assert(general::cell(s, inp, sp.out_buf, pos));
    assert((obs.bits)(sp.out_buf, pos) == out_bits);
    lemma_out_storable_and_within(
        sp.out_dtype,
        ev,
        y,
        sp.out_dtype.decode(out_bits),
        sp.abs_tol,
        sp.rel_tol,
        sp.scale,
    );
}

pub(super) proof fn lemma_general_image(
    s: &OpSpec,
    sp: &OnlineReduceSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    env: PrologueEnv,
    inp: &InputState,
    base: ThreadContext,
    mem: Map<int, int>,
    choices: spec_fn(nat, nat) -> int,
    b_prod: nat,
    ns: Seq<nat>,
    after: Map<int, int>,
    words: Map<int, Cut>,
)
    requires
        sp.valid(s),
        input_valid(s, inp),
        b_prod == batch_prod_spec(sp, inp),
        (b_prod as int) * (sp.heads as int) * sp.seq_dim.eval(inp) <= 16_777_216,
        base.params_u64.dom().contains(sp.out_buf),
        base.params_u64[sp.out_buf] as int % (element::width(sp.out_dtype) as int) == 0,
        layout_matches_launch(env.layout, sp, l, inp, b_prod),
        ({
            let lines = kernel_lines(p);
            let init = spec_initial_state_for_program(p, mem);
            let ctxs = general::grid_contexts(l, inp, base, choices);
            let view = build_view(s, sp, inp, base, mem, b_prod);
            &&& ctxs.len() == b_prod * (sp.heads as nat) * (sp.seq_dim.eval(inp) as nat) * 128 > 0
            &&& ns.len() == ctxs.len()
            &&& grid_ideal_completion(lines, ctxs, init, ns, after, words)
            &&& forall|t: int|
                0 <= t < ctxs.len() ==> {
                    let (b, h, i, comp) = env.layout.thread_coords_tuple(view, ctxs[t]);
                    let q_row = (b * (view.heads as int) + h) * (view.seq_len as int) + i;
                    let kv_head = b * (view.kv_heads as int) + h / (view.per_group as int);
                    thread_run_ok(
                        lines,
                        ctxs[t],
                        init,
                        view,
                        sp.mask,
                        sp.abs_tol,
                        q_row,
                        kv_head,
                        i,
                        comp,
                        #[trigger] ns[t],
                    )
                }
        }),
    ensures
        ({
            let lines = kernel_lines(p);
            let init = spec_initial_state_for_program(p, mem);
            let ctxs = general::grid_contexts(l, inp, base, choices);
            let traces = isolated_traces(lines, ctxs, init, ns);
            let obs = general::observation(s, inp, ctxs[0], after, traces, Storage::F32);
            &&& general::ideal_image_matches(
                s,
                inp,
                ctxs[0],
                ThreadState { mem: after, ..init },
                IdealValues { words, ..empty_ideal() },
            )
            &&& outputs_numeric_satisfied(s, inp, &obs)
        }),
{
    hide(spec_step);
    hide(spec_trace_state_after);
    hide(spec_collect_trace_events);
    hide(spec_trace_ends);
    hide(ideal_after);
    hide(OnlineReduceSpec::valid);
    hide(input_valid);
    hide(thread_run_ok);
    hide(grid_ideal_completion);
    lemma_spec_basic_facts(s, sp, inp);
    lemma_shape_sizes_and_offset(s, sp, inp);
    let view = build_view(s, sp, inp, base, mem, b_prod);
    let ctxs = general::grid_contexts(l, inp, base, choices);
    lemma_grid_layout_bijection(env.layout, sp, l, inp, base, choices, view);
    let lines = kernel_lines(p);
    let init = spec_initial_state_for_program(p, mem);
    let traces = isolated_traces(lines, ctxs, init, ns);
    let o_sh = buffer_shape(s, inp, sp.out_buf as int);
    let obs = general::observation(s, inp, ctxs[0], after, traces, Storage::F32);

    assert forall|pos: Shape| #[trigger] inside(o_sh, pos) implies {
        let ev = eval_expr(s, inp, pos, Seq::empty(), &sp.root);
        let out_addr = general::cell_address(s, inp, ctxs[0], sp.out_buf, pos);
        &&& reference_value_defined(sp.out_dtype, ev)
        &&& quantity::agrees(
            ev,
            ideal_cell(
                ThreadState { mem: after, ..init },
                IdealValues { words, ..empty_ideal() },
                sp.out_dtype,
                out_addr,
            ),
        )
        &&& output_value_ok(s, inp, &obs, sp.out_buf as int, pos, &sp.root)
    } by {
        let (bf, h, i, comp) = split_out_coord(sp, inp, pos);
        let t = tuple_to_thread(env.layout, view, bf, h, i, comp) as int;
        lemma_general_image_at_pos(
            s,
            sp,
            inp,
            base,
            mem,
            lines,
            init,
            ctxs,
            ns,
            after,
            words,
            view,
            b_prod,
            t,
            pos,
        );
    }
}

proof fn lemma_input_byte_unchanged(
    sp: &OnlineReduceSpec,
    env: PrologueEnv,
    mem: Map<int, int>,
    lines: Seq<FlatPtxLine>,
    init: ThreadState,
    ctxs: Seq<ThreadContext>,
    ns: Seq<nat>,
    after: Map<int, int>,
    view: ThreadMemView,
    a: int,
)
    requires
        ctxs.len() > 0 && ns.len() == ctxs.len(),
        init.mem == mem,
        grid_completion(mem, after, isolated_traces(lines, ctxs, init, ns)),
        mem.dom().contains(a),
        view.out_dtype == sp.out_dtype && (sp.out_dtype is Bf16 || sp.out_dtype is F32),
        a < view.out_base || view.out_base + (element::width(sp.out_dtype) as int) * (
        view.q_elems() as int) <= a,
        forall|t: int|
            0 <= t < ctxs.len() ==> {
                let (b, h, i, comp) = env.layout.thread_coords_tuple(view, #[trigger] ctxs[t]);
                let q_row = (b * (view.heads as int) + h) * (view.seq_len as int) + i;
                let kv_head = b * (view.kv_heads as int) + h / (view.per_group as int);
                0 <= b < view.batch_prod as int && 0 <= h < view.heads as int && 0 <= i
                    < view.seq_len as int && 0 <= comp < 128 && thread_run_ok(
                    lines,
                    ctxs[t],
                    init,
                    view,
                    sp.mask,
                    sp.abs_tol,
                    q_row,
                    kv_head,
                    i,
                    comp,
                    ns[t],
                )
            },
    ensures
        after.dom().contains(a) && after[a] == mem[a],
{
    hide(spec_step);
    hide(spec_trace_state_after);
    hide(spec_collect_trace_events);
    hide(spec_trace_ends);
    hide(ideal_after);
    hide(view_samples);
    hide(thread_run_ok);
    let traces = isolated_traces(lines, ctxs, init, ns);
    let out_w = element::width(sp.out_dtype) as int;
    assert(out_w == (if sp.out_dtype is Bf16 {
        2int
    } else {
        4int
    }));
    assert(grid_byte_effect(mem, after, traces, a));
    assert(!exists|tx: int| #[trigger] thread_writes_byte(traces, tx, a)) by {
        if exists|tx: int| #[trigger] thread_writes_byte(traces, tx, a) {
            let tx = choose|tx: int| #[trigger] thread_writes_byte(traces, tx, a);
            let mx = choose|mx: int|
                occurrence(traces, tx, mx) && writes_byte(#[trigger] traces[tx][mx], a);
            let (bx, hx, ix, cx) = env.layout.thread_coords_tuple(view, ctxs[tx]);
            let qrx = (bx * (view.heads as int) + hx) * (view.seq_len as int) + ix;
            lemma_thread_run_events(
                lines,
                ctxs[tx],
                init,
                view,
                sp.mask,
                sp.abs_tol,
                qrx,
                bx * (view.kv_heads as int) + hx / (view.per_group as int),
                ix,
                cx,
                ns[tx],
            );
            if mx < traces[tx].len() - 1 {
                assert(view.read_event_valid(traces[tx].drop_last()[mx]));
            }
            assert(mx == traces[tx].len() - 1);
            assert(view.out_base <= traces[tx][mx].addr && traces[tx][mx].addr + out_w
                <= view.out_base + out_w * (view.q_elems() as int)) by (nonlinear_arith)
                requires
                    0 <= bx < view.batch_prod as int,
                    0 <= hx < view.heads as int,
                    0 <= ix < view.seq_len as int,
                    0 <= cx < 128,
                    qrx == (bx * (view.heads as int) + hx) * (view.seq_len as int) + ix,
                    view.q_elems() == view.batch_prod * view.heads * view.seq_len * 128,
                    out_w == 2 || out_w == 4,
                    traces[tx][mx].addr == view.out_base + out_w * (qrx * 128 + cx),
            ;
            assert(false);
        }
    }
    assert(byte_unchanged(mem, after, a));
}

proof fn lemma_general_input_preserved(
    s: &OpSpec,
    sp: &OnlineReduceSpec,
    l: &CoreLaunch,
    env: PrologueEnv,
    inp: &InputState,
    base: ThreadContext,
    mem: Map<int, int>,
    lines: Seq<FlatPtxLine>,
    init: ThreadState,
    ctxs: Seq<ThreadContext>,
    ns: Seq<nat>,
    after: Map<int, int>,
    view: ThreadMemView,
    bi: u32,
    pos: Shape,
)
    requires
        sp.valid(s),
        input_valid(s, inp),
        general::binding(s, l, inp, base, mem),
        view == build_view(s, sp, inp, base, mem, view.batch_prod),
        size(buffer_shape(s, inp, sp.out_buf as int)) == view.q_elems(),
        ctxs.len() > 0 && ns.len() == ctxs.len(),
        ctxs[0].params_u64 == base.params_u64,
        init.mem == mem,
        grid_completion(mem, after, isolated_traces(lines, ctxs, init, ns)),
        (bi as int) < s.domain.buffers@.len() && bi != sp.out_buf,
        inside(buffer_shape(s, inp, bi as int), pos),
        forall|t: int|
            0 <= t < ctxs.len() ==> {
                let (b, h, i, comp) = env.layout.thread_coords_tuple(view, #[trigger] ctxs[t]);
                let q_row = (b * (view.heads as int) + h) * (view.seq_len as int) + i;
                let kv_head = b * (view.kv_heads as int) + h / (view.per_group as int);
                0 <= b < view.batch_prod as int && 0 <= h < view.heads as int && 0 <= i
                    < view.seq_len as int && 0 <= comp < 128 && thread_run_ok(
                    lines,
                    ctxs[t],
                    init,
                    view,
                    sp.mask,
                    sp.abs_tol,
                    q_row,
                    kv_head,
                    i,
                    comp,
                    ns[t],
                )
            },
    ensures
        ({
            let traces = isolated_traces(lines, ctxs, init, ns);
            let obs = general::observation(s, inp, ctxs[0], after, traces, Storage::F32);
            (obs.writes)(bi, pos) == 0nat && (obs.bits)(bi, pos) == old_bits(inp, bi as int, pos)
        }),
{
    hide(spec_step);
    hide(spec_trace_state_after);
    hide(spec_collect_trace_events);
    hide(spec_trace_ends);
    hide(ideal_after);
    hide(view_samples);
    hide(OnlineReduceSpec::valid);
    hide(input_valid);
    hide(thread_run_ok);
    lemma_spec_basic_facts(s, sp, inp);
    lemma_general_input_cell_disjoint(s, l, inp, base, mem, sp, bi, pos);
    let traces = isolated_traces(lines, ctxs, init, ns);
    let flat = grid_events(traces);
    let a0 = general::cell_address(s, inp, ctxs[0], bi, pos);
    let d = buffer_dtype_at(s, bi as int);
    let dw = element::width(d) as int;
    let out_w = element::width(sp.out_dtype) as int;
    assert(out_w == (if sp.out_dtype is Bf16 {
        2int
    } else {
        4int
    }));
    let wi = general::write_indices(s, inp, ctxs[0], flat, bi, pos);
    assert(wi =~= Set::<int>::empty()) by {
        assert forall|x: int| !wi.contains(x) by {
            if wi.contains(x) {
                lemma_grid_origin(traces, x);
                let (tx, mx) = grid_origin(traces, x);
                let (bx, hx, ix, cx) = env.layout.thread_coords_tuple(view, ctxs[tx]);
                let qrx = (bx * (view.heads as int) + hx) * (view.seq_len as int) + ix;
                lemma_thread_run_events(
                    lines,
                    ctxs[tx],
                    init,
                    view,
                    sp.mask,
                    sp.abs_tol,
                    qrx,
                    bx * (view.kv_heads as int) + hx / (view.per_group as int),
                    ix,
                    cx,
                    ns[tx],
                );
                if mx < traces[tx].len() - 1 {
                    assert(view.read_event_valid(traces[tx].drop_last()[mx]));
                }
                assert(mx == traces[tx].len() - 1);
                assert(view.out_base <= traces[tx][mx].addr && traces[tx][mx].addr + out_w
                    <= view.out_base + out_w * (view.q_elems() as int)) by (nonlinear_arith)
                    requires
                        0 <= bx < view.batch_prod as int,
                        0 <= hx < view.heads as int,
                        0 <= ix < view.seq_len as int,
                        0 <= cx < 128,
                        qrx == (bx * (view.heads as int) + hx) * (view.seq_len as int) + ix,
                        view.q_elems() == view.batch_prod * view.heads * view.seq_len * 128,
                        out_w == 2 || out_w == 4,
                        traces[tx][mx].addr == view.out_base + out_w * (qrx * 128 + cx),
                ;
                assert(false);
            }
        }
    }
    assert(mem.dom().contains(a0) && mem.dom().contains(a0 + 1));
    lemma_input_byte_unchanged(sp, env, mem, lines, init, ctxs, ns, after, view, a0);
    lemma_input_byte_unchanged(sp, env, mem, lines, init, ctxs, ns, after, view, a0 + 1);
    if d is F32 {
        assert(mem.dom().contains(a0 + 2) && mem.dom().contains(a0 + 3));
        lemma_input_byte_unchanged(sp, env, mem, lines, init, ctxs, ns, after, view, a0 + 2);
        lemma_input_byte_unchanged(sp, env, mem, lines, init, ctxs, ns, after, view, a0 + 3);
    }
    lemma_load_eq_on_span(d, after, mem, a0);
    assert(general::cell(s, inp, bi, pos));
}

proof fn lemma_general_effects_from_cells(
    s: &OpSpec,
    inp: &InputState,
    sp: &OnlineReduceSpec,
    ex: Execution,
)
    requires
        s.effects.access@.len() == s.domain.buffers@.len(),
        (sp.out_buf as int) < s.domain.buffers@.len(),
        access_at(s, sp.out_buf as int) == Some(Access::Out),
        !null_slot_protected_at(s, sp.out_buf as int),
        forall|bi: int|
            0 <= bi < s.domain.buffers@.len() && bi != sp.out_buf as int ==> (#[trigger] access_at(
                s,
                bi,
            )) == Some(Access::In),
        forall|bi: u32, pos: Shape|
            #![trigger (ex.writes)(bi, pos)]
            if (bi as int) < s.domain.buffers@.len() && inside(
                buffer_shape(s, inp, bi as int),
                pos,
            ) {
                if bi == sp.out_buf {
                    (ex.writes)(bi, pos) == 1nat
                } else {
                    (ex.writes)(bi, pos) == 0nat
                }
            } else {
                (ex.writes)(bi, pos) == 0nat
            },
        forall|bi: u32, pos: Shape|
            (bi as int) < s.domain.buffers@.len() && bi != sp.out_buf && inside(
                buffer_shape(s, inp, bi as int),
                pos,
            ) ==> #[trigger] (ex.bits)(bi, pos) == old_bits(inp, bi as int, pos),
    ensures
        effects_satisfied(s, inp, &ex),
{
    hide(buffer_shape);
    hide(inside);
    hide(null_slot_protected_at);
    hide(old_bits);
    assert forall|bi: u32, coords: Shape|
        #![trigger (ex.writes)(bi, coords)]
        {
            let w = (ex.writes)(bi, coords);
            if (bi as int) < s.domain.buffers@.len() {
                let sh = buffer_shape(s, inp, bi as int);
                if inside(sh, coords) {
                    match access_at(s, bi as int) {
                        Some(Access::In) => w == 0nat && (ex.bits)(bi, coords) == old_bits(
                            inp,
                            bi as int,
                            coords,
                        ),
                        Some(Access::Out) => if null_slot_protected_at(s, bi as int) && coords.len()
                            > 0 && coords[0] == 0 {
                            w == 0nat
                        } else {
                            w == 1nat
                        },
                        Some(Access::InOut) => if null_slot_protected_at(s, bi as int)
                            && coords.len() > 0 && coords[0] == 0 {
                            w == 0nat && (ex.bits)(bi, coords) == old_bits(inp, bi as int, coords)
                        } else {
                            w == 1nat
                        },
                        None => false,
                    }
                } else {
                    w == 0nat
                }
            } else {
                w == 0nat
            }
        } by {
        let _w = (ex.writes)(bi, coords);
        if (bi as int) < s.domain.buffers@.len() && inside(
            buffer_shape(s, inp, bi as int),
            coords,
        ) {
            if bi == sp.out_buf {
                assert(access_at(s, bi as int) == Some(Access::Out));
                assert(!null_slot_protected_at(s, bi as int));
            } else {
                assert(access_at(s, bi as int) == Some(Access::In));
                assert((ex.bits)(bi, coords) == old_bits(inp, bi as int, coords));
            }
        }
    }
}

pub(super) proof fn lemma_general_effects(
    s: &OpSpec,
    sp: &OnlineReduceSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    env: PrologueEnv,
    inp: &InputState,
    base: ThreadContext,
    mem: Map<int, int>,
    choices: spec_fn(nat, nat) -> int,
    b_prod: nat,
    ns: Seq<nat>,
    after: Map<int, int>,
    words: Map<int, Cut>,
)
    requires
        sp.valid(s),
        input_valid(s, inp),
        general::binding(s, l, inp, base, mem),
        b_prod == batch_prod_spec(sp, inp),
        (b_prod as int) * (sp.heads as int) * sp.seq_dim.eval(inp) <= 16_777_216,
        layout_matches_launch(env.layout, sp, l, inp, b_prod),
        ({
            let lines = kernel_lines(p);
            let init = spec_initial_state_for_program(p, mem);
            let ctxs = general::grid_contexts(l, inp, base, choices);
            let traces = isolated_traces(lines, ctxs, init, ns);
            let flat = grid_events(traces);
            let view = build_view(s, sp, inp, base, mem, b_prod);
            &&& ctxs.len() == b_prod * (sp.heads as nat) * (sp.seq_dim.eval(inp) as nat) * 128 > 0
            &&& ns.len() == ctxs.len()
            &&& grid_ideal_completion(lines, ctxs, init, ns, after, words)
            &&& general::store_coverage(s, inp, ctxs[0], flat)
            &&& forall|t: int|
                0 <= t < ctxs.len() ==> {
                    let (b, h, i, comp) = env.layout.thread_coords_tuple(view, ctxs[t]);
                    let q_row = (b * (view.heads as int) + h) * (view.seq_len as int) + i;
                    let kv_head = b * (view.kv_heads as int) + h / (view.per_group as int);
                    thread_run_ok(
                        lines,
                        ctxs[t],
                        init,
                        view,
                        sp.mask,
                        sp.abs_tol,
                        q_row,
                        kv_head,
                        i,
                        comp,
                        #[trigger] ns[t],
                    )
                }
        }),
    ensures
        effects_satisfied(
            s,
            inp,
            &general::observation(
                s,
                inp,
                general::grid_contexts(l, inp, base, choices)[0],
                after,
                isolated_traces(
                    kernel_lines(p),
                    general::grid_contexts(l, inp, base, choices),
                    spec_initial_state_for_program(p, mem),
                    ns,
                ),
                Storage::F32,
            ),
        ),
{
    hide(spec_step);
    hide(spec_trace_state_after);
    hide(spec_collect_trace_events);
    hide(spec_trace_ends);
    hide(ideal_after);
    hide(view_samples);
    hide(OnlineReduceSpec::valid);
    hide(input_valid);
    hide(thread_run_ok);
    lemma_spec_basic_facts(s, sp, inp);
    lemma_shape_sizes_and_offset(s, sp, inp);
    let view = build_view(s, sp, inp, base, mem, b_prod);
    let ctxs = general::grid_contexts(l, inp, base, choices);
    lemma_grid_layout_bijection(env.layout, sp, l, inp, base, choices, view);
    let lines = kernel_lines(p);
    let init = spec_initial_state_for_program(p, mem);
    let traces = isolated_traces(lines, ctxs, init, ns);
    let flat = grid_events(traces);
    let obs = general::observation(s, inp, ctxs[0], after, traces, Storage::F32);

    assert forall|t: int| 0 <= t < ctxs.len() implies {
        let (b, h, i, comp) = env.layout.thread_coords_tuple(view, #[trigger] ctxs[t]);
        let q_row = (b * (view.heads as int) + h) * (view.seq_len as int) + i;
        let kv_head = b * (view.kv_heads as int) + h / (view.per_group as int);
        0 <= b < view.batch_prod as int && 0 <= h < view.heads as int && 0 <= i
            < view.seq_len as int && 0 <= comp < 128 && thread_run_ok(
            lines,
            ctxs[t],
            init,
            view,
            sp.mask,
            sp.abs_tol,
            q_row,
            kv_head,
            i,
            comp,
            ns[t],
        )
    } by {
        let _ = ns[t];
    }
    assert forall|bi: u32, pos: Shape|
        #![trigger (obs.writes)(bi, pos)]
        {
            if (bi as int) < s.domain.buffers@.len() && inside(
                buffer_shape(s, inp, bi as int),
                pos,
            ) {
                if bi == sp.out_buf {
                    (obs.writes)(bi, pos) == 1nat
                } else {
                    (obs.writes)(bi, pos) == 0nat
                }
            } else {
                (obs.writes)(bi, pos) == 0nat
            }
        } by {
        let wi = general::write_indices(s, inp, ctxs[0], flat, bi, pos);
        if (bi as int) < s.domain.buffers@.len() && inside(buffer_shape(s, inp, bi as int), pos) {
            if bi == sp.out_buf {
                let (bf, h, i, comp) = split_out_coord(sp, inp, pos);
                let t = tuple_to_thread(env.layout, view, bf, h, i, comp) as int;
                lemma_thread_run_events(
                    lines,
                    ctxs[t],
                    init,
                    view,
                    sp.mask,
                    sp.abs_tol,
                    (bf * (view.heads as int) + h) * (view.seq_len as int) + i,
                    bf * (view.kv_heads as int) + h / (view.per_group as int),
                    i,
                    comp,
                    ns[t],
                );
                let m = traces[t].len() - 1;
                lemma_grid_index(traces, t, m);
                let k = grid_index(traces, t, m);
                assert(wi =~= Set::empty().insert(k)) by {
                    assert forall|x: int| wi.contains(x) <==> x == k by {
                        if wi.contains(x) && x != k {
                            assert(flat[x].addr == flat[k].addr);
                            assert(false);
                        }
                    }
                }
                assert(wi.len() == 1nat);
            } else {
                lemma_general_input_preserved(
                    s,
                    sp,
                    l,
                    env,
                    inp,
                    base,
                    mem,
                    lines,
                    init,
                    ctxs,
                    ns,
                    after,
                    view,
                    bi,
                    pos,
                );
            }
        } else {
            assert(wi =~= Set::<int>::empty());
        }
    }
    assert forall|bi: u32, pos: Shape|
        (bi as int) < s.domain.buffers@.len() && bi != sp.out_buf && inside(
            buffer_shape(s, inp, bi as int),
            pos,
        ) implies #[trigger] (obs.bits)(bi, pos) == old_bits(inp, bi as int, pos) by {
        lemma_general_input_preserved(
            s,
            sp,
            l,
            env,
            inp,
            base,
            mem,
            lines,
            init,
            ctxs,
            ns,
            after,
            view,
            bi,
            pos,
        );
    }
    assert(s.effects.access@.len() == s.domain.buffers@.len()) by {
        reveal(OnlineReduceSpec::valid);
    }
    lemma_general_effects_from_cells(s, inp, sp, obs);
}

} // verus!
