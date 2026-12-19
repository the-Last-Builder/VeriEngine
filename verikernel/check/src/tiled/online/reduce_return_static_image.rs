//! Static-ABI ideal-image and numeric-output proofs (`lemma_static_image_at_pos`,
//! `lemma_static_image_ideal`, `lemma_static_image_numeric`, `lemma_static_image`).
use super::dot_match::*;
use super::err::*;
use super::loop_max::*;
use super::prologue_sym::*;
use super::reduce_grid::*;
use super::reduce_helpers::*;
use super::spec::*;
use super::spec_eval::*;
use super::spec_types::*;
use crate::tiled::contraction_eval::*;
use verikernel_model::effects::element;
use verikernel_model::effects::element::ownership as cells;
use verikernel_model::effects::*;
use verikernel_model::global_effects::*;
use verikernel_model::ideal::grid::*;
use verikernel_model::ideal::*;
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
use verimath_model::opspec::{OpSpec, Storage};
use vstd::prelude::*;

verus! {

proof fn lemma_static_image_at_pos(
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
        sp.layout is Flat1D,
        input_valid(s, inp),
        view == build_view(s, sp, inp, base, mem, b_prod),
        ctxs.len() > 0 && ns.len() == ctxs.len() && 0 <= t < ctxs.len(),
        ctxs[0].params_u64 == base.params_u64 && ctxs[t].params_u64 == base.params_u64,
        base.params_u64.dom().contains(sp.out_buf),
        base.params_u64[sp.out_buf] as int % (element::width(sp.out_dtype) as int) == 0,
        init.mem == mem,
        grid_ideal_completion(lines, ctxs, init, ns, after, words),
        buffer_shape(s, inp, sp.out_buf as int).len() == 1,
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
            let obs = cells::image::observation(s, inp, ctxs[0], after, traces, Storage::F32);
            let ev = eval_expr(s, inp, pos, Seq::empty(), &sp.root);
            let out_addr = element::at(s, ctxs[0], sp.out_buf, pos);
            &&& pos.len() == 1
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
    hide(split_out_coord);
    lemma_spec_basic_facts(s, sp, inp);
    let traces = isolated_traces(lines, ctxs, init, ns);
    let obs = cells::image::observation(s, inp, ctxs[0], after, traces, Storage::F32);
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
    let out_addr = element::at(s, ctxs[0], sp.out_buf, pos);
    let end_t = spec_trace_state_after(lines, ctxs[t], init, ns[t]);
    let m = traces[t].len() - 1;
    let idx = q_row * 128 + comp;
    reveal_with_fuel(offset, 2);
    reveal_with_fuel(size, 2);
    assert(o_sh.skip(1) =~= Seq::<int>::empty() && pos.skip(1) =~= Seq::<int>::empty());
    assert(size(o_sh.skip(1)) == 1 && offset(o_sh.skip(1), pos.skip(1)) == 0);
    assert(offset(o_sh, pos) == pos[0] * size(o_sh.skip(1)) + offset(o_sh.skip(1), pos.skip(1)));
    assert(pos[0] * 1 == pos[0]);
    assert(out_w == (if sp.out_dtype is Bf16 {
        2int
    } else {
        4int
    }));
    assert(pos[0] == idx && out_addr == traces[t][m].addr);
    assert(out_addr % out_w == 0) by (nonlinear_arith)
        requires
            base.params_u64[sp.out_buf] as int % out_w == 0,
            out_w == 2 || out_w == 4,
            out_addr == base.params_u64[sp.out_buf] as int + out_w * idx,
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
    assert(f32_cell(s, inp, sp.out_buf, pos));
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

proof fn lemma_static_image_ideal(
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
        sp.layout is Flat1D,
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
            let init = spec_initial_state_for_program(p, mem);
            let ctxs = general::grid_contexts(l, inp, base, choices);
            ideal_image_matches(
                s,
                inp,
                ctxs[0],
                ThreadState { mem: after, ..init },
                IdealValues { words, ..empty_ideal() },
            )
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
    hide(split_out_coord);
    hide(ideal_cell);
    hide(eval_expr);
    hide(quantity::agrees);
    hide(reference_value_defined);
    hide(element::at);
    lemma_spec_basic_facts(s, sp, inp);
    lemma_shape_sizes_and_offset(s, sp, inp);
    let view = build_view(s, sp, inp, base, mem, b_prod);
    let ctxs = general::grid_contexts(l, inp, base, choices);
    lemma_grid_layout_bijection(env.layout, sp, l, inp, base, choices, view);
    let lines = kernel_lines(p);
    let init = spec_initial_state_for_program(p, mem);
    let o_sh = buffer_shape(s, inp, sp.out_buf as int);

    assert forall|pos: Shape| #[trigger] inside(o_sh, pos) implies {
        let ev = eval_expr(s, inp, pos, Seq::empty(), &sp.root);
        let out_addr = element::at(s, ctxs[0], sp.out_buf, pos);
        &&& pos.len() == 1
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
    } by {
        let (bf, h, i, comp) = split_out_coord(sp, inp, pos);
        let t = tuple_to_thread(env.layout, view, bf, h, i, comp) as int;
        lemma_static_image_at_pos(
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

proof fn lemma_static_image_numeric(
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
        sp.layout is Flat1D,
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
            let obs = cells::image::observation(s, inp, ctxs[0], after, traces, Storage::F32);
            outputs_numeric_satisfied(s, inp, &obs)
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
    hide(split_out_coord);
    hide(cells::image::observation);
    hide(output_value_ok);
    lemma_spec_basic_facts(s, sp, inp);
    lemma_shape_sizes_and_offset(s, sp, inp);
    let view = build_view(s, sp, inp, base, mem, b_prod);
    let ctxs = general::grid_contexts(l, inp, base, choices);
    lemma_grid_layout_bijection(env.layout, sp, l, inp, base, choices, view);
    let lines = kernel_lines(p);
    let init = spec_initial_state_for_program(p, mem);
    let traces = isolated_traces(lines, ctxs, init, ns);
    let o_sh = buffer_shape(s, inp, sp.out_buf as int);
    let obs = cells::image::observation(s, inp, ctxs[0], after, traces, Storage::F32);

    assert forall|pos: Shape| #[trigger] inside(o_sh, pos) implies output_value_ok(
        s,
        inp,
        &obs,
        sp.out_buf as int,
        pos,
        &sp.root,
    ) by {
        let (bf, h, i, comp) = split_out_coord(sp, inp, pos);
        let t = tuple_to_thread(env.layout, view, bf, h, i, comp) as int;
        lemma_static_image_at_pos(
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

pub(super) proof fn lemma_static_image(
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
        sp.layout is Flat1D,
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
            let obs = cells::image::observation(s, inp, ctxs[0], after, traces, Storage::F32);
            &&& ideal_image_matches(
                s,
                inp,
                ctxs[0],
                ThreadState { mem: after, ..init },
                IdealValues { words, ..empty_ideal() },
            )
            &&& outputs_numeric_satisfied(s, inp, &obs)
        }),
{
    hide(OnlineReduceSpec::valid);
    hide(input_valid);
    hide(thread_run_ok);
    hide(grid_ideal_completion);
    hide(ideal_image_matches);
    hide(outputs_numeric_satisfied);
    lemma_static_image_ideal(s, sp, p, l, env, inp, base, mem, choices, b_prod, ns, after, words);
    lemma_static_image_numeric(s, sp, p, l, env, inp, base, mem, choices, b_prod, ns, after, words);
}

} // verus!
