//! Grid completion, access permission, store coverage, ideal image, and
//! observation proofs for `static_abi_launch` (`static_grid::grid_return` and
//! `lemma_finish_static`).
use super::dot_match::*;
use super::err::*;
use super::loop_max::*;
use super::prologue_sym::*;
use super::reduce_conflict::*;
use super::reduce_grid::*;
use super::reduce_helpers::*;
use super::reduce_return_static_image::*;
use super::spec::*;
use super::spec_eval::*;
use super::spec_types::*;
use crate::model_proofs::effects_ownership_image as static_effects;
use crate::model_proofs::ideal_grid::*;
use crate::model_proofs::interference::*;
use crate::tiled::contraction_eval::*;
use verikernel_model::effects::element;
use verikernel_model::effects::element::ownership as cells;
use verikernel_model::effects::*;
use verikernel_model::geometry as static_geom;
use verikernel_model::global_effects::*;
use verikernel_model::ideal::grid::*;
use verikernel_model::ideal::*;
use verikernel_model::interference::*;
use verikernel_model::ir::*;
use verikernel_model::launch::CoreLaunch;
use verikernel_model::machine::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::{binding, general, grid as static_grid, *};
use verimath_model::analysis::Cut;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::{self, quantity, *};
use verimath_model::opspec::{OpSpec, Storage};
use vstd::arithmetic::power2::*;
use vstd::prelude::*;

verus! {

proof fn lemma_static_view_valid(
    s: &OpSpec,
    sp: &OnlineReduceSpec,
    l: &CoreLaunch,
    env: PrologueEnv,
    inp: &InputState,
    base: ThreadContext,
    mem: Map<int, int>,
    choices: spec_fn(nat, nat) -> int,
)
    requires
        sp.valid(s),
        sp.layout is Flat1D,
        static_geom::grid_geometry(l),
        cells::binding(s, inp, l.params@, base, mem),
        0 < sp.seq_dim.eval(inp) <= 65536,
        (sp.heads as int) * sp.seq_dim.eval(inp) <= 16_777_216,
        layout_matches_launch(env.layout, sp, l, inp, 1),
        env.q_param == sp.q_buf && env.k_param == sp.k_buf && env.v_param == sp.v_buf
            && env.out_param == sp.out_buf,
        env.heads == sp.heads && env.kv_heads == sp.kv_heads && env.per_group == sp.per_group,
        env.g_shift <= 16 && pow2(env.g_shift as nat) == sp.per_group as nat,
        env.out_dtype == sp.out_dtype,
        env.seq_param is None,
        match env.seq_const {
            Some(sc) => sp.seq_dim == DimSource::Const(sc as u64),
            None => true,
        },
    ensures
        input_valid(s, inp),
        ({
            let view = build_view(s, sp, inp, base, mem, 1);
            let out_w = element::width(sp.out_dtype) as int;
            let q_end = view.q_base + 2 * (view.q_elems() as int);
            let k_end = view.k_base + 2 * (view.kv_elems() as int);
            let v_end = view.v_base + 2 * (view.kv_elems() as int);
            let o_end = view.out_base + out_w * (view.q_elems() as int);
            &&& view.valid()
            &&& (q_end <= view.out_base || o_end <= view.q_base)
            &&& (k_end <= view.out_base || o_end <= view.k_base)
            &&& (v_end <= view.out_base || o_end <= view.v_base)
            &&& forall|t: int|
                0 <= t < general::grid_contexts(l, inp, base, choices).len() ==> env.matches_view(
                    view,
                    #[trigger] general::grid_contexts(l, inp, base, choices)[t],
                )
        }),
{
    hide(spec_valid);
    crate::model_proofs::satisfaction::bridge::lemma_static_general_contexts_eq(
        l,
        inp,
        base,
        choices,
    );
    lemma_shape_sizes_and_offset(s, sp, inp);
    let view = build_view(s, sp, inp, base, mem, 1);
    let ctxs = general::grid_contexts(l, inp, base, choices);
    let out_w = element::width(sp.out_dtype) as int;
    assert(out_w == (if sp.out_dtype is Bf16 {
        2int
    } else {
        4int
    }));
    assert(view.batch_prod * view.heads * view.seq_len <= 16_777_216);
    lemma_grid_layout_bijection(env.layout, sp, l, inp, base, choices, view);
    let q_sh = buffer_shape(s, inp, sp.q_buf as int);
    let k_sh = buffer_shape(s, inp, sp.k_buf as int);
    let v_sh = buffer_shape(s, inp, sp.v_buf as int);
    let o_sh = buffer_shape(s, inp, sp.out_buf as int);
    let seq_len = sp.seq_dim.eval(inp);
    assert(0 < (sp.kv_heads as int) * seq_len * 128 <= (sp.heads as int) * seq_len * 128 && (
    sp.heads as int) * seq_len * 128 <= u64::MAX) by (nonlinear_arith)
        requires
            sp.heads > 0 && sp.kv_heads > 0 && sp.per_group > 0,
            sp.heads as int == (sp.kv_heads as int) * (sp.per_group as int),
            0 < seq_len <= 65536,
            (sp.heads as int) * seq_len <= 16_777_216,
    ;
    assert(q_sh =~= seq![view.q_elems() as int] && o_sh =~= seq![view.q_elems() as int]);
    assert(k_sh =~= seq![view.kv_elems() as int] && v_sh =~= seq![view.kv_elems() as int]);
    assert(binding::interval(s, inp, base, sp.q_buf));
    assert(binding::interval(s, inp, base, sp.k_buf));
    assert(binding::interval(s, inp, base, sp.v_buf));
    assert(binding::interval(s, inp, base, sp.out_buf));
    let _ = (
        base.params_u64[sp.q_buf],
        base.params_u64[sp.k_buf],
        base.params_u64[sp.v_buf],
        base.params_u64[sp.out_buf],
    );
    assert(element::end(s, inp, base, sp.q_buf) == view.q_base + 2 * (view.q_elems() as int));
    assert(element::end(s, inp, base, sp.k_buf) == view.k_base + 2 * (view.kv_elems() as int));
    assert(element::end(s, inp, base, sp.v_buf) == view.v_base + 2 * (view.kv_elems() as int));
    assert(element::end(s, inp, base, sp.out_buf) == view.out_base + out_w * (
    view.q_elems() as int));
    assert forall|a: int|
        view.q_base <= a < view.q_base + 2 * (view.q_elems() as int) && (a - view.q_base) % 2
            == 0 implies #[trigger] spec_bytes_initialized(view.mem, a, 2) by {
        let idx = (a - view.q_base) / 2;
        let cs = seq![idx];
        assert(f32_cell(s, inp, sp.q_buf, cs));
        assert(element::at(s, base, sp.q_buf, cs) == a);
    }
    assert forall|idx: int| 0 <= idx < view.q_elems() as int implies {
        let a = view.q_base + 2 * idx;
        let b = #[trigger] (view.q_bits)(idx);
        element::load(Storage::Bf16, view.mem, a) == b && Storage::Bf16.finite(b) && abs(
            Storage::Bf16.decode(b),
        ) <= 1real
    } by {
        lemma_offset_of_coord(q_sh, idx);
        let cs = seq![idx];
        assert(coord(q_sh, idx) =~= cs);
        assert(f32_cell(s, inp, sp.q_buf, cs));
        assert(element::at(s, base, sp.q_buf, cs) == view.q_base + 2 * idx);
        assert(tensor_bits(inp, sp.q_buf as int, cs) == old_bits(inp, sp.q_buf as int, cs));
    }
    assert forall|a: int|
        view.k_base <= a < view.k_base + 2 * (view.kv_elems() as int) && (a - view.k_base) % 2
            == 0 implies #[trigger] spec_bytes_initialized(view.mem, a, 2) by {
        let idx = (a - view.k_base) / 2;
        let cs = seq![idx];
        assert(f32_cell(s, inp, sp.k_buf, cs));
        assert(element::at(s, base, sp.k_buf, cs) == a);
    }
    assert forall|idx: int| 0 <= idx < view.kv_elems() as int implies {
        let a = view.k_base + 2 * idx;
        let b = #[trigger] (view.k_bits)(idx);
        element::load(Storage::Bf16, view.mem, a) == b && Storage::Bf16.finite(b) && abs(
            Storage::Bf16.decode(b),
        ) <= 1real
    } by {
        lemma_offset_of_coord(k_sh, idx);
        let cs = seq![idx];
        assert(coord(k_sh, idx) =~= cs);
        assert(f32_cell(s, inp, sp.k_buf, cs));
        assert(element::at(s, base, sp.k_buf, cs) == view.k_base + 2 * idx);
        assert(tensor_bits(inp, sp.k_buf as int, cs) == old_bits(inp, sp.k_buf as int, cs));
    }
    assert forall|a: int|
        view.v_base <= a < view.v_base + 2 * (view.kv_elems() as int) && (a - view.v_base) % 2
            == 0 implies #[trigger] spec_bytes_initialized(view.mem, a, 2) by {
        let idx = (a - view.v_base) / 2;
        let cs = seq![idx];
        assert(f32_cell(s, inp, sp.v_buf, cs));
        assert(element::at(s, base, sp.v_buf, cs) == a);
    }
    assert forall|idx: int| 0 <= idx < view.kv_elems() as int implies {
        let a = view.v_base + 2 * idx;
        let b = #[trigger] (view.v_bits)(idx);
        element::load(Storage::Bf16, view.mem, a) == b && Storage::Bf16.finite(b) && abs(
            Storage::Bf16.decode(b),
        ) <= 1real
    } by {
        lemma_offset_of_coord(v_sh, idx);
        let cs = seq![idx];
        assert(coord(v_sh, idx) =~= cs);
        assert(f32_cell(s, inp, sp.v_buf, cs));
        assert(element::at(s, base, sp.v_buf, cs) == view.v_base + 2 * idx);
        assert(tensor_bits(inp, sp.v_buf as int, cs) == old_bits(inp, sp.v_buf as int, cs));
    }
    lemma_intro_view_valid(view);
    assert forall|t: int| 0 <= t < ctxs.len() implies env.matches_view(
        view,
        #[trigger] ctxs[t],
    ) by {
        assert(ctxs[t].params_u64 == base.params_u64 && ctxs[t].params_u32 == base.params_u32);
    }
}

proof fn lemma_flat1d_shape_eq(sh: Shape, n: nat)
    requires
        sh.len() == 1,
        positive(sh),
        size(sh) == n,
    ensures
        sh == seq![n as int],
{
    assert(sh[0] > 0);
    assert(sh.skip(1) =~= Seq::empty());
    reveal_with_fuel(size, 2);
    assert(size(sh.skip(1)) == 1nat);
    assert(size(sh) == (sh[0] as nat) * 1nat);
    assert(sh =~= seq![n as int]);
}

proof fn lemma_one_thread_static_access(
    s: &OpSpec,
    sp: &OnlineReduceSpec,
    inp: &InputState,
    ctx: ThreadContext,
    view: ThreadMemView,
    q_row: int,
    comp: int,
    ev: Seq<MemoryEvent>,
)
    requires
        (sp.out_dtype is Bf16 || sp.out_dtype is F32),
        (sp.q_buf as int) < s.domain.buffers@.len(),
        (sp.k_buf as int) < s.domain.buffers@.len(),
        (sp.v_buf as int) < s.domain.buffers@.len(),
        (sp.out_buf as int) < s.domain.buffers@.len(),
        buffer_dtype_at(s, sp.q_buf as int) == Storage::Bf16,
        buffer_dtype_at(s, sp.k_buf as int) == Storage::Bf16,
        buffer_dtype_at(s, sp.v_buf as int) == Storage::Bf16,
        buffer_dtype_at(s, sp.out_buf as int) == sp.out_dtype,
        readable_buffer(s, sp.q_buf as int),
        readable_buffer(s, sp.k_buf as int),
        readable_buffer(s, sp.v_buf as int),
        forall|pos: Shape| !#[trigger] protected_location(s, sp.out_buf as int, pos),
        buffer_shape(s, inp, sp.q_buf as int).len() == 1 && positive(
            buffer_shape(s, inp, sp.q_buf as int),
        ) && size(buffer_shape(s, inp, sp.q_buf as int)) == view.q_elems(),
        buffer_shape(s, inp, sp.k_buf as int).len() == 1 && positive(
            buffer_shape(s, inp, sp.k_buf as int),
        ) && size(buffer_shape(s, inp, sp.k_buf as int)) == view.kv_elems(),
        buffer_shape(s, inp, sp.v_buf as int).len() == 1 && positive(
            buffer_shape(s, inp, sp.v_buf as int),
        ) && size(buffer_shape(s, inp, sp.v_buf as int)) == view.kv_elems(),
        buffer_shape(s, inp, sp.out_buf as int).len() == 1 && positive(
            buffer_shape(s, inp, sp.out_buf as int),
        ) && size(buffer_shape(s, inp, sp.out_buf as int)) == view.q_elems(),
        ctx.params_u64[sp.q_buf] as int == view.q_base,
        ctx.params_u64[sp.k_buf] as int == view.k_base,
        ctx.params_u64[sp.v_buf] as int == view.v_base,
        ctx.params_u64[sp.out_buf] as int == view.out_base,
        view.out_dtype == sp.out_dtype,
        0 <= q_row * 128 + comp < view.q_elems() as int,
        ev.len() >= 1,
        view.all_reads_valid(ev.drop_last()),
        ev.last().is_write && ev.last().addr == view.out_base + (element::width(
            sp.out_dtype,
        ) as int) * (q_row * 128 + comp) && ev.last().width == element::width(sp.out_dtype) as int,
    ensures
        cells::accesses_allowed(s, inp, ctx, ev),
{
    lemma_flat1d_shape_eq(buffer_shape(s, inp, sp.q_buf as int), view.q_elems());
    lemma_flat1d_shape_eq(buffer_shape(s, inp, sp.k_buf as int), view.kv_elems());
    lemma_flat1d_shape_eq(buffer_shape(s, inp, sp.v_buf as int), view.kv_elems());
    lemma_flat1d_shape_eq(buffer_shape(s, inp, sp.out_buf as int), view.q_elems());
    let out_w = element::width(sp.out_dtype) as int;
    assert(out_w == (if sp.out_dtype is Bf16 {
        2int
    } else {
        4int
    }));
    assert forall|m: int| 0 <= m < ev.len() implies exists|bid: u32, pos: Shape|
        cells::permitted_at(s, inp, ctx, #[trigger] ev[m], bid, pos) by {
        let e = ev[m];
        if m < ev.len() - 1 {
            assert(view.read_event_valid(ev.drop_last()[m]));
            if view.q_base <= e.addr < view.q_base + 2 * (view.q_elems() as int) && (e.addr
                - view.q_base) % 2 == 0 {
                let idx = (e.addr - view.q_base) / 2;
                assert(cells::permitted_at(s, inp, ctx, e, sp.q_buf, seq![idx]));
            } else if view.k_base <= e.addr < view.k_base + 2 * (view.kv_elems() as int) && (e.addr
                - view.k_base) % 2 == 0 {
                let idx = (e.addr - view.k_base) / 2;
                assert(cells::permitted_at(s, inp, ctx, e, sp.k_buf, seq![idx]));
            } else {
                let idx = (e.addr - view.v_base) / 2;
                assert(cells::permitted_at(s, inp, ctx, e, sp.v_buf, seq![idx]));
            }
        } else {
            let idx = q_row * 128 + comp;
            assert(cells::permitted_at(s, inp, ctx, e, sp.out_buf, seq![idx]));
        }
    }
}

proof fn lemma_flat_static_accesses(
    s: &OpSpec,
    inp: &InputState,
    ctxs: Seq<ThreadContext>,
    traces: Seq<Seq<MemoryEvent>>,
)
    requires
        ctxs.len() > 0 && traces.len() == ctxs.len(),
        forall|t: int|
            0 <= t < ctxs.len() ==> (#[trigger] ctxs[t]).params_u64 == ctxs[0].params_u64,
        forall|t: int|
            0 <= t < ctxs.len() ==> cells::accesses_allowed(s, inp, #[trigger] ctxs[t], traces[t]),
    ensures
        cells::accesses_allowed(s, inp, ctxs[0], grid_events(traces)),
{
    let flat = grid_events(traces);
    assert forall|k: int| 0 <= k < flat.len() implies exists|bid: u32, pos: Shape|
        cells::permitted_at(s, inp, ctxs[0], #[trigger] flat[k], bid, pos) by {
        lemma_grid_origin(traces, k);
        let (t, m) = grid_origin(traces, k);
        assert(cells::accesses_allowed(s, inp, ctxs[t], traces[t]));
        let (bid, pos) = choose|bid: u32, pos: Shape|
            cells::permitted_at(s, inp, ctxs[t], traces[t][m], bid, pos);
        assert(cells::permitted_at(s, inp, ctxs[0], flat[k], bid, pos));
    }
}

proof fn lemma_flat1d_batch_prod_one(s: &OpSpec, sp: &OnlineReduceSpec, inp: &InputState)
    requires
        sp.valid(s),
        sp.layout is Flat1D,
    ensures
        batch_prod_spec(sp, inp) == 1nat,
{
    assert(sp.batch_dims@ =~= Seq::empty());
    assert(eval_dims(sp.batch_dims@, inp) =~= Seq::empty());
}

proof fn lemma_static_access(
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
)
    requires
        sp.valid(s),
        sp.layout is Flat1D,
        input_valid(s, inp),
        b_prod == batch_prod_spec(sp, inp),
        (b_prod as int) * (sp.heads as int) * sp.seq_dim.eval(inp) <= 16_777_216,
        layout_matches_launch(env.layout, sp, l, inp, b_prod),
        ({
            let lines = kernel_lines(p);
            let init = spec_initial_state_for_program(p, mem);
            let ctxs = general::grid_contexts(l, inp, base, choices);
            let view = build_view(s, sp, inp, base, mem, b_prod);
            &&& ctxs.len() == b_prod * (sp.heads as nat) * (sp.seq_dim.eval(inp) as nat) * 128 > 0
            &&& ns.len() == ctxs.len()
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
        forall|t: int|
            0 <= t < general::grid_contexts(l, inp, base, choices).len()
                ==> cells::accesses_allowed(
                s,
                inp,
                #[trigger] general::grid_contexts(l, inp, base, choices)[t],
                spec_collect_trace_events(
                    kernel_lines(p),
                    general::grid_contexts(l, inp, base, choices)[t],
                    spec_initial_state_for_program(p, mem),
                    ns[t],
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
    hide(cells::accesses_allowed);
    lemma_spec_basic_facts(s, sp, inp);
    lemma_shape_sizes_and_offset(s, sp, inp);
    let view = build_view(s, sp, inp, base, mem, b_prod);
    let ctxs = general::grid_contexts(l, inp, base, choices);
    lemma_grid_layout_bijection(env.layout, sp, l, inp, base, choices, view);
    let lines = kernel_lines(p);
    let init = spec_initial_state_for_program(p, mem);
    let traces = isolated_traces(lines, ctxs, init, ns);

    assert forall|t: int| 0 <= t < ctxs.len() implies cells::accesses_allowed(
        s,
        inp,
        #[trigger] ctxs[t],
        spec_collect_trace_events(lines, ctxs[t], init, ns[t]),
    ) by {
        let (b, h, i, comp) = env.layout.thread_coords_tuple(view, ctxs[t]);
        let q_row = (b * (view.heads as int) + h) * (view.seq_len as int) + i;
        let kv_head = b * (view.kv_heads as int) + h / (view.per_group as int);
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
        assert(0 <= q_row * 128 + comp < view.q_elems() as int) by (nonlinear_arith)
            requires
                0 <= b < view.batch_prod as int,
                0 <= h < view.heads as int,
                0 <= i < view.seq_len as int,
                0 <= comp < 128,
                q_row == (b * (view.heads as int) + h) * (view.seq_len as int) + i,
                view.q_elems() == view.batch_prod * view.heads * view.seq_len * 128,
        ;
        lemma_one_thread_static_access(s, sp, inp, ctxs[t], view, q_row, comp, traces[t]);
    }
}

proof fn lemma_static_out_cell_covered(
    s: &OpSpec,
    sp: &OnlineReduceSpec,
    inp: &InputState,
    ctx0: ThreadContext,
    traces: Seq<Seq<MemoryEvent>>,
    t: int,
    pos: Shape,
    idx: int,
)
    requires
        (sp.out_dtype is Bf16 || sp.out_dtype is F32),
        (sp.out_buf as int) < s.domain.buffers@.len(),
        buffer_dtype_at(s, sp.out_buf as int) == sp.out_dtype,
        buffer_shape(s, inp, sp.out_buf as int).len() == 1,
        f32_cell(s, inp, sp.out_buf, pos),
        offset(buffer_shape(s, inp, sp.out_buf as int), pos) == idx,
        0 <= t < traces.len() && traces[t].len() >= 1,
        traces[t].last().is_write && traces[t].last().addr == (ctx0.params_u64[sp.out_buf] as int)
            + (element::width(sp.out_dtype) as int) * idx && traces[t].last().width
            == element::width(sp.out_dtype) as int,
    ensures
        exists|k: int|
            0 <= k < grid_events(traces).len() && (#[trigger] grid_events(traces)[k]).is_write
                && cells::event_at(s, inp, ctx0, grid_events(traces)[k], sp.out_buf, pos),
{
    let o_sh = buffer_shape(s, inp, sp.out_buf as int);
    let m = traces[t].len() - 1;
    lemma_grid_index(traces, t, m);
    let k = grid_index(traces, t, m);
    let flat = grid_events(traces);
    reveal_with_fuel(offset, 2);
    reveal_with_fuel(size, 2);
    assert(o_sh.skip(1) =~= Seq::<int>::empty() && pos.skip(1) =~= Seq::<int>::empty());
    assert(size(o_sh.skip(1)) == 1 && offset(o_sh.skip(1), pos.skip(1)) == 0);
    assert(offset(o_sh, pos) == pos[0] * size(o_sh.skip(1)) + offset(o_sh.skip(1), pos.skip(1)));
    assert(pos[0] * 1 == pos[0]);
    assert(pos[0] == idx);
    assert(element::width(sp.out_dtype) as int == (if sp.out_dtype is Bf16 {
        2int
    } else {
        4int
    }));
    assert(flat[k].is_write && cells::event_at(s, inp, ctx0, flat[k], sp.out_buf, pos));
}

proof fn lemma_static_coverage(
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
)
    requires
        sp.valid(s),
        sp.layout is Flat1D,
        input_valid(s, inp),
        b_prod == 1nat && b_prod == batch_prod_spec(sp, inp),
        (b_prod as int) * (sp.heads as int) * sp.seq_dim.eval(inp) <= 16_777_216,
        layout_matches_launch(env.layout, sp, l, inp, b_prod),
        ({
            let lines = kernel_lines(p);
            let init = spec_initial_state_for_program(p, mem);
            let ctxs = general::grid_contexts(l, inp, base, choices);
            let traces = isolated_traces(lines, ctxs, init, ns);
            let view = build_view(s, sp, inp, base, mem, b_prod);
            &&& ctxs.len() == b_prod * (sp.heads as nat) * (sp.seq_dim.eval(inp) as nat) * 128 > 0
            &&& ns.len() == ctxs.len()
            &&& conflict_free(traces)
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
        cells::store_coverage(
            s,
            inp,
            general::grid_contexts(l, inp, base, choices)[0],
            grid_events(
                isolated_traces(
                    kernel_lines(p),
                    general::grid_contexts(l, inp, base, choices),
                    spec_initial_state_for_program(p, mem),
                    ns,
                ),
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
    hide(split_out_coord);
    lemma_spec_basic_facts(s, sp, inp);
    lemma_shape_sizes_and_offset(s, sp, inp);
    let view = build_view(s, sp, inp, base, mem, b_prod);
    let ctxs = general::grid_contexts(l, inp, base, choices);
    lemma_grid_layout_bijection(env.layout, sp, l, inp, base, choices, view);
    let lines = kernel_lines(p);
    let init = spec_initial_state_for_program(p, mem);
    let traces = isolated_traces(lines, ctxs, init, ns);
    let flat = grid_events(traces);
    let o_sh = buffer_shape(s, inp, sp.out_buf as int);

    assert forall|b: u32, pos: Shape| #[trigger]
        f32_cell(s, inp, b, pos) && !protected_location(s, b as int, pos) implies exists|k: int|
        0 <= k < flat.len() && #[trigger] flat[k].is_write && cells::event_at(
            s,
            inp,
            ctxs[0],
            flat[k],
            b,
            pos,
        ) by {
        assert(b == sp.out_buf);
        let (bf, h, i, comp) = split_out_coord(sp, inp, pos);
        let t = tuple_to_thread(env.layout, view, bf, h, i, comp) as int;
        let q_row = (bf * (view.heads as int) + h) * (view.seq_len as int) + i;
        lemma_thread_run_events(
            lines,
            ctxs[t],
            init,
            view,
            sp.mask,
            sp.abs_tol,
            q_row,
            bf * (view.kv_heads as int) + h / (view.per_group as int),
            i,
            comp,
            ns[t],
        );
        lemma_static_out_cell_covered(s, sp, inp, ctxs[0], traces, t, pos, q_row * 128 + comp);
    }
    assert forall|t: int| 0 <= t < traces.len() implies {
        let ev = #[trigger] traces[t];
        ev.len() >= 1 && (forall|m: int| 0 <= m < ev.len() - 1 ==> !(#[trigger] ev[m]).is_write)
            && ev.last().is_write && ev.last().width > 0
    } by {
        let (bt, ht, it, ct) = env.layout.thread_coords_tuple(view, ctxs[t]);
        lemma_thread_run_events(
            lines,
            ctxs[t],
            init,
            view,
            sp.mask,
            sp.abs_tol,
            (bt * (view.heads as int) + ht) * (view.seq_len as int) + it,
            bt * (view.kv_heads as int) + ht / (view.per_group as int),
            it,
            ct,
            ns[t],
        );
        let ev = traces[t];
        assert forall|m: int| 0 <= m < ev.len() - 1 implies !(#[trigger] ev[m]).is_write by {
            assert(view.read_event_valid(ev.drop_last()[m]));
        }
    }
    lemma_unique_write_addrs(traces);
}

proof fn lemma_cells_binding_transfer(
    s: &OpSpec,
    inp: &InputState,
    params: Seq<verikernel_model::launch::CoreParamDecl>,
    base: ThreadContext,
    ctx: ThreadContext,
    mem: Map<int, int>,
)
    requires
        cells::binding(s, inp, params, base, mem),
        ctx.params_u64 == base.params_u64,
        ctx.params_u32 == base.params_u32,
    ensures
        cells::binding(s, inp, params, ctx, mem),
{
    hide(input_valid);
    assert forall|b: u32| b < params.len() implies #[trigger] binding::interval(s, inp, ctx, b)
        && buffer_shape(s, inp, b as int)[0] > 0 by {
        assert(binding::interval(s, inp, base, b));
    }
    assert forall|a: u32, b: u32|
        #![trigger ctx.params_u64[a], ctx.params_u64[b]]
        a < params.len() && b < params.len() && a != b implies element::end(s, inp, ctx, a)
        <= ctx.params_u64[b] as int || element::end(s, inp, ctx, b) <= ctx.params_u64[a] as int by {
        let _ = (base.params_u64[a], base.params_u64[b]);
    }
    assert(cells::layout(s, inp, params, ctx));
    assert forall|b: u32, p: Shape| #[trigger]
        f32_cell(s, inp, b, p) && readable_buffer(s, b as int) implies {
        let d = buffer_dtype_at(s, b as int);
        let a = element::at(s, ctx, b, p);
        spec_bytes_initialized(mem, a, element::width(d)) && element::load(d, mem, a) == old_bits(
            inp,
            b as int,
            p,
        )
    } by {
        assert(element::at(s, ctx, b, p) == element::at(s, base, b, p));
    }
}

/// Complete `static_abi_launch` grid proof: proves `static_grid::grid_return`.
pub(super) proof fn lemma_grid_static_return(
    s: &OpSpec,
    sp: &OnlineReduceSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    prog: &OnlineProg,
    env: PrologueEnv,
    inp: &InputState,
    base: ThreadContext,
    mem: Map<int, int>,
    choices: spec_fn(nat, nat) -> int,
    s_max: u32,
)
    requires
        sp.valid(s),
        sp.layout is Flat1D,
        static_geom::grid_geometry(l),
        spec_labels_unique(kernel_lines(p)),
        cells::binding(s, inp, l.params@, base, mem),
        0 < sp.seq_dim.eval(inp) <= s_max as int <= 65536,
        (sp.heads as int) * sp.seq_dim.eval(inp) <= 16_777_216,
        real_dy(online_budget_dy(s_max, prog.t_max(), sp.out_dtype)) <= real_dy(sp.abs_tol),
        layout_matches_launch(env.layout, sp, l, inp, 1),
        prog.valid_for(env, kernel_lines(p), sp.mask, s_max, sp.seq_dim.multiple(), p),
        env.q_param == sp.q_buf && env.k_param == sp.k_buf && env.v_param == sp.v_buf
            && env.out_param == sp.out_buf,
        env.heads == sp.heads && env.kv_heads == sp.kv_heads && env.per_group == sp.per_group,
        env.g_shift <= 16 && pow2(env.g_shift as nat) == sp.per_group as nat,
        env.out_dtype == sp.out_dtype,
        env.seq_param is None,
        match env.seq_const {
            Some(sc) => sp.seq_dim == DimSource::Const(sc as u64),
            None => true,
        },
    ensures
        exists|ns: Seq<nat>, after: Map<int, int>|
            static_grid::grid_return(
                s,
                p,
                inp,
                static_geom::grid_contexts(l, base, choices),
                mem,
                ns,
                after,
            ),
{
    hide(spec_step);
    hide(spec_trace_state_after);
    hide(spec_collect_trace_events);
    hide(spec_trace_ends);
    hide(ideal_after);
    hide(ThreadMemView::valid);
    hide(OnlineReduceSpec::valid);
    hide(input_valid);
    hide(cells::binding);
    hide(static_geom::grid_geometry);
    hide(thread_run_ok);
    crate::model_proofs::satisfaction::bridge::lemma_static_general_contexts_eq(
        l,
        inp,
        base,
        choices,
    );
    lemma_static_view_valid(s, sp, l, env, inp, base, mem, choices);
    lemma_spec_basic_facts(s, sp, inp);
    let ns = lemma_run_all_threads(s, sp, p, l, prog, env, inp, base, mem, choices, 1, s_max);
    let lines = kernel_lines(p);
    let init = spec_initial_state_for_program(p, mem);
    let ctxs = static_geom::grid_contexts(l, base, choices);
    assert(base.params_u64.dom().contains(sp.out_buf) && base.params_u64[sp.out_buf] as int % (
    element::width(sp.out_dtype) as int) == 0) by {
        reveal(ThreadMemView::valid);
        assert(ctxs[0].params_u64 == base.params_u64);
    }
    let traces = isolated_traces(lines, ctxs, init, ns);
    lemma_grid_ideal_exists(lines, ctxs, init, ns);
    let (after, words) = choose|after: Map<int, int>, words: Map<int, Cut>|
        grid_ideal_completion(lines, ctxs, init, ns, after, words);
    lemma_flat1d_batch_prod_one(s, sp, inp);
    lemma_static_access(s, sp, p, l, env, inp, base, mem, choices, 1, ns);
    lemma_flat_static_accesses(s, inp, ctxs, traces);
    lemma_static_coverage(s, sp, p, l, env, inp, base, mem, choices, 1, ns);
    lemma_cells_binding_transfer(s, inp, l.params@, base, ctxs[0], mem);
    static_effects::lemma_effects(s, inp, l.params@, ctxs[0], mem, after, traces, Storage::F32);
    lemma_static_image(s, sp, p, l, env, inp, base, mem, choices, 1, ns, after, words);
    assert(static_grid::grid_return(s, p, inp, ctxs, mem, ns, after));
}

/// Complete `static_abi_launch` top-level proof (`kernel_satisfies_spec`).
pub(super) proof fn lemma_finish_static(
    s: &OpSpec,
    sp: &OnlineReduceSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    prog: &OnlineProg,
    env: PrologueEnv,
    b_max: u64,
    bh_max: u64,
    rows_max: u64,
    s_max: u32,
)
    requires
        sp.valid(s),
        sp.layout is Flat1D,
        static_abi_launch(s, l),
        static_kernel_prelude(s, p, l),
        static_geom::grid_geometry(l),
        !needs_cta(kernel_lines(p)),
        !has_joint_site(kernel_lines(p)),
        spec_labels_unique(kernel_lines(p)),
        0 < b_max <= 16_777_216 && 0 < s_max <= 65536,
        bh_max == b_max * (sp.heads as u64) && rows_max == bh_max * (s_max as u64) && rows_max
            <= 16_777_216,
        forall|inp: InputState| #[trigger]
            input_valid(s, &inp) ==> layout_matches_launch(env.layout, sp, l, &inp, 1) && 0
                < sp.seq_dim.eval(&inp) <= s_max as int,
        real_dy(online_budget_dy(s_max, prog.t_max(), sp.out_dtype)) <= real_dy(sp.abs_tol),
        prog.valid_for(env, kernel_lines(p), sp.mask, s_max, sp.seq_dim.multiple(), p),
        env.q_param == sp.q_buf && env.k_param == sp.k_buf && env.v_param == sp.v_buf
            && env.out_param == sp.out_buf,
        env.heads == sp.heads && env.kv_heads == sp.kv_heads && env.per_group == sp.per_group,
        env.g_shift <= 16 && pow2(env.g_shift as nat) == sp.per_group as nat,
        env.out_dtype == sp.out_dtype,
        env.seq_param is None,
        match env.seq_const {
            Some(sc) => sp.seq_dim == DimSource::Const(sc as u64),
            None => true,
        },
    ensures
        kernel_satisfies_spec(s, p, l),
{
    hide(OnlineReduceSpec::valid);
    hide(spec_step);
    assert(sp.heads > 0) by {
        reveal(OnlineReduceSpec::valid);
    }
    assert forall|
        inp: InputState,
        base: ThreadContext,
        mem: Map<int, int>,
        choices: spec_fn(nat, nat) -> int,
    | #[trigger]
        cells::binding(s, &inp, l.params@, base, mem) implies static_grid::grid_execution(
        s,
        p,
        &inp,
        #[trigger] static_geom::grid_contexts(l, base, choices),
        mem,
    ) by {
        assert(input_valid(s, &inp));
        let sl = sp.seq_dim.eval(&inp);
        assert((sp.heads as int) * sl <= 16_777_216) by (nonlinear_arith)
            requires
                b_max >= 1,
                0 < sl <= s_max as int,
                sp.heads > 0,
                bh_max == b_max * (sp.heads as u64),
                rows_max == bh_max * (s_max as u64),
                rows_max <= 16_777_216,
        ;
        lemma_grid_static_return(s, sp, p, l, prog, env, &inp, base, mem, choices, s_max);
        assert(!static_grid::warp_service(p, static_geom::grid_contexts(l, base, choices)));
    }
}

} // verus!
