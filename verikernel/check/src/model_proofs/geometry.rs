//! Verified proof lemmas for `geometry` declarative specifications.
pub mod core {
    use crate::model_proofs::operational::core::*;
    use verikernel_model::effects::element::ownership as cells;
    use verikernel_model::effects::*;
    use verikernel_model::geometry::*;
    use verikernel_model::hardware::*;
    use verikernel_model::ir::*;
    use verikernel_model::launch::CoreLaunch;
    use verikernel_model::launch::DimExpr;
    use verikernel_model::machine::*;
    use verikernel_model::operational::*;
    use verikernel_model::satisfaction::*;
    use verimath_model::opspec::semantics::*;
    use verimath_model::opspec::OpSpec;
    use vstd::arithmetic::div_mod::*;
    use vstd::arithmetic::mul::*;
    use vstd::prelude::*;

    verus! {

pub proof fn lemma_grid_threads(l: &CoreLaunch)
    requires
        grid_geometry(l),
    ensures
        l.grid[0] == (DimExpr::Const { val: grid_ctas(l) as u64 }),
        1 <= grid_ctas(l) <= grid_threads(l),
        1 <= l.block[0] <= grid_threads(l),
        grid_threads(l) <= 2_147_483_647 * 1024,
        grid_threads(l) == 1 <==> grid_ctas(l) == 1 && l.block[0] == 1,
{
    let g = grid_ctas(l) as int;
    let b = l.block[0] as int;
    lemma_mul_inequality(1, g, b);
    lemma_mul_inequality(1, b, g);
    lemma_mul_is_commutative(g, b);
    lemma_mul_inequality(g, 2_147_483_647, b);
}

/// Decoding recovers a bounded pair with left inverse cta * block.x + tid.
pub proof fn lemma_thread_coords(l: &CoreLaunch, t: nat)
    requires
        grid_geometry(l),
        t < grid_threads(l),
    ensures
        ({
            let c = thread_coords(l, t);
            let b = l.block[0] as nat;
            &&& c.cta_x == t / b < grid_ctas(l)
            &&& c.tid_x == t % b < b
            &&& c.cta_x as nat * b + c.tid_x as nat == t
            &&& c.ncta_x == grid_ctas(l)
            &&& thread_warp(l, t) == (t % b) / 32 < 32
            &&& c.lane_id == (t % b) % 32 < 32
            &&& 32 * thread_warp(l, t) + c.lane_id == c.tid_x
        }),
{
    let g = grid_ctas(l) as int;
    let b = l.block[0] as int;
    lemma_fundamental_div_mod(t as int, b);
    lemma_mod_bound(t as int, b);
    lemma_mul_is_commutative(b, t as int / b);
    if t as int / b >= g {
        lemma_mul_inequality(g, t as int / b, b);
    }
}

/// Every in-bounds pair has a global index, including the last incomplete warp.
pub proof fn lemma_grid_index(l: &CoreLaunch, cta: nat, tid: nat)
    requires
        grid_geometry(l),
        cta < grid_ctas(l),
        tid < l.block[0],
    ensures
        ({
            let t = cta * l.block[0] as nat + tid;
            &&& t < grid_threads(l)
            &&& thread_coords(l, t).cta_x == cta
            &&& thread_coords(l, t).tid_x == tid
            &&& forall|u: nat|
                u < grid_threads(l) && (#[trigger] thread_coords(l, u)).cta_x == cta
                    && thread_coords(l, u).tid_x == tid ==> u == t
        }),
{
    let b = l.block[0] as nat;
    let t = cta * b + tid;
    lemma_mul_inequality(cta as int + 1, grid_ctas(l) as int, b as int);
    lemma_mul_is_distributive_add_other_way(b as int, cta as int, 1);
    lemma_mul_is_commutative(b as int, cta as int);
    lemma_fundamental_div_mod_converse(t as int, b as int, cta as int, tid as int);
    lemma_thread_coords(l, t);
    assert forall|u: nat|
        u < grid_threads(l) && (#[trigger] thread_coords(l, u)).cta_x == cta && thread_coords(
            l,
            u,
        ).tid_x == tid implies u == t by {
        lemma_thread_coords(l, u);
    }
}

pub proof fn lemma_common_maps(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    base: ThreadContext,
    mem: Map<int, int>,
    ctx: ThreadContext,
)
    requires
        base.params_u32 == ctx.params_u32,
        base.params_u64 == ctx.params_u64,
    ensures
        cells::binding(s, inp, l.params@, base, mem) <==> cells::binding(
            s,
            inp,
            l.params@,
            ctx,
            mem,
        ),
{
    hide(input_valid);
    assert forall|b: u32|
        #![trigger binding::interval(s, inp, base, b)]
        #![trigger binding::interval(s, inp, ctx, b)]
        binding::interval(s, inp, base, b) == binding::interval(s, inp, ctx, b) by {};
}

/// Binding depends only on the common maps and memory, not on the base coordinates,
/// target or stream. Replacing even a single thread's stream preserves both directions.
pub proof fn lemma_grid_context_binding(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    base: ThreadContext,
    mem: Map<int, int>,
    t: nat,
    choices: spec_fn(nat, nat) -> int,
    stream: spec_fn(nat) -> int,
)
    ensures
        ({
            let ctx = grid_context(l, base, t, choices);
            &&& ctx.target_arch == l.target_arch && ctx.coords == thread_coords(l, t)
            &&& ctx.params_u32 == base.params_u32 && ctx.params_u64 == base.params_u64
            &&& forall|i: nat| #[trigger] (ctx.scalar_choices)(i) == choices(t, i)
            &&& cells::binding(s, inp, l.params@, base, mem) <==> cells::binding(
                s,
                inp,
                l.params@,
                ctx,
                mem,
            )
            &&& cells::binding(s, inp, l.params@, ctx, mem) <==> cells::binding(
                s,
                inp,
                l.params@,
                spec_with_choices(ctx, stream),
                mem,
            )
        }),
{
    hide(cells::binding);
    let ctx = grid_context(l, base, t, choices);
    lemma_common_maps(s, l, inp, base, mem, ctx);
    lemma_common_maps(s, l, inp, ctx, mem, spec_with_choices(ctx, stream));
}

pub proof fn lemma_grid_initial_state(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    base: ThreadContext,
    mem: Map<int, int>,
)
    requires
        cells::binding(s, inp, l.params@, base, mem),
    ensures
        ({
            let init = spec_initial_state_for_program(p, mem);
            &&& spec_state_well_formed(init) && spec_state_reg_counts_match(init, p)
            &&& init.pc == 0 && init.scalar_ordinal == 0 && init.mem == mem
            &&& init.p == spec_uninit_preds(p.reg_p_count)
            &&& init.h == spec_uninit_ints(p.reg_h_count)
            &&& init.r == spec_uninit_ints(p.reg_r_count)
            &&& init.rd == spec_uninit_ints(p.reg_rd_count)
            &&& init.f == spec_uninit_ints(p.reg_f_count)
        }),
{
    lemma_initial_state_well_formed(p, mem);
}

/// The unit launch gives exactly the old bindings: derive one from any common maps,
/// and recover every original context with its own numerical stream.
pub proof fn lemma_unit_grid_binding(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    base: ThreadContext,
    mem: Map<int, int>,
    choices: spec_fn(nat, nat) -> int,
)
    requires
        grid_geometry(l),
        grid_threads(l) == 1,
    ensures
        thread_coords(l, 0) == single_thread_coords(),
        cells::binding(s, inp, l.params@, base, mem) <==> kernel_binding(
            s,
            l,
            inp,
            grid_context(l, base, 0, choices),
            mem,
        ),
        kernel_binding(s, l, inp, base, mem) ==> grid_context(
            l,
            base,
            0,
            |_: nat, i: nat| (base.scalar_choices)(i),
        ) == base,
{
    lemma_grid_threads(l);
    lemma_grid_context_binding(s, l, inp, base, mem, 0, choices, base.scalar_choices);
    let ctx = grid_context(l, base, 0, |_: nat, i: nat| (base.scalar_choices)(i));
    assert(ctx.scalar_choices =~= base.scalar_choices);
}

pub proof fn lemma_single_thread_launch(s: &OpSpec, p: &KernelProgram, l: &CoreLaunch)
    requires
        unit_launch_valid(s, l),
        kernel_program_valid(p, l),
    ensures
        grid_geometry(l),
        grid_threads(l) == 1,
        grid_register_budget(p, l),
{
}

} // verus!
}

pub mod index {
    use crate::model_proofs::geometry::core::*;
    use crate::model_proofs::operational::core::*;
    use verikernel_model::effects::element::ownership as cells;
    use verikernel_model::effects::*;
    use verikernel_model::geometry::index::*;
    use verikernel_model::geometry::*;
    use verikernel_model::hardware::*;
    use verikernel_model::ir::*;
    use verikernel_model::launch::CoreLaunch;
    use verikernel_model::launch::DimExpr;
    use verikernel_model::machine::*;
    use verikernel_model::operational::*;
    use verikernel_model::satisfaction::*;
    use verimath_model::opspec::semantics::*;
    use verimath_model::opspec::OpSpec;
    use vstd::arithmetic::div_mod::*;
    use vstd::arithmetic::mul::*;
    use vstd::prelude::*;

    verus! {

#[verifier::rlimit(30)]
pub proof fn lemma_grid_index_steps(
    l: &CoreLaunch,
    base: ThreadContext,
    choices: spec_fn(nat, nat) -> int,
    t: nat,
    lines: Seq<FlatPtxLine>,
    s: ThreadState,
    r: GridIndexRegs,
    stride: u32,
)
    requires
        grid_geometry(l),
        t < grid_threads(l),
        spec_state_well_formed(s),
        grid_index_at(lines, s, r, stride),
    ensures
        ({
            let ctx = grid_context(l, base, t, choices);
            let value = spec_wrap32(
                ctx.coords.cta_x as int * stride as int + ctx.coords.tid_x as int,
            );
            let result = spec_current_r(spec_trace_state_after(lines, ctx, s, 3), r.index);
            &&& grid_index_transfer(lines, ctx, s, r, value)
            &&& result == Ok(value)
            &&& stride == l.block[0] ==> value == spec_wrap32(t as int)
            &&& stride == l.block[0] && grid_threads(l) <= 4_294_967_296 ==> result == Ok(t as int)
        }),
{
    let ctx = grid_context(l, base, t, choices);
    let code = grid_index_lines(r, stride);
    assert(lines[s.pc as int] == code[0]);
    assert(lines[s.pc as int + 1] == code[1]);
    assert(lines[s.pc as int + 2] == code[2]);
    lemma_step_result_well_formed(lines, ctx, s);
    let a = spec_next_state(lines, ctx, s);
    assert(a.pc == s.pc + 1);
    lemma_step_result_well_formed(lines, ctx, a);
    let b = spec_next_state(lines, ctx, a);
    assert(b.pc == s.pc + 2);
    assert(spec_current_r(b, r.cta) == Ok(ctx.coords.cta_x as int));
    assert(spec_current_r(b, r.tid) == Ok(ctx.coords.tid_x as int));
    lemma_step_result_well_formed(lines, ctx, b);
    reveal_with_fuel(spec_trace_state_after, 4);
    reveal_with_fuel(spec_collect_trace_events_from, 4);
    lemma_thread_coords(l, t);
}

} // verus!
}
