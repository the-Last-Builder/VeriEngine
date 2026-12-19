//! One-dimensional scalar grids. Coordinates and streams vary by thread; the launch,
//! pointer maps and initial bytes do not. This layer imposes no inter-thread access policy.
use crate::effects::element::ownership as cells;
use crate::effects::*;
use crate::hardware::*;
use crate::ir::*;
use crate::launch::{CoreLaunch, DimExpr};
use crate::machine::*;
use crate::operational::*;
use crate::satisfaction::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::OpSpec;
use vstd::arithmetic::div_mod::*;
use vstd::arithmetic::mul::*;
use vstd::prelude::*;

pub mod index;
pub mod interleave;

verus! {

/// Zero excludes symbolic extents. Keep the entire u64 constant until after validation.
pub open spec fn grid_ctas(l: &CoreLaunch) -> nat {
    match l.grid[0] {
        DimExpr::Const { val } => val as nat,
        _ => 0,
    }
}

pub open spec fn grid_geometry(l: &CoreLaunch) -> bool {
    &&& 1 <= grid_ctas(l) <= 2_147_483_647
    &&& l.grid[1] == (DimExpr::Const { val: 1 }) && l.grid[2] == (DimExpr::Const { val: 1 })
    &&& 1 <= l.block[0] <= 1024
    &&& l.block[0] <= spec_hw_profile(l.target_arch).caps.max_threads_per_cta
    &&& l.block[1] == 1 && l.block[2] == 1
}

pub open spec fn grid_threads(l: &CoreLaunch) -> nat {
    grid_ctas(l) * l.block[0] as nat
}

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

/// Only indices in the launch have coordinates. The sentinel has zero CTAs.
pub open spec fn thread_coords(l: &CoreLaunch, t: nat) -> ThreadCoords {
    let b = l.block[0] as nat;
    let (cta, tid, count) = if grid_geometry(l) && t < grid_threads(l) {
        (t / b, t % b, grid_ctas(l))
    } else {
        (0nat, 0nat, 0nat)
    };
    ThreadCoords {
        tid_x: tid as u32,
        tid_y: 0,
        tid_z: 0,
        lane_id: (tid % 32) as u32,
        cta_x: cta as u32,
        cta_y: 0,
        cta_z: 0,
        ncta_x: count as u32,
        ncta_y: 1,
        ncta_z: 1,
    }
}

/// Logical warp within this CTA, not a physical warp slot.
pub open spec fn thread_warp(l: &CoreLaunch, t: nat) -> nat {
    thread_coords(l, t).tid_x as nat / 32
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

pub proof fn lemma_grid_special_registers(l: &CoreLaunch, t: nat)
    requires
        grid_geometry(l),
        t < grid_threads(l),
    ensures
        ({
            let c = thread_coords(l, t);
            let b = l.block[0] as nat;
            &&& spec_read_special(c, SpecialReg::TidX) == t % b
            &&& spec_read_special(c, SpecialReg::TidY) == 0
            &&& spec_read_special(c, SpecialReg::TidZ) == 0
            &&& spec_read_special(c, SpecialReg::LaneId) == (t % b) % 32
            &&& spec_read_special(c, SpecialReg::CtaIdX) == t / b
            &&& spec_read_special(c, SpecialReg::CtaIdY) == 0
            &&& spec_read_special(c, SpecialReg::CtaIdZ) == 0
            &&& spec_read_special(c, SpecialReg::NCtaIdX) == grid_ctas(l)
            &&& spec_read_special(c, SpecialReg::NCtaIdY) == 1
            &&& spec_read_special(c, SpecialReg::NCtaIdZ) == 1
        }),
{
    lemma_thread_coords(l, t);
}

pub open spec fn grid_context(
    l: &CoreLaunch,
    base: ThreadContext,
    t: nat,
    choices: spec_fn(nat, nat) -> int,
) -> ThreadContext {
    ThreadContext {
        target_arch: l.target_arch,
        coords: thread_coords(l, t),
        scalar_choices: |ordinal: nat| choices(t, ordinal),
        params_u32: base.params_u32,
        params_u64: base.params_u64,
    }
}

/// Materialize every launched coordinate from one physical binding. Only
/// the choice stream and coordinates vary with the linear thread index.
pub open spec fn grid_contexts(
    l: &CoreLaunch,
    base: ThreadContext,
    choices: spec_fn(nat, nat) -> int,
) -> Seq<ThreadContext> {
    Seq::new(grid_threads(l), |i: int| grid_context(l, base, i as nat, choices))
}

pub(crate) proof fn lemma_common_maps(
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

/// Additional CTA charge for a one-dimensional grid. The per-thread and maxnreg
/// constraints remain in kernel_program_valid.
pub open spec fn grid_register_budget(p: &KernelProgram, l: &CoreLaunch) -> bool {
    virtual_register_words(p) * l.block[0] as nat <= spec_hw_profile(
        l.target_arch,
    ).caps.max_regs_per_cta as nat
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

/// Supply all dimensions explicitly, independently of any ABI or program.
proof fn example_grid_bounds(l: &CoreLaunch) {
    let one = DimExpr::Const { val: 1 };
    let two = DimExpr::Const { val: 2 };
    let unit = CoreLaunch { grid: [one, one, one], block: [1, 1, 1], ..*l };
    assert(grid_geometry(&unit));
    assert(thread_coords(&unit, 0) == single_thread_coords());
    let max = CoreLaunch {
        grid: [DimExpr::Const { val: 2_147_483_647 }, one, one],
        block: [1024, 1, 1],
        ..*l
    };
    assert(grid_geometry(&max));
    assert(grid_threads(&max) == 2_199_023_254_528nat);
    let last = thread_coords(&max, 2_199_023_254_527);
    assert(last.cta_x == 2_147_483_646 && last.tid_x == 1023 && last.lane_id == 31);
    assert(!grid_geometry(&CoreLaunch { grid: [DimExpr::Const { val: 0 }, one, one], ..unit }));
    assert(!grid_geometry(
        &CoreLaunch { grid: [DimExpr::Const { val: 2_147_483_648 }, one, one], ..unit },
    ));
    assert(!grid_geometry(
        &CoreLaunch { grid: [DimExpr::Const { val: 4_294_967_297 }, one, one], ..unit },
    ));
    assert(!grid_geometry(&CoreLaunch { grid: [DimExpr::Dim { dim_id: 0 }, one, one], ..unit }));
    assert(!grid_geometry(&CoreLaunch { grid: [one, two, one], ..unit }));
    assert(!grid_geometry(&CoreLaunch { grid: [one, one, two], ..unit }));
    assert(!grid_geometry(&CoreLaunch { block: [0, 1, 1], ..unit }));
    assert(!grid_geometry(&CoreLaunch { block: [1025, 1, 1], ..unit }));
    assert(!grid_geometry(&CoreLaunch { block: [1, 2, 1], ..unit }));
    assert(!grid_geometry(&CoreLaunch { block: [1, 1, 2], ..unit }));
}

proof fn example_partial_warps(l: &CoreLaunch) {
    let one = DimExpr::Const { val: 1 };
    let grid = CoreLaunch { grid: [DimExpr::Const { val: 2 }, one, one], block: [33, 1, 1], ..*l };
    assert(grid_geometry(&grid) && grid_threads(&grid) == 66);
    let tail = thread_coords(&grid, 32);
    assert(tail.cta_x == 0 && tail.tid_x == 32 && thread_warp(&grid, 32) == 1 && tail.lane_id == 0);
    let next = thread_coords(&grid, 33);
    assert(next.cta_x == 1 && next.tid_x == 0 && thread_warp(&grid, 33) == 0 && next.lane_id == 0);
    assert(spec_read_special(next, SpecialReg::NCtaIdX) == 2);
    assert(thread_warp(&grid, 65) == 1 && thread_coords(&grid, 65).lane_id == 0);
}

proof fn example_grid_register_budget(p: &KernelProgram, l: &CoreLaunch) {
    let one = DimExpr::Const { val: 1 };
    let grid = CoreLaunch {
        grid: [DimExpr::Const { val: 2 }, one, one],
        block: [1024, 1, 1],
        ..*l
    };
    let full = KernelProgram {
        reg_p_count: 0,
        reg_h_count: 0,
        reg_r_count: 0,
        reg_rd_count: 32,
        reg_f_count: 0,
        ..*p
    };
    assert(grid_geometry(&grid));
    assert(grid_register_budget(&full, &grid));
    assert(!grid_register_budget(&KernelProgram { reg_f_count: 1, ..full }, &grid));
}

} // verus!
