//! Alignment, bounds and uniqueness of output addresses.
use super::super::plan_cons_valid::*;
use super::super::plan_geo::*;
use super::super::plan_valid::*;
use super::super::slot_inv_base::*;
use super::super::slot_inv_cons::*;
use super::super::slot_inv_ring::*;
use super::super::sym::*;
use super::super::sym_sound::*;
use super::super::sym_step::*;
use super::super::{WgCtx, WgEpiloguePlan, WgPlan};
use super::cons_epi_frame::*;
use super::cons_helpers::*;
use super::cons_wgmma_sync::*;
use super::epi_geom::WgCvtCtx;
use super::epi_global_store::*;
use super::epi_output_ok::*;
use super::pure_step_uniq::*;
use crate::tiled::contraction_eval::*;
use crate::tiled::pipeline::cta_wf::*;
use verikernel_model::effects::element;
use verikernel_model::fragments::warpgroup as wg;
use verikernel_model::hardware::scalar::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::Storage;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

proof fn lemma_address(d: Storage, base: int, i: int)
    requires
        d is Bf16 || d is F32,
    ensures
        element::address(d, base, i) == base + i * (element::width(d) as int),
{
    if d is Bf16 {
    } else {
    }
}

/// Helper: `WgSymU64::OutAddr` evaluates to `cell_address(..., out_buf, [row, col])` with alignment & 64-bit bounds.
#[verifier::rlimit(40)]
pub proof fn lemma_wg_out_addr_eq(ctx: WgCtx, plan: WgPlan, ct: int, k: int)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        0 <= ct < plan.layout.cons_threads() && 0 <= k < plan.layout.num_acc(),
    ensures
        ({
            let lay = plan.layout;
            let t = 128 + ct;
            let env = wg_eval_env(ctx, plan, t, lay.trips());
            let (row, col) = wg_cell_coord(ctx, plan, ct, k);
            let ga = cell_address(&ctx.s, &ctx.inp, ctx.ctx0(), lay.out_buf, seq![row, col]);
            let eb = lay.elem_bytes() as int;
            let sym_a = WgSymU64::OutAddr {
                row_off: (8 * ((k % 4) / 2)) as u32,
                col_off: (8 * (k / 4) + (k % 2)) as u32,
                elem_bytes: lay.elem_bytes(),
            };
            &&& 0 <= row < (lay.m_val as int) && 0 <= col < (lay.n_val as int)
            &&& sym_a.eval(env) == Some(ga)
            &&& eb == element::width(lay.out_dtype) as int
            &&& 0 <= ga && ga + eb <= 18446744073709551616 && ga % eb == 0
        }),
{
    lemma_cons_wg_pc_order(ctx, plan);
    lemma_wg_plan_env_valid(ctx, plan, 128 + ct, plan.layout.trips());
    let lay = plan.layout;
    let t = 128 + ct;
    let cwg = ct / 128;
    let lt = ct % 128;
    let env = wg_eval_env(ctx, plan, t, lay.trips());
    let (row, col) = wg_cell_coord(ctx, plan, ct, k);
    let (dr, dc) = wg::d_coord(lt, k);
    lemma_wg_d_coord_injective(lay.cons_wgs as int, lay.tile_n as int, (cwg, lt, k), (cwg, lt, k));
    assert(0 <= dr < 64 && 0 <= dc < (lay.tile_n as int));
    assert(env.cons_wg() == cwg && env.wg_warp() == lt / 32 && env.lane() == lt % 32) by {
        lemma_fundamental_div_mod(ct, 128);
        lemma_fundamental_div_mod(t, 128);
        lemma_fundamental_div_mod(t, 32);
        lemma_fundamental_div_mod(lt, 32);
        assert(t / 128 == 1 + cwg && t % 128 == lt && lt / 32 == (t % 128) / 32 && t % 32 == lt
            % 32);
    }
    let ro = 8 * ((k % 4) / 2);
    let co = 8 * (k / 4) + (k % 2);
    assert(row == env.wg_m_base() + env.wg_warp() * 16 + (env.lane() / 4) + ro && col
        == env.n_base() + 2 * (env.lane() % 4) + co) by {
        assert(dr == 16 * (lt / 32) + ((lt % 32) / 4) + ro && dc == 8 * (k / 4) + 2 * ((lt % 32)
            % 4) + (k % 2));
        assert(env.wg_m_base() == (ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int) + cwg
            * 64);
        assert(env.n_base() == (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int));
    }
    assert(0 <= row < (lay.m_val as int) && 0 <= col < (lay.n_val as int)) by {
        reveal(WgEvalEnv::valid);
        reveal(wg_plan_valid);
        reveal(wg_layout_valid);
        let cy = ctx.ctx0().coords.cta_y as int;
        let cx = ctx.ctx0().coords.cta_x as int;
        assert((cy + 1) * (lay.tile_m as int) == cy * (lay.tile_m as int) + (lay.tile_m as int) && (
        cx + 1) * (lay.tile_n as int) == cx * (lay.tile_n as int) + (lay.tile_n as int))
            by (nonlinear_arith);
    }
    lemma_wg_plan_env_valid(ctx, plan, 0, 0);
    assert(lay.m_val > 0 && lay.n_val > 0) by {
        reveal(wg_plan_valid);
        reveal(wg_layout_valid);
    }
    let sh = seq![lay.m_val as int, lay.n_val as int];
    let pos = seq![row, col];
    assert(buffer_shape(&ctx.s, &ctx.inp, lay.out_buf as int) =~= sh && buffer_dtype_at(
        &ctx.s,
        lay.out_buf as int,
    ) == lay.out_dtype && (lay.out_dtype is F32 || lay.out_dtype is Bf16) && lay.out_param_id
        == lay.out_buf && (lay.out_buf as int) < ctx.s.domain.buffers@.len() && buffer_interval(
        &ctx.s,
        &ctx.l,
        &ctx.inp,
        ctx.ctx0(),
        lay.out_buf,
    )) by {
        reveal(WgCtx::wf);
        reveal(wg_plan_valid);
        reveal(wg_prelude_valid);
        reveal(wg_layout_valid);
        reveal(binding);
        reveal(ContractionSpec::valid);
        assert(buffer_interval(&ctx.s, &ctx.l, &ctx.inp, ctx.base, lay.out_buf));
        assert(buffer_shape(&ctx.s, &ctx.inp, lay.out_buf as int) =~= seq![
            lay.m_val as int,
            lay.n_val as int,
        ]);
    }
    let eb = lay.elem_bytes() as int;
    assert(offset(sh, pos) == row * (lay.n_val as int) + col && size(sh) == (lay.m_val as nat) * (
    lay.n_val as nat)) by {
        reveal_with_fuel(offset, 4);
        reveal_with_fuel(size, 4);
        assert(sh.skip(1) =~= seq![lay.n_val as int] && sh.skip(1).skip(1) =~= Seq::<int>::empty());
        assert(pos.skip(1) =~= seq![col] && pos.skip(1).skip(1) =~= Seq::<int>::empty());
        let s1 = sh.skip(1);
        let p1 = pos.skip(1);
        assert(size(s1.skip(1)) == 1 && size(s1) == lay.n_val as nat * 1);
        assert(size(sh) == lay.m_val as nat * lay.n_val as nat);
        assert(offset(s1.skip(1), p1.skip(1)) == 0 && offset(s1, p1) == col * 1 + 0);
        assert(offset(sh, pos) == row * (lay.n_val as nat) + col);
    }
    let ga = cell_address(&ctx.s, &ctx.inp, ctx.ctx0(), lay.out_buf, pos);
    let base = ctx.ctx0().params_u64[lay.out_buf] as int;
    assert(0 <= row * (lay.n_val as int) + col && row * (lay.n_val as int) + col + 1 <= (
    lay.m_val as int) * (lay.n_val as int)) by (nonlinear_arith)
        requires
            0 <= row < (lay.m_val as int),
            0 <= col < (lay.n_val as int),
    ;
    lemma_address(lay.out_dtype, base, offset(sh, pos));
    lemma_address(lay.out_dtype, base, size(sh) as int);
    assert(buffer_shape(&ctx.s, &ctx.inp, lay.out_buf as int) == sh);
    assert(eb == element::width(lay.out_dtype) as int);
    assert(ga == base + (row * (lay.n_val as int) + col) * eb);
    assert(base % eb == 0 && 0 <= ga && ga + eb <= 18446744073709551616) by {
        assert((lay.m_val as int) * (lay.n_val as int) * eb == eb * ((lay.m_val as int) * (
        lay.n_val as int))) by (nonlinear_arith);
        if lay.out_dtype is Bf16 {
            assert(eb == 2);
        } else {
            assert(eb == 4);
        }
        assert(buffer_end(&ctx.s, &ctx.inp, ctx.ctx0(), lay.out_buf) == base + ((lay.m_val as int)
            * (lay.n_val as int)) * eb);
        assert(ga + eb <= base + ((lay.m_val as int) * (lay.n_val as int)) * eb)
            by (nonlinear_arith)
            requires
                ga == base + (row * (lay.n_val as int) + col) * eb,
                row * (lay.n_val as int) + col + 1 <= (lay.m_val as int) * (lay.n_val as int),
                eb > 0,
        ;
    }
    assert(0 <= ro <= 8 && 0 <= co <= 64);
    assert(env.ctx.params_u64[lay.out_param_id] as int == base);
    lemma_fundamental_div_mod(base, eb);
    assert(ga == (base / eb + (row * (lay.n_val as int) + col)) * eb) by (nonlinear_arith)
        requires
            ga == base + (row * (lay.n_val as int) + col) * eb,
            base == eb * (base / eb),
    ;
    lemma_mod_multiples_basic(base / eb + (row * (lay.n_val as int) + col), eb);
}

/// Extract `WgGlobalStoreArgs` and output-accuracy proof at `GlobalStore` site `k`.
pub proof fn lemma_unique_cell(ctx: WgCtx, plan: WgPlan, ct: int, k: int, ct2: int, j: int)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        0 <= ct < plan.layout.cons_threads(),
        0 <= ct2 < plan.layout.cons_threads(),
        0 <= k < plan.layout.num_acc(),
        0 <= j < plan.layout.num_acc(),
        ({
            let (r, c) = wg_cell_coord(ctx, plan, ct, k);
            let (r2, c2) = wg_cell_coord(ctx, plan, ct2, j);
            cell_address(&ctx.s, &ctx.inp, ctx.ctx0(), plan.layout.out_buf, seq![r, c])
                == cell_address(&ctx.s, &ctx.inp, ctx.ctx0(), plan.layout.out_buf, seq![r2, c2])
        }),
    ensures
        ct == ct2 && k == j,
{
    lemma_wg_out_addr_eq(ctx, plan, ct, k);
    lemma_wg_out_addr_eq(ctx, plan, ct2, j);
    lemma_cons_wg_pc_order(ctx, plan);
    let lay = plan.layout;
    let (r, c) = wg_cell_coord(ctx, plan, ct, k);
    let (r2, c2) = wg_cell_coord(ctx, plan, ct2, j);
    if r != r2 || c != c2 {
        reveal(WgCtx::wf);
        reveal(wg_plan_valid);
        reveal(wg_prelude_valid);
        reveal(wg_layout_valid);
        reveal(ContractionSpec::valid);
        assert(buffer_shape(&ctx.s, &ctx.inp, lay.out_buf as int) =~= seq![
            lay.m_val as int,
            lay.n_val as int,
        ]);
        assert(seq![r, c] != seq![r2, c2]);
        crate::tiled::cta_family::lemma_binding_cells_disjoint(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.base,
            ctx.mem,
            lay.out_buf,
            seq![r, c],
            lay.out_buf,
            seq![r2, c2],
        );
    }
    lemma_wg_d_coord_injective(
        lay.cons_wgs as int,
        lay.tile_n as int,
        (ct / 128, ct % 128, k),
        (ct2 / 128, ct2 % 128, j),
    );
}

} // verus!
