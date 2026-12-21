//! Output-coordinate bijection and terminal CTA-family obligation assembly.
use super::cta_common::*;
use super::plan::*;
use super::ring_complete::*;
use super::ring_layout::*;
use super::ring_service::*;
use super::ring_state::*;
use super::ring_steps::*;
use super::ring_tma::*;
use super::sym_step::*;
use super::sym_val::*;
use crate::tiled::contraction_eval::*;
use crate::tiled::cta_family::*;
use crate::tiled::ctx::*;
use crate::tiled::dot_error::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::effects::element;
use verikernel_model::fragments::warpgroup as wg;
use verikernel_model::global_effects::*;
use verikernel_model::hardware::scalar::*;
use verikernel_model::hardware::*;
use verikernel_model::ideal::IdealValues;
use verikernel_model::interference::*;
use verikernel_model::ir::*;
use verikernel_model::launch::placement::{self, Placement};
use verikernel_model::launch::*;
use verikernel_model::machine::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use verimath_model::analysis::{ring, Cut};
use verimath_model::number::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::{OpSpec, Storage};
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;
use vstd::set_lib::*;

verus! {

/// Exact inverse of `acc_local_coord(kind, lt, ai)` on `[0, tile_m) x [0, tile_n)`.
pub open spec fn local_coord_owner(kind: PipelineKind, r_loc: int, c_loc: int) -> (int, nat) {
    match kind {
        PipelineKind::WgmmaSs { .. } => {
            let (t, i) = wg::d_slot(r_loc, c_loc);
            (t, i as nat)
        },
        PipelineKind::MmaSync { n_panels, .. } => {
            let mp = r_loc / 16;
            let r16 = r_loc % 16;
            let np = c_loc / 8;
            let c8 = c_loc % 8;
            let lt = 4 * (r16 % 8) + (c8 / 2);
            let j = 2 * (r16 / 8) + (c8 % 2);
            let ai = 4 * (mp * (n_panels as int) + np) + j;
            (lt, ai as nat)
        },
    }
}

#[verifier::rlimit(60)]
pub proof fn lemma_local_coord_bijection(kind: PipelineKind, rl: RingLayout, r_loc: int, c_loc: int)
    requires
        match kind {
            PipelineKind::WgmmaSs { n_dim, .. } => rl.num_threads == 128 && rl.tile_m == 64
                && rl.tile_n == n_dim && (n_dim == 8 || n_dim == 16 || n_dim == 32 || n_dim == 64),
            PipelineKind::MmaSync { m_panels, n_panels, .. } => rl.num_threads == 32 && (m_panels
                == 1 || m_panels == 2) && (n_panels == 1 || n_panels == 2 || n_panels == 4)
                && rl.tile_m == 16 * m_panels && rl.tile_n == 8 * n_panels,
        },
        0 <= r_loc < rl.tile_m as int,
        0 <= c_loc < rl.tile_n as int,
    ensures
        ({
            let (lt, ai) = local_coord_owner(kind, r_loc, c_loc);
            &&& 0 <= lt < rl.num_threads as int
            &&& ai < kind.num_acc()
            &&& acc_local_coord(kind, lt, ai) == (r_loc, c_loc)
        }),
{
    match kind {
        PipelineKind::WgmmaSs { n_dim, .. } => {
            let (t, i) = wg::d_slot(r_loc, c_loc);
            let warp = r_loc / 16;
            let r16 = r_loc % 16;
            let group = r16 / 8;
            let quad = r16 % 8;
            let blk8 = c_loc / 8;
            let c8 = c_loc % 8;
            let pair = c8 / 2;
            let sub = c8 % 2;
            assert(0 <= warp < 4 && 0 <= group < 2 && 0 <= quad < 8 && 0 <= pair < 4 && 0 <= sub < 2
                && 0 <= blk8 < (n_dim as int) / 8);
            assert(t == 32 * warp + 4 * quad + pair && i == 4 * blk8 + 2 * group + sub);
            assert(t / 32 == warp && (t % 32) / 4 == quad && t % 4 == pair);
            assert(i / 4 == blk8 && (i % 4) / 2 == group && i % 2 == sub);
        },
        PipelineKind::MmaSync { m_panels, n_panels, .. } => {
            let mp = r_loc / 16;
            let r16 = r_loc % 16;
            let np = c_loc / 8;
            let c8 = c_loc % 8;
            let lt = 4 * (r16 % 8) + (c8 / 2);
            let j = 2 * (r16 / 8) + (c8 % 2);
            let panel = mp * (n_panels as int) + np;
            let ai = 4 * panel + j;
            assert(0 <= mp < m_panels as int && 0 <= np < n_panels as int && 0 <= r16 < 16 && 0
                <= c8 < 8 && 0 <= j < 4 && 0 <= lt < 32);
            assert(0 <= panel < (m_panels as int) * (n_panels as int)) by (nonlinear_arith)
                requires
                    0 <= mp < m_panels as int && 0 <= np < n_panels as int,
                    panel == mp * (n_panels as int) + np,
            ;
            assert((ai as nat) < kind.num_acc()) by (nonlinear_arith)
                requires
                    0 <= panel < (m_panels as int) * (n_panels as int),
                    0 <= j < 4 && ai == 4 * panel + j,
                    kind.num_acc() == 4 * (m_panels as nat) * (n_panels as nat),
            ;
            lemma_fundamental_div_mod_converse(ai, 4, panel, j);
            lemma_fundamental_div_mod_converse(panel, n_panels as int, mp, np);
            assert(lt / 32 == 0 && (lt % 32) / 4 == r16 % 8 && lt % 4 == c8 / 2);
            assert(j / 2 == r16 / 8 && j % 2 == c8 % 2);
        },
    }
}

pub proof fn lemma_local_coord_injective(kind: PipelineKind, rl: RingLayout, lt: int, ai: nat)
    requires
        match kind {
            PipelineKind::WgmmaSs { n_dim, .. } => rl.num_threads == 128 && rl.tile_m == 64
                && rl.tile_n == n_dim && (n_dim == 8 || n_dim == 16 || n_dim == 32 || n_dim == 64),
            PipelineKind::MmaSync { m_panels, n_panels, .. } => rl.num_threads == 32 && (m_panels
                == 1 || m_panels == 2) && (n_panels == 1 || n_panels == 2 || n_panels == 4)
                && rl.tile_m == 16 * m_panels && rl.tile_n == 8 * n_panels,
        },
        0 <= lt < rl.num_threads as int,
        ai < kind.num_acc(),
    ensures
        ({
            let (r_loc, c_loc) = acc_local_coord(kind, lt, ai);
            &&& 0 <= r_loc < rl.tile_m as int
            &&& 0 <= c_loc < rl.tile_n as int
            &&& local_coord_owner(kind, r_loc, c_loc) == (lt, ai)
        }),
{
    let (r_loc, c_loc) = acc_local_coord(kind, lt, ai);
    match kind {
        PipelineKind::WgmmaSs { n_dim, .. } => {
            let warp = lt / 32;
            let lane = lt % 32;
            let quad = lane / 4;
            let pair = lane % 4;
            let blk8 = (ai as int) / 4;
            let group = ((ai as int) % 4) / 2;
            let sub = (ai as int) % 2;
            assert(0 <= warp < 4 && 0 <= quad < 8 && 0 <= pair < 4 && 0 <= group < 2 && 0 <= sub < 2
                && 0 <= blk8 < (n_dim as int) / 8);
            assert(r_loc == 16 * warp + 8 * group + quad && c_loc == 8 * blk8 + 2 * pair + sub);
            assert(r_loc / 16 == warp && (r_loc % 16) / 8 == group && (r_loc % 16) % 8 == quad);
            assert(c_loc / 8 == blk8 && (c_loc % 8) / 2 == pair && (c_loc % 8) % 2 == sub);
            assert(32 * warp + 4 * quad + pair == lt);
            assert(4 * blk8 + 2 * group + sub == ai as int);
        },
        PipelineKind::MmaSync { m_panels, n_panels, .. } => {
            let quad = lt / 4;
            let pair = lt % 4;
            let panel = (ai as int) / 4;
            let j = (ai as int) % 4;
            let mp = panel / (n_panels as int);
            let np = panel % (n_panels as int);
            assert(0 <= panel < (m_panels as int) * (n_panels as int)) by (nonlinear_arith)
                requires
                    0 <= ai < 4 * (m_panels as int) * (n_panels as int),
                    panel == (ai as int) / 4,
            ;
            assert(0 <= mp < m_panels as int) by {
                lemma_fundamental_div_mod(panel, n_panels as int);
                lemma_mod_bound(panel, n_panels as int);
                assert(mp < m_panels as int) by (nonlinear_arith)
                    requires
                        panel == (n_panels as int) * mp + np,
                        0 <= np && panel < (m_panels as int) * (n_panels as int),
                        n_panels > 0,
                ;
            }
            assert(0 <= np < n_panels as int && 0 <= quad < 8 && 0 <= pair < 4 && 0 <= j < 4);
            assert(r_loc == 16 * mp + 8 * (j / 2) + quad && c_loc == 8 * np + 2 * pair + (j % 2));
            assert(r_loc / 16 == mp && (r_loc % 16) / 8 == j / 2 && (r_loc % 16) % 8 == quad);
            assert(c_loc / 8 == np && (c_loc % 8) / 2 == pair && (c_loc % 8) % 2 == j % 2);
            lemma_fundamental_div_mod(panel, n_panels as int);
            assert(4 * (mp * (n_panels as int) + np) + (2 * (j / 2) + (j % 2)) == ai as int);
        },
    }
}

/// Map `(cta_m, cta_n, cta_b)` to linear CTA index `c = (cz * gy + cy) * gx + cx`.
pub open spec fn cta_of_tile(
    l: &CoreLaunch,
    inp: &InputState,
    rl: RingLayout,
    cta_m: int,
    cta_n: int,
    cta_b: int,
) -> int {
    let gx = grid_extent_at(l, inp, 0) as int;
    let gy = grid_extent_at(l, inp, 1) as int;
    let cx = if rl.m_axis is X {
        cta_m
    } else if rl.n_axis is X {
        cta_n
    } else if rl.batch_dim matches Some((GridAxis::X, _)) {
        cta_b
    } else {
        0int
    };
    let cy = if rl.m_axis is Y {
        cta_m
    } else if rl.n_axis is Y {
        cta_n
    } else if rl.batch_dim matches Some((GridAxis::Y, _)) {
        cta_b
    } else {
        0int
    };
    let cz = if rl.m_axis is Z {
        cta_m
    } else if rl.n_axis is Z {
        cta_n
    } else if rl.batch_dim matches Some((GridAxis::Z, _)) {
        cta_b
    } else {
        0int
    };
    (cz * gy + cy) * gx + cx
}

pub open spec fn pipe_owner_of(
    l: &CoreLaunch,
    inp: &InputState,
    plan: &PipelinePlan,
    cta_runs: Seq<Seq<CtaState>>,
    pos: Shape,
) -> (int, int, int) {
    let num_acc = plan.kind.num_acc();
    let is_3d = plan.rl.batch_dim is Some;
    let r = if is_3d {
        1int
    } else {
        0int
    };
    let b_v = if is_3d {
        pos[0]
    } else {
        0int
    };
    let row = pos[r];
    let col = pos[r + 1];
    let c = cta_of_tile(
        l,
        inp,
        plan.rl,
        row / (plan.rl.tile_m as int),
        col / (plan.rl.tile_n as int),
        b_v,
    );
    let (lt, ai) = local_coord_owner(
        plan.kind,
        row % (plan.rl.tile_m as int),
        col % (plan.rl.tile_n as int),
    );
    let si = choose|si: int| 0 <= si < num_acc && plan.store_sites@[si].acc_idx == ai as u32;
    (c, lt, (cta_runs[c].last().events[lt].len() as int) - (num_acc as int) + si)
}

pub open spec fn pipe_ideal_of(inp: &InputState, plan: &PipelinePlan, pos: Shape) -> Cut {
    let is_3d = plan.rl.batch_dim is Some;
    let r = if is_3d {
        1int
    } else {
        0int
    };
    let k_full = plan.cs.k_dim.eval(inp) as nat;
    plan.cs.epilogue.apply_cut(
        Cut::point(
            contraction_exact_real(
                inp,
                plan.cs.lhs_buf as int,
                plan.cs.rhs_buf as int,
                pos.subrange(0, r),
                pos[r],
                pos[r + 1],
                k_full,
            ),
        ),
    )
}

/// Isolated extraction of one stored output cell's obligations from `pipe_stores_ok`,
/// avoiding `cta_runs` / `grid_contexts` / `geo_valid` / `sites_valid` quantifier clutter.
proof fn lemma_pipe_stores_ok_extract(
    s: &OpSpec,
    inp: &InputState,
    base: ThreadContext,
    ctx0: ThreadContext,
    plan: &PipelinePlan,
    last: CtaState,
    g: PipeGhost,
    lt: int,
    ai: nat,
    i: int,
)
    requires
        0 <= lt < plan.rl.num_threads as int,
        ai < plan.kind.num_acc(),
        g.store_done[lt].contains(ai),
        g.store_ev_idx[lt][ai] == i,
        buffer_dtype_at(s, plan.cs.out_buf as int) == plan.cs.out_dtype,
        pipe_stores_ok(s, inp, base, ctx0, plan, last, g),
    ensures
        ({
            let out_buf = plan.cs.out_buf;
            let pos = acc_global_pos(plan.rl, plan.kind, ctx0, lt, ai);
            let d = buffer_dtype_at(s, out_buf as int);
            let is_3d = plan.rl.batch_dim is Some;
            let r = if is_3d {
                1int
            } else {
                0int
            };
            &&& 0 <= i < last.events[lt].len()
            &&& {
                let e = last.events[lt][i];
                let bits = le_bytes_to_bits(e.bytes);
                let ref_v = eval_expr(s, inp, pos, Seq::empty(), &s.math.outputs@[0].body);
                &&& e.is_write
                &&& event_at(s, inp, base, e, out_buf, pos)
                &&& valid_event_data(e)
                &&& d.finite(bits)
                &&& (!s.numerics.require_finite || reference_finite_storable(d, ref_v))
                &&& match resolved_policy(s, out_buf as int) {
                    Some(pol) => value_within(&pol, d.decode(bits), ref_v),
                    None => false,
                }
                &&& (cta_batch_prefix(plan.rl, ctx0) == pos.subrange(0, r) ==> {
                    &&& last.global_ideal.get(cell_address(s, inp, base, out_buf, pos)) == Some(
                        pipe_ideal_of(inp, plan, pos),
                    )
                    &&& quantity::agrees(ref_v, Some(pipe_ideal_of(inp, plan, pos)))
                })
            }
        }),
{
    reveal(pipe_stores_ok);
}

/// Isolated coordinate-to-owner locator for `lemma_terminal_owner_one`: resolves `(c, lt, ai, si)`
/// and proves `acc_global_pos == pos` without `cta_runs`, `eval_expr`, or `Cut` in scope.
#[verifier::rlimit(60)]
proof fn lemma_terminal_owner_locate(vc: TiledVerifyCtx, plan: &PipelinePlan, pos: Shape) -> (res: (
    int,
    int,
    nat,
    int,
))
    requires
        plan.valid(&vc.s, &vc.p, &vc.l, kernel_lines(&vc.p)),
        vc.wf(),
        inside(buffer_shape(&vc.s, &vc.inp, plan.cs.out_buf as int), pos),
    ensures
        ({
            let s = &vc.s;
            let l = &vc.l;
            let inp = &vc.inp;
            let (c, lt, ai, si) = res;
            let num_acc = plan.kind.num_acc();
            let is_3d = plan.rl.batch_dim is Some;
            let r = if is_3d {
                1int
            } else {
                0int
            };
            let b_v = if is_3d {
                pos[0]
            } else {
                0int
            };
            let row = pos[r];
            let col = pos[r + 1];
            let members = cta_members(l, vc.contexts(), c);
            &&& c == cta_of_tile(
                l,
                inp,
                plan.rl,
                row / (plan.rl.tile_m as int),
                col / (plan.rl.tile_n as int),
                b_v,
            )
            &&& (lt, ai) == local_coord_owner(
                plan.kind,
                row % (plan.rl.tile_m as int),
                col % (plan.rl.tile_n as int),
            )
            &&& 0 <= c < grid_ctas(l, inp) as int
            &&& 0 <= lt < block_threads(l) as int
            &&& 0 <= lt < plan.rl.num_threads as int
            &&& ai < num_acc
            &&& 0 <= si < num_acc as int
            &&& plan.store_sites@.len() == num_acc
            &&& plan.loop_exit_pc < plan.ret_pc
            &&& (forall|k: int|
                0 <= k < num_acc ==> (#[trigger] plan.store_sites@[k]).pc < plan.ret_pc)
            &&& plan.store_sites@[si].acc_idx == ai as u32
            &&& plan.store_sites@[si].acc_idx as nat == ai
            &&& si == (choose|k: int| 0 <= k < num_acc && plan.store_sites@[k].acc_idx == ai as u32)
            &&& members.len() > 0
            &&& buffer_dtype_at(s, plan.cs.out_buf as int) == plan.cs.out_dtype
            &&& acc_global_pos(plan.rl, plan.kind, members[0], lt, ai) == pos
            &&& cta_batch_prefix(plan.rl, members[0]) == pos.subrange(0, r)
        }),
{
    let s = &vc.s;
    let p = &vc.p;
    let l = &vc.l;
    let inp = &vc.inp;
    let base = vc.base;
    let mem = vc.mem;
    let choices = vc.choices;
    let svc = vc.svc;
    assert(binding(s, l, inp, base, mem) && grid_geometry(s, l, inp) && async_service_configured(
        l,
        inp,
        svc,
    )) by {
        reveal(TiledVerifyCtx::wf);
    }
    lemma_plan_rl_kind_valid(plan, s, p, l, kernel_lines(p));
    let contexts = vc.contexts();
    let num_acc = plan.kind.num_acc();
    let is_3d = plan.rl.batch_dim is Some;
    let r = if is_3d {
        1int
    } else {
        0int
    };
    let b_v = if is_3d {
        pos[0]
    } else {
        0int
    };
    let row = pos[r];
    let col = pos[r + 1];
    assert(plan.rl.tile_m > 0 && plan.rl.tile_n > 0 && block_threads(l) == plan.rl.num_threads
        && buffer_dtype_at(s, plan.cs.out_buf as int) == plan.cs.out_dtype && pos.len() == (
    if is_3d {
        3int
    } else {
        2int
    }) && 0 <= row < plan.cs.m_dim.eval(inp) && 0 <= col < plan.cs.n_dim.eval(inp)
        && match plan.rl.batch_dim {
        None => b_v == 0,
        Some((_, bd)) => 0 <= b_v < bd.eval(inp),
    }) by {
        reveal(PipelinePlan::geo_valid);
        reveal(binding);
        let sh = buffer_shape(s, inp, plan.cs.out_buf as int);
        match plan.rl.batch_dim {
            None => {
                assert(plan.cs.batch_dims@.len() == 0);
                assert(eval_dims(plan.cs.batch_dims@, inp) =~= Seq::<int>::empty());
                assert(sh =~= seq![plan.cs.m_dim.eval(inp), plan.cs.n_dim.eval(inp)]);
            },
            Some((_, bd)) => {
                assert(plan.cs.batch_dims@.len() == 1 && plan.cs.batch_dims@[0] == bd);
                assert(eval_dims(plan.cs.batch_dims@, inp) =~= seq![bd.eval(inp)]);
                assert(sh =~= seq![bd.eval(inp), plan.cs.m_dim.eval(inp), plan.cs.n_dim.eval(inp)]);
            },
        }
    }
    let cm = row / (plan.rl.tile_m as int);
    let cn = col / (plan.rl.tile_n as int);
    let rl_m = row % (plan.rl.tile_m as int);
    let rl_n = col % (plan.rl.tile_n as int);
    lemma_fundamental_div_mod(row, plan.rl.tile_m as int);
    lemma_mod_bound(row, plan.rl.tile_m as int);
    lemma_fundamental_div_mod(col, plan.rl.tile_n as int);
    lemma_mod_bound(col, plan.rl.tile_n as int);
    assert(0 <= cm && cm * (plan.rl.tile_m as int) < plan.cs.m_dim.eval(inp) && 0 <= cn && cn * (
    plan.rl.tile_n as int) < plan.cs.n_dim.eval(inp)) by (nonlinear_arith)
        requires
            0 <= row < plan.cs.m_dim.eval(inp),
            0 <= col < plan.cs.n_dim.eval(inp),
            plan.rl.tile_m > 0 && plan.rl.tile_n > 0,
            row == (plan.rl.tile_m as int) * cm + rl_m,
            0 <= rl_m < plan.rl.tile_m as int,
            col == (plan.rl.tile_n as int) * cn + rl_n,
            0 <= rl_n < plan.rl.tile_n as int,
    ;
    lemma_local_coord_bijection(plan.kind, plan.rl, rl_m, rl_n);
    let (lt, ai) = local_coord_owner(plan.kind, rl_m, rl_n);
    let c = cta_of_tile(l, inp, plan.rl, cm, cn, b_v);
    assert(0 <= c < grid_ctas(l, inp) as int) by {
        reveal(binding);
        lemma_cta_of_tile_bounds(s, p, l, inp, plan, cm, cn, b_v);
    }
    lemma_grid_ctx_env_valid(s, p, l, inp, base, mem, choices, svc, plan, c, lt);
    let members = cta_members(l, contexts, c);
    assert(plan.rl.m_axis.eval(members[0]) == cm && plan.rl.n_axis.eval(members[0]) == cn
        && match plan.rl.batch_dim {
        None => true,
        Some((ba, _)) => ba.eval(members[0]) == b_v,
    }) by {
        reveal(binding);
        lemma_cta_of_tile_eval(s, p, l, inp, plan, members[0], c, cm, cn, b_v);
    }
    assert(cm * (plan.rl.tile_m as int) + rl_m == row && cn * (plan.rl.tile_n as int) + rl_n == col)
        by (nonlinear_arith)
        requires
            row == (plan.rl.tile_m as int) * cm + rl_m,
            col == (plan.rl.tile_n as int) * cn + rl_n,
    ;
    assert(acc_local_coord(plan.kind, lt, ai) == (rl_m, rl_n));
    assert(acc_global_pos(plan.rl, plan.kind, members[0], lt, ai) =~= pos);
    assert(cta_batch_prefix(plan.rl, members[0]) =~= pos.subrange(0, r));
    assert(plan.store_sites@.len() == num_acc && plan.loop_exit_pc < plan.ret_pc && (forall|k: int|
        0 <= k < num_acc ==> (#[trigger] plan.store_sites@[k]).pc < plan.ret_pc) && exists|si: int|
        0 <= si < num_acc && (#[trigger] plan.store_sites@[si]).acc_idx == ai as u32) by {
        reveal(PipelinePlan::sites_valid);
        assert(has_store_site(plan.store_sites@, ai as u32));
        reveal(has_store_site);
    }
    let si = choose|k: int| 0 <= k < num_acc && plan.store_sites@[k].acc_idx == ai as u32;
    (c, lt, ai, si)
}

proof fn lemma_terminal_owner_one(
    vc: TiledVerifyCtx,
    plan: &PipelinePlan,
    cta_runs: Seq<Seq<CtaState>>,
    ghosts: Seq<PipeGhost>,
    pos: Shape,
)
    requires
        plan.valid(&vc.s, &vc.p, &vc.l, kernel_lines(&vc.p)),
        vc.wf(),
        cta_runs.len() == grid_ctas(&vc.l, &vc.inp),
        ghosts.len() == grid_ctas(&vc.l, &vc.inp),
        forall|c: int|
            0 <= c < cta_runs.len() ==> {
                let run = #[trigger] cta_runs[c];
                let members = cta_members(&vc.l, vc.contexts(), c);
                &&& run.len() >= 1
                &&& cta_state_shapes(run.last(), plan.rl.num_threads as nat)
                &&& (forall|t: int|
                    0 <= t < plan.rl.num_threads as int ==> run.last().threads[t].pc
                        == plan.ret_pc as nat)
                &&& pipe_events_ok(
                    &vc.s,
                    &vc.l,
                    &vc.inp,
                    vc.base,
                    members[0],
                    plan,
                    run.last(),
                    ghosts[c],
                )
            },
        inside(buffer_shape(&vc.s, &vc.inp, plan.cs.out_buf as int), pos),
    ensures
        ({
            let s = &vc.s;
            let l = &vc.l;
            let inp = &vc.inp;
            let base = vc.base;
            let out_buf = plan.cs.out_buf;
            let (c, lt, i) = pipe_owner_of(l, inp, plan, cta_runs, pos);
            let d = buffer_dtype_at(s, out_buf as int);
            &&& 0 <= c < cta_runs.len()
            &&& 0 <= lt < block_threads(l) as int
            &&& 0 <= i < cta_runs[c].last().events[lt].len()
            &&& {
                let e = cta_runs[c].last().events[lt][i];
                let bits = le_bytes_to_bits(e.bytes);
                let ref_v = eval_expr(s, inp, pos, Seq::empty(), &s.math.outputs@[0].body);
                &&& e.is_write
                &&& event_at(s, inp, base, e, out_buf, pos)
                &&& valid_event_data(e)
                &&& d.finite(bits)
                &&& (!s.numerics.require_finite || reference_finite_storable(d, ref_v))
                &&& match resolved_policy(s, out_buf as int) {
                    Some(pol) => value_within(&pol, d.decode(bits), ref_v),
                    None => false,
                }
                &&& cta_runs[c].last().global_ideal.get(cell_address(s, inp, base, out_buf, pos))
                    == Some(pipe_ideal_of(inp, plan, pos))
                &&& quantity::agrees(ref_v, Some(pipe_ideal_of(inp, plan, pos)))
            }
        }),
{
    let (c, lt, ai, si) = lemma_terminal_owner_locate(vc, plan, pos);
    let num_acc = plan.kind.num_acc();
    let run = cta_runs[c];
    let members = cta_members(&vc.l, vc.contexts(), c);
    assert(run.len() >= 1 && run.last().threads[lt].pc == plan.ret_pc as nat && pipe_store_tail_ok(
        plan,
        run.last(),
        ghosts[c],
    ) && pipe_stores_ok(&vc.s, &vc.inp, vc.base, members[0], plan, run.last(), ghosts[c]));
    assert(plan.store_sites@[si].pc < plan.ret_pc);
    lemma_stores_before_all(plan.store_sites@, num_acc as int, plan.ret_pc as nat);
    let i = (run.last().events[lt].len() as int) - (num_acc as int) + si;
    assert(ghosts[c].store_done[lt].contains(ai) && ghosts[c].store_ev_idx[lt][ai] == i) by {
        reveal(pipe_store_tail_ok);
        let _ = run.last().threads[lt];
        let _ = plan.store_sites@[si];
    }
    lemma_pipe_stores_ok_extract(
        &vc.s,
        &vc.inp,
        vc.base,
        members[0],
        plan,
        run.last(),
        ghosts[c],
        lt,
        ai,
        i,
    );
}

proof fn lemma_terminal_event_one(
    vc: TiledVerifyCtx,
    plan: &PipelinePlan,
    cta_runs: Seq<Seq<CtaState>>,
    ghosts: Seq<PipeGhost>,
    c: int,
    lt: int,
    i: int,
)
    requires
        plan.valid(&vc.s, &vc.p, &vc.l, kernel_lines(&vc.p)),
        vc.wf(),
        cta_runs.len() == grid_ctas(&vc.l, &vc.inp),
        ghosts.len() == grid_ctas(&vc.l, &vc.inp),
        0 <= c < cta_runs.len(),
        0 <= lt < block_threads(&vc.l) as int,
        cta_runs[c].len() >= 1,
        cta_state_shapes(cta_runs[c].last(), plan.rl.num_threads as nat),
        forall|t: int|
            0 <= t < plan.rl.num_threads as int ==> cta_runs[c].last().threads[t].pc
                == plan.ret_pc as nat,
        pipe_events_ok(
            &vc.s,
            &vc.l,
            &vc.inp,
            vc.base,
            cta_members(&vc.l, vc.contexts(), c)[0],
            plan,
            cta_runs[c].last(),
            ghosts[c],
        ),
        0 <= i < cta_runs[c].last().events[lt].len(),
    ensures
        ({
            let s = &vc.s;
            let l = &vc.l;
            let inp = &vc.inp;
            let base = vc.base;
            let out_buf = plan.cs.out_buf;
            let e = cta_runs[c].last().events[lt][i];
            &&& valid_event_data(e)
            &&& if !e.is_write {
                exists|rb: u32, rp: Shape|
                    rb != out_buf && readable_buffer(s, rb as int) && event_at(
                        s,
                        inp,
                        base,
                        e,
                        rb,
                        rp,
                    )
            } else {
                exists|pos: Shape|
                    inside(buffer_shape(s, inp, out_buf as int), pos) && pipe_owner_of(
                        l,
                        inp,
                        plan,
                        cta_runs,
                        pos,
                    ) == (c, lt, i) && event_at(s, inp, base, e, out_buf, pos)
            }
        }),
{
    let s = &vc.s;
    let p = &vc.p;
    let l = &vc.l;
    let inp = &vc.inp;
    let base = vc.base;
    let mem = vc.mem;
    let choices = vc.choices;
    let svc = vc.svc;
    assert(binding(s, l, inp, base, mem) && grid_geometry(s, l, inp) && async_service_configured(
        l,
        inp,
        svc,
    )) by {
        reveal(TiledVerifyCtx::wf);
    }
    assert(block_threads(l) == plan.rl.num_threads) by {
        reveal(PipelinePlan::geo_valid);
    }
    lemma_plan_rl_kind_valid(plan, s, p, l, kernel_lines(p));
    let contexts = grid_contexts(l, inp, base, choices);
    let out_buf = plan.cs.out_buf;
    let num_acc = plan.kind.num_acc();
    lemma_grid_ctx_env_valid(s, p, l, inp, base, mem, choices, svc, plan, c, lt);
    let members = cta_members(l, contexts, c);
    let e = cta_runs[c].last().events[lt][i];
    if !e.is_write {
        assert(valid_event_data(e) && exists|rb: u32, rp: Shape|
            rb != out_buf && readable_buffer(s, rb as int) && event_at(s, inp, base, e, rb, rp))
            by {
            reveal(pipe_events_list_ok);
        }
    } else {
        assert(valid_event_data(e) && exists|ai: nat|
            ai < num_acc && ghosts[c].store_done[lt].contains(ai)
                && ghosts[c].store_ev_idx[lt].dom().contains(ai) && ghosts[c].store_ev_idx[lt][ai]
                == i && event_at(
                s,
                inp,
                base,
                e,
                out_buf,
                acc_global_pos(plan.rl, plan.kind, members[0], lt, ai),
            )) by {
            reveal(pipe_events_list_ok);
        }
        let ai = choose|ai: nat|
            ai < num_acc && ghosts[c].store_done[lt].contains(ai)
                && ghosts[c].store_ev_idx[lt].dom().contains(ai) && ghosts[c].store_ev_idx[lt][ai]
                == i && event_at(
                s,
                inp,
                base,
                e,
                out_buf,
                acc_global_pos(plan.rl, plan.kind, members[0], lt, ai),
            );
        let pos = acc_global_pos(plan.rl, plan.kind, members[0], lt, ai);
        lemma_local_coord_injective(plan.kind, plan.rl, lt, ai);
        assert(cta_of_tile(
            l,
            inp,
            plan.rl,
            plan.rl.m_axis.eval(members[0]),
            plan.rl.n_axis.eval(members[0]),
            match plan.rl.batch_dim {
                None => 0int,
                Some((ba, _)) => ba.eval(members[0]),
            },
        ) == c) by {
            reveal(binding);
            lemma_cta_of_tile_inv(s, p, l, inp, plan, members[0], c);
        }
        assert(plan.store_sites@.len() == num_acc && plan.loop_exit_pc < plan.ret_pc && (forall|
            k: int,
        |
            0 <= k < num_acc ==> (#[trigger] plan.store_sites@[k]).pc < plan.ret_pc) && exists|
            si: int,
        |
            0 <= si < num_acc && (#[trigger] plan.store_sites@[si]).acc_idx == ai as u32) by {
            reveal(PipelinePlan::sites_valid);
            assert(has_store_site(plan.store_sites@, ai as u32));
            reveal(has_store_site);
        }
        let si = choose|si: int|
            0 <= si < num_acc && (#[trigger] plan.store_sites@[si]).acc_idx == ai as u32;
        lemma_stores_before_all(plan.store_sites@, num_acc as int, plan.ret_pc as nat);
        let r = if plan.rl.batch_dim is Some {
            1int
        } else {
            0int
        };
        let (r_loc, c_loc) = acc_local_coord(plan.kind, lt, ai);
        let row = plan.rl.m_axis.eval(members[0]) * (plan.rl.tile_m as int) + r_loc;
        let col = plan.rl.n_axis.eval(members[0]) * (plan.rl.tile_n as int) + c_loc;
        lemma_fundamental_div_mod_converse(
            row,
            plan.rl.tile_m as int,
            plan.rl.m_axis.eval(members[0]),
            r_loc,
        );
        lemma_fundamental_div_mod_converse(
            col,
            plan.rl.tile_n as int,
            plan.rl.n_axis.eval(members[0]),
            c_loc,
        );
        assert(pos[r] == row && pos[r + 1] == col);
        assert(local_coord_owner(
            plan.kind,
            row % (plan.rl.tile_m as int),
            col % (plan.rl.tile_n as int),
        ) == (lt, ai));
        assert(ghosts[c].store_ev_idx[lt][ai] == (cta_runs[c].last().events[lt].len() as int) - (
        num_acc as int) + si) by {
            reveal(pipe_store_tail_ok);
            let _ = cta_runs[c].last().threads[lt];
        }
        assert(pipe_owner_of(l, inp, plan, cta_runs, pos) == (c, lt, i));
        assert(inside(buffer_shape(s, inp, out_buf as int), pos)) by {
            reveal(PipelinePlan::geo_valid);
            reveal(binding);
        }
    }
}

proof fn lemma_terminal_global_ideal_one(
    vc: TiledVerifyCtx,
    plan: &PipelinePlan,
    cta_runs: Seq<Seq<CtaState>>,
    ghosts: Seq<PipeGhost>,
    c: int,
    a: int,
)
    requires
        plan.valid(&vc.s, &vc.p, &vc.l, kernel_lines(&vc.p)),
        vc.wf(),
        cta_runs.len() == grid_ctas(&vc.l, &vc.inp),
        ghosts.len() == grid_ctas(&vc.l, &vc.inp),
        0 <= c < cta_runs.len(),
        cta_runs[c].len() >= 1,
        cta_state_shapes(cta_runs[c].last(), plan.rl.num_threads as nat),
        pipe_events_ok(
            &vc.s,
            &vc.l,
            &vc.inp,
            vc.base,
            cta_members(&vc.l, vc.contexts(), c)[0],
            plan,
            cta_runs[c].last(),
            ghosts[c],
        ),
        cta_runs[c].last().global_ideal.dom().contains(a),
    ensures
        exists|pos: Shape|
            inside(buffer_shape(&vc.s, &vc.inp, plan.cs.out_buf as int), pos) && pipe_owner_of(
                &vc.l,
                &vc.inp,
                plan,
                cta_runs,
                pos,
            ).0 == c && a == cell_address(&vc.s, &vc.inp, vc.base, plan.cs.out_buf, pos),
{
    let s = &vc.s;
    let p = &vc.p;
    let l = &vc.l;
    let inp = &vc.inp;
    let base = vc.base;
    let mem = vc.mem;
    let choices = vc.choices;
    let svc = vc.svc;
    reveal(TiledVerifyCtx::wf);
    reveal(PipelinePlan::geo_valid);
    assert(binding(s, l, inp, base, mem) && grid_geometry(s, l, inp) && async_service_configured(
        l,
        inp,
        svc,
    ) && input_valid(s, inp)) by {
        reveal(TiledVerifyCtx::wf);
        reveal(binding);
    }
    assert(block_threads(l) == plan.rl.num_threads) by {
        reveal(PipelinePlan::geo_valid);
    }
    lemma_plan_rl_kind_valid(plan, s, p, l, kernel_lines(p));
    let contexts = grid_contexts(l, inp, base, choices);
    let out_buf = plan.cs.out_buf;
    let num_acc = plan.kind.num_acc();
    lemma_grid_ctx_env_valid(s, p, l, inp, base, mem, choices, svc, plan, c, 0);
    let members = cta_members(l, contexts, c);
    reveal(pipe_global_ideal_dom_ok);
    let (lt, ai) = choose|t: int, ai: nat|
        0 <= t < plan.rl.num_threads as int && ai < num_acc && ghosts[c].store_done[t].contains(ai)
            && a == cell_address(
            s,
            inp,
            base,
            out_buf,
            acc_global_pos(plan.rl, plan.kind, members[0], t, ai),
        );
    let pos = acc_global_pos(plan.rl, plan.kind, members[0], lt, ai);
    lemma_local_coord_injective(plan.kind, plan.rl, lt, ai);
    lemma_cta_of_tile_inv(s, p, l, inp, plan, members[0], c);
    let r = if plan.rl.batch_dim is Some {
        1int
    } else {
        0int
    };
    let (r_loc, c_loc) = acc_local_coord(plan.kind, lt, ai);
    let row = plan.rl.m_axis.eval(members[0]) * (plan.rl.tile_m as int) + r_loc;
    let col = plan.rl.n_axis.eval(members[0]) * (plan.rl.tile_n as int) + c_loc;
    lemma_fundamental_div_mod_converse(
        row,
        plan.rl.tile_m as int,
        plan.rl.m_axis.eval(members[0]),
        r_loc,
    );
    lemma_fundamental_div_mod_converse(
        col,
        plan.rl.tile_n as int,
        plan.rl.n_axis.eval(members[0]),
        c_loc,
    );
    assert(pos[r] == row && pos[r + 1] == col);
    assert(inside(buffer_shape(s, inp, out_buf as int), pos)) by {
        assert(0 <= row < plan.cs.m_dim.eval(inp)) by (nonlinear_arith)
            requires
                0 <= plan.rl.m_axis.eval(members[0]),
                (plan.rl.m_axis.eval(members[0]) + 1) * (plan.rl.tile_m as int)
                    <= plan.cs.m_dim.eval(inp),
                0 <= r_loc < plan.rl.tile_m as int,
                row == plan.rl.m_axis.eval(members[0]) * (plan.rl.tile_m as int) + r_loc,
        ;
        assert(0 <= col < plan.cs.n_dim.eval(inp)) by (nonlinear_arith)
            requires
                0 <= plan.rl.n_axis.eval(members[0]),
                (plan.rl.n_axis.eval(members[0]) + 1) * (plan.rl.tile_n as int)
                    <= plan.cs.n_dim.eval(inp),
                0 <= c_loc < plan.rl.tile_n as int,
                col == plan.rl.n_axis.eval(members[0]) * (plan.rl.tile_n as int) + c_loc,
        ;
        let sh = buffer_shape(s, inp, out_buf as int);
        match plan.rl.batch_dim {
            None => {
                assert(sh =~= seq![plan.cs.m_dim.eval(inp), plan.cs.n_dim.eval(inp)]);
                assert(pos =~= seq![row, col]);
            },
            Some((ba, bd)) => {
                assert(sh =~= seq![bd.eval(inp), plan.cs.m_dim.eval(inp), plan.cs.n_dim.eval(inp)]);
                assert(pos =~= seq![ba.eval(members[0]), row, col]);
                assert(0 <= ba.eval(members[0]) < bd.eval(inp));
            },
        }
    }
    assert(pipe_owner_of(l, inp, plan, cta_runs, pos).0 == c && inside(
        buffer_shape(s, inp, out_buf as int),
        pos,
    ));
}

/// Shared terminal CTA family obligation assembly invoking `cta_family::lemma_cta_family_to_obligations`.
pub proof fn lemma_pipe_terminal_family(
    vc: TiledVerifyCtx,
    plan: &PipelinePlan,
    cta_runs: Seq<Seq<CtaState>>,
    ghosts: Seq<PipeGhost>,
)
    requires
        plan.valid(&vc.s, &vc.p, &vc.l, kernel_lines(&vc.p)),
        vc.wf(),
        cta_runs.len() == grid_ctas(&vc.l, &vc.inp),
        ghosts.len() == grid_ctas(&vc.l, &vc.inp),
        forall|c: int|
            0 <= c < cta_runs.len() ==> {
                let run = #[trigger] cta_runs[c];
                let members = cta_members(&vc.l, vc.contexts(), c);
                &&& run.len() >= 1
                &&& cta_state_shapes(run.last(), plan.rl.num_threads as nat)
                &&& (forall|t: int|
                    0 <= t < plan.rl.num_threads as int ==> run.last().threads[t].pc
                        == plan.ret_pc as nat)
                &&& pipe_events_ok(
                    &vc.s,
                    &vc.l,
                    &vc.inp,
                    vc.base,
                    members[0],
                    plan,
                    run.last(),
                    ghosts[c],
                )
            },
    ensures
        ({
            let s = &vc.s;
            let p = &vc.p;
            let l = &vc.l;
            let inp = &vc.inp;
            let mem = vc.mem;
            let contexts = vc.contexts();
            let traces = cta_family_traces(l, inp, cta_runs);
            let words = merged_cta_global_ideal(cta_runs);
            let init = spec_initial_state_for_program(p, mem);
            &&& conflict_free(traces)
            &&& grid_event_data(traces)
            &&& cta_global_ideal_unique(cta_runs)
            &&& (forall|t: int|
                0 <= t < traces.len() ==> accesses_allowed(
                    s,
                    inp,
                    contexts[t],
                    #[trigger] traces[t],
                ))
            &&& store_coverage(s, inp, contexts[0], grid_events(traces))
            &&& (forall|after: Map<int, int>| #[trigger]
                grid_completion(mem, after, traces) ==> {
                    &&& ideal_image_matches(
                        s,
                        inp,
                        contexts[0],
                        ThreadState { mem: after, ..init },
                        IdealValues { words, ..verikernel_model::ideal::empty_ideal() },
                    )
                    &&& run_obligations(
                        s,
                        inp,
                        &observation(s, inp, contexts[0], after, traces, Storage::F32),
                    )
                })
        }),
{
    let s = &vc.s;
    let p = &vc.p;
    let l = &vc.l;
    let inp = &vc.inp;
    let base = vc.base;
    let mem = vc.mem;
    let choices = vc.choices;
    let svc = vc.svc;
    reveal(TiledVerifyCtx::wf);
    reveal(PipelinePlan::geo_valid);
    let contexts = vc.contexts();
    let out_buf = plan.cs.out_buf;
    let owner_of = |pos: Shape| pipe_owner_of(l, inp, plan, cta_runs, pos);
    let ideal_of = |pos: Shape| pipe_ideal_of(inp, plan, pos);
    assert(grid_ctas(l, inp) > 0) by {
        reveal(grid_geometry);
        let gx = grid_extent_at(l, inp, 0);
        let gy = grid_extent_at(l, inp, 1);
        let gz = grid_extent_at(l, inp, 2);
        assert(gx * gy * gz >= 1) by (nonlinear_arith)
            requires
                gx >= 1 && gy >= 1 && gz >= 1,
        ;
    }
    lemma_grid_ctx_env_valid(s, p, l, inp, base, mem, choices, svc, plan, 0, 0);
    assert forall|pos: Shape| #[trigger] inside(buffer_shape(s, inp, out_buf as int), pos) implies {
        let (c, lt, i) = owner_of(pos);
        let d = buffer_dtype_at(s, out_buf as int);
        &&& 0 <= c < cta_runs.len()
        &&& 0 <= lt < block_threads(l) as int
        &&& 0 <= i < cta_runs[c].last().events[lt].len()
        &&& {
            let e = cta_runs[c].last().events[lt][i];
            let bits = le_bytes_to_bits(e.bytes);
            let ref_v = eval_expr(s, inp, pos, Seq::empty(), &s.math.outputs@[0].body);
            &&& e.is_write
            &&& event_at(s, inp, base, e, out_buf, pos)
            &&& valid_event_data(e)
            &&& d.finite(bits)
            &&& (!s.numerics.require_finite || reference_finite_storable(d, ref_v))
            &&& match resolved_policy(s, out_buf as int) {
                Some(pol) => value_within(&pol, d.decode(bits), ref_v),
                None => false,
            }
            &&& cta_runs[c].last().global_ideal.get(cell_address(s, inp, base, out_buf, pos))
                == Some(ideal_of(pos))
            &&& quantity::agrees(ref_v, Some(ideal_of(pos)))
        }
    } by {
        lemma_terminal_owner_one(vc, plan, cta_runs, ghosts, pos);
    }
    assert forall|c: int, lt: int, i: int|
        0 <= c < cta_runs.len() && 0 <= lt < block_threads(l) as int && 0 <= i
            < cta_runs[c].last().events[lt].len() implies {
        let e = #[trigger] cta_runs[c].last().events[lt][i];
        &&& valid_event_data(e)
        &&& if !e.is_write {
            exists|rb: u32, rp: Shape|
                rb != out_buf && readable_buffer(s, rb as int) && event_at(s, inp, base, e, rb, rp)
        } else {
            exists|pos: Shape|
                inside(buffer_shape(s, inp, out_buf as int), pos) && owner_of(pos) == (c, lt, i)
                    && event_at(s, inp, base, e, out_buf, pos)
        }
    } by {
        lemma_terminal_event_one(vc, plan, cta_runs, ghosts, c, lt, i);
    }
    assert forall|c: int, a: int|
        0 <= c < cta_runs.len() && #[trigger] cta_runs[c].last().global_ideal.dom().contains(
            a,
        ) implies exists|pos: Shape|
        inside(buffer_shape(s, inp, out_buf as int), pos) && owner_of(pos).0 == c && a
            == cell_address(s, inp, base, out_buf, pos) by {
        lemma_terminal_global_ideal_one(vc, plan, cta_runs, ghosts, c, a);
    }
    lemma_cta_family_to_obligations(
        s,
        p,
        l,
        inp,
        base,
        contexts,
        mem,
        cta_runs,
        out_buf,
        owner_of,
        ideal_of,
    );
}

proof fn lemma_cta_of_tile_bounds(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    plan: &PipelinePlan,
    cm: int,
    cn: int,
    cb: int,
)
    requires
        plan.valid(s, p, l, kernel_lines(p)),
        input_valid(s, inp),
        grid_geometry(s, l, inp),
        0 <= cm && cm * (plan.rl.tile_m as int) < plan.cs.m_dim.eval(inp),
        0 <= cn && cn * (plan.rl.tile_n as int) < plan.cs.n_dim.eval(inp),
        match plan.rl.batch_dim {
            None => cb == 0,
            Some((_, bd)) => 0 <= cb < bd.eval(inp),
        },
    ensures
        0 <= cta_of_tile(l, inp, plan.rl, cm, cn, cb) < grid_ctas(l, inp) as int,
{
    reveal(PipelinePlan::geo_valid);
    reveal(grid_geometry);
    let gx = grid_extent_at(l, inp, 0) as int;
    let gy = grid_extent_at(l, inp, 1) as int;
    let gz = grid_extent_at(l, inp, 2) as int;
    let gm = spec_eval_dim_expr(
        match plan.rl.m_axis {
            GridAxis::X => l.grid[0],
            GridAxis::Y => l.grid[1],
            GridAxis::Z => l.grid[2],
        },
        inp.dims,
    );
    let gn = spec_eval_dim_expr(
        match plan.rl.n_axis {
            GridAxis::X => l.grid[0],
            GridAxis::Y => l.grid[1],
            GridAxis::Z => l.grid[2],
        },
        inp.dims,
    );
    assert(cm < gm && cn < gn) by (nonlinear_arith)
        requires
            cm * (plan.rl.tile_m as int) < gm * (plan.rl.tile_m as int),
            cn * (plan.rl.tile_n as int) < gn * (plan.rl.tile_n as int),
            plan.rl.tile_m > 0 && plan.rl.tile_n > 0,
    ;
    let cx = if plan.rl.m_axis is X {
        cm
    } else if plan.rl.n_axis is X {
        cn
    } else if plan.rl.batch_dim matches Some((GridAxis::X, _)) {
        cb
    } else {
        0int
    };
    let cy = if plan.rl.m_axis is Y {
        cm
    } else if plan.rl.n_axis is Y {
        cn
    } else if plan.rl.batch_dim matches Some((GridAxis::Y, _)) {
        cb
    } else {
        0int
    };
    let cz = if plan.rl.m_axis is Z {
        cm
    } else if plan.rl.n_axis is Z {
        cn
    } else if plan.rl.batch_dim matches Some((GridAxis::Z, _)) {
        cb
    } else {
        0int
    };
    assert(0 <= cx < gx && 0 <= cy < gy && 0 <= cz < gz);
    assert(0 <= (cz * gy + cy) * gx + cx < gx * gy * gz) by (nonlinear_arith)
        requires
            0 <= cx < gx && 0 <= cy < gy && 0 <= cz < gz,
    ;
}

proof fn lemma_cta_of_tile_eval(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    plan: &PipelinePlan,
    ctx0: ThreadContext,
    c: int,
    cm: int,
    cn: int,
    cb: int,
)
    requires
        plan.valid(s, p, l, kernel_lines(p)),
        input_valid(s, inp),
        grid_geometry(s, l, inp),
        0 <= cm && cm * (plan.rl.tile_m as int) < plan.cs.m_dim.eval(inp),
        0 <= cn && cn * (plan.rl.tile_n as int) < plan.cs.n_dim.eval(inp),
        match plan.rl.batch_dim {
            None => cb == 0,
            Some((_, bd)) => 0 <= cb < bd.eval(inp),
        },
        c == cta_of_tile(l, inp, plan.rl, cm, cn, cb),
        ctx0.coords.cta_x as int == c % (grid_extent_at(l, inp, 0) as int),
        ctx0.coords.cta_y as int == (c / (grid_extent_at(l, inp, 0) as int)) % (grid_extent_at(
            l,
            inp,
            1,
        ) as int),
        ctx0.coords.cta_z as int == c / ((grid_extent_at(l, inp, 0) as int) * (grid_extent_at(
            l,
            inp,
            1,
        ) as int)),
    ensures
        plan.rl.m_axis.eval(ctx0) == cm,
        plan.rl.n_axis.eval(ctx0) == cn,
        match plan.rl.batch_dim {
            None => true,
            Some((ba, _)) => ba.eval(ctx0) == cb,
        },
{
    reveal(PipelinePlan::geo_valid);
    reveal(grid_geometry);
    let gx = grid_extent_at(l, inp, 0) as int;
    let gy = grid_extent_at(l, inp, 1) as int;
    let gz = grid_extent_at(l, inp, 2) as int;
    let gm = spec_eval_dim_expr(
        match plan.rl.m_axis {
            GridAxis::X => l.grid[0],
            GridAxis::Y => l.grid[1],
            GridAxis::Z => l.grid[2],
        },
        inp.dims,
    );
    let gn = spec_eval_dim_expr(
        match plan.rl.n_axis {
            GridAxis::X => l.grid[0],
            GridAxis::Y => l.grid[1],
            GridAxis::Z => l.grid[2],
        },
        inp.dims,
    );
    assert(cm < gm && cn < gn) by (nonlinear_arith)
        requires
            cm * (plan.rl.tile_m as int) < gm * (plan.rl.tile_m as int),
            cn * (plan.rl.tile_n as int) < gn * (plan.rl.tile_n as int),
            plan.rl.tile_m > 0 && plan.rl.tile_n > 0,
    ;
    let cx = if plan.rl.m_axis is X {
        cm
    } else if plan.rl.n_axis is X {
        cn
    } else if plan.rl.batch_dim matches Some((GridAxis::X, _)) {
        cb
    } else {
        0int
    };
    let cy = if plan.rl.m_axis is Y {
        cm
    } else if plan.rl.n_axis is Y {
        cn
    } else if plan.rl.batch_dim matches Some((GridAxis::Y, _)) {
        cb
    } else {
        0int
    };
    let cz = if plan.rl.m_axis is Z {
        cm
    } else if plan.rl.n_axis is Z {
        cn
    } else if plan.rl.batch_dim matches Some((GridAxis::Z, _)) {
        cb
    } else {
        0int
    };
    assert(0 <= cx < gx && 0 <= cy < gy && 0 <= cz < gz);
    lemma_fundamental_div_mod_converse(c, gx, cz * gy + cy, cx);
    lemma_fundamental_div_mod_converse(cz * gy + cy, gy, cz, cy);
    assert(c == cz * (gx * gy) + (cy * gx + cx)) by (nonlinear_arith)
        requires
            c == (cz * gy + cy) * gx + cx,
    ;
    assert(0 <= cy * gx + cx < gx * gy) by (nonlinear_arith)
        requires
            0 <= cx < gx && 0 <= cy < gy,
    ;
    lemma_fundamental_div_mod_converse(c, gx * gy, cz, cy * gx + cx);
}

proof fn lemma_cta_of_tile_inv(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    plan: &PipelinePlan,
    ctx0: ThreadContext,
    c: int,
)
    requires
        plan.valid(s, p, l, kernel_lines(p)),
        input_valid(s, inp),
        grid_geometry(s, l, inp),
        0 <= c < grid_ctas(l, inp) as int,
        ctx0.coords.cta_x as int == c % (grid_extent_at(l, inp, 0) as int),
        ctx0.coords.cta_y as int == (c / (grid_extent_at(l, inp, 0) as int)) % (grid_extent_at(
            l,
            inp,
            1,
        ) as int),
        ctx0.coords.cta_z as int == c / ((grid_extent_at(l, inp, 0) as int) * (grid_extent_at(
            l,
            inp,
            1,
        ) as int)),
    ensures
        cta_of_tile(
            l,
            inp,
            plan.rl,
            plan.rl.m_axis.eval(ctx0),
            plan.rl.n_axis.eval(ctx0),
            match plan.rl.batch_dim {
                None => 0int,
                Some((ba, _)) => ba.eval(ctx0),
            },
        ) == c,
{
    reveal(PipelinePlan::geo_valid);
    reveal(grid_geometry);
    let gx = grid_extent_at(l, inp, 0) as int;
    let gy = grid_extent_at(l, inp, 1) as int;
    let gz = grid_extent_at(l, inp, 2) as int;
    let cx = ctx0.coords.cta_x as int;
    let cy = ctx0.coords.cta_y as int;
    let cz = ctx0.coords.cta_z as int;
    lemma_fundamental_div_mod(c, gx);
    lemma_fundamental_div_mod(c / gx, gy);
    lemma_div_denominator(c, gx, gy);
    assert(cz == (c / gx) / gy);
    assert(0 <= cx < gx && 0 <= cy < gy && 0 <= cz < gz) by {
        lemma_mod_bound(c, gx);
        lemma_mod_bound(c / gx, gy);
        lemma_fundamental_div_mod(c, gx * gy);
        lemma_mod_bound(c, gx * gy);
        assert(gx * gy > 0 && c < (gx * gy) * gz) by (nonlinear_arith)
            requires
                gx >= 1 && gy >= 1 && gz >= 1,
                c < gx * gy * gz,
        ;
        assert(cz < gz) by (nonlinear_arith)
            requires
                c == (gx * gy) * cz + c % (gx * gy),
                0 <= c % (gx * gy),
                c < (gx * gy) * gz,
                gx * gy > 0,
        ;
    }
    let b_v = match plan.rl.batch_dim {
        None => 0int,
        Some((ba, _)) => ba.eval(ctx0),
    };
    let rx = if plan.rl.m_axis is X {
        plan.rl.m_axis.eval(ctx0)
    } else if plan.rl.n_axis is X {
        plan.rl.n_axis.eval(ctx0)
    } else if plan.rl.batch_dim matches Some((GridAxis::X, _)) {
        b_v
    } else {
        0int
    };
    let ry = if plan.rl.m_axis is Y {
        plan.rl.m_axis.eval(ctx0)
    } else if plan.rl.n_axis is Y {
        plan.rl.n_axis.eval(ctx0)
    } else if plan.rl.batch_dim matches Some((GridAxis::Y, _)) {
        b_v
    } else {
        0int
    };
    let rz = if plan.rl.m_axis is Z {
        plan.rl.m_axis.eval(ctx0)
    } else if plan.rl.n_axis is Z {
        plan.rl.n_axis.eval(ctx0)
    } else if plan.rl.batch_dim matches Some((GridAxis::Z, _)) {
        b_v
    } else {
        0int
    };
    assert(rx == cx && ry == cy && rz == cz);
    assert((cz * gy + cy) * gx + cx == c) by (nonlinear_arith)
        requires
            c == gx * (c / gx) + cx,
            c / gx == gy * cz + cy,
    ;
}

} // verus!
