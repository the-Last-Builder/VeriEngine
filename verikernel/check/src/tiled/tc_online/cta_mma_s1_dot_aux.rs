//! Blackwell Stage-1 dot-chain extension and exact flat-dot Cut helpers.
use super::cta_ctx::*;
use super::cta_ctx_math::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_mma_inv::*;
use super::cta_mma_pc::*;
use super::cta_mma_plan::*;
use super::cta_mma_warp_mma::*;
use super::cta_mma_wframe::*;
use super::error_s1::*;
use super::error_s1_const::*;
use super::plan_types::*;
use super::spec_nd_types::*;
use super::types::*;
use crate::model_proofs::fragments::core::*;
use crate::model_proofs::warp::core::*;
use crate::tiled::contraction_eval::*;
use verikernel_model::fragments::*;
use verikernel_model::hardware::tensor::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::warp::*;
use verimath_check::model_proofs::analysis::*;
use verimath_model::analysis::*;
use verimath_model::number::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Pure spec extension of a Stage-1 dot chain by one width-16 `Bf16Dot` step.
pub open spec fn mma_extend_s1_chain(
    ch: TcStage1DotChain,
    nd: nat,
    dot: Bf16Dot,
    choice: u32,
    out_w: u32,
) -> TcStage1DotChain {
    TcStage1DotChain {
        q: ch.q.subrange(0, (16 * nd) as int) + dot.a,
        k: ch.k.subrange(0, (16 * nd) as int) + dot.b,
        dots: ch.dots.subrange(0, nd as int).push(dot),
        words: ch.words.subrange(0, (nd + 1) as int).push(out_w),
        choices: ch.choices.subrange(0, nd as int).push(choice),
    }
}

/// Prove `s1_chain_valid(..., nd + 1)` for `mma_extend_s1_chain`.
pub proof fn lemma_s1_chain_extend(
    arch: TargetArch,
    d_head: u32,
    ch: TcStage1DotChain,
    nd: nat,
    dot: Bf16Dot,
    choice_out: (u32, u32),
)
    requires
        s1_chain_valid(arch, d_head, ch, nd),
        nd < (d_head / 16) as nat,
        dot.a.len() == 16 && dot.b.len() == 16 && dot.c == ch.words[nd as int],
        resolve_bf16_dot(dot, arch, choice_out.0) == Some(choice_out.1),
        forall|k: int|
            0 <= k < 16 ==> {
                &&& Storage::Bf16.finite(#[trigger] dot.a[k] as int) && abs(
                    Storage::Bf16.decode(dot.a[k] as int),
                ) <= 1real
                &&& Storage::Bf16.finite(#[trigger] dot.b[k] as int) && abs(
                    Storage::Bf16.decode(dot.b[k] as int),
                ) <= 1real
            },
    ensures
        ({
            let ch2 = mma_extend_s1_chain(ch, nd, dot, choice_out.0, choice_out.1);
            &&& s1_chain_valid(arch, d_head, ch2, nd + 1)
            &&& ch2.words[(nd + 1) as int] == choice_out.1
            &&& (forall|d: int|
                0 <= d < (16 * nd) as int ==> ch2.q[d] == ch.q[d] && ch2.k[d] == ch.k[d])
            &&& (forall|k: int|
                0 <= k < 16 ==> ch2.q[(16 * nd) as int + k] == dot.a[k] && ch2.k[(16 * nd) as int
                    + k] == dot.b[k])
        }),
{
    reveal(s1_chain_valid);
    let ch2 = mma_extend_s1_chain(ch, nd, dot, choice_out.0, choice_out.1);
    assert forall|i: int|
        #![trigger ch2.q[i]]
        #![trigger ch2.k[i]]
        0 <= i < (16 * (nd + 1)) as int implies {
        let qa = ch2.q[i] as int;
        let kb = ch2.k[i] as int;
        &&& Storage::Bf16.finite(qa) && abs(Storage::Bf16.decode(qa)) <= 1real
        &&& Storage::Bf16.finite(kb) && abs(Storage::Bf16.decode(kb)) <= 1real
    } by {
        if i < (16 * nd) as int {
            assert(ch2.q[i] == ch.q[i] && ch2.k[i] == ch.k[i]);
        } else {
            let k = i - (16 * nd) as int;
            assert(ch2.q[i] == dot.a[k] && ch2.k[i] == dot.b[k]);
        }
    }
    assert forall|s: int| 0 <= s < (nd + 1) as int implies {
        let d0 = #[trigger] ch2.dots[s];
        &&& d0.a.len() == 16 && d0.b.len() == 16 && d0.c == ch2.words[s]
        &&& (forall|j: int|
            #![trigger d0.a[j]]
            #![trigger d0.b[j]]
            0 <= j < 16 ==> d0.a[j] == ch2.q[16 * s + j] && d0.b[j] == ch2.k[16 * s + j])
        &&& resolve_bf16_dot(d0, arch, ch2.choices[s]) == Some(ch2.words[s + 1])
    } by {
        if s < nd as int {
            let d0 = ch.dots[s];
            assert(ch2.dots[s] == d0 && ch2.words[s] == ch.words[s] && ch2.words[s + 1]
                == ch.words[s + 1]);
            assert(ch2.choices[s] == ch.choices[s]);
            assert forall|j: int|
                #![trigger d0.a[j]]
                #![trigger d0.b[j]]
                0 <= j < 16 implies d0.a[j] == ch2.q[16 * s + j] && d0.b[j] == ch2.k[16 * s
                + j] by {
                assert(ch2.q[16 * s + j] == ch.q[16 * s + j] && ch2.k[16 * s + j] == ch.k[16 * s
                    + j]);
            }
        }
    }
}

/// Bounds for Stage-1 `(row, j)` coordinates from `tc_o_row` and `tc_s_col`.
pub proof fn lemma_s1_row_col_bounds(ctx: TcCtaCtx, u: int, iter: nat, si: int)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        0 <= u < 128 && iter < ctx.num_iters() && 0 <= si < 16,
    ensures
        0 <= tc_o_row(ctx, u, si) < ctx.geo().seq_len as int,
        0 <= (iter as int) * 32 + tc_s_col(ctx, u, si) < ctx.geo().seq_len as int,
{
    lemma_cta_ctx_coords(ctx);
    lemma_mma_ctx_facts(ctx);
    lemma_fundamental_div_mod(ctx.kv_limit(), 32);
    let r_loc = tc_o_row(ctx, u, si) - ctx.q_cta_row0();
    let c_loc = tc_s_col(ctx, u, si);
    assert(0 <= r_loc < 64 && 0 <= c_loc < 32);
    assert((iter as int) * 32 + c_loc < ctx.kv_limit()) by (nonlinear_arith)
        requires
            (iter as int) < (ctx.num_iters() as int),
            (ctx.num_iters() as int) * 32 == ctx.kv_limit(),
            0 <= c_loc < 32,
    ;
}

/// Prove `quantity::sum_cuts(m, s1_prod_cut(q, k)) == Cut::point(tc_flat_dot_real(..., m))`.
pub proof fn lemma_s1_sum_cuts_eq_flat_dot(
    ctx: TcCtaCtx,
    q: Seq<u16>,
    k: Seq<u16>,
    row: int,
    j: int,
    m: nat,
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        0 <= row < ctx.geo().seq_len as int && 0 <= j < ctx.geo().seq_len as int,
        m <= ctx.geo().feat_dim as nat && q.len() >= m && k.len() >= m,
        forall|d: int|
            #![trigger q[d]]
            #![trigger k[d]]
            0 <= d < m as int ==> q[d] == ctx.q_half(row, d) && k[d] == ctx.k_half(j, d),
    ensures
        ({
            let sp = ctx.sp();
            let sl = sp.seq_len as int;
            let dh = sp.feat_dim as int;
            let q_row = (ctx.cta_batch() * (sp.heads as int) + ctx.cta_head()) * sl + row;
            let k_row = (ctx.cta_batch() * (sp.kv_heads as int) + ctx.kv_head()) * sl + j;
            let q_sh = buffer_shape(&ctx.s, &ctx.inp, sp.q_buf as int);
            let k_sh = buffer_shape(&ctx.s, &ctx.inp, sp.k_buf as int);
            quantity::sum_cuts(m, s1_prod_cut(q, k)) == Cut::point(
                tc_flat_dot_real(
                    &ctx.inp,
                    sp.q_buf as int,
                    sp.k_buf as int,
                    q_sh,
                    k_sh,
                    q_row,
                    k_row,
                    dh,
                    m,
                ),
            )
        }),
    decreases m,
{
    lemma_mma_ctx_facts(ctx);
    if m > 0 {
        let mm1 = (m - 1) as nat;
        lemma_s1_sum_cuts_eq_flat_dot(ctx, q, k, row, j, mm1);
        lemma_qkv_half_valid(ctx, row, j, mm1 as int);
        let sp = ctx.sp();
        let sl = sp.seq_len as int;
        let dh = sp.feat_dim as int;
        let q_row = (ctx.cta_batch() * (sp.heads as int) + ctx.cta_head()) * sl + row;
        let k_row = (ctx.cta_batch() * (sp.kv_heads as int) + ctx.kv_head()) * sl + j;
        let q_sh = buffer_shape(&ctx.s, &ctx.inp, sp.q_buf as int);
        let k_sh = buffer_shape(&ctx.s, &ctx.inp, sp.k_buf as int);
        let prev = tc_flat_dot_real(
            &ctx.inp,
            sp.q_buf as int,
            sp.k_buf as int,
            q_sh,
            k_sh,
            q_row,
            k_row,
            dh,
            mm1,
        );
        let av = Storage::Bf16.decode(q[mm1 as int] as int);
        let bv = Storage::Bf16.decode(k[mm1 as int] as int);
        verimath_check::model_proofs::analysis::ring::lemma_mul_points(av, bv);
        verimath_check::model_proofs::analysis::addition::lemma_add_points(prev, av * bv);
    }
}

/// Context-free element projection of `mma_dot` (ZERO `TcCtaCtx`/`CtaState`/`subrange`).
pub proof fn lemma_mma_dot_elem(inst: KernelInst, r: WarpBank, f: WarpBank, rc: (int, int), k: int)
    requires
        inst is MmaSyncBf16M16N8K16,
        0 <= rc.0 < 16 && 0 <= rc.1 < 8 && 0 <= k < 16,
    ensures
        ({
            let (row_loc, col_loc) = rc;
            let dot = mma_dot(inst, r, f, row_loc, col_loc);
            let (la, ia, ha) = a_slot(row_loc, k);
            let (lb, ib, hb) = b_slot(k, col_loc);
            let (lc, ic) = cd_slot(row_loc, col_loc);
            let a = inst->MmaSyncBf16M16N8K16_a_r4;
            let b = inst->MmaSyncBf16M16N8K16_b_r2;
            let c = inst->MmaSyncBf16M16N8K16_c_f4;
            &&& dot.a.len() == 16 && dot.b.len() == 16
            &&& dot.a[k] == bf16_half(r[la][a[ia].id as int]->Some_0, ha)
            &&& dot.b[k] == bf16_half(r[lb][b[ib].id as int]->Some_0, hb)
            &&& dot.c == f[lc][c[ic].id as int]->Some_0
        }),
{
}

} // verus!
