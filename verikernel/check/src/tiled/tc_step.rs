//! Unified Tensor-Core CTA prefix-induction, K-tile accumulation, and
//! online-rescaling step skeleton shared across warpgroup (`WgmmaSs`),
//! warp (`MmaSync`), and two-stage tensor-core online-rescaling pipelines.
use super::ctx::*;
use super::dot_error::*;
use super::online::err_exp::*;
use super::online::err_online::*;
use super::online::err_step::*;
use super::pipeline::cta_common::*;
use super::pipeline::cta_inv::*;
use verikernel_model::hardware::scalar::inner_product::scale;
use verikernel_model::hardware::scalar::*;
use verikernel_model::hardware::tensor::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::machine::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_check::model_proofs::analysis::*;
use verimath_model::analysis::Cut;
use verimath_model::number::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::Storage;
use verimath_model::CoreDy;
use vstd::prelude::*;

verus! {

// ============================================================================
// 1. Shared CTA Prefix-Induction Skeleton (`WgmmaSs` & `MmaSync` & Phase 2)
// ============================================================================
/// Reusable CTA prefix-induction theorem over any `PipelineStepCtx` and
/// flavor-specific extra invariant `extra_inv(st, g)`.
///
/// Both `cta_wgmma::lemma_wgmma_cta_prefix_ok` and `cta_mma::lemma_mma_cta_prefix_ok`
/// instantiate this single skeleton with their own `(init, step, safe, terminal, ext)`
/// transition laws.
pub proof fn lemma_tc_cta_prefix_induction(
    pc: PipelineStepCtx,
    extra_inv: spec_fn(CtaState, PipeGhost) -> bool,
    run: Seq<CtaState>,
) -> (g: PipeGhost)
    requires
        pc.valid_env(),
        pc.cta_prefix(run),
        // (1) Initial CTA state satisfies `common_inv && extra_inv`.
        exists|g0: PipeGhost|
            pc.common_inv(cta_initial(&pc.vc.p, pc.vc.mem, pc.members().len()), g0) && extra_inv(
                cta_initial(&pc.vc.p, pc.vc.mem, pc.members().len()),
                g0,
            ),
        // (2) Every `cta_step` preserves `common_inv && extra_inv`.
        forall|pre: CtaState, post: CtaState, g1: PipeGhost|
            pc.common_inv(pre, g1) && #[trigger] extra_inv(pre, g1) && #[trigger] pc.cta_step(
                pre,
                post,
            ) ==> exists|g2: PipeGhost| pc.common_inv(post, g2) && #[trigger] extra_inv(post, g2),
        // (3) Safety at every reachable state.
        forall|st: CtaState, g1: PipeGhost|
            pc.common_inv(st, g1) && #[trigger] extra_inv(st, g1) ==> pc.cta_safe(st),
        // (4) Terminal states have every CTA thread at `ret_pc`.
        forall|st: CtaState, g1: PipeGhost|
            pc.common_inv(st, g1) && #[trigger] extra_inv(st, g1) && cta_terminal(pc.lines(), st)
                ==> forall|t: int|
                0 <= t < pc.plan.rl.num_threads as int ==> st.threads[t].pc
                    == pc.plan.ret_pc as nat,
        // (5) Finite progress extension from every reachable state.
        forall|st: CtaState, g1: PipeGhost|
            pc.common_inv(st, g1) && #[trigger] extra_inv(st, g1) ==> exists|ext: Seq<CtaState>|
             #[trigger]
                pc.cta_ext(st, ext),
    ensures
        run.len() >= 1,
        cta_state_shapes(run.last(), pc.plan.rl.num_threads as nat),
        pc.common_inv(run.last(), g),
        extra_inv(run.last(), g),
        pc.cta_safe(run.last()),
        cta_terminal(pc.lines(), run.last()) ==> forall|t: int|
            0 <= t < pc.plan.rl.num_threads as int ==> run.last().threads[t].pc
                == pc.plan.ret_pc as nat,
        exists|ext: Seq<CtaState>| #[trigger] pc.cta_ext(run.last(), ext),
    decreases run.len(),
{
    reveal(cta_prefix);
    let g = if run.len() == 1 {
        let init_st = cta_initial(&pc.vc.p, pc.vc.mem, pc.members().len());
        assert(run[0] == init_st && run.last() == init_st);
        choose|g0: PipeGhost| pc.common_inv(init_st, g0) && extra_inv(init_st, g0)
    } else {
        let prev_run = run.drop_last();
        assert(pc.cta_prefix(prev_run)) by {
            assert(prev_run.len() >= 1 && prev_run[0] == run[0]);
            assert forall|i: int| 0 <= i < prev_run.len() - 1 implies #[trigger] pc.cta_step(
                prev_run[i],
                prev_run[i + 1],
            ) by {
                assert(prev_run[i] == run[i] && prev_run[i + 1] == run[i + 1]);
            }
        }
        let g_prev = lemma_tc_cta_prefix_induction(pc, extra_inv, prev_run);
        let pre = prev_run.last();
        let post = run.last();
        assert(pre == run[run.len() - 2] && post == run[run.len() - 1]);
        assert(pc.cta_step(pre, post));
        choose|g2: PipeGhost| pc.common_inv(post, g2) && extra_inv(post, g2)
    };
    assert(cta_state_shapes(run.last(), pc.plan.rl.num_threads as nat)) by {
        reveal(pipe_ghost_ok);
    }
    g
}

// ============================================================================
// 2. Shared 16-Element BF16 Tensor-Core K-Tile Accumulation Step
// ============================================================================
/// Parameters for one 16-element BF16 tensor-core K-tile dot accumulation step.
pub ghost struct TcKTileAccCtx {
    pub err: DotLoopErrorPlan,
    pub arch: TargetArch,
    pub bound_a: CoreDy,
    pub bound_b: CoreDy,
    pub out_dtype: Storage,
    pub k_max: u64,
    pub abs_tol: CoreDy,
    pub has_scale: bool,
    pub scale_abs: CoreDy,
}

impl TcKTileAccCtx {
    pub open spec fn sound(self) -> bool {
        self.err.sound(
            self.arch,
            self.bound_a,
            self.bound_b,
            self.out_dtype,
            self.k_max,
            self.abs_tol,
            self.has_scale,
            self.scale_abs,
        )
    }
}

/// Inductive real-sum and ideal-cut equality for a `<= 16`-element BF16 dot slice.
pub proof fn lemma_tc_ktile_slice_sum(
    dot: Bf16Dot,
    n: nat,
    prev_exact: real,
    prod_fn: spec_fn(int) -> Cut,
) -> (out: (real, real))
    requires
        n <= 16,
        dot.a.len() == 16 && dot.b.len() == 16,
        Storage::F32.finite(dot.c as int),
        forall|k: int|
            #![trigger prod_fn(k)]
            #![trigger dot.a[k]]
            #![trigger dot.b[k]]
            0 <= k < n ==> Storage::Bf16.finite(dot.a[k] as int) && Storage::Bf16.finite(
                dot.b[k] as int,
            ) && prod_fn(k) == Cut::point(Storage::Bf16.decode(dot.a[k] as int)).mul(
                Cut::point(Storage::Bf16.decode(dot.b[k] as int)),
            ),
    ensures
        ({
            let (slice_exact, next_exact) = out;
            &&& slice_exact == dot.decoded(n).x - Storage::F32.decode(dot.c as int)
            &&& next_exact == prev_exact + slice_exact
            &&& quantity::sum_cuts(n, prod_fn) == Cut::point(slice_exact)
            &&& Cut::point(prev_exact).add(quantity::sum_cuts(n, prod_fn)) == Cut::point(next_exact)
        }),
    decreases n,
{
    if n == 0 {
        addition::lemma_add_points(prev_exact, 0real);
        (0real, prev_exact)
    } else {
        let (s_prev, m_prev) = lemma_tc_ktile_slice_sum(dot, (n - 1) as nat, prev_exact, prod_fn);
        let k = (n - 1) as int;
        let av = Storage::Bf16.decode(dot.a[k] as int);
        let bv = Storage::Bf16.decode(dot.b[k] as int);
        let prod = av * bv;
        ring::lemma_mul_points(av, bv);
        addition::lemma_add_points(s_prev, prod);
        addition::lemma_add_points(prev_exact, s_prev + prod);
        assert(prod_fn(k) == Cut::point(prod));
        assert(quantity::sum_cuts(n, prod_fn) == Cut::point(s_prev + prod));
        (s_prev + prod, m_prev + prod)
    }
}

/// Unified 16-element BF16 tensor-core accumulation step combining exact/cut
/// additivity with `DotLoopErrorPlan` finite-precision headroom and error bounds.
pub proof fn lemma_tc_ktile_accum_step(
    ac: TcKTileAccCtx,
    dot: Bf16Dot,
    step_idx: nat,
    prev_exact: real,
    prod_fn: spec_fn(int) -> Cut,
    choice: u32,
) -> (out: (u32, real))
    requires
        ac.sound(),
        step_idx < ac.err.steps_max,
        dot.a.len() == 16 && dot.b.len() == 16,
        Storage::F32.finite(dot.c as int),
        abs(prev_exact) <= (step_idx as real) * real_dy(ac.err.block_mag),
        abs(Storage::F32.decode(dot.c as int) - prev_exact) <= (step_idx as real) * real_dy(
            ac.err.eps_step,
        ),
        forall|k: int|
            #![trigger prod_fn(k)]
            #![trigger dot.a[k]]
            #![trigger dot.b[k]]
            0 <= k < 16 ==> {
                let av = Storage::Bf16.decode(dot.a[k] as int);
                let bv = Storage::Bf16.decode(dot.b[k] as int);
                &&& Storage::Bf16.finite(dot.a[k] as int)
                &&& Storage::Bf16.finite(dot.b[k] as int)
                &&& abs(av) <= real_dy(ac.bound_a)
                &&& abs(bv) <= real_dy(ac.bound_b)
                &&& prod_fn(k) == Cut::point(av).mul(Cut::point(bv))
            },
    ensures
        ({
            let (next_word, next_exact) = out;
            &&& next_exact == prev_exact + (dot.decoded(16).x - Storage::F32.decode(dot.c as int))
            &&& dot.has_headroom(ac.arch)
            &&& resolve_bf16_dot(dot, ac.arch, choice) == Some(next_word)
            &&& Storage::F32.finite(next_word as int)
            &&& abs(next_exact) <= ((step_idx + 1) as real) * real_dy(ac.err.block_mag)
            &&& abs(Storage::F32.decode(next_word as int) - next_exact) <= ((step_idx + 1) as real)
                * real_dy(ac.err.eps_step)
            &&& Cut::point(prev_exact).add(quantity::sum_cuts(16, prod_fn)) == Cut::point(
                next_exact,
            )
        }),
{
    let (_, next_exact) = lemma_tc_ktile_slice_sum(dot, 16, prev_exact, prod_fn);
    lemma_dot_loop_step(
        &ac.err,
        ac.arch,
        ac.bound_a,
        ac.bound_b,
        ac.out_dtype,
        ac.k_max,
        ac.abs_tol,
        ac.has_scale,
        ac.scale_abs,
        dot,
        step_idx,
        prev_exact,
        next_exact,
    );
    let resolved = resolve_bf16_dot(dot, ac.arch, choice);
    let w = choose|w: u32| dot.permits(ac.arch, w);
    assert(dot.permits(ac.arch, w));
    let next_word = resolved->Some_0;
    assert(resolved == Some(next_word));
    assert(dot.permits(ac.arch, next_word));
    (next_word, next_exact)
}

// ============================================================================
// 3. Shared Tensor-Core Online-Rescaling Tile Step Interface (Phase 2 Ready)
// ============================================================================
/// Per-key weight validity for one active/masked key `j` at running maximum `m_word`.
pub open spec fn tc_online_weight_ok(rv: OnlineRowVecs, j: int, m_word: int, w: int) -> bool {
    if rv.active[j] {
        let f32t = Storage::F32;
        let e = scale::ideal(rv.dots[j]).sub(Cut::point(f32t.decode(m_word))).exp();
        &&& f32t.decode(rv.scores[j]) <= f32t.decode(m_word)
        &&& f32t.finite(w)
        &&& 0real <= f32t.decode(w) <= 129real / 128real
        &&& (f32t.decode(rv.scores[j]) == f32t.decode(m_word) ==> f32t.decode(w) == 1real)
        &&& Cut::point(f32t.decode(w)).sub(e).abs().le(
            Cut::point((3real / 1024real) * f32t.decode(w) + 1real / 4194304real),
        )
    } else {
        w == 0
    }
}

/// Inductive composition of a `Bc`-wide weighted tile `[lo..hi)` over `OnlineRowVecs`
/// preserving `online_acc_inv` at fixed tile maximum `m_word`.
pub proof fn lemma_tc_online_accum_range(
    rv: OnlineRowVecs,
    t: int,
    lo: int,
    hi: int,
    m_word: int,
    ws: Seq<int>,
    nums: Seq<int>,
    masses: Seq<int>,
    mge0: bool,
)
    requires
        rv.valid(),
        0 <= t <= rv.t_max as int <= 64,
        0 <= lo <= hi <= rv.seq_len,
        ws.len() == hi - lo,
        nums.len() == hi - lo + 1,
        masses.len() == hi - lo + 1,
        rv.inv(t, lo, m_word, nums[0], masses[0], mge0),
        forall|i: int| 0 <= i < hi - lo ==> tc_online_weight_ok(rv, lo + i, m_word, ws[i]),
        forall|i: int|
            0 <= i < hi - lo ==> fma_rn_f32(rv.arch, ws[i], rv.v_words[lo + i], nums[i]).allows(
                nums[i + 1],
            ) && add_rn_f32(rv.arch, masses[i], ws[i]).allows(masses[i + 1]),
    ensures
        rv.inv(
            t,
            hi,
            m_word,
            nums[hi - lo],
            masses[hi - lo],
            mge0 || exists|j: int|
                lo <= j < hi && rv.active[j] && Storage::F32.decode(rv.scores[j])
                    == Storage::F32.decode(m_word),
        ),
    decreases hi - lo,
{
    reveal(OnlineRowVecs::valid);
    if lo == hi {
        assert(!(exists|j: int|
            lo <= j < hi && rv.active[j] && Storage::F32.decode(rv.scores[j])
                == Storage::F32.decode(m_word)));
    } else {
        let last = hi - 1;
        let idx = hi - lo - 1;
        lemma_tc_online_accum_range(
            rv,
            t,
            lo,
            last,
            m_word,
            ws.subrange(0, idx),
            nums.subrange(0, idx + 1),
            masses.subrange(0, idx + 1),
            mge0,
        );
        let mge_prev = mge0 || exists|j: int|
            lo <= j < last && rv.active[j] && Storage::F32.decode(rv.scores[j])
                == Storage::F32.decode(m_word);
        assert(nums.subrange(0, idx + 1)[idx] == nums[idx]);
        assert(masses.subrange(0, idx + 1)[idx] == masses[idx]);
        lemma_online_key_step(rv, t, last, m_word, nums[idx], masses[idx], ws[idx], mge_prev);
        assert(fma_rn_f32(rv.arch, ws[idx], rv.v_words[last], nums[idx]).allows(nums[idx + 1]));
        assert(add_rn_f32(rv.arch, masses[idx], ws[idx]).allows(masses[idx + 1]));
        let hit_last = rv.active[last] && Storage::F32.decode(rv.scores[last])
            == Storage::F32.decode(m_word);
        let mge_now = mge0 || exists|j: int|
            lo <= j < hi && rv.active[j] && Storage::F32.decode(rv.scores[j])
                == Storage::F32.decode(m_word);
        assert((mge_prev || hit_last) == mge_now) by {
            if hit_last {
                assert(lo <= last < hi && rv.active[last] && Storage::F32.decode(rv.scores[last])
                    == Storage::F32.decode(m_word));
            }
            if mge_now && !mge_prev {
                let j = choose|j: int|
                    lo <= j < hi && rv.active[j] && Storage::F32.decode(rv.scores[j])
                        == Storage::F32.decode(m_word);
                assert(j == last);
            }
        }
    }
}

/// Pre-tile online rescaling parameters bundled for `lemma_tc_online_tile_compose`.
pub ghost struct TcOnlineTileRescale {
    pub m_prev: int,
    pub m_new: int,
    pub alpha: int,
    pub num0: int,
    pub mass0: int,
    pub mge0: bool,
}

/// Complete one-tile online rescaling + weighted tile accumulation transition:
/// rescales `(num0, mass0)` by `alpha = ex2((m_prev - m_new) * log2_e)` via
/// `lemma_online_rescale_step` and accumulates tile `[lo..hi)` via
/// `lemma_tc_online_accum_range`.
pub proof fn lemma_tc_online_tile_compose(
    rv: OnlineRowVecs,
    t: int,
    lo: int,
    hi: int,
    rs: TcOnlineTileRescale,
    ws: Seq<int>,
    nums: Seq<int>,
    masses: Seq<int>,
)
    requires
        rv.valid(),
        0 <= t < rv.t_max as int <= 64,
        0 <= lo <= hi <= rv.seq_len,
        ws.len() == hi - lo,
        nums.len() == hi - lo + 1,
        masses.len() == hi - lo + 1,
        Storage::F32.finite(rs.m_prev) && Storage::F32.finite(rs.m_new),
        -16real <= Storage::F32.decode(rs.m_prev) <= Storage::F32.decode(rs.m_new) <= 16real,
        Storage::F32.finite(rs.alpha),
        0real <= Storage::F32.decode(rs.alpha) <= 1real + 1real / 1048576real,
        Storage::F32.decode(rs.m_prev) == Storage::F32.decode(rs.m_new) ==> rs.alpha == 0x3f80_0000
            && Storage::F32.decode(rs.alpha) == 1real,
        Cut::point(Storage::F32.decode(rs.alpha)).sub(
            Cut::point(Storage::F32.decode(rs.m_prev) - Storage::F32.decode(rs.m_new)).exp(),
        ).abs().le(Cut::point(Storage::F32.decode(rs.alpha) / 16384real + two(-123))),
        rv.inv(t, lo, rs.m_prev, rs.num0, rs.mass0, rs.mge0),
        mul_rn_f32(rv.arch, rs.num0, rs.alpha).allows(nums[0]),
        mul_rn_f32(rv.arch, rs.mass0, rs.alpha).allows(masses[0]),
        forall|i: int| 0 <= i < hi - lo ==> tc_online_weight_ok(rv, lo + i, rs.m_new, ws[i]),
        forall|i: int|
            0 <= i < hi - lo ==> fma_rn_f32(rv.arch, ws[i], rv.v_words[lo + i], nums[i]).allows(
                nums[i + 1],
            ) && add_rn_f32(rv.arch, masses[i], ws[i]).allows(masses[i + 1]),
    ensures
        rv.inv(
            t + 1,
            hi,
            rs.m_new,
            nums[hi - lo],
            masses[hi - lo],
            (rs.mge0 && Storage::F32.decode(rs.m_prev) == Storage::F32.decode(rs.m_new)) || exists|
                j: int,
            |
                lo <= j < hi && rv.active[j] && Storage::F32.decode(rv.scores[j])
                    == Storage::F32.decode(rs.m_new),
        ),
{
    reveal(OnlineRowVecs::valid);
    lemma_online_rescale_step(rv, t, lo, rs.m_prev, rs.m_new, rs.alpha, rs.num0, rs.mass0, rs.mge0);
    let mge_rescaled = rs.mge0 && Storage::F32.decode(rs.m_prev) == Storage::F32.decode(rs.m_new);
    lemma_tc_online_accum_range(rv, t + 1, lo, hi, rs.m_new, ws, nums, masses, mge_rescaled);
}

} // verus!
