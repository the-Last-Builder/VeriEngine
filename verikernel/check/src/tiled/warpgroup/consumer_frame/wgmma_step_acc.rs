//! Pure 16-element BF16 WGMMA accumulation bridge connecting `contraction_exact_real`,
//! `DotLoopErrorPlan`, and `tc_step::lemma_tc_ktile_accum_step`.
use crate::tiled::contraction_eval::*;
use crate::tiled::dot_error::*;
use crate::tiled::tc_step::*;
use verikernel_model::hardware::tensor::*;
use verikernel_model::launch::TargetArch;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::Cut;
use verimath_model::number::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::Storage;
use verimath_model::CoreDy;
use vstd::prelude::*;

verus! {

/// Bundled per-cell WGMMA 16-element accumulation parameters (`<= 5` args).
pub ghost struct WgAccStepArgs {
    pub arch: TargetArch,
    pub cs: ContractionSpec,
    pub err: DotLoopErrorPlan,
    pub row: int,
    pub col: int,
    pub step_idx: nat,
    pub choice: u32,
}

/// Additive 16-element slice equality for `contraction_exact_real` vs `Bf16Dot::decoded`.
pub proof fn lemma_wg_contraction_add_slice(
    inp: &InputState,
    lhs_buf: int,
    rhs_buf: int,
    row: int,
    col: int,
    k0: nat,
    dot: Bf16Dot,
    n: nat,
)
    requires
        n <= 16 && dot.a.len() == 16 && dot.b.len() == 16,
        forall|k: int|
            0 <= k < n ==> (#[trigger] dot.a[k] as int) == old_bits(
                inp,
                lhs_buf,
                seq![row, (k0 as int) + k],
            ) && (dot.b[k] as int) == old_bits(inp, rhs_buf, seq![col, (k0 as int) + k]),
    ensures
        contraction_exact_real(inp, lhs_buf, rhs_buf, Seq::empty(), row, col, k0 + n)
            == contraction_exact_real(inp, lhs_buf, rhs_buf, Seq::empty(), row, col, k0) + (
        dot.decoded(n).x - Storage::F32.decode(dot.c as int)),
    decreases n,
{
    if n > 0 {
        let prev = (n - 1) as nat;
        lemma_wg_contraction_add_slice(inp, lhs_buf, rhs_buf, row, col, k0, dot, prev);
        let k = prev as int;
        assert(Seq::<int>::empty().push(row).push((k0 as int) + k) =~= seq![row, (k0 as int) + k]);
        assert(Seq::<int>::empty().push(col).push((k0 as int) + k) =~= seq![col, (k0 as int) + k]);
    }
}

/// One 16-element BF16 WGMMA step for a single `(row, col)` cell: proves headroom,
/// `resolve_bf16_dot == Some(next_word)`, exact `Cut::point`, and next-step error bounds.
pub proof fn lemma_wg_cell_dot_step(
    inp: &InputState,
    a: WgAccStepArgs,
    dot: Bf16Dot,
    prod_fn: spec_fn(int) -> Cut,
) -> (next_word: u32)
    requires
        a.step_idx < a.err.steps_max,
        dot.a.len() == 16 && dot.b.len() == 16,
        Storage::F32.finite(dot.c as int),
        a.err.sound(
            a.arch,
            a.cs.bound_lhs,
            a.cs.bound_rhs,
            a.cs.out_dtype,
            a.cs.k_dim.max_val(),
            a.cs.abs_tol,
            false,
            CoreDy { m: 1, e: 0 },
        ),
        ({
            let prev_exact = contraction_exact_real(
                inp,
                a.cs.lhs_buf as int,
                a.cs.rhs_buf as int,
                Seq::empty(),
                a.row,
                a.col,
                16nat * a.step_idx,
            );
            &&& abs(prev_exact) <= (a.step_idx as real) * real_dy(a.err.block_mag)
            &&& abs(Storage::F32.decode(dot.c as int) - prev_exact) <= (a.step_idx as real)
                * real_dy(a.err.eps_step)
        }),
        forall|k: int|
            #![trigger prod_fn(k)]
            #![trigger dot.a[k]]
            #![trigger dot.b[k]]
            0 <= k < 16 ==> {
                let k_g = 16 * (a.step_idx as int) + k;
                let av = Storage::Bf16.decode(dot.a[k] as int);
                let bv = Storage::Bf16.decode(dot.b[k] as int);
                &&& (dot.a[k] as int) == old_bits(inp, a.cs.lhs_buf as int, seq![a.row, k_g])
                &&& (dot.b[k] as int) == old_bits(inp, a.cs.rhs_buf as int, seq![a.col, k_g])
                &&& Storage::Bf16.finite(dot.a[k] as int) && abs(av) <= real_dy(a.cs.bound_lhs)
                &&& Storage::Bf16.finite(dot.b[k] as int) && abs(bv) <= real_dy(a.cs.bound_rhs)
                &&& prod_fn(k) == Cut::point(av).mul(Cut::point(bv))
            },
    ensures
        ({
            let prev_exact = contraction_exact_real(
                inp,
                a.cs.lhs_buf as int,
                a.cs.rhs_buf as int,
                Seq::empty(),
                a.row,
                a.col,
                16nat * a.step_idx,
            );
            let next_exact = contraction_exact_real(
                inp,
                a.cs.lhs_buf as int,
                a.cs.rhs_buf as int,
                Seq::empty(),
                a.row,
                a.col,
                16nat * (a.step_idx + 1),
            );
            &&& dot.has_headroom(a.arch)
            &&& resolve_bf16_dot(dot, a.arch, a.choice) == Some(next_word)
            &&& Storage::F32.finite(next_word as int)
            &&& abs(next_exact) <= ((a.step_idx + 1) as real) * real_dy(a.err.block_mag)
            &&& abs(Storage::F32.decode(next_word as int) - next_exact) <= ((a.step_idx
                + 1) as real) * real_dy(a.err.eps_step)
            &&& Cut::point(prev_exact).add(quantity::sum_cuts(16, prod_fn)) == Cut::point(
                next_exact,
            )
        }),
{
    let k0 = 16nat * a.step_idx;
    let prev_exact = contraction_exact_real(
        inp,
        a.cs.lhs_buf as int,
        a.cs.rhs_buf as int,
        Seq::empty(),
        a.row,
        a.col,
        k0,
    );
    lemma_wg_contraction_add_slice(
        inp,
        a.cs.lhs_buf as int,
        a.cs.rhs_buf as int,
        a.row,
        a.col,
        k0,
        dot,
        16,
    );
    let ac = TcKTileAccCtx {
        err: a.err,
        arch: a.arch,
        bound_a: a.cs.bound_lhs,
        bound_b: a.cs.bound_rhs,
        out_dtype: a.cs.out_dtype,
        k_max: a.cs.k_dim.max_val(),
        abs_tol: a.cs.abs_tol,
        has_scale: false,
        scale_abs: CoreDy { m: 1, e: 0 },
    };
    let (next_word, next_exact) = lemma_tc_ktile_accum_step(
        ac,
        dot,
        a.step_idx,
        prev_exact,
        prod_fn,
        a.choice,
    );
    assert(k0 + 16 == 16nat * (a.step_idx + 1));
    assert(next_exact == contraction_exact_real(
        inp,
        a.cs.lhs_buf as int,
        a.cs.rhs_buf as int,
        Seq::empty(),
        a.row,
        a.col,
        16nat * (a.step_idx + 1),
    ));
    next_word
}

} // verus!
