//! Executable geometry, TMA tensor-map, `RingLayout`, `SymEnv`, grid-axis
//! matching, and numerical `DotLoopErrorPlan` validator for multi-stage
//! contraction pipelines.
use super::plan::*;
use super::ring_layout::*;
use super::sym_step::*;
use super::sym_val::*;
use crate::swizzle::*;
use crate::tiled::contraction_eval::*;
use crate::tiled::dot_error::*;
use verikernel_model::ir::*;
use verikernel_model::launch::placement;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verimath_check::model_proofs::number::*;
use verimath_check::model_proofs::opspec::value::*;
use verimath_check::model_proofs::rounding::*;
use verimath_check::numerics::*;
use verimath_model::number::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::{OpSpec, Storage};
use verimath_model::rounding::*;
use verimath_model::CoreDy;
use vstd::arithmetic::div_mod::*;
use vstd::arithmetic::power2::*;
use vstd::prelude::*;

verus! {

fn swizzle_base_align_u32(sw: SwizzleKind) -> (a: u32)
    requires
        !matches!(sw, SwizzleKind::Pad16B),
    ensures
        a as int == tma_base_align(sw),
        a > 0,
{
    match sw {
        SwizzleKind::Linear => 128,
        SwizzleKind::Xor32B => 256,
        SwizzleKind::Xor64B => 512,
        SwizzleKind::Xor128B => 1024,
        SwizzleKind::Pad16B => 128,
    }
}

fn swizzle_period_u32(sw: SwizzleKind) -> (p: u32)
    ensures
        p as int == swizzle_period_bytes(sw),
{
    match sw {
        SwizzleKind::Xor32B => 32,
        SwizzleKind::Xor64B => 64,
        SwizzleKind::Xor128B => 128,
        _ => 16,
    }
}

fn box_row_bytes_valid_exec(sw: SwizzleKind, rb: u32) -> (ok: bool)
    requires
        !matches!(sw, SwizzleKind::Pad16B),
    ensures
        ok == tma_box_row_bytes_valid(sw, rb as int),
{
    match sw {
        SwizzleKind::Linear => rb > 0 && rb % 16 == 0,
        SwizzleKind::Xor32B => rb == 32,
        SwizzleKind::Xor64B => rb == 64,
        SwizzleKind::Xor128B => rb == 128,
        SwizzleKind::Pad16B => false,
    }
}

fn target_supports_wgmma(arch: TargetArch) -> (ok: bool)
    ensures
        ok == arch.spec_supports_wgmma(),
{
    matches!(arch, TargetArch::Sm90a)
}

fn target_supports_mma(arch: TargetArch) -> (ok: bool)
    ensures
        ok == (arch.spec_is_hopper() || arch.spec_is_blackwell()),
{
    matches!(
        arch,
        TargetArch::Sm90 | TargetArch::Sm90a | TargetArch::Sm120 | TargetArch::Sm120a
    )
}

fn region_bytes_u64(l: &CoreLaunch, idx: usize) -> (out: Option<u64>)
    requires
        idx < l.shared_regions@.len(),
    ensures
        out is Some ==> out->Some_0 as nat == placement::region_bytes(
            l,
            l.shared_regions@[idx as int],
        ),
{
    let r = &l.shared_regions[idx];
    if r.is_extern {
        Some(l.dynamic_smem_bytes as u64)
    } else {
        (r.elem_bytes as u64).checked_mul(r.count as u64)
    }
}

fn find_shared_region(l: &CoreLaunch, rid: u32) -> (out: Option<usize>)
    ensures
        out is Some ==> {
            let idx = out->Some_0 as int;
            &&& 0 <= idx < l.shared_regions@.len()
            &&& placement::names(l.shared_regions@, rid, idx)
        },
{
    let mut i: usize = 0;
    while i < l.shared_regions.len()
        invariant
            0 <= i <= l.shared_regions@.len(),
        decreases l.shared_regions@.len() - i,
    {
        if l.shared_regions[i].region_id == rid {
            return Some(i);
        }
        i += 1;
    }
    None
}

fn dim_source_min(d: DimSource) -> (v: u64)
    ensures
        v == d.min_val(),
{
    match d {
        DimSource::Const(x) => x,
        DimSource::Sym { min, .. } => min,
    }
}

fn dim_source_max(d: DimSource) -> (v: u64)
    ensures
        v == d.max_val(),
{
    match d {
        DimSource::Const(x) => x,
        DimSource::Sym { max, .. } => max,
    }
}

fn dim_source_mult(d: DimSource) -> (v: u64)
    ensures
        v == d.multiple(),
{
    match d {
        DimSource::Const(x) => x,
        DimSource::Sym { multiple_of, .. } => multiple_of,
    }
}

proof fn lemma_mult_divisible(v: int, m: int, tile: int)
    requires
        tile > 0 && m > 0,
        v % m == 0,
        m % tile == 0,
    ensures
        v % tile == 0,
{
    let q1 = v / m;
    let q2 = m / tile;
    lemma_fundamental_div_mod(v, m);
    lemma_fundamental_div_mod(m, tile);
    assert(v == (q1 * q2) * tile) by (nonlinear_arith)
        requires
            v == m * q1,
            m == tile * q2,
    ;
    lemma_fundamental_div_mod_converse(v, tile, q1 * q2, 0);
}

proof fn lemma_cdiv_exact(v: int, tile: int)
    requires
        tile > 0 && v >= tile && v % tile == 0,
    ensures
        (v + tile - 1) / tile == v / tile,
        (v / tile) * tile == v,
        v / tile >= 1,
{
    let q = v / tile;
    lemma_fundamental_div_mod(v, tile);
    assert(q * tile == v && q >= 1) by (nonlinear_arith)
        requires
            v == tile * q,
            v >= tile && tile > 0,
    ;
    lemma_fundamental_div_mod_converse(v + tile - 1, tile, q, tile - 1);
}

/// Check that grid expression `e` evaluates to `ds / tile` for every valid input.
fn check_grid_axis_expr(s: &OpSpec, ds: DimSource, tile: u32, e: DimExpr) -> (ok: bool)
    requires
        tile > 0,
        ds.valid_in(s.domain.dims@),
        forall|inp: InputState| #[trigger]
            input_valid(s, &inp) ==> ds.min_val() as int <= ds.eval(&inp) <= ds.max_val() as int
                && ds.eval(&inp) % (ds.multiple() as int) == 0,
    ensures
        ok ==> forall|inp: InputState| #[trigger]
            input_valid(s, &inp) ==> {
                let v = ds.eval(&inp);
                let g = spec_eval_dim_expr(e, inp.dims);
                &&& g >= 1
                &&& v % (tile as int) == 0
                &&& g * (tile as int) == v
            },
{
    let t64 = tile as u64;
    match (ds, e) {
        (DimSource::Const(v), DimExpr::Const { val }) => {
            if val == 0 || v < t64 || v % t64 != 0 {
                return false;
            }
            let Some(prod) = val.checked_mul(t64) else {
                return false;
            };
            prod == v
        },
        (DimSource::Sym { dim_id, min, multiple_of, .. }, DimExpr::Dim { dim_id: did2 }) => {
            if dim_id != did2 || tile != 1 || min == 0 {
                return false;
            }
            proof {
                assert forall|inp: InputState| #[trigger] input_valid(s, &inp) implies {
                    let v = ds.eval(&inp);
                    let g = spec_eval_dim_expr(e, inp.dims);
                    g >= 1 && v % 1 == 0 && g * 1 == v
                } by {
                    assert(ds.eval(&inp) == (inp.dims)(dim_id));
                }
            }
            true
        },
        (
            DimSource::Sym { dim_id, min, multiple_of, .. },
            DimExpr::DivConst { dim_id: did2, divisor },
        ) => {
            if dim_id != did2 || divisor != t64 || min < t64 || multiple_of % t64 != 0 {
                return false;
            }
            proof {
                assert forall|inp: InputState| #[trigger] input_valid(s, &inp) implies {
                    let v = ds.eval(&inp);
                    let g = spec_eval_dim_expr(e, inp.dims);
                    g >= 1 && v % (tile as int) == 0 && g * (tile as int) == v
                } by {
                    let v = ds.eval(&inp);
                    lemma_mult_divisible(v, multiple_of as int, tile as int);
                    lemma_cdiv_exact(v, tile as int);
                }
            }
            true
        },
        (
            DimSource::Sym { dim_id, min, multiple_of, .. },
            DimExpr::CdivConst { dim_id: did2, divisor },
        ) => {
            if dim_id != did2 || divisor != t64 || min < t64 || multiple_of % t64 != 0 {
                return false;
            }
            proof {
                assert forall|inp: InputState| #[trigger] input_valid(s, &inp) implies {
                    let v = ds.eval(&inp);
                    let g = spec_eval_dim_expr(e, inp.dims);
                    g >= 1 && v % (tile as int) == 0 && g * (tile as int) == v
                } by {
                    let v = ds.eval(&inp);
                    lemma_mult_divisible(v, multiple_of as int, tile as int);
                    lemma_cdiv_exact(v, tile as int);
                }
            }
            true
        },
        _ => false,
    }
}

fn grid_at(l: &CoreLaunch, ax: GridAxis) -> (e: DimExpr)
    ensures
        e == match ax {
            GridAxis::X => l.grid[0],
            GridAxis::Y => l.grid[1],
            GridAxis::Z => l.grid[2],
        },
{
    match ax {
        GridAxis::X => l.grid[0],
        GridAxis::Y => l.grid[1],
        GridAxis::Z => l.grid[2],
    }
}

type GridAxesFound = (GridAxis, GridAxis, Option<(GridAxis, DimSource)>);

fn find_grid_axes(
    s: &OpSpec,
    l: &CoreLaunch,
    cs: &ContractionSpec,
    tile_m: u32,
    tile_n: u32,
) -> (out: Option<GridAxesFound>)
    requires
        cs.valid(s),
        cs.batch_dims@.len() <= 1,
        tile_m > 0 && tile_n > 0,
    ensures
        out is Some ==> {
            let (ma, na, bd) = out->Some_0;
            &&& ma != na
            &&& match bd {
                None => cs.batch_dims@.len() == 0 && (if ma != GridAxis::X && na != GridAxis::X {
                    l.grid[0]
                } else if ma != GridAxis::Y && na != GridAxis::Y {
                    l.grid[1]
                } else {
                    l.grid[2]
                }) == (DimExpr::Const { val: 1 }),
                Some((ba, bds)) => cs.batch_dims@.len() == 1 && bds == cs.batch_dims@[0] && ba != ma
                    && ba != na,
            }
            &&& forall|inp: InputState| #[trigger]
                input_valid(s, &inp) ==> {
                    let m = cs.m_dim.eval(&inp);
                    let n = cs.n_dim.eval(&inp);
                    let b = match bd {
                        None => 1int,
                        Some((_, bds)) => bds.eval(&inp),
                    };
                    let gm = spec_eval_dim_expr(
                        match ma {
                            GridAxis::X => l.grid[0],
                            GridAxis::Y => l.grid[1],
                            GridAxis::Z => l.grid[2],
                        },
                        inp.dims,
                    );
                    let gn = spec_eval_dim_expr(
                        match na {
                            GridAxis::X => l.grid[0],
                            GridAxis::Y => l.grid[1],
                            GridAxis::Z => l.grid[2],
                        },
                        inp.dims,
                    );
                    &&& spec_eval_dim_expr(l.grid[0], inp.dims) >= 1
                    &&& spec_eval_dim_expr(l.grid[1], inp.dims) >= 1
                    &&& spec_eval_dim_expr(l.grid[2], inp.dims) >= 1
                    &&& m % (tile_m as int) == 0 && gm * (tile_m as int) == m
                    &&& n % (tile_n as int) == 0 && gn * (tile_n as int) == n
                    &&& match bd {
                        None => true,
                        Some((ba, _)) => spec_eval_dim_expr(
                            match ba {
                                GridAxis::X => l.grid[0],
                                GridAxis::Y => l.grid[1],
                                GridAxis::Z => l.grid[2],
                            },
                            inp.dims,
                        ) == b,
                    }
                }
        },
{
    let perms: [(GridAxis, GridAxis, GridAxis); 6] = [
        (GridAxis::Y, GridAxis::X, GridAxis::Z),
        (GridAxis::X, GridAxis::Y, GridAxis::Z),
        (GridAxis::Y, GridAxis::Z, GridAxis::X),
        (GridAxis::Z, GridAxis::Y, GridAxis::X),
        (GridAxis::X, GridAxis::Z, GridAxis::Y),
        (GridAxis::Z, GridAxis::X, GridAxis::Y),
    ];
    let mut pi: usize = 0;
    while pi < 6
        invariant
            0 <= pi <= 6,
            cs.valid(s),
            cs.batch_dims@.len() <= 1,
            tile_m > 0 && tile_n > 0,
            perms@ == seq![
                (GridAxis::Y, GridAxis::X, GridAxis::Z),
                (GridAxis::X, GridAxis::Y, GridAxis::Z),
                (GridAxis::Y, GridAxis::Z, GridAxis::X),
                (GridAxis::Z, GridAxis::Y, GridAxis::X),
                (GridAxis::X, GridAxis::Z, GridAxis::Y),
                (GridAxis::Z, GridAxis::X, GridAxis::Y),
            ],
        decreases 6 - pi,
    {
        let (ma, na, ba) = perms[pi];
        let em = grid_at(l, ma);
        let en = grid_at(l, na);
        let eb = grid_at(l, ba);
        if check_grid_axis_expr(s, cs.m_dim, tile_m, em) && check_grid_axis_expr(
            s,
            cs.n_dim,
            tile_n,
            en,
        ) {
            if cs.batch_dims.is_empty() {
                if matches!(eb, DimExpr::Const { val: 1 }) {
                    return Some((ma, na, None));
                }
            } else {
                let bds = cs.batch_dims[0];
                proof {
                    assert forall|inp: InputState| #[trigger]
                        input_valid(s, &inp) implies bds.min_val() as int <= bds.eval(&inp)
                        <= bds.max_val() as int && bds.eval(&inp) % (bds.multiple() as int)
                        == 0 by {
                        let bsh = eval_dims(cs.batch_dims@, &inp);
                        assert(bsh[0] == bds.eval(&inp));
                    }
                }
                if check_grid_axis_expr(s, bds, 1, eb) {
                    return Some((ma, na, Some((ba, bds))));
                }
            }
        }
        pi += 1;
    }
    None
}

/// Exact IEEE-754 F32 bit pattern decoding check against a `CoreDy` constant.
pub fn f32_bits_matches_dy(bits: u32, d: CoreDy) -> (ok: bool)
    ensures
        ok ==> Storage::F32.finite(bits as int) && Storage::F32.decode(bits as int) == real_dy(d),
{
    let neg = (bits & 0x8000_0000u32) != 0;
    let mag = bits & 0x7fff_ffffu32;
    if mag > 0x7f7f_ffffu32 {
        return false;
    }
    let exp_u = mag / 0x0080_0000u32;
    let frac_u = mag % 0x0080_0000u32;
    let sig_u: i128 = if exp_u == 0 {
        frac_u as i128
    } else {
        (0x0080_0000u32 + frac_u) as i128
    };
    let e_i: i64 = if exp_u == 0 {
        -149i64
    } else {
        (exp_u as i64) - 150i64
    };
    let dec = CoreDy {
        m: if neg {
            -sig_u
        } else {
            sig_u
        },
        e: e_i,
    };
    let eq = dy_cmp(dec, d) == 0;
    if !eq {
        return false;
    }
    proof {
        reveal(vstd::arithmetic::power::pow);
        assert(Storage::F32.sign_bit() == 0x8000_0000 && pow2(Storage::F32.bits()) == 0x1_0000_0000
            && pow2(Storage::F32.fraction_bits()) == 8388608 && Storage::F32.sign_bit() / (2 * pow2(
            Storage::F32.fraction_bits(),
        ) as int) == 128) by (compute);
        assert(mag == bits % 0x8000_0000u32 && (neg == (bits >= 0x8000_0000u32))) by (bit_vector)
            requires
                neg == ((bits & 0x8000_0000u32) != 0),
                mag == (bits & 0x7fff_ffffu32),
        ;
        let f_r = (frac_u as real);
        lemma_two_shift(e_i as int, 23);
        assert(two((e_i as int) + 23) == 8388608real * two(e_i as int));
        let a = if exp_u == 0 {
            f_r / 8388608real
        } else {
            1real + f_r / 8388608real
        };
        assert(8388608real * a == (sig_u as real)) by {
            assert(8388608real * (f_r / 8388608real) == f_r) by (nonlinear_arith);
        }
        assert(a * two((e_i as int) + 23) == (sig_u as real) * two(e_i as int)) by (nonlinear_arith)
            requires
                8388608real * a == (sig_u as real),
                two((e_i as int) + 23) == 8388608real * two(e_i as int),
        ;
        lemma_dy_scale(dec);
        assert(Storage::F32.finite(bits as int));
        assert(Storage::F32.decode(bits as int) == if neg {
            -(a * two((e_i as int) + 23))
        } else {
            a * two((e_i as int) + 23)
        });
        assert(Storage::F32.decode(bits as int) == real_dy(dec)) by (nonlinear_arith)
            requires
                Storage::F32.decode(bits as int) == (if neg {
                    -(a * two((e_i as int) + 23))
                } else {
                    a * two((e_i as int) + 23)
                }),
                a * two((e_i as int) + 23) == (sig_u as real) * two(e_i as int),
                real_dy(dec) == (dec.m as real) * two(e_i as int),
                dec.m as int == (if neg {
                    -(sig_u as int)
                } else {
                    sig_u as int
                }),
        ;
        lemma_dy_to_rat_wf(dec);
        lemma_dy_to_rat_wf(d);
        lemma_dy_to_rat_def(dec);
        lemma_dy_to_rat_def(d);
        reveal(rat_eq);
        reveal(rat_le);
        assert(rat_le(dy_to_rat(dec), dy_to_rat(d)) && rat_le(dy_to_rat(d), dy_to_rat(dec)));
        lemma_rat_compare(dy_to_rat(dec), dy_to_rat(d));
        lemma_rat_compare(dy_to_rat(d), dy_to_rat(dec));
    }
    true
}

fn check_epilogue_and_error(
    l: &CoreLaunch,
    cs: &ContractionSpec,
    k_max: u64,
    scale_bits_cand: Option<u32>,
) -> (out: Option<(Option<u32>, DotLoopErrorPlan)>)
    requires
        real_dy(cs.bound_lhs) >= 0real && real_dy(cs.bound_rhs) >= 0real,
        cs.out_dtype is Bf16 || cs.out_dtype is F32,
    ensures
        out is Some ==> {
            let (scale_bits, err) = out->Some_0;
            let has_scale = matches!(cs.epilogue, EpilogueOp::Scale { .. });
            let scale_abs = match cs.epilogue {
                EpilogueOp::Identity => CoreDy { m: 1, e: 0 },
                EpilogueOp::Scale { factor } => CoreDy {
                    m: if factor.m < 0 {
                        (-factor.m) as i128
                    } else {
                        factor.m
                    },
                    e: factor.e,
                },
            };
            &&& err.sound(
                l.target_arch,
                cs.bound_lhs,
                cs.bound_rhs,
                cs.out_dtype,
                k_max,
                cs.abs_tol,
                has_scale,
                scale_abs,
            )
            &&& match (cs.epilogue, scale_bits) {
                (EpilogueOp::Identity, None) => true,
                (EpilogueOp::Scale { factor }, Some(sb)) => factor.m != i128::MIN
                    && Storage::F32.finite(sb as int) && Storage::F32.decode(sb as int) == real_dy(
                    factor,
                ),
                _ => false,
            }
        },
{
    let (scale_bits, scale_abs_opt) = match (cs.epilogue, scale_bits_cand) {
        (EpilogueOp::Identity, _) => (None, None),
        (EpilogueOp::Scale { factor }, Some(sb)) => {
            if factor.m == i128::MIN || !f32_bits_matches_dy(sb, factor) {
                return None;
            }
            let am = if factor.m < 0 {
                -factor.m
            } else {
                factor.m
            };
            let sa = CoreDy { m: am, e: factor.e };
            proof {
                lemma_dy_scale(sa);
                verimath_check::model_proofs::rounding::lemma_scale(sa.e as int);
                assert(real_dy(sa) >= 0real) by (nonlinear_arith)
                    requires
                        real_dy(sa) == (sa.m as real) * two(sa.e as int),
                        sa.m >= 0,
                        two(sa.e as int) > 0real,
                ;
            }
            (Some(sb), Some(sa))
        },
        (EpilogueOp::Scale { .. }, None) => return None,
    };
    let err = check_dot_error_plan(
        l.target_arch,
        cs.bound_lhs,
        cs.bound_rhs,
        cs.out_dtype,
        k_max,
        cs.abs_tol,
        scale_abs_opt,
    )?;
    Some((scale_bits, err))
}

proof fn lemma_validate_geo_grid_matches(
    s: &OpSpec,
    l: &CoreLaunch,
    cs: &ContractionSpec,
    rl: RingLayout,
    kind: PipelineKind,
    err: DotLoopErrorPlan,
    k_steps: u32,
    k_mult: u64,
    k_max: u64,
    b_max: u64,
    m_max: u64,
    n_max: u64,
    bm: u64,
    bmn: u64,
    bmn_bytes: u64,
    out_elem_bytes: u32,
)
    requires
        cs.valid(s),
        rl.valid(s, l, cs),
        l.block[0] == rl.num_threads && l.block[1] == 1 && l.block[2] == 1,
        rl.m_axis != rl.n_axis,
        match rl.batch_dim {
            None => {
                let unused = if rl.m_axis != GridAxis::X && rl.n_axis != GridAxis::X {
                    l.grid[0]
                } else if rl.m_axis != GridAxis::Y && rl.n_axis != GridAxis::Y {
                    l.grid[1]
                } else {
                    l.grid[2]
                };
                unused == (DimExpr::Const { val: 1 })
            },
            Some((ba, _)) => ba != rl.m_axis && ba != rl.n_axis,
        },
        out_elem_bytes == (if cs.out_dtype is Bf16 {
            2u32
        } else {
            4u32
        }),
        kind.k_steps() == k_steps as nat && rl.tile_k == 16 * k_steps,
        cs.k_dim.min_val() >= rl.tile_k as u64 && k_mult == cs.k_dim.multiple() && k_mult % (
        rl.tile_k as u64) == 0 && k_max == cs.k_dim.max_val() && k_max < 2_147_483_648 && k_max + (
        rl.tile_k as u64) < 4_294_967_296,
        (err.steps_max as int) * 16 == k_max as int,
        b_max == match rl.batch_dim {
            None => 1u64,
            Some((_, bds)) => bds.max_val(),
        },
        m_max == cs.m_dim.max_val() && n_max == cs.n_dim.max_val(),
        bm as int == (b_max as int) * (m_max as int),
        bmn as int == (bm as int) * (n_max as int),
        bmn_bytes as int == (bmn as int) * (out_elem_bytes as int) && bmn_bytes < 4_294_967_296,
        forall|inp: InputState| #[trigger]
            input_valid(s, &inp) ==> {
                let g_m = match rl.m_axis {
                    GridAxis::X => l.grid[0],
                    GridAxis::Y => l.grid[1],
                    GridAxis::Z => l.grid[2],
                };
                let g_n = match rl.n_axis {
                    GridAxis::X => l.grid[0],
                    GridAxis::Y => l.grid[1],
                    GridAxis::Z => l.grid[2],
                };
                &&& spec_eval_dim_expr(l.grid[0], inp.dims) >= 1
                &&& spec_eval_dim_expr(l.grid[1], inp.dims) >= 1
                &&& spec_eval_dim_expr(l.grid[2], inp.dims) >= 1
                &&& cs.m_dim.eval(&inp) % (rl.tile_m as int) == 0
                &&& spec_eval_dim_expr(g_m, inp.dims) * (rl.tile_m as int) == cs.m_dim.eval(&inp)
                &&& cs.n_dim.eval(&inp) % (rl.tile_n as int) == 0
                &&& spec_eval_dim_expr(g_n, inp.dims) * (rl.tile_n as int) == cs.n_dim.eval(&inp)
                &&& match rl.batch_dim {
                    None => true,
                    Some((ba, bd)) => spec_eval_dim_expr(
                        match ba {
                            GridAxis::X => l.grid[0],
                            GridAxis::Y => l.grid[1],
                            GridAxis::Z => l.grid[2],
                        },
                        inp.dims,
                    ) == bd.eval(&inp),
                }
            },
    ensures
        grid_matches_ring(s, l, cs, rl, kind, err),
{
    assert forall|inp: InputState| #[trigger] input_valid(s, &inp) implies {
        let m = cs.m_dim.eval(&inp);
        let n = cs.n_dim.eval(&inp);
        let k = cs.k_dim.eval(&inp);
        let b = match rl.batch_dim {
            None => 1int,
            Some((_, bd)) => bd.eval(&inp),
        };
        &&& k % (rl.tile_k as int) == 0 && k >= rl.tile_k as int
        &&& k < 2147483648 && k + (rl.tile_k as int) < 4294967296
        &&& ((k / (rl.tile_k as int)) as nat) * kind.k_steps() <= err.steps_max as nat
        &&& b * m * n * (out_elem_bytes as int) < 4294967296
    } by {
        let m = cs.m_dim.eval(&inp);
        let n = cs.n_dim.eval(&inp);
        let k = cs.k_dim.eval(&inp);
        let b = match rl.batch_dim {
            None => 1int,
            Some((_, bd)) => bd.eval(&inp),
        };
        lemma_mult_divisible(k, k_mult as int, rl.tile_k as int);
        lemma_cdiv_exact(k, rl.tile_k as int);
        assert(((k / (rl.tile_k as int)) as nat) * kind.k_steps() <= err.steps_max as nat)
            by (nonlinear_arith)
            requires
                (k / (rl.tile_k as int)) * (rl.tile_k as int) == k,
                rl.tile_k as int == 16 * (k_steps as int),
                kind.k_steps() == k_steps as nat,
                k <= k_max as int,
                (err.steps_max as int) * 16 == k_max as int,
                k >= rl.tile_k as int,
        ;
        assert(1 <= b * m && b * m <= bm as int) by (nonlinear_arith)
            requires
                1 <= b <= b_max as int,
                1 <= m <= m_max as int,
                bm as int == (b_max as int) * (m_max as int),
        ;
        assert(1 <= (b * m) * n && (b * m) * n <= bmn as int) by (nonlinear_arith)
            requires
                1 <= b * m <= bm as int,
                1 <= n <= n_max as int,
                bmn as int == (bm as int) * (n_max as int),
        ;
        assert(b * m * n * (out_elem_bytes as int) <= bmn_bytes as int) by (nonlinear_arith)
            requires
                1 <= b * m * n <= bmn as int,
                out_elem_bytes == 2 || out_elem_bytes == 4,
                bmn_bytes as int == (bmn as int) * (out_elem_bytes as int),
        ;
    }
}

/// Verified check of `RingLayout::valid`, `SymEnv`, `PipelineKind`, `grid_matches_ring`,
/// and `DotLoopErrorPlan::sound` given candidate ring regions & offsets discovered by pre-scan.
pub(super) fn validate_pipeline_geo(
    s: &OpSpec,
    l: &CoreLaunch,
    cs: &ContractionSpec,
    stages: u32,
    full_region: u32,
    empty_region: u32,
    arena_region: u32,
    slot_stride: u32,
    a_off: u32,
    b_off: u32,
    scale_bits_cand: Option<u32>,
) -> (out: Option<(RingLayout, SymEnv, PipelineKind, DotLoopErrorPlan)>)
    requires
        cs.valid(s),
    ensures
        out is Some ==> {
            let (rl, env, kind, err) = out->Some_0;
            let has_scale = matches!(cs.epilogue, EpilogueOp::Scale { .. });
            let scale_abs = match cs.epilogue {
                EpilogueOp::Identity => CoreDy { m: 1, e: 0 },
                EpilogueOp::Scale { factor } => CoreDy {
                    m: if factor.m < 0 {
                        (-factor.m) as i128
                    } else {
                        factor.m
                    },
                    e: factor.e,
                },
            };
            &&& rl.valid(s, l, cs)
            &&& grid_matches_ring(s, l, cs, rl, kind, err)
            &&& err.sound(
                l.target_arch,
                cs.bound_lhs,
                cs.bound_rhs,
                cs.out_dtype,
                cs.k_dim.max_val(),
                cs.abs_tol,
                has_scale,
                scale_abs,
            )
            &&& env.num_threads == rl.num_threads && env.batch_dim == rl.batch_dim
            &&& env.m_dim == cs.m_dim && env.n_dim == cs.n_dim && env.k_dim == cs.k_dim
            &&& env.m_axis == rl.m_axis && env.n_axis == rl.n_axis
            &&& env.tile_m == rl.tile_m && env.tile_n == rl.tile_n && env.tile_k == rl.tile_k
            &&& env.out_buf == rl.out_buf
            &&& env.out_elem_bytes == (if cs.out_dtype is Bf16 {
                2u32
            } else {
                4u32
            })
            &&& env.ring_stages == rl.stages
            &&& env.full_region == rl.full_region && env.empty_region == rl.empty_region
            &&& env.arena_region == rl.arena_region && env.slot_stride == rl.slot_stride
            &&& match (cs.epilogue, env.scale_bits) {
                (EpilogueOp::Identity, None) => true,
                (EpilogueOp::Scale { factor }, Some(sb)) => factor.m != i128::MIN
                    && Storage::F32.finite(sb as int) && Storage::F32.decode(sb as int) == real_dy(
                    factor,
                ),
                _ => false,
            }
            &&& match kind {
                PipelineKind::WgmmaSs { n_dim, k_steps } => l.target_arch.spec_supports_wgmma()
                    && rl.num_threads == 128 && rl.tile_m == 64 && rl.tile_n == n_dim && (n_dim == 8
                    || n_dim == 16 || n_dim == 32 || n_dim == 64) && (k_steps == 1 || k_steps == 2
                    || k_steps == 4) && rl.tile_k == 16 * k_steps && (rl.swizzle_a is Xor32B
                    || rl.swizzle_a is Xor64B || rl.swizzle_a is Xor128B) && (rl.swizzle_b is Xor32B
                    || rl.swizzle_b is Xor64B || rl.swizzle_b is Xor128B) && swizzle_period_bytes(
                    rl.swizzle_a,
                ) == 2 * (rl.tile_k as int) && swizzle_period_bytes(rl.swizzle_b) == 2 * (
                rl.tile_k as int),
                PipelineKind::MmaSync { m_panels, n_panels, k_steps } => (
                l.target_arch.spec_is_hopper() || l.target_arch.spec_is_blackwell())
                    && rl.num_threads == 32 && (m_panels == 1 || m_panels == 2) && (n_panels == 1
                    || n_panels == 2 || n_panels == 4) && (k_steps == 1 || k_steps == 2 || k_steps
                    == 4) && rl.tile_m == 16 * m_panels && rl.tile_n == 8 * n_panels && rl.tile_k
                    == 16 * k_steps,
            }
        },
{
    if cs.batch_dims.len() > 1 {
        return None;
    }
    let is_3d = cs.batch_dims.len() == 1;
    let rank: usize = if is_3d {
        3
    } else {
        2
    };
    if l.block[1] != 1 || l.block[2] != 1 {
        return None;
    }
    let num_threads = l.block[0];
    if (num_threads != 32 && num_threads != 128) || stages < 2 {
        return None;
    }
    if stages > 16 {
        return None;
    }
    if full_region == empty_region || full_region == arena_region || empty_region == arena_region {
        return None;
    }
    if l.params.len() > u32::MAX as usize {
        return None;
    }
    // Locate TMA descriptor parameters for lhs_buf and rhs_buf.

    let mut a_info: Option<(u32, u32)> = None;
    let mut b_info: Option<(u32, u32)> = None;
    let mut pi: usize = 0;
    while pi < l.params.len()
        invariant
            0 <= pi <= l.params@.len() <= u32::MAX as int,
            a_info is Some ==> {
                let (pid, mid) = a_info->Some_0;
                (pid as int) < l.params@.len() && (mid as int) < l.tensor_maps@.len()
                    && l.params@[pid as int].kind == (CoreParamKind::TensorMap { map_id: mid })
                    && l.tensor_maps@[mid as int].buf_id == cs.lhs_buf
            },
            b_info is Some ==> {
                let (pid, mid) = b_info->Some_0;
                (pid as int) < l.params@.len() && (mid as int) < l.tensor_maps@.len()
                    && l.params@[pid as int].kind == (CoreParamKind::TensorMap { map_id: mid })
                    && l.tensor_maps@[mid as int].buf_id == cs.rhs_buf
            },
        decreases l.params@.len() - pi,
    {
        if let CoreParamKind::TensorMap { map_id } = l.params[pi].kind {
            if (map_id as usize) < l.tensor_maps.len() {
                let bid = l.tensor_maps[map_id as usize].buf_id;
                if bid == cs.lhs_buf && a_info.is_none() {
                    a_info = Some((pi as u32, map_id));
                } else if bid == cs.rhs_buf && b_info.is_none() {
                    b_info = Some((pi as u32, map_id));
                }
            }
        }
        pi += 1;
    }
    let (a_param_id, a_map_id) = a_info?;
    let (b_param_id, b_map_id) = b_info?;
    let ma = &l.tensor_maps[a_map_id as usize];
    let mb = &l.tensor_maps[b_map_id as usize];
    if ma.box_dims.len() != rank || ma.elem_strides.len() != rank || mb.box_dims.len() != rank
        || mb.elem_strides.len() != rank {
        return None;
    }
    let mut di: usize = 0;
    while di < rank
        invariant
            0 <= di <= rank,
            ma.elem_strides@.len() == rank && mb.elem_strides@.len() == rank,
            forall|d: int| 0 <= d < di ==> ma.elem_strides@[d] == 1 && mb.elem_strides@[d] == 1,
        decreases rank - di,
    {
        if ma.elem_strides[di] != 1 || mb.elem_strides[di] != 1 {
            return None;
        }
        di += 1;
    }
    let tile_k = ma.box_dims[0];
    let tile_m = ma.box_dims[1];
    let tile_n = mb.box_dims[1];
    if mb.box_dims[0] != tile_k || (is_3d && (ma.box_dims[2] != 1 || mb.box_dims[2] != 1)) {
        return None;
    }
    let swizzle_a = ma.swizzle;
    let swizzle_b = mb.swizzle;
    if matches!(swizzle_a, SwizzleKind::Pad16B) || matches!(swizzle_b, SwizzleKind::Pad16B) {
        return None;
    }
    if tile_k != 16 && tile_k != 32 && tile_k != 64 {
        return None;
    }
    let k_steps = tile_k / 16;
    let kind = if num_threads == 128 {
        if !target_supports_wgmma(l.target_arch) || tile_m != 64 || (tile_n != 8 && tile_n != 16
            && tile_n != 32 && tile_n != 64) {
            return None;
        }
        if matches!(swizzle_a, SwizzleKind::Linear) || matches!(swizzle_b, SwizzleKind::Linear) {
            return None;
        }
        if swizzle_period_u32(swizzle_a) != 2 * tile_k || swizzle_period_u32(swizzle_b) != 2
            * tile_k {
            return None;
        }
        PipelineKind::WgmmaSs { n_dim: tile_n, k_steps }
    } else {
        if !target_supports_mma(l.target_arch) || (tile_m != 16 && tile_m != 32) || (tile_n != 8
            && tile_n != 16 && tile_n != 32) {
            return None;
        }
        PipelineKind::MmaSync { m_panels: tile_m / 16, n_panels: tile_n / 8, k_steps }
    };
    if !box_row_bytes_valid_exec(swizzle_a, 2 * tile_k) || !box_row_bytes_valid_exec(
        swizzle_b,
        2 * tile_k,
    ) {
        return None;
    }
    assert(tile_m <= 64 && tile_n <= 64 && tile_k <= 64);
    assert(2 * (tile_m as int) * (tile_k as int) <= 8192 && 2 * (tile_n as int) * (tile_k as int)
        <= 8192) by (nonlinear_arith)
        requires
            0 <= tile_m <= 64 && 0 <= tile_n <= 64 && 0 <= tile_k <= 64,
    ;
    let a_bytes = 2 * tile_m * tile_k;
    let b_bytes = 2 * tile_n * tile_k;
    assert(a_bytes <= 8192 && b_bytes <= 8192);
    if a_bytes + b_bytes > 1_048_575 {
        return None;
    }
    let al_a = swizzle_base_align_u32(swizzle_a);
    let al_b = swizzle_base_align_u32(swizzle_b);
    if slot_stride == 0 || slot_stride % 128 != 0 || slot_stride % al_a != 0 || slot_stride % al_b
        != 0 || a_off % al_a != 0 || b_off % al_b != 0 {
        return None;
    }
    let a_end = a_off.checked_add(a_bytes)?;
    let b_end = b_off.checked_add(b_bytes)?;
    if a_end > b_off || b_end > slot_stride {
        return None;
    }
    // Check shared regions exist with required size & alignment.

    let fi = find_shared_region(l, full_region)?;
    let ei = find_shared_region(l, empty_region)?;
    let ai = find_shared_region(l, arena_region)?;
    let f_bytes = region_bytes_u64(l, fi)?;
    let e_bytes = region_bytes_u64(l, ei)?;
    let ar_bytes = region_bytes_u64(l, ai)?;
    let need_bar = (stages as u64) * 8;
    let need_arena = (stages as u64).checked_mul(slot_stride as u64)?;
    if f_bytes < need_bar || l.shared_regions[fi].align_bytes < 8
        || l.shared_regions[fi].align_bytes % 8 != 0 {
        return None;
    }
    if e_bytes < need_bar || l.shared_regions[ei].align_bytes < 8
        || l.shared_regions[ei].align_bytes % 8 != 0 {
        return None;
    }
    if ar_bytes < need_arena || ar_bytes > 1_048_576 || l.shared_regions[ai].align_bytes % 128 != 0
        || l.shared_regions[ai].align_bytes % al_a != 0 || l.shared_regions[ai].align_bytes % al_b
        != 0 {
        return None;
    }
    // Match grid axes and check K divisibility & output byte bounds.

    let (m_axis, n_axis, batch_dim) = find_grid_axes(s, l, cs, tile_m, tile_n)?;
    let k_min = dim_source_min(cs.k_dim);
    let k_max = dim_source_max(cs.k_dim);
    let k_mult = dim_source_mult(cs.k_dim);
    if k_min < tile_k as u64 || k_mult % (tile_k as u64) != 0 || k_max >= 2_147_483_648 || k_max + (
    tile_k as u64) >= 4_294_967_296 {
        return None;
    }
    let out_elem_bytes: u32 = match cs.out_dtype {
        Storage::Bf16 => 2,
        Storage::F32 => 4,
        _ => return None,
    };
    let b_max: u64 = match batch_dim {
        None => 1,
        Some((_, bds)) => dim_source_max(bds),
    };
    let m_max = dim_source_max(cs.m_dim);
    let n_max = dim_source_max(cs.n_dim);
    let bm = b_max.checked_mul(m_max)?;
    let bmn = bm.checked_mul(n_max)?;
    let bmn_bytes = bmn.checked_mul(out_elem_bytes as u64)?;
    if bmn_bytes >= 4_294_967_296 {
        return None;
    }
    let (scale_bits, err) = check_epilogue_and_error(l, cs, k_max, scale_bits_cand)?;
    let rl = RingLayout {
        num_threads,
        stages,
        full_region,
        empty_region,
        arena_region,
        slot_stride,
        a_off,
        a_bytes,
        a_map_id,
        a_param_id,
        swizzle_a,
        b_off,
        b_bytes,
        b_map_id,
        b_param_id,
        swizzle_b,
        tile_m,
        tile_n,
        tile_k,
        batch_dim,
        m_axis,
        n_axis,
        lhs_buf: cs.lhs_buf,
        rhs_buf: cs.rhs_buf,
        out_buf: cs.out_buf,
    };
    let env = SymEnv {
        num_threads,
        batch_dim,
        m_dim: cs.m_dim,
        n_dim: cs.n_dim,
        k_dim: cs.k_dim,
        m_axis,
        n_axis,
        tile_m,
        tile_n,
        tile_k,
        out_buf: cs.out_buf,
        out_elem_bytes,
        ring_stages: stages,
        full_region,
        empty_region,
        arena_region,
        slot_stride,
        scale_bits,
    };
    proof {
        assert(rl.valid(s, l, cs)) by {
            assert(verikernel_model::satisfaction::general::block_threads(l) == num_threads as nat);
            assert(placement::names(l.shared_regions@, rl.full_region, fi as int)
                && placement::region_bytes(l, l.shared_regions@[fi as int]) >= (rl.stages as nat)
                * 8 && l.shared_regions@[fi as int].align_bytes >= 8
                && l.shared_regions@[fi as int].align_bytes % 8 == 0);
            assert(placement::names(l.shared_regions@, rl.empty_region, ei as int)
                && placement::region_bytes(l, l.shared_regions@[ei as int]) >= (rl.stages as nat)
                * 8 && l.shared_regions@[ei as int].align_bytes >= 8
                && l.shared_regions@[ei as int].align_bytes % 8 == 0);
            assert(placement::names(l.shared_regions@, rl.arena_region, ai as int)
                && placement::region_bytes(l, l.shared_regions@[ai as int]) >= (rl.stages as nat)
                * (rl.slot_stride as nat) && placement::region_bytes(
                l,
                l.shared_regions@[ai as int],
            ) <= 1048576 && (l.shared_regions@[ai as int].align_bytes as int) % 128 == 0 && (
            l.shared_regions@[ai as int].align_bytes as int) % tma_base_align(rl.swizzle_a) == 0
                && (l.shared_regions@[ai as int].align_bytes as int) % tma_base_align(rl.swizzle_b)
                == 0);
            assert((rl.a_bytes as int) == 2 * (rl.tile_m as int) * (rl.tile_k as int) && (
            rl.b_bytes as int) == 2 * (rl.tile_n as int) * (rl.tile_k as int));
            assert((rl.slot_stride as int) % tma_base_align(rl.swizzle_a) == 0 && (
            rl.slot_stride as int) % tma_base_align(rl.swizzle_b) == 0 && (rl.a_off as int)
                % tma_base_align(rl.swizzle_a) == 0 && (rl.b_off as int) % tma_base_align(
                rl.swizzle_b,
            ) == 0);
            assert(tma_box_row_bytes_valid(rl.swizzle_a, 2 * (rl.tile_k as int))
                && tma_box_row_bytes_valid(rl.swizzle_b, 2 * (rl.tile_k as int)));
            assert(rl.batch_dim is Some <==> is_3d);
        }
        lemma_validate_geo_grid_matches(
            s,
            l,
            cs,
            rl,
            kind,
            err,
            k_steps,
            k_mult,
            k_max,
            b_max,
            m_max,
            n_max,
            bm,
            bmn,
            bmn_bytes,
            out_elem_bytes,
        );
    }
    Some((rl, env, kind, err))
}

} // verus!
