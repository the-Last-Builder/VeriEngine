//! Top-level exported verifier for operator-agnostic Tiled Online
//! Rescaled-Monoid Reduction kernels.
//!
//! Exports `verify_online_reduce(s, p, l, lines)` with NO preconditions and
//! postcondition `ok ==> kernel_satisfies_spec(s, p, l)`, handling BOTH:
//! - `!static_abi_launch(s, l)` (multi-dim / symbolic `S` / 3D grid) via
//!   `general::kernel_satisfies_spec`, and
//! - `static_abi_launch(s, l)` (1D flattened `[H*S*128]` / 1D constant grid,
//!   both single-pass tiled online and two-pass) via `static_kernel_prelude` +
//!   `grid::grid_execution`.
use super::err::*;
use super::prologue_sym::*;
use super::reduce_grid::*;
use super::reduce_return::*;
use super::reduce_return_static::*;
use super::single_pass_match::*;
use super::spec::*;
use super::spec_types::*;
use super::two_pass::*;
use crate::model_proofs::satisfaction::binding::*;
use crate::tiled::contraction_eval::*;
use crate::tiled::prelude::{
    check_abi_valid, check_binding_realizable, check_grid_geometry, check_program_valid,
};
use verikernel_format::emit::lower_ptx;
use verikernel_model::effects::element::ownership as cells;
use verikernel_model::geometry as static_geom;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::machine::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::{general, grid as static_grid, *};
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::{Extent, OpSpec, Storage};
use vstd::arithmetic::power2::*;
use vstd::prelude::*;

verus! {

fn check_lines_scalar_only(lines: &Vec<FlatPtxLine>) -> (out: (bool, bool))
    ensures
        out.0 ==> !needs_cta(lines@) && !has_joint_site(lines@) && !general::has_tma_or_mbar_site(
            lines@,
        ),
        out.1 ==> forall|i: int|
            0 <= i < lines@.len() ==> match #[trigger] lines@[i] {
                FlatPtxLine::Inst { inst: KernelInst::LoadParamU32 { .. } } => false,
                _ => true,
            },
{
    let mut scalar_ok = true;
    let mut no_u32_param = true;
    let mut i: usize = 0;
    while i < lines.len()
        invariant
            i <= lines@.len(),
            scalar_ok ==> forall|k: int|
                0 <= k < i ==> match #[trigger] lines@[k] {
                    FlatPtxLine::Inst { inst } => !cta_instruction(inst) && !(
                    inst is ShflSyncBflyF32) && !general::async_tma_opcode(inst),
                    _ => true,
                },
            no_u32_param ==> forall|k: int|
                0 <= k < i ==> match #[trigger] lines@[k] {
                    FlatPtxLine::Inst { inst: KernelInst::LoadParamU32 { .. } } => false,
                    _ => true,
                },
        decreases lines.len() - i,
    {
        if let FlatPtxLine::Inst { inst } = &lines[i] {
            if matches!(
                inst,
                KernelInst::BarSync
                    | KernelInst::SmemBase { .. }
                    | KernelInst::CvtRnBf16x2F32 { .. }
                    | KernelInst::LdMatrixX4B16 { .. }
                    | KernelInst::StMatrixX4B16 { .. }
                    | KernelInst::MmaSyncBf16M16N8K16 { .. }
                    | KernelInst::WgmmaFence
                    | KernelInst::WgmmaMmaAsyncSsBf16 { .. }
                    | KernelInst::WgmmaMmaAsyncRsBf16 { .. }
                    | KernelInst::WgmmaCommitGroup
                    | KernelInst::WgmmaWaitGroup { .. }
                    | KernelInst::FenceProxyAsyncSharedCta
                    | KernelInst::ShflSyncBflyF32 { .. }
                    | KernelInst::LoadParamTensorMap { .. }
                    | KernelInst::TmaLoadG2S { .. }
                    | KernelInst::TmaStoreS2G { .. }
                    | KernelInst::BulkCommitGroup
                    | KernelInst::BulkWaitGroup { .. }
                    | KernelInst::MbarrierInit { .. }
                    | KernelInst::FenceMbarrierInitReleaseCluster
                    | KernelInst::MbarrierArriveExpectTx { .. }
                    | KernelInst::MbarrierArrive { .. }
                    | KernelInst::MbarrierWaitParity { .. }
                    | KernelInst::SetMaxNReg { .. }
            ) {
                scalar_ok = false;
            }
            if matches!(inst, KernelInst::LoadParamU32 { .. }) {
                no_u32_param = false;
            }
        }
        i += 1;
    }
    (scalar_ok, no_u32_param)
}

fn extract_pow2_shift(v: u32) -> (out: Option<u32>)
    ensures
        out is Some ==> out->Some_0 <= 16 && v as nat == pow2(out->Some_0 as nat),
{
    let mut b: u32 = 0;
    while b <= 16
        invariant
            b <= 17,
        decreases 17 - b,
    {
        if pow2_u32_exec(b) == v {
            return Some(b);
        }
        b += 1;
    }
    None
}

fn compute_batch_bounds(s: &OpSpec, sp: &OnlineReduceSpec) -> (out: Option<(u64, bool, bool)>)
    requires
        sp.valid(s),
    ensures
        out is Some ==> {
            let (b_max, all_one, all_const) = out->Some_0;
            &&& 0 < b_max <= 16_777_216
            &&& forall|inp: InputState| #[trigger]
                input_valid(s, &inp) ==> {
                    let bp = batch_prod_spec(sp, &inp);
                    &&& 0 < bp <= b_max as nat
                    &&& (all_one ==> bp == 1)
                    &&& (all_const ==> bp == b_max as nat)
                }
        },
{
    let r = sp.batch_dims.len();
    let mut prod: u64 = 1;
    let mut all_one = true;
    let mut all_const = true;
    let mut j: usize = 0;
    while j < r
        invariant
            j <= r == sp.batch_dims@.len(),
            sp.valid(s),
            0 < prod <= 16_777_216,
            forall|inp: InputState| #[trigger]
                input_valid(s, &inp) ==> {
                    let pref = size(eval_dims(sp.batch_dims@, &inp).take(j as int));
                    &&& 0 < pref <= prod as nat
                    &&& (all_one ==> pref == 1)
                    &&& (all_const ==> pref == prod as nat)
                },
        decreases r - j,
    {
        let d = sp.batch_dims[j];
        let (hi, is_c) = match d {
            DimSource::Const(v) => (v, true),
            DimSource::Sym { max, .. } => (max, false),
        };
        if hi == 0 || hi > 16_777_216 {
            return None;
        }
        assert(0 < (prod as int) * (hi as int) <= u64::MAX) by (nonlinear_arith)
            requires
                0 < prod <= 16_777_216,
                0 < hi <= 16_777_216,
        ;
        let next = prod * hi;
        if next > 16_777_216 {
            return None;
        }
        let next_one = all_one && hi == 1;
        let next_const = all_const && is_c;
        proof {
            reveal(OnlineReduceSpec::valid);
            assert forall|inp: InputState| #[trigger] input_valid(s, &inp) implies {
                let pref = size(eval_dims(sp.batch_dims@, &inp).take((j + 1) as int));
                &&& 0 < pref <= next as nat
                &&& (next_one ==> pref == 1)
                &&& (next_const ==> pref == next as nat)
            } by {
                let bsh = eval_dims(sp.batch_dims@, &inp);
                let prev_s = bsh.take(j as int);
                let cur_s = bsh.take((j + 1) as int);
                assert(cur_s.drop_last() =~= prev_s && cur_s.last() == bsh[j as int]);
                lemma_size_drop_last(cur_s);
                let dv = bsh[j as int];
                assert(0 < dv <= hi as int);
                if is_c {
                    assert(dv == hi as int);
                }
                let p_sz = size(prev_s);
                assert(size(cur_s) == p_sz * (dv as nat));
                assert(0 < p_sz * (dv as nat) <= (prod as nat) * (hi as nat)) by (nonlinear_arith)
                    requires
                        0 < p_sz <= prod as nat,
                        0 < dv <= hi as int,
                ;
                if next_one {
                    assert(p_sz == 1 && dv == 1);
                }
                if next_const {
                    assert(p_sz == prod as nat && dv == hi as int);
                    assert(p_sz * (dv as nat) == next as nat);
                }
            }
        }
        prod = next;
        all_one = next_one;
        all_const = next_const;
        j += 1;
    }
    proof {
        assert forall|inp: InputState| #[trigger] input_valid(s, &inp) implies {
            let bp = batch_prod_spec(sp, &inp);
            0 < bp <= prod as nat && (all_one ==> bp == 1) && (all_const ==> bp == prod as nat)
        } by {
            let bsh = eval_dims(sp.batch_dims@, &inp);
            assert(bsh.take(r as int) =~= bsh);
        }
    }
    Some((prod, all_one, all_const))
}

fn dim_expr_matches_source(e: DimExpr, d: DimSource) -> (ok: bool)
    ensures
        ok ==> forall|env: spec_fn(u32) -> int|
            spec_eval_dim_expr(e, env) == match d {
                DimSource::Const(v) => v as int,
                DimSource::Sym { dim_id, .. } => env(dim_id),
            },
{
    match (e, d) {
        (DimExpr::Const { val: v1 }, DimSource::Const(v2)) => v1 == v2,
        (DimExpr::Dim { dim_id: d1 }, DimSource::Sym { dim_id: d2, .. }) => d1 == d2,
        _ => false,
    }
}

fn match_grid_layout(
    s: &OpSpec,
    sp: &OnlineReduceSpec,
    l: &CoreLaunch,
    b_max: u64,
    b_is_one: bool,
    b_all_const: bool,
) -> (out: Option<GridLayout>)
    requires
        sp.valid(s),
        l.block[0] == 128 && l.block[1] == 1 && l.block[2] == 1,
        forall|inp: InputState| #[trigger]
            input_valid(s, &inp) ==> {
                let bp = batch_prod_spec(sp, &inp);
                0 < bp <= b_max as nat && (b_is_one ==> bp == 1) && (b_all_const ==> bp
                    == b_max as nat)
            },
    ensures
        out is Some ==> forall|inp: InputState| #[trigger]
            input_valid(s, &inp) ==> layout_matches_launch(
                out->Some_0,
                sp,
                l,
                &inp,
                batch_prod_spec(sp, &inp),
            ),
{
    if b_is_one {
        if let (Some(h_bits), DimSource::Const(sv)) = (extract_pow2_shift(sp.heads), sp.seq_dim) {
            if (sp.heads as u64) <= 65536 && sv <= 65536 {
                assert((sp.heads as int) * (sv as int) <= u64::MAX) by (nonlinear_arith)
                    requires
                        0 <= sp.heads <= 65536,
                        0 <= sv <= 65536,
                ;
                let hs = (sp.heads as u64) * sv;
                let g0_ok = match l.grid[0] {
                    DimExpr::Const { val } => val == hs,
                    _ => false,
                };
                if g0_ok && matches!(l.grid[1], DimExpr::Const { val: 1 })
                    && matches!(l.grid[2], DimExpr::Const { val: 1 }) {
                    proof {
                        reveal(OnlineReduceSpec::valid);
                    }
                    return Some(GridLayout::Interleaved1D { h_bits });
                }
            }
        }
    }
    let gz_const_b = match l.grid[2] {
        DimExpr::Const { val } => val == b_max,
        _ => false,
    };
    let gz_ok = if (b_is_one && matches!(l.grid[2], DimExpr::Const { val: 1 })) || (b_all_const
        && gz_const_b) {
        true
    } else if sp.batch_dims.len() == 1 && dim_expr_matches_source(l.grid[2], sp.batch_dims[0]) {
        proof {
            reveal(OnlineReduceSpec::valid);
            assert forall|inp: InputState| #[trigger]
                input_valid(s, &inp) implies general::grid_extent_at(l, &inp, 2) == batch_prod_spec(
                sp,
                &inp,
            ) by {
                let bsh = eval_dims(sp.batch_dims@, &inp);
                assert(bsh.len() == 1 && bsh[0] == sp.batch_dims@[0].eval(&inp) > 0);
                assert(bsh.skip(1) =~= Seq::<int>::empty());
                reveal_with_fuel(size, 2);
                assert(size(bsh) == bsh[0] as nat);
            }
        }
        true
    } else {
        false
    };
    if !gz_ok {
        return None;
    }
    let g1_is_h = match l.grid[1] {
        DimExpr::Const { val } => val == sp.heads as u64,
        _ => false,
    };
    let g0_is_h = match l.grid[0] {
        DimExpr::Const { val } => val == sp.heads as u64,
        _ => false,
    };
    if dim_expr_matches_source(l.grid[0], sp.seq_dim) && g1_is_h {
        proof {
            reveal(OnlineReduceSpec::valid);
        }
        Some(GridLayout::Factored3D { swap_xy: false })
    } else if g0_is_h && dim_expr_matches_source(l.grid[1], sp.seq_dim) {
        proof {
            reveal(OnlineReduceSpec::valid);
        }
        Some(GridLayout::Factored3D { swap_xy: true })
    } else {
        None
    }
}

fn find_scalar_dim_param(l: &CoreLaunch, dim_id: u32) -> (out: Option<u32>)
    ensures
        out is Some ==> (out->Some_0 as int) < l.params@.len() && l.params@[out->Some_0 as int].kind
            == (CoreParamKind::ScalarDim { dim_id }),
{
    let mut i: usize = 0;
    while i < l.params.len()
        invariant
            i <= l.params@.len(),
        decreases l.params.len() - i,
    {
        if let CoreParamKind::ScalarDim { dim_id: d } = l.params[i].kind {
            if d == dim_id && i <= u32::MAX as usize {
                return Some(i as u32);
            }
        }
        i += 1;
    }
    None
}

fn check_static_1d_buffers(s: &OpSpec) -> (ok: bool)
    requires
        s.domain.dims@.len() == 0,
    ensures
        ok ==> forall|i: int|
            0 <= i < s.domain.buffers@.len() ==> {
                let b = #[trigger] s.domain.buffers@[i];
                b.shape@.len() == 1 && match b.shape@[0] {
                    Extent::Const { val } => 1 <= val <= 4294967296,
                    _ => false,
                }
            },
{
    let mut i: usize = 0;
    while i < s.domain.buffers.len()
        invariant
            i <= s.domain.buffers@.len(),
            forall|k: int|
                0 <= k < i ==> {
                    let b = #[trigger] s.domain.buffers@[k];
                    b.shape@.len() == 1 && match b.shape@[0] {
                        Extent::Const { val } => 1 <= val <= 4294967296,
                        _ => false,
                    }
                },
        decreases s.domain.buffers.len() - i,
    {
        let b = &s.domain.buffers[i];
        if b.shape.len() != 1 {
            return false;
        }
        match b.shape[0] {
            Extent::Const { val } => {
                if val < 1 {
                    return false;
                }
                if val > 4294967296 {
                    return false;
                }
            },
            _ => return false,
        }
        i += 1;
    }
    true
}

proof fn lemma_general_implies_static_prelude(s: &OpSpec, p: &KernelProgram, l: &CoreLaunch)
    requires
        spec_valid(s),
        static_abi_launch(s, l),
        !needs_cta(kernel_lines(p)),
        !general::has_tma_or_mbar_site(kernel_lines(p)),
        forall|i: int|
            0 <= i < kernel_lines(p).len() ==> match #[trigger] kernel_lines(p)[i] {
                FlatPtxLine::Inst { inst: KernelInst::LoadParamU32 { .. } } => false,
                _ => true,
            },
        general::abi_valid(s, p, l),
        general::program_valid(p, l),
        general::block_register_budget(p, l),
        l.params@.len() == s.domain.buffers@.len(),
        forall|b: int|
            0 <= b < s.domain.buffers@.len() ==> verikernel_model::effects::element::supported(
                (#[trigger] s.domain.buffers@[b]).dtype,
            ),
        l.grid[1] == (DimExpr::Const { val: 1 }) && l.grid[2] == (DimExpr::Const { val: 1 }),
        l.block[0] == 128 && l.block[1] == 1 && l.block[2] == 1,
        forall|inp: InputState| #[trigger]
            input_valid(s, &inp) ==> general::grid_geometry(s, l, &inp),
        forall|i: int|
            0 <= i < s.domain.buffers@.len() ==> {
                let b = #[trigger] s.domain.buffers@[i];
                b.shape@.len() == 1 && match b.shape@[0] {
                    Extent::Const { val } => 1 <= val <= 4294967296,
                    _ => false,
                }
            },
    ensures
        static_kernel_prelude(s, p, l),
        static_geom::grid_geometry(l),
{
    reveal(general::abi_valid);
    reveal(general::parameters_valid);
    reveal(general::grid_geometry);
    assert(8 * l.params@.len() <= general::param_area_bytes(l.params@)) by {
        lemma_ptr_params_area(l.params@, s.domain.buffers@.len());
    }
    assert(vector_parameters(s, l));
    assert(kernel_abi_valid(s, p, l));
    let w_inp = choose|inp: InputState| domain_assumptions(s, &inp) && constraints_hold(s, &inp);
    assert(input_valid(s, &w_inp));
    assert(general::grid_geometry(s, l, &w_inp));
    assert(l.grid[0] matches DimExpr::Const { .. }) by {
        assert(general::dim_expr_valid(s, l.grid[0]));
    }
    assert(static_geom::grid_geometry(l));
    assert(static_geom::grid_register_budget(p, l)) by {
        assert(general::block_threads(l) == 128nat);
    }
    assert(kernel_program_valid(p, l)) by {
        let lines = kernel_lines(p);
        assert forall|i: int| 0 <= i < lines.len() implies match #[trigger] lines[i] {
            FlatPtxLine::Inst { inst } => spec_grid_inst(inst) && match inst {
                KernelInst::LoadParamU64 { param_id, .. } => param_id < l.params@.len(),
                KernelInst::LoadParamU32 { .. } => false,
                KernelInst::SmemBase {
                    region_id,
                    ..
                } => verikernel_model::encoding::spec_find_shared_decl(l, region_id) is Some,
                _ => true,
            },
            _ => true,
        } by {
            match lines[i] {
                FlatPtxLine::Inst { inst } => {
                    assert(!general::async_tma_opcode(inst));
                    assert(general::spec_general_inst(inst) && general::inst_launch_bound(l, inst));
                    match inst {
                        KernelInst::LoadParamU64 { param_id, .. } => {
                            assert(verikernel_model::encoding::spec_find_param_decl(
                                l,
                                param_id,
                            ) is Some);
                            lemma_find_param_rec_exists(l.params@, param_id, 0);
                            let idx = choose|k: int|
                                0 <= k < l.params@.len() && l.params@[k].param_id == param_id;
                            assert(l.params@[idx].param_id == idx);
                        },
                        _ => {},
                    }
                },
                _ => {},
            }
        }
    }
    assert forall|inp: InputState| input_valid(s, &inp) implies exists|
        base: ThreadContext,
        mem: Map<int, int>,
    |
        cells::binding(s, &inp, l.params@, base, mem) by {
        assert forall|i: int| 0 <= i < s.domain.buffers@.len() implies {
            let sh = #[trigger] buffer_shape(s, &inp, i);
            sh.len() == 1 && 1 <= sh[0] <= 4294967296
        } by {
            let b = s.domain.buffers@[i];
            match b.shape@[0] {
                Extent::Const { val } => {
                    assert(buffer_shape(s, &inp, i)[0] == val as int);
                },
                _ => {},
            }
        }
        lemma_buffers_binding(s, l, &inp);
        let (ctx, mem) = choose|ctx: ThreadContext, mem: Map<int, int>|
            kernel_binding(s, l, &inp, ctx, mem);
        assert(cells::binding(s, &inp, l.params@, ctx, mem));
    }
}

proof fn lemma_find_param_rec_exists(
    params: Seq<verikernel_model::launch::CoreParamDecl>,
    param_id: u32,
    idx: int,
)
    requires
        0 <= idx <= params.len(),
        verikernel_model::encoding::spec_find_param_rec(params, param_id, idx) is Some,
    ensures
        exists|k: int| idx <= k < params.len() && params[k].param_id == param_id,
    decreases params.len() - idx,
{
    if idx < params.len() && params[idx].param_id != param_id {
        lemma_find_param_rec_exists(params, param_id, idx + 1);
    }
}

proof fn lemma_ptr_params_area(params: Seq<verikernel_model::launch::CoreParamDecl>, n: nat)
    requires
        params.len() == n,
        forall|i: int| 0 <= i < n ==> (#[trigger] params[i]).kind is Ptr,
    ensures
        general::param_area_bytes(params) >= 8 * n,
    decreases n,
{
    if n > 0 {
        let prev = params.drop_last();
        lemma_ptr_params_area(prev, (n - 1) as nat);
        let base = general::param_area_bytes(prev);
        let al = verikernel_model::launch::placement::align_up(base, 8);
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod((base + 7) as int, 8);
        vstd::arithmetic::div_mod::lemma_mod_bound((base + 7) as int, 8);
        assert(al >= base);
    }
}

fn match_online_prog(
    env: PrologueEnv,
    lines: &Vec<FlatPtxLine>,
    mask: MaskKind,
    s_max: u32,
    seq_mult: u64,
    out_dtype: Storage,
    abs_tol: verimath_model::CoreDy,
    p: &KernelProgram,
) -> (out: Option<OnlineProg>)
    requires
        0 < s_max <= 65536,
        seq_mult > 0,
        p.reg_r_count <= 4096 && p.reg_rd_count <= 4096 && p.reg_f_count <= 4096 && p.reg_h_count
            <= 4096 && p.reg_p_count <= 4096,
    ensures
        out is Some ==> {
            let prog = out->Some_0;
            &&& prog.valid_for(env, lines@, mask, s_max, seq_mult, p)
            &&& verimath_model::opspec::value::real_dy(
                online_budget_dy(s_max, prog.t_max(), out_dtype),
            ) <= verimath_model::opspec::value::real_dy(abs_tol)
        },
{
    let r_len = p.reg_r_count as usize;
    let rd_len = p.reg_rd_count as usize;
    let f_len = p.reg_f_count as usize;
    let h_len = p.reg_h_count as usize;
    let p_len = p.reg_p_count as usize;
    let prog = match match_single_pass(
        env,
        lines,
        mask,
        s_max,
        seq_mult,
        r_len,
        rd_len,
        f_len,
        h_len,
        p_len,
    ) {
        Some(spr) => OnlineProg::Single(spr),
        None => match match_two_pass(env, lines, mask, r_len, rd_len, f_len, h_len, p_len) {
            Some(tpr) => OnlineProg::Two(tpr),
            None => return None,
        },
    };
    let t_max = match &prog {
        OnlineProg::Single(spr) => spr.t_max,
        OnlineProg::Two(_) => 0,
    };
    if !budget_sufficient(s_max, t_max, out_dtype, abs_tol) {
        return None;
    }
    proof {
        reveal(OnlineProg::valid_for);
    }
    Some(prog)
}

/// Top-level certified verifier for operator-agnostic Tiled Online
/// Rescaled-Monoid Reduction kernels (single-pass tiled online and two-pass).
pub fn verify_online_reduce(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    lines: &Vec<FlatPtxLine>,
) -> (ok: bool)
    ensures
        ok ==> kernel_satisfies_spec(s, p, l),
{
    let _ = lines;
    let Ok(module) = lower_ptx(l, p) else {
        return false;
    };
    let (scalar_only, no_u32_param) = check_lines_scalar_only(&module.lines);
    if !scalar_only {
        return false;
    }
    if l.block[0] != 128 || l.block[1] != 1 || l.block[2] != 1 {
        return false;
    }
    if !l.tensor_maps.is_empty() || l.dynamic_smem_bytes != 0 {
        return false;
    }
    let Some(sp) = match_online_spec(s) else {
        return false;
    };
    let Some(g_shift) = extract_pow2_shift(sp.per_group) else {
        return false;
    };
    let s_max_u64 = match sp.seq_dim {
        DimSource::Const(v) => v,
        DimSource::Sym { max, .. } => max,
    };
    if s_max_u64 == 0 || s_max_u64 > 65536 {
        return false;
    }
    let s_max = s_max_u64 as u32;
    let seq_mult = match sp.seq_dim {
        DimSource::Const(v) => v,
        DimSource::Sym { multiple_of, .. } => multiple_of,
    };
    if seq_mult == 0 {
        return false;
    }
    let Some((b_max, b_is_one, b_all_const)) = compute_batch_bounds(s, &sp) else {
        return false;
    };
    if (sp.heads as u64) > 16_777_216 {
        return false;
    }
    assert((b_max as int) * (sp.heads as int) <= u64::MAX) by (nonlinear_arith)
        requires
            0 < b_max <= 16_777_216,
            0 <= sp.heads <= 16_777_216,
    ;
    let bh_max = b_max * (sp.heads as u64);
    if bh_max > 16_777_216 {
        return false;
    }
    assert((bh_max as int) * (s_max_u64 as int) <= u64::MAX) by (nonlinear_arith)
        requires
            0 <= bh_max <= 16_777_216,
            0 < s_max_u64 <= 65536,
    ;
    let rows_max = bh_max * s_max_u64;
    if rows_max > 16_777_216 {
        return false;
    }
    let Some(layout) = match_grid_layout(s, &sp, l, b_max, b_is_one, b_all_const) else {
        return false;
    };
    if !check_abi_valid(s, p, l, &module.lines) || !check_program_valid(p, l, &module)
        || !check_grid_geometry(s, l) {
        return false;
    }
    let (seq_param, seq_const) = match sp.seq_dim {
        DimSource::Const(v) => (None, Some(v as u32)),
        DimSource::Sym { dim_id, .. } => {
            if s.domain.dims.is_empty() {
                return false;
            }
            let Some(pid) = find_scalar_dim_param(l, dim_id) else {
                return false;
            };
            (Some(pid), None)
        },
    };
    let env = PrologueEnv {
        layout,
        q_param: sp.q_buf,
        k_param: sp.k_buf,
        v_param: sp.v_buf,
        out_param: sp.out_buf,
        seq_param,
        seq_const,
        heads: sp.heads,
        kv_heads: sp.kv_heads,
        per_group: sp.per_group,
        g_shift,
        batch_is_one: b_is_one,
        out_dtype: sp.out_dtype,
    };
    let Some(prog) = match_online_prog(
        env,
        &module.lines,
        sp.mask,
        s_max,
        seq_mult,
        sp.out_dtype,
        sp.abs_tol,
        p,
    ) else {
        return false;
    };

    let is_static = s.domain.dims.is_empty() && s.domain.scalars.is_empty();
    if !is_static {
        if !check_binding_realizable(s, l) {
            return false;
        }
        proof {
            reveal(OnlineReduceSpec::valid);
            lemma_finish_general(s, &sp, p, l, &prog, env, b_max, bh_max, rows_max, s_max);
        }
        true
    } else {
        if !matches!(sp.layout, SpecLayout::Flat1D) || !no_u32_param || l.params.len()
            != s.domain.buffers.len() || !matches!(l.grid[1], DimExpr::Const { val: 1 })
            || !matches!(l.grid[2], DimExpr::Const { val: 1 }) || !check_static_1d_buffers(s) {
            return false;
        }
        proof {
            reveal(OnlineReduceSpec::valid);
            lemma_general_implies_static_prelude(s, p, l);
            lemma_finish_static(s, &sp, p, l, &prog, env, b_max, bh_max, rows_max, s_max);
        }
        true
    }
}

} // verus!
