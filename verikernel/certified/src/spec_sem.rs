//! Exact operator denotations and structural checks for the certified kernel IR.
use super::types::*;
use crate::ir_aux::{WgmmaInputKind, WgmmaKind};
use crate::numerics::*;
#[cfg(verus_only)]
use verikernel_ptx_semantics::machine::{
    spec_body_regs_and_arch_ok, spec_f32_op_regs_ok, spec_f_slice_ok, spec_inst_regs_and_arch_ok,
    spec_launch_hw_bounds_ok, spec_mbar_regs_ok, spec_output_domain_valid, spec_parity_regs_ok,
    spec_r_slice_ok, spec_u32_op_regs_ok,
};
#[cfg(verus_only)]
pub use verikernel_spec_model::{
    spec_contract_term, spec_dim_bound_valid, spec_dim_env_valid, spec_eval_dim_expr,
    spec_ideal_causal_attn_ratio, spec_ideal_contract_sum, spec_ideal_weighted_sum,
    spec_output_buf_id as spec_output_id, spec_tolerance_satisfied, spec_weight_sum,
};
#[cfg(verus_only)]
use vstd::arithmetic::div_mod::lemma_div_non_zero;
use vstd::prelude::*;

verus! {

/// Reduction on the half-open interval `[start, start + count)`.
pub open spec fn spec_contract_range(
    lhs: spec_fn(int, int) -> SpecRat,
    rhs: spec_fn(int, int) -> SpecRat,
    transpose_rhs: bool,
    m: int,
    n: int,
    start: nat,
    count: nat,
) -> SpecRat
    decreases count,
{
    if count == 0 {
        rat_zero()
    } else {
        rat_add(
            spec_contract_range(lhs, rhs, transpose_rhs, m, n, start, (count - 1) as nat),
            spec_contract_term(lhs, rhs, transpose_rhs, m, n, start + count - 1),
        )
    }
}

pub proof fn lemma_ideal_contract_sum_wf(
    lhs: spec_fn(int, int) -> SpecRat,
    rhs: spec_fn(int, int) -> SpecRat,
    t: bool,
    m: int,
    n: int,
    count: nat,
)
    requires
        forall|k: int|
            0 <= k < count ==> rat_wf(#[trigger] spec_contract_term(lhs, rhs, t, m, n, k)),
    ensures
        rat_wf(spec_ideal_contract_sum(lhs, rhs, t, m, n, count)),
    decreases count,
{
    broadcast use group_rat_wf;

    if count > 0 {
        lemma_ideal_contract_sum_wf(lhs, rhs, t, m, n, (count - 1) as nat);
    }
}

/// Joining consecutive tiles preserves the exact contraction, including empty tiles.
pub proof fn lemma_ideal_contract_sum_split(
    lhs: spec_fn(int, int) -> SpecRat,
    rhs: spec_fn(int, int) -> SpecRat,
    t: bool,
    m: int,
    n: int,
    split: nat,
    tail: nat,
)
    requires
        forall|k: int|
            0 <= k < split + tail ==> rat_wf(#[trigger] spec_contract_term(lhs, rhs, t, m, n, k)),
    ensures
        rat_wf(spec_contract_range(lhs, rhs, t, m, n, split, tail)),
        rat_eq(
            spec_ideal_contract_sum(lhs, rhs, t, m, n, split + tail),
            rat_add(
                spec_ideal_contract_sum(lhs, rhs, t, m, n, split),
                spec_contract_range(lhs, rhs, t, m, n, split, tail),
            ),
        ),
    decreases tail,
{
    broadcast use group_rat_wf;

    let a = spec_ideal_contract_sum(lhs, rhs, t, m, n, split);
    lemma_ideal_contract_sum_wf(lhs, rhs, t, m, n, split);
    if tail == 0 {
        lemma_rat_add_zero(a);
        lemma_rat_eq_sym(rat_add(a, rat_zero()), a);
    } else {
        let prev = (tail - 1) as nat;
        let b = spec_contract_range(lhs, rhs, t, m, n, split, prev);
        let c = spec_contract_term(lhs, rhs, t, m, n, split + tail - 1);
        let ab = spec_ideal_contract_sum(lhs, rhs, t, m, n, split + prev);
        lemma_ideal_contract_sum_split(lhs, rhs, t, m, n, split, prev);
        lemma_ideal_contract_sum_wf(lhs, rhs, t, m, n, split + prev);
        lemma_rat_add_congr(ab, rat_add(a, b), c, c);
        lemma_rat_add_assoc(a, b, c);
        lemma_rat_eq_trans(rat_add(ab, c), rat_add(rat_add(a, b), c), rat_add(a, rat_add(b, c)));
    }
}

proof fn lemma_weight_sum_nonnegative(w: spec_fn(int) -> SpecRat, count: nat)
    requires
        forall|j: int| 0 <= j < count ==> rat_wf(#[trigger] w(j)) && rat_le(rat_zero(), w(j)),
    ensures
        rat_wf(spec_weight_sum(w, count)),
        rat_le(rat_zero(), spec_weight_sum(w, count)),
    decreases count,
{
    broadcast use group_rat_wf;

    if count > 0 {
        let prev = (count - 1) as nat;
        lemma_weight_sum_nonnegative(w, prev);
        lemma_rat_add_le_compat(rat_zero(), spec_weight_sum(w, prev), rat_zero(), w(count - 1));
        lemma_rat_add_zero(rat_zero());
        lemma_rat_le_trans(rat_zero(), rat_add(rat_zero(), rat_zero()), spec_weight_sum(w, count));
    }
}

pub proof fn lemma_causal_attn_denominator_nonzero(w: spec_fn(int) -> SpecRat, query_row: nat)
    requires
        forall|j: int| 0 <= j <= query_row ==> rat_wf(#[trigger] w(j)) && rat_le(rat_zero(), w(j)),
        rat_lt(rat_zero(), w(query_row as int)),
    ensures
        rat_wf(spec_weight_sum(w, query_row + 1)),
        rat_lt(rat_zero(), spec_weight_sum(w, query_row + 1)),
        !rat_eq(spec_weight_sum(w, query_row + 1), rat_zero()),
{
    broadcast use group_rat_wf;

    let x = w(query_row as int);
    let sum = spec_weight_sum(w, query_row + 1);
    lemma_weight_sum_nonnegative(w, query_row);
    lemma_rat_add_le_compat(rat_zero(), spec_weight_sum(w, query_row), x, x);
    lemma_rat_add_zero(x);
    lemma_rat_le_trans(x, rat_add(rat_zero(), x), sum);
    lemma_rat_order_props(rat_zero(), x);
    lemma_rat_order_props(rat_zero(), sum);
    lemma_rat_order_props(sum, rat_zero());
    if rat_le(sum, rat_zero()) {
        lemma_rat_le_trans(x, sum, rat_zero());
    }
}

pub open spec fn spec_name_byte(c: u8, first: bool) -> bool {
    (65 <= c <= 90) || (97 <= c <= 122) || c == 95 || (!first && 48 <= c <= 57)
}

pub open spec fn spec_entry_name_valid(name: Seq<u8>) -> bool {
    &&& name.len() > 0 && !(name.len() == 1 && name[0] == b'_')
    &&& forall|i: int| 0 <= i < name.len() ==> spec_name_byte(name[i], i == 0)
}

fn valid_name(name: &Vec<u8>) -> (ok: bool)
    ensures
        ok ==> spec_entry_name_valid(name@),
{
    let mut i = 0;
    while i < name.len()
        invariant
            i <= name@.len(),
            forall|j: int| 0 <= j < i ==> spec_name_byte(name@[j], j == 0),
        decreases name@.len() - i,
    {
        let c = name[i];
        if !((65..=90).contains(&c) || (97..=122).contains(&c) || c == b'_' || (i != 0 && (
        48..=57).contains(&c))) {
            return false;
        }
        i += 1;
    }
    i > 0 && !(name.len() == 1 && name[0] == b'_')
}

pub open spec fn spec_profile_valid(a: HwNumericProfile) -> bool {
    &&& rat_le(rat_zero(), dy_to_rat(a.mma_bf16_step_rel))
    &&& rat_le(rat_zero(), dy_to_rat(a.mma_bf16_step_abs))
    &&& rat_le(rat_zero(), dy_to_rat(a.f32_add_rel))
    &&& rat_le(rat_zero(), dy_to_rat(a.f32_mul_rel))
    &&& rat_le(rat_zero(), dy_to_rat(a.f32_fma_rel))
    &&& rat_le(rat_zero(), dy_to_rat(a.f32_subnormal_abs))
    &&& rat_le(rat_zero(), dy_to_rat(a.ex2_approx_rel))
    &&& rat_le(rat_zero(), dy_to_rat(a.ex2_approx_abs))
    &&& rat_le(rat_zero(), dy_to_rat(a.rcp_approx_rel))
    &&& rat_le(rat_zero(), dy_to_rat(a.rcp_approx_abs))
    &&& rat_le(rat_zero(), dy_to_rat(a.bf16_cast_rel))
    &&& rat_le(rat_zero(), dy_to_rat(a.bf16_cast_abs))
    &&& rat_lt(rat_zero(), dy_to_rat(a.f32_max_finite))
    &&& rat_lt(rat_zero(), dy_to_rat(a.log2_e_lo))
    &&& rat_le(dy_to_rat(a.log2_e_lo), dy_to_rat(a.log2_e_hi))
}

fn valid_profile(a: &HwNumericProfile, arch: TargetArch) -> (ok: bool)
    ensures
        ok ==> spec_profile_valid(*a) && arch == a.target_arch,
{
    let z = core_dy_zero();
    matches!((arch, a.target_arch), (TargetArch::Sm90, TargetArch::Sm90) | (TargetArch::Sm90a, TargetArch::Sm90a)
        | (TargetArch::Sm120, TargetArch::Sm120) | (TargetArch::Sm120a, TargetArch::Sm120a))
        && dy_le(z, a.mma_bf16_step_rel) && dy_le(z, a.mma_bf16_step_abs) && dy_le(z, a.f32_add_rel)
        && dy_le(z, a.f32_mul_rel) && dy_le(z, a.f32_fma_rel) && dy_le(z, a.f32_subnormal_abs)
        && dy_le(z, a.ex2_approx_rel) && dy_le(z, a.ex2_approx_abs) && dy_le(z, a.rcp_approx_rel)
        && dy_le(z, a.rcp_approx_abs) && dy_le(z, a.bf16_cast_rel) && dy_le(z, a.bf16_cast_abs)
        && dy_lt(z, a.f32_max_finite) && dy_lt(z, a.log2_e_lo) && dy_le(a.log2_e_lo, a.log2_e_hi)
}

/// All declarations resolve to the first matching ID, even on unvalidated input.
pub open spec fn spec_lookup<T>(entries: Seq<T>, ids: Seq<u32>, id: u32) -> Option<T> {
    match ids.index_of_first(id) {
        Some(i) => Some(entries[i]),
        None => None,
    }
}

proof fn lemma_lookup<T>(entries: Seq<T>, ids: Seq<u32>, id: u32, i: int)
    requires
        entries.len() == ids.len(),
        0 <= i <= ids.len(),
        forall|j: int| 0 <= j < i ==> ids[j] != id,
        i < ids.len() ==> ids[i] == id,
    ensures
        spec_lookup(entries, ids, id) == if i < entries.len() {
            Some(entries[i])
        } else {
            None
        },
{
    ids.index_of_first_ensures(id);
    if let Some(k) = ids.index_of_first(id) {
        assert(k == i);
    }
}

pub open spec fn spec_find_dim_bound(s: &CoreOpSpec, dim_id: u32) -> Option<CoreDimBound> {
    spec_lookup(s.dims@, s.dims@.map_values(|x: CoreDimBound| x.dim_id), dim_id)
}

pub fn find_dim_bound(s: &CoreOpSpec, dim_id: u32) -> (res: Option<CoreDimBound>)
    ensures
        spec_find_dim_bound(s, dim_id) == res,
{
    let ghost ids = s.dims@.map_values(|x: CoreDimBound| x.dim_id);
    let mut i = 0;
    while i < s.dims.len()
        invariant
            ids == s.dims@.map_values(|x: CoreDimBound| x.dim_id),
            i <= s.dims@.len(),
            forall|j: int| 0 <= j < i ==> ids[j] != dim_id,
        decreases s.dims@.len() - i,
    {
        if s.dims[i].dim_id == dim_id {
            proof {
                lemma_lookup(s.dims@, ids, dim_id, i as int);
            }
            return Some(s.dims[i]);
        }
        i += 1;
    }
    proof {
        lemma_lookup(s.dims@, ids, dim_id, i as int);
    }
    None
}

pub open spec fn spec_find_buffer_spec(s: &CoreOpSpec, buf_id: u32) -> Option<CoreBufferSpec> {
    spec_lookup(s.buffers@, s.buffers@.map_values(|x: CoreBufferSpec| x.buf_id), buf_id)
}

pub fn find_buffer_spec(s: &CoreOpSpec, buf_id: u32) -> (res: Option<&CoreBufferSpec>)
    ensures
        spec_find_buffer_spec(s, buf_id) == match res {
            Some(v) => Some(*v),
            None => None,
        },
{
    let ghost ids = s.buffers@.map_values(|x: CoreBufferSpec| x.buf_id);
    let mut i = 0;
    while i < s.buffers.len()
        invariant
            ids == s.buffers@.map_values(|x: CoreBufferSpec| x.buf_id),
            i <= s.buffers@.len(),
            forall|j: int| 0 <= j < i ==> ids[j] != buf_id,
        decreases s.buffers@.len() - i,
    {
        if s.buffers[i].buf_id == buf_id {
            proof {
                lemma_lookup(s.buffers@, ids, buf_id, i as int);
            }
            return Some(&s.buffers[i]);
        }
        i += 1;
    }
    proof {
        lemma_lookup(s.buffers@, ids, buf_id, i as int);
    }
    None
}

pub open spec fn spec_find_tensor_map(s: &CoreLaunch, map_id: u32) -> Option<CoreTensorMapDecl> {
    spec_lookup(s.tensor_maps@, s.tensor_maps@.map_values(|x: CoreTensorMapDecl| x.map_id), map_id)
}

pub fn find_tensor_map(s: &CoreLaunch, map_id: u32) -> (res: Option<&CoreTensorMapDecl>)
    ensures
        spec_find_tensor_map(s, map_id) == match res {
            Some(v) => Some(*v),
            None => None,
        },
{
    let ghost ids = s.tensor_maps@.map_values(|x: CoreTensorMapDecl| x.map_id);
    let mut i = 0;
    while i < s.tensor_maps.len()
        invariant
            ids == s.tensor_maps@.map_values(|x: CoreTensorMapDecl| x.map_id),
            i <= s.tensor_maps@.len(),
            forall|j: int| 0 <= j < i ==> ids[j] != map_id,
        decreases s.tensor_maps@.len() - i,
    {
        if s.tensor_maps[i].map_id == map_id {
            proof {
                lemma_lookup(s.tensor_maps@, ids, map_id, i as int);
            }
            return Some(&s.tensor_maps[i]);
        }
        i += 1;
    }
    proof {
        lemma_lookup(s.tensor_maps@, ids, map_id, i as int);
    }
    None
}

pub open spec fn spec_find_shared_decl(s: &CoreLaunch, region_id: u32) -> Option<CoreSharedDecl> {
    spec_lookup(
        s.shared_regions@,
        s.shared_regions@.map_values(|x: CoreSharedDecl| x.region_id),
        region_id,
    )
}

pub fn find_shared_decl(s: &CoreLaunch, region_id: u32) -> (res: Option<&CoreSharedDecl>)
    ensures
        spec_find_shared_decl(s, region_id) == match res {
            Some(v) => Some(*v),
            None => None,
        },
{
    let ghost ids = s.shared_regions@.map_values(|x: CoreSharedDecl| x.region_id);
    let mut i = 0;
    while i < s.shared_regions.len()
        invariant
            ids == s.shared_regions@.map_values(|x: CoreSharedDecl| x.region_id),
            i <= s.shared_regions@.len(),
            forall|j: int| 0 <= j < i ==> ids[j] != region_id,
        decreases s.shared_regions@.len() - i,
    {
        if s.shared_regions[i].region_id == region_id {
            proof {
                lemma_lookup(s.shared_regions@, ids, region_id, i as int);
            }
            return Some(&s.shared_regions[i]);
        }
        i += 1;
    }
    proof {
        lemma_lookup(s.shared_regions@, ids, region_id, i as int);
    }
    None
}

pub open spec fn spec_find_param_decl(s: &CoreLaunch, param_id: u32) -> Option<CoreParamDecl> {
    spec_lookup(s.params@, s.params@.map_values(|x: CoreParamDecl| x.param_id), param_id)
}

pub fn find_param_decl(s: &CoreLaunch, param_id: u32) -> (res: Option<&CoreParamDecl>)
    ensures
        spec_find_param_decl(s, param_id) == match res {
            Some(v) => Some(*v),
            None => None,
        },
{
    let ghost ids = s.params@.map_values(|x: CoreParamDecl| x.param_id);
    let mut i = 0;
    while i < s.params.len()
        invariant
            ids == s.params@.map_values(|x: CoreParamDecl| x.param_id),
            i <= s.params@.len(),
            forall|j: int| 0 <= j < i ==> ids[j] != param_id,
        decreases s.params@.len() - i,
    {
        if s.params[i].param_id == param_id {
            proof {
                lemma_lookup(s.params@, ids, param_id, i as int);
            }
            return Some(&s.params[i]);
        }
        i += 1;
    }
    proof {
        lemma_lookup(s.params@, ids, param_id, i as int);
    }
    None
}

pub open spec fn spec_valid_dim_expr(s: &CoreOpSpec, e: DimExpr) -> bool {
    match e {
        DimExpr::Const { val } => val > 0,
        DimExpr::Dim { dim_id } => spec_find_dim_bound(s, dim_id) is Some,
        DimExpr::CdivConst { dim_id, divisor } => divisor > 0 && spec_find_dim_bound(
            s,
            dim_id,
        ) is Some,
        DimExpr::DivConst { dim_id, divisor } => match spec_find_dim_bound(s, dim_id) {
            Some(b) => 0 < divisor <= b.min,
            None => false,
        },
    }
}

proof fn lemma_dim_positive(s: &CoreOpSpec, e: DimExpr, env: spec_fn(u32) -> int)
    requires
        spec_bounds_valid(s, s.dims@.len() as int),
        spec_valid_dim_expr(s, e),
        spec_dim_env_valid(*s, env),
    ensures
        spec_eval_dim_expr(e, env) > 0,
{
    let id = match e {
        DimExpr::Const { .. } => return,
        DimExpr::Dim { dim_id }
        | DimExpr::DivConst { dim_id, .. }
        | DimExpr::CdivConst { dim_id, .. } => dim_id,
    };
    let ids = s.dims@.map_values(|x: CoreDimBound| x.dim_id);
    ids.index_of_first_ensures(id);
    let i = ids.index_of_first(id)->Some_0;
    assert(s.dims@[i].dim_id == id);
    assert(0 < s.dims@[i].min <= env(id));
    match e {
        DimExpr::DivConst { divisor, .. } => lemma_div_non_zero(env(id), divisor as int),
        DimExpr::CdivConst { divisor, .. } => lemma_div_non_zero(
            env(id) + divisor - 1,
            divisor as int,
        ),
        _ => {},
    }
}

pub proof fn lemma_output_domain(s: CoreOpSpec, l: CoreLaunch, hw: HwNumericProfile)
    requires
        spec_launch_and_op_valid(s, l, hw),
    ensures
        spec_output_domain_valid(s, l),
{
    assert forall|env: spec_fn(u32) -> int| #[trigger] spec_dim_env_valid(s, env) implies {
        &&& spec_eval_dim_expr(l.grid[0], env) > 0
        &&& spec_eval_dim_expr(l.grid[1], env) > 0
        &&& spec_eval_dim_expr(l.grid[2], env) > 0
        &&& forall|bi: int|
            0 <= bi < s.buffers@.len() ==> {
                let b = #[trigger] s.buffers@[bi];
                b.writable && b.buf_id == spec_output_id(s.op) ==> forall|a: int|
                    0 <= a < b.dims@.len() ==> spec_eval_dim_expr(#[trigger] b.dims@[a], env) > 0
            }
    } by {
        lemma_dim_positive(&s, l.grid[0], env);
        lemma_dim_positive(&s, l.grid[1], env);
        lemma_dim_positive(&s, l.grid[2], env);
        assert forall|bi: int| 0 <= bi < s.buffers@.len() implies {
            let b = #[trigger] s.buffers@[bi];
            forall|a: int|
                0 <= a < b.dims@.len() ==> spec_eval_dim_expr(#[trigger] b.dims@[a], env) > 0
        } by {
            let b = s.buffers@[bi];
            assert(spec_buffer_valid(&s, &b));
            assert forall|a: int| 0 <= a < b.dims@.len() implies spec_eval_dim_expr(
                #[trigger] b.dims@[a],
                env,
            ) > 0 by {
                lemma_dim_positive(&s, b.dims@[a], env);
            }
        }
    }
}

fn valid_dim_expr(s: &CoreOpSpec, e: DimExpr) -> (ok: bool)
    ensures
        ok ==> spec_valid_dim_expr(s, e),
{
    match e {
        DimExpr::Const { val } => val > 0,
        DimExpr::Dim { dim_id } => find_dim_bound(s, dim_id).is_some(),
        DimExpr::CdivConst { dim_id, divisor } => divisor > 0 && find_dim_bound(
            s,
            dim_id,
        ).is_some(),
        DimExpr::DivConst { dim_id, divisor } => match find_dim_bound(s, dim_id) {
            Some(b) => divisor > 0 && divisor <= b.min,
            None => false,
        },
    }
}

pub open spec fn spec_block_valid(block: [u32; 3]) -> bool {
    let size = block[0] * block[1] * block[2];
    block[0] > 0 && block[1] > 0 && block[2] > 0 && 32 <= size <= 1024 && size % 32 == 0
}

fn valid_block(block: [u32; 3], max_threads: u32) -> (ok: bool)
    ensures
        ok ==> spec_block_valid(block) && block[0] * block[1] * block[2] <= max_threads,
{
    if block[0] == 0 || block[1] == 0 || block[2] == 0 {
        return false;
    }
    let xy = match block[0].checked_mul(block[1]) {
        Some(x) => x,
        None => return false,
    };
    match xy.checked_mul(block[2]) {
        Some(size) => (32..=1024).contains(&size) && size <= max_threads && size % 32 == 0,
        None => false,
    }
}

fn output_id(op: CoreOpKind) -> (id: u32)
    ensures
        id == spec_output_id(op),
{
    match op {
        CoreOpKind::Contract { out_buf, .. }
        | CoreOpKind::CausalGqaAttention { out_buf, .. }
        | CoreOpKind::ElementwiseScaleAdd { out_buf, .. } => out_buf,
    }
}

pub open spec fn spec_buffer_valid(s: &CoreOpSpec, b: &CoreBufferSpec) -> bool {
    &&& b.writable == (b.buf_id == spec_output_id(s.op))
    &&& b.dims@.len() > 0
    &&& forall|i: int| 0 <= i < b.dims@.len() ==> spec_valid_dim_expr(s, #[trigger] b.dims@[i])
    &&& match b.value_range {
        Some(r) => rat_le(dy_to_rat(r.lo), dy_to_rat(r.hi)),
        None => true,
    }
    &&& match b.tolerance {
        Some(t) => rat_le(rat_zero(), dy_to_rat(t.abs_tol)) && rat_le(
            rat_zero(),
            dy_to_rat(t.rel_tol),
        ),
        None => true,
    }
}

fn valid_buffer(s: &CoreOpSpec, b: &CoreBufferSpec) -> (ok: bool)
    ensures
        ok ==> spec_buffer_valid(s, b),
{
    let mut i = 0;
    while i < b.dims.len()
        invariant
            i <= b.dims@.len(),
            forall|j: int| 0 <= j < i ==> spec_valid_dim_expr(s, #[trigger] b.dims@[j]),
        decreases b.dims@.len() - i,
    {
        if !valid_dim_expr(s, b.dims[i]) {
            return false;
        }
        i += 1;
    }
    if let Some(r) = b.value_range {
        if !dy_le(r.lo, r.hi) {
            return false;
        }
    }
    if let Some(t) = b.tolerance {
        if !dy_le(core_dy_zero(), t.abs_tol) || !dy_le(core_dy_zero(), t.rel_tol) {
            return false;
        }
    }
    i > 0 && b.writable == (b.buf_id == output_id(s.op))
}

pub open spec fn spec_map_valid(s: &CoreOpSpec, m: &CoreTensorMapDecl) -> bool {
    let rank = m.box_dims@.len();
    &&& 1 <= rank <= 5 && rank == m.elem_strides@.len()
    &&& !(m.swizzle is Pad16B)
    &&& match spec_find_buffer_spec(s, m.buf_id) {
        Some(b) => rank == b.dims@.len(),
        None => false,
    }
    &&& forall|j: int| 0 <= j < rank ==> m.box_dims@[j] > 0 && m.elem_strides@[j] > 0
}

fn valid_map(s: &CoreOpSpec, m: &CoreTensorMapDecl) -> (ok: bool)
    ensures
        ok ==> spec_map_valid(s, m),
{
    let mut i = 0;
    while i < m.box_dims.len()
        invariant
            i <= m.box_dims@.len(),
            i <= m.elem_strides@.len(),
            forall|j: int| 0 <= j < i ==> m.box_dims@[j] > 0 && m.elem_strides@[j] > 0,
        decreases m.box_dims@.len() - i,
    {
        if i >= m.elem_strides.len() || m.box_dims[i] == 0 || m.elem_strides[i] == 0 {
            return false;
        }
        i += 1;
    }
    if i == 0 || i > 5 || i != m.elem_strides.len() || matches!(m.swizzle, SwizzleKind::Pad16B) {
        return false;
    }
    match find_buffer_spec(s, m.buf_id) {
        Some(b) => i == b.dims.len(),
        None => false,
    }
}

fn valid_bound(b: CoreDimBound) -> (ok: bool)
    ensures
        ok ==> spec_dim_bound_valid(b),
{
    b.multiple_of > 0 && b.min > 0 && b.min <= b.max && b.min % b.multiple_of == 0 && b.max
        % b.multiple_of == 0
}

pub open spec fn spec_input_valid(s: &CoreOpSpec, id: u32, rank: int) -> bool {
    match (spec_find_buffer_spec(s, id), spec_find_buffer_spec(s, spec_output_id(s.op))) {
        (Some(b), Some(out)) => !b.writable && b.dims@.len() == rank && ((s.require_finite
            || out.tolerance is Some || b.tolerance is Some) ==> b.value_range is Some),
        _ => false,
    }
}

fn valid_input(s: &CoreOpSpec, id: u32, rank: usize) -> (ok: bool)
    ensures
        ok ==> spec_input_valid(s, id, rank as int),
{
    match (find_buffer_spec(s, id), find_buffer_spec(s, output_id(s.op))) {
        (Some(b), Some(out)) => !b.writable && b.dims.len() == rank && (b.value_range.is_some() || (
        !s.require_finite && out.tolerance.is_none() && b.tolerance.is_none())),
        _ => false,
    }
}

pub open spec fn spec_output_valid(
    s: &CoreOpSpec,
    id: u32,
    rank: int,
    cast: Option<DType>,
) -> bool {
    match spec_find_buffer_spec(s, id) {
        Some(b) => b.writable && b.dims@.len() == rank && (cast is None || cast == Some(b.dtype)),
        None => false,
    }
}

fn valid_output(s: &CoreOpSpec, id: u32, rank: usize, cast: Option<DType>) -> (ok: bool)
    ensures
        ok ==> spec_output_valid(s, id, rank as int, cast),
{
    let b = match find_buffer_spec(s, id) {
        Some(b) => b,
        None => return false,
    };
    if !b.writable || b.dims.len() != rank {
        return false;
    }
    match cast {
        None => true,
        Some(
            dtype,
        ) => matches!((dtype, b.dtype),
            (DType::F16, DType::F16) | (DType::BF16, DType::BF16) | (DType::F32, DType::F32)),
    }
}

pub open spec fn spec_op_valid(s: &CoreOpSpec) -> bool {
    &&& matches!(s.min_acc_dtype, DType::F16 | DType::F32)
    &&& match s.op {
        CoreOpKind::Contract { lhs_buf, rhs_buf, out_buf, m_dim, n_dim, k_dim, out_cast, .. } => {
            &&& spec_find_dim_bound(s, m_dim) is Some && spec_find_dim_bound(s, n_dim) is Some
                && spec_find_dim_bound(s, k_dim) is Some
            &&& spec_input_valid(s, lhs_buf, 2) && spec_input_valid(s, rhs_buf, 2)
            &&& spec_output_valid(s, out_buf, 2, out_cast)
        },
        CoreOpKind::CausalGqaAttention {
            q_buf,
            k_buf,
            v_buf,
            out_buf,
            batch_dim,
            h_q_dim,
            gqa_group,
            seq_dim,
            head_dim,
            out_cast,
            ..
        } => {
            &&& spec_find_dim_bound(s, batch_dim) is Some && spec_find_dim_bound(s, seq_dim) is Some
                && spec_find_dim_bound(s, head_dim) is Some
            &&& match spec_find_dim_bound(s, h_q_dim) {
                Some(h) => gqa_group > 0 && h.multiple_of % (gqa_group as u64) == 0,
                None => false,
            }
            &&& spec_input_valid(s, q_buf, 4) && spec_input_valid(s, k_buf, 4) && spec_input_valid(
                s,
                v_buf,
                4,
            )
            &&& spec_output_valid(s, out_buf, 4, out_cast)
        },
        CoreOpKind::ElementwiseScaleAdd { in_a_buf, in_b_buf, out_buf, len_dim, out_cast, .. } => {
            &&& spec_find_dim_bound(s, len_dim) is Some
            &&& spec_input_valid(s, in_a_buf, 1)
            &&& match in_b_buf {
                Some(id) => spec_input_valid(s, id, 1),
                None => true,
            }
            &&& spec_output_valid(s, out_buf, 1, out_cast)
        },
    }
}

fn valid_op(s: &CoreOpSpec) -> (ok: bool)
    ensures
        ok ==> spec_op_valid(s),
{
    if !matches!(s.min_acc_dtype, DType::F16 | DType::F32) {
        return false;
    }
    match s.op {
        CoreOpKind::Contract { lhs_buf, rhs_buf, out_buf, m_dim, n_dim, k_dim, out_cast, .. } => {
            find_dim_bound(s, m_dim).is_some() && find_dim_bound(s, n_dim).is_some()
                && find_dim_bound(s, k_dim).is_some() && valid_input(s, lhs_buf, 2) && valid_input(
                s,
                rhs_buf,
                2,
            ) && valid_output(s, out_buf, 2, out_cast)
        },
        CoreOpKind::CausalGqaAttention {
            q_buf,
            k_buf,
            v_buf,
            out_buf,
            batch_dim,
            h_q_dim,
            gqa_group,
            seq_dim,
            head_dim,
            out_cast,
            ..
        } => {
            let h = match find_dim_bound(s, h_q_dim) {
                Some(h) => h,
                None => return false,
            };
            gqa_group > 0 && h.multiple_of % (gqa_group as u64) == 0 && find_dim_bound(
                s,
                batch_dim,
            ).is_some() && find_dim_bound(s, seq_dim).is_some() && find_dim_bound(
                s,
                head_dim,
            ).is_some() && valid_input(s, q_buf, 4) && valid_input(s, k_buf, 4) && valid_input(
                s,
                v_buf,
                4,
            ) && valid_output(s, out_buf, 4, out_cast)
        },
        CoreOpKind::ElementwiseScaleAdd { in_a_buf, in_b_buf, out_buf, len_dim, out_cast, .. } => {
            if let Some(id) = in_b_buf {
                if !valid_input(s, id, 1) {
                    return false;
                }
            }
            find_dim_bound(s, len_dim).is_some() && valid_input(s, in_a_buf, 1) && valid_output(
                s,
                out_buf,
                1,
                out_cast,
            )
        },
    }
}

pub open spec fn spec_bounds_valid(s: &CoreOpSpec, count: int) -> bool {
    forall|i: int|
        #![trigger s.dims@[i]]
        0 <= i < count ==> spec_dim_bound_valid(s.dims@[i]) && forall|j: int|
            0 <= j < i ==> #[trigger] s.dims@[j].dim_id != s.dims@[i].dim_id
}

fn valid_bounds(s: &CoreOpSpec) -> (ok: bool)
    ensures
        ok ==> spec_bounds_valid(s, s.dims@.len() as int),
{
    let mut i = 0;
    while i < s.dims.len()
        invariant
            i <= s.dims@.len(),
            spec_bounds_valid(s, i as int),
        decreases s.dims@.len() - i,
    {
        if !valid_bound(s.dims[i]) {
            return false;
        }
        let mut j = 0;
        while j < i
            invariant
                j <= i < s.dims@.len(),
                forall|k: int|
                    0 <= k < j ==> #[trigger] s.dims@[k].dim_id != s.dims@[i as int].dim_id,
            decreases i - j,
        {
            if s.dims[i].dim_id == s.dims[j].dim_id {
                return false;
            }
            j += 1;
        }
        i += 1;
    }
    true
}

pub open spec fn spec_buffers_valid(s: &CoreOpSpec, count: int) -> bool {
    forall|i: int|
        #![trigger s.buffers@[i]]
        0 <= i < count ==> spec_buffer_valid(s, &s.buffers@[i]) && forall|j: int|
            0 <= j < i ==> #[trigger] s.buffers@[j].buf_id != s.buffers@[i].buf_id
}

fn valid_buffers(s: &CoreOpSpec) -> (ok: bool)
    ensures
        ok ==> spec_buffers_valid(s, s.buffers@.len() as int),
{
    let mut i = 0;
    while i < s.buffers.len()
        invariant
            i <= s.buffers@.len(),
            spec_buffers_valid(s, i as int),
        decreases s.buffers@.len() - i,
    {
        if !valid_buffer(s, &s.buffers[i]) {
            return false;
        }
        let mut j = 0;
        while j < i
            invariant
                j <= i < s.buffers@.len(),
                forall|k: int|
                    0 <= k < j ==> #[trigger] s.buffers@[k].buf_id != s.buffers@[i as int].buf_id,
            decreases i - j,
        {
            if s.buffers[i].buf_id == s.buffers[j].buf_id {
                return false;
            }
            j += 1;
        }
        i += 1;
    }
    true
}

pub open spec fn spec_maps_valid(s: &CoreOpSpec, l: &CoreLaunch, count: int) -> bool {
    forall|i: int|
        #![trigger l.tensor_maps@[i]]
        0 <= i < count ==> spec_map_valid(s, &l.tensor_maps@[i]) && forall|j: int|
            0 <= j < i ==> #[trigger] l.tensor_maps@[j].map_id != l.tensor_maps@[i].map_id
}

fn valid_maps(s: &CoreOpSpec, l: &CoreLaunch) -> (ok: bool)
    ensures
        ok ==> spec_maps_valid(s, l, l.tensor_maps@.len() as int),
{
    let mut i = 0;
    while i < l.tensor_maps.len()
        invariant
            i <= l.tensor_maps@.len(),
            spec_maps_valid(s, l, i as int),
        decreases l.tensor_maps@.len() - i,
    {
        if !valid_map(s, &l.tensor_maps[i]) {
            return false;
        }
        let mut j = 0;
        while j < i
            invariant
                j <= i < l.tensor_maps@.len(),
                forall|k: int|
                    0 <= k < j ==> #[trigger] l.tensor_maps@[k].map_id
                        != l.tensor_maps@[i as int].map_id,
            decreases i - j,
        {
            if l.tensor_maps[i].map_id == l.tensor_maps[j].map_id {
                return false;
            }
            j += 1;
        }
        i += 1;
    }
    true
}

fn contract_error(site: u32, code: RejectCode) -> CheckRejection {
    reject(RejectVerdict::Fail, CheckDomain::Contract, site, code)
}

pub open spec fn spec_binding_valid(s: &CoreOpSpec, l: &CoreLaunch, kind: CoreParamKind) -> bool {
    match kind {
        CoreParamKind::Ptr { buf_id } => spec_find_buffer_spec(s, buf_id) is Some,
        CoreParamKind::ScalarDim { dim_id } => spec_find_dim_bound(s, dim_id) is Some,
        CoreParamKind::TensorMap { map_id } => spec_find_tensor_map(l, map_id) is Some,
    }
}

pub open spec fn spec_output_binding(s: &CoreOpSpec, l: &CoreLaunch, kind: CoreParamKind) -> bool {
    match kind {
        CoreParamKind::Ptr { buf_id } => buf_id == spec_output_id(s.op),
        CoreParamKind::ScalarDim { .. } => false,
        CoreParamKind::TensorMap { map_id } => match spec_find_tensor_map(l, map_id) {
            Some(m) => m.buf_id == spec_output_id(s.op),
            None => false,
        },
    }
}

fn check_binding(s: &CoreOpSpec, l: &CoreLaunch, p: &CoreParamDecl) -> (res: Result<
    bool,
    CheckRejection,
>)
    ensures
        match res {
            Ok(writes) => spec_binding_valid(s, l, p.kind) && writes == spec_output_binding(
                s,
                l,
                p.kind,
            ),
            Err(_) => true,
        },
{
    let error = contract_error(p.param_id, RejectCode::InvalidParamBinding);
    match p.kind {
        CoreParamKind::Ptr { buf_id } => {
            if find_buffer_spec(s, buf_id).is_none() {
                return Err(error);
            }
            Ok(buf_id == output_id(s.op))
        },
        CoreParamKind::ScalarDim { dim_id } => {
            if find_dim_bound(s, dim_id).is_none() {
                return Err(error);
            }
            Ok(false)
        },
        CoreParamKind::TensorMap { map_id } => match find_tensor_map(l, map_id) {
            Some(m) => Ok(m.buf_id == output_id(s.op)),
            None => Err(error),
        },
    }
}

/// Two different map IDs can designate the same output, just like a pointer and a map.
pub open spec fn spec_params_valid(s: &CoreOpSpec, l: &CoreLaunch, count: int) -> bool {
    forall|i: int|
        0 <= i < count ==> {
            let p = #[trigger] l.params@[i];
            &&& spec_entry_name_valid(p.name@) && p.name@ != l.entry_name@
            &&& spec_binding_valid(s, l, p.kind)
            &&& forall|j: int|
                0 <= j < i ==> {
                    let q = #[trigger] l.params@[j];
                    &&& p.param_id != q.param_id && p.name@ != q.name@
                    &&& !(spec_output_binding(s, l, p.kind) && spec_output_binding(s, l, q.kind))
                }
        }
}

fn validate_params(s: &CoreOpSpec, l: &CoreLaunch) -> (res: Result<(), CheckRejection>)
    ensures
        res is Ok ==> spec_params_valid(s, l, l.params@.len() as int),
{
    let mut i = 0;
    let mut seen = false;
    while i < l.params.len()
        invariant
            i <= l.params@.len(),
            spec_params_valid(s, l, i as int),
            forall|j: int|
                0 <= j < i && spec_output_binding(s, l, #[trigger] l.params@[j].kind) ==> seen,
        decreases l.params@.len() - i,
    {
        let p = &l.params[i];
        let writes = match check_binding(s, l, p) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        if writes && seen {
            return Err(contract_error(p.param_id, RejectCode::WritableBufferAlias));
        }
        if !valid_name(&p.name) || p.name == l.entry_name {
            return Err(contract_error(p.param_id, RejectCode::InvalidParamBinding));
        }
        let mut j = 0;
        while j < i
            invariant
                j <= i < l.params@.len(),
                *p == l.params@[i as int],
                forall|k: int|
                    #![trigger l.params@[k]]
                    0 <= k < j ==> p.param_id != l.params@[k].param_id && p.name@
                        != l.params@[k].name@,
            decreases i - j,
        {
            if p.param_id == l.params[j].param_id || p.name == l.params[j].name {
                return Err(contract_error(p.param_id, RejectCode::InvalidParamBinding));
            }
            j += 1;
        }
        seen = seen || writes;
        i += 1;
    }
    Ok(())
}

pub open spec fn spec_shared_valid(r: &CoreSharedDecl) -> bool {
    let a = r.align_bytes;
    &&& spec_entry_name_valid(r.name@)
    &&& a > 0 && (a & ((a - 1) as u32)) == 0
    &&& r.count > 0 || r.is_extern
    &&& r.elem_bytes == match r.elem_kind {
        SharedElemKind::B8 => 1u32,
        SharedElemKind::B64 => 8,
        SharedElemKind::F32 | SharedElemKind::U32 => 4,
    }
}

fn valid_shared(r: &CoreSharedDecl) -> (ok: bool)
    ensures
        ok ==> spec_shared_valid(r),
{
    let a = r.align_bytes;
    let bytes = match r.elem_kind {
        SharedElemKind::B8 => 1u32,
        SharedElemKind::B64 => 8,
        SharedElemKind::F32 | SharedElemKind::U32 => 4,
    };
    valid_name(&r.name) && a > 0 && (a & (a - 1)) == 0 && (r.count > 0 || r.is_extern)
        && r.elem_bytes == bytes
}

pub open spec fn spec_aligned_bytes(used: int, align: u32) -> int {
    let a = align as int;
    if a == 0 {
        used
    } else {
        used + (a - used % a) % a
    }
}

pub(super) fn aligned_bytes(used: u32, align: u32) -> (base: u64)
    ensures
        base == spec_aligned_bytes(used as int, align),
        base <= 2 * u32::MAX,
{
    if align == 0 {
        return used as u64;
    }
    used as u64 + ((align - used % align) % align) as u64
}

/// Align the next static symbol, not the end of the previous one. Extern symbols use the dynamic budget.
pub open spec fn spec_static_bytes(regions: Seq<CoreSharedDecl>, count: nat) -> int
    decreases count,
{
    if count == 0 {
        0
    } else {
        let r = regions[count - 1];
        let used = spec_static_bytes(regions, (count - 1) as nat);
        if r.is_extern || r.align_bytes == 0 {
            used
        } else {
            spec_aligned_bytes(used, r.align_bytes) + r.elem_bytes * r.count
        }
    }
}

pub open spec fn spec_regions_valid(l: &CoreLaunch, count: int) -> bool {
    forall|i: int|
        0 <= i < count ==> {
            let r = #[trigger] l.shared_regions@[i];
            &&& spec_shared_valid(&r) && r.name@ != l.entry_name@
            &&& forall|j: int|
                0 <= j < l.params.len() ==> r.name@ != (#[trigger] l.params@[j]).name@
            &&& forall|j: int|
                #![trigger l.shared_regions@[j]]
                0 <= j < i ==> r.region_id != l.shared_regions@[j].region_id && r.name@
                    != l.shared_regions@[j].name@
        }
}

/// The dynamic slab starts after all static symbols, regardless of declaration order.
pub open spec fn spec_extern_fits(l: &CoreLaunch, r: &CoreSharedDecl) -> bool {
    let align = if r.align_bytes < 16 {
        16u32
    } else {
        r.align_bytes
    };
    r.is_extern ==> spec_aligned_bytes(l.static_smem_bytes as int, align) + l.dynamic_smem_bytes
        <= l.max_smem_limit
}

pub open spec fn spec_smem_valid(l: &CoreLaunch) -> bool {
    &&& spec_regions_valid(l, l.shared_regions@.len() as int)
    &&& forall|i: int|
        #![trigger l.shared_regions@[i]]
        0 <= i < l.shared_regions.len() ==> spec_extern_fits(l, &l.shared_regions@[i])
    &&& spec_static_bytes(l.shared_regions@, l.shared_regions@.len()) <= l.static_smem_bytes
    &&& l.static_smem_bytes + l.dynamic_smem_bytes <= l.max_smem_limit
}

fn validate_smem(l: &CoreLaunch) -> (res: Result<(), CheckRejection>)
    ensures
        res is Ok ==> spec_smem_valid(l),
{
    let mut used = 0u32;
    let mut i = 0;
    while i < l.shared_regions.len()
        invariant
            i <= l.shared_regions@.len(),
            spec_regions_valid(l, i as int),
            forall|k: int|
                #![trigger l.shared_regions@[k]]
                0 <= k < i ==> spec_extern_fits(l, &l.shared_regions@[k]),
            used == spec_static_bytes(l.shared_regions@, i as nat),
        decreases l.shared_regions@.len() - i,
    {
        let r = &l.shared_regions[i];
        if !valid_shared(r) || r.name == l.entry_name {
            return Err(contract_error(r.region_id, RejectCode::InvalidSharedDecl));
        }
        let mut param = 0;
        while param < l.params.len()
            invariant
                param <= l.params.len(),
                forall|k: int| 0 <= k < param ==> r.name@ != (#[trigger] l.params@[k]).name@,
            decreases l.params.len() - param,
        {
            if r.name == l.params[param].name {
                return Err(contract_error(r.region_id, RejectCode::InvalidSharedDecl));
            }
            param += 1;
        }
        let mut j = 0;
        while j < i
            invariant
                j <= i < l.shared_regions@.len(),
                *r == l.shared_regions@[i as int],
                forall|k: int|
                    #![trigger l.shared_regions@[k]]
                    0 <= k < j ==> r.region_id != l.shared_regions@[k].region_id && r.name@
                        != l.shared_regions@[k].name@,
            decreases i - j,
        {
            if r.region_id == l.shared_regions[j].region_id || r.name == l.shared_regions[j].name {
                return Err(contract_error(r.region_id, RejectCode::InvalidSharedDecl));
            }
            j += 1;
        }
        let overflow = contract_error(r.region_id, RejectCode::SmemExceedsLimit);
        if r.is_extern {
            let align = if r.align_bytes < 16 {
                16u32
            } else {
                r.align_bytes
            };
            let base = aligned_bytes(l.static_smem_bytes, align);
            if base + l.dynamic_smem_bytes as u64 > l.max_smem_limit as u64 {
                return Err(overflow);
            }
        } else {
            let size = match r.elem_bytes.checked_mul(r.count) {
                Some(x) => x,
                None => return Err(overflow),
            };
            let end = aligned_bytes(used, r.align_bytes) + size as u64;
            if end > u32::MAX as u64 {
                return Err(overflow);
            }
            used = end as u32;
        }
        i += 1;
    }
    if used > l.static_smem_bytes || l.static_smem_bytes as u64 + l.dynamic_smem_bytes as u64
        > l.max_smem_limit as u64 {
        return Err(contract_error(0, RejectCode::SmemExceedsLimit));
    }
    Ok(())
}

pub open spec fn spec_launch_and_op_valid(
    s: CoreOpSpec,
    l: CoreLaunch,
    a: HwNumericProfile,
) -> bool {
    &&& spec_entry_name_valid(l.entry_name@)
    &&& l.target_arch == a.target_arch && spec_profile_valid(a)
    &&& spec_block_valid(l.block)
    &&& spec_launch_hw_bounds_ok(l, a)
    &&& spec_valid_dim_expr(&s, l.grid[0]) && spec_valid_dim_expr(&s, l.grid[1])
        && spec_valid_dim_expr(&s, l.grid[2])
    &&& spec_bounds_valid(&s, s.dims@.len() as int)
    &&& spec_buffers_valid(&s, s.buffers@.len() as int)
    &&& spec_maps_valid(&s, &l, l.tensor_maps@.len() as int)
    &&& spec_params_valid(&s, &l, l.params@.len() as int)
    &&& spec_smem_valid(&l)
    &&& spec_op_valid(&s)
}

pub fn validate_spec_and_launch(s: &CoreOpSpec, l: &CoreLaunch, a: &HwNumericProfile) -> (res:
    Result<(), CheckRejection>)
    ensures
        res is Ok ==> spec_launch_and_op_valid(*s, *l, *a),
{
    if !valid_name(&l.entry_name) {
        return Err(contract_error(0, RejectCode::InvalidEntryName));
    }
    if !valid_profile(a, l.target_arch) {
        return Err(contract_error(0, RejectCode::InvalidAxioms));
    }
    if !valid_block(l.block, a.caps.max_threads_per_cta) {
        return Err(contract_error(0, RejectCode::InvalidBlockDims));
    }
    if let Some(n) = l.maxnreg {
        if n < 24 || n > a.caps.max_regs_per_thread || n % 8 != 0 {
            return Err(contract_error(0, RejectCode::InvalidRegisterIndex));
        }
    }
    if !valid_bounds(s) {
        return Err(contract_error(0, RejectCode::InvalidDimBound));
    }
    if !valid_dim_expr(s, l.grid[0]) || !valid_dim_expr(s, l.grid[1]) || !valid_dim_expr(
        s,
        l.grid[2],
    ) {
        return Err(contract_error(0, RejectCode::InvalidGridDims));
    }
    if !valid_buffers(s) {
        return Err(contract_error(0, RejectCode::InvalidBufferSpec));
    }
    if !valid_maps(s, l) {
        return Err(contract_error(0, RejectCode::InvalidTensorMap));
    }
    if let Err(e) = validate_params(s, l) {
        return Err(e);
    }
    if let Err(e) = validate_smem(l) {
        return Err(e);
    }
    if l.static_smem_bytes as u64 + l.dynamic_smem_bytes as u64 > a.caps.max_smem_bytes as u64 {
        return Err(contract_error(0, RejectCode::SmemExceedsLimit));
    }
    if !valid_op(s) {
        return Err(contract_error(0, RejectCode::SpecKindMismatch));
    }
    Ok(())
}

fn valid_r_regs(p: &KernelProgram, regs: &[Reg32]) -> (ok: bool)
    ensures
        ok ==> spec_r_slice_ok(regs@, p),
{
    let mut i = 0;
    while i < regs.len()
        invariant
            i <= regs@.len(),
            forall|j: int| 0 <= j < i ==> #[trigger] regs@[j].id < p.reg_r_count,
        decreases regs@.len() - i,
    {
        if regs[i].id >= p.reg_r_count {
            return false;
        }
        i += 1;
    }
    true
}

fn valid_f_regs(p: &KernelProgram, regs: &[RegF32]) -> (ok: bool)
    ensures
        ok ==> spec_f_slice_ok(regs@, p),
{
    let mut i = 0;
    while i < regs.len()
        invariant
            i <= regs@.len(),
            forall|j: int| 0 <= j < i ==> #[trigger] regs@[j].id < p.reg_f_count,
        decreases regs@.len() - i,
    {
        if regs[i].id >= p.reg_f_count {
            return false;
        }
        i += 1;
    }
    true
}

fn valid_mbar_reg(p: &KernelProgram, operand: MbarTarget) -> (ok: bool)
    ensures
        ok ==> spec_mbar_regs_ok(operand, p),
{
    match operand {
        MbarTarget::AddrReg { addr } => addr.id < p.reg_r_count,
        MbarTarget::StaticRegion { .. } => true,
    }
}

fn valid_f32_operand(p: &KernelProgram, operand: F32Operand) -> (ok: bool)
    ensures
        ok ==> spec_f32_op_regs_ok(operand, p),
{
    match operand {
        F32Operand::Reg { reg } => reg.id < p.reg_f_count,
        F32Operand::Bits { .. } => true,
    }
}

fn valid_u32_operand(p: &KernelProgram, operand: U32Operand) -> (ok: bool)
    ensures
        ok ==> spec_u32_op_regs_ok(operand, p),
{
    match operand {
        U32Operand::Reg { reg } => reg.id < p.reg_r_count,
        U32Operand::Imm { .. } => true,
    }
}

fn valid_parity_reg(p: &KernelProgram, operand: ParityOperand) -> (ok: bool)
    ensures
        ok ==> spec_parity_regs_ok(operand, p),
{
    match operand {
        ParityOperand::Reg { reg } => reg.id < p.reg_r_count,
        ParityOperand::Imm { .. } => true,
    }
}

fn valid_inst_regs(p: &KernelProgram, inst: &KernelInst, Ghost(l): Ghost<&CoreLaunch>) -> (ok: bool)
    ensures
        ok && spec_inst_contract_valid(l, inst) ==> spec_inst_regs_and_arch_ok(
            *inst,
            p,
            spec_hw_profile(l.target_arch),
        ),
{
    assert(spec_hw_profile(l.target_arch).caps.supports_setmaxnreg
        == l.target_arch.spec_supports_setmaxnreg());
    assert(spec_hw_profile(l.target_arch).caps.supports_wgmma
        == l.target_arch.spec_supports_wgmma());
    match inst {
        KernelInst::LoadParamU32 { dst_r, .. }
        | KernelInst::ReadSpecial { dst_r, .. }
        | KernelInst::SmemBase { dst_r, .. } => dst_r.id < p.reg_r_count,
        KernelInst::LoadParamU64 { dst_rd, .. }
        | KernelInst::LoadParamTensorMap { dst_rd, .. } => dst_rd.id < p.reg_rd_count,
        KernelInst::MovU32 { dst_r, src_u32 } => dst_r.id < p.reg_r_count && valid_u32_operand(
            p,
            *src_u32,
        ),
        KernelInst::MovF32 { dst_f, src_f32 } => dst_f.id < p.reg_f_count && valid_f32_operand(
            p,
            *src_f32,
        ),
        KernelInst::AddU32 { dst_r, lhs_r, rhs_u32 }
        | KernelInst::SubU32 { dst_r, lhs_r, rhs_u32 }
        | KernelInst::MulLoU32 { dst_r, lhs_r, rhs_u32 }
        | KernelInst::XorB32 { dst_r, lhs_r, rhs_u32 } => dst_r.id < p.reg_r_count && lhs_r.id
            < p.reg_r_count && valid_u32_operand(p, *rhs_u32),
        KernelInst::MadLoU32 { dst_r, a_r, b_u32, c_r } => dst_r.id < p.reg_r_count && a_r.id
            < p.reg_r_count && valid_u32_operand(p, *b_u32) && c_r.id < p.reg_r_count,
        KernelInst::MinU32 { dst_r, lhs_r, rhs_r } => dst_r.id < p.reg_r_count && lhs_r.id
            < p.reg_r_count && rhs_r.id < p.reg_r_count,
        KernelInst::ShlB32 { dst_r, src_r, .. }
        | KernelInst::ShrU32 { dst_r, src_r, .. }
        | KernelInst::AndB32 { dst_r, src_r, .. } => dst_r.id < p.reg_r_count && src_r.id
            < p.reg_r_count,
        KernelInst::SelpU32 { dst_r, a_u32, b_u32, pred } => dst_r.id < p.reg_r_count
            && valid_u32_operand(p, *a_u32) && valid_u32_operand(p, *b_u32) && pred.id
            < p.reg_p_count,
        KernelInst::CvtU64U32 { dst_rd, src_r } => dst_rd.id < p.reg_rd_count && src_r.id
            < p.reg_r_count,
        KernelInst::OrB64Imm { dst_rd, src_rd, .. } => dst_rd.id < p.reg_rd_count && src_rd.id
            < p.reg_rd_count,
        KernelInst::AddU64 { dst_rd, lhs_rd, rhs_rd } => dst_rd.id < p.reg_rd_count && lhs_rd.id
            < p.reg_rd_count && rhs_rd.id < p.reg_rd_count,
        KernelInst::AddU64Imm { dst_rd, lhs_rd, .. } => dst_rd.id < p.reg_rd_count && lhs_rd.id
            < p.reg_rd_count,
        KernelInst::MulWideU32 { dst_rd, lhs_r, rhs_u32 } => dst_rd.id < p.reg_rd_count && lhs_r.id
            < p.reg_r_count && valid_u32_operand(p, *rhs_u32),
        KernelInst::SetpU32 { dst_p, lhs_r, rhs_u32, .. } => dst_p.id < p.reg_p_count && lhs_r.id
            < p.reg_r_count && valid_u32_operand(p, *rhs_u32),
        KernelInst::AddF32 { dst_f, lhs_f, rhs_f32 }
        | KernelInst::MulF32 { dst_f, lhs_f, rhs_f32 } => dst_f.id < p.reg_f_count && lhs_f.id
            < p.reg_f_count && valid_f32_operand(p, *rhs_f32),
        KernelInst::SubF32 { dst_f, lhs_f, rhs_f }
        | KernelInst::MaxF32 { dst_f, lhs_f, rhs_f } => dst_f.id < p.reg_f_count && lhs_f.id
            < p.reg_f_count && rhs_f.id < p.reg_f_count,
        KernelInst::FmaRnF32 { dst_f, a_f, b_f, c_f } => dst_f.id < p.reg_f_count && a_f.id
            < p.reg_f_count && b_f.id < p.reg_f_count && c_f.id < p.reg_f_count,
        KernelInst::SelpF32 { dst_f, a_f32, b_f, pred } => dst_f.id < p.reg_f_count
            && valid_f32_operand(p, *a_f32) && b_f.id < p.reg_f_count && pred.id < p.reg_p_count,
        KernelInst::Ex2ApproxF32 { dst_f, src_f, .. }
        | KernelInst::RcpApproxFtzF32 { dst_f, src_f }
        | KernelInst::ShflSyncBflyF32 { dst_f, src_f, .. } => dst_f.id < p.reg_f_count && src_f.id
            < p.reg_f_count,
        KernelInst::CvtRnBf16x2F32 { dst_r, hi_f, lo_f } => dst_r.id < p.reg_r_count && hi_f.id
            < p.reg_f_count && lo_f.id < p.reg_f_count,
        KernelInst::LdGlobalF32 { dst_f, addr_rd } => dst_f.id < p.reg_f_count && addr_rd.id
            < p.reg_rd_count,
        KernelInst::StGlobalF32 { addr_rd, val_f } => addr_rd.id < p.reg_rd_count && val_f.id
            < p.reg_f_count,
        KernelInst::LdGlobalBf16ToF32 { dst_f, tmp_h, addr_rd } => dst_f.id < p.reg_f_count
            && tmp_h.id < p.reg_h_count && addr_rd.id < p.reg_rd_count,
        KernelInst::StGlobalF32AsBf16 { addr_rd, tmp_h, val_f } => addr_rd.id < p.reg_rd_count
            && tmp_h.id < p.reg_h_count && val_f.id < p.reg_f_count,
        KernelInst::LdMatrixX4B16 { dst_r4, addr_r, .. } => valid_r_regs(p, dst_r4.as_slice())
            && addr_r.id < p.reg_r_count,
        KernelInst::StMatrixX4B16 { addr_r, vals_r4, .. } => addr_r.id < p.reg_r_count
            && valid_r_regs(p, vals_r4.as_slice()),
        KernelInst::TmaLoadG2S { desc_rd, dst_smem, coords, mbar, .. } => desc_rd.id
            < p.reg_rd_count && dst_smem.id < p.reg_r_count && valid_r_regs(p, coords.as_slice())
            && valid_mbar_reg(p, *mbar),
        KernelInst::TmaStoreS2G { desc_rd, coords, src_smem, .. } => desc_rd.id < p.reg_rd_count
            && valid_r_regs(p, coords.as_slice()) && src_smem.id < p.reg_r_count,
        KernelInst::BulkCommitGroup
        | KernelInst::BulkWaitGroup { .. }
        | KernelInst::FenceProxyAsyncSharedCta
        | KernelInst::BarSync
        | KernelInst::FenceMbarrierInitReleaseCluster
        | KernelInst::SetMaxNReg { .. }
        | KernelInst::WgmmaFence
        | KernelInst::WgmmaCommitGroup
        | KernelInst::WgmmaWaitGroup { .. } => true,
        KernelInst::MbarrierInit { target, .. }
        | KernelInst::MbarrierArriveExpectTx { target, .. }
        | KernelInst::MbarrierArrive { target } => valid_mbar_reg(p, *target),
        KernelInst::MbarrierWaitParity { target, parity, pred } => valid_mbar_reg(p, *target)
            && valid_parity_reg(p, *parity) && pred.id < p.reg_p_count,
        KernelInst::MmaSyncBf16M16N8K16 { d_f4, a_r4, b_r2, c_f4 } => valid_f_regs(
            p,
            d_f4.as_slice(),
        ) && valid_r_regs(p, a_r4.as_slice()) && valid_r_regs(p, b_r2.as_slice()) && valid_f_regs(
            p,
            c_f4.as_slice(),
        ),
        KernelInst::WgmmaMmaAsyncSsBf16 { d_regs, desc_a, desc_b, .. } => valid_f_regs(
            p,
            d_regs.as_slice(),
        ) && desc_a.id < p.reg_rd_count && desc_b.id < p.reg_rd_count,
        KernelInst::WgmmaMmaAsyncRsBf16 { d_regs, a_r4, desc_b, .. } => valid_f_regs(
            p,
            d_regs.as_slice(),
        ) && valid_r_regs(p, a_r4.as_slice()) && desc_b.id < p.reg_rd_count,
    }
}

pub open spec fn spec_mbar_declared(l: &CoreLaunch, target: MbarTarget) -> bool {
    match target {
        MbarTarget::StaticRegion { region_id } => spec_find_shared_decl(l, region_id) is Some,
        MbarTarget::AddrReg { .. } => true,
    }
}

fn mbar_declared(l: &CoreLaunch, target: MbarTarget) -> (ok: bool)
    ensures
        ok ==> spec_mbar_declared(l, target),
{
    match target {
        MbarTarget::StaticRegion { region_id } => find_shared_decl(l, region_id).is_some(),
        MbarTarget::AddrReg { .. } => true,
    }
}

pub open spec fn spec_tma_rank_valid(l: &CoreLaunch, id: u32, rank: nat) -> bool {
    match spec_find_tensor_map(l, id) {
        Some(m) => 1 <= rank <= 5 && m.box_dims@.len() == rank && m.elem_strides@.len() == rank,
        None => false,
    }
}

fn valid_tma_rank(l: &CoreLaunch, id: u32, rank: usize) -> (ok: bool)
    ensures
        ok ==> spec_tma_rank_valid(l, id, rank as nat),
{
    match find_tensor_map(l, id) {
        Some(m) => rank > 0 && rank <= 5 && m.box_dims.len() == rank && m.elem_strides.len()
            == rank,
        None => false,
    }
}

pub open spec fn spec_inst_contract_valid(l: &CoreLaunch, inst: &KernelInst) -> bool {
    match inst {
        KernelInst::LoadParamU32 { param_id, .. } => match spec_find_param_decl(l, *param_id) {
            Some(p) => p.kind is ScalarDim,
            None => false,
        },
        KernelInst::LoadParamU64 { param_id, .. } => match spec_find_param_decl(l, *param_id) {
            Some(p) => p.kind is Ptr,
            None => false,
        },
        KernelInst::LoadParamTensorMap { param_id, .. } => match spec_find_param_decl(
            l,
            *param_id,
        ) {
            Some(p) => match p.kind {
                CoreParamKind::TensorMap { map_id } => spec_find_tensor_map(l, map_id) is Some,
                _ => false,
            },
            None => false,
        },
        KernelInst::SmemBase { region_id, .. } => spec_find_shared_decl(l, *region_id) is Some,
        KernelInst::TmaLoadG2S { map_id, coords, mbar, .. } => spec_tma_rank_valid(
            l,
            *map_id,
            coords@.len(),
        ) && spec_mbar_declared(l, *mbar),
        KernelInst::TmaStoreS2G { map_id, coords, .. } => spec_tma_rank_valid(
            l,
            *map_id,
            coords@.len(),
        ),
        KernelInst::MbarrierInit { target, expected_arrivals } => *expected_arrivals > 0
            && spec_mbar_declared(l, *target),
        KernelInst::MbarrierArriveExpectTx { target, .. }
        | KernelInst::MbarrierArrive { target }
        | KernelInst::MbarrierWaitParity { target, .. } => spec_mbar_declared(l, *target),
        KernelInst::SetMaxNReg { regs, .. } => l.target_arch.spec_supports_setmaxnreg() && 24
            <= *regs <= 256 && *regs % 8 == 0,
        KernelInst::WgmmaFence
        | KernelInst::WgmmaCommitGroup
        | KernelInst::WgmmaWaitGroup { .. } => l.target_arch.spec_supports_wgmma(),
        KernelInst::WgmmaMmaAsyncSsBf16 { n_dim, d_regs, .. }
        | KernelInst::WgmmaMmaAsyncRsBf16 { n_dim, d_regs, .. } => {
            let kind = WgmmaKind { n_dim: *n_dim, input: WgmmaInputKind::Bf16 };
            l.target_arch.spec_supports_wgmma() && kind.spec_valid_shape() && d_regs@.len() * 2
                == *n_dim
        },
        _ => true,
    }
}

fn validate_inst(p: &KernelProgram, l: &CoreLaunch, inst: &KernelInst, site: u32) -> (res: Result<
    (),
    CheckRejection,
>)
    ensures
        res is Ok ==> spec_inst_regs_and_arch_ok(*inst, p, spec_hw_profile(l.target_arch))
            && spec_inst_contract_valid(l, inst),
{
    if !valid_inst_regs(p, inst, Ghost(l)) {
        return Err(contract_error(site, RejectCode::InvalidRegisterIndex));
    }
    match inst {
        KernelInst::LoadParamU32 { param_id, .. } => match find_param_decl(l, *param_id) {
            Some(param) if matches!(param.kind, CoreParamKind::ScalarDim { .. }) => (),
            _ => return Err(contract_error(site, RejectCode::InvalidParamBinding)),
        },
        KernelInst::LoadParamU64 { param_id, .. } => match find_param_decl(l, *param_id) {
            Some(param) if matches!(param.kind, CoreParamKind::Ptr { .. }) => (),
            _ => return Err(contract_error(site, RejectCode::InvalidParamBinding)),
        },
        KernelInst::LoadParamTensorMap { param_id, .. } => {
            let param = match find_param_decl(l, *param_id) {
                Some(param) => param,
                None => return Err(contract_error(site, RejectCode::InvalidParamBinding)),
            };
            match param.kind {
                CoreParamKind::TensorMap { map_id } => {
                    if find_tensor_map(l, map_id).is_none() {
                        return Err(contract_error(site, RejectCode::InvalidTensorMap));
                    }
                },
                _ => return Err(contract_error(site, RejectCode::InvalidParamBinding)),
            }
        },
        KernelInst::SmemBase { region_id, .. } => {
            if find_shared_decl(l, *region_id).is_none() {
                return Err(contract_error(site, RejectCode::InvalidSharedDecl));
            }
        },
        KernelInst::TmaLoadG2S { map_id, coords, mbar, .. } => {
            if !valid_tma_rank(l, *map_id, coords.len()) {
                return Err(contract_error(site, RejectCode::InvalidTensorMap));
            }
            if !mbar_declared(l, *mbar) {
                return Err(contract_error(site, RejectCode::InvalidSharedDecl));
            }
        },
        KernelInst::TmaStoreS2G { map_id, coords, .. } => {
            if !valid_tma_rank(l, *map_id, coords.len()) {
                return Err(contract_error(site, RejectCode::InvalidTensorMap));
            }
        },
        KernelInst::MbarrierInit { target, expected_arrivals } => {
            if *expected_arrivals == 0 {
                return Err(contract_error(site, RejectCode::MbarrierProtocolViolation));
            }
            if !mbar_declared(l, *target) {
                return Err(contract_error(site, RejectCode::InvalidSharedDecl));
            }
        },
        KernelInst::MbarrierArriveExpectTx { target, .. }
        | KernelInst::MbarrierArrive { target }
        | KernelInst::MbarrierWaitParity { target, .. } => {
            if !mbar_declared(l, *target) {
                return Err(contract_error(site, RejectCode::InvalidSharedDecl));
            }
        },
        KernelInst::SetMaxNReg { regs, .. } => {
            if !target_supports_setmaxnreg(l.target_arch) {
                return Err(contract_error(site, RejectCode::UnsupportedArchFeature));
            }
            if !(24..=256).contains(regs) || *regs % 8 != 0 {
                return Err(contract_error(site, RejectCode::InvalidRegisterIndex));
            }
        },
        KernelInst::WgmmaFence
        | KernelInst::WgmmaCommitGroup
        | KernelInst::WgmmaWaitGroup { .. } => {
            if !target_supports_wgmma(l.target_arch) {
                return Err(contract_error(site, RejectCode::UnsupportedArchFeature));
            }
        },
        KernelInst::WgmmaMmaAsyncSsBf16 { n_dim, d_regs, .. }
        | KernelInst::WgmmaMmaAsyncRsBf16 { n_dim, d_regs, .. } => {
            if !target_supports_wgmma(l.target_arch) {
                return Err(contract_error(site, RejectCode::UnsupportedArchFeature));
            }
            let kind = WgmmaKind { n_dim: *n_dim, input: WgmmaInputKind::Bf16 };
            if !kind.is_valid_shape() || d_regs.len().checked_mul(2) != Some(*n_dim as usize) {
                return Err(contract_error(site, RejectCode::UnsupportedInstructionPattern));
            }
        },
        _ => (),
    }
    Ok(())
}

pub open spec fn spec_body_valid(p: &KernelProgram, l: &CoreLaunch, body: &Vec<KernelStmt>) -> bool
    decreases *body,
{
    forall|i: int| #![trigger body@[i]] 0 <= i < body@.len() ==> spec_stmt_valid(p, l, &body@[i])
}

pub open spec fn spec_stmt_valid(p: &KernelProgram, l: &CoreLaunch, stmt: &KernelStmt) -> bool
    decreases *stmt,
{
    match stmt {
        KernelStmt::Inst { inst, .. } => spec_inst_regs_and_arch_ok(
            *inst,
            p,
            spec_hw_profile(l.target_arch),
        ) && spec_inst_contract_valid(l, inst),
        KernelStmt::If { cond, then_body, else_body, .. } => cond.id < p.reg_p_count
            && spec_body_valid(p, l, then_body) && spec_body_valid(p, l, else_body),
        KernelStmt::WhileLtU32 {
            iv,
            limit,
            step,
            cond_pred,
            loop_state_u32,
            loop_state_f32,
            body,
            ..
        } => {
            &&& iv.id < p.reg_r_count && limit.id < p.reg_r_count && cond_pred.id < p.reg_p_count
            &&& *step > 0
            &&& spec_r_slice_ok(loop_state_u32@, p) && spec_f_slice_ok(loop_state_f32@, p)
            &&& spec_body_valid(p, l, body)
        },
    }
}

pub open spec fn spec_program_well_formed(p: &KernelProgram, l: &CoreLaunch) -> bool {
    spec_body_valid(p, l, &p.body)
}

// Structural validation visits a vector by index; the machine specification consumes its head.
proof fn lemma_body_regs(p: &KernelProgram, l: &CoreLaunch, body: Seq<KernelStmt>)
    requires
        forall|i: int| #![trigger body[i]] 0 <= i < body.len() ==> spec_stmt_valid(p, l, &body[i]),
    ensures
        spec_body_regs_and_arch_ok(body, p, spec_hw_profile(l.target_arch)),
    decreases body,
{
    if body.len() > 0 {
        assert(spec_stmt_valid(p, l, &body[0]));
        match body[0] {
            KernelStmt::Inst { .. } => {},
            KernelStmt::If { then_body, else_body, .. } => {
                lemma_body_regs(p, l, then_body@);
                lemma_body_regs(p, l, else_body@);
            },
            KernelStmt::WhileLtU32 { body: inner, .. } => lemma_body_regs(p, l, inner@),
        }
        let rest = body.skip(1);
        assert forall|i: int| #![trigger rest[i]] 0 <= i < rest.len() implies spec_stmt_valid(
            p,
            l,
            &rest[i],
        ) by {
            assert(rest[i] == body[i + 1]);
        }
        lemma_body_regs(p, l, rest);
    }
}

const MAX_STMT_DEPTH: u32 = 64;

fn validate_body(p: &KernelProgram, l: &CoreLaunch, body: &Vec<KernelStmt>, depth: u32) -> (res:
    Result<(), CheckRejection>)
    ensures
        res is Ok ==> spec_body_valid(p, l, body),
    decreases *body,
{
    let mut i = 0;
    while i < body.len()
        invariant
            i <= body@.len(),
            forall|j: int| #![trigger body@[j]] 0 <= j < i ==> spec_stmt_valid(p, l, &body@[j]),
        decreases body@.len() - i,
    {
        if let Err(e) = validate_stmt(p, l, &body[i], depth) {
            return Err(e);
        }
        i += 1;
    }
    Ok(())
}

fn validate_stmt(p: &KernelProgram, l: &CoreLaunch, stmt: &KernelStmt, depth: u32) -> (res: Result<
    (),
    CheckRejection,
>)
    ensures
        res is Ok ==> spec_stmt_valid(p, l, stmt),
    decreases *stmt,
{
    match stmt {
        KernelStmt::Inst { site_id, inst } => validate_inst(p, l, inst, *site_id),
        KernelStmt::If { site_id, cond, then_body, else_body } => {
            if depth == 0 {
                return Err(contract_error(*site_id, RejectCode::UnsupportedInstructionPattern));
            }
            if cond.id >= p.reg_p_count {
                return Err(contract_error(*site_id, RejectCode::InvalidRegisterIndex));
            }
            if let Err(e) = validate_body(p, l, then_body, depth - 1) {
                return Err(e);
            }
            validate_body(p, l, else_body, depth - 1)
        },
        KernelStmt::WhileLtU32 {
            site_id,
            iv,
            limit,
            step,
            cond_pred,
            loop_state_u32,
            loop_state_f32,
            body,
        } => {
            if depth == 0 {
                return Err(contract_error(*site_id, RejectCode::UnsupportedInstructionPattern));
            }
            if *step == 0 {
                return Err(contract_error(*site_id, RejectCode::LoopNonTerminating));
            }
            if iv.id >= p.reg_r_count || limit.id >= p.reg_r_count || cond_pred.id >= p.reg_p_count
                || !valid_r_regs(p, loop_state_u32.as_slice()) || !valid_f_regs(
                p,
                loop_state_f32.as_slice(),
            ) {
                return Err(contract_error(*site_id, RejectCode::InvalidRegisterIndex));
            }
            validate_body(p, l, body, depth - 1)
        },
    }
}

pub fn validate_program_regs_and_arch(prog: &KernelProgram, launch: &CoreLaunch) -> (res: Result<
    (),
    CheckRejection,
>)
    ensures
        res is Ok ==> spec_reg_counts_valid(prog) && spec_program_well_formed(prog, launch),
        res is Ok ==> spec_body_regs_and_arch_ok(
            prog.body@,
            prog,
            spec_hw_profile(launch.target_arch),
        ),
{
    if prog.reg_p_count > 4096 || prog.reg_h_count > 4096 || prog.reg_r_count > 4096
        || prog.reg_rd_count > 4096 || prog.reg_f_count > 4096 {
        return Err(contract_error(0, RejectCode::InvalidRegisterIndex));
    }
    validate_body(prog, launch, &prog.body, MAX_STMT_DEPTH)?;
    proof {
        lemma_body_regs(prog, launch, prog.body@);
    }
    Ok(())
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;

    fn profile() -> HwNumericProfile {
        hw_profile(TargetArch::Sm120a)
    }

    fn bound(dim_id: u32) -> CoreDimBound {
        CoreDimBound {
            dim_id,
            min: 8,
            max: 128,
            multiple_of: 8,
        }
    }

    fn dim(dim_id: u32) -> DimExpr {
        DimExpr::Dim { dim_id }
    }

    fn buffer(buf_id: u32, dims: Vec<DimExpr>, writable: bool) -> CoreBufferSpec {
        CoreBufferSpec {
            buf_id,
            dtype: DType::BF16,
            dims,
            writable,
            value_range: (!writable).then_some(CoreValueRange {
                lo: core_dy_from_int(-1),
                hi: core_dy_one(),
            }),
            tolerance: writable.then_some(CoreTolerance {
                abs_tol: core_dy_zero(),
                rel_tol: CoreDy { m: 1, e: -5 },
                scale_by_magnitude: true,
            }),
        }
    }

    fn contract() -> CoreOpSpec {
        CoreOpSpec {
            op: CoreOpKind::Contract {
                lhs_buf: 1,
                rhs_buf: 2,
                out_buf: 3,
                m_dim: 1,
                n_dim: 2,
                k_dim: 3,
                transpose_rhs: true,
                out_cast: Some(DType::BF16),
            },
            dims: vec![bound(1), bound(2), bound(3)],
            buffers: vec![
                buffer(1, vec![dim(1), dim(3)], false),
                buffer(2, vec![dim(2), dim(3)], false),
                buffer(3, vec![dim(1), dim(2)], true),
            ],
            min_acc_dtype: DType::F32,
            require_finite: true,
        }
    }

    fn param(param_id: u32, kind: CoreParamKind) -> CoreParamDecl {
        CoreParamDecl {
            param_id,
            name: format!("arg_{param_id}").into_bytes(),
            kind,
        }
    }

    fn tensor_map(map_id: u32, buf_id: u32) -> CoreTensorMapDecl {
        CoreTensorMapDecl {
            map_id,
            buf_id,
            box_dims: vec![16, 8],
            elem_strides: vec![1, 1],
            swizzle: SwizzleKind::Xor32B,
            oob_zero: true,
        }
    }

    fn shared(region_id: u32, align_bytes: u32, count: u32) -> CoreSharedDecl {
        CoreSharedDecl {
            region_id,
            name: format!("tile_{region_id}").into_bytes(),
            align_bytes,
            elem_bytes: 1,
            count,
            is_extern: false,
            elem_kind: SharedElemKind::B8,
        }
    }

    fn launch() -> CoreLaunch {
        CoreLaunch {
            entry_name: b"_tile9".to_vec(),
            target_arch: TargetArch::Sm120a,
            block: [16, 2, 1],
            grid: [
                DimExpr::CdivConst {
                    dim_id: 1,
                    divisor: 16,
                },
                DimExpr::Const { val: 1 },
                DimExpr::Const { val: 1 },
            ],
            static_smem_bytes: 48,
            dynamic_smem_bytes: 16,
            max_smem_limit: 64,
            maxnreg: None,
            params: vec![
                param(1, CoreParamKind::Ptr { buf_id: 1 }),
                param(2, CoreParamKind::Ptr { buf_id: 2 }),
                param(3, CoreParamKind::Ptr { buf_id: 3 }),
                param(4, CoreParamKind::ScalarDim { dim_id: 1 }),
            ],
            tensor_maps: vec![],
            shared_regions: vec![
                shared(1, 1, 5),
                shared(2, 32, 16),
                CoreSharedDecl {
                    is_extern: true,
                    ..shared(3, 16, 0)
                },
            ],
        }
    }

    fn rejection(s: &CoreOpSpec, l: &CoreLaunch) -> RejectCode {
        validate_spec_and_launch(s, l, &profile()).unwrap_err().code
    }

    #[test]
    fn contract_and_first_match_lookups() {
        let mut s = contract();
        let mut l = launch();
        l.tensor_maps.push(tensor_map(7, 1));
        l.params
            .push(param(5, CoreParamKind::TensorMap { map_id: 7 }));
        assert_eq!(validate_spec_and_launch(&s, &l, &profile()), Ok(()));
        assert_eq!(find_buffer_spec(&s, 2), Some(&s.buffers[1]));
        assert_eq!(find_shared_decl(&l, 2), Some(&l.shared_regions[1]));
        assert_eq!(find_param_decl(&l, 5), Some(&l.params[4]));
        assert_eq!(find_tensor_map(&l, 7), Some(&l.tensor_maps[0]));
        assert_eq!(find_dim_bound(&s, 9), None);
        assert_eq!(find_buffer_spec(&s, 9), None);
        assert_eq!(find_shared_decl(&l, 9), None);
        assert_eq!(find_param_decl(&l, 9), None);
        assert_eq!(find_tensor_map(&l, 9), None);
        s.dims.push(CoreDimBound {
            min: 16,
            ..bound(1)
        });
        assert_eq!(find_dim_bound(&s, 1), Some(bound(1)));
        assert_eq!(rejection(&s, &l), RejectCode::InvalidDimBound);
    }

    #[test]
    fn attention_requires_divisible_query_heads_and_all_four_axes() {
        let mut l = launch();
        l.params.push(param(5, CoreParamKind::Ptr { buf_id: 4 }));
        let q = vec![dim(1), dim(2), dim(3), dim(4)];
        let kv = vec![
            dim(1),
            DimExpr::DivConst {
                dim_id: 2,
                divisor: 4,
            },
            dim(3),
            dim(4),
        ];
        let mut s = CoreOpSpec {
            op: CoreOpKind::CausalGqaAttention {
                q_buf: 1,
                k_buf: 2,
                v_buf: 4,
                out_buf: 3,
                batch_dim: 1,
                h_q_dim: 2,
                gqa_group: 4,
                seq_dim: 3,
                head_dim: 4,
                scale: core_dy_one(),
                causal: true,
                out_cast: None,
            },
            dims: (1..=4).map(bound).collect(),
            buffers: vec![
                buffer(1, q.clone(), false),
                buffer(2, kv.clone(), false),
                buffer(4, kv, false),
                buffer(3, q, true),
            ],
            min_acc_dtype: DType::F32,
            require_finite: true,
        };
        assert_eq!(validate_spec_and_launch(&s, &l, &profile()), Ok(()));
        s.dims[1].multiple_of = 2;
        assert_eq!(rejection(&s, &l), RejectCode::SpecKindMismatch);
        s.dims[1] = bound(2);
        s.buffers[2].dims.pop();
        assert_eq!(rejection(&s, &l), RejectCode::SpecKindMismatch);
    }

    #[test]
    fn elementwise_optional_input_and_output_tolerance() {
        let mut s = CoreOpSpec {
            op: CoreOpKind::ElementwiseScaleAdd {
                in_a_buf: 1,
                in_b_buf: Some(2),
                out_buf: 3,
                len_dim: 1,
                scale: core_dy_one(),
                out_cast: None,
            },
            dims: vec![bound(1)],
            buffers: (1..=3)
                .map(|id| buffer(id, vec![dim(1)], id == 3))
                .collect(),
            min_acc_dtype: DType::F16,
            require_finite: false,
        };
        let l = launch();
        assert_eq!(validate_spec_and_launch(&s, &l, &profile()), Ok(()));
        s.buffers[1].value_range = None;
        assert_eq!(rejection(&s, &l), RejectCode::SpecKindMismatch);
        if let CoreOpKind::ElementwiseScaleAdd { in_b_buf, .. } = &mut s.op {
            *in_b_buf = None;
        }
        assert_eq!(validate_spec_and_launch(&s, &l, &profile()), Ok(()));
        s.min_acc_dtype = DType::BF16;
        assert_eq!(rejection(&s, &l), RejectCode::SpecKindMismatch);
    }

    #[test]
    fn invalid_names_and_launch_dimensions() {
        let s = contract();
        for name in [
            b"".as_slice(),
            b"_",
            b"9bad",
            b"bad-name",
            b"non\xff",
            b"end\0",
        ] {
            let mut l = launch();
            l.entry_name = name.to_vec();
            assert_eq!(rejection(&s, &l), RejectCode::InvalidEntryName);
            l.entry_name = b"valid".to_vec();
            l.params[0].name = name.to_vec();
            assert_eq!(rejection(&s, &l), RejectCode::InvalidParamBinding);
            l.params[0].name = b"ptr".to_vec();
            l.shared_regions[0].name = name.to_vec();
            assert_eq!(rejection(&s, &l), RejectCode::InvalidSharedDecl);
        }
        let mut l = launch();
        for block in [
            [0, 32, 1],
            [16, 1, 1],
            [33, 1, 1],
            [1024, 2, 1],
            [u32::MAX, u32::MAX, 2],
        ] {
            l.block = block;
            assert_eq!(rejection(&s, &l), RejectCode::InvalidBlockDims);
        }
        l.block = [1024, 1, 1];
        for expr in [
            dim(6),
            DimExpr::Const { val: 0 },
            DimExpr::DivConst {
                dim_id: 1,
                divisor: 0,
            },
            DimExpr::CdivConst {
                dim_id: 1,
                divisor: 0,
            },
        ] {
            l.grid[2] = expr;
            assert_eq!(rejection(&s, &l), RejectCode::InvalidGridDims);
        }
    }

    #[test]
    fn launch_symbols_share_one_namespace() {
        let s = contract();
        let mut l = launch();
        l.entry_name = l.shared_regions[2].name.clone();
        assert!(l.shared_regions[2].is_extern);
        assert_eq!(rejection(&s, &l), RejectCode::InvalidSharedDecl);
        l.entry_name = l.params[0].name.clone();
        assert_eq!(rejection(&s, &l), RejectCode::InvalidParamBinding);
        l.entry_name = b"valid".to_vec();
        l.shared_regions[1].name = l.params[1].name.clone();
        assert_eq!(rejection(&s, &l), RejectCode::InvalidSharedDecl);
    }

    #[test]
    fn launch_and_setmaxnreg_have_distinct_register_limits() {
        let s = contract();
        let mut l = launch();
        for n in [23, 25, 255, 256] {
            l.maxnreg = Some(n);
            assert_eq!(rejection(&s, &l), RejectCode::InvalidRegisterIndex);
        }
        for n in [24, 32, 248] {
            l.maxnreg = Some(n);
            assert_eq!(validate_spec_and_launch(&s, &l, &profile()), Ok(()));
        }
        for is_inc in [false, true] {
            for regs in [16, 25, 255, 264] {
                assert_eq!(
                    check_inst(&l, KernelInst::SetMaxNReg { regs, is_inc }),
                    Err(RejectCode::InvalidRegisterIndex)
                );
            }
            for regs in [24, 40, 168, 256] {
                assert_eq!(
                    check_inst(&l, KernelInst::SetMaxNReg { regs, is_inc }),
                    Ok(())
                );
            }
        }
    }

    #[test]
    fn bounds_buffers_and_numeric_profiles_fail_closed() {
        let l = launch();
        let mut s = contract();
        for b in [
            CoreDimBound {
                multiple_of: 0,
                ..bound(1)
            },
            CoreDimBound { min: 0, ..bound(1) },
            CoreDimBound { min: 9, ..bound(1) },
            CoreDimBound {
                max: 127,
                ..bound(1)
            },
        ] {
            s.dims[0] = b;
            assert_eq!(rejection(&s, &l), RejectCode::InvalidDimBound);
        }
        s.dims[0] = bound(1);
        s.buffers[0].value_range = Some(CoreValueRange {
            lo: core_dy_one(),
            hi: core_dy_zero(),
        });
        assert_eq!(rejection(&s, &l), RejectCode::InvalidBufferSpec);
        s.buffers[0].value_range = None;
        assert_eq!(rejection(&s, &l), RejectCode::SpecKindMismatch);
        let mut s = contract();
        s.buffers[2].tolerance.as_mut().unwrap().abs_tol = core_dy_from_int(-1);
        assert_eq!(rejection(&s, &l), RejectCode::InvalidBufferSpec);
        let s = contract();
        for a in [
            HwNumericProfile {
                f32_max_finite: core_dy_zero(),
                ..profile()
            },
            HwNumericProfile {
                log2_e_hi: core_dy_zero(),
                ..profile()
            },
            HwNumericProfile {
                rcp_approx_abs: core_dy_from_int(-1),
                ..profile()
            },
            HwNumericProfile {
                target_arch: TargetArch::Sm90a,
                ..profile()
            },
        ] {
            assert_eq!(
                validate_spec_and_launch(&s, &l, &a).unwrap_err().code,
                RejectCode::InvalidAxioms
            );
        }
    }

    #[test]
    fn static_padding_dynamic_budget_and_overflow() {
        let s = contract();
        let mut l = launch();
        l.static_smem_bytes = 47;
        assert_eq!(rejection(&s, &l), RejectCode::SmemExceedsLimit);
        l.static_smem_bytes = 48;
        l.dynamic_smem_bytes = u32::MAX;
        assert_eq!(rejection(&s, &l), RejectCode::SmemExceedsLimit);
        l.dynamic_smem_bytes = 16;
        l.shared_regions[1].align_bytes = 24;
        assert_eq!(rejection(&s, &l), RejectCode::InvalidSharedDecl);
        l.shared_regions[1] = CoreSharedDecl {
            elem_bytes: 8,
            elem_kind: SharedElemKind::B64,
            ..shared(2, 8, u32::MAX)
        };
        assert_eq!(rejection(&s, &l), RejectCode::SmemExceedsLimit);
    }

    #[test]
    fn external_slab_padding_counts_against_the_launch_limit() {
        let s = contract();
        let mut l = launch();
        l.shared_regions[2].align_bytes = 1024;
        l.shared_regions.rotate_right(1);
        l.dynamic_smem_bytes = 98304;
        l.max_smem_limit = 99328;
        assert_eq!(validate_spec_and_launch(&s, &l, &profile()), Ok(()));
        l.max_smem_limit -= 1;
        assert_eq!(rejection(&s, &l), RejectCode::SmemExceedsLimit);
        l.max_smem_limit = 99328;
        l.static_smem_bytes = 1024;
        assert_eq!(validate_spec_and_launch(&s, &l, &profile()), Ok(()));
        l.static_smem_bytes += 1;
        assert_eq!(rejection(&s, &l), RejectCode::SmemExceedsLimit);
        l.static_smem_bytes = u32::MAX;
        l.max_smem_limit = u32::MAX;
        l.dynamic_smem_bytes = 0;
        assert_eq!(rejection(&s, &l), RejectCode::SmemExceedsLimit);
    }

    #[test]
    fn output_aliases_across_pointers_and_tensor_maps() {
        let s = contract();
        let mut l = launch();
        l.params.push(param(5, CoreParamKind::Ptr { buf_id: 3 }));
        assert_eq!(rejection(&s, &l), RejectCode::WritableBufferAlias);
        l.params[4].kind = CoreParamKind::TensorMap { map_id: 7 };
        assert_eq!(rejection(&s, &l), RejectCode::InvalidParamBinding);
        l.tensor_maps.push(tensor_map(7, 3));
        assert_eq!(rejection(&s, &l), RejectCode::WritableBufferAlias);
        l.tensor_maps.push(tensor_map(8, 3));
        l.params[2].kind = CoreParamKind::TensorMap { map_id: 8 };
        assert_eq!(rejection(&s, &l), RejectCode::WritableBufferAlias);
        l.tensor_maps[1].buf_id = 1;
        assert_eq!(validate_spec_and_launch(&s, &l, &profile()), Ok(()));
        l.tensor_maps[1].swizzle = SwizzleKind::Pad16B;
        assert_eq!(rejection(&s, &l), RejectCode::InvalidTensorMap);
        l.tensor_maps[1] = tensor_map(8, 1);
        l.tensor_maps[1].elem_strides[1] = 0;
        assert_eq!(rejection(&s, &l), RejectCode::InvalidTensorMap);
    }

    fn program(inst: KernelInst) -> KernelProgram {
        KernelProgram {
            reg_p_count: 1,
            reg_h_count: 1,
            reg_r_count: 4,
            reg_rd_count: 2,
            reg_f_count: 8,
            body: vec![KernelStmt::Inst { site_id: 17, inst }],
        }
    }

    fn check_inst(l: &CoreLaunch, inst: KernelInst) -> Result<(), RejectCode> {
        validate_program_regs_and_arch(&program(inst), l).map_err(|e| {
            assert_eq!(e.site_id, 17);
            e.code
        })
    }

    #[test]
    fn wgmma_shapes_and_architecture_features() {
        let mut l = launch();
        let mma = |n_dim, count| KernelInst::WgmmaMmaAsyncSsBf16 {
            d_regs: vec![RegF32 { id: 0 }; count],
            desc_a: Reg64 { id: 0 },
            desc_b: Reg64 { id: 1 },
            n_dim,
            scale_d: true,
            trans_a: false,
            trans_b: true,
        };
        for inst in [
            KernelInst::WgmmaFence,
            KernelInst::WgmmaCommitGroup,
            KernelInst::WgmmaWaitGroup { max_pending: 0 },
            mma(8, 4),
        ] {
            assert_eq!(
                check_inst(&l, inst),
                Err(RejectCode::UnsupportedArchFeature)
            );
        }
        l.target_arch = TargetArch::Sm90a;
        assert_eq!(check_inst(&l, mma(8, 4)), Ok(()));
        assert_eq!(
            check_inst(&l, mma(12, 6)),
            Err(RejectCode::UnsupportedInstructionPattern)
        );
        assert_eq!(
            check_inst(&l, mma(16, 4)),
            Err(RejectCode::UnsupportedInstructionPattern)
        );
        l.target_arch = TargetArch::Sm120;
        assert_eq!(
            check_inst(
                &l,
                KernelInst::SetMaxNReg {
                    regs: 64,
                    is_inc: true
                }
            ),
            Err(RejectCode::UnsupportedArchFeature)
        );
    }

    #[test]
    fn instruction_register_classes_and_declaration_limits() {
        let l = launch();
        let r = Reg32 { id: 0 };
        let f = RegF32 { id: 0 };
        for inst in [
            KernelInst::MovU32 {
                dst_r: r,
                src_u32: U32Operand::Reg {
                    reg: Reg32 { id: 4 },
                },
            },
            KernelInst::LdGlobalF32 {
                dst_f: f,
                addr_rd: Reg64 { id: 2 },
            },
            KernelInst::StGlobalF32AsBf16 {
                addr_rd: Reg64 { id: 1 },
                tmp_h: Reg16 { id: 1 },
                val_f: f,
            },
            KernelInst::SetpU32 {
                dst_p: Pred { id: 1 },
                op: CmpOp::Eq,
                lhs_r: r,
                rhs_u32: U32Operand::Imm { val: 0 },
            },
            KernelInst::MmaSyncBf16M16N8K16 {
                d_f4: [f; 4],
                a_r4: [r; 4],
                b_r2: [r; 2],
                c_f4: [f, f, f, RegF32 { id: 8 }],
            },
        ] {
            assert_eq!(check_inst(&l, inst), Err(RejectCode::InvalidRegisterIndex));
        }
        let mut p = program(KernelInst::BarSync);
        p.reg_f_count = 4097;
        assert_eq!(
            validate_program_regs_and_arch(&p, &l).unwrap_err().code,
            RejectCode::InvalidRegisterIndex
        );
    }

    #[test]
    fn program_validation_bounds_branch_and_loop_nesting() {
        let l = launch();
        for loops in [false, true] {
            let mut p = program(KernelInst::BarSync);
            for site_id in 0..=MAX_STMT_DEPTH {
                let cond = Pred { id: 0 };
                p.body = vec![if loops {
                    KernelStmt::WhileLtU32 {
                        site_id,
                        iv: Reg32 { id: 0 },
                        limit: Reg32 { id: 1 },
                        step: 1,
                        cond_pred: cond,
                        loop_state_u32: vec![],
                        loop_state_f32: vec![],
                        body: p.body,
                    }
                } else {
                    KernelStmt::If {
                        site_id,
                        cond,
                        then_body: vec![],
                        else_body: p.body,
                    }
                }];
                if site_id + 1 == MAX_STMT_DEPTH {
                    assert_eq!(validate_program_regs_and_arch(&p, &l), Ok(()));
                }
            }
            assert_eq!(
                validate_program_regs_and_arch(&p, &l).unwrap_err().code,
                RejectCode::UnsupportedInstructionPattern
            );
        }
    }

    #[test]
    fn nested_control_flow_checks_both_branches_and_loop_state() {
        let l = launch();
        let mut p = program(KernelInst::BarSync);
        let r = Reg32 { id: 0 };
        let pred = Pred { id: 0 };
        let body = |step, state, dst| {
            vec![KernelStmt::WhileLtU32 {
                site_id: 3,
                iv: r,
                limit: Reg32 { id: 1 },
                step,
                cond_pred: pred,
                loop_state_u32: vec![r],
                loop_state_f32: vec![RegF32 { id: state }],
                body: vec![KernelStmt::If {
                    site_id: 4,
                    cond: pred,
                    then_body: vec![],
                    else_body: vec![KernelStmt::Inst {
                        site_id: 5,
                        inst: KernelInst::MovU32 {
                            dst_r: Reg32 { id: dst },
                            src_u32: U32Operand::Imm { val: 0 },
                        },
                    }],
                }],
            }]
        };
        p.body = body(1, 7, 3);
        assert_eq!(validate_program_regs_and_arch(&p, &l), Ok(()));
        p.body = body(0, 7, 3);
        assert_eq!(
            validate_program_regs_and_arch(&p, &l).unwrap_err().code,
            RejectCode::LoopNonTerminating
        );
        p.body = body(1, 8, 3);
        assert_eq!(
            validate_program_regs_and_arch(&p, &l).unwrap_err().site_id,
            3
        );
        p.body = body(1, 7, 4);
        assert_eq!(
            validate_program_regs_and_arch(&p, &l).unwrap_err().site_id,
            5
        );
    }

    #[test]
    fn tma_bindings_coordinates_and_barriers() {
        let mut l = launch();
        let load = |rank, region_id| KernelInst::TmaLoadG2S {
            map_id: 9,
            desc_rd: Reg64 { id: 0 },
            dst_smem: Reg32 { id: 1 },
            coords: vec![Reg32 { id: 0 }; rank],
            mbar: MbarTarget::StaticRegion { region_id },
        };
        assert_eq!(
            check_inst(&l, load(2, 1)),
            Err(RejectCode::InvalidTensorMap)
        );
        l.tensor_maps.push(tensor_map(9, 1));
        assert_eq!(check_inst(&l, load(2, 1)), Ok(()));
        assert_eq!(
            check_inst(&l, load(1, 1)),
            Err(RejectCode::InvalidTensorMap)
        );
        assert_eq!(
            check_inst(&l, load(2, 9)),
            Err(RejectCode::InvalidSharedDecl)
        );
        assert_eq!(
            check_inst(
                &l,
                KernelInst::LoadParamU64 {
                    dst_rd: Reg64 { id: 0 },
                    param_id: 4
                }
            ),
            Err(RejectCode::InvalidParamBinding)
        );
        assert_eq!(
            check_inst(
                &l,
                KernelInst::MbarrierInit {
                    target: MbarTarget::StaticRegion { region_id: 1 },
                    expected_arrivals: 0
                }
            ),
            Err(RejectCode::MbarrierProtocolViolation)
        );
    }
}
