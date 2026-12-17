//! Certification of canonical kernel programs before verified PTX emission.
use super::{attn_num, emit, mma_num, partition_nd, protocol, spec_sem, sym_int, types::*};
use crate::numerics::*;
#[cfg(verus_only)]
use verikernel_ptx_semantics::{
    machine, spec_attn_denom_lb_valid, spec_output_domain_valid, spec_output_envelope_ok,
    spec_program_regs_and_arch_valid, spec_theorem1_certified_program_contract,
    spec_theorem2_ptx_refines_program,
};
use vstd::prelude::*;

verus! {

pub open spec fn spec_output_partition(
    w: TilePartitionWitness,
    s: CoreOpSpec,
    l: CoreLaunch,
) -> bool {
    &&& partition_nd::output_matches(w, s)
    &&& forall|env: spec_fn(u32) -> int|
        partition_nd::dims_valid(s, env) ==> #[trigger] partition_nd::spec_nd_partition_exact(
            w,
            partition_nd::output_shape(w, env),
            partition_nd::launch_shape(l, env),
        )
}

/// Turn the certified affine bound into the operator's error inequality at each output.
proof fn lemma_pointwise_tolerance(e: CoreErrorEnvelope, t: CoreTolerance)
    requires
        mma_num::spec_tolerance(e, t),
    ensures
        attn_num::pointwise_tolerance(e, t),
{
    broadcast use {group_rat_wf, group_dy_wf};

    let (rel, abs) = if t.scale_by_magnitude {
        (e.mag_rel, e.mag_abs)
    } else {
        (e.exact_rel, e.exact_abs)
    };
    assert forall|h: SpecRat, x: SpecRat, m: SpecRat| #[trigger]
        env_sound(e, h, x, m) implies spec_sem::spec_tolerance_satisfied(t, h, x, m) by {
        let scale = if t.scale_by_magnitude {
            m
        } else {
            rat_abs(x)
        };
        lemma_rat_abs_props(x, m);
        lemma_rat_le_trans(rat_zero(), rat_abs(x), m);
        lemma_rat_le_trans(rat_abs(x), m, dy_to_rat(e.mag_hi));
        let bound = rat_min(
            dy_to_rat(e.max_abs_err),
            rat_add(rat_mul(dy_to_rat(rel), scale), dy_to_rat(abs)),
        );
        let limit = rat_add(dy_to_rat(t.abs_tol), rat_mul(dy_to_rat(t.rel_tol), scale));
        assert(rat_le(bound, limit));
        lemma_rat_le_trans(rat_abs(rat_sub(h, x)), bound, limit);
    }
}

pub open spec fn spec_gemm_checked(
    s: CoreOpSpec,
    l: CoreLaunch,
    p: KernelProgram,
    ax: HwNumericProfile,
    w: GemmWitness,
    sync: protocol::ProtocolCertificate,
    num: mma_num::GemmNumericsCert,
) -> bool {
    &&& protocol::spec_ring_protocol_sound(
        &p,
        &l,
        &w.ring,
        w.producer_wg,
        &w.consumer_wgs,
        w.uses_wgmma,
        None,
        &sync,
    )
    &&& num.tile_k == w.tile_k && num.acc_count == w.acc_bindings@.len()
    &&& exists|a: CoreValueRange, b: CoreValueRange, t: CoreTolerance, k: u64| #[trigger]
        mma_num::spec_contraction(&s, a, b, t, k, w.tile_k) && mma_num::spec_gemm_envelope_for_cast(
            num.envelope,
            a,
            b,
            k,
            t,
            DType::BF16,
            mma_num::spec_contract_cast(&s),
            ax,
        ) && attn_num::pointwise_tolerance(num.envelope, t)
    &&& spec_output_partition(w.epilogue_partition, s, l)
}

pub open spec fn spec_attention_checked(
    s: CoreOpSpec,
    l: CoreLaunch,
    ax: HwNumericProfile,
    p: KernelProgram,
    w: AttentionWitness,
    sync: protocol::ProtocolCertificate,
    num: attn_num::AttnNumericsCert,
) -> bool {
    &&& protocol::spec_ring_protocol_sound(
        &p,
        &l,
        &w.kv_ring,
        w.producer_wg,
        &w.consumer_wgs,
        w.uses_wgmma,
        Some((w.q_mb_region, w.q_tx_bytes, &w.q_slices)),
        &sync,
    )
    &&& num.rows_verified == w.row_states.len() > 0
    &&& attn_num::spec_denom_lower_bound_valid(ax, num.denom_lower_bound)
    &&& env_wf(num.envelope) && attn_num::certified_attention_output(&s, num.envelope)
    &&& spec_output_partition(w.epilogue_partition, s, l)
}

pub open spec fn spec_family_sound(
    s: CoreOpSpec,
    l: CoreLaunch,
    p: KernelProgram,
    ax: HwNumericProfile,
) -> bool {
    match s.op {
        CoreOpKind::Contract { .. } => exists|
            w: GemmWitness,
            sync: protocol::ProtocolCertificate,
            num: mma_num::GemmNumericsCert,
        | #[trigger]
            spec_gemm_checked(s, l, p, ax, w, sync, num),
        CoreOpKind::CausalGqaAttention { .. } => exists|
            w: AttentionWitness,
            sync: protocol::ProtocolCertificate,
            num: attn_num::AttnNumericsCert,
        | #[trigger]
            spec_attention_checked(s, l, ax, p, w, sync, num),
        CoreOpKind::ElementwiseScaleAdd { .. } => protocol::spec_simple_sync(&p) && exists|
            w: ElementwiseWitness,
            e: CoreErrorEnvelope,
        | #[trigger]
            spec_elementwise_checked(s, l, p, ax, w, e) && spec_output_partition(w.partition, s, l),
    }
}

/// The capability carries the validated inputs, family-specific error envelopes and
/// pointwise tolerances, and the precondition for verified lowering and byte emission.
pub open spec fn spec_certified_kernel_sound(c: CheckedProgram) -> bool {
    &&& c.profile_view() == spec_hw_profile(c.launch_view().target_arch)
    &&& spec_reg_counts_valid(&c.program_view())
    &&& spec_sem::spec_launch_and_op_valid(c.spec_view(), c.launch_view(), c.profile_view())
    &&& spec_sem::spec_program_well_formed(&c.program_view(), &c.launch_view())
    &&& emit::spec_program_emittable(c.spec_view(), c.launch_view(), c.program_view())
    &&& spec_family_sound(c.spec_view(), c.launch_view(), c.program_view(), c.profile_view())
}

// The launch validator already checked identifier syntax. Only generated label
// collisions remain, including names in declarations that no instruction uses.
fn symbol_available(name: &Vec<u8>) -> (ok: bool)
    requires
        spec_sem::spec_entry_name_valid(name@),
    ensures
        ok ==> emit::spec_symbol(name@),
{
    assert forall|i: int| 0 <= i < name@.len() implies emit::spec_name_byte(name@[i], i == 0) by {
        assert(spec_sem::spec_name_byte(name@[i], i == 0));
    }
    if name.len() < 3 || name[0] != b'L' || name[1] != b'_' {
        return true;
    }
    if name.len() == 6 && name[2] == b'D' && name[3] == b'O' && name[4] == b'N' && name[5] == b'E' {
        return false;
    }
    let mut i = 2;
    while i < name.len()
        invariant
            2 <= i <= name.len(),
            !(name.len() == 6 && name@[2] == b'D' && name@[3] == b'O' && name@[4] == b'N'
                && name@[5] == b'E'),
            forall|j: int| 0 <= j < name@.len() ==> emit::spec_name_byte(name@[j], j == 0),
        decreases name.len() - i,
    {
        if !(48..=57).contains(&name[i]) {
            assert(!emit::spec_label_name(name@));
            return true;
        }
        i += 1;
    }
    false
}

proof fn map_emittable(s: &CoreOpSpec, l: &CoreLaunch, id: u32, coords: Option<usize>)
    requires
        spec_sem::spec_maps_valid(s, l, l.tensor_maps.len() as int),
        spec_sem::spec_find_tensor_map(l, id) is Some,
        coords is Some ==> spec_sem::spec_tma_rank_valid(l, id, coords->Some_0 as nat),
    ensures
        emit::spec_tma(*l, id, coords),
{
    let ids = l.tensor_maps@.map_values(|x: CoreTensorMapDecl| x.map_id);
    ids.index_of_first_ensures(id);
    let i = ids.index_of_first(id)->Some_0;
    assert(l.tensor_maps@[i].map_id == id);
    assert(spec_sem::spec_map_valid(s, &l.tensor_maps@[i]));
    assert(emit::spec_rank(l.tensor_maps@[i].box_dims@.len(), coords));
}

proof fn region_emittable(l: &CoreLaunch, m: MbarTarget)
    requires
        spec_sem::spec_mbar_declared(l, m),
    ensures
        emit::spec_mbar(*l, m),
{
    if let MbarTarget::StaticRegion { region_id } = m {
        let ids = l.shared_regions@.map_values(|x: CoreSharedDecl| x.region_id);
        ids.index_of_first_ensures(region_id);
        let i = ids.index_of_first(region_id)->Some_0;
        assert(l.shared_regions@[i].region_id == region_id);
    }
}

proof fn instruction_emittable(s: &CoreOpSpec, l: &CoreLaunch, inst: &KernelInst)
    requires
        spec_sem::spec_maps_valid(s, l, l.tensor_maps.len() as int),
        spec_sem::spec_inst_contract_valid(l, inst),
    ensures
        emit::spec_inst_emittable(*l, *inst),
{
    match *inst {
        KernelInst::LoadParamU32 { param_id, .. }
        | KernelInst::LoadParamU64 { param_id, .. }
        | KernelInst::LoadParamTensorMap { param_id, .. } => {
            let ids = l.params@.map_values(|x: CoreParamDecl| x.param_id);
            ids.index_of_first_ensures(param_id);
            let i = ids.index_of_first(param_id)->Some_0;
            assert(l.params@[i].param_id == param_id);
        },
        KernelInst::SmemBase { region_id, .. } => region_emittable(
            l,
            MbarTarget::StaticRegion { region_id },
        ),
        KernelInst::MbarrierInit { target, .. }
        | KernelInst::MbarrierArrive { target }
        | KernelInst::MbarrierArriveExpectTx { target, .. }
        | KernelInst::MbarrierWaitParity { target, .. } => region_emittable(l, target),
        KernelInst::TmaLoadG2S { map_id, coords, mbar, .. } => {
            map_emittable(s, l, map_id, Some(coords.len() as usize));
            region_emittable(l, mbar);
        },
        KernelInst::TmaStoreS2G { map_id, coords, .. } => map_emittable(
            s,
            l,
            map_id,
            Some(coords.len() as usize),
        ),
        _ => {},
    }
}

// Count labels without allocating a flat module.
fn count_labels(
    Ghost(s): Ghost<&CoreOpSpec>,
    Ghost(l): Ghost<&CoreLaunch>,
    Ghost(p): Ghost<&KernelProgram>,
    body: &Vec<KernelStmt>,
    start: u32,
) -> (res: Option<u32>)
    requires
        spec_sem::spec_maps_valid(s, l, l.tensor_maps.len() as int),
        spec_sem::spec_body_valid(p, l, body),
    ensures
        res is Some ==> emit::spec_body_valid(*l, *body, body@.len()) && res->Some_0 == start
            + machine::spec_label_need(body@),
    decreases *body,
{
    let mut next = start;
    assert(body@.skip(0) =~= body@);
    let mut i = 0;
    while i < body.len()
        invariant
            i <= body.len(),
            spec_sem::spec_maps_valid(s, l, l.tensor_maps.len() as int),
            spec_sem::spec_body_valid(p, l, body),
            emit::spec_body_valid(*l, *body, i as nat),
            next + machine::spec_label_need(body@.skip(i as int)) == start
                + machine::spec_label_need(body@),
        decreases body.len() - i,
    {
        let stmt = &body[i];
        assert(spec_sem::spec_stmt_valid(p, l, stmt));
        proof {
            emit::lemma_label_step(body@.skip(i as int));
            assert(body@.skip(i as int).skip(1) =~= body@.skip(i + 1));
            assert(seq![*stmt].skip(1) =~= Seq::empty());
            reveal_with_fuel(machine::spec_label_need, 2);
        }
        match stmt {
            KernelStmt::Inst { inst, .. } => {
                proof {
                    instruction_emittable(s, l, inst);
                }
                if matches!(inst, KernelInst::MbarrierWaitParity { .. }) {
                    next = next.checked_add(1)?;
                }
            },
            KernelStmt::If { then_body, else_body, .. } => {
                let local = if else_body.is_empty() {
                    1
                } else {
                    2
                };
                next = next.checked_add(local)?;
                next = count_labels(Ghost(s), Ghost(l), Ghost(p), then_body, next)?;
                next = count_labels(Ghost(s), Ghost(l), Ghost(p), else_body, next)?;
            },
            KernelStmt::WhileLtU32 { body: inner, .. } => {
                next = count_labels(Ghost(s), Ghost(l), Ghost(p), inner, next.checked_add(2)?)?;
            },
        }
        assert(emit::spec_stmt_valid(*l, *stmt));
        i += 1;
    }
    Some(next)
}

fn check_emittable(
    s: &CoreOpSpec,
    l: &CoreLaunch,
    p: &KernelProgram,
    ax: &HwNumericProfile,
) -> (res: Result<(), CheckRejection>)
    requires
        spec_sem::spec_launch_and_op_valid(*s, *l, *ax),
        spec_sem::spec_program_well_formed(p, l),
    ensures
        res is Ok ==> emit::spec_program_emittable(*s, *l, *p),
{
    if !symbol_available(&l.entry_name) {
        return Err(
            reject(RejectVerdict::Fail, CheckDomain::Contract, 0, RejectCode::InvalidEntryName),
        );
    }
    let mut i = 0;
    while i < l.params.len()
        invariant
            i <= l.params.len(),
            spec_sem::spec_maps_valid(s, l, l.tensor_maps.len() as int),
            spec_sem::spec_params_valid(s, l, l.params.len() as int),
            forall|j: int| 0 <= j < i ==> emit::spec_param_decl(*l, #[trigger] l.params@[j]),
        decreases l.params.len() - i,
    {
        let param = &l.params[i];
        if !symbol_available(&param.name) {
            return Err(
                reject(
                    RejectVerdict::Fail,
                    CheckDomain::Contract,
                    param.param_id,
                    RejectCode::InvalidParamBinding,
                ),
            );
        }
        proof {
            if let CoreParamKind::TensorMap { map_id } = param.kind {
                map_emittable(s, l, map_id, None);
            }
        }
        i += 1;
    }
    let mut j = 0;
    while j < l.shared_regions.len()
        invariant
            j <= l.shared_regions.len(),
            spec_sem::spec_regions_valid(l, l.shared_regions.len() as int),
            forall|k: int|
                0 <= k < j ==> emit::spec_symbol((#[trigger] l.shared_regions@[k]).name@),
        decreases l.shared_regions.len() - j,
    {
        let decl = &l.shared_regions[j];
        if !symbol_available(&decl.name) {
            return Err(
                reject(
                    RejectVerdict::Fail,
                    CheckDomain::Contract,
                    decl.region_id,
                    RejectCode::InvalidSharedDecl,
                ),
            );
        }
        j += 1;
    }
    if count_labels(Ghost(s), Ghost(l), Ghost(p), &p.body, 1).is_none() {
        return Err(
            reject(
                RejectVerdict::Inconclusive,
                CheckDomain::Contract,
                0,
                RejectCode::UnsupportedInstructionPattern,
            ),
        );
    }
    Ok(())
}

pub open spec fn rounded(
    out: CoreErrorEnvelope,
    e: CoreErrorEnvelope,
    rel: CoreDy,
    abs: CoreDy,
) -> bool {
    forall|h: SpecRat, z: SpecRat, x: SpecRat, m: SpecRat| #[trigger]
        env_sound(e, z, x, m) && #[trigger] rat_wf(h) && rat_le(
            rat_abs(rat_sub(h, z)),
            rat_add(rat_mul(dy_to_rat(rel), rat_abs(z)), dy_to_rat(abs)),
        ) ==> env_sound(out, h, x, m)
}

pub open spec fn scaled(out: CoreErrorEnvelope, e: CoreErrorEnvelope, c: CoreDy) -> bool {
    forall|h: SpecRat, x: SpecRat, m: SpecRat| #[trigger]
        env_sound(e, h, x, m) ==> env_sound(
            out,
            rat_mul(dy_to_rat(c), h),
            rat_mul(dy_to_rat(c), x),
            rat_mul(dy_to_rat(c), m),
        )
}

pub open spec fn input_envelope(s: &CoreOpSpec, id: u32, e: CoreErrorEnvelope) -> bool {
    match spec_sem::spec_find_buffer_spec(s, id) {
        Some(b) => !b.writable && b.value_range is Some && mma_num::spec_input(
            e,
            b.value_range->Some_0,
        ),
        None => false,
    }
}

fn exact_input(s: &CoreOpSpec, id: u32) -> (res: Option<CoreErrorEnvelope>)
    ensures
        res is Some ==> input_envelope(s, id, res->Some_0),
{
    let b = spec_sem::find_buffer_spec(s, id)?;
    let r = b.value_range?;
    if b.writable || !dy_le(r.lo, r.hi) {
        return None;
    }
    let z = CoreDy::zero();
    Some(
        CoreErrorEnvelope {
            ideal_lo: dy_min(r.lo, z),
            ideal_hi: dy_max(r.hi, z),
            mag_lo: z,
            mag_hi: dy_range_abs_max(r.lo, r.hi)?,
            exact_rel: z,
            exact_abs: z,
            mag_abs: z,
            mag_rel: z,
            max_abs_err: z,
        },
    )
}

pub open spec fn addend(
    s: &CoreOpSpec,
    a: u32,
    b: Option<u32>,
    ax: HwNumericProfile,
    e: CoreErrorEnvelope,
) -> bool {
    match b {
        None => input_envelope(s, a, e),
        Some(id) => exists|lhs: CoreErrorEnvelope, rhs: CoreErrorEnvelope, sum: CoreErrorEnvelope|
            input_envelope(s, a, lhs) && input_envelope(s, id, rhs) && #[trigger] mma_num::spec_sum(
                sum,
                lhs,
                rhs,
            ) && rounded(e, sum, ax.f32_add_rel, ax.f32_subnormal_abs) && mma_num::spec_finite(
                e,
                ax.f32_max_finite,
            ),
    }
}

fn check_add(s: &CoreOpSpec, a: u32, b: Option<u32>, ax: &HwNumericProfile) -> (res: Option<
    CoreErrorEnvelope,
>)
    ensures
        res is Some ==> addend(s, a, b, *ax, res->Some_0),
{
    let lhs = exact_input(s, a)?;
    let Some(id) = b else {
        return Some(lhs);
    };
    let rhs = exact_input(s, id)?;
    let sum = err_add_unrounded(lhs, rhs)?;
    let e = compose_local_error(sum, ax.f32_add_rel, ax.f32_subnormal_abs)?;
    if !mma_num::finite(e, ax.f32_max_finite) {
        return None;
    }
    assert(mma_num::spec_sum(sum, lhs, rhs));
    assert(rounded(e, sum, ax.f32_add_rel, ax.f32_subnormal_abs));
    Some(e)
}

pub open spec fn scale_envelope(
    s: &CoreOpSpec,
    ax: HwNumericProfile,
    e: CoreErrorEnvelope,
) -> bool {
    match s.op {
        CoreOpKind::ElementwiseScaleAdd { in_a_buf, in_b_buf, scale, out_cast, .. } => exists|
            x: CoreErrorEnvelope,
            prod: CoreErrorEnvelope,
            mul: CoreErrorEnvelope,
        |
            addend(s, in_a_buf, in_b_buf, ax, x) && #[trigger] scaled(prod, x, scale)
                && #[trigger] rounded(mul, prod, ax.f32_mul_rel, ax.f32_subnormal_abs)
                && mma_num::spec_finite(mul, ax.f32_max_finite) && mma_num::spec_output(
                e,
                mul,
                out_cast,
                ax,
            ) && (out_cast == Some(DType::BF16) ==> mma_num::spec_finite(
                e,
                CoreDy { m: 255, e: 120 },
            )),
        _ => false,
    }
}

fn check_scale(s: &CoreOpSpec, ax: &HwNumericProfile) -> (res: Option<CoreErrorEnvelope>)
    ensures
        res is Some ==> scale_envelope(s, *ax, res->Some_0) && env_wf(res->Some_0),
        res is Some && s.require_finite ==> mma_num::spec_finite(res->Some_0, ax.f32_max_finite),
{
    let CoreOpKind::ElementwiseScaleAdd { in_a_buf, in_b_buf, scale, out_cast, .. } = s.op else {
        return None;
    };
    let x = check_add(s, in_a_buf, in_b_buf, ax)?;
    let prod = scale_const_nonneg(x, scale)?;
    let mul = compose_local_error(prod, ax.f32_mul_rel, ax.f32_subnormal_abs)?;
    if !mma_num::finite(mul, ax.f32_max_finite) {
        return None;
    }
    assert(scaled(prod, x, scale));
    assert(rounded(mul, prod, ax.f32_mul_rel, ax.f32_subnormal_abs));
    match out_cast {
        None | Some(DType::F32) => Some(mul),
        Some(DType::BF16) => {
            let hw = compose_local_error(mul, ax.bf16_cast_rel, ax.bf16_cast_abs)?;
            let e = against_rounded_spec(hw, ax.bf16_cast_rel, ax.bf16_cast_abs)?;
            if !mma_num::finite(e, CoreDy { m: 255, e: 120 }) || (s.require_finite
                && !mma_num::finite(e, ax.f32_max_finite)) {
                return None;
            }
            assert(mma_num::spec_hw_cast(hw, mul, *ax));
            assert(mma_num::spec_reference_cast(e, hw, *ax));
            assert(mma_num::spec_output(e, mul, out_cast, *ax));
            Some(e)
        },
        _ => None,
    }
}

pub open spec fn tolerance_met(s: &CoreOpSpec, e: CoreErrorEnvelope) -> bool {
    match spec_sem::spec_find_buffer_spec(s, spec_sem::spec_output_id(s.op)) {
        Some(b) => b.writable && b.tolerance is Some && mma_num::spec_tolerance(
            e,
            b.tolerance->Some_0,
        ) && attn_num::pointwise_tolerance(e, b.tolerance->Some_0),
        None => false,
    }
}

fn check_tolerance(s: &CoreOpSpec, e: CoreErrorEnvelope) -> (ok: bool)
    ensures
        ok ==> tolerance_met(s, e),
{
    let CoreOpKind::ElementwiseScaleAdd { out_buf, .. } = s.op else {
        return false;
    };
    let Some(b) = spec_sem::find_buffer_spec(s, out_buf) else {
        return false;
    };
    let Some(t) = b.tolerance else {
        return false;
    };
    let (rel, abs) = if t.scale_by_magnitude {
        (e.mag_rel, e.mag_abs)
    } else {
        (e.exact_rel, e.exact_abs)
    };
    if !b.writable || !certify_affine_bound(
        CoreDy::zero(),
        e.mag_hi,
        rel,
        abs,
        e.max_abs_err,
        t.abs_tol,
        t.rel_tol,
    ) {
        return false;
    }
    assert(mma_num::spec_tolerance(e, t));
    proof {
        lemma_pointwise_tolerance(e, t);
    }
    true
}

// Registers hold snapshots, not names: overwriting a register cannot change the
// provenance of a previously formed address or value. Offsets are in elements.
#[derive(Clone, Copy)]
enum Term {
    Unknown,
    Thread,
    Cta,
    TileBase,
    Index,
    Pointer(u32),
    Bytes(u32),
    Address(u32, u32, u64),
    Input(u32, u64),
    Sum(u64),
    Scaled(u64),
    Bits(u32),
}

struct State {
    r: Vec<Term>,
    rd: Vec<Term>,
    f: Vec<Term>,
    stores: usize,
}

spec fn get(v: Vec<Term>, id: u32) -> Term {
    if id < v.len() {
        v@[id as int]
    } else {
        Term::Unknown
    }
}

fn read(v: &Vec<Term>, id: u32) -> (t: Term)
    returns
        get(*v, id),
{
    if (id as usize) < v.len() {
        v[id as usize]
    } else {
        Term::Unknown
    }
}

spec fn written(before: Vec<Term>, after: Vec<Term>, id: u32, t: Term) -> bool {
    id < before.len() && after@ == before@.update(id as int, t)
}

fn write(v: &mut Vec<Term>, id: u32, t: Term) -> (ok: bool)
    ensures
        ok ==> written(*old(v), *final(v), id, t),
{
    if id as usize >= v.len() {
        return false;
    }
    v.set(id as usize, t);
    true
}

spec fn f32_scale(bits: u32, scale: CoreDy) -> bool {
    let exp = bits / 8388608;
    let frac = bits % 8388608;
    let d = if exp == 0 {
        CoreDy { m: frac as i128, e: (-149) as i64 }
    } else {
        CoreDy { m: (8388608 + frac) as i128, e: (exp - 150) as i64 }
    };
    exp < 255 && rat_eq(dy_to_rat(d), dy_to_rat(scale))
}

fn scale_matches(bits: u32, scale: CoreDy) -> (ok: bool)
    ensures
        ok ==> f32_scale(bits, scale),
{
    let exp = bits / 8388608;
    let frac = bits % 8388608;
    let d = if exp == 0 {
        CoreDy { m: frac as i128, e: -149 }
    } else {
        CoreDy { m: (8388608 + frac) as i128, e: exp as i64 - 150 }
    };
    exp < 255 && dy_cmp(d, scale) == 0
}

spec fn value(st: State, op: F32Operand) -> Term {
    match op {
        F32Operand::Bits { bits } => Term::Bits(bits),
        F32Operand::Reg { reg } => get(st.f, reg.id),
    }
}

fn operand(st: &State, op: F32Operand) -> (v: Term)
    returns
        value(*st, op),
{
    match op {
        F32Operand::Bits { bits } => Term::Bits(bits),
        F32Operand::Reg { reg } => read(&st.f, reg.id),
    }
}

spec fn tensor(s: &CoreOpSpec, buf: u32, len: u32, bytes: u32) -> bool {
    match spec_sem::spec_find_buffer_spec(s, buf) {
        Some(b) => b.dims.len() == 1 && b.dims@[0] == DimExpr::Dim { dim_id: len } && ((b.dtype
            == DType::F32 && bytes == 4) || (b.dtype == DType::BF16 && bytes == 2)),
        None => false,
    }
}

fn tensor_matches(s: &CoreOpSpec, buf: u32, len: u32, bytes: u32) -> (ok: bool)
    ensures
        ok ==> tensor(s, buf, len, bytes),
{
    let Some(b) = spec_sem::find_buffer_spec(s, buf) else {
        return false;
    };
    b.dims.len() == 1 && matches!(b.dims[0], DimExpr::Dim { dim_id } if dim_id == len)
        && matches!((b.dtype, bytes), (DType::F32, 4) | (DType::BF16, 2))
}

spec fn read_input(s: &CoreOpSpec, addr: Term, width: u32, tile: u32, result: Term) -> bool {
    match (s.op, addr) {
        (
            CoreOpKind::ElementwiseScaleAdd { in_a_buf, in_b_buf, len_dim, .. },
            Term::Address(buf, bytes, offset),
        ) => bytes == width && offset < tile && (buf == in_a_buf || in_b_buf == Some(buf))
            && tensor(s, buf, len_dim, width) && result == Term::Input(buf, offset),
        _ => false,
    }
}

fn load(s: &CoreOpSpec, addr: Term, width: u32, tile: u32) -> (res: Option<Term>)
    ensures
        res is Some ==> read_input(s, addr, width, tile, res->Some_0),
{
    let CoreOpKind::ElementwiseScaleAdd { in_a_buf, in_b_buf, len_dim, .. } = s.op else {
        return None;
    };
    let Term::Address(buf, bytes, offset) = addr else {
        return None;
    };
    if bytes != width || offset >= tile as u64 || (buf != in_a_buf
        && !matches!(in_b_buf, Some(id) if id == buf)) || !tensor_matches(s, buf, len_dim, width) {
        return None;
    }
    Some(Term::Input(buf, offset))
}

spec fn valid_store(
    s: &CoreOpSpec,
    l: &CoreLaunch,
    axis: &AxisPartitionWitness,
    st: State,
    addr: Reg64,
    val: RegF32,
    width: u32,
) -> bool {
    match (s.op, get(st.rd, addr.id)) {
        (
            CoreOpKind::ElementwiseScaleAdd { out_buf, len_dim, out_cast, .. },
            Term::Address(buf, bytes, offset),
        ) => {
            &&& bytes == width && buf == out_buf && tensor(s, buf, len_dim, width)
            &&& (out_cast == Some(DType::BF16)) == (width == 2)
            &&& st.stores < axis.sub_tile_order.len()
            &&& offset == axis.sub_tile_order@[st.stores as int] * l.block[0]
            &&& get(st.f, val.id) == Term::Scaled(offset)
        },
        _ => false,
    }
}

fn store(
    s: &CoreOpSpec,
    l: &CoreLaunch,
    axis: &AxisPartitionWitness,
    st: &State,
    addr: Reg64,
    val: RegF32,
    width: u32,
) -> (ok: bool)
    ensures
        ok ==> valid_store(s, l, axis, *st, addr, val, width),
{
    let CoreOpKind::ElementwiseScaleAdd { out_buf, len_dim, out_cast, .. } = s.op else {
        return false;
    };
    let Term::Address(buf, bytes, offset) = read(&st.rd, addr.id) else {
        return false;
    };
    bytes == width && buf == out_buf && tensor_matches(s, buf, len_dim, width)
        && matches!(out_cast, Some(DType::BF16)) == (width == 2) && st.stores
        < axis.sub_tile_order.len() && (axis.sub_tile_order[st.stores] as u64).checked_mul(
        l.block[0] as u64,
    ) == Some(offset) && matches!(read(&st.f, val.id), Term::Scaled(i) if i == offset)
}

spec fn integer_step(st: State, inst: KernelInst, tile: u32, out: Vec<Term>) -> bool {
    match inst {
        KernelInst::ReadSpecial { dst_r, reg: SpecialReg::TidX } => written(
            st.r,
            out,
            dst_r.id,
            Term::Thread,
        ),
        KernelInst::ReadSpecial { dst_r, reg: SpecialReg::CtaIdX } => written(
            st.r,
            out,
            dst_r.id,
            Term::Cta,
        ),
        KernelInst::MadLoU32 { dst_r, a_r, b_u32: U32Operand::Imm { val }, c_r } => val == tile
            && get(st.r, a_r.id) == Term::Cta && get(st.r, c_r.id) == Term::Thread && written(
            st.r,
            out,
            dst_r.id,
            Term::Index,
        ),
        KernelInst::MulLoU32 { dst_r, lhs_r, rhs_u32: U32Operand::Imm { val } } => val == tile
            && get(st.r, lhs_r.id) == Term::Cta && written(st.r, out, dst_r.id, Term::TileBase),
        KernelInst::AddU32 { dst_r, lhs_r, rhs_u32: U32Operand::Reg { reg } } => get(st.r, lhs_r.id)
            == Term::TileBase && get(st.r, reg.id) == Term::Thread && written(
            st.r,
            out,
            dst_r.id,
            Term::Index,
        ),
        _ => false,
    }
}

spec fn address_step(l: &CoreLaunch, st: State, inst: KernelInst, out: Vec<Term>) -> bool {
    match inst {
        KernelInst::LoadParamU64 { dst_rd, param_id } => match spec_sem::spec_find_param_decl(
            l,
            param_id,
        ) {
            Some(CoreParamDecl { kind: CoreParamKind::Ptr { buf_id }, .. }) => written(
                st.rd,
                out,
                dst_rd.id,
                Term::Pointer(buf_id),
            ),
            _ => false,
        },
        KernelInst::MulWideU32 { dst_rd, lhs_r, rhs_u32: U32Operand::Imm { val } } => get(
            st.r,
            lhs_r.id,
        ) == Term::Index && (val == 2 || val == 4) && written(
            st.rd,
            out,
            dst_rd.id,
            Term::Bytes(val),
        ),
        KernelInst::AddU64 { dst_rd, lhs_rd, rhs_rd } => match (
            get(st.rd, lhs_rd.id),
            get(st.rd, rhs_rd.id),
        ) {
            (Term::Pointer(buf), Term::Bytes(width)) => written(
                st.rd,
                out,
                dst_rd.id,
                Term::Address(buf, width, 0),
            ),
            _ => false,
        },
        KernelInst::AddU64Imm { dst_rd, lhs_rd, imm64 } => match get(st.rd, lhs_rd.id) {
            Term::Address(buf, width, 0) => width > 0 && imm64 % (width as u64) == 0 && l.block[0]
                > 0 && (imm64 / (width as u64)) % (l.block[0] as u64) == 0 && written(
                st.rd,
                out,
                dst_rd.id,
                Term::Address(buf, width, (imm64 / (width as u64)) as u64),
            ),
            _ => false,
        },
        _ => false,
    }
}

spec fn float_step(s: &CoreOpSpec, st: State, inst: KernelInst, tile: u32, out: Vec<Term>) -> bool {
    match s.op {
        CoreOpKind::ElementwiseScaleAdd { in_a_buf, in_b_buf, scale, .. } => match inst {
            KernelInst::LdGlobalF32 { dst_f, addr_rd }
            | KernelInst::LdGlobalBf16ToF32 { dst_f, addr_rd, .. } => {
                let width: u32 = if inst is LdGlobalF32 {
                    4
                } else {
                    2
                };
                read_input(s, get(st.rd, addr_rd.id), width, tile, get(out, dst_f.id)) && written(
                    st.f,
                    out,
                    dst_f.id,
                    get(out, dst_f.id),
                )
            },
            KernelInst::MovF32 { dst_f, src_f32 } => value(st, src_f32) != Term::Unknown && written(
                st.f,
                out,
                dst_f.id,
                value(st, src_f32),
            ),
            KernelInst::AddF32 { dst_f, lhs_f, rhs_f32 } => match (
                get(st.f, lhs_f.id),
                value(st, rhs_f32),
            ) {
                (Term::Input(a, i), Term::Input(b, j)) => a == in_a_buf && Some(b) == in_b_buf && i
                    == j && written(st.f, out, dst_f.id, Term::Sum(i)),
                _ => false,
            },
            KernelInst::MulF32 { dst_f, lhs_f, rhs_f32 } => match value(st, rhs_f32) {
                Term::Bits(bits) => f32_scale(bits, scale) && match (
                    in_b_buf,
                    get(st.f, lhs_f.id),
                ) {
                    (None, Term::Input(a, i)) => a == in_a_buf && written(
                        st.f,
                        out,
                        dst_f.id,
                        Term::Scaled(i),
                    ),
                    (Some(_), Term::Sum(i)) => written(st.f, out, dst_f.id, Term::Scaled(i)),
                    _ => false,
                },
                _ => false,
            },
            _ => false,
        },
        _ => false,
    }
}

spec fn step(
    s: &CoreOpSpec,
    l: &CoreLaunch,
    axis: &AxisPartitionWitness,
    st: State,
    inst: KernelInst,
    out: State,
) -> bool {
    match inst {
        KernelInst::StGlobalF32 { addr_rd, val_f }
        | KernelInst::StGlobalF32AsBf16 { addr_rd, val_f, .. } => valid_store(
            s,
            l,
            axis,
            st,
            addr_rd,
            val_f,
            if inst is StGlobalF32 {
                4
            } else {
                2
            },
        ) && out.r == st.r && out.rd == st.rd && out.f == st.f && out.stores == st.stores + 1,
        _ => out.stores == st.stores && ((integer_step(st, inst, axis.tile_size, out.r) && out.rd
            == st.rd && out.f == st.f) || (address_step(l, st, inst, out.rd) && out.r == st.r
            && out.f == st.f) || (float_step(s, st, inst, axis.tile_size, out.f) && out.r == st.r
            && out.rd == st.rd)),
    }
}

fn advance(
    s: &CoreOpSpec,
    l: &CoreLaunch,
    axis: &AxisPartitionWitness,
    st: &mut State,
    inst: &KernelInst,
    site: u32,
) -> (res: Result<(), CheckRejection>)
    ensures
        res is Ok ==> step(s, l, axis, *old(st), *inst, *final(st)),
{
    let mismatch = reject(
        RejectVerdict::Fail,
        CheckDomain::Functional,
        site,
        RejectCode::OutputValueMismatch,
    );
    let unsupported = reject(
        RejectVerdict::Inconclusive,
        CheckDomain::Functional,
        site,
        RejectCode::UnsupportedInstructionPattern,
    );
    let CoreOpKind::ElementwiseScaleAdd { in_a_buf, in_b_buf, scale, .. } = s.op else {
        return Err(mismatch);
    };
    let tile = axis.tile_size;
    let ok = match *inst {
        KernelInst::ReadSpecial { dst_r, reg: SpecialReg::TidX } => write(
            &mut st.r,
            dst_r.id,
            Term::Thread,
        ),
        KernelInst::ReadSpecial { dst_r, reg: SpecialReg::CtaIdX } => write(
            &mut st.r,
            dst_r.id,
            Term::Cta,
        ),
        KernelInst::MadLoU32 { dst_r, a_r, b_u32: U32Operand::Imm { val }, c_r } => val == tile
            && matches!(read(&st.r, a_r.id), Term::Cta)
            && matches!(read(&st.r, c_r.id), Term::Thread) && write(
            &mut st.r,
            dst_r.id,
            Term::Index,
        ),
        KernelInst::MulLoU32 { dst_r, lhs_r, rhs_u32: U32Operand::Imm { val } } => val == tile
            && matches!(read(&st.r, lhs_r.id), Term::Cta) && write(
            &mut st.r,
            dst_r.id,
            Term::TileBase,
        ),
        KernelInst::AddU32 {
            dst_r,
            lhs_r,
            rhs_u32: U32Operand::Reg { reg },
        } => matches!(read(&st.r, lhs_r.id), Term::TileBase)
            && matches!(read(&st.r, reg.id), Term::Thread) && write(
            &mut st.r,
            dst_r.id,
            Term::Index,
        ),
        KernelInst::LoadParamU64 { dst_rd, param_id } => {
            let Some(p) = spec_sem::find_param_decl(l, param_id) else {
                return Err(mismatch);
            };
            let CoreParamKind::Ptr { buf_id } = p.kind else {
                return Err(mismatch);
            };
            write(&mut st.rd, dst_rd.id, Term::Pointer(buf_id))
        },
        KernelInst::MulWideU32 {
            dst_rd,
            lhs_r,
            rhs_u32: U32Operand::Imm { val },
        } => matches!(read(&st.r, lhs_r.id), Term::Index) && (val == 2 || val == 4) && write(
            &mut st.rd,
            dst_rd.id,
            Term::Bytes(val),
        ),
        KernelInst::AddU64 { dst_rd, lhs_rd, rhs_rd } => {
            let (Term::Pointer(buf), Term::Bytes(width)) = (
                read(&st.rd, lhs_rd.id),
                read(&st.rd, rhs_rd.id),
            ) else {
                return Err(mismatch);
            };
            write(&mut st.rd, dst_rd.id, Term::Address(buf, width, 0))
        },
        KernelInst::AddU64Imm { dst_rd, lhs_rd, imm64 } => {
            let Term::Address(buf, width, 0) = read(&st.rd, lhs_rd.id) else {
                return Err(mismatch);
            };
            if width == 0 || imm64 % width as u64 != 0 || l.block[0] == 0 {
                return Err(mismatch);
            }
            let offset = imm64 / width as u64;
            offset % l.block[0] as u64 == 0 && write(
                &mut st.rd,
                dst_rd.id,
                Term::Address(buf, width, offset),
            )
        },
        KernelInst::LdGlobalF32 { dst_f, addr_rd }
        | KernelInst::LdGlobalBf16ToF32 { dst_f, addr_rd, .. } => {
            let width = if matches!(inst, KernelInst::LdGlobalF32 { .. }) {
                4
            } else {
                2
            };
            let Some(t) = load(s, read(&st.rd, addr_rd.id), width, tile) else {
                return Err(mismatch);
            };
            write(&mut st.f, dst_f.id, t)
        },
        KernelInst::MovF32 { dst_f, src_f32 } => {
            let t = operand(st, src_f32);
            !matches!(t, Term::Unknown) && write(&mut st.f, dst_f.id, t)
        },
        KernelInst::AddF32 { dst_f, lhs_f, rhs_f32 } => {
            let (Term::Input(a, i), Term::Input(b, j)) = (
                read(&st.f, lhs_f.id),
                operand(st, rhs_f32),
            ) else {
                return Err(mismatch);
            };
            a == in_a_buf && matches!(in_b_buf, Some(id) if id == b) && i == j && write(
                &mut st.f,
                dst_f.id,
                Term::Sum(i),
            )
        },
        KernelInst::MulF32 { dst_f, lhs_f, rhs_f32 } => {
            let Term::Bits(bits) = operand(st, rhs_f32) else {
                return Err(unsupported);
            };
            // The scale decoder and error envelope support only finite nonnegative constants.
            if scale.m < 0 || bits >= 0x7f800000 {
                return Err(unsupported);
            }
            let offset = match (in_b_buf, read(&st.f, lhs_f.id)) {
                (None, Term::Input(a, i)) if a == in_a_buf => i,
                (Some(_), Term::Sum(i)) => i,
                _ => return Err(mismatch),
            };
            scale_matches(bits, scale) && write(&mut st.f, dst_f.id, Term::Scaled(offset))
        },
        KernelInst::StGlobalF32 { addr_rd, val_f }
        | KernelInst::StGlobalF32AsBf16 { addr_rd, val_f, .. } => {
            let width = if matches!(inst, KernelInst::StGlobalF32 { .. }) {
                4
            } else {
                2
            };
            if !store(s, l, axis, st, addr_rd, val_f, width) || st.stores == usize::MAX {
                return Err(mismatch);
            }
            st.stores += 1;
            true
        },
        _ => return Err(unsupported),
    };
    if ok {
        Ok(())
    } else {
        Err(mismatch)
    }
}

spec fn empty(v: Vec<Term>) -> bool {
    forall|i: int| 0 <= i < v.len() ==> #[trigger] v@[i] == Term::Unknown
}

fn registers(count: u32) -> (out: Vec<Term>)
    ensures
        empty(out),
{
    let mut regs = Vec::new();
    while regs.len() < count as usize
        invariant
            empty(regs),
        decreases count - regs.len(),
    {
        regs.push(Term::Unknown);
    }
    regs
}

spec fn trace(
    s: &CoreOpSpec,
    l: &CoreLaunch,
    axis: &AxisPartitionWitness,
    p: &KernelProgram,
    n: nat,
    st: State,
) -> bool
    decreases n,
{
    if n == 0 {
        st.stores == 0 && empty(st.r) && empty(st.rd) && empty(st.f)
    } else {
        n <= p.body.len() && match p.body@[n - 1] {
            KernelStmt::Inst { inst, .. } => exists|prev: State| #[trigger]
                step(s, l, axis, prev, inst, st) && trace(s, l, axis, p, (n - 1) as nat, prev),
            _ => false,
        }
    }
}

pub closed spec fn spec_elementwise_path(
    s: CoreOpSpec,
    l: CoreLaunch,
    p: KernelProgram,
    w: ElementwiseWitness,
) -> bool {
    &&& w.partition.axes.len() == 1 && w.items_per_thread > 0
    &&& l.block[0] > 0 && l.block[1] == 1 && l.block[2] == 1
    &&& {
        let axis = w.partition.axes@[0];
        &&& axis.cta_axis == Some(0u8) && !axis.reversed_cta
        &&& axis.tile_size == l.block[0] * w.items_per_thread && axis.sub_tiles
            == w.items_per_thread
        &&& exists|st: State| #[trigger]
            trace(&s, &l, &axis, &p, p.body@.len(), st) && st.stores == w.items_per_thread
    }
}

fn check_path(s: &CoreOpSpec, l: &CoreLaunch, p: &KernelProgram, w: &ElementwiseWitness) -> (res:
    Result<(), CheckRejection>)
    ensures
        res is Ok ==> spec_elementwise_path(*s, *l, *p, *w),
{
    let mismatch = reject(
        RejectVerdict::Fail,
        CheckDomain::Functional,
        0,
        RejectCode::WitnessMismatch,
    );
    if w.partition.axes.len() != 1 || w.items_per_thread == 0 || l.block[0] == 0 || l.block[1] != 1
        || l.block[2] != 1 {
        return Err(mismatch);
    }
    let axis = &w.partition.axes[0];
    if !matches!(axis.cta_axis, Some(0)) || axis.reversed_cta || axis.sub_tiles
        != w.items_per_thread || l.block[0].checked_mul(w.items_per_thread) != Some(
        axis.tile_size,
    ) {
        return Err(mismatch);
    }
    let mut env = sym_int::sym_env_new(p.reg_r_count, p.reg_rd_count, p.reg_p_count);
    let mut st = State {
        r: registers(p.reg_r_count),
        rd: registers(p.reg_rd_count),
        f: registers(p.reg_f_count),
        stores: 0,
    };
    let mut i = 0;
    while i < p.body.len()
        invariant
            i <= p.body.len(),
            trace(s, l, axis, p, i as nat, st),
            forall|e: sym_int::IntEvalEnv|
                sym_int::launch_valuation(e, *l, *s) ==> #[trigger] sym_int::spec_env_sound(env, e),
        decreases p.body.len() - i,
    {
        let (site, inst) = match &p.body[i] {
            KernelStmt::Inst { site_id, inst } => (*site_id, inst),
            KernelStmt::If { site_id, .. } | KernelStmt::WhileLtU32 { site_id, .. } => return Err(
                reject(
                    RejectVerdict::Inconclusive,
                    CheckDomain::Functional,
                    *site_id,
                    RejectCode::UnsupportedInstructionPattern,
                ),
            ),
        };
        sym_int::step_int_inst(&mut env, inst, l, s)?;
        let ghost prev = st;
        advance(s, l, axis, &mut st, inst, site)?;
        assert(step(s, l, axis, prev, *inst, st));
        assert(trace(s, l, axis, p, (i + 1) as nat, st));
        i += 1;
    }
    if st.stores != w.items_per_thread as usize {
        return Err(
            reject(
                RejectVerdict::Fail,
                CheckDomain::Functional,
                0,
                RejectCode::OutputCoverageIncomplete,
            ),
        );
    }
    Ok(())
}

pub open spec fn spec_elementwise_checked(
    s: CoreOpSpec,
    l: CoreLaunch,
    p: KernelProgram,
    ax: HwNumericProfile,
    w: ElementwiseWitness,
    e: CoreErrorEnvelope,
) -> bool {
    &&& spec_elementwise_path(s, l, p, w)
    &&& env_wf(e) && scale_envelope(&s, ax, e) && tolerance_met(&s, e)
}

fn check_elementwise_value_and_numerics(
    s: &CoreOpSpec,
    l: &CoreLaunch,
    ax: &HwNumericProfile,
    p: &KernelProgram,
    w: &ElementwiseWitness,
) -> (res: Result<CoreErrorEnvelope, CheckRejection>)
    ensures
        res is Ok ==> spec_elementwise_checked(*s, *l, *p, *ax, *w, res->Ok_0),
        res is Ok && s.require_finite ==> mma_num::spec_finite(res->Ok_0, ax.f32_max_finite),
{
    check_path(s, l, p, w)?;
    let e = check_scale(s, ax).ok_or(
        reject(
            RejectVerdict::Inconclusive,
            CheckDomain::Numerics,
            0,
            RejectCode::OutputNotProvablyFinite,
        ),
    )?;
    if !check_tolerance(s, e) {
        return Err(
            reject(
                RejectVerdict::Inconclusive,
                CheckDomain::Numerics,
                0,
                RejectCode::ErrorExceedsTolerance,
            ),
        );
    }
    Ok(e)
}

// FNV-1a over little-endian structural metadata. This is a stable identifier,
// not a substitute for the evidence required to issue a capability.
fn hash_word(mut hash: u64, mut word: u64) -> u64 {
    let mut i = 0;
    while i < 8
        decreases 8 - i,
    {
        hash = (hash ^ (word & 255)).wrapping_mul(0x100000001b3);
        word >>= 8;
        i += 1;
    }
    hash
}

fn hash_words(mut h: u64, words: &[u64]) -> u64 {
    let mut i = 0;
    while i < words.len()
        decreases words.len() - i,
    {
        h = hash_word(h, words[i]);
        i += 1;
    }
    h
}

fn hash_name(mut h: u64, name: &Vec<u8>) -> u64 {
    h = hash_word(h, name.len() as u64);
    let mut i = 0;
    while i < name.len()
        decreases name.len() - i,
    {
        h = (h ^ name[i] as u64).wrapping_mul(0x100000001b3);
        i += 1;
    }
    h
}

fn hash_u32s(mut h: u64, values: &Vec<u32>) -> u64 {
    h = hash_word(h, values.len() as u64);
    let mut i = 0;
    while i < values.len()
        decreases values.len() - i,
    {
        h = hash_word(h, values[i] as u64);
        i += 1;
    }
    h
}

fn hash_r_regs(mut h: u64, regs: &[Reg32]) -> u64 {
    h = hash_word(h, regs.len() as u64);
    let mut i = 0;
    while i < regs.len()
        decreases regs.len() - i,
    {
        h = hash_word(h, regs[i].id as u64);
        i += 1;
    }
    h
}

fn hash_f_regs(mut h: u64, regs: &[RegF32]) -> u64 {
    h = hash_word(h, regs.len() as u64);
    let mut i = 0;
    while i < regs.len()
        decreases regs.len() - i,
    {
        h = hash_word(h, regs[i].id as u64);
        i += 1;
    }
    h
}

// A register id occupies the low 32 bits. A separate tag distinguishes literals and symbols.
fn u32_operand_word(op: U32Operand) -> u64 {
    match op {
        U32Operand::Reg { reg } => reg.id as u64,
        U32Operand::Imm { val } => 0x100000000 + val as u64,
    }
}

fn f32_operand_word(op: F32Operand) -> u64 {
    match op {
        F32Operand::Reg { reg } => reg.id as u64,
        F32Operand::Bits { bits } => 0x100000000 + bits as u64,
    }
}

fn parity_word(op: ParityOperand) -> u64 {
    match op {
        ParityOperand::Reg { reg } => reg.id as u64,
        ParityOperand::Imm { val } => 0x100000000 + val as u64,
    }
}

fn mbar_word(target: MbarTarget) -> u64 {
    match target {
        MbarTarget::AddrReg { addr } => addr.id as u64,
        MbarTarget::StaticRegion { region_id } => 0x100000000 + region_id as u64,
    }
}

fn cmp_word(op: CmpOp) -> u64 {
    match op {
        CmpOp::Eq => 0,
        CmpOp::Ne => 1,
        CmpOp::Lt => 2,
        CmpOp::Le => 3,
        CmpOp::Gt => 4,
        CmpOp::Ge => 5,
    }
}

fn special_word(reg: SpecialReg) -> u64 {
    match reg {
        SpecialReg::TidX => 0,
        SpecialReg::TidY => 1,
        SpecialReg::TidZ => 2,
        SpecialReg::LaneId => 3,
        SpecialReg::CtaIdX => 4,
        SpecialReg::CtaIdY => 5,
        SpecialReg::CtaIdZ => 6,
        SpecialReg::NCtaIdX => 7,
        SpecialReg::NCtaIdY => 8,
        SpecialReg::NCtaIdZ => 9,
    }
}

// Stable opcode tags, followed by scalar operands and then length-prefixed register lists.
// Match every field so extending an instruction also requires updating its encoding.
fn hash_inst(h: u64, inst: &KernelInst) -> u64 {
    match inst {
        KernelInst::LoadParamU32 { dst_r, param_id } => hash_words(
            h,
            &[1, dst_r.id as u64, *param_id as u64],
        ),
        KernelInst::LoadParamU64 { dst_rd, param_id } => hash_words(
            h,
            &[2, dst_rd.id as u64, *param_id as u64],
        ),
        KernelInst::LoadParamTensorMap { dst_rd, param_id } => hash_words(
            h,
            &[3, dst_rd.id as u64, *param_id as u64],
        ),
        KernelInst::ReadSpecial { dst_r, reg } => hash_words(
            h,
            &[4, dst_r.id as u64, special_word(*reg)],
        ),
        KernelInst::MovU32 { dst_r, src_u32 } => hash_words(
            h,
            &[5, dst_r.id as u64, u32_operand_word(*src_u32)],
        ),
        KernelInst::MovF32 { dst_f, src_f32 } => hash_words(
            h,
            &[6, dst_f.id as u64, f32_operand_word(*src_f32)],
        ),
        KernelInst::SmemBase { dst_r, region_id } => hash_words(
            h,
            &[7, dst_r.id as u64, *region_id as u64],
        ),
        KernelInst::AddU32 { dst_r, lhs_r, rhs_u32 } => hash_words(
            h,
            &[8, dst_r.id as u64, lhs_r.id as u64, u32_operand_word(*rhs_u32)],
        ),
        KernelInst::SubU32 { dst_r, lhs_r, rhs_u32 } => hash_words(
            h,
            &[9, dst_r.id as u64, lhs_r.id as u64, u32_operand_word(*rhs_u32)],
        ),
        KernelInst::MulLoU32 { dst_r, lhs_r, rhs_u32 } => hash_words(
            h,
            &[10, dst_r.id as u64, lhs_r.id as u64, u32_operand_word(*rhs_u32)],
        ),
        KernelInst::MadLoU32 { dst_r, a_r, b_u32, c_r } => hash_words(
            h,
            &[11, dst_r.id as u64, a_r.id as u64, u32_operand_word(*b_u32), c_r.id as u64],
        ),
        KernelInst::MinU32 { dst_r, lhs_r, rhs_r } => hash_words(
            h,
            &[12, dst_r.id as u64, lhs_r.id as u64, rhs_r.id as u64],
        ),
        KernelInst::ShlB32 { dst_r, src_r, shift } => hash_words(
            h,
            &[14, dst_r.id as u64, src_r.id as u64, *shift as u64],
        ),
        KernelInst::ShrU32 { dst_r, src_r, shift } => hash_words(
            h,
            &[15, dst_r.id as u64, src_r.id as u64, *shift as u64],
        ),
        KernelInst::AndB32 { dst_r, src_r, mask } => hash_words(
            h,
            &[16, dst_r.id as u64, src_r.id as u64, *mask as u64],
        ),
        KernelInst::XorB32 { dst_r, lhs_r, rhs_u32 } => hash_words(
            h,
            &[17, dst_r.id as u64, lhs_r.id as u64, u32_operand_word(*rhs_u32)],
        ),
        KernelInst::SelpU32 { dst_r, a_u32, b_u32, pred } => hash_words(
            h,
            &[
                18,
                dst_r.id as u64,
                u32_operand_word(*a_u32),
                u32_operand_word(*b_u32),
                pred.id as u64,
            ],
        ),
        KernelInst::CvtU64U32 { dst_rd, src_r } => hash_words(
            h,
            &[19, dst_rd.id as u64, src_r.id as u64],
        ),
        KernelInst::OrB64Imm { dst_rd, src_rd, imm64 } => hash_words(
            h,
            &[20, dst_rd.id as u64, src_rd.id as u64, *imm64],
        ),
        KernelInst::AddU64 { dst_rd, lhs_rd, rhs_rd } => hash_words(
            h,
            &[21, dst_rd.id as u64, lhs_rd.id as u64, rhs_rd.id as u64],
        ),
        KernelInst::AddU64Imm { dst_rd, lhs_rd, imm64 } => hash_words(
            h,
            &[22, dst_rd.id as u64, lhs_rd.id as u64, *imm64],
        ),
        KernelInst::MulWideU32 { dst_rd, lhs_r, rhs_u32 } => hash_words(
            h,
            &[23, dst_rd.id as u64, lhs_r.id as u64, u32_operand_word(*rhs_u32)],
        ),
        KernelInst::SetpU32 { dst_p, op, lhs_r, rhs_u32 } => hash_words(
            h,
            &[24, dst_p.id as u64, cmp_word(*op), lhs_r.id as u64, u32_operand_word(*rhs_u32)],
        ),
        KernelInst::AddF32 { dst_f, lhs_f, rhs_f32 } => hash_words(
            h,
            &[29, dst_f.id as u64, lhs_f.id as u64, f32_operand_word(*rhs_f32)],
        ),
        KernelInst::SubF32 { dst_f, lhs_f, rhs_f } => hash_words(
            h,
            &[30, dst_f.id as u64, lhs_f.id as u64, rhs_f.id as u64],
        ),
        KernelInst::MulF32 { dst_f, lhs_f, rhs_f32 } => hash_words(
            h,
            &[31, dst_f.id as u64, lhs_f.id as u64, f32_operand_word(*rhs_f32)],
        ),
        KernelInst::FmaRnF32 { dst_f, a_f, b_f, c_f } => hash_words(
            h,
            &[32, dst_f.id as u64, a_f.id as u64, b_f.id as u64, c_f.id as u64],
        ),
        KernelInst::MaxF32 { dst_f, lhs_f, rhs_f } => hash_words(
            h,
            &[33, dst_f.id as u64, lhs_f.id as u64, rhs_f.id as u64],
        ),
        KernelInst::SelpF32 { dst_f, a_f32, b_f, pred } => hash_words(
            h,
            &[35, dst_f.id as u64, f32_operand_word(*a_f32), b_f.id as u64, pred.id as u64],
        ),
        KernelInst::Ex2ApproxF32 { dst_f, src_f, ftz } => hash_words(
            h,
            &[36, dst_f.id as u64, src_f.id as u64, *ftz as u64],
        ),
        KernelInst::RcpApproxFtzF32 { dst_f, src_f } => hash_words(
            h,
            &[37, dst_f.id as u64, src_f.id as u64],
        ),
        KernelInst::CvtRnBf16x2F32 { dst_r, hi_f, lo_f } => hash_words(
            h,
            &[38, dst_r.id as u64, hi_f.id as u64, lo_f.id as u64],
        ),
        KernelInst::ShflSyncBflyF32 { dst_f, src_f, offset, clamp, membermask } => hash_words(
            h,
            &[
                39,
                dst_f.id as u64,
                src_f.id as u64,
                *offset as u64,
                *clamp as u64,
                *membermask as u64,
            ],
        ),
        KernelInst::LdGlobalF32 { dst_f, addr_rd } => hash_words(
            h,
            &[40, dst_f.id as u64, addr_rd.id as u64],
        ),
        KernelInst::StGlobalF32 { addr_rd, val_f } => hash_words(
            h,
            &[41, addr_rd.id as u64, val_f.id as u64],
        ),
        KernelInst::LdGlobalBf16ToF32 { dst_f, tmp_h, addr_rd } => hash_words(
            h,
            &[42, dst_f.id as u64, tmp_h.id as u64, addr_rd.id as u64],
        ),
        KernelInst::StGlobalF32AsBf16 { addr_rd, tmp_h, val_f } => hash_words(
            h,
            &[43, addr_rd.id as u64, tmp_h.id as u64, val_f.id as u64],
        ),
        KernelInst::LdMatrixX4B16 { dst_r4, addr_r, trans } => {
            let h = hash_words(h, &[47, addr_r.id as u64, *trans as u64]);
            hash_r_regs(h, dst_r4.as_slice())
        },
        KernelInst::StMatrixX4B16 { addr_r, vals_r4, trans } => {
            let h = hash_words(h, &[49, addr_r.id as u64, *trans as u64]);
            hash_r_regs(h, vals_r4.as_slice())
        },
        KernelInst::TmaLoadG2S { map_id, desc_rd, dst_smem, coords, mbar } => {
            let h = hash_words(
                h,
                &[50, *map_id as u64, desc_rd.id as u64, dst_smem.id as u64, mbar_word(*mbar)],
            );
            hash_r_regs(h, coords.as_slice())
        },
        KernelInst::TmaStoreS2G { map_id, desc_rd, coords, src_smem } => {
            let h = hash_words(h, &[51, *map_id as u64, desc_rd.id as u64, src_smem.id as u64]);
            hash_r_regs(h, coords.as_slice())
        },
        KernelInst::BulkCommitGroup => hash_word(h, 52),
        KernelInst::BulkWaitGroup { max_pending, read_only } => hash_words(
            h,
            &[53, *max_pending as u64, *read_only as u64],
        ),
        KernelInst::FenceProxyAsyncSharedCta => hash_word(h, 54),
        KernelInst::BarSync => hash_word(h, 55),
        KernelInst::MbarrierInit { target, expected_arrivals } => hash_words(
            h,
            &[57, mbar_word(*target), *expected_arrivals as u64],
        ),
        KernelInst::FenceMbarrierInitReleaseCluster => hash_word(h, 58),
        KernelInst::MbarrierArriveExpectTx { target, tx_bytes } => hash_words(
            h,
            &[59, mbar_word(*target), *tx_bytes as u64],
        ),
        KernelInst::MbarrierArrive { target } => hash_words(h, &[60, mbar_word(*target)]),
        KernelInst::MbarrierWaitParity { target, parity, pred } => hash_words(
            h,
            &[61, mbar_word(*target), parity_word(*parity), pred.id as u64],
        ),
        KernelInst::SetMaxNReg { regs, is_inc } => hash_words(
            h,
            &[62, *regs as u64, *is_inc as u64],
        ),
        KernelInst::MmaSyncBf16M16N8K16 { d_f4, a_r4, b_r2, c_f4 } => {
            let h = hash_word(h, 64);
            let h = hash_f_regs(h, d_f4.as_slice());
            let h = hash_r_regs(h, a_r4.as_slice());
            let h = hash_r_regs(h, b_r2.as_slice());
            hash_f_regs(h, c_f4.as_slice())
        },
        KernelInst::WgmmaFence => hash_word(h, 65),
        KernelInst::WgmmaMmaAsyncSsBf16 {
            d_regs,
            desc_a,
            desc_b,
            n_dim,
            scale_d,
            trans_a,
            trans_b,
        } => {
            let h = hash_words(
                h,
                &[
                    66,
                    desc_a.id as u64,
                    desc_b.id as u64,
                    *n_dim as u64,
                    *scale_d as u64,
                    *trans_a as u64,
                    *trans_b as u64,
                ],
            );
            hash_f_regs(h, d_regs.as_slice())
        },
        KernelInst::WgmmaMmaAsyncRsBf16 { d_regs, a_r4, desc_b, n_dim, scale_d, trans_b } => {
            let h = hash_words(
                h,
                &[67, desc_b.id as u64, *n_dim as u64, *scale_d as u64, *trans_b as u64],
            );
            let h = hash_f_regs(h, d_regs.as_slice());
            hash_r_regs(h, a_r4.as_slice())
        },
        KernelInst::WgmmaCommitGroup => hash_word(h, 68),
        KernelInst::WgmmaWaitGroup { max_pending } => hash_words(h, &[69, *max_pending as u64]),
    }
}

fn hash_body(mut h: u64, body: &Vec<KernelStmt>) -> u64
    decreases *body,
{
    h = hash_word(h, body.len() as u64);
    let mut i = 0;
    while i < body.len()
        decreases body.len() - i,
    {
        h =
        match &body[i] {
            KernelStmt::Inst { site_id, inst } => hash_inst(hash_word(h, *site_id as u64), inst),
            KernelStmt::If { site_id, cond, then_body, else_body } => {
                let h = hash_words(h, &[0x100000000 + *site_id as u64, cond.id as u64]);
                hash_body(hash_body(h, then_body), else_body)
            },
            KernelStmt::WhileLtU32 {
                site_id,
                iv,
                limit,
                step,
                cond_pred,
                loop_state_u32,
                loop_state_f32,
                body: inner,
            } => {
                let h = hash_words(
                    h,
                    &[
                        0x200000000 + *site_id as u64,
                        iv.id as u64,
                        limit.id as u64,
                        *step as u64,
                        cond_pred.id as u64,
                    ],
                );
                let h = hash_r_regs(h, loop_state_u32.as_slice());
                let h = hash_f_regs(h, loop_state_f32.as_slice());
                hash_body(h, inner)
            },
        };
        i += 1;
    }
    h
}

fn dtype_word(t: Option<DType>) -> u64 {
    match t {
        None => 0,
        Some(DType::F16) => 1,
        Some(DType::BF16) => 2,
        Some(DType::F32) => 3,
    }
}

fn optional_u32_word(x: Option<u32>) -> u64 {
    match x {
        None => 0x100000000,
        Some(n) => n as u64,
    }
}

fn hash_dy(h: u64, d: CoreDy) -> u64 {
    hash_words(h, &[d.m as u64, (d.m >> 64) as u64, d.e as u64])
}

fn hash_dim(h: u64, dim: DimExpr) -> u64 {
    match dim {
        DimExpr::Const { val } => hash_words(h, &[0, val]),
        DimExpr::Dim { dim_id } => hash_words(h, &[1, dim_id as u64]),
        DimExpr::DivConst { dim_id, divisor } => hash_words(h, &[2, dim_id as u64, divisor]),
        DimExpr::CdivConst { dim_id, divisor } => hash_words(h, &[3, dim_id as u64, divisor]),
    }
}

fn hash_op(h: u64, op: CoreOpKind) -> u64 {
    match op {
        CoreOpKind::Contract {
            lhs_buf,
            rhs_buf,
            out_buf,
            m_dim,
            n_dim,
            k_dim,
            transpose_rhs,
            out_cast,
        } => hash_words(
            h,
            &[
                1,
                lhs_buf as u64,
                rhs_buf as u64,
                out_buf as u64,
                m_dim as u64,
                n_dim as u64,
                k_dim as u64,
                transpose_rhs as u64,
                dtype_word(out_cast),
            ],
        ),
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
            scale,
            causal,
            out_cast,
        } => {
            let h = hash_words(
                h,
                &[
                    2,
                    q_buf as u64,
                    k_buf as u64,
                    v_buf as u64,
                    out_buf as u64,
                    batch_dim as u64,
                    h_q_dim as u64,
                    gqa_group as u64,
                    seq_dim as u64,
                    head_dim as u64,
                    causal as u64,
                    dtype_word(out_cast),
                ],
            );
            hash_dy(h, scale)
        },
        CoreOpKind::ElementwiseScaleAdd {
            in_a_buf,
            in_b_buf,
            out_buf,
            len_dim,
            scale,
            out_cast,
        } => {
            let h = hash_words(
                h,
                &[
                    3,
                    in_a_buf as u64,
                    optional_u32_word(in_b_buf),
                    out_buf as u64,
                    len_dim as u64,
                    dtype_word(out_cast),
                ],
            );
            hash_dy(h, scale)
        },
    }
}

fn hash_buffer(mut h: u64, b: &CoreBufferSpec) -> u64 {
    h =
    hash_words(
        h,
        &[b.buf_id as u64, dtype_word(Some(b.dtype)), b.writable as u64, b.dims.len() as u64],
    );
    let mut i = 0;
    while i < b.dims.len()
        decreases b.dims.len() - i,
    {
        h = hash_dim(h, b.dims[i]);
        i += 1;
    }
    h = hash_word(h, b.value_range.is_some() as u64);
    if let Some(r) = b.value_range {
        h = hash_dy(hash_dy(h, r.lo), r.hi);
    }
    h = hash_word(h, b.tolerance.is_some() as u64);
    if let Some(t) = b.tolerance {
        h = hash_dy(hash_dy(h, t.abs_tol), t.rel_tol);
        h = hash_word(h, t.scale_by_magnitude as u64);
    }
    h
}

fn hash_spec(s: &CoreOpSpec) -> u64 {
    let mut h = hash_op(0xcbf29ce484222325, s.op);
    h =
    hash_words(
        h,
        &[dtype_word(Some(s.min_acc_dtype)), s.require_finite as u64, s.dims.len() as u64],
    );
    let mut i = 0;
    while i < s.dims.len()
        decreases s.dims.len() - i,
    {
        let d = s.dims[i];
        h = hash_words(h, &[d.dim_id as u64, d.min, d.max, d.multiple_of]);
        i += 1;
    }
    h = hash_word(h, s.buffers.len() as u64);
    let mut i = 0;
    while i < s.buffers.len()
        decreases s.buffers.len() - i,
    {
        h = hash_buffer(h, &s.buffers[i]);
        i += 1;
    }
    h
}

fn hash_launch(mut h: u64, l: &CoreLaunch) -> u64 {
    let arch = match l.target_arch {
        TargetArch::Sm90 => 90,
        TargetArch::Sm90a => 91,
        TargetArch::Sm120 => 120,
        TargetArch::Sm120a => 121,
    };
    h = hash_name(h, &l.entry_name);
    h = hash_words(h, &[arch, l.block[0] as u64, l.block[1] as u64, l.block[2] as u64]);
    h = hash_dim(hash_dim(hash_dim(h, l.grid[0]), l.grid[1]), l.grid[2]);
    h =
    hash_words(
        h,
        &[
            l.static_smem_bytes as u64,
            l.dynamic_smem_bytes as u64,
            l.max_smem_limit as u64,
            optional_u32_word(l.maxnreg),
            l.params.len() as u64,
        ],
    );
    let mut i = 0;
    while i < l.params.len()
        decreases l.params.len() - i,
    {
        let p = &l.params[i];
        h = hash_name(hash_word(h, p.param_id as u64), &p.name);
        h =
        match p.kind {
            CoreParamKind::Ptr { buf_id } => hash_words(h, &[0, buf_id as u64]),
            CoreParamKind::ScalarDim { dim_id } => hash_words(h, &[1, dim_id as u64]),
            CoreParamKind::TensorMap { map_id } => hash_words(h, &[2, map_id as u64]),
        };
        i += 1;
    }
    h = hash_word(h, l.tensor_maps.len() as u64);
    let mut i = 0;
    while i < l.tensor_maps.len()
        decreases l.tensor_maps.len() - i,
    {
        let m = &l.tensor_maps[i];
        let swizzle = match m.swizzle {
            SwizzleKind::Linear => 0,
            SwizzleKind::Pad16B => 1,
            SwizzleKind::Xor32B => 2,
            SwizzleKind::Xor64B => 3,
            SwizzleKind::Xor128B => 4,
        };
        h = hash_words(h, &[m.map_id as u64, m.buf_id as u64, swizzle, m.oob_zero as u64]);
        h = hash_u32s(hash_u32s(h, &m.box_dims), &m.elem_strides);
        i += 1;
    }
    h = hash_word(h, l.shared_regions.len() as u64);
    let mut i = 0;
    while i < l.shared_regions.len()
        decreases l.shared_regions.len() - i,
    {
        let r = &l.shared_regions[i];
        let kind = match r.elem_kind {
            SharedElemKind::B8 => 0,
            SharedElemKind::B64 => 1,
            SharedElemKind::F32 => 2,
            SharedElemKind::U32 => 3,
        };
        h = hash_name(h, &r.name);
        h =
        hash_words(
            h,
            &[
                r.region_id as u64,
                r.align_bytes as u64,
                r.elem_bytes as u64,
                r.count as u64,
                r.is_extern as u64,
                kind,
            ],
        );
        i += 1;
    }
    h
}

fn proof_digest(s: &CoreOpSpec, l: &CoreLaunch, p: &KernelProgram) -> u64 {
    let h = hash_launch(hash_spec(s), l);
    let h = hash_words(
        h,
        &[
            p.reg_p_count as u64,
            p.reg_h_count as u64,
            p.reg_r_count as u64,
            p.reg_rd_count as u64,
            p.reg_f_count as u64,
        ],
    );
    hash_body(h, &p.body)
}

// The dyadic maximum used in the executable comparison is rationally equal to the
// mathematical maximum, but need not have the same numerator and denominator.
proof fn lemma_finite_envelope(e: CoreErrorEnvelope, hw: HwNumericProfile)
    requires
        env_wf(e),
        mma_num::spec_finite(e, hw.f32_max_finite),
    ensures
        machine::spec_envelope_finite(e, hw),
{
    broadcast use {group_rat_wf, group_dy_wf};

    let ideal = rat_max(rat_abs(dy_to_rat(e.ideal_lo)), rat_abs(dy_to_rat(e.ideal_hi)));
    let err = dy_to_rat(e.max_abs_err);
    let limit = dy_to_rat(hw.f32_max_finite);
    let b = choose|b: CoreDy| #[trigger]
        rat_eq(dy_to_rat(b), ideal) && rat_le(rat_add(dy_to_rat(b), err), limit);
    lemma_rat_eq_refl(err);
    lemma_rat_eq_refl(limit);
    lemma_rat_add_congr(dy_to_rat(b), ideal, err, err);
    lemma_rat_eq_le_congr(rat_add(dy_to_rat(b), err), rat_add(ideal, err), limit, limit);
}

// Uniqueness of buffer IDs connects the family checker's selected output to every
// writable buffer quantified by the machine contract.
proof fn lemma_output_envelope(
    s: CoreOpSpec,
    hw: HwNumericProfile,
    e: CoreErrorEnvelope,
    output: CoreBufferSpec,
)
    requires
        spec_sem::spec_buffers_valid(&s, s.buffers@.len() as int),
        env_wf(e),
        s.require_finite ==> mma_num::spec_finite(e, hw.f32_max_finite),
        s.buffers@.contains(output),
        output.buf_id == spec_sem::spec_output_id(s.op),
        output.tolerance is Some,
        attn_num::pointwise_tolerance(e, output.tolerance->Some_0),
    ensures
        spec_output_envelope_ok(s, hw, e),
{
    if s.require_finite {
        lemma_finite_envelope(e, hw);
    }
    let k = choose|k: int| 0 <= k < s.buffers@.len() && #[trigger] s.buffers@[k] == output;
    assert(machine::spec_envelope_satisfies_tolerance(e, output.tolerance->Some_0));
    assert forall|i: int|
        0 <= i < s.buffers@.len() && (#[trigger] s.buffers@[i]).buf_id
            == output.buf_id implies s.buffers@[i] == output by {
        if i < k {
            assert(s.buffers@[i].buf_id != s.buffers@[k].buf_id);
        } else if k < i {
            assert(s.buffers@[k].buf_id != s.buffers@[i].buf_id);
        }
    }
}

/// Validate all inputs, including the untrusted witness, before issuing a capability.
pub fn check_certified_kernel(
    spec: CoreOpSpec,
    launch: CoreLaunch,
    program: KernelProgram,
    witness: KernelWitness,
) -> (res: Result<CheckedProgram, CheckRejection>)
    ensures
        res is Ok ==> spec_theorem1_certified_program_contract(spec, launch, program),
        res is Ok ==> spec_certified_kernel_sound(res->Ok_0),
        res is Ok ==> res->Ok_0.spec_view() == spec && res->Ok_0.launch_view() == launch
            && res->Ok_0.program_view() == program && res->Ok_0.profile_view() == spec_hw_profile(
            launch.target_arch,
        ),
{
    let hw = verikernel_hardware_numerics::hw_profile(launch.target_arch);
    spec_sem::validate_spec_and_launch(&spec, &launch, &hw)?;
    spec_sem::validate_program_regs_and_arch(&program, &launch)?;
    check_emittable(&spec, &launch, &program, &hw)?;
    proof {
        spec_sem::lemma_output_domain(spec, launch, hw);
        assert(spec_program_regs_and_arch_valid(&program, &launch, hw));
    }
    match (spec.op, &witness) {
        (CoreOpKind::Contract { out_buf, .. }, KernelWitness::Gemm(gw)) => {
            let sync = protocol::check_protocol_on_program(
                &program,
                &launch,
                &gw.ring,
                gw.producer_wg,
                &gw.consumer_wgs,
                gw.uses_wgmma,
                None,
            )?;
            let num = mma_num::check_gemm_mma_and_numerics(&spec, &launch, &hw, &program, gw)?;
            partition_nd::check_nd_partition(&gw.epilogue_partition, &spec, &launch)?;
            proof {
                let (a, b, t, k) = choose|
                    a: CoreValueRange,
                    b: CoreValueRange,
                    t: CoreTolerance,
                    k: u64,
                | #[trigger]
                    mma_num::spec_contraction(&spec, a, b, t, k, gw.tile_k)
                        && mma_num::spec_gemm_envelope_for_cast(
                        num.envelope,
                        a,
                        b,
                        k,
                        t,
                        DType::BF16,
                        mma_num::spec_contract_cast(&spec),
                        hw,
                    );
                lemma_pointwise_tolerance(num.envelope, t);
                let output = choose|x: CoreBufferSpec| #[trigger]
                    mma_num::spec_buffer(&spec, out_buf, true, x) && x.tolerance == Some(t);
                lemma_output_envelope(spec, hw, num.envelope, output);
                assert(spec_gemm_checked(spec, launch, program, hw, *gw, sync, num));
            }
        },
        (CoreOpKind::CausalGqaAttention { out_buf, .. }, KernelWitness::Attention(aw)) => {
            let sync = protocol::check_protocol_on_program(
                &program,
                &launch,
                &aw.kv_ring,
                aw.producer_wg,
                &aw.consumer_wgs,
                aw.uses_wgmma,
                Some((aw.q_mb_region, aw.q_tx_bytes, &aw.q_slices)),
            )?;
            let num = attn_num::check_attention_and_numerics(&spec, &launch, &hw, &program, aw)?;
            partition_nd::check_nd_partition(&aw.epilogue_partition, &spec, &launch)?;
            if spec.require_finite && !mma_num::finite(num.envelope, hw.f32_max_finite) {
                return Err(
                    reject(
                        RejectVerdict::Inconclusive,
                        CheckDomain::Numerics,
                        0,
                        RejectCode::OutputNotProvablyFinite,
                    ),
                );
            }
            proof {
                assert(spec_attention_checked(spec, launch, hw, program, *aw, sync, num));
                assert(spec_attn_denom_lb_valid(hw, num.denom_lower_bound));
                let output = choose|b: CoreBufferSpec| #[trigger]
                    spec.buffers@.contains(b) && b.writable && b.buf_id == out_buf && b.dtype
                        == DType::BF16 && b.tolerance is Some && attn_num::within_tolerance(
                        num.envelope,
                        b.tolerance->Some_0,
                    ) && attn_num::pointwise_tolerance(num.envelope, b.tolerance->Some_0);
                lemma_output_envelope(spec, hw, num.envelope, output);
            }
        },
        (CoreOpKind::ElementwiseScaleAdd { out_buf, .. }, KernelWitness::Elementwise(ew)) => {
            protocol::check_simple_sync_protocol(&program, &launch)?;
            let e = check_elementwise_value_and_numerics(&spec, &launch, &hw, &program, ew)?;
            partition_nd::check_nd_partition(&ew.partition, &spec, &launch)?;
            proof {
                assert(spec_elementwise_checked(spec, launch, program, hw, *ew, e));
                let ids = spec.buffers@.map_values(|b: CoreBufferSpec| b.buf_id);
                ids.index_of_first_ensures(out_buf);
                let i = ids.index_of_first(out_buf)->Some_0;
                let output = spec.buffers@[i];
                assert(output.buf_id == out_buf);
                assert(spec.buffers@.contains(output));
                lemma_output_envelope(spec, hw, e, output);
            }
        },
        _ => return Err(
            reject(RejectVerdict::Fail, CheckDomain::Functional, 0, RejectCode::SpecKindMismatch),
        ),
    }
    assert(spec_family_sound(spec, launch, program, hw));
    let digest = proof_digest(&spec, &launch, &program);
    Ok(CheckedProgram::new_checked(spec, launch, program, hw, digest))
}

/// Certify and emit the very same program; a certified input cannot fail lowering.
pub fn check_and_emit_certified_ptx(
    spec: CoreOpSpec,
    launch: CoreLaunch,
    program: KernelProgram,
    witness: KernelWitness,
) -> (res: Result<(CheckedProgram, Vec<u8>), CheckRejection>)
    ensures
        res is Ok ==> spec_theorem1_certified_program_contract(spec, launch, program),
        res is Ok ==> spec_theorem2_ptx_refines_program(launch, program, res->Ok_0.1@),
        res is Ok ==> res->Ok_0.0.spec_view() == spec && res->Ok_0.0.launch_view() == launch
            && res->Ok_0.0.program_view() == program,
        res is Ok ==> spec_certified_kernel_sound(res->Ok_0.0) && emit::spec_header_prefix(
            res->Ok_0.1@,
            res->Ok_0.0.launch_view().target_arch,
        ),
{
    let checked = check_certified_kernel(spec, launch, program, witness)?;
    let emitted = emit::emit_verified_ptx_bytes(&checked);
    assert(emitted is Ok);
    match emitted {
        Ok(bytes) => Ok((checked, bytes)),
        Err(_) => Err(
            reject(
                RejectVerdict::Inconclusive,
                CheckDomain::Contract,
                0,
                RejectCode::UnsupportedInstructionPattern,
            ),
        ),
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use KernelInst::*;

    struct Fixture {
        spec: CoreOpSpec,
        launch: CoreLaunch,
        program: KernelProgram,
        witness: KernelWitness,
    }

    impl Fixture {
        fn emit(self) -> Result<(CheckedProgram, Vec<u8>), CheckRejection> {
            check_and_emit_certified_ptx(self.spec, self.launch, self.program, self.witness)
        }
    }

    fn pow(e: i64) -> CoreDy {
        CoreDy { m: 1, e }
    }

    fn dim(dim_id: u32) -> DimExpr {
        DimExpr::Dim { dim_id }
    }
    fn bound(dim_id: u32, len: u64) -> CoreDimBound {
        CoreDimBound {
            dim_id,
            min: len,
            max: len,
            multiple_of: len,
        }
    }
    fn axis(id: u32, cta_axis: Option<u8>, tile_size: u32) -> AxisPartitionWitness {
        AxisPartitionWitness {
            dim_expr: dim(id),
            cta_axis,
            tile_size,
            reversed_cta: false,
            sub_tiles: 1,
            sub_tile_order: vec![0],
            sub_tile_inverse: vec![0],
        }
    }
    fn buffer(buf_id: u32, dtype: DType, dims: Vec<DimExpr>, writable: bool) -> CoreBufferSpec {
        CoreBufferSpec {
            buf_id,
            dtype,
            dims,
            writable,
            value_range: (!writable).then_some(CoreValueRange {
                lo: CoreDy { m: -1, e: -1 },
                hi: pow(-1),
            }),
            tolerance: writable.then_some(CoreTolerance {
                abs_tol: pow(-2),
                rel_tol: pow(-6),
                scale_by_magnitude: false,
            }),
        }
    }
    fn param(param_id: u32, kind: CoreParamKind) -> CoreParamDecl {
        CoreParamDecl {
            param_id,
            name: format!("arg{param_id}").into_bytes(),
            kind,
        }
    }
    fn r(id: u32) -> Reg32 {
        Reg32 { id }
    }
    fn d(id: u32) -> Reg64 {
        Reg64 { id }
    }
    fn f(id: u32) -> RegF32 {
        RegF32 { id }
    }
    fn pred(id: u32) -> Pred {
        Pred { id }
    }
    fn imm(val: u32) -> U32Operand {
        U32Operand::Imm { val }
    }
    fn reg(id: u32) -> U32Operand {
        U32Operand::Reg { reg: r(id) }
    }
    fn src(id: u32) -> F32Operand {
        F32Operand::Reg { reg: f(id) }
    }
    fn bits(bits: u32) -> F32Operand {
        F32Operand::Bits { bits }
    }
    fn special(id: u32, reg: SpecialReg) -> KernelInst {
        ReadSpecial { dst_r: r(id), reg }
    }
    fn mad(dst: u32, a: u32, b: u32, c: u32) -> KernelInst {
        MadLoU32 {
            dst_r: r(dst),
            a_r: r(a),
            b_u32: imm(b),
            c_r: r(c),
        }
    }
    fn mul(dst: u32, a: u32, rhs_f32: F32Operand) -> KernelInst {
        MulF32 {
            dst_f: f(dst),
            lhs_f: f(a),
            rhs_f32,
        }
    }
    fn stmt(inst: KernelInst) -> KernelStmt {
        KernelStmt::Inst { site_id: 1, inst }
    }
    fn statements(code: Vec<KernelInst>) -> Vec<KernelStmt> {
        code.into_iter().map(stmt).collect()
    }

    fn elementwise(binary: bool) -> Fixture {
        let dtype = if binary { DType::BF16 } else { DType::F32 };
        let mut buffers = vec![
            buffer(0, DType::F32, vec![dim(0)], false),
            buffer(2, dtype, vec![dim(0)], true),
        ];
        if binary {
            buffers.push(buffer(1, DType::BF16, vec![dim(0)], false));
        }
        let mut code = vec![
            special(0, SpecialReg::TidX),
            special(1, SpecialReg::CtaIdX),
            mad(2, 1, 32, 0),
        ];
        for b in &buffers {
            let id = b.buf_id;
            code.extend([
                LoadParamU64 {
                    dst_rd: d(id),
                    param_id: id,
                },
                MulWideU32 {
                    dst_rd: d(3),
                    lhs_r: r(2),
                    rhs_u32: imm(if b.dtype == DType::BF16 { 2 } else { 4 }),
                },
                AddU64 {
                    dst_rd: d(id),
                    lhs_rd: d(id),
                    rhs_rd: d(3),
                },
            ]);
        }
        code.push(LdGlobalF32 {
            dst_f: f(0),
            addr_rd: d(0),
        });
        if binary {
            code.extend([
                LdGlobalBf16ToF32 {
                    dst_f: f(1),
                    tmp_h: Reg16 { id: 0 },
                    addr_rd: d(1),
                },
                AddF32 {
                    dst_f: f(0),
                    lhs_f: f(0),
                    rhs_f32: src(1),
                },
            ]);
        }
        code.push(mul(0, 0, bits(0x3f000000)));
        code.push(if binary {
            StGlobalF32AsBf16 {
                addr_rd: d(2),
                tmp_h: Reg16 { id: 0 },
                val_f: f(0),
            }
        } else {
            StGlobalF32 {
                addr_rd: d(2),
                val_f: f(0),
            }
        });
        let params = buffers
            .iter()
            .map(|b| param(b.buf_id, CoreParamKind::Ptr { buf_id: b.buf_id }))
            .collect();
        Fixture {
            spec: CoreOpSpec {
                op: CoreOpKind::ElementwiseScaleAdd {
                    in_a_buf: 0,
                    in_b_buf: binary.then_some(1),
                    out_buf: 2,
                    len_dim: 0,
                    scale: pow(-1),
                    out_cast: binary.then_some(dtype),
                },
                dims: vec![CoreDimBound {
                    dim_id: 0,
                    min: 32,
                    max: 4096,
                    multiple_of: 32,
                }],
                buffers,
                min_acc_dtype: DType::F32,
                require_finite: true,
            },
            launch: CoreLaunch {
                entry_name: b"scale".to_vec(),
                target_arch: TargetArch::Sm120a,
                block: [32, 1, 1],
                grid: [
                    DimExpr::CdivConst {
                        dim_id: 0,
                        divisor: 32,
                    },
                    DimExpr::Const { val: 1 },
                    DimExpr::Const { val: 1 },
                ],
                static_smem_bytes: 0,
                dynamic_smem_bytes: 0,
                max_smem_limit: 0,
                maxnreg: None,
                params,
                tensor_maps: vec![],
                shared_regions: vec![],
            },
            program: KernelProgram {
                reg_p_count: 0,
                reg_h_count: 1,
                reg_r_count: 3,
                reg_rd_count: 4,
                reg_f_count: 2,
                body: statements(code),
            },
            witness: KernelWitness::Elementwise(ElementwiseWitness {
                items_per_thread: 1,
                partition: TilePartitionWitness {
                    out_buf_id: 2,
                    axes: vec![axis(0, Some(0), 32)],
                },
            }),
        }
    }

    #[test]
    fn check_and_emit_certified_ptx_elementwise() {
        for binary in [false, true] {
            let (checked, bytes) = elementwise(binary).emit().unwrap();
            assert!(bytes.starts_with(b".version 8.7\n.target sm_120a\n"));
            assert_eq!(emit::emit_verified_ptx_bytes(&checked).unwrap(), bytes);
            assert_eq!(
                elementwise(binary).emit().unwrap().0.proof_digest(),
                checked.proof_digest()
            );
            let mut other = elementwise(binary);
            other.launch.entry_name.push(b'_');
            assert_ne!(
                other.emit().unwrap().0.proof_digest(),
                checked.proof_digest()
            );
        }
    }

    #[test]
    fn check_certified_kernel_uses_target_profile_and_resource_limits() {
        for arch in [
            TargetArch::Sm90,
            TargetArch::Sm90a,
            TargetArch::Sm120,
            TargetArch::Sm120a,
        ] {
            let mut fixture = elementwise(false);
            fixture.launch.target_arch = arch;
            let (checked, _) = fixture.emit().unwrap();
            assert_eq!(*checked.profile(), hw_profile(arch));

            let mut over_limit = elementwise(false);
            over_limit.launch.target_arch = arch;
            over_limit.launch.max_smem_limit = u32::MAX;
            over_limit.launch.dynamic_smem_bytes = hw_profile(arch).caps.max_smem_bytes + 1;
            assert_eq!(
                over_limit.emit().unwrap_err().code,
                RejectCode::SmemExceedsLimit
            );

            let mut unaligned = elementwise(false);
            unaligned.launch.target_arch = arch;
            unaligned.launch.maxnreg = Some(25);
            assert_eq!(
                unaligned.emit().unwrap_err().code,
                RejectCode::InvalidRegisterIndex
            );
        }
    }

    #[test]
    fn exact_div_const_and_cdiv_const_grids_certify_with_distinct_digests() {
        let (ceil, _) = elementwise(false).emit().unwrap();
        let mut x = elementwise(false);
        x.launch.grid[0] = DimExpr::DivConst {
            dim_id: 0,
            divisor: 32,
        };
        let (exact, _) = x.emit().unwrap();
        assert_ne!(exact.proof_digest(), ceil.proof_digest());
    }

    #[test]
    fn proof_digest_tracks_a_source_register_at_the_same_site() {
        let digest = |lhs| {
            let mut x = elementwise(false);
            let i = x.program.body.len() - 2;
            x.program.body[i] = stmt(mul(0, lhs, bits(0x3f000000)));
            x.program.body.insert(
                i,
                stmt(MovF32 {
                    dst_f: f(1),
                    src_f32: src(0),
                }),
            );
            x.emit().unwrap().0.proof_digest()
        };
        assert_ne!(digest(0), digest(1));
    }

    #[test]
    fn proof_digest_distinguishes_nested_opcodes_operand_kinds_and_predicates() {
        let digest = |cond, inst| {
            let mut x = elementwise(false);
            x.program.body = vec![branch(cond, vec![stmt(inst)], vec![])];
            proof_digest(&x.spec, &x.launch, &x.program)
        };
        let baseline = digest(0, add(0, 1, reg(2)));
        assert_ne!(baseline, digest(0, add(0, 1, imm(2))));
        assert_ne!(baseline, digest(1, add(0, 1, reg(2))));
        assert_ne!(
            baseline,
            digest(
                0,
                SubU32 {
                    dst_r: r(0),
                    lhs_r: r(1),
                    rhs_u32: reg(2)
                }
            )
        );
    }

    #[test]
    fn proof_digest_binds_launch_and_operator_fields() {
        let digest = |x: &Fixture| proof_digest(&x.spec, &x.launch, &x.program);
        let baseline = digest(&gemm());
        let check = |change: fn(&mut Fixture)| {
            let mut x = gemm();
            change(&mut x);
            assert_ne!(baseline, digest(&x));
        };
        check(|x| x.launch.target_arch = TargetArch::Sm120a);
        check(|x| {
            x.launch.grid[0] = DimExpr::DivConst {
                dim_id: 0,
                divisor: 64,
            }
        });
        check(|x| x.launch.maxnreg = Some(64));
        check(|x| x.launch.params[1].name.push(b'_'));
        check(|x| x.launch.tensor_maps[0].box_dims[1] = 32);
        check(|x| x.launch.shared_regions[2].align_bytes = 32);
        check(|x| x.spec.buffers[0].value_range.as_mut().unwrap().lo.e -= 1);
        check(|x| x.spec.buffers[2].tolerance.as_mut().unwrap().abs_tol.m += 1i128 << 64);
        check(|x| {
            x.spec.buffers[2]
                .tolerance
                .as_mut()
                .unwrap()
                .scale_by_magnitude = true
        });
        check(|x| x.spec.require_finite = false);
        check(|x| {
            if let CoreOpKind::Contract { transpose_rhs, .. } = &mut x.spec.op {
                *transpose_rhs = false;
            }
        });
    }

    #[test]
    fn check_elementwise_value_and_numerics_tracks_striped_addresses_in_issue_order() {
        let striped = |input_offset| {
            let mut x = elementwise(false);
            x.spec.dims[0] = bound(0, 128);
            x.launch.grid[0] = DimExpr::CdivConst {
                dim_id: 0,
                divisor: 64,
            };
            x.program.body[2] = stmt(mad(2, 1, 64, 0));
            x.program.reg_rd_count = 6;
            let second = x.program.body.len() - 3;
            x.program.body.splice(
                second..second,
                statements(vec![
                    AddU64Imm {
                        dst_rd: d(4),
                        lhs_rd: d(0),
                        imm64: input_offset,
                    },
                    AddU64Imm {
                        dst_rd: d(5),
                        lhs_rd: d(2),
                        imm64: 128,
                    },
                    LdGlobalF32 {
                        dst_f: f(0),
                        addr_rd: d(4),
                    },
                    mul(0, 0, bits(0x3f000000)),
                    StGlobalF32 {
                        addr_rd: d(5),
                        val_f: f(0),
                    },
                ]),
            );
            if let KernelWitness::Elementwise(w) = &mut x.witness {
                w.items_per_thread = 2;
                w.partition.axes[0] = AxisPartitionWitness {
                    sub_tiles: 2,
                    sub_tile_order: vec![1, 0],
                    sub_tile_inverse: vec![1, 0],
                    ..axis(0, Some(0), 64)
                };
            }
            x
        };
        striped(128).emit().unwrap();
        for offset in [0, 4, 256] {
            assert_eq!(
                striped(offset).emit().unwrap_err().code,
                RejectCode::OutputValueMismatch
            );
        }
    }

    #[test]
    fn check_elementwise_value_and_numerics_rejects_wrong_input_scale_and_store() {
        for replacement in [
            LdGlobalF32 {
                dst_f: f(0),
                addr_rd: d(2),
            },
            MulF32 {
                dst_f: f(0),
                lhs_f: f(0),
                rhs_f32: bits(0x3f000001),
            },
            StGlobalF32 {
                val_f: f(0),
                addr_rd: d(0),
            },
        ] {
            let mut x = elementwise(false);
            let i = x.program.body.len()
                - match replacement {
                    LdGlobalF32 { .. } => 3,
                    MulF32 { .. } => 2,
                    _ => 1,
                };
            x.program.body[i] = stmt(replacement);
            let err = x.emit().unwrap_err();
            assert_eq!(err.verdict, RejectVerdict::Fail);
            assert_eq!(err.code, RejectCode::OutputValueMismatch);
        }
    }

    #[test]
    fn unsupported_elementwise_scale_and_opcode_are_inconclusive() {
        for inst in [
            mul(0, 0, bits((-0.5f32).to_bits())),
            SubF32 {
                dst_f: f(0),
                lhs_f: f(0),
                rhs_f: f(0),
            },
        ] {
            let mut x = elementwise(false);
            if matches!(inst, MulF32 { .. }) {
                if let CoreOpKind::ElementwiseScaleAdd { scale, .. } = &mut x.spec.op {
                    scale.m = -1;
                }
            }
            let i = x.program.body.len() - 2;
            x.program.body[i] = KernelStmt::Inst { site_id: 17, inst };
            assert_eq!(
                x.emit().unwrap_err(),
                reject(
                    RejectVerdict::Inconclusive,
                    CheckDomain::Functional,
                    17,
                    RejectCode::UnsupportedInstructionPattern
                )
            );
        }
    }

    #[test]
    fn check_certified_kernel_rejects_bad_tolerance_partition_and_reserved_symbols() {
        let mut x = elementwise(true);
        x.spec.buffers[1].tolerance = Some(CoreTolerance {
            abs_tol: CoreDy::zero(),
            rel_tol: CoreDy::zero(),
            scale_by_magnitude: true,
        });
        assert_eq!(
            x.emit().unwrap_err().code,
            RejectCode::ErrorExceedsTolerance
        );
        let mut x = elementwise(false);
        x.spec.dims[0].multiple_of = 1;
        assert_eq!(
            x.emit().unwrap_err().code,
            RejectCode::OutputCoverageIncomplete
        );
        let mut x = elementwise(true);
        x.launch.entry_name = b"L_DONE".to_vec();
        assert_eq!(x.emit().unwrap_err().code, RejectCode::InvalidEntryName);
        let mut x = elementwise(false);
        x.launch.params[0].name = b"L_91".to_vec();
        assert_eq!(x.emit().unwrap_err().code, RejectCode::InvalidParamBinding);
    }

    // The two tensor kernels use the same two-slot ring and a separate static
    // output tile. Only attention needs a query transfer before the split.
    fn tile(map_id: u32, role: TileRole, base_offset: u32) -> StageSliceWitness {
        StageSliceWitness {
            smem_region_id: 0,
            base_offset,
            stage_stride: if role == TileRole::AttnQ { 0 } else { 16384 },
            tile_bytes: 8192,
            map_id,
            buf_id: map_id,
            swizzle: SwizzleKind::Xor128B,
            role,
            logical_rows: 64,
            logical_cols: 64,
            row_offset_in_cta: 0,
            col_offset_in_cta: 0,
        }
    }
    fn ring(attention: bool) -> RingChannelWitness {
        let slices = if attention {
            vec![tile(1, TileRole::AttnK, 0), tile(2, TileRole::AttnV, 8192)]
        } else {
            vec![
                tile(0, TileRole::ContractLhs, 0),
                tile(1, TileRole::ContractRhs, 8192),
            ]
        };
        RingChannelWitness {
            full_mb_region: 1,
            empty_mb_region: 2,
            n_stages: 2,
            consumer_threads: 128,
            stage_tx_bytes: 16384,
            slices,
        }
    }
    fn tensor_launch(attention: bool) -> CoreLaunch {
        let output = if attention { 3 } else { 2 };
        let mut params: Vec<_> = (0..=output)
            .map(|map_id| param(map_id, CoreParamKind::TensorMap { map_id }))
            .collect();
        params.push(param(4, CoreParamKind::ScalarDim { dim_id: 2 }));
        CoreLaunch {
            entry_name: b"tiled".to_vec(),
            target_arch: TargetArch::Sm90a,
            block: [256, 1, 1],
            grid: if attention {
                [
                    DimExpr::CdivConst {
                        dim_id: 2,
                        divisor: 64,
                    },
                    dim(1),
                    dim(0),
                ]
            } else {
                [DimExpr::Const { val: 1 }; 3]
            },
            static_smem_bytes: 8320,
            dynamic_smem_bytes: if attention { 40960 } else { 32768 },
            max_smem_limit: 65536,
            maxnreg: None,
            params,
            tensor_maps: (0..=output)
                .map(|map_id| CoreTensorMapDecl {
                    map_id,
                    buf_id: map_id,
                    box_dims: if attention {
                        vec![64, 64, 1, 1]
                    } else {
                        vec![64, 64]
                    },
                    elem_strides: vec![1; if attention { 4 } else { 2 }],
                    swizzle: if map_id == output {
                        SwizzleKind::Linear
                    } else {
                        SwizzleKind::Xor128B
                    },
                    oob_zero: false,
                })
                .collect(),
            shared_regions: (0..5)
                .map(|region_id| {
                    let mb = (1..=3).contains(&region_id);
                    CoreSharedDecl {
                        region_id,
                        name: format!("tile{region_id}").into_bytes(),
                        align_bytes: if mb { 16 } else { 128 },
                        elem_bytes: if mb { 8 } else { 1 },
                        count: match region_id {
                            0 => 0,
                            1 | 2 => 2,
                            3 => 1,
                            _ => 8192,
                        },
                        is_extern: region_id == 0,
                        elem_kind: if mb {
                            SharedElemKind::B64
                        } else {
                            SharedElemKind::B8
                        },
                    }
                })
                .collect(),
        }
    }

    fn mov(dst: u32, val: u32) -> KernelInst {
        MovU32 {
            dst_r: r(dst),
            src_u32: imm(val),
        }
    }
    fn add(dst: u32, a: u32, rhs_u32: U32Operand) -> KernelInst {
        AddU32 {
            dst_r: r(dst),
            lhs_r: r(a),
            rhs_u32,
        }
    }
    fn shl(dst: u32, a: u32, shift: u32) -> KernelInst {
        ShlB32 {
            dst_r: r(dst),
            src_r: r(a),
            shift,
        }
    }
    fn shr(dst: u32, a: u32, shift: u32) -> KernelInst {
        ShrU32 {
            dst_r: r(dst),
            src_r: r(a),
            shift,
        }
    }
    fn and(dst: u32, a: u32, mask: u32) -> KernelInst {
        AndB32 {
            dst_r: r(dst),
            src_r: r(a),
            mask,
        }
    }
    fn eq(dst: u32, a: u32, val: u32) -> KernelInst {
        SetpU32 {
            dst_p: pred(dst),
            op: CmpOp::Eq,
            lhs_r: r(a),
            rhs_u32: imm(val),
        }
    }
    fn base(dst: u32, region_id: u32) -> KernelInst {
        SmemBase {
            dst_r: r(dst),
            region_id,
        }
    }
    fn mb(id: u32) -> MbarTarget {
        MbarTarget::AddrReg { addr: r(id) }
    }
    fn branch(id: u32, then_body: Vec<KernelStmt>, else_body: Vec<KernelStmt>) -> KernelStmt {
        KernelStmt::If {
            site_id: 2,
            cond: pred(id),
            then_body,
            else_body,
        }
    }
    fn transfer(map_id: u32, dst: u32, coords: Vec<Reg32>, mbar: MbarTarget) -> KernelInst {
        TmaLoadG2S {
            map_id,
            desc_rd: d(map_id),
            dst_smem: r(dst),
            coords,
            mbar,
        }
    }
    fn descriptor(code: &mut Vec<KernelInst>, index: u32, addr: u32) {
        code.extend([
            shr(60 + index, addr, 4),
            and(63 + index, 60 + index, 0x3fff),
            CvtU64U32 {
                dst_rd: d(10 + index),
                src_r: r(63 + index),
            },
            OrB64Imm {
                dst_rd: d(13 + index),
                src_rd: d(10 + index),
                imm64: 0x4000004000010000,
            },
        ]);
    }
    fn accumulators(attention: bool) -> Vec<RegF32> {
        let first = if attention { 40 } else { 0 };
        (first..first + 32).map(f).collect()
    }
    fn contraction(code: &mut Vec<KernelInst>, attention: bool) {
        descriptor(code, 0, if attention { 12 } else { 47 });
        descriptor(code, 1, if attention { 47 } else { 48 });
        if attention {
            descriptor(code, 2, 48);
            code.extend(accumulators(true).into_iter().map(|dst_f| MovF32 {
                dst_f,
                src_f32: bits(0),
            }));
        }
        code.push(WgmmaFence);
        for k in 0..4 {
            for input in 0..2 {
                code.push(AddU64Imm {
                    dst_rd: d(20 + k * 2 + input),
                    lhs_rd: d(13 + input),
                    imm64: u64::from(k * 2),
                });
            }
            code.push(WgmmaMmaAsyncSsBf16 {
                d_regs: accumulators(attention),
                desc_a: d(20 + k * 2),
                desc_b: d(21 + k * 2),
                n_dim: 64,
                scale_d: !attention || k != 0,
                trans_a: false,
                trans_b: false,
            });
        }
        code.extend([WgmmaCommitGroup, WgmmaWaitGroup { max_pending: 0 }]);
    }
    fn ring_loop(producer: bool, attention: bool) -> Vec<KernelStmt> {
        let i = if producer { 20 } else { 40 };
        let p = if producer { 3 } else { 6 };
        let slot = i + 1;
        let parity = i + 2;
        let full = mb(i + 4);
        let empty = mb(i + 5);
        let mut arm = statements(vec![
            mov(i, 0),
            mov(slot, 0),
            mov(parity, u32::from(producer)),
        ]);
        if !producer {
            arm.extend(statements(vec![
                shr(70, 1, 5),
                and(71, 70, 3),
                special(72, SpecialReg::LaneId),
            ]));
            arm.extend((0..if attention { 36 } else { 32 }).map(|id| {
                stmt(MovF32 {
                    dst_f: f(id),
                    src_f32: bits(if attention && id < 2 { NEG } else { 0 }),
                })
            }));
            if attention {
                arm.extend(statements(vec![
                    shr(90, 72, 2),
                    add(91, 8, reg(90)),
                    mad(92, 71, 16, 91),
                    add(93, 92, imm(8)),
                    and(94, 72, 3),
                    shl(95, 94, 1),
                ]));
            }
        }
        let mut body = statements(vec![
            shl(i + 3, slot, 3),
            add(i + 4, 13, reg(i + 3)),
            add(i + 5, 14, reg(i + 3)),
            MbarrierWaitParity {
                target: if producer { empty } else { full },
                parity: ParityOperand::Reg { reg: r(parity) },
                pred: pred(p),
            },
            shl(i + 6, slot, 14),
            add(i + 7, 11, reg(i + 6)),
            add(i + 8, i + 7, imm(8192)),
        ]);
        if producer {
            let mut loads = vec![MbarrierArriveExpectTx {
                target: full,
                tx_bytes: 16384,
            }];
            for j in 0..2 {
                let coords = if attention {
                    vec![r(0), r(i), r(5), r(6)]
                } else {
                    vec![r(i), r(0)]
                };
                loads.push(transfer(j + u32::from(attention), i + 7 + j, coords, full));
            }
            body.push(branch(0, statements(loads), vec![]));
        } else {
            let mut code = vec![];
            contraction(&mut code, attention);
            if attention {
                softmax(&mut code);
            }
            code.push(MbarrierArrive { target: empty });
            body.extend(statements(code));
        }
        body.extend(statements(vec![
            add(i + 9, slot, imm(1)),
            eq(p + 1, i + 9, 2),
            XorB32 {
                dst_r: r(i + 10),
                lhs_r: r(parity),
                rhs_u32: imm(1),
            },
            SelpU32 {
                dst_r: r(parity),
                a_u32: reg(i + 10),
                b_u32: reg(parity),
                pred: pred(p + 1),
            },
            SelpU32 {
                dst_r: r(slot),
                a_u32: imm(0),
                b_u32: reg(i + 9),
                pred: pred(p + 1),
            },
        ]));
        arm.push(KernelStmt::WhileLtU32 {
            site_id: 3,
            iv: r(i),
            limit: r(7),
            step: 64,
            cond_pred: pred(p + 2),
            loop_state_u32: vec![r(slot), r(parity)],
            loop_state_f32: if attention && !producer {
                (0..36).map(f).collect()
            } else {
                vec![]
            },
            body,
        });
        if !producer {
            arm.extend(statements(epilogue(attention)));
        }
        arm
    }

    fn epilogue(attention: bool) -> Vec<KernelInst> {
        let mut code = vec![
            and(73, 72, 15),
            mad(74, 71, 16, 73),
            shl(75, 74, 7),
            shr(76, 72, 4),
            shl(77, 76, 4),
            add(78, 75, reg(77)),
            add(79, 15, reg(78)),
        ];
        if attention {
            for j in 0..2 {
                code.push(RcpApproxFtzF32 {
                    dst_f: f(350 + j),
                    src_f: f(2 + j),
                });
            }
            for j in 0..32 {
                code.push(mul(360 + j, 4 + j, src(350 + j % 4 / 2)));
            }
        }
        let first = if attention { 360 } else { 0 };
        for j in 0..16 {
            code.push(CvtRnBf16x2F32 {
                dst_r: r(200 + j),
                hi_f: f(first + 2 * j + 1),
                lo_f: f(first + 2 * j),
            });
        }
        for strip in 0..4 {
            code.extend([
                add(80 + strip, 79, imm(32 * strip)),
                StMatrixX4B16 {
                    addr_r: r(80 + strip),
                    vals_r4: [0, 1, 2, 3].map(|i| r(200 + strip * 4 + i)),
                    trans: false,
                },
            ]);
        }
        code
    }

    fn tensor_program(attention: bool) -> KernelProgram {
        let output = if attention { 3 } else { 2 };
        let mut body = statements(vec![
            mov(0, 0),
            special(1, SpecialReg::TidX),
            shr(2, 1, 7),
            eq(0, 1, 0),
            eq(1, 2, 0),
            LoadParamU32 {
                dst_r: r(7),
                param_id: 4,
            },
            base(11, 0),
            base(13, 1),
            base(14, 2),
            base(15, 4),
        ]);
        let query = MbarTarget::StaticRegion { region_id: 3 };
        let mut init = vec![];
        if attention {
            body.extend(statements(vec![
                special(3, SpecialReg::CtaIdX),
                special(4, SpecialReg::CtaIdY),
                shr(5, 4, 2),
                special(6, SpecialReg::CtaIdZ),
                shl(8, 3, 6),
                add(12, 11, imm(32768)),
            ]));
            init.push(MbarrierInit {
                target: query,
                expected_arrivals: 1,
            });
        }
        body.extend((0..=output).map(|id| {
            stmt(LoadParamTensorMap {
                dst_rd: d(id),
                param_id: id,
            })
        }));
        for j in 0..2 {
            let a = 16 + 2 * j;
            init.extend([
                add(a, 13, imm(8 * j)),
                add(a + 1, 14, imm(8 * j)),
                MbarrierInit {
                    target: mb(a),
                    expected_arrivals: 1,
                },
                MbarrierInit {
                    target: mb(a + 1),
                    expected_arrivals: 128,
                },
            ]);
        }
        init.push(FenceMbarrierInitReleaseCluster);
        body.extend([branch(0, statements(init), vec![]), stmt(BarSync)]);
        let coords = if attention {
            vec![r(0), r(8), r(4), r(6)]
        } else {
            vec![r(0), r(0)]
        };
        if attention {
            body.push(branch(
                0,
                statements(vec![
                    MbarrierArriveExpectTx {
                        target: query,
                        tx_bytes: 8192,
                    },
                    transfer(0, 12, coords.clone(), query),
                ]),
                vec![],
            ));
            body.push(stmt(MbarrierWaitParity {
                target: query,
                parity: ParityOperand::Imm { val: 0 },
                pred: pred(2),
            }));
        }
        body.extend([
            branch(1, ring_loop(true, attention), ring_loop(false, attention)),
            stmt(BarSync),
            stmt(FenceProxyAsyncSharedCta),
            branch(
                0,
                statements(vec![
                    TmaStoreS2G {
                        map_id: output,
                        desc_rd: d(output),
                        coords,
                        src_smem: r(15),
                    },
                    BulkCommitGroup,
                    BulkWaitGroup {
                        max_pending: 0,
                        read_only: false,
                    },
                ]),
                vec![],
            ),
        ]);
        KernelProgram {
            reg_p_count: 10,
            reg_h_count: 0,
            reg_r_count: 216,
            reg_rd_count: 34,
            reg_f_count: if attention { 1100 } else { 32 },
            body,
        }
    }

    fn gemm() -> Fixture {
        Fixture {
            spec: CoreOpSpec {
                op: CoreOpKind::Contract {
                    lhs_buf: 0,
                    rhs_buf: 1,
                    out_buf: 2,
                    m_dim: 0,
                    n_dim: 1,
                    k_dim: 2,
                    transpose_rhs: true,
                    out_cast: Some(DType::BF16),
                },
                dims: vec![bound(0, 64), bound(1, 64), bound(2, 128)],
                buffers: vec![
                    buffer(0, DType::BF16, vec![dim(0), dim(2)], false),
                    buffer(1, DType::BF16, vec![dim(1), dim(2)], false),
                    buffer(2, DType::BF16, vec![dim(0), dim(1)], true),
                ],
                min_acc_dtype: DType::F32,
                require_finite: true,
            },
            launch: tensor_launch(false),
            program: tensor_program(false),
            witness: KernelWitness::Gemm(GemmWitness {
                tile_m: 64,
                tile_n: 64,
                tile_k: 64,
                producer_wg: 0,
                consumer_wgs: vec![1],
                ring: ring(false),
                uses_wgmma: true,
                acc_bindings: vec![GemmAccBinding {
                    m_tile_idx: 0,
                    n_tile_idx: 0,
                    regs: accumulators(false),
                }],
                epilogue_partition: TilePartitionWitness {
                    out_buf_id: 2,
                    axes: vec![axis(0, None, 64), axis(1, None, 64)],
                },
            }),
        }
    }

    #[test]
    fn check_and_emit_certified_ptx_gemm() {
        let (checked, bytes) = gemm().emit().unwrap();
        assert_eq!(checked.launch().target_arch, TargetArch::Sm90a);
        let text = String::from_utf8(bytes).unwrap();
        assert!(text.contains("wgmma.mma_async"));
        assert!(text.contains("mbarrier.try_wait"));
    }

    #[test]
    fn check_certified_kernel_rejects_mismatched_witness_and_bad_protocol() {
        let mut x = gemm();
        x.witness = elementwise(false).witness;
        assert_eq!(
            x.emit().unwrap_err(),
            reject(
                RejectVerdict::Fail,
                CheckDomain::Functional,
                0,
                RejectCode::SpecKindMismatch
            )
        );
        let mut x = gemm();
        x.program.body.retain(|s| {
            !matches!(
                s,
                KernelStmt::Inst {
                    inst: FenceProxyAsyncSharedCta,
                    ..
                }
            )
        });
        assert_eq!(
            x.emit().unwrap_err().code,
            RejectCode::MissingAsyncProxyFence
        );
    }

    const MASK: u32 = 0xe0ad78ec;
    const NEG: u32 = 0xf149f2ca;

    fn row_slot(row: u32, col: u32) -> u32 {
        col / 2 * 4 + row * 2 + col % 2
    }
    fn reduce(code: &mut Vec<KernelInst>, row: u32, sum: bool) -> RegF32 {
        let start = if sum { 240 } else { 120 };
        let scratch = if sum { 290 } else { 160 } + row * 20;
        let join = |dst, a, b| {
            if sum {
                AddF32 {
                    dst_f: f(dst),
                    lhs_f: f(a),
                    rhs_f32: src(b),
                }
            } else {
                MaxF32 {
                    dst_f: f(dst),
                    lhs_f: f(a),
                    rhs_f: f(b),
                }
            }
        };
        let mut lhs = start + row_slot(row, 0);
        for col in 1..16 {
            code.push(join(scratch + col, lhs, start + row_slot(row, col)));
            lhs = scratch + col;
        }
        for offset in [1, 2] {
            code.push(ShflSyncBflyF32 {
                dst_f: f(lhs + 1),
                src_f: f(lhs),
                offset,
                clamp: 31,
                membermask: u32::MAX,
            });
            code.push(join(lhs + 2, lhs, lhs + 1));
            lhs += 2;
        }
        f(lhs)
    }

    fn softmax(code: &mut Vec<KernelInst>) {
        code.push(add(96, 40, reg(95)));
        for i in 0..32 {
            code.extend([
                mul(80 + i, 40 + i, bits(0x3e000000)),
                add(130 + i, 96, imm(i / 4 * 8 + i % 2)),
                SetpU32 {
                    dst_p: pred(9),
                    op: CmpOp::Gt,
                    lhs_r: r(130 + i),
                    rhs_u32: reg(92 + i % 4 / 2),
                },
                SelpF32 {
                    dst_f: f(120 + i),
                    a_f32: bits(MASK),
                    b_f: f(80 + i),
                    pred: pred(9),
                },
            ]);
        }
        for row in 0..2 {
            let peak = reduce(code, row, false);
            code.push(MaxF32 {
                dst_f: f(200 + row),
                lhs_f: f(row),
                rhs_f: peak,
            });
            // The final exponential rescales the running denominator and output.
            for col in 0..=16 {
                let slot = row_slot(row, col);
                let (score, weight) = if col == 16 {
                    (row, 280 + row)
                } else {
                    (120 + slot, 240 + slot)
                };
                code.extend([
                    SubF32 {
                        dst_f: f(400 + weight),
                        lhs_f: f(score),
                        rhs_f: f(200 + row),
                    },
                    mul(800 + weight, 400 + weight, bits(0x3fb8aa3b)),
                    Ex2ApproxF32 {
                        dst_f: f(weight),
                        src_f: f(800 + weight),
                        ftz: true,
                    },
                ]);
            }
            let sum = reduce(code, row, true);
            code.push(FmaRnF32 {
                dst_f: f(2 + row),
                a_f: f(2 + row),
                b_f: f(280 + row),
                c_f: sum,
            });
        }
        for i in 0..32 {
            code.push(mul(4 + i, 4 + i, src(280 + i % 4 / 2)));
        }
        for i in 0..16 {
            code.push(CvtRnBf16x2F32 {
                dst_r: r(180 + i),
                hi_f: f(241 + 2 * i),
                lo_f: f(240 + 2 * i),
            });
        }
        code.push(WgmmaFence);
        for k in 0..4 {
            code.extend([
                AddU64Imm {
                    dst_rd: d(30 + k),
                    lhs_rd: d(15),
                    imm64: u64::from(k) * 128,
                },
                WgmmaMmaAsyncRsBf16 {
                    d_regs: (4..36).map(f).collect(),
                    a_r4: [0, 1, 2, 3].map(|j| r(180 + k * 4 + j)),
                    desc_b: d(30 + k),
                    n_dim: 64,
                    scale_d: true,
                    trans_b: true,
                },
            ]);
        }
        code.extend([WgmmaCommitGroup, WgmmaWaitGroup { max_pending: 0 }]);
        for row in 0..2 {
            code.push(MovF32 {
                dst_f: f(row),
                src_f32: src(200 + row),
            });
        }
    }

    fn attention() -> Fixture {
        let row_states = (0..2)
            .map(|row| AttnRowStateWitness {
                row_in_warp: row,
                m_reg: f(row),
                l_reg: f(2 + row),
                o_regs: (0..16).map(|col| f(4 + row_slot(row, col))).collect(),
            })
            .collect();
        let buffers = (0..4)
            .map(|id| {
                let heads = if id == 1 || id == 2 {
                    DimExpr::DivConst {
                        dim_id: 1,
                        divisor: 4,
                    }
                } else {
                    dim(1)
                };
                buffer(
                    id,
                    DType::BF16,
                    vec![dim(0), heads, dim(2), dim(64)],
                    id == 3,
                )
            })
            .collect();
        Fixture {
            spec: CoreOpSpec {
                op: CoreOpKind::CausalGqaAttention {
                    q_buf: 0,
                    k_buf: 1,
                    v_buf: 2,
                    out_buf: 3,
                    batch_dim: 0,
                    h_q_dim: 1,
                    gqa_group: 4,
                    seq_dim: 2,
                    head_dim: 64,
                    scale: pow(-3),
                    causal: true,
                    out_cast: Some(DType::BF16),
                },
                dims: vec![bound(0, 1), bound(1, 4), bound(2, 128), bound(64, 64)],
                buffers,
                min_acc_dtype: DType::F32,
                require_finite: true,
            },
            launch: tensor_launch(true),
            program: tensor_program(true),
            witness: KernelWitness::Attention(AttentionWitness {
                tile_q: 64,
                tile_kv: 64,
                head_dim: 64,
                gqa_group: 4,
                producer_wg: 0,
                consumer_wgs: vec![1],
                q_mb_region: 3,
                q_tx_bytes: 8192,
                q_slices: vec![tile(0, TileRole::AttnQ, 32768)],
                kv_ring: ring(true),
                uses_wgmma: true,
                reverse_q_cta_z: false,
                scale_in_log2_domain: false,
                causal_mask_neg_bits: MASK,
                neg_init_bits: NEG,
                row_states,
                epilogue_partition: TilePartitionWitness {
                    out_buf_id: 3,
                    axes: vec![
                        axis(0, Some(2), 1),
                        axis(1, Some(1), 1),
                        axis(2, Some(0), 64),
                        axis(64, None, 64),
                    ],
                },
            }),
        }
    }

    #[test]
    fn check_and_emit_certified_ptx_attention() {
        let (checked, bytes) = attention().emit().unwrap();
        assert_eq!(checked.launch().target_arch, TargetArch::Sm90a);
        let text = String::from_utf8(bytes).unwrap();
        assert!(text.contains("ex2.approx.ftz.f32"));
        assert!(text.contains("rcp.approx.ftz.f32"));
    }
}
