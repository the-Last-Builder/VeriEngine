//! Exact values along the concrete thread's data flow. Arithmetic and
//! rounded constants introduce new mathematical values. There is no ideal
//! control flow, address calculation or event stream.
//!
//! Ask what the fetched instructions would compute without F32 arithmetic
//! or BF16 store rounding, keeping physical decisions fixed. `ideal_after` obtains
//! each pre-state from `spec_trace_state_after`; `ideal_transfer` propagates
//! exact values through that step. `ideal_outputs_match` compares the result
//! to the independent operator formula. It does not bound rounding error:
//! `satisfaction::kernel_return` also checks the actual stored words.
use crate::effects::*;
use crate::hardware::scalar::ex2;
use crate::ir::*;
use crate::launch::CoreParamDecl;
use crate::operational::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::{Mode, OpSpec, Storage};
use vstd::prelude::*;

mod controls;
pub mod grid;
pub mod inputs;
pub mod sfu;
pub mod views;

verus! {

/// F32 register IDs and exact cell start addresses, not pointer-register IDs or buffer IDs.
/// A missing entry means to use the current physical bits, not zero or an
/// unknown value. Finite decoded inputs enter the completion as points.
/// Track arithmetic results and sources of narrowing stores,
/// even when the exact value equals the decoded physical result. Excluding
/// partial overlaps is a separate memory obligation.
pub ghost struct IdealValues {
    pub regs: Map<u32, Cut>,
    pub words: Map<int, Cut>,
}

pub open spec fn empty_ideal() -> IdealValues {
    IdealValues { regs: Map::empty(), words: Map::empty() }
}

// The two Options answer different questions. A missing override permits
// decoding; a missing result means there is no usable ideal value. Even an
// override cannot turn nonfinite bits into a valid arithmetic operand.
pub open spec fn ideal_scalar(d: Storage, bits: int, value: Option<Cut>) -> Option<Cut> {
    if !element::supported(d) || !d.finite(bits) {
        None
    } else if value is Some {
        value
    } else {
        Some(Cut::point(d.decode(bits)))
    }
}

pub open spec fn ideal_f32(bits: int, value: Option<Cut>) -> Option<Cut> {
    ideal_scalar(Storage::F32, bits, value)
}

pub open spec fn ideal_reg(pre: ThreadState, v: IdealValues, reg: RegF32) -> Option<Cut> {
    match spec_current_f(pre, reg) {
        Err(_) => None,
        Ok(bits) => ideal_f32(bits, v.regs.get(reg.id)),
    }
}

pub open spec fn ideal_word(state: ThreadState, v: IdealValues, addr: int) -> Option<Cut> {
    if addr % 4 == 0 && spec_bytes_initialized(state.mem, addr, 4) {
        ideal_f32(spec_load_u32_le(state.mem, addr), v.words.get(addr))
    } else {
        None
    }
}

/// The output declaration, not the producer's register type, fixes both the
/// span that must exist and the interpretation of unmodified input bits.
pub open spec fn ideal_cell(state: ThreadState, v: IdealValues, d: Storage, a: int) -> Option<Cut> {
    match d {
        Storage::F32 => ideal_word(state, v, a),
        Storage::Bf16 if a % 2 == 0 && spec_bytes_initialized(state.mem, a, 2) => {
            ideal_scalar(d, element::load(d, state.mem, a), v.words.get(a))
        },
        _ => None,
    }
}

pub open spec fn operand_override(v: IdealValues, src: F32Operand) -> Option<Cut> {
    match src {
        F32Operand::Reg { reg } => v.regs.get(reg.id),
        F32Operand::Bits { .. } => None,
        F32Operand::Rounded { value, .. } => Some(value.exact()),
    }
}

// Assignment replaces provenance even when it does not change the bits.
// Copying a plain word must remove an earlier arithmetic result, or a later
// read could resurrect an increment that the new source never computed.
pub open spec fn replace_override<K>(m: Map<K, Cut>, k: K, value: Option<Cut>) -> Map<K, Cut> {
    match value {
        Some(x) => m.insert(k, x),
        None => m.remove(k),
    }
}

pub open spec fn write_ideal_reg(v: IdealValues, dst: RegF32, value: Option<Cut>) -> IdealValues {
    IdealValues { regs: replace_override(v.regs, dst.id, value), ..v }
}

/// Source at a reached store, before the physical write. `Some(None)` clears
/// provenance on a plain F32 copy. Narrowing needs a finite ideal value even
/// for a plain source: the stored bits may no longer represent it. Outer
/// `None` means no store source. This does not establish physical commit.
pub open spec fn store_provenance(inst: KernelInst, pre: ThreadState, v: IdealValues) -> Option<
    Option<Cut>,
> {
    match inst {
        KernelInst::StGlobalF32 { val_f, .. } => Some(v.regs.get(val_f.id)),
        KernelInst::StGlobalF32AsBf16 { val_f, .. } => match ideal_reg(pre, v, val_f) {
            Some(x) => Some(Some(x)),
            None => None,
        },
        _ => None,
    }
}

/// Value transfer only. The physical step checks destinations, both select operands,
/// memory accesses and numerical outcomes. Raw transport need not decode unused bits.
pub open spec fn ideal_transfer(inst: KernelInst, pre: ThreadState, v: IdealValues) -> Option<
    IdealValues,
> {
    // All lookups use pre-step data, even when the destination is also
    // a source. Selp copies only the provenance selected by the actual
    // predicate, even on a tie in the physical bits. An immediate has no
    // prior arithmetic history.
    match inst {
        KernelInst::MovF32 { dst_f, src_f32 } => Some(
            write_ideal_reg(v, dst_f, operand_override(v, src_f32)),
        ),
        KernelInst::SelpF32 { dst_f, a_f32, b_f, pred } => match spec_current_p(pre, pred) {
            Err(_) => None,
            Ok(bit) => Some(
                write_ideal_reg(
                    v,
                    dst_f,
                    if bit {
                        operand_override(v, a_f32)
                    } else {
                        v.regs.get(b_f.id)
                    },
                ),
            ),
        },
        // Both directions use the resolved byte address. Two different
        // registers pointing at the same cell see the same override. With
        // no override the loaded F32 bits already give the exact widening.
        KernelInst::LdGlobalF32 { dst_f, addr_rd }
        | KernelInst::LdGlobalBf16ToF32 { dst_f, addr_rd, .. } => match spec_current_rd(
            pre,
            addr_rd,
        ) {
            Ok(addr) => Some(write_ideal_reg(v, dst_f, v.words.get(addr))),
            Err(_) => None,
        },
        KernelInst::StGlobalF32 { addr_rd, .. }
        | KernelInst::StGlobalF32AsBf16 { addr_rd, .. } => match (
            spec_current_rd(pre, addr_rd),
            store_provenance(inst, pre, v),
        ) {
            (Ok(addr), Some(value)) => Some(
                IdealValues { words: replace_override(v.words, addr, value), ..v },
            ),
            _ => None,
        },
        // Arithmetic *consumes* values, unlike raw transport. Decode a
        // finite raw word directly. Follow overrides across rounded
        // constant and register sources. No rounding is applied to the result here.
        KernelInst::AddRnF32 { dst_f, lhs_f, rhs_f32 }
        | KernelInst::MulRnF32 { dst_f, lhs_f, rhs_f32 } => {
            let rhs = match rhs_f32 {
                F32Operand::Reg { reg } => ideal_reg(pre, v, reg),
                F32Operand::Bits { bits } | F32Operand::Rounded { bits, .. } => ideal_f32(
                    bits as int,
                    operand_override(v, rhs_f32),
                ),
            };
            match (ideal_reg(pre, v, lhs_f), rhs) {
                (Some(a), Some(b)) => {
                    let x = if inst is AddRnF32 {
                        a.add(b)
                    } else {
                        a.mul(b)
                    };
                    Some(write_ideal_reg(v, dst_f, Some(x)))
                },
                _ => None,
            }
        },
        KernelInst::SubRnF32 { dst_f, lhs_f, rhs_f } => match (
            ideal_reg(pre, v, lhs_f),
            ideal_reg(pre, v, rhs_f),
        ) {
            (Some(a), Some(b)) => Some(write_ideal_reg(v, dst_f, Some(a.sub(b)))),
            _ => None,
        },
        KernelInst::FmaRnF32 { dst_f, a_f, b_f, c_f } => match (
            ideal_reg(pre, v, a_f),
            ideal_reg(pre, v, b_f),
            ideal_reg(pre, v, c_f),
        ) {
            (Some(a), Some(b), Some(c)) => Some(write_ideal_reg(v, dst_f, Some(a.mul(b).add(c)))),
            _ => None,
        },
        // FTZ and approximation govern the physical step, never the ideal
        // operand. A nonzero physical divisor can have an exact value of zero.
        KernelInst::Ex2ApproxF32 { dst_f, src_f, ftz: true } => match ideal_reg(pre, v, src_f) {
            Some(x) if x.wf() => Some(write_ideal_reg(v, dst_f, Some(ex2::exp2(x)))),
            _ => None,
        },
        KernelInst::RcpApproxFtzF32 { dst_f, src_f } => match ideal_reg(pre, v, src_f) {
            Some(x) if x.wf() && x != Cut::point(0real) => Some(
                write_ideal_reg(v, dst_f, Some(Cut::point(1real).div(x))),
            ),
            _ => None,
        },
        // Max is arithmetic, not a predicate-controlled move. Two physical
        // ones can stand for 1 and 1 + 2^-24; take the larger exact value.
        KernelInst::MaxF32 { dst_f, lhs_f, rhs_f } => match (
            ideal_reg(pre, v, lhs_f),
            ideal_reg(pre, v, rhs_f),
        ) {
            (Some(a), Some(b)) => Some(
                write_ideal_reg(
                    v,
                    dst_f,
                    Some(
                        if a.le(b) {
                            b
                        } else {
                            a
                        },
                    ),
                ),
            ),
            _ => None,
        },
        _ => if spec_transport_inst(inst) {
            Some(v)
        } else {
            None
        },
    }
}

/// Transfer at the physical fetch. Only a `Next` step may advance either fold.
pub open spec fn ideal_step(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    pre: ThreadState,
    v: IdealValues,
) -> Option<IdealValues> {
    if pre.pc >= lines.len() || !spec_is_next(lines, ctx, pre) {
        None
    } else {
        match lines[pre.pc as int] {
            FlatPtxLine::Inst { inst } => ideal_transfer(inst, pre, v),
            _ => Some(v),
        }
    }
}

/// Fold only successful steps. A fault, early return or undefined arithmetic operand
/// makes the prefix undefined, even if a later instruction would overwrite the value.
pub open spec fn ideal_after(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    n: nat,
) -> Option<IdealValues>
    decreases n,
{
    if n == 0 {
        Some(empty_ideal())
    } else {
        // k counts steps, not lines. The physical PC can skip a branch arm
        // or return to a loop body. A control step leaves v unchanged here
        // but affects which instruction is fetched on the next iteration.
        let k = (n - 1) as nat;
        let pre = spec_trace_state_after(lines, ctx, init, k);
        match ideal_after(lines, ctx, init, k) {
            None => None,
            Some(v) => ideal_step(lines, ctx, pre, v),
        }
    }
}

/// Defined results cannot skip a failed physical step or a failed ideal transfer.
pub proof fn lemma_ideal_prefix(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    n: nat,
    k: nat,
)
    requires
        ideal_after(lines, ctx, init, n) is Some,
        k <= n,
    ensures
        ideal_after(lines, ctx, init, k) is Some,
        k < n ==> spec_is_next(lines, ctx, spec_trace_state_after(lines, ctx, init, k)),
    decreases n,
{
    hide(spec_step);
    hide(ideal_transfer);
    if k < n {
        lemma_ideal_prefix(lines, ctx, init, (n - 1) as nat, k);
    }
}

/// Include protected coordinates. Evaluate the independent formula on the original
/// input; canonical bit equality and numerical budgets remain physical obligations.
pub open spec fn ideal_outputs_match(
    s: &OpSpec,
    inp: &InputState,
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    n: nat,
) -> bool {
    // Both modes require a defined fold. Only the implication under Some
    // is conditional: ExactBitwise compares canonical bits elsewhere, not
    // exact reals here. For ExactAlgebraic, even a protected InOut position
    // must match the formula; preserving the old bits alone is insufficient.
    match ideal_after(lines, ctx, init, n) {
        None => false,
        Some(v) => ideal_image_matches(s, inp, ctx, spec_trace_state_after(lines, ctx, init, n), v),
    }
}

/// Compare all output coordinates, including protected InOut cells, on one image.
pub open spec fn ideal_image_matches(
    s: &OpSpec,
    inp: &InputState,
    ctx: ThreadContext,
    state: ThreadState,
    v: IdealValues,
) -> bool {
    s.numerics.mode == Mode::ExactAlgebraic ==> forall|oi: int|
        #![trigger s.math.outputs@[oi]]
        0 <= oi < s.math.outputs@.len() ==> {
            let o = s.math.outputs@[oi];
            let bid = o.target as int;
            let d = buffer_dtype_at(s, bid);
            &&& bid < s.domain.buffers@.len()
            &&& element::supported(d)
            &&& ctx.params_u64.dom().contains(o.target)
            &&& forall|pos: Shape| #[trigger]
                inside(buffer_shape(s, inp, bid), pos) ==> {
                    // Read the formula's operands from inp, never from
                    // possibly overwritten memory. Compare its value x;
                    // its magnitude for tolerance scaling is not a target.
                    let reference = eval_expr(s, inp, pos, Seq::empty(), &o.body);
                    &&& pos.len() == 1
                    &&& reference_value_defined(d, reference)
                    &&& quantity::agrees(
                        reference,
                        ideal_cell(state, v, d, element::at(s, ctx, o.target, pos)),
                    )
                }
        }
}

/// Exclude floating arithmetic and rounded constants, even in untaken arms.
/// Integer address calculations, predicates and F32 bit transfers can remain.
pub open spec fn transport_lines(lines: Seq<FlatPtxLine>) -> bool {
    forall|i: int|
        0 <= i < lines.len() ==> match #[trigger] lines[i] {
            FlatPtxLine::Inst { inst } => spec_transport_inst(inst),
            _ => true,
        }
}

proof fn lemma_transport_transfer(inst: KernelInst, ctx: ThreadContext, pre: ThreadState)
    requires
        spec_transport_inst(inst),
        spec_exec_inst(inst, ctx, pre) is Ok,
    ensures
        ideal_transfer(inst, pre, empty_ideal()) == Some(empty_ideal()),
{
    // With no overrides to copy, every F32 transfer either leaves the maps
    // alone or removes an absent key. Extensional equality (~=) proves the
    // latter changes neither the domain nor any mapped value.
    let v = empty_ideal();
    assert forall|id: u32| v.regs.remove(id) == v.regs by {
        assert(v.regs.remove(id) =~= v.regs);
    }
    assert forall|addr: int| v.words.remove(addr) == v.words by {
        assert(v.words.remove(addr) =~= v.words);
    }
    match inst {
        KernelInst::MovF32 { src_f32, .. } | KernelInst::SelpF32 { a_f32: src_f32, .. } => {
            assert(operand_override(v, src_f32) == None::<Cut>);
        },
        KernelInst::LdGlobalF32 { .. } | KernelInst::StGlobalF32 { .. } => {},
        _ => {},
    }
}

/// Conservation for any successful prefix, even without a finite endpoint.
pub proof fn lemma_transport_shadow_agrees(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    n: nat,
)
    requires
        transport_lines(lines),
        forall|k: nat|
            k < n ==> #[trigger] spec_is_next(
                lines,
                ctx,
                spec_trace_state_after(lines, ctx, init, k),
            ),
    ensures
        ideal_after(lines, ctx, init, n) == Some(empty_ideal()),
    decreases n,
{
    hide(ideal_transfer);
    hide(spec_exec_inst);
    hide(spec_trace_state_after);
    if n > 0 {
        let k = (n - 1) as nat;
        let pre = spec_trace_state_after(lines, ctx, init, k);
        lemma_transport_shadow_agrees(lines, ctx, init, k);
        assert(spec_is_next(lines, ctx, pre));
        if let FlatPtxLine::Inst { inst } = lines[pre.pc as int] {
            lemma_transport_transfer(inst, ctx, pre);
        }
    }
}

pub proof fn lemma_trace_successful_prefix(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    n: nat,
    outcome: StepOutcome,
)
    requires
        spec_trace_ends(lines, ctx, init, n, outcome),
    ensures
        forall|k: nat|
            k < n ==> #[trigger] spec_is_next(
                lines,
                ctx,
                spec_trace_state_after(lines, ctx, init, k),
            ),
    decreases n,
{
    hide(spec_step);
    if n > 0 {
        let next = spec_next_state(lines, ctx, init);
        lemma_trace_successful_prefix(lines, ctx, next, (n - 1) as nat, outcome);
        assert forall|k: nat| k < n implies #[trigger] spec_is_next(
            lines,
            ctx,
            spec_trace_state_after(lines, ctx, init, k),
        ) by {
            if k > 0 {
                assert(spec_is_next(
                    lines,
                    ctx,
                    spec_trace_state_after(lines, ctx, next, (k - 1) as nat),
                ));
            }
        }
    }
}

/// F32 transport has no rounding steps, so its final decoded value is also its ideal value.
/// This equality is specific to transport, not a rule for rounded arithmetic. ExactBitwise
/// still requires a defined canonical encoding and bit equality via `run_obligations`.
pub open spec fn f32_transport_algebraic(s: &OpSpec, inp: &InputState, exec: &Execution) -> bool {
    s.numerics.mode == Mode::ExactAlgebraic ==> forall|oi: int|
        #![trigger s.math.outputs@[oi]]
        0 <= oi < s.math.outputs@.len() ==> {
            let o = s.math.outputs@[oi];
            let bid = o.target as int;
            &&& bid < s.domain.buffers@.len()
            &&& s.domain.buffers@[bid].dtype == Storage::F32
            &&& forall|pos: Shape| #[trigger]
                inside(buffer_shape(s, inp, bid), pos) ==> {
                    let bits = (exec.bits)(o.target, pos);
                    let ideal = eval_expr(s, inp, pos, Seq::empty(), &o.body);
                    &&& Storage::F32.finite(bits)
                    &&& reference_value_defined(Storage::F32, ideal)
                    &&& quantity::agrees(ideal, Some(Cut::point(Storage::F32.decode(bits))))
                }
        }
}

/// On transport traces, once physical effects establish initialization, ideal equality
/// is equivalent to comparing the decoded final observation to the formula.
pub proof fn lemma_transport_outputs_match(
    s: &OpSpec,
    inp: &InputState,
    params: Seq<CoreParamDecl>,
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    n: nat,
)
    requires
        transport_lines(lines),
        f32_binding(s, inp, params, ctx, init.mem),
        spec_trace_ends(
            lines,
            ctx,
            init,
            n,
            StepOutcome::Terminated(spec_trace_state_after(lines, ctx, init, n)),
        ),
        forall|b: u32, pos: Shape| #[trigger]
            f32_cell(s, inp, b, pos) ==> spec_bytes_initialized(
                spec_trace_state_after(lines, ctx, init, n).mem,
                f32_address(ctx, b, pos),
                4,
            ),
    ensures
        ideal_outputs_match(s, inp, lines, ctx, init, n) == f32_transport_algebraic(
            s,
            inp,
            &f32_observation(s, inp, lines, ctx, init, n, Storage::F32),
        ),
{
    hide(f32_binding);
    hide(spec_trace_state_after);
    hide(spec_trace_ends);
    hide(ideal_after);
    hide(ideal_image_matches);
    hide(f32_transport_algebraic);
    let state = spec_trace_state_after(lines, ctx, init, n);
    lemma_trace_successful_prefix(lines, ctx, init, n, StepOutcome::Terminated(state));
    lemma_transport_shadow_agrees(lines, ctx, init, n);
    lemma_transport_image_matches(
        s,
        inp,
        params,
        ctx,
        init.mem,
        state,
        spec_collect_trace_events(lines, ctx, init, n),
    );
}

/// Without overrides, both algebraic checks use the same finite F32 decoding
/// even for protected cells. Event counts do not enter this comparison.
proof fn lemma_transport_image_matches(
    s: &OpSpec,
    inp: &InputState,
    params: Seq<CoreParamDecl>,
    ctx: ThreadContext,
    before: Map<int, int>,
    state: ThreadState,
    events: Seq<MemoryEvent>,
)
    requires
        f32_binding(s, inp, params, ctx, before),
        forall|b: u32, pos: Shape| #[trigger]
            f32_cell(s, inp, b, pos) ==> spec_bytes_initialized(
                state.mem,
                f32_address(ctx, b, pos),
                4,
            ),
    ensures
        ideal_image_matches(s, inp, ctx, state, empty_ideal()) == f32_transport_algebraic(
            s,
            inp,
            &f32_image_observation(s, inp, ctx, state.mem, events, Storage::F32),
        ),
{
    hide(input_valid);
    hide(eval_expr);
    hide(reference_value_defined);
    hide(Storage::finite);
    hide(Storage::decode);
    hide(spec_load_u32_le);
    // Empty maps alone do not justify decoding memory. Cell bounds give
    // aligned addresses and the initialization premise (available from
    // lemma_f32_trace_effects) makes the four-byte read meaningful. Both
    // comparisons still reject nonfinite words in ExactAlgebraic mode.
    assert forall|i: int| 0 <= i < s.domain.buffers@.len() implies #[trigger] buffer_dtype_at(s, i)
        == Storage::F32 by {
        lemma_f32_buffer_id(s, inp, params, ctx, before, i);
    }
    let exec = f32_image_observation(s, inp, ctx, state.mem, events, Storage::F32);
    assert forall|b: u32, pos: Shape|
        b < s.domain.buffers@.len() && #[trigger] inside(
            buffer_shape(s, inp, b as int),
            pos,
        ) implies {
        let bits = (exec.bits)(b, pos);
        &&& pos.len() == 1
        &&& ideal_word(state, empty_ideal(), f32_address(ctx, b, pos)) == ideal_f32(bits, None)
    } by {
        assert(f32_cell(s, inp, b, pos));
        lemma_f32_cell_bounds(s, inp, params, ctx, before, b, pos);
    }
}

} // verus!
