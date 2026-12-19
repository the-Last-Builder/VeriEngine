//! Quantized-decode sort checks, packed-lane conflicts, and ID table bounds proofs.
use crate::model_proofs::number as number_proofs;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use verimath_model::CoreDy;
use vstd::arithmetic::power::lemma_pow0;
use vstd::arithmetic::power2::{lemma2_to64, lemma_pow2, lemma_pow2_unfold, pow2};
use vstd::prelude::*;

verus! {

pub open spec fn is_quantized_zero_read(s: &OpSpec, e: &ValueId, storage: Storage) -> bool {
    match node_at(s.math.nodes@, *e) {
        Some(Expr::Read { buf, index }) => {
            buf < s.domain.buffers@.len() && readable_buffer(s, buf as int)
                && s.domain.buffers@[buf as int].dtype == storage && !storage.integer() && node_at(
                s.math.nodes@,
                index,
            ) == Some(Expr::IntLit { int_val: 0 })
        },
        _ => false,
    }
}

pub open spec fn is_double_decode_of_zero_read(s: &OpSpec, e: &ValueId, storage: Storage) -> bool {
    match node_at(s.math.nodes@, *e) {
        Some(Expr::Decode { from, bits }) => from == storage && is_quantized_zero_read(
            s,
            &bits,
            storage,
        ),
        _ => false,
    }
}

pub open spec fn is_zero_code_decode(s: &OpSpec, e: &ValueId, storage: Storage) -> bool {
    match node_at(s.math.nodes@, *e) {
        Some(Expr::Decode { from, bits }) => from == storage && node_at(s.math.nodes@, bits)
            == Some(Expr::IntLit { int_val: 0 }),
        _ => false,
    }
}

/// A typed read from a quantized buffer already decodes storage bits to an ideal real.
proof fn lemma_quantized_zero_read_has_real_sort(s: &OpSpec, e: &ValueId, storage: Storage)
    requires
        is_quantized_zero_read(s, e, storage),
    ensures
        expr_sort(s, 1, Seq::empty(), e) == Some(Sort::Real),
{
    match node_at(s.math.nodes@, *e) {
        Some(Expr::Read { buf, index }) => {
            assert(buf < s.domain.buffers@.len());
            assert(readable_buffer(s, buf as int));
            assert(s.domain.buffers@[buf as int].dtype == storage);
            assert(buffer_dtype_at(s, buf as int) == storage);
            assert(!storage.integer());
            assert(scalar_sort(storage) == Sort::Real);
            assert(expr_sort(s, 1, Seq::empty(), &index) == Some(Sort::Int));
            reveal_with_fuel(expr_sort, 2);
            assert(expr_sort(s, 1, Seq::empty(), e) == Some(Sort::Real));
        },
        _ => {
            assert(false);
        },
    }
}

/// Wrapping `Decode` around a quantized typed read is ill-typed because `Decode` requires
/// an integer bit code, not a decoded ideal real.
proof fn lemma_double_decode_quantized_read_rejected(s: &OpSpec, e: &ValueId, storage: Storage)
    requires
        is_double_decode_of_zero_read(s, e, storage),
    ensures
        expr_sort(s, 1, Seq::empty(), e) == None,
{
    match node_at(s.math.nodes@, *e) {
        Some(Expr::Decode { from, bits }) => {
            assert(from == storage);
            assert(is_quantized_zero_read(s, &bits, storage));
            lemma_quantized_zero_read_has_real_sort(s, &bits, storage);
            assert(expr_sort(s, 1, Seq::empty(), &bits) == Some(Sort::Real));
            reveal_with_fuel(expr_sort, 2);
            assert(expr_sort(s, 1, Seq::empty(), e) == None);
        },
        _ => {
            assert(false);
        },
    }
}

/// `Decode` is for integer bit codes; a literal code has the storage's scalar sort.
proof fn lemma_zero_code_decode_has_real_sort(s: &OpSpec, e: &ValueId, storage: Storage)
    requires
        is_zero_code_decode(s, e, storage),
        !storage.integer(),
    ensures
        expr_sort(s, 1, Seq::empty(), e) == Some(Sort::Real),
{
    match node_at(s.math.nodes@, *e) {
        Some(Expr::Decode { from, bits }) => {
            assert(from == storage);
            assert(expr_sort(s, 1, Seq::empty(), &bits) == Some(Sort::Int));
            assert(scalar_sort(storage) == Sort::Real);
            reveal_with_fuel(expr_sort, 2);
            assert(expr_sort(s, 1, Seq::empty(), e) == Some(Sort::Real));
        },
        _ => {
            assert(false);
        },
    }
}

/// Canonical coordinates of `Storage::E2m1x2` are logical four-bit lanes. A legacy rank-one
/// packed `E2m1x2` `InOut` buffer with one packed byte maps to canonical logical shape `[2]`.
/// Slot-0 protection covers only lane `[0]`; lane `[1]` is unprotected and requires a physical
/// write, so whole-byte preservation fails `effects_satisfied`. Legacy conversion must therefore
/// reject protected rank-one packed `InOut` buffers instead of applying this mapping.
proof fn lemma_packed_rank_one_protected_two_lane_conflict(
    s: &OpSpec,
    inp: &InputState,
    exec: &Execution,
)
    requires
        0 < s.domain.buffers@.len(),
        s.domain.buffers@[0].dtype == Storage::E2m1x2,
        s.domain.buffers@[0].shape@.len() == 1,
        s.domain.buffers@[0].shape@[0] == (Extent::Const { val: 2 }),
        access_at(s, 0) == Some(Access::InOut),
        null_slot_protected_at(s, 0),
        forall|id: u32, coords: Shape|
            #![trigger (exec.writes)(id, coords)]
            (exec.writes)(id, coords) == 0nat,
    ensures
        protected_location(s, 0, seq![0int]),
        !protected_location(s, 0, seq![1int]),
        buffer_shape(s, inp, 0) =~= seq![2int],
        !effects_satisfied(s, inp, exec),
{
    assert(buffer_shape(s, inp, 0) =~= seq![2int]);
    assert(null_slot_protected_at(s, 0));
    assert(protected_location(s, 0, seq![0int]));
    assert(!protected_location(s, 0, seq![1int]));
    assert(inside(seq![2int], seq![1int]));
    assert(access_at(s, 0) == Some(Access::InOut));
    assert((exec.writes)(0u32, seq![1int]) == 0nat);
    if effects_satisfied(s, inp, exec) {
        assert((exec.writes)(0u32, seq![1int]) == 1nat);
        assert(false);
    }
    assert(!effects_satisfied(s, inp, exec));
}

proof fn lemma_u32_id_round_trip(i: int)
    requires
        0 <= i < 4294967296,
    ensures
        (i as u32) as int == i,
{
}

proof fn lemma_admitted_id_lookup_lossless(i: int, j: int)
    requires
        0 <= i < 4294967296,
        0 <= j < 4294967296,
        (i as u32) == (j as u32),
    ensures
        i == j,
{
    lemma_u32_id_round_trip(i);
    lemma_u32_id_round_trip(j);
}

proof fn lemma_declared_dim_index_round_trips(s: &OpSpec, id: int)
    requires
        domain_well_formed(s),
        0 <= id < s.domain.dims@.len(),
    ensures
        (id as u32) as int == id,
{
    assert(s.domain.dims@.len() <= 4294967296);
    lemma_u32_id_round_trip(id);
}

proof fn lemma_declared_scalar_index_round_trips(s: &OpSpec, sid: int)
    requires
        domain_well_formed(s),
        0 <= sid < s.domain.scalars@.len(),
    ensures
        (sid as u32) as int == sid,
{
    assert(s.domain.scalars@.len() <= 4294967296);
    lemma_u32_id_round_trip(sid);
}

proof fn lemma_declared_buffer_index_round_trips(s: &OpSpec, bid: int)
    requires
        domain_well_formed(s),
        0 <= bid < s.domain.buffers@.len(),
    ensures
        (bid as u32) as int == bid,
{
    assert(s.domain.buffers@.len() <= 4294967296);
    lemma_u32_id_round_trip(bid);
}

proof fn lemma_declared_dim_lookup_lossless(s: &OpSpec, i: int, j: int)
    requires
        domain_well_formed(s),
        0 <= i < s.domain.dims@.len(),
        0 <= j < s.domain.dims@.len(),
        (i as u32) == (j as u32),
    ensures
        i == j,
{
    lemma_declared_dim_index_round_trips(s, i);
    lemma_declared_dim_index_round_trips(s, j);
}

proof fn lemma_declared_scalar_lookup_lossless(s: &OpSpec, i: int, j: int)
    requires
        domain_well_formed(s),
        0 <= i < s.domain.scalars@.len(),
        0 <= j < s.domain.scalars@.len(),
        (i as u32) == (j as u32),
    ensures
        i == j,
{
    lemma_declared_scalar_index_round_trips(s, i);
    lemma_declared_scalar_index_round_trips(s, j);
}

proof fn lemma_declared_buffer_lookup_lossless(s: &OpSpec, i: int, j: int)
    requires
        domain_well_formed(s),
        0 <= i < s.domain.buffers@.len(),
        0 <= j < s.domain.buffers@.len(),
        (i as u32) == (j as u32),
    ensures
        i == j,
{
    lemma_declared_buffer_index_round_trips(s, i);
    lemma_declared_buffer_index_round_trips(s, j);
}

proof fn lemma_oversized_declaration_table_rejected(s: &OpSpec)
    requires
        s.domain.dims@.len() > 4294967296,
    ensures
        !domain_well_formed(s),
        !well_formed(s),
        !spec_valid(s),
{
    assert(s.domain.dims@.len() > 4294967296);
    assert(!(s.domain.dims@.len() <= 4294967296));
    assert(!domain_well_formed(s));
    assert(!well_formed(s));
    assert(!spec_valid(s));
}

proof fn lemma_oversized_scalar_table_rejected(s: &OpSpec)
    requires
        s.domain.scalars@.len() > 4294967296,
    ensures
        !domain_well_formed(s),
        !well_formed(s),
        !spec_valid(s),
{
    assert(s.domain.scalars@.len() > 4294967296);
    assert(!(s.domain.scalars@.len() <= 4294967296));
    assert(!domain_well_formed(s));
    assert(!well_formed(s));
    assert(!spec_valid(s));
}

proof fn lemma_oversized_buffer_table_rejected(s: &OpSpec)
    requires
        s.domain.buffers@.len() > 4294967296,
    ensures
        !domain_well_formed(s),
        !well_formed(s),
        !spec_valid(s),
{
    assert(s.domain.buffers@.len() > 4294967296);
    assert(!(s.domain.buffers@.len() <= 4294967296));
    assert(!domain_well_formed(s));
    assert(!well_formed(s));
    assert(!spec_valid(s));
}

} // verus!
