//! Shared math fixtures and small power-of-two helper lemmas for OpSpec proof tests.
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

// Only the concrete witnesses choose table positions. Layouts follow the roots
// and accept any ordered table, including shared operands and unused nodes.
pub(super) fn int_math(int_val: i64) -> (math: Math)
    ensures
        graph_ordered(math.nodes@),
        math.outputs@.len() == 1,
        math.outputs@[0].target == 0,
        node_at(math.nodes@, math.outputs@[0].body) == Some(Expr::IntLit { int_val }),
{
    Math {
        nodes: vec![Expr::IntLit { int_val }],
        outputs: vec![OutputDef { target: 0, body: ValueId { node: 0, output: 0 } }],
    }
}

pub(super) proof fn lemma_pow2_small()
    ensures
        pow2(0) == 1nat,
        pow2(1) == 2nat,
        pow2(2) == 4nat,
        pow2(3) == 8nat,
        pow2(4) == 16nat,
        pow2(5) == 32nat,
        pow2(6) == 64nat,
        pow2(7) == 128nat,
        pow2(8) == 256nat,
{
    broadcast use vstd::arithmetic::power::lemma_pow0;

    lemma_pow2(0);
    assert(pow2(0) == 1nat);
    lemma_pow2_unfold(1);
    assert(pow2(1) == 2nat);
    lemma_pow2_unfold(2);
    assert(pow2(2) == 4nat);
    lemma_pow2_unfold(3);
    assert(pow2(3) == 8nat);
    lemma_pow2_unfold(4);
    assert(pow2(4) == 16nat);
    lemma_pow2_unfold(5);
    assert(pow2(5) == 32nat);
    lemma_pow2_unfold(6);
    assert(pow2(6) == 64nat);
    lemma_pow2_unfold(7);
    assert(pow2(7) == 128nat);
    lemma_pow2_unfold(8);
    assert(pow2(8) == 256nat);
}

pub(super) proof fn lemma_real_dy_small()
    ensures
        real_dy(CoreDy { m: 0, e: 0 }) == 0real,
        real_dy(CoreDy { m: 1, e: 0 }) == 1real,
        real_dy(CoreDy { m: 2, e: 0 }) == 2real,
{
    lemma_pow2_small();
    let d0 = CoreDy { m: 0, e: 0 };
    let d1 = CoreDy { m: 1, e: 0 };
    let d2 = CoreDy { m: 2, e: 0 };
    number_proofs::lemma_dy_to_rat_def(d0);
    number_proofs::lemma_dy_to_rat_def(d1);
    number_proofs::lemma_dy_to_rat_def(d2);
    let r0 = verimath_model::dy_to_rat(d0);
    let r1 = verimath_model::dy_to_rat(d1);
    let r2 = verimath_model::dy_to_rat(d2);
    assert(r0.num == 0 && r0.den == 1nat);
    assert(r1.num == 1 && r1.den == 1nat);
    assert(r2.num == 2 && r2.den == 1nat);
    assert(real_dy(d0) == r0.num as real / r0.den as real);
    assert(real_dy(d1) == r1.num as real / r1.den as real);
    assert(real_dy(d2) == r2.num as real / r2.den as real);
    assert(r0.num as real == 0real && r0.den as real == 1real);
    assert(r1.num as real == 1real && r1.den as real == 1real);
    assert(r2.num as real == 2real && r2.den as real == 1real);
    assert(real_dy(d0) == 0real);
    assert(real_dy(d1) == 1real);
    assert(real_dy(d2) == 2real);
}

pub(super) proof fn lemma_ue8m0_decode()
    ensures
        Storage::Ue8m0.decode(127) == 1real,
        Storage::Ue8m0.decode(128) == 2real,
        Storage::Ue8m0.finite(127),
        Storage::Ue8m0.finite(128),
{
    lemma_pow2_small();
    assert(two(0) == 1real);
    assert(two(1) == 2real);
    assert(Storage::Ue8m0.decode(127) == 1real);
    assert(Storage::Ue8m0.decode(128) == 2real);
    assert(Storage::Ue8m0.finite(127));
    assert(Storage::Ue8m0.finite(128));
}

pub open spec fn no_tensor_input() -> InputState {
    InputState {
        dims: |id: u32| 0int,
        scalar_bits: |id: u32| 0int,
        tensors: |id: u32| bit_tensor(Seq::empty(), true, |p: Shape| 0int),
    }
}

} // verus!
