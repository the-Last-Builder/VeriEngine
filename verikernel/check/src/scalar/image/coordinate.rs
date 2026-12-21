//! A coordinate family stores buffer identities only. Cell indices, ideal
//! values and per-thread event images are projections, never allocations.
use super::*;
use crate::scalar::float::symbolic::{SymCell, SymFloat, SymRun};
use crate::scalar::replay::ThreadImage;
use verikernel_model::hardware::scalar;
use verimath_check::model_proofs::opspec::value::*;
use verimath_check::model_proofs::rounding::*;
use verimath_check::numerics::affine::{self, Affine, Run};
use verimath_model::{opspec::value::*, rounding::*, CoreDy};

verus! {

/// A write to target[t] of the original source[t], in issue order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Store {
    pub target: u32,
    pub source: u32,
}

/// The same singleton affine interpretation as an ordinary input register.
/// Transport needs no input envelope tighter than the finite F32 domain.
pub open spec fn sample(c: Cell) -> Float {
    let zero = CoreDy { m: 0, e: 0 };
    Float {
        ideal: Affine {
            variable: Some(c),
            run: Run { last: 0, stride: 1, pair: None },
            scale: CoreDy { m: 1, e: 0 },
            bias: zero,
        },
        error: zero,
        bound: CoreDy { m: 1, e: 128 },
    }
}

pub proof fn lemma_sample(c: Cell)
    ensures
        real_dy(sample(c).error) == 0real,
        forall|at: spec_fn(Cell) -> real| #[trigger] affine::eval(sample(c).ideal, at) == at(c),
{
    verimath_check::numerics::lemma_dy_zero_one_rat();
    reveal(affine::series);
    assert(0real / 1real == 0real && 1real / 1real == 1real) by (nonlinear_arith);
}

/// A load must independently prove the cell readable and untouched.
pub proof fn lemma_value(s: &OpSpec, w: Seq<Cell>, f: Seq<Float>, c: Cell)
    requires
        !w.contains(c),
    ensures
        value(s.domain.buffers@, w, f, c, sample(c)),
{
    lemma_sample(c);
    let v = sample(c);
    lemma_dy_scale(v.bound);
    assert(real_dy(v.bound) == two(128)) by (nonlinear_arith)
        requires
            v.bound.m as real == 1real,
            real_dy(v.bound) == v.bound.m as real * two(128),
    ;
    assert(two(104) >= 0real);
    assert forall|at: spec_fn(Cell) -> real, d: Storage, bits: int|
        supported(d) && d.finite(bits) && d.decode(bits) == at(c) implies #[trigger] stored(
        v,
        at,
        d,
        bits,
        Some(Cut::point(at(c))),
    ) by {
        let word = if d == Storage::Bf16 {
            crate::model_proofs::hardware::scalar::lemma_widen_value(bits)
        } else {
            bits
        };
        lemma_f32_range(word);
        assert(abs(at(c)) <= real_dy(v.bound));
        assert(affine::eval(v.ideal, at) == at(c));
    }
}

pub open spec fn bank(regs: Seq<Option<u32>>, t: u32) -> Seq<Option<Float>> {
    Seq::new(
        regs.len(),
        |i: int|
            match regs[i] {
                Some(buffer) => Some(sample(Cell { buffer, index: t })),
                None => None,
            },
    )
}

pub open spec fn writes(stores: Seq<Store>, t: u32) -> Seq<Cell> {
    Seq::new(stores.len(), |i: int| Cell { buffer: stores[i].target, index: t })
}

pub open spec fn values(stores: Seq<Store>, t: u32) -> Seq<Float> {
    Seq::new(stores.len(), |i: int| sample(Cell { buffer: stores[i].source, index: t }))
}

pub open spec fn thread(stores: Seq<Store>, t: u32, steps: nat) -> ThreadImage {
    ThreadImage { steps, writes: writes(stores, t), values: values(stores, t) }
}

pub open spec fn runs(stores: Seq<Store>, n: u64, steps: nat) -> Seq<ThreadImage> {
    Seq::new(n as nat, |t: int| thread(stores, t as u32, steps))
}

/// A symbolic store to `target[t]` carrying a thread-parametric affine float value.
#[derive(Clone, Copy, Debug)]
pub struct SymStore {
    pub target: u32,
    pub value: SymFloat,
}

pub open spec fn sym_bank(regs: Seq<Option<SymFloat>>, t: u32) -> Seq<Option<Float>> {
    Seq::new(
        regs.len(),
        |i: int|
            match regs[i] {
                Some(v) => Some(v.at(t)),
                None => None,
            },
    )
}

pub open spec fn sym_writes(stores: Seq<SymStore>, t: u32) -> Seq<Cell> {
    Seq::new(stores.len(), |i: int| Cell { buffer: stores[i].target, index: t })
}

pub open spec fn sym_values(stores: Seq<SymStore>, t: u32) -> Seq<Float> {
    Seq::new(stores.len(), |i: int| stores[i].value.at(t))
}

pub open spec fn sym_thread(stores: Seq<SymStore>, t: u32, steps: nat) -> ThreadImage {
    ThreadImage { steps, writes: sym_writes(stores, t), values: sym_values(stores, t) }
}

pub open spec fn sym_runs(stores: Seq<SymStore>, n: u64, steps: nat) -> Seq<ThreadImage> {
    Seq::new(n as nat, |t: int| sym_thread(stores, t as u32, steps))
}

/// An untouched input cell loaded through `sym_input` satisfies `image::value`.
pub proof fn lemma_sym_input_value(
    s: &OpSpec,
    w: Seq<Cell>,
    f: Seq<Float>,
    cell: SymCell,
    t: u32,
    v: SymFloat,
)
    requires
        !w.contains(cell.at(t)),
        cell.buffer < s.domain.buffers@.len(),
        v.variable == Some(cell),
        v.run == SymRun::single(),
        real_dy(v.error) == 0real,
        forall|tt: u32, at: spec_fn(Cell) -> real, d: Storage, bits: int|
            (d == Storage::F32 || d == Storage::Bf16) && d.finite(bits) && d.decode(bits) == at(
                cell.at(tt),
            ) && in_range(s.domain.buffers@[cell.buffer as int].value_range, at(cell.at(tt)))
                ==> #[trigger] stored(v.at(tt), at, d, bits, Some(Cut::point(at(cell.at(tt))))),
    ensures
        value(s.domain.buffers@, w, f, cell.at(t), v.at(t)),
{
    let c = cell.at(t);
    assert forall|old: spec_fn(Cell) -> real, d: Storage, bits: int|
        supported(d) && d.finite(bits) && d.decode(bits) == old(c) && (c.buffer
            < s.domain.buffers@.len() ==> in_range(
            s.domain.buffers@[c.buffer as int].value_range,
            old(c),
        )) implies #[trigger] stored(v.at(t), old, d, bits, Some(Cut::point(old(c)))) by {
        assert(d == Storage::F32 || d == Storage::Bf16);
        assert(c.buffer == cell.buffer);
    }
}

} // verus!
