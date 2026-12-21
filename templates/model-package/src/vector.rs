//! Arithmetic shared by attention and the recurrent gate. Every launch
//! operates on one immutable input region and distinct scratch outputs.
use crate::artifacts::{Kernel, Kernels};
use veriengine::step::{DType, OpBuilder, ParamIdx, ResourceSlice as Slice};

pub(crate) fn local(o: &mut OpBuilder, name: &str, n: u64) -> Slice {
    Slice::local(o.local(name, DType::F32, [n]))
}

pub(crate) struct Vector<'a> {
    pub op: &'a mut OpBuilder,
    pub kernels: &'a Kernels,
    pub active: ParamIdx,
    pub min: u64,
    pub max: u64,
}

pub(crate) struct Scratch {
    scaled: Slice,
    even: Slice,
    odd: Slice,
    factor: Slice,
    previous: Slice,
    next: Slice,
}

impl Scratch {
    pub fn new(o: &mut OpBuilder, n: u64, inverse_size: u64) -> Self {
        Self {
            scaled: local(o, "scaled", n),
            even: local(o, "even", n),
            odd: local(o, "odd", n),
            factor: local(o, "factor", inverse_size),
            previous: local(o, "previous", inverse_size),
            next: local(o, "next", inverse_size),
        }
    }
}

impl Vector<'_> {
    pub fn run<const N: usize>(&mut self, kernel: Kernel, n: u64, args: [Slice; N]) {
        kernel
            .launch(self.op, n.div_ceil(32), if n == 1 { 1 } else { 32 }, args)
            .when(self.active, self.min, self.max);
    }

    /// Compute exp(dot / sqrt(32)) or 1 + exp(-gate) using the same
    /// degree-nine polynomial at one quarter of the argument.
    pub fn exponential(&mut self, s: &Scratch, input: Slice, n: u64, gate: bool) -> Slice {
        let k = self.kernels;
        let first = if gate { k.scale_gate } else { k.scale_scores };
        self.run(first, n, [input, s.scaled.clone()]);
        self.run(k.exp_start, n, [s.scaled.clone(), s.even.clone()]);
        let (mut acc, mut dst) = (s.even.clone(), s.odd.clone());
        for kernel in k.horner {
            self.run(kernel, n, [s.scaled.clone(), acc.clone(), dst.clone()]);
            std::mem::swap(&mut acc, &mut dst);
        }
        self.run(k.square, n, [acc.clone(), dst.clone()]);
        let last = if gate { k.square_plus_one } else { k.square };
        self.run(last, n, [dst, acc.clone()]);
        acc
    }

    /// Each Newton iteration squares the relative error in real arithmetic.
    /// The deterministic attention denominator lies in [0.13, 1024].
    /// For the sigmoid it lies in [1, 4].
    pub fn reciprocal(&mut self, s: &Scratch, denominator: Slice, gate: bool) -> Slice {
        let k = self.kernels;
        let (seed, n, steps) = if gate {
            (k.quarter, 32, 6)
        } else {
            (k.seed, 1, 18)
        };
        let (mut prev, mut next) = (s.previous.clone(), s.next.clone());
        self.run(seed, n, [denominator.clone(), prev.clone()]);
        for _ in 0..steps {
            self.run(
                k.correction,
                n,
                [denominator.clone(), prev.clone(), s.factor.clone()],
            );
            self.run(
                k.multiply,
                n,
                [s.factor.clone(), prev.clone(), next.clone()],
            );
            std::mem::swap(&mut prev, &mut next);
        }
        prev
    }
}
