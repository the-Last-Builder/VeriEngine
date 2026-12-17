//! Mathematical reference evaluation of the shared operator specification.

mod eval;
#[cfg(test)]
mod eval_tests;

pub use eval::{
    ConcreteInputs, EvalError, EvalOutputWithMagnitude, check_output_tolerance, eval_op_spec,
    eval_op_spec_encoded, eval_op_spec_with_magnitude,
};
pub use verikernel_spec_io::MathOp as TensorNode;
pub use verikernel_spec_io::*;
