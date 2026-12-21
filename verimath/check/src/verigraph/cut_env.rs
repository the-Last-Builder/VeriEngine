//! Completed-real (`Cut`) dual-scale error-envelope algebra for `VeriGraph`.
//!
//! Directed dyadic bounds cover arithmetic, nonlinear functions, explicit
//! casts, exact branch selection and reductions. Storage tolerances and
//! rounding are composed at each materialized graph slot.
mod cast;
mod directed;
mod division;
mod exp;
mod exp_bounds;
mod lemmas;
mod log;
mod log_bounds;
mod logistic;
mod logistic_slope;
mod ops;
mod order;
mod secant;
mod selection;
mod sigmoid;
mod silu;
mod sqrt;
mod sqrt_bounds;
mod tanh;
mod trig;
mod unary;

pub(crate) use cast::*;
pub(crate) use division::abs_real_div;
pub(crate) use exp::*;
pub(crate) use log::*;
pub(crate) use selection::*;
pub(crate) use sigmoid::*;
pub(crate) use silu::*;
pub(crate) use sqrt::*;
pub(crate) use tanh::*;
pub use trig::*;

pub(crate) use lemmas::*;
pub(crate) use ops::*;
