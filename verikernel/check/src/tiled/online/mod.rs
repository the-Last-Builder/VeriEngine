//! Operator-agnostic Tiled Online Rescaled-Monoid Reduction verifier.
//!
//! Recognizes and formally verifies both:
//! - single-pass tiled online rescaled-monoid kernels (`WhileLtU32(tile_j, S, Bc)`
//!   with once-per-tile `ex2` rescaling of `(num, mass)`), and
//! - two-pass rescaled-monoid kernels (pass 1 max + pass 2 weighted accumulation),
//!
//! over 1D flattened and multi-dimensional `[B..., H, S, 128]` / `[B..., KV, S, 128]`
//! specs with arbitrary buffer IDs, affine head-group ratio `G = H / KV >= 1`,
//! symbolic or concrete `S`, `Bf16 | F32` output, and `Causal | Full | SlidingWindow` masks.
pub mod dot;
pub mod dot_loop;
pub mod dot_match;
pub mod err;
pub mod err_exp;
pub mod err_online;
pub mod err_rescale;
pub mod err_step;
pub mod loop_acc;
pub mod loop_acc_match;
pub mod loop_acc_weight;
pub mod loop_epilogue;
pub mod loop_max;
pub mod loop_max_match;
pub mod prologue;
pub mod prologue_exec;
pub mod prologue_sym;
pub mod reduce;
pub mod reduce_conflict;
pub mod reduce_grid;
pub mod reduce_helpers;
pub mod reduce_return;
pub mod reduce_return_image;
pub mod reduce_return_static;
pub mod reduce_return_static_image;
mod reduce_tests;
mod reduce_tests_flat;
pub mod single_pass;
pub mod single_pass_match;
pub mod single_pass_tile;
pub mod spec;
pub mod spec_domain;
pub mod spec_eval;
pub mod spec_eval_out;
pub mod spec_flat;
pub mod spec_flat_eval;
pub mod spec_flat_leaf;
pub mod spec_flat_sort;
pub mod spec_md;
pub mod spec_md_eval;
pub mod spec_md_read;
pub mod spec_types;
pub mod steps;
pub mod steps_mem;
pub mod two_pass;
pub mod two_pass_match;

pub use err::*;
pub use err_exp::*;
pub use err_online::*;
pub use err_step::*;
pub use reduce::verify_online_reduce;
pub use spec::*;
