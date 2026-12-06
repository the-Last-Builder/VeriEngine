//! Verified hardware backends and composable local and distributed cache engines.
#![cfg_attr(
    not(verus_only),
    allow(
        unused_variables,
        unused_imports,
        unused_mut,
        dead_code,
        non_shorthand_field_patterns,
    )
)]
pub mod backends;
pub mod engine;

pub use vericache_kernel::{catalog, frame, kernel, provenance, spec, timeline};
