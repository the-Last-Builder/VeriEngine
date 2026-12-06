//! Verified cache state, transactions, and the interface for pluggable backends.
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
pub mod catalog;
#[cfg(verus_only)]
pub mod compose;
pub mod frame;
pub mod kernel;
pub mod provenance;
pub mod spec;
pub mod spi;
pub mod timeline;
