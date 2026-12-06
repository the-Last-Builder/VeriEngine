//! Shared transfer identities, permissions, memory capabilities, and wire protocol.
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
pub mod context;
pub mod domain;
pub mod memory;
pub mod transport;
