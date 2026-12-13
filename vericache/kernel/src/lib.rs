//! Verified hardware-independent slot monitor, provenance, timeline, catalog,
//! read-only slab, and RDMA capability kernel for VeriCache.
#![forbid(unsafe_code)]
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
pub mod monitor;
pub mod provenance;
pub mod rdma;
pub mod ro_slab;
pub mod slot;
pub mod timeline;
pub mod types;
