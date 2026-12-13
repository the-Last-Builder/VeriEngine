//! Formal concurrency and provenance token core for VeriCache.
//!
//! Modules in dependency order:
//! - `domain`: abstract domain types (`Loc`, `Event`, `Value`, `Observer`, `Share`).
//! - `space`: read/write access sets, conflicts, and effect relations.
//! - `order`: strict partial orders and predecessor-closed sets.
//! - `history`: the `History` state machine and `race_free`.
//! - `value`: execution runs, `every_event_isolated`, and `read_returns_last_write`.
//! - `tracked`: `HistoryTokens` VerusSync tokenized state machine.
//! - `write_once`: write-once persistent key-value map tokens (`WriteOnceTokens`).
//! - `storage_domain`: concrete slot-level storage domain (`TransferDomain`, `SlotLoc`, `SlotRef`, effects).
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

pub mod domain;
pub mod history;
pub mod order;
pub mod space;
pub mod storage_domain;
pub mod tracked;
pub mod value;
pub mod write_once;
