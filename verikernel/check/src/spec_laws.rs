//! Curated catalog of verified specification laws over pure-spec `verikernel-model`.
//!
//! `verikernel-model` contains purely declarative PTX IR, hardware, operational, and
//! satisfaction specifications (zero `proof fn`s). Every theorem establishing algebraic,
//! structural, numerical, or concurrency properties of those definitions lives here or
//! in `verikernel_format::encoding_lemmas` and is re-exported below by domain:
//!
//! - [`encoding`]: label formatting/injectivity (`lemma_label_form`, `lemma_label_injective`),
//!   structured-to-flat label uniqueness & branch scoping
//!   (`lemma_lower_body_labels_unique_and_scoped`, `lemma_ast_refines_labels_unique_and_scoped`),
//!   and end-to-end PTX byte refinement (`lemma_ptx_refines_program`).
//! - [`operational`]: initial-state & step well-formedness, deterministic trace/event adequacy
//!   (`lemma_trace_events_unique`, `lemma_trace_ends_events_adequate_unique`), scalar resolution,
//!   BF16 load/store effects, and execution prefix composition.
//! - [`geometry`] & [`placement`]: single-thread and multi-CTA grid launch geometry, thread
//!   coordinate bijections, shared-memory placement disjointness, and matrix/descriptor bounds.
//! - [`memory`] (`address`, `effects`, `ownership`, `footprint`, `global_effects`, `interference`,
//!   `visibility`): indexed F32 address bounds, write-set cell ownership and separation,
//!   non-interference, visibility isolation, and grid store readback/completion uniqueness.
//! - [`counted_loop`]: counted-loop header/latch invariants, trip-count progress, and fixed-cost
//!   dynamic iteration/body-state theorems (`iterations::lemma_iterations`,
//!   `iterations::lemma_body_state`).
//! - [`hardware`]: target profile constants (`lemma_profile_log2_e`), `ScalarResult` membership
//!   (`scalar::lemma_from_codes`), F32 rounding/binary/fused singletons, packed BF16/F32 lanes,
//!   shifted-exponential normalization envelopes (`envelope`, `ex2`), inner-product accumulation,
//!   and BF16 tensor MMA decoding & dot feasibility (`tensor`).
//! - [`ideal`]: ideal operator trace prefixes, SFU enclosures, view coherence, and grid transport
//!   output equivalence.
//! - [`warp`]: warp/warpgroup fragment layouts (`fragments`), WGMMA descriptors & operand rows,
//!   matrix load/store values, shuffle peer commits, round memory/word progression, and
//!   retirement proxy visibility.
//! - [`satisfaction`]: single-thread and grid kernel satisfaction introductions, unit/general
//!   bridges (`satisfaction::bridge`), CTA/joint memory framing, barrier/transaction phase
//!   balance, work choices, and grouped realization dispatch/packet/outcome theorems.
pub use crate::model_proofs::address;
pub use crate::model_proofs::counted_loop;
pub use crate::model_proofs::effects;
pub use crate::model_proofs::effects_ownership as ownership;
pub use crate::model_proofs::footprint;
pub use crate::model_proofs::fragments;
pub use crate::model_proofs::geometry;
pub use crate::model_proofs::global_effects;
pub use crate::model_proofs::hardware;
pub use crate::model_proofs::hardware_envelope as envelope;
pub use crate::model_proofs::hardware_ex2 as ex2;
pub use crate::model_proofs::hardware_inner_product as inner_product;
pub use crate::model_proofs::hardware_packed as packed;
pub use crate::model_proofs::hardware_rounding as rounding;
pub use crate::model_proofs::hardware_tensor as tensor;
pub use crate::model_proofs::ideal;
pub use crate::model_proofs::interference;
pub use crate::model_proofs::launch_placement as placement;
pub use crate::model_proofs::operational;
pub use crate::model_proofs::satisfaction;
pub use crate::model_proofs::satisfaction_grid as grid;
pub use crate::model_proofs::satisfaction_grouped as grouped;
pub use crate::model_proofs::satisfaction_realization as realization;
pub use crate::model_proofs::visibility;
pub use crate::model_proofs::warp;
pub use crate::model_proofs::warp_descriptor;
pub use crate::model_proofs::warp_matrix;
pub use crate::model_proofs::warp_retirement;
pub use crate::model_proofs::warp_rounds;
pub use verikernel_format::encoding_lemmas as encoding;
