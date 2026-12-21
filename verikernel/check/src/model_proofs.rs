//! Proof lemmas migrated out of pure-spec `verikernel-model`.
//!
//! Every leaf submodule here exports `proof fn`s only (zero `pub spec fn`s, types,
//! or nested `pub mod`s) so callers may glob-import both `verikernel_model::...::*`
//! and `crate::model_proofs::...::*` without namespace collisions.
pub mod address;
pub mod counted_loop;
pub mod effects;
pub mod effects_ownership;
pub mod effects_ownership_image;
pub mod effects_store;
pub mod footprint;
pub mod fragments;
pub mod geometry;
pub mod global_effects;
pub mod hardware;
pub mod hardware_envelope;
pub mod hardware_envelope_norm;
pub mod hardware_envelope_shift;
pub mod hardware_ex2;
pub mod hardware_inner_product;
pub mod hardware_packed;
pub mod hardware_rounding;
pub mod hardware_tensor;
pub mod ideal;
pub mod ideal_grid;
pub mod interference;
pub mod launch_placement;
pub mod operational;
pub mod operational_bounds;
pub mod operational_events;
pub mod operational_state;
pub mod operational_step;
pub mod peer;
pub mod satisfaction;
pub mod satisfaction_bridge;
pub mod satisfaction_grid;
pub mod satisfaction_grid_memory;
pub mod satisfaction_grouped;
pub mod satisfaction_grouped_work;
pub mod satisfaction_realization;
pub mod satisfaction_realization_history;
pub mod satisfaction_realization_packet;
pub mod satisfaction_realization_timeline;
pub mod visibility;
pub mod warp;
pub mod warp_descriptor;
pub mod warp_matrix;
pub mod warp_retirement;
pub mod warp_rounds;
