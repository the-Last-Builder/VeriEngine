//! Guarded row tiles, partitioned contractions and warpgroup overlap.
//!
//! `certify` checks symbolic M up to 4096, N in multiples of 32, and
//! one or two K partitions. Each warp owns 32 columns in a single row.
//! `geometry` proves the owner mapping for both one- and four-warp CTAs.
//! Inactive rows skip the dot and store. In an active row, the final
//! K tile supplies two zero operands whenever its index reaches the
//! logical width. The rounding budget uses the padded width and requires
//! BF16 inputs of magnitude at most 1/64.
//!
//! `split_identity` relates the two contiguous half-row views to a
//! full-width dense product. `join_contract` checks that the second
//! call reads the two distinct F32 planes for the same output cell.
//!
//! The asynchronous path has a separate contract. `overlap` describes
//! accumulator forwarding and consumer isolation for an arbitrary
//! pending queue. `wait_check` matches the lowered WGMMA schedule and
//! `service` transfers the reference loop proof to the submitted program.
pub mod arithmetic;
pub mod barrier_times;
pub mod certify;
pub mod clocks;
pub mod collective_times;
pub mod combine;
pub mod contract;
pub mod control_flow;
pub mod dispatch;
pub mod effects;
pub mod epilogue;
pub mod execution;
pub mod expression;
pub mod floating;
pub mod formula;
pub mod geometry;
pub mod grid;
pub mod group_commit;
pub mod group_drain;
pub mod group_fence;
pub mod group_frame;
pub mod group_issue;
pub mod group_match;
pub mod group_results;
pub mod group_retire;
pub mod group_rotation;
pub mod group_state;
pub mod group_transfer;
pub mod guarded;
pub mod identity_step;
pub mod image;
pub mod index;
pub mod inflight;
pub mod issue_witness;
pub mod join_contract;
pub mod join_math;
pub mod load;
pub mod load_service;
pub mod matrix;
pub mod memory;
pub mod op;
pub mod operand;
pub mod overlap;
pub mod ownership;
pub mod pair;
pub mod plan;
pub mod planes;
pub mod prefix;
pub mod prefix_transfer;
pub mod product_cell;
pub mod progress;
pub mod prologue;
pub mod recognize;
pub mod reference_loop;
pub mod rendezvous;
pub mod retention;
pub mod round;
pub mod safety;
pub mod scalar_barrier;
pub mod scalar_frame;
pub mod scalar_issue;
pub mod schedule;
pub mod service;
pub mod setup;
pub mod simulation;
pub mod sites;
pub mod split_identity;
pub mod split_layout;
pub mod split_math;
pub mod split_read;
pub mod split_sum;
pub mod step_relation;
pub mod store;
pub mod symmetry;
pub mod terminal;
pub mod timeline;
pub mod timestamps;
pub mod trace;
pub mod transitions;
pub mod wait_check;
pub mod wait_lowering;
pub mod wait_sites;
pub mod wait_step;
