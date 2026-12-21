//! Causal grouped-query attention over a bounded physical page table.
//!
//! A query suffix of R rows uses the half-open key range
//! `[0, seq_lens[b] - R + row + 1)`. Each pair of query heads shares
//! one KV head. A table entry selects one of 512 physical pages with
//! 16 tokens per page. Repeated entries are legal. The direct operator
//! accepts a row limit D in `1..=128`, lengths in `D..=4096` and
//! BF16 components of magnitude at most one.
//!
//! The two-call graph splits the logical pages at key 2048. Lengths in
//! `2687..=4096` leave at least 512 eligible keys in the second split,
//! even on the first of 128 suffix rows. Bounding Q and K by 1/8 gives
//! the positive mass bound in `mass`. V retains its unit bound.
//!
//! `certify` proves each kernel against its operator. `composition` and
//! `realization` relate every legal execution to the unsplit reference
//! and construct an execution for every valid input. `graph` binds both
//! operators to their frozen frames, with an absolute error of at most
//! 1/16 on the final output.
pub mod accumulator;
pub mod accuracy;
pub mod address;
pub mod arithmetic;
pub mod binding;
pub mod bits;
pub mod certificate;
pub mod certify;
pub mod check;
pub mod composition;
pub mod coordinates;
pub mod direct;
pub mod distance;
pub mod divide;
pub mod domain;
pub mod entry;
pub mod estimate;
pub mod features;
pub mod folding;
pub mod gather;
pub mod graph;
pub mod graph_dispatch;
pub mod history;
pub mod ideal_graph;
pub mod initial;
pub mod inputs;
pub mod intermediate;
pub mod key;
pub mod layout;
pub mod mask;
pub mod mass;
pub mod materialized;
pub mod merge;
pub mod merge_code;
pub mod merge_exec;
pub mod merge_load;
pub mod nodes;
pub mod normalize;
pub mod number;
pub mod output;
pub mod ownership;
pub mod parameters;
pub mod partition;
pub mod parts;
pub mod passes;
pub mod peak;
pub mod position;
pub mod prefix;
pub mod producers;
pub mod program;
pub mod projection;
pub mod propagation;
pub mod publish;
pub mod ratio;
pub mod realization;
pub mod reference;
pub mod rescale;
pub mod rounded;
pub mod row;
pub mod schedule;
pub mod score;
pub mod setup;
pub mod sfu;
pub mod split_index;
pub mod statistics;
pub mod tensors;
pub mod terms;
pub mod values;
pub mod visit;
pub mod weighted_sum;
pub mod wiring;
