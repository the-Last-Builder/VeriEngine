//! Direct peer exchanges over symmetric buffers and system-scope mailboxes.
//!
//! Submit one canonical (storage specification, program, launch) triple
//! per rank to [`check_collective_exchange`]. The local specification fixes
//! the contribution and mailbox projections, shapes, and tolerance. The
//! [`Family`] determines the cross-rank formula. A rank alone carries no
//! single-device functional verdict.
//!
//! For N ranks, shard j starts at byte 16j in each input and output.
//! Each rank has 2N mailbox slices. Sender c writes slice slot*N+c at
//! every other rank. One thread runs on lane zero. All releases precede
//! polling, so the communication needs no cyclic wait for a release.
//!
//! For each legal input, choice stream and delivery profile the checker
//! proves existence and verifies the results of all completed consistent
//! executions with those parameters. A sender's word may first appear
//! on any of four consecutive acquires. Completion depends on that device
//! premise. Missing a sender closes the output guard. Ordered, completed
//! groups carry both slots into the next execution, starting from zero.
//!
//! Reductions accept finite BF16 contributions in [-1, 1]. A balanced
//! FP32 tree followed by one BF16 rounding has absolute error at most
//! N * 4097 / 2^20 against the real sum. Gathering preserves the bits of
//! every finite BF16 value, including either signed zero.
pub mod abi;
pub mod address;
pub mod aggregate;
pub mod agreement;
pub mod barrier;
pub mod binding;
pub mod bytes;
pub mod causality;
pub mod cell;
pub mod certificate;
pub mod contract;
pub mod delivery;
pub mod epoch;
pub mod exchange;
pub mod execution;
pub mod flow;
pub mod footprint;
pub mod geometry;
pub mod history;
pub mod image;
pub mod journal;
pub mod layout;
pub mod mailbox;
mod matching;
pub mod numeric;
pub mod observations;
pub mod profiles;
pub mod program;
mod protocol;
pub mod rank;
pub mod replay;
pub mod rotation;
pub mod sources;
pub mod stamps;
pub mod trace;
pub mod transfer;

pub use epoch::Epoch;
pub use exchange::{check_collective_exchange, CheckedExchange, MailboxRing};
pub use layout::{Family, Layout, Plan};
pub use rank::{CertifiedRank, Error, RankFrames};
