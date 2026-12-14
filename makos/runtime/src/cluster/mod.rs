//! Pure-CPU parent cluster coordinator (`ClusterRunner`), lockstep continuous-batching backend
//! (`ClusterBackend`), and isolated 1-GPU OS worker process entrypoint (`try_run_worker_from_env`).

pub(crate) mod backend;
pub(crate) mod protocol;
pub(crate) mod runner;
pub(crate) mod worker;

pub use backend::{ClusterCheckpoint, ClusterLease, spawn_cluster_scheduler_with};
pub use runner::{ClusterRunner, cluster_plan_window_end};
pub use worker::try_run_worker_from_env;
