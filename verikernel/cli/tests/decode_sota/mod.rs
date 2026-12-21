mod attention;
mod contraction;
mod dense;
mod manifest;
mod matrix_core;
mod package;
mod paged;
mod pages;
mod prefetch;
mod rescale;
mod ring;
mod split_graph;
mod tile;

use verimath::{Contract, CoreDy, CoreValueRange, TolerancePolicy, ToleranceScale};

fn contract(m: i128, e: i64) -> Contract {
    Contract::algebraic(TolerancePolicy::Bounded {
        abs_tol: CoreDy { m, e },
        rel_tol: CoreDy { m: 0, e: 0 },
        scale: ToleranceScale::Exact,
    })
}

fn symmetric(e: i64) -> CoreValueRange {
    CoreValueRange {
        lo: CoreDy { m: -1, e },
        hi: CoreDy { m: 1, e },
    }
}
