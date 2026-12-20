//! Verified ideal graph inlining (`inline_graph_ideal`), symbolic equivalence checking
//! (`check_expr_equiv`), and exact dependency-diff extraction (`find_dependency_diff`).
mod decode_coords;
mod decode_domain;
mod equiv;
mod equiv_lemmas;
mod extent;
mod inline;
mod shift;
mod subst;
mod subst_lemmas;
mod translate;
mod translate_lemmas;
mod translate_spec;
mod types;

pub(crate) use equiv::*;
pub(crate) use equiv_lemmas::*;
pub(crate) use extent::*;
pub(crate) use inline::*;
pub use types::*;
