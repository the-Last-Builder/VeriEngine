//! Curated public theorem catalog over `verimath_model`'s declarative specifications.
//!
//! All executable checkers and downstream proof libraries consume verified mathematical
//! laws from this catalog and [`crate::model_proofs`] rather than embedding proofs in the
//! declarative specification model.
//!
//! ## Domains
//! - [`algebra`]: verified rational expression canonicalization (`canonicalize_algebraic_core`,
//!   `canonicalize_bitwise_core`) and magnitude-dual construction (`magnitude_dual_core`).
//! - [`number`]: exact rational (`SpecRat`) and dyadic (`CoreDy`) definition, order, and arithmetic
//!   laws (`lemma_rat_defs`, `lemma_dy_to_rat_def`, `lemma_dy_int_to_rat_def`, `lemma_rat_abs`,
//!   `lemma_rat_compare`, `lemma_rat_add`, `lemma_rat_sub`, `lemma_rat_mul`).
//! - [`numerics`]: verified `SpecRat` ring-algebra lemmas, outward-rounded `CoreDy` arithmetic,
//!   concave affine certification, and pointwise error envelopes (`crate::numerics::*`).
//! - [`analysis`]: completed real (`Cut`) order, ring/field, limit, square root, Taylor series,
//!   exponential, logarithm, native-point, and weighted exponential-sum variation/range/residual laws.
//! - [`rounding`]: IEEE-754 F32 nearest-even cells, error bounds, completed-real rounding, and
//!   integer-code floor/nearest laws (`f32`, `interval`, `completed`, `codes`, and executable interval certifiers).
//! - [`opspec`]: power-of-two/dyadic scaling, Taylor polynomials, `Quantity` agreement, inner-product,
//!   and grouped exponential-weighted expression graph laws.
//! - [`verigraph`]: multi-kernel decomposition satisfaction (`verify_graph_decomposition`), exact
//!   cut live-out projection (`extract_cut_spec`), structural well-formedness, and equivalence lemmas.
/// Verified rational expression canonicalization and magnitude-dual laws.
pub mod algebra {
    pub use crate::algebra::{
        canonicalize_algebraic_core, canonicalize_bitwise_core, magnitude_dual_core,
    };
}

/// Exact rational (`SpecRat`) and dyadic (`CoreDy`) definition, order, and arithmetic laws.
pub mod number {
    pub use crate::model_proofs::number::*;
    pub use crate::model_proofs::rounding::f32::*;
}

/// Verified `SpecRat` ring-algebra lemmas, outward-rounded `CoreDy` arithmetic, and error envelopes.
pub mod numerics {
    pub use crate::numerics::*;
}

/// Completed real (`Cut`) order, ring/field, transcendental, and weighted-sum laws.
pub mod analysis {
    pub use crate::model_proofs::analysis::addition::*;
    pub use crate::model_proofs::analysis::cut::*;
    pub use crate::model_proofs::analysis::exponential::*;
    pub use crate::model_proofs::analysis::limits::*;
    pub use crate::model_proofs::analysis::logarithm::*;
    pub use crate::model_proofs::analysis::multiplication::*;
    pub use crate::model_proofs::analysis::native::*;
    pub use crate::model_proofs::analysis::positive::*;
    pub use crate::model_proofs::analysis::quotient::*;
    pub use crate::model_proofs::analysis::ring::*;
    pub use crate::model_proofs::analysis::root::*;
    pub use crate::model_proofs::analysis::series::*;
    pub use crate::model_proofs::analysis::variation::*;
    pub use crate::model_proofs::analysis::weighted::*;
    pub use crate::model_proofs::analysis::weighted_range::*;
    pub use crate::model_proofs::analysis::weighted_residual::*;
}

/// IEEE-754 F32 and completed-real interval rounding laws.
pub mod rounding {
    pub use crate::model_proofs::rounding::f32::*;
    pub use crate::model_proofs::rounding::{codes, completed, f32, interval};
    pub use crate::numerics::rounding::{f32_cell, inverse_log_rounds_to, inverse_sqrt_rounds_to};
}

/// OpSpec value scaling, Taylor polynomial, `Quantity`, inner-product, and weighted-graph laws.
pub mod opspec {
    pub use crate::model_proofs::opspec::{
        agreement, application, exponential, grouped, indexed, inner_product, quantity, score,
        value, weighted,
    };
}

/// Verified multi-kernel `VeriGraph` decomposition, cut extraction, and graph equivalence laws.
pub mod verigraph {
    pub use crate::verigraph::extract::extract_cut_spec;
    pub use crate::verigraph::lemmas::*;
    pub use crate::verigraph::verify::verify_graph_decomposition;
    pub use crate::verigraph::well_formed::{check_graph_well_formed, check_spec_well_formed};
}
