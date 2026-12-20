//! Two-stage tensor-core contraction, prefetched ring, and online rowwise
//! rescaling verifiers across Hopper (`sm_90a`) and Blackwell (`sm_120a`).
pub mod error_p_arith;
pub mod error_p_bf16;
pub mod error_p_cut;
pub mod error_p_cut_tile;
pub mod error_p_epilogue;
pub mod error_p_ex2;
pub mod error_p_hw;
pub mod error_p_rescale;
pub mod error_p_tile_aux;
pub mod error_p_weight;
pub mod error_s1;
pub mod error_s1_const;
pub mod shfl_aux;
pub mod shfl_reduce;
pub mod spec_nd;
pub mod spec_nd_cert;
pub mod spec_nd_eval;
pub mod spec_nd_leaf;
pub mod spec_nd_match;
pub mod spec_nd_step;
pub mod spec_nd_types;
pub mod types;
pub mod v_transpose;
pub mod v_transpose_addr;
pub mod v_transpose_hopper;
pub mod v_transpose_step;
