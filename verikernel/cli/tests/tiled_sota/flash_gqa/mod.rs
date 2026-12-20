//! Two-stage Tensor-Core Causal GQA (`Q*K^T -> Online Softmax -> P*V`)
//! production DSL builders on Hopper `sm_90a` (`WgmmaSs` + `ShflSyncBfly` +
//! `CvtRnBf16x2` + in-SMEM `ldmatrix/stmatrix.trans` + `WgmmaRs`) and
//! Blackwell `sm_120a` (`ldmatrix` + `MmaSync` + `ShflSyncBfly` + `CvtRnBf16x2`
//! + `ldmatrix.trans` + `MmaSync`), authored 100% via native `verimath::#[function]`.

pub mod sm120a;
pub mod sm90a;
mod tests;
