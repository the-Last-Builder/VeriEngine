//! Cross-thread exclusion at fetch, before any visibility or commit requirement.
use crate::dispatch::*;
use crate::footprint::*;
use crate::global_effects::*;
use crate::interference::*;
use crate::ir::*;
use crate::operational::*;
use crate::visibility::*;
use vstd::prelude::*;

pub mod conditional;

verus! {


} // verus!
