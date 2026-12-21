//! Certified indirect memory operations and warp reductions over symbolic rows.
use crate::scalar::verdict::*;
use binding::Location;
use ownership::*;
use verikernel_format::emit::lower_and_encode_ptx;
use verikernel_format::launch::read_launch;
use verikernel_format::operator::read_spec;
use verikernel_format::program::read_program;
use verikernel_model::effects::*;
use verikernel_model::global_effects::*;
use verikernel_model::ideal::*;
use verikernel_model::interference::*;
use verikernel_model::ir::*;
use verikernel_model::launch::{CoreLaunch, DimExpr, TargetArch};
use verikernel_model::operational::*;
use verikernel_model::satisfaction::{general as g, *};
use verimath_model::analysis::Cut;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::value_quantity as quantity;
use verimath_model::opspec::*;
use verimath_model::{CoreDy, CoreValueRange};
use vstd::prelude::*;

mod address;
mod binding;
mod budget;
mod code;
mod compare;
mod completed;
mod completion;
mod contract;
mod control;
mod coverage;
mod domain;
mod float;
mod formula;
mod gated_elementwise;
mod image;
mod integer;
mod interval;
mod lane;
mod launch;
mod layout;
mod load;
mod matrix;
mod ownership;
mod pair_rotate_scatter;
mod rounding;
mod row_normalize;
mod samples;
mod store;
mod table_gather;
mod trace;

verus! {

pub fn try_verify(s: &[u8], p: &[u8], l: &[u8]) -> (out: Option<Vec<u8>>)
    ensures
        out is Some ==> certified(s@, p@, l@, out->Some_0@),
{
    let Ok(spec) = read_spec(s) else {
        return None;
    };
    if spec.domain.dims.len() != 1 || spec.domain.scalars.len() != 1 || spec.math.outputs.len() != 1
        || spec.domain.buffers.len() > 16 || spec.math.nodes.len() > 256 || !contract::check(
        &spec,
    ) {
        return None;
    }
    let Ok(prog) = read_program(p) else {
        return None;
    };
    let Ok(launch) = read_launch(l) else {
        return None;
    };
    let Ok((m, ptx)) = lower_and_encode_ptx(&launch, &prog) else {
        return None;
    };
    proof {
        assert(m.lines@ == kernel_lines(&prog));
    }
    if launch::check(&spec, &prog, &launch, &m, false) && (table_gather::verify(
        &spec,
        &prog,
        &launch,
        &m,
    ) || gated_elementwise::verify(&spec, &prog, &launch, &m) || pair_rotate_scatter::verify(
        &spec,
        &prog,
        &launch,
        &m,
    )) {
        return Some(ptx);
    }
    if launch::check(&spec, &prog, &launch, &m, true) && row_normalize::verify(
        &spec,
        &prog,
        &launch,
        &m,
    ) {
        return Some(ptx);
    }
    None
}

} // verus!
