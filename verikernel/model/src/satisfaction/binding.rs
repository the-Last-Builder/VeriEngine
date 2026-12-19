//! Realize each readable input in its declared storage width. An output
//! allocation need not have any initialized bytes before the first store.
use super::*;
use crate::launch::{CoreParamDecl, TargetArch};
use vstd::set_lib::*;

verus! {

pub open spec fn supplies_byte(
    s: &OpSpec,
    inp: &InputState,
    ctx: ThreadContext,
    b: u32,
    a: int,
) -> bool {
    &&& b < s.domain.buffers@.len()
    &&& readable_buffer(s, b as int)
    &&& ctx.params_u64[b] as int <= a < element::end(s, inp, ctx, b)
}

pub open spec fn interval(s: &OpSpec, inp: &InputState, ctx: ThreadContext, b: u32) -> bool {
    let d = buffer_dtype_at(s, b as int);
    &&& ctx.params_u64.dom().contains(b)
    &&& element::supported(d)
    &&& ctx.params_u64[b] as int % element::width(d) as int == 0
    &&& buffer_shape(s, inp, b as int).len() == 1
    &&& element::end(s, inp, ctx, b) <= 18446744073709551616
}

} // verus!
