//! One store in a running thread. Only the initial image witnesses the binding;
//! the current image may already contain stores to any of the cells.
use super::*;
use crate::effects::element::*;
use crate::ideal::*;
use verimath_model::analysis::Cut;

verus! {

/// The memory update in `bf16::spec_store` or `spec_store_global_f32`.
/// `word` is the resolved result, not the pre-conversion register.
pub open spec fn write(d: Storage, m: Map<int, int>, a: int, word: int) -> Map<int, int>
    recommends
        supported(d),
{
    if d is Bf16 {
        m.insert(a, word % 256).insert(a + 1, word / 256)
    } else {
        spec_store_u32_le(m, a, word)
    }
}

} // verus!
