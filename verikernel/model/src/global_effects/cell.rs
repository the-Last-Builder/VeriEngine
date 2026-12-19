//! An ideal override follows the last store *starting* at an address. A byte
//! follows the last store *covering* it. They agree on a whole logical cell
//! only after proving that no physical store splits that cell.
use super::*;
use crate::effects::element::*;
use verimath_model::opspec::expr::*;

verus! {

pub open spec fn last_start(es: Seq<MemoryEvent>, a: int, last: Option<int>) -> bool {
    match last {
        None => forall|j: int|
            0 <= j < es.len() ==> !(#[trigger] es[j].is_write && es[j].addr == a),
        Some(i) => {
            &&& 0 <= i < es.len() && es[i].is_write && es[i].addr == a
            &&& forall|j: int| i < j < es.len() ==> !(#[trigger] es[j].is_write && es[j].addr == a)
        },
    }
}

/// Repeated stores and arbitrary reads are allowed here. This is neither
/// permission, write coverage nor a restriction on other cells' widths.
pub open spec fn whole(ts: Seq<Seq<MemoryEvent>>, a: int, n: nat) -> bool {
    &&& n > 0
    &&& forall|t: int, i: int|
        occurrence(ts, t, i) ==> {
            let e = #[trigger] ts[t][i];
            e.is_write && (e.addr == a || (e.addr < a + n && a < e.addr + e.width)) ==> e.addr == a
                && e.width == n
        }
}

} // verus!
