//! Single-thread launch and the three positional pointers and their tables.
use super::contract::*;
use super::layout::*;
use crate::access::same_bytes;
use verikernel_format::emit::byte_in_range;
use verikernel_model::effects::element::*;
use verikernel_model::launch::*;
use verikernel_model::satisfaction::general_contract::*;
use verikernel_model::satisfaction::*;
use verimath_model::opspec::OpSpec;
use vstd::prelude::*;

verus! {

pub open spec fn kind(i: int, n: u32) -> CoreParamKind {
    if i < 3 {
        CoreParamKind::Ptr { buf_id: i as u32 }
    } else {
        CoreParamKind::PeerPtrTable { buf_id: (i - 3) as u32, rank_count: n }
    }
}

pub open spec fn launch_ok(p: Plan, s: &OpSpec, l: &CoreLaunch, target: TargetArch) -> bool {
    &&& peer::parameters_valid(s, l, p.world_size as nat)
    &&& l.target_arch == target
    &&& forall|i: int|
        0 <= i < 3 ==> #[trigger] l.block[i] == 1 && l.grid[i] == (DimExpr::Const { val: 1 })
    &&& l.tensor_maps@.len() == 0 && l.shared_regions@.len() == 0
    &&& l.static_smem_bytes == 0 && l.dynamic_smem_bytes == 0
    &&& l.params@.len() == 6
    &&& forall|i: int| 0 <= i < 6 ==> (#[trigger] l.params@[i]).kind == kind(i, p.world_size)
}

fn symbol(name: &[u8]) -> (ok: bool)
    ensures
        ok ==> kernel_symbol(name@),
{
    if name.is_empty() || (name.len() == 1 && name[0] == b'_') || (name.len() >= 2 && name[0]
        == b'L' && name[1] == b'_') {
        return false;
    }
    let mut i = 0;
    while i < name.len()
        invariant
            i <= name.len(),
            forall|j: int|
                0 <= j < i ==> {
                    let c = #[trigger] name@[j];
                    b'A' <= c <= b'Z' || b'a' <= c <= b'z' || c == b'_' || (j > 0 && b'0' <= c
                        <= b'9')
                },
        decreases name.len() - i,
    {
        let c = name[i];
        if !(byte_in_range(c, b'A', b'Z') || byte_in_range(c, b'a', b'z') || c == b'_' || (i > 0
            && byte_in_range(c, b'0', b'9'))) {
            return false;
        }
        i += 1;
    }
    true
}

fn parameters(l: &CoreLaunch, n: u32) -> (ok: bool)
    ensures
        ok ==> {
            &&& l.params@.len() == 6 && param_area_bytes(l.params@) == 48
            &&& forall|i: int|
                0 <= i < 6 ==> {
                    let d = #[trigger] &l.params@[i];
                    &&& d.param_id == i && d.kind == kind(i, n)
                    &&& kernel_symbol(d.name@) && d.name@ != l.entry_name@
                }
            &&& forall|i: int, j: int|
                0 <= i < j < 6 ==> (#[trigger] l.params@[i]).name@ != (
                #[trigger] l.params@[j]).name@
        },
{
    if l.params.len() != 6 {
        return false;
    }
    let mut i = 0usize;
    while i < 6
        invariant
            i <= 6,
            l.params@.len() == 6,
            param_area_bytes(l.params@.take(i as int)) == 8 * i,
            forall|k: int|
                0 <= k < i ==> {
                    let d = #[trigger] &l.params@[k];
                    &&& d.param_id == k && d.kind == kind(k, n)
                    &&& kernel_symbol(d.name@) && d.name@ != l.entry_name@
                },
            forall|j: int, k: int|
                0 <= j < k < i ==> (#[trigger] l.params@[j]).name@ != (
                #[trigger] l.params@[k]).name@,
        decreases 6 - i,
    {
        let d = &l.params[i];
        if d.param_id as usize != i || !symbol(&d.name) || same_bytes(&d.name, &l.entry_name) {
            return false;
        }
        match d.kind {
            CoreParamKind::Ptr { buf_id } if i < 3 && buf_id as usize == i => {},
            CoreParamKind::PeerPtrTable { buf_id, rank_count } if i >= 3 && buf_id as usize == i - 3
                && rank_count == n => {},
            _ => return false,
        }
        let mut j = 0usize;
        while j < i
            invariant
                j <= i < 6,
                l.params@.len() == 6,
                d == &l.params@[i as int],
                forall|k: int| 0 <= k < j ==> (#[trigger] l.params@[k]).name@ != d.name@,
            decreases i - j,
        {
            if same_bytes(&d.name, &l.params[j].name) {
                return false;
            }
            j += 1;
        }
        proof {
            let prefix = l.params@.take(i + 1);
            assert(prefix.drop_last() =~= l.params@.take(i as int));
            assert(prefix.last() == *d);
            assert(param_area_bytes(prefix) == 8 * (i + 1));
        }
        i += 1;
    }
    assert(l.params@.take(6) =~= l.params@);
    true
}

pub(super) fn check(p: Plan, s: &OpSpec, l: &CoreLaunch, target: TargetArch) -> (ok: bool)
    requires
        p.valid(),
        storage(p, s),
    ensures
        ok ==> launch_ok(p, s, l, target),
{
    if !matches!((l.target_arch,target),
        (TargetArch::Sm90a, TargetArch::Sm90a) | (TargetArch::Sm120a, TargetArch::Sm120a))
        || !l.tensor_maps.is_empty() || !l.shared_regions.is_empty() || l.maxnreg.is_some()
        || l.max_smem_limit != 0 || l.static_smem_bytes != 0 || l.dynamic_smem_bytes != 0
        || !symbol(&l.entry_name) || !parameters(l, p.world_size) {
        return false;
    }
    let mut i = 0usize;
    while i < 3
        invariant
            i <= 3,
            forall|k: int|
                0 <= k < i ==> #[trigger] l.block[k] == 1 && l.grid[k] == (DimExpr::Const {
                    val: 1,
                }),
        decreases 3 - i,
    {
        if l.block[i] != 1 || !matches!(l.grid[i],DimExpr::Const { val: 1 }) {
            return false;
        }
        i += 1;
    }
    proof {
        assert forall|b: int| 0 <= b < 3 implies {
            let d = #[trigger] l.params@[b];
            &&& transferable(s.domain.buffers@[b].dtype)
            &&& d.kind == (CoreParamKind::Ptr { buf_id: b as u32 })
        } by {}
        assert(peer::parameters_valid(s, l, p.world_size as nat));
    }
    true
}

} // verus!
