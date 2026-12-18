//! Check one relative row per provider lane before resolving the warp against
//! a placement. The provider order is physical lane order, not address order.
use crate::operands::find_shared_decl;
use crate::scalar::address::{self, shared, AddrBank};
use verikernel_model::ir::Reg32;
use verikernel_model::launch::{placement::*, CoreLaunch, CoreSharedDecl};
use verikernel_model::operational::*;
use verikernel_model::warp::{matrix as warp, rounds::*};
use verimath_model::opspec::OpSpec;
use vstd::prelude::*;

verus! {

pub open spec fn projected(
    l: &CoreLaunch,
    p: Placement,
    pre: ThreadState,
    addr: Reg32,
    row: (u32, u32),
) -> bool {
    let r = binding(l, p, row.0);
    &&& r is Some
    &&& row.1 % 16 == 0
    &&& row.1 + 16 <= r->Some_0.bytes
    &&& spec_current_r(pre, addr) == Ok(r->Some_0.base + row.1)
}

/// Check the entire 16-byte row, not just its first addressable byte.
pub fn provider(l: &CoreLaunch, bank: &AddrBank, addr: Reg32) -> (out: Option<(u32, u32)>)
    ensures
        out is Some ==> {
            let row = out->Some_0;
            &&& shared::resolves(bank, addr, row.0, row.1)
            &&& row.1 % 16 == 0 && row.1 + 16 <= u32::MAX
            &&& forall|s: &OpSpec, p: Placement, ctx: ThreadContext, pre: ThreadState| #[trigger]
                address::placed(s, l, p, bank, ctx, pre) && admissible(l, p) ==> projected(
                    l,
                    p,
                    pre,
                    addr,
                    row,
                )
        },
{
    let (id, offset) = shared::relative(l, bank, addr)?;
    let d = find_shared_decl(l, id)?;
    if offset % 16 != 0 || offset as u64 + 16 > d.count as u64 {
        return None;
    }
    proof {
        let ids = l.shared_regions@.map_values(|d: CoreSharedDecl| d.region_id);
        ids.index_of_first_ensures(id);
        let i = ids.index_of_first(id)->Some_0;
        assert(names(l.shared_regions@, id, i));
        assert forall|s: &OpSpec, p: Placement, ctx: ThreadContext, pre: ThreadState| #[trigger]
            address::placed(s, l, p, bank, ctx, pre) && admissible(l, p) implies projected(
            l,
            p,
            pre,
            addr,
            (id, offset),
        ) by {
            shared::lemma_relative(s, l, p, bank, ctx, pre, addr, id, offset);
            lemma_binding(l, p, i);
        }
    }
    Some((id, offset))
}

pub open spec fn layout(rows: Seq<(u32, u32)>, store: bool) -> bool {
    &&& rows.len() == 32
    &&& forall|i: int| 0 <= i < 32 ==> (#[trigger] rows[i]).0 == rows[0].0
    &&& store ==> forall|i: int, j: int|
        #![trigger rows[i], rows[j]]
        0 <= j < i < 32 ==> rows[i].1 + 16 <= rows[j].1 || rows[j].1 + 16 <= rows[i].1
}

/// Cross-lane checks only. Alignment and declaration bounds come from `provider`.
pub fn valid_layout(rows: &[(u32, u32)], store: bool) -> (ok: bool)
    ensures
        ok == layout(rows@, store),
{
    if rows.len() != 32 {
        return false;
    }
    let mut i = 1;
    while i < 32
        invariant
            rows.len() == 32,
            1 <= i <= 32,
            forall|k: int| 0 <= k < i ==> (#[trigger] rows[k]).0 == rows[0].0,
            store ==> forall|k: int, j: int|
                #![trigger rows[k], rows[j]]
                0 <= j < k < i ==> rows[k].1 + 16 <= rows[j].1 || rows[j].1 + 16 <= rows[k].1,
        decreases 32 - i,
    {
        if rows[i].0 != rows[0].0 {
            return false;
        }
        if store {
            let a = rows[i].1 as u64;
            let mut j = 0;
            while j < i
                invariant
                    rows.len() == 32,
                    j <= i < 32,
                    store,
                    a == rows[i as int].1,
                    forall|k: int|
                        0 <= k < j ==> a + 16 <= (#[trigger] rows[k]).1 || rows[k].1 + 16 <= a,
                decreases i - j,
            {
                let b = rows[j].1 as u64;
                if a < b + 16 && b < a + 16 {
                    return false;
                }
                j += 1;
            }
        }
        i += 1;
    }
    true
}

pub proof fn lemma_layout(
    l: &CoreLaunch,
    p: Placement,
    pre: WarpState,
    addr: Reg32,
    rows: Seq<(u32, u32)>,
    store: bool,
) -> (r: warp::SharedRange)
    requires
        full(pre),
        layout(rows, store),
        forall|i: int| 0 <= i < 32 ==> projected(l, p, pre.threads[i], addr, #[trigger] rows[i]),
    ensures
        binding(l, p, rows[0].0) == Some(r),
        matrix::resolve(l, p, pre, addr) == Some(r),
        warp::valid_rows(r, pre, addr),
        forall|i: int| 0 <= i < 32 ==> #[trigger] warp::rows(pre, addr)[i] == r.base + rows[i].1,
        store ==> warp::disjoint_rows(warp::rows(pre, addr)),
{
    let id = rows[0].0;
    let r = binding(l, p, id)->Some_0;
    lemma_bound_region(l, p, id, r);
    let actual = warp::rows(pre, addr);
    assert forall|i: int| 0 <= i < 32 implies {
        let a = #[trigger] actual[i];
        &&& a == r.base + rows[i].1
        &&& spec_current_r(pre.threads[i], addr) == Ok(a)
        &&& a % 16 == 0 && r.base <= a && a + 16 <= r.base + r.bytes
    } by {
        assert(projected(l, p, pre.threads[i], addr, rows[i]));
    }
    matrix::lemma_resolves(l, p, pre, addr, id, r);
    if store {
        assert forall|i: int, j: int|
            #![trigger actual[i], actual[j]]
            0 <= i < 32 && 0 <= j < 32 && i != j implies actual[i] + 16 <= actual[j] || actual[j]
            + 16 <= actual[i] by {
            assert(actual[i] == r.base + rows[i].1);
            assert(actual[j] == r.base + rows[j].1);
        }
    }
    r
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use verikernel_model::ir::{KernelInst, U32Operand};
    use verikernel_model::launch::{DimExpr, SharedElemKind, TargetArch};

    #[test]
    fn layout_distinguishes_repeated_reads_from_overlapping_writes() {
        let mut rows: [(u32, u32); 32] =
            std::array::from_fn(|i| (91, u32::MAX - 31 - 16 * i as u32));
        assert!(valid_layout(&rows, true));
        assert!(!valid_layout(&[], false));
        assert!(!valid_layout(&rows[..31], true));
        assert!(!valid_layout(&[(91, 0); 33], false));
        rows[31] = rows[0];
        assert!(valid_layout(&rows, false));
        assert!(!valid_layout(&rows, true));
        rows[31].1 += 15;
        assert!(!valid_layout(&rows, true));
        rows[31] = (7, 0);
        assert!(!valid_layout(&rows, false));
        assert!(!valid_layout(&rows, true));
    }

    #[test]
    fn provider_checks_the_selected_symbol_and_last_byte() {
        let mut l = CoreLaunch {
            entry_name: b"k".to_vec(),
            target_arch: TargetArch::Sm90a,
            block: [32, 1, 1],
            grid: [DimExpr::Const { val: 1 }; 3],
            static_smem_bytes: 48,
            dynamic_smem_bytes: 0,
            max_smem_limit: 64,
            maxnreg: None,
            params: vec![],
            tensor_maps: vec![],
            shared_regions: [(91, 16), (7, 32)]
                .into_iter()
                .map(|(region_id, count)| CoreSharedDecl {
                    region_id,
                    name: format!("x{region_id}").into_bytes(),
                    align_bytes: 16,
                    elem_bytes: 1,
                    count,
                    is_extern: false,
                    elem_kind: SharedElemKind::B8,
                })
                .collect(),
        };
        let mut bank = address::empty(2, 0, 0);
        let base = Reg32 { id: 0 };
        let addr = Reg32 { id: 1 };
        assert!(shared::install_base(&l, &mut bank, base, 7));
        assert_eq!(provider(&l, &bank, addr), None);
        assert_eq!(provider(&l, &bank, Reg32 { id: 2 }), None);
        let add = |val| KernelInst::AddU32 {
            dst_r: addr,
            lhs_r: base,
            rhs_u32: U32Operand::Imm { val },
        };
        assert!(shared::step(&l, &mut bank, &add(1)));
        assert_eq!(provider(&l, &bank, addr), None);
        assert!(shared::step(&l, &mut bank, &add(16)));
        assert_eq!(provider(&l, &bank, addr), Some((7, 16)));
        l.shared_regions[1].count = 31;
        assert_eq!(provider(&l, &bank, addr), None);

        // Even a malformed oversized launch must not wrap the exclusive end.
        l.shared_regions[1].count = u32::MAX;
        assert!(shared::step(&l, &mut bank, &add(u32::MAX - 15)));
        assert_eq!(provider(&l, &bank, addr), None);
    }
}
