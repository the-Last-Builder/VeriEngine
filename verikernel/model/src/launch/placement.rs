//! Static byte arrays and the fetched `mov.u32` of a shared symbol. The author
//! charges alignment before each declaration. That accounting supplies one
//! witness, not a linker order or an assumption about the CTA address origin.
use super::*;
use crate::encoding::*;
use crate::hardware::*;
use crate::ir::*;
use crate::operational::*;
use crate::satisfaction::*;
use crate::warp::matrix::SharedRange;
use crate::warp::rounds::*;
use crate::warp::*;

verus! {

pub open spec fn sizes(l: &CoreLaunch) -> Seq<nat> {
    l.shared_regions@.map_values(|d: CoreSharedDecl| d.count as nat)
}

pub open spec fn align16(n: nat) -> nat {
    ((n + 15) / 16) * 16
}

pub open spec fn elem_kind_bytes(kind: SharedElemKind) -> nat {
    match kind {
        SharedElemKind::B8 => 1,
        SharedElemKind::B64 => 8,
        SharedElemKind::F32 => 4,
        SharedElemKind::U32 => 4,
    }
}

pub open spec fn align_valid(align_bytes: u32) -> bool {
    align_bytes == 16 || align_bytes == 32 || align_bytes == 64 || align_bytes == 128 || align_bytes
        == 256 || align_bytes == 512 || align_bytes == 1024
}

pub open spec fn align_up(n: nat, align: nat) -> nat
    recommends
        align > 0,
{
    if align == 0 {
        n
    } else {
        ((((n + align - 1) as int) / (align as int)) * (align as int)) as nat
    }
}

/// Byte extent of one declared shared region. An `.extern .shared` arena
/// uses the launch's runtime `dynamic_smem_bytes` extent.
pub open spec fn region_bytes(l: &CoreLaunch, d: CoreSharedDecl) -> nat {
    if d.is_extern {
        l.dynamic_smem_bytes as nat
    } else {
        (d.elem_bytes as nat) * (d.count as nat)
    }
}

/// Aligned byte footprint of static (non-extern) shared declarations in order.
pub open spec fn static_declared_bytes(ds: Seq<CoreSharedDecl>, n: nat) -> nat
    decreases n,
{
    if n == 0 || n > ds.len() {
        0
    } else {
        let prev = static_declared_bytes(ds, (n - 1) as nat);
        let d = ds[n - 1];
        if d.is_extern {
            prev
        } else {
            align_up(prev, d.align_bytes as nat) + (d.elem_bytes as nat) * (d.count as nat)
        }
    }
}

/// Alignment of the `.extern .shared` declaration, if one appears in the prefix `ds[..n]`.
pub open spec fn extern_align_of(ds: Seq<CoreSharedDecl>, n: nat) -> nat
    decreases n,
{
    if n == 0 || n > ds.len() {
        0
    } else if ds[n - 1].is_extern {
        ds[n - 1].align_bytes as nat
    } else {
        extern_align_of(ds, (n - 1) as nat)
    }
}

pub open spec fn has_extern_region(ds: Seq<CoreSharedDecl>) -> bool {
    exists|i: int| 0 <= i < ds.len() && (#[trigger] ds[i]).is_extern
}

/// Combined aligned footprint placing all static declarations first, followed
/// by the optional `.extern .shared` dynamic arena aligned after the static area.
pub open spec fn declared_total_bytes(l: &CoreLaunch) -> nat {
    let ds = l.shared_regions@;
    let static_end = static_declared_bytes(ds, ds.len());
    if has_extern_region(ds) {
        align_up(static_end, extern_align_of(ds, ds.len())) + (l.dynamic_smem_bytes as nat)
    } else {
        static_end
    }
}

/// Shared-memory launch contract supporting static regions alongside an optional
/// `.extern .shared` dynamic arena within `l.max_smem_limit <= hw.caps.max_smem_bytes`.
#[verifier::opaque]
pub open spec fn general_shared(l: &CoreLaunch) -> bool {
    let ds = l.shared_regions@;
    &&& (l.static_smem_bytes as nat) + (l.dynamic_smem_bytes as nat) <= (l.max_smem_limit as nat)
    &&& l.max_smem_limit <= spec_hw_profile(l.target_arch).caps.max_smem_bytes
    &&& l.static_smem_bytes as nat == static_declared_bytes(ds, ds.len())
    &&& declared_total_bytes(l) <= (l.max_smem_limit as nat)
    &&& forall|i: int|
        0 <= i < ds.len() ==> {
            let d = #[trigger] ds[i];
            &&& align_valid(d.align_bytes)
            &&& d.elem_bytes as nat == elem_kind_bytes(d.elem_kind)
            &&& if d.is_extern {
                d.elem_kind == SharedElemKind::B8 && d.count <= l.dynamic_smem_bytes
                    && l.dynamic_smem_bytes > 0
            } else {
                d.count > 0
            }
            &&& kernel_symbol(d.name@) && d.name@ != l.entry_name@
            &&& forall|k: int|
                0 <= k < l.params@.len() ==> (#[trigger] l.params@[k]).name@ != d.name@
        }
    &&& forall|i: int, j: int|
        #![trigger ds[i], ds[j]]
        0 <= i < j < ds.len() ==> {
            &&& ds[i].region_id != ds[j].region_id
            &&& ds[i].name@ != ds[j].name@
            &&& !(ds[i].is_extern && ds[j].is_extern)
        }
}

pub open spec fn general_fits(l: &CoreLaunch, p: Placement) -> bool {
    let ds = l.shared_regions@;
    let o = p.offsets;
    &&& o.len() == ds.len() && p.origin % 16 == 0
    &&& forall|i: int|
        0 <= i < ds.len() ==> {
            let a = #[trigger] o[i];
            let bytes = region_bytes(l, ds[i]);
            &&& ((p.origin as int) + (a as int)) % (ds[i].align_bytes as int) == 0
            &&& a + bytes <= l.max_smem_limit
            &&& p.origin + a + bytes <= 4294967296
        }
    &&& forall|i: int, j: int|
        #![trigger o[i], o[j]]
        0 <= i < j < ds.len() ==> o[i] + region_bytes(l, ds[i]) <= o[j] || o[j] + region_bytes(
            l,
            ds[j],
        ) <= o[i]
}

pub open spec fn general_admissible(l: &CoreLaunch, p: Placement) -> bool {
    general_shared(l) && general_fits(l, p)
}

pub open spec fn general_binding(l: &CoreLaunch, p: Placement, id: u32) -> Option<SharedRange> {
    let ds = l.shared_regions@;
    if general_admissible(l, p) && (exists|i: int| names(ds, id, i)) {
        let i = choose|i: int| names(ds, id, i);
        Some(SharedRange { base: (p.origin + p.offsets[i]) as u32, bytes: region_bytes(l, ds[i]) })
    } else {
        None
    }
}

/// End of the first `n` declarations, without trailing padding. All additions
/// (including alignment) precede comparison to the launch's bounded quantities.
pub open spec fn declared_bytes(bytes: Seq<nat>, n: nat) -> nat
    decreases n,
{
    if n == 0 || n > bytes.len() {
        0
    } else {
        align16(declared_bytes(bytes, (n - 1) as nat)) + bytes[n - 1]
    }
}

pub open spec fn static_shared(l: &CoreLaunch) -> bool {
    let ds = l.shared_regions@;
    &&& l.dynamic_smem_bytes == 0
    &&& l.static_smem_bytes == declared_bytes(sizes(l), ds.len())
    &&& l.static_smem_bytes <= l.max_smem_limit <= spec_hw_profile(
        l.target_arch,
    ).caps.max_smem_bytes
    &&& forall|i: int|
        0 <= i < ds.len() ==> {
            let d = #[trigger] ds[i];
            &&& !d.is_extern && d.elem_kind == SharedElemKind::B8
            &&& d.elem_bytes == 1 && d.count > 0 && d.align_bytes == 16
            &&& kernel_symbol(d.name@) && d.name@ != l.entry_name@
            &&& forall|k: int|
                0 <= k < l.params@.len() ==> (#[trigger] l.params@[k]).name@ != d.name@
        }
    &&& forall|i: int, j: int|
        #![trigger ds[i], ds[j]]
        0 <= i < j < ds.len() ==> ds[i].region_id != ds[j].region_id && ds[i].name@ != ds[j].name@
}

/// Offset slots follow the declaration table, not region IDs. `origin` is an
/// absolute byte address; the resource ceiling limits relative offsets only.
pub ghost struct Placement {
    pub origin: u32,
    pub offsets: Seq<nat>,
}

pub open spec fn fits(bytes: Seq<nat>, limit: u32, p: Placement) -> bool {
    let o = p.offsets;
    &&& o.len() == bytes.len() && p.origin % 16 == 0
    &&& forall|i: int|
        0 <= i < bytes.len() ==> {
            let a = #[trigger] o[i];
            &&& a % 16 == 0 && a + bytes[i] <= limit
            &&& p.origin + a + bytes[i] <= 4294967296
        }
    &&& forall|i: int, j: int|
        #![trigger o[i], o[j]]
        0 <= i < j < bytes.len() ==> o[i] + bytes[i] <= o[j] || o[j] + bytes[j] <= o[i]
}

pub open spec fn admissible(l: &CoreLaunch, p: Placement) -> bool {
    static_shared(l) && fits(sizes(l), l.max_smem_limit, p)
}

pub open spec fn names(ds: Seq<CoreSharedDecl>, id: u32, i: int) -> bool {
    0 <= i < ds.len() && ds[i].region_id == id
}

/// A missing symbol or an invalid placement binds nothing. The cast is exact
/// because the declaration has at least one byte and its entire interval fits.
pub open spec fn binding(l: &CoreLaunch, p: Placement, id: u32) -> Option<SharedRange> {
    let ds = l.shared_regions@;
    if admissible(l, p) && (exists|i: int| names(ds, id, i)) {
        let i = choose|i: int| names(ds, id, i);
        Some(SharedRange { base: (p.origin + p.offsets[i]) as u32, bytes: sizes(l)[i] })
    } else {
        None
    }
}

/// A local transition on the supplied reached snapshot. Actual participation
/// at one dynamic visit remains the caller's obligation; PCs alone cannot prove it.
pub open spec fn smem_base_step(
    l: &CoreLaunch,
    p: Placement,
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    pre: WarpState,
) -> Option<WarpState> {
    if !participants(contexts) || contexts[0].target_arch != l.target_arch || !full(pre)
        || !warp_ready(lines, pre.threads) {
        None
    } else {
        match lines[pre.threads[0].pc as int] {
            FlatPtxLine::Inst { inst: KernelInst::SmemBase { dst_r, region_id } } => {
                match binding(l, p, region_id) {
                    Some(r) if forall|k: int|
                        0 <= k < 32 ==> dst_r.id < (#[trigger] pre.threads[k]).r.len() => {
                        let threads = Seq::new(
                            32,
                            |k: int|
                                {
                                    let s = pre.threads[k];
                                    spec_with_pc(spec_set_r(s, dst_r.id, r.base as int), s.pc + 1)
                                },
                        );
                        Some(WarpState { threads, ..pre })
                    },
                    _ => None,
                }
            },
            _ => None,
        }
    }
}

} // verus!
/// Lift a non-swizzled descriptor into the same placed shared bytes as stmatrix.
/// Only the matrix start is encoded modulo 2^18. Neither the footprint nor
/// its bounds are reduced modulo that field width.
pub mod descriptor {
    use super::*;
    use crate::warp::descriptor::*;
    use crate::warp::matrix::SharedRange;
    use vstd::prelude::*;

    verus! {

/// Replace only the low 14 units of a relative descriptor. This is the wire
/// value obtained by encoding the actual symbol address plus the start offset.
pub open spec fn placed_word(base: u32, relative: int) -> int {
    relative - relative % 16384 + ((base + 16 * (relative % 16384)) % 262144) / 16
}

pub ghost struct Start {
    pub id: u32,
    pub range: SharedRange,
    pub byte: int,
}

pub open spec fn matches_start(l: &CoreLaunch, p: Placement, d: Descriptor, s: Start) -> bool {
    &&& binding(l, p, s.id) == Some(s.range)
    &&& s.byte % 16 == 0 && s.range.base <= s.byte && s.byte + 16 <= s.range.base + s.range.bytes
    &&& s.byte % 262144 == d.start
}

/// Interpret the actual descriptor independently of a proposed relative key.
pub open spec fn resolve(
    l: &CoreLaunch,
    p: Placement,
    word: int,
    rows: int,
    line: int,
    k: int,
) -> Option<int> {
    if let Some(d) = decode(word) {
        if coordinate(rows, line, k) && (exists|s: Start| matches_start(l, p, d, s)) {
            let s = choose|s: Start| matches_start(l, p, d, s);
            let a = s.byte + (row_address(d, line, k) - d.start);
            if s.byte <= a && a + 16 <= s.range.base + s.range.bytes {
                Some(a)
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    }
}

} // verus!
}

/// Resolve all 32 row providers against one placed declaration. This deliberately
/// excludes transfers spanning declarations, even adjacent ones. Participation at
/// the same dynamic visit and the visible CTA images still come from the caller.
pub mod matrix {
    use super::*;
    use crate::warp::matrix::values::*;
    use crate::warp::matrix::*;

    verus! {

pub open spec fn covers(
    l: &CoreLaunch,
    p: Placement,
    pre: WarpState,
    addr: Reg32,
    id: u32,
) -> bool {
    match binding(l, p, id) {
        Some(r) => valid_rows(r, pre, addr),
        None => false,
    }
}

pub open spec fn resolve(l: &CoreLaunch, p: Placement, pre: WarpState, addr: Reg32) -> Option<
    SharedRange,
> {
    if full(pre) && (exists|id: u32| covers(l, p, pre, addr, id)) {
        let id = choose|id: u32| covers(l, p, pre, addr, id);
        binding(l, p, id)
    } else {
        None
    }
}

pub open spec fn address(line: FlatPtxLine) -> Option<Reg32> {
    match line {
        FlatPtxLine::Inst { inst: KernelInst::StMatrixX4B16 { addr_r, .. } }
        | FlatPtxLine::Inst { inst: KernelInst::LdMatrixX4B16 { addr_r, .. } } => Some(addr_r),
        _ => None,
    }
}

pub open spec fn step(
    l: &CoreLaunch,
    p: Placement,
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    pre: WarpState,
    shared: Map<int, u16>,
    v: MatrixValues,
) -> Option<ValueTransfer> {
    if !participants(contexts) || contexts[0].target_arch != l.target_arch || !warp_ready(
        lines,
        pre.threads,
    ) {
        None
    } else {
        match address(lines[pre.threads[0].pc as int]) {
            Some(addr) => match resolve(l, p, pre, addr) {
                Some(r) => matrix_value_step(lines, contexts, r, pre, shared, v),
                None => None,
            },
            None => None,
        }
    }
}

} // verus!
}
