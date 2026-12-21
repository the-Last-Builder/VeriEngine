//! Frozen `CoreLaunch` v1. Encoding preserves declaration order, arbitrary name
//! bytes, IDs and dimensions. This is not launch validation or PTX lowering.
mod fields;
mod tables;

use crate::wire::*;
use fields::*;
use tables::*;
use verikernel_model::launch::*;
use vstd::prelude::*;

verus! {

/// Object kind 'L', version 1, then fields in declaration order. Vectors
/// have u32 counts; bytes in names are not interpreted as strings.
pub open spec fn launch_bytes(l: CoreLaunch) -> Seq<u8> {
    let shared = shared_regions(l.shared_regions@, seq![]);
    let tensors = tensor_maps(l.tensor_maps@, shared);
    let abi = params(l.params@, tensors);
    let limits = word(l.max_smem_limit, optional_word(l.maxnreg, abi));
    let resources = word(l.static_smem_bytes, word(l.dynamic_smem_bytes, limits));
    let geometry = block(l.block, grid(l.grid, resources));
    let entry = blob(l.entry_name@, arch(l.target_arch, geometry));
    tag(b'L', tag(1, entry))
}

pub open spec fn launch_capacity(l: CoreLaunch) -> bool {
    &&& l.entry_name@.len() <= MAX_BYTES
    &&& valid_params(l.params@)
    &&& valid_tensor_maps(l.tensor_maps@)
    &&& valid_shared_regions(l.shared_regions@)
    &&& launch_bytes(l).len() <= MAX_BYTES
}

pub open spec fn canonical_launch(l: CoreLaunch, bytes: Seq<u8>) -> bool {
    launch_capacity(l) && bytes == launch_bytes(l)
}

/// Equality of all observable declaration fields. Vec views omit allocation
/// identity and spare capacity, including those of nested names and axes.
pub open spec fn same_launch(l: CoreLaunch, r: CoreLaunch) -> bool {
    &&& l.entry_name@ == r.entry_name@
    &&& l.target_arch == r.target_arch
    &&& l.block == r.block
    &&& l.grid == r.grid
    &&& l.static_smem_bytes == r.static_smem_bytes
    &&& l.dynamic_smem_bytes == r.dynamic_smem_bytes
    &&& l.max_smem_limit == r.max_smem_limit
    &&& l.maxnreg == r.maxnreg
    &&& same_params(l.params@, r.params@)
    &&& same_tensor_maps(l.tensor_maps@, r.tensor_maps@)
    &&& same_shared_regions(l.shared_regions@, r.shared_regions@)
}

/// Freeze a structural launch, irrespective of semantic validity. The only
/// rejection is capacity (128 MiB total, including all framing).
pub fn freeze_launch(l: &CoreLaunch) -> (r: Result<Vec<u8>, WireError>)
    ensures
        r.is_ok() == launch_capacity(*l),
        r is Ok ==> canonical_launch(*l, r->Ok_0@),
{
    let mut out = Vec::new();
    let ghost t = Seq::<u8>::empty();
    let ghost shared = shared_regions(l.shared_regions@, t);
    let ghost tensors = tensor_maps(l.tensor_maps@, shared);
    let ghost abi = params(l.params@, tensors);
    let ghost registers = optional_word(l.maxnreg, abi);
    let ghost limits = word(l.max_smem_limit, registers);
    let ghost dynamic = word(l.dynamic_smem_bytes, limits);
    let ghost resources = word(l.static_smem_bytes, dynamic);
    let ghost extents = grid(l.grid, resources);
    let ghost geometry = block(l.block, extents);
    let ghost target = arch(l.target_arch, geometry);
    let ghost entry = blob(l.entry_name@, target);
    put_tag(&mut out, b'L', Ghost(tag(1, entry)))?;
    put_tag(&mut out, 1, Ghost(entry))?;
    put_blob(&mut out, &l.entry_name, Ghost(target))?;
    put_arch(&mut out, l.target_arch, Ghost(geometry))?;
    put_block(&mut out, l.block, Ghost(extents))?;
    put_grid(&mut out, l.grid, Ghost(resources))?;
    put_word(&mut out, l.static_smem_bytes, Ghost(dynamic))?;
    put_word(&mut out, l.dynamic_smem_bytes, Ghost(limits))?;
    put_word(&mut out, l.max_smem_limit, Ghost(registers))?;
    put_optional_word(&mut out, l.maxnreg, Ghost(abi))?;
    put_params(&mut out, &l.params, Ghost(tensors))?;
    put_tensor_maps(&mut out, &l.tensor_maps, Ghost(shared))?;
    put_shared_regions(&mut out, &l.shared_regions, Ghost(t))?;
    assert(launch_bytes(*l) =~= out@);
    Ok(out)
}

/// Read one complete launch. Every accepted byte string re-encodes exactly;
/// every in-capacity encoding is accepted with all fields recovered.
pub fn read_launch(bytes: &[u8]) -> (r: Result<CoreLaunch, WireError>)
    ensures
        r is Ok ==> canonical_launch(r->Ok_0, bytes@),
        forall|l: CoreLaunch| #[trigger]
            canonical_launch(l, bytes@) ==> r is Ok && same_launch(l, r->Ok_0),
        forall|a: CoreLaunch, b: CoreLaunch|
            #![trigger canonical_launch(a, bytes@), canonical_launch(b, bytes@)]
            canonical_launch(a, bytes@) && canonical_launch(b, bytes@) ==> same_launch(a, b),
{
    if bytes.len() > MAX_BYTES {
        return Err(WireError::Capacity);
    }
    let (object, s) = get_tag(bytes)?;
    let (version, s) = get_tag(s)?;
    if object != b'L' || version != 1 {
        return Err(WireError::InvalidTag);
    }
    let (entry_name, s) = get_blob(s)?;
    let (target_arch, s) = get_arch(s)?;
    let (block, s) = get_block(s)?;
    let (grid, s) = get_grid(s)?;
    let (static_smem_bytes, s) = get_word(s)?;
    let (dynamic_smem_bytes, s) = get_word(s)?;
    let (max_smem_limit, s) = get_word(s)?;
    let (maxnreg, s) = get_optional_word(s)?;
    let (params, s) = get_params(s)?;
    let (tensor_maps, s) = get_tensor_maps(s)?;
    let (shared_regions, s) = get_shared_regions(s)?;
    if !s.is_empty() {
        return Err(WireError::TrailingBytes);
    }
    assert(s@ =~= seq![]);
    let launch = CoreLaunch {
        entry_name,
        target_arch,
        block,
        grid,
        static_smem_bytes,
        dynamic_smem_bytes,
        max_smem_limit,
        maxnreg,
        params,
        tensor_maps,
        shared_regions,
    };
    assert forall|a: CoreLaunch| #[trigger] canonical_launch(a, bytes@) implies same_launch(
        a,
        launch,
    ) by {}
    assert forall|a: CoreLaunch, b: CoreLaunch|
        #![trigger canonical_launch(a, bytes@), canonical_launch(b, bytes@)]
        canonical_launch(a, bytes@) && canonical_launch(b, bytes@) implies same_launch(a, b) by {
        same_decoded_launch(a, b, launch);
    }
    Ok(launch)
}

proof fn same_decoded_launch(a: CoreLaunch, b: CoreLaunch, l: CoreLaunch)
    requires
        same_launch(a, l),
        same_launch(b, l),
    ensures
        same_launch(a, b),
{
    assert forall|i: int| 0 <= i < a.params@.len() implies same_param(
        a.params@[i],
        b.params@[i],
    ) by {
        assert(same_param(a.params@[i], l.params@[i]));
        assert(same_param(b.params@[i], l.params@[i]));
    }
    assert forall|i: int| 0 <= i < a.tensor_maps@.len() implies same_tensor(
        a.tensor_maps@[i],
        b.tensor_maps@[i],
    ) by {
        assert(same_tensor(a.tensor_maps@[i], l.tensor_maps@[i]));
        assert(same_tensor(b.tensor_maps@[i], l.tensor_maps@[i]));
    }
    assert forall|i: int| 0 <= i < a.shared_regions@.len() implies same_shared(
        a.shared_regions@[i],
        b.shared_regions@[i],
    ) by {
        assert(same_shared(a.shared_regions@[i], l.shared_regions@[i]));
        assert(same_shared(b.shared_regions@[i], l.shared_regions@[i]));
    }
}

/// Allocation differences cannot change either capacity or any encoded byte.
pub proof fn same_launch_encoding(l: CoreLaunch, r: CoreLaunch)
    requires
        same_launch(l, r),
    ensures
        launch_capacity(l) == launch_capacity(r),
        launch_bytes(l) == launch_bytes(r),
{
    let t = seq![];
    shared_regions_encoding(l.shared_regions@, r.shared_regions@, t);
    let t = shared_regions(l.shared_regions@, t);
    tensor_maps_encoding(l.tensor_maps@, r.tensor_maps@, t);
    let t = tensor_maps(l.tensor_maps@, t);
    params_encoding(l.params@, r.params@, t);
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;

    fn small_launch() -> CoreLaunch {
        CoreLaunch {
            entry_name: vec![b'k'],
            target_arch: TargetArch::Sm90,
            block: [1, 2, 3],
            grid: [
                DimExpr::Const {
                    val: 0x0102030405060708,
                },
                DimExpr::Dim { dim_id: 4 },
                DimExpr::Dim { dim_id: 5 },
            ],
            static_smem_bytes: 6,
            dynamic_smem_bytes: 7,
            max_smem_limit: 8,
            maxnreg: None,
            params: vec![],
            tensor_maps: vec![],
            shared_regions: vec![],
        }
    }

    fn populated_launch() -> CoreLaunch {
        let mut l = small_launch();
        l.entry_name = vec![0, 0xff];
        l.maxnreg = Some(0);
        l.grid[1] = DimExpr::DivConst {
            dim_id: 10,
            divisor: 0,
        };
        l.grid[2] = DimExpr::CdivConst {
            dim_id: 11,
            divisor: u64::MAX,
        };
        for (param_id, kind) in [
            CoreParamKind::Ptr { buf_id: 17 },
            CoreParamKind::ScalarDim { dim_id: 10 },
            CoreParamKind::TensorMap { map_id: 21 },
            CoreParamKind::PeerPtrTable {
                buf_id: 17,
                rank_count: 8,
            },
        ]
        .into_iter()
        .enumerate()
        {
            l.params.push(CoreParamDecl {
                param_id: param_id as u32,
                name: vec![0xff, param_id as u8],
                kind,
            });
        }
        for (i, swizzle) in [
            SwizzleKind::Linear,
            SwizzleKind::Pad16B,
            SwizzleKind::Xor32B,
            SwizzleKind::Xor64B,
            SwizzleKind::Xor128B,
        ]
        .into_iter()
        .enumerate()
        {
            l.tensor_maps.push(CoreTensorMapDecl {
                map_id: 21 + i as u32,
                buf_id: 17,
                box_dims: vec![0x89abcdef, u32::MAX],
                elem_strides: vec![1, 16],
                swizzle,
                oob_zero: i % 2 == 0,
            });
        }
        for (i, elem_kind) in [
            SharedElemKind::B8,
            SharedElemKind::B64,
            SharedElemKind::F32,
            SharedElemKind::U32,
        ]
        .into_iter()
        .enumerate()
        {
            l.shared_regions.push(CoreSharedDecl {
                region_id: 42 + i as u32,
                name: vec![],
                align_bytes: 16,
                elem_bytes: 4,
                count: 512,
                is_extern: i % 2 != 0,
                elem_kind,
            });
        }
        l
    }

    #[test]
    fn all_declaration_variants_round_trip_without_semantic_filtering() {
        let mut l = populated_launch();
        for arch in [
            TargetArch::Sm90,
            TargetArch::Sm90a,
            TargetArch::Sm120,
            TargetArch::Sm120a,
        ] {
            l.target_arch = arch;
            let bytes = freeze_launch(&l).unwrap();
            let decoded = read_launch(&bytes).unwrap();
            assert_eq!(decoded, l);
            assert_eq!(freeze_launch(&decoded).unwrap(), bytes);
        }
    }

    #[test]
    fn v1_little_endian_frame_and_malformed_fields() {
        let bytes = [
            b'L', 1, 1, 0, 0, 0, b'k', 0, 1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0, 0, 8, 7, 6, 5, 4, 3,
            2, 1, 1, 4, 0, 0, 0, 1, 5, 0, 0, 0, 6, 0, 0, 0, 7, 0, 0, 0, 8, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0,
        ];
        assert_eq!(freeze_launch(&small_launch()).unwrap(), bytes);
        assert_eq!(read_launch(&bytes).unwrap(), small_launch());
        for offset in [0, 1, 7, 20, 51] {
            let mut bad = bytes;
            bad[offset] = 0xff;
            assert_eq!(read_launch(&bad), Err(WireError::InvalidTag));
        }
        for offset in [2, 52, 56, 60] {
            let mut bad = bytes;
            bad[offset..offset + 4].fill(0xff);
            assert_eq!(read_launch(&bad), Err(WireError::Truncated));
        }
    }

    #[test]
    fn nested_truncation_boolean_alias_and_trailing_data_are_rejected() {
        let mut bytes = freeze_launch(&populated_launch()).unwrap();
        for n in 0..bytes.len() {
            assert_eq!(read_launch(&bytes[..n]), Err(WireError::Truncated));
        }
        let flag = bytes.len() - 2;
        bytes[flag] = 2;
        assert_eq!(read_launch(&bytes), Err(WireError::InvalidTag));
        bytes[flag] = 1;
        bytes.push(0);
        assert_eq!(read_launch(&bytes), Err(WireError::TrailingBytes));
    }
}
