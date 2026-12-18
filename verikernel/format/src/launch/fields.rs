use crate::wire::*;
use verikernel_model::launch::*;
use vstd::prelude::*;

verus! {

pub open spec fn arch(v: TargetArch, t: Seq<u8>) -> Seq<u8> {
    tag(
        match v {
            TargetArch::Sm90 => 0,
            TargetArch::Sm90a => 1,
            TargetArch::Sm120 => 2,
            TargetArch::Sm120a => 3,
        },
        t,
    )
}

pub(super) fn put_arch(out: &mut Vec<u8>, v: TargetArch, Ghost(t): Ghost<Seq<u8>>) -> (r: Result<
    (),
    WireError,
>)
    ensures
        written(old(out)@, final(out)@, arch(v, t), t, true, r.is_ok()),
{
    let b = match v {
        TargetArch::Sm90 => 0,
        TargetArch::Sm90a => 1,
        TargetArch::Sm120 => 2,
        TargetArch::Sm120a => 3,
    };
    put_tag(out, b, Ghost(t))
}

pub(super) fn get_arch(s: &[u8]) -> (r: Result<(TargetArch, &[u8]), WireError>)
    ensures
        r is Ok ==> s@ == arch(r->Ok_0.0, r->Ok_0.1@),
        forall|v: TargetArch, t: Seq<u8>| s@ == #[trigger] arch(v, t) ==> decoded(r, v, t),
{
    let (b, rest) = get_tag(s)?;
    let v = match b {
        0 => TargetArch::Sm90,
        1 => TargetArch::Sm90a,
        2 => TargetArch::Sm120,
        3 => TargetArch::Sm120a,
        _ => return Err(WireError::InvalidTag),
    };
    Ok((v, rest))
}

pub open spec fn swizzle(v: SwizzleKind, t: Seq<u8>) -> Seq<u8> {
    tag(
        match v {
            SwizzleKind::Linear => 0,
            SwizzleKind::Pad16B => 1,
            SwizzleKind::Xor32B => 2,
            SwizzleKind::Xor64B => 3,
            SwizzleKind::Xor128B => 4,
        },
        t,
    )
}

pub(super) fn put_swizzle(out: &mut Vec<u8>, v: SwizzleKind, Ghost(t): Ghost<Seq<u8>>) -> (r:
    Result<(), WireError>)
    ensures
        written(old(out)@, final(out)@, swizzle(v, t), t, true, r.is_ok()),
{
    let b = match v {
        SwizzleKind::Linear => 0,
        SwizzleKind::Pad16B => 1,
        SwizzleKind::Xor32B => 2,
        SwizzleKind::Xor64B => 3,
        SwizzleKind::Xor128B => 4,
    };
    put_tag(out, b, Ghost(t))
}

pub(super) fn get_swizzle(s: &[u8]) -> (r: Result<(SwizzleKind, &[u8]), WireError>)
    ensures
        r is Ok ==> s@ == swizzle(r->Ok_0.0, r->Ok_0.1@),
        forall|v: SwizzleKind, t: Seq<u8>| s@ == #[trigger] swizzle(v, t) ==> decoded(r, v, t),
{
    let (b, rest) = get_tag(s)?;
    let v = match b {
        0 => SwizzleKind::Linear,
        1 => SwizzleKind::Pad16B,
        2 => SwizzleKind::Xor32B,
        3 => SwizzleKind::Xor64B,
        4 => SwizzleKind::Xor128B,
        _ => return Err(WireError::InvalidTag),
    };
    Ok((v, rest))
}

pub open spec fn element(v: SharedElemKind, t: Seq<u8>) -> Seq<u8> {
    tag(
        match v {
            SharedElemKind::B8 => 0,
            SharedElemKind::B64 => 1,
            SharedElemKind::F32 => 2,
            SharedElemKind::U32 => 3,
        },
        t,
    )
}

pub(super) fn put_element(out: &mut Vec<u8>, v: SharedElemKind, Ghost(t): Ghost<Seq<u8>>) -> (r:
    Result<(), WireError>)
    ensures
        written(old(out)@, final(out)@, element(v, t), t, true, r.is_ok()),
{
    let b = match v {
        SharedElemKind::B8 => 0,
        SharedElemKind::B64 => 1,
        SharedElemKind::F32 => 2,
        SharedElemKind::U32 => 3,
    };
    put_tag(out, b, Ghost(t))
}

pub(super) fn get_element(s: &[u8]) -> (r: Result<(SharedElemKind, &[u8]), WireError>)
    ensures
        r is Ok ==> s@ == element(r->Ok_0.0, r->Ok_0.1@),
        forall|v: SharedElemKind, t: Seq<u8>| s@ == #[trigger] element(v, t) ==> decoded(r, v, t),
{
    let (b, rest) = get_tag(s)?;
    let v = match b {
        0 => SharedElemKind::B8,
        1 => SharedElemKind::B64,
        2 => SharedElemKind::F32,
        3 => SharedElemKind::U32,
        _ => return Err(WireError::InvalidTag),
    };
    Ok((v, rest))
}

pub open spec fn flag(v: bool, t: Seq<u8>) -> Seq<u8> {
    match v {
        false => tag(0, t),
        true => tag(1, t),
    }
}

pub(super) fn put_flag(out: &mut Vec<u8>, v: bool, Ghost(t): Ghost<Seq<u8>>) -> (r: Result<
    (),
    WireError,
>)
    ensures
        written(old(out)@, final(out)@, flag(v, t), t, true, r.is_ok()),
{
    match v {
        false => { put_tag(out, 0, Ghost(t)) },
        true => { put_tag(out, 1, Ghost(t)) },
    }
}

pub(super) fn get_flag(s: &[u8]) -> (r: Result<(bool, &[u8]), WireError>)
    ensures
        r is Ok ==> s@ == flag(r->Ok_0.0, r->Ok_0.1@),
        forall|v: bool, t: Seq<u8>| s@ == #[trigger] flag(v, t) ==> decoded(r, v, t),
{
    let (b, s) = get_tag(s)?;
    match b {
        0 => { Ok((false, s)) },
        1 => { Ok((true, s)) },
        _ => Err(WireError::InvalidTag),
    }
}

pub open spec fn optional_word(v: Option<u32>, t: Seq<u8>) -> Seq<u8> {
    match v {
        None => tag(0, t),
        Some(n) => tag(1, word(n, t)),
    }
}

pub(super) fn put_optional_word(out: &mut Vec<u8>, v: Option<u32>, Ghost(t): Ghost<Seq<u8>>) -> (r:
    Result<(), WireError>)
    ensures
        written(old(out)@, final(out)@, optional_word(v, t), t, true, r.is_ok()),
{
    match v {
        None => { put_tag(out, 0, Ghost(t)) },
        Some(n) => {
            put_tag(out, 1, Ghost(word(n, t)))?;
            put_word(out, n, Ghost(t))
        },
    }
}

pub(super) fn get_optional_word(s: &[u8]) -> (r: Result<(Option<u32>, &[u8]), WireError>)
    ensures
        r is Ok ==> s@ == optional_word(r->Ok_0.0, r->Ok_0.1@),
        forall|v: Option<u32>, t: Seq<u8>|
            s@ == #[trigger] optional_word(v, t) ==> decoded(r, v, t),
{
    let (b, s) = get_tag(s)?;
    match b {
        0 => { Ok((None, s)) },
        1 => {
            let (n, s) = get_word(s)?;
            Ok((Some(n), s))
        },
        _ => Err(WireError::InvalidTag),
    }
}

pub open spec fn kind(v: CoreParamKind, t: Seq<u8>) -> Seq<u8> {
    match v {
        CoreParamKind::Ptr { buf_id } => tag(0, word(buf_id, t)),
        CoreParamKind::ScalarDim { dim_id } => tag(1, word(dim_id, t)),
        CoreParamKind::TensorMap { map_id } => tag(2, word(map_id, t)),
    }
}

pub(super) fn put_kind(out: &mut Vec<u8>, v: CoreParamKind, Ghost(t): Ghost<Seq<u8>>) -> (r: Result<
    (),
    WireError,
>)
    ensures
        written(old(out)@, final(out)@, kind(v, t), t, true, r.is_ok()),
{
    match v {
        CoreParamKind::Ptr { buf_id } => {
            put_tag(out, 0, Ghost(word(buf_id, t)))?;
            put_word(out, buf_id, Ghost(t))
        },
        CoreParamKind::ScalarDim { dim_id } => {
            put_tag(out, 1, Ghost(word(dim_id, t)))?;
            put_word(out, dim_id, Ghost(t))
        },
        CoreParamKind::TensorMap { map_id } => {
            put_tag(out, 2, Ghost(word(map_id, t)))?;
            put_word(out, map_id, Ghost(t))
        },
    }
}

pub(super) fn get_kind(s: &[u8]) -> (r: Result<(CoreParamKind, &[u8]), WireError>)
    ensures
        r is Ok ==> s@ == kind(r->Ok_0.0, r->Ok_0.1@),
        forall|v: CoreParamKind, t: Seq<u8>| s@ == #[trigger] kind(v, t) ==> decoded(r, v, t),
{
    let (b, s) = get_tag(s)?;
    match b {
        0 => {
            let (buf_id, s) = get_word(s)?;
            Ok((CoreParamKind::Ptr { buf_id }, s))
        },
        1 => {
            let (dim_id, s) = get_word(s)?;
            Ok((CoreParamKind::ScalarDim { dim_id }, s))
        },
        2 => {
            let (map_id, s) = get_word(s)?;
            Ok((CoreParamKind::TensorMap { map_id }, s))
        },
        _ => Err(WireError::InvalidTag),
    }
}

pub open spec fn dim(v: DimExpr, t: Seq<u8>) -> Seq<u8> {
    match v {
        DimExpr::Const { val } => tag(0, wide(val, t)),
        DimExpr::Dim { dim_id } => tag(1, word(dim_id, t)),
        DimExpr::DivConst { dim_id, divisor } => tag(2, word(dim_id, wide(divisor, t))),
        DimExpr::CdivConst { dim_id, divisor } => tag(3, word(dim_id, wide(divisor, t))),
    }
}

pub(super) fn put_dim(out: &mut Vec<u8>, v: DimExpr, Ghost(t): Ghost<Seq<u8>>) -> (r: Result<
    (),
    WireError,
>)
    ensures
        written(old(out)@, final(out)@, dim(v, t), t, true, r.is_ok()),
{
    match v {
        DimExpr::Const { val } => {
            put_tag(out, 0, Ghost(wide(val, t)))?;
            put_wide(out, val, Ghost(t))
        },
        DimExpr::Dim { dim_id } => {
            put_tag(out, 1, Ghost(word(dim_id, t)))?;
            put_word(out, dim_id, Ghost(t))
        },
        DimExpr::DivConst { dim_id, divisor } => {
            put_tag(out, 2, Ghost(word(dim_id, wide(divisor, t))))?;
            put_word(out, dim_id, Ghost(wide(divisor, t)))?;
            put_wide(out, divisor, Ghost(t))
        },
        DimExpr::CdivConst { dim_id, divisor } => {
            put_tag(out, 3, Ghost(word(dim_id, wide(divisor, t))))?;
            put_word(out, dim_id, Ghost(wide(divisor, t)))?;
            put_wide(out, divisor, Ghost(t))
        },
    }
}

pub(super) fn get_dim(s: &[u8]) -> (r: Result<(DimExpr, &[u8]), WireError>)
    ensures
        r is Ok ==> s@ == dim(r->Ok_0.0, r->Ok_0.1@),
        forall|v: DimExpr, t: Seq<u8>| s@ == #[trigger] dim(v, t) ==> decoded(r, v, t),
{
    let (b, s) = get_tag(s)?;
    match b {
        0 => {
            let (val, s) = get_wide(s)?;
            Ok((DimExpr::Const { val }, s))
        },
        1 => {
            let (dim_id, s) = get_word(s)?;
            Ok((DimExpr::Dim { dim_id }, s))
        },
        2 => {
            let (dim_id, s) = get_word(s)?;
            let (divisor, s) = get_wide(s)?;
            Ok((DimExpr::DivConst { dim_id, divisor }, s))
        },
        3 => {
            let (dim_id, s) = get_word(s)?;
            let (divisor, s) = get_wide(s)?;
            Ok((DimExpr::CdivConst { dim_id, divisor }, s))
        },
        _ => Err(WireError::InvalidTag),
    }
}

pub open spec fn block(v: [u32; 3], t: Seq<u8>) -> Seq<u8> {
    word(v[0], word(v[1], word(v[2], t)))
}

pub(super) fn put_block(out: &mut Vec<u8>, v: [u32; 3], Ghost(t): Ghost<Seq<u8>>) -> (r: Result<
    (),
    WireError,
>)
    ensures
        written(old(out)@, final(out)@, block(v, t), t, true, r.is_ok()),
{
    put_word(out, v[0], Ghost(word(v[1], word(v[2], t))))?;
    put_word(out, v[1], Ghost(word(v[2], t)))?;
    put_word(out, v[2], Ghost(t))
}

pub(super) fn get_block(s: &[u8]) -> (r: Result<([u32; 3], &[u8]), WireError>)
    ensures
        r is Ok ==> s@ == block(r->Ok_0.0, r->Ok_0.1@),
        forall|v: [u32; 3], t: Seq<u8>| s@ == #[trigger] block(v, t) ==> decoded(r, v, t),
{
    let (a, s1) = get_word(s)?;
    let (b, s2) = get_word(s1)?;
    let (c, rest) = get_word(s2)?;
    let result = [a, b, c];
    assert forall|v: [u32; 3], t: Seq<u8>| s@ == #[trigger] block(v, t) implies result == v && rest@
        == t by {
        assert(result =~= v);
    }
    Ok((result, rest))
}

pub open spec fn grid(v: [DimExpr; 3], t: Seq<u8>) -> Seq<u8> {
    dim(v[0], dim(v[1], dim(v[2], t)))
}

pub(super) fn put_grid(out: &mut Vec<u8>, v: [DimExpr; 3], Ghost(t): Ghost<Seq<u8>>) -> (r: Result<
    (),
    WireError,
>)
    ensures
        written(old(out)@, final(out)@, grid(v, t), t, true, r.is_ok()),
{
    put_dim(out, v[0], Ghost(dim(v[1], dim(v[2], t))))?;
    put_dim(out, v[1], Ghost(dim(v[2], t)))?;
    put_dim(out, v[2], Ghost(t))
}

pub(super) fn get_grid(s: &[u8]) -> (r: Result<([DimExpr; 3], &[u8]), WireError>)
    ensures
        r is Ok ==> s@ == grid(r->Ok_0.0, r->Ok_0.1@),
        forall|v: [DimExpr; 3], t: Seq<u8>| s@ == #[trigger] grid(v, t) ==> decoded(r, v, t),
{
    let (a, s1) = get_dim(s)?;
    let (b, s2) = get_dim(s1)?;
    let (c, rest) = get_dim(s2)?;
    let result = [a, b, c];
    assert forall|v: [DimExpr; 3], t: Seq<u8>| s@ == #[trigger] grid(v, t) implies result == v
        && rest@ == t by {
        assert(result =~= v);
    }
    Ok((result, rest))
}

} // verus!
