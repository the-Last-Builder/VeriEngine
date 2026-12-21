//! Mixed U32, BF16 and F32 buffers. The last parameter supplies the
//! symbolic number of queries. No tensor descriptors or shared allocations.
use crate::access::same_bytes;
use crate::profile::hw_profile;
use crate::tiled::tail_gemm::{execution::*, grid::*};
use verikernel_format::emit::byte_in_range;
use verikernel_model::launch::CoreParamDecl;
use verikernel_model::satisfaction::*;

verus! {

fn symbol(bytes: &[u8]) -> (ok: bool)
    ensures
        ok ==> kernel_symbol(bytes@),
{
    if bytes.len() < 2 || (bytes[0] == b'L' && bytes[1] == b'_') {
        return false;
    }
    let mut i = 0;
    while i < bytes.len()
        invariant
            i <= bytes@.len(),
            forall|j: int|
                0 <= j < i ==> {
                    let c = #[trigger] bytes@[j];
                    b'A' <= c <= b'Z' || b'a' <= c <= b'z' || c == b'_' || (j > 0 && b'0' <= c
                        <= b'9')
                },
        decreases bytes.len() - i,
    {
        let x = bytes[i];
        if x != b'_' && !byte_in_range(x, b'a', b'z') && !byte_in_range(x, b'A', b'Z') && (i == 0
            || !byte_in_range(x, b'0', b'9')) {
            return false;
        }
        i += 1;
    }
    true
}

proof fn align_8(a: nat)
    ensures
        verikernel_model::launch::placement::align_up(a, 8) <= a + 7,
{
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(a as int + 7, 8);
    assert((a + 7) / 8 * 8 <= a + 7);
}

proof fn argument_bytes(ps: Seq<CoreParamDecl>)
    requires
        forall|i: int| 0 <= i < ps.len() ==> !((#[trigger] ps[i]).kind is TensorMap),
    ensures
        gen_grid::param_area_bytes(ps) <= 16 * ps.len(),
    decreases ps.len(),
{
    if ps.len() > 0 {
        argument_bytes(ps.drop_last());
        assert(ps.last() == ps[ps.len() - 1]);
        assert(!(ps[ps.len() - 1].kind is TensorMap));
        let a = gen_grid::param_area_bytes(ps.drop_last());
        let k = ps.last().kind;
        assert(gen_grid::param_area_bytes(ps) == verikernel_model::launch::placement::align_up(
            a,
            gen_grid::param_align(k),
        ) + gen_grid::param_size(k));
        if k is ScalarDim {
            assert(gen_grid::param_area_bytes(ps) <= a + 8);
        } else {
            assert(gen_grid::param_align(k) == 8 && gen_grid::param_size(k) == 8);
            align_8(a);
            assert(gen_grid::param_area_bytes(ps) <= a + 16);
        }
        assert(ps.drop_last().len() + 1 == ps.len());
    }
}

pub open spec fn signature(s: &OpSpec, l: &CoreLaunch) -> bool {
    let n = s.domain.buffers@.len();
    &&& n <= 8 && s.domain.dims@.len() == 1
    &&& l.params@.len() == n + 1
    &&& forall|b: int|
        0 <= b < n ==> (#[trigger] l.params@[b]).kind == (CoreParamKind::Ptr { buf_id: b as u32 })
    &&& l.params@[n as int].kind == (CoreParamKind::ScalarDim { dim_id: 0 })
}

pub(super) fn check(s: &OpSpec, p: &KernelProgram, l: &CoreLaunch) -> (ok: bool)
    requires
        independent(kernel_lines(p)),
    ensures
        ok ==> signature(s, l) && gen_grid::abi_valid(s, p, l) && gen_grid::parameters_valid(s, l),
{
    let n = s.domain.buffers.len();
    if n > 8 || s.domain.dims.len() != 1 || l.params.len() != n + 1 || !l.tensor_maps.is_empty()
        || !l.shared_regions.is_empty() || l.static_smem_bytes != 0 || l.dynamic_smem_bytes != 0
        || !symbol(&l.entry_name) || l.max_smem_limit > hw_profile(
        l.target_arch,
    ).caps.max_smem_bytes {
        return false;
    }
    let mut i = 0;
    while i < l.params.len()
        invariant
            i <= l.params@.len() == n + 1,
            n == s.domain.buffers@.len() <= 8,
            forall|j: int|
                0 <= j < i ==> {
                    let param = #[trigger] l.params@[j];
                    &&& param.param_id == j
                    &&& kernel_symbol(param.name@) && param.name@ != l.entry_name@
                    &&& if j < n {
                        param.kind == (CoreParamKind::Ptr { buf_id: j as u32 })
                            && element::transferable(s.domain.buffers@[j].dtype)
                    } else {
                        param.kind == (CoreParamKind::ScalarDim { dim_id: 0 })
                    }
                },
            forall|a: int, b: int|
                0 <= a < b < i ==> (#[trigger] l.params@[a]).name@ != (
                #[trigger] l.params@[b]).name@,
        decreases l.params.len() - i,
    {
        let d = &l.params[i];
        if d.param_id as usize != i || !symbol(&d.name) || same_bytes(&d.name, &l.entry_name) {
            return false;
        }
        if i < n {
            if !matches!(s.domain.buffers[i].dtype,Storage::Bf16|Storage::F32|Storage::U32)
                || !matches!(d.kind,CoreParamKind::Ptr{buf_id} if buf_id as usize==i) {
                return false;
            }
        } else if !matches!(d.kind,CoreParamKind::ScalarDim{dim_id:0}) {
            return false;
        }
        let mut j = 0;
        while j < i
            invariant
                j <= i < l.params@.len(),
                forall|k: int| 0 <= k < j ==> (#[trigger] l.params@[k]).name@ != d.name@,
            decreases i - j,
        {
            if same_bytes(&l.params[j].name, &d.name) {
                return false;
            }
            j += 1;
        }
        i += 1;
    }
    proof {
        reveal(gen_grid::parameters_valid);
        reveal(gen_grid::abi_valid);
        argument_bytes(l.params@);
        assert(signature(s, l));
        assert(gen_grid::parameters_valid(s, l));
    }
    true
}

} // verus!
