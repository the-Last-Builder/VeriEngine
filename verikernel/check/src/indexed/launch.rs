//! Pointer and dimension ABI shared by the scalar and warp implementations.
use super::*;
use crate::access::same_bytes;
use crate::profile::hw_profile;
use crate::tiled::prelude::{check_grid_geometry, check_program_valid};
use verikernel_format::emit::byte_in_range;
use verikernel_model::launch::{placement::*, CoreParamKind};
use verikernel_model::machine::*;
use verikernel_model::satisfaction::*;

verus! {

fn symbol(name: &[u8]) -> (ok: bool)
    ensures
        ok ==> kernel_symbol(name@),
{
    if name.is_empty() || (name.len() == 1 && name[0] == b'_') || (name.len() > 1 && name[0] == b'L'
        && name[1] == b'_') {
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

pub open spec fn parameters(s: &OpSpec, l: &CoreLaunch) -> bool {
    let n = s.domain.buffers@.len();
    &&& g::parameters_valid(s, l)
    &&& n <= 16
    &&& s.domain.dims@.len() == 1
    &&& l.tensor_maps@.len() == 0
    &&& l.params@.len() == n + 1
    &&& l.params@[n as int].kind == (CoreParamKind::ScalarDim { dim_id: 0 })
    &&& forall|j: int|
        0 <= j < n ==> (#[trigger] l.params@[j]).kind == (CoreParamKind::Ptr { buf_id: j as u32 })
            && element::transferable(s.domain.buffers@[j].dtype)
}

fn check_parameters(s: &OpSpec, l: &CoreLaunch) -> (ok: bool)
    ensures
        ok ==> parameters(s, l),
{
    let n = s.domain.buffers.len();
    if n > 16 || s.domain.dims.len() != 1 || l.params.len() != n + 1 || !l.tensor_maps.is_empty()
        || !symbol(&l.entry_name) || l.max_smem_limit > hw_profile(
        l.target_arch,
    ).caps.max_smem_bytes {
        return false;
    }
    let mut i = 0;
    while i < l.params.len()
        invariant
            i <= l.params@.len() == n + 1,
            n == s.domain.buffers@.len() <= 16,
            g::param_area_bytes(l.params@.take(i as int)) == if i <= n {
                8 * i
            } else {
                8 * n + 4
            },
            forall|j: int|
                0 <= j < i ==> {
                    let a = #[trigger] l.params@[j];
                    &&& a.param_id == j
                    &&& kernel_symbol(a.name@) && a.name@ != l.entry_name@
                    &&& if j < n {
                        a.kind == (CoreParamKind::Ptr { buf_id: j as u32 })
                            && element::transferable(s.domain.buffers@[j].dtype)
                    } else {
                        a.kind == (CoreParamKind::ScalarDim { dim_id: 0 })
                    }
                },
            forall|x: int, y: int|
                0 <= x < y < i ==> (#[trigger] l.params@[x]).name@ != (
                #[trigger] l.params@[y]).name@,
        decreases l.params.len() - i,
    {
        let a = &l.params[i];
        if a.param_id as usize != i || !symbol(&a.name) || same_bytes(&a.name, &l.entry_name) {
            return false;
        }
        if i < n {
            if !matches!(a.kind, CoreParamKind::Ptr {buf_id} if buf_id == i as u32)
                || !matches!(s.domain.buffers[i].dtype, Storage::U32 | Storage::F32 | Storage::Bf16) {
                return false;
            }
        } else if !matches!(a.kind, CoreParamKind::ScalarDim {dim_id: 0}) {
            return false;
        }
        let mut j = 0;
        while j < i
            invariant
                j <= i < l.params@.len(),
                a == &l.params@[i as int],
                forall|x: int| 0 <= x < j ==> (#[trigger] l.params@[x]).name@ != a.name@,
            decreases i - j,
        {
            if same_bytes(&l.params[j].name, &a.name) {
                return false;
            }
            j += 1;
        }
        proof {
            let next = l.params@.take(i + 1);
            assert(next.last() == *a);
            assert(next.drop_last() =~= l.params@.take(i as int));
            assert(align_up(8 * i as nat, 4) == 8 * i);
            assert(align_up(8 * i as nat, 8) == 8 * i);
            assert(align_up(8 * i as nat, g::param_align(a.kind)) == 8 * i);
        }
        i += 1;
    }
    proof {
        reveal(g::parameters_valid);
        assert(l.params@.take(i as int) =~= l.params@);
    }
    true
}

fn local_lines(lines: &Vec<FlatPtxLine>, warp: bool) -> (ok: bool)
    ensures
        ok ==> !needs_cta(lines@) && !g::has_tma_or_mbar_site(lines@) && (!warp ==> !has_joint_site(
            lines@,
        )),
{
    let mut i = 0;
    while i < lines.len()
        invariant
            i <= lines@.len(),
            forall|j: int|
                0 <= j < i ==> match #[trigger] lines@[j] {
                    FlatPtxLine::Inst { inst } => !verikernel_model::satisfaction::cta_instruction(
                        inst,
                    ) && !g::async_tma_opcode(inst) && (warp || !(inst is ShflSyncBflyF32)),
                    _ => true,
                },
        decreases lines.len() - i,
    {
        if let FlatPtxLine::Inst { inst } = &lines[i] {
            use KernelInst::*;
            match inst {
                LoadParamU64 { .. }
                | LoadParamU32 { .. }
                | ReadSpecial { .. }
                | MovU32 { .. }
                | AddU32 { .. }
                | MadLoU32 { .. }
                | MulWideU32 { .. }
                | ShrU32 { .. }
                | AndB32 { .. }
                | SetpU32 { .. }
                | AddU64 { .. }
                | LdGlobalU32 { .. }
                | LdGlobalBf16ToF32 { .. }
                | StGlobalF32AsBf16 { .. }
                | LdGlobalF32 { .. }
                | StGlobalF32 { .. }
                | MovF32 { .. }
                | MaxF32 { .. }
                | MulRnF32 { .. }
                | AddRnF32 { .. }
                | FmaRnF32 { .. }
                | Ex2ApproxF32 { ftz: true, .. }
                | RcpApproxFtzF32 { .. }
                | RsqrtApproxFtzF32 { .. }
                | SelpF32 { .. } => {},
                ShflSyncBflyF32 { .. } if warp => {},
                _ => return false,
            }
        }
        i += 1;
    }
    true
}

pub open spec fn ready(s: &OpSpec, p: &KernelProgram, l: &CoreLaunch, warp: bool) -> bool {
    &&& parameters(s, l)
    &&& g::abi_valid(s, p, l)
    &&& g::program_valid(p, l)
    &&& g::block_register_budget(p, l)
    &&& !needs_cta(kernel_lines(p))
    &&& !g::has_tma_or_mbar_site(kernel_lines(p))
    &&& !warp ==> !has_joint_site(kernel_lines(p))
    &&& forall|inp: InputState| #[trigger] input_valid(s, &inp) ==> g::grid_geometry(s, l, &inp)
}

pub(super) fn check(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    m: &VerifiedPtxModule,
    warp: bool,
) -> (ok: bool)
    requires
        spec_ast_refines_program(*l, *p, *m),
        m.lines@ == kernel_lines(p),
    ensures
        ok ==> ready(s, p, l, warp),
{
    if !l.shared_regions.is_empty() || l.static_smem_bytes != 0 || l.dynamic_smem_bytes != 0
        || !check_parameters(s, l) || !local_lines(&m.lines, warp) || !check_program_valid(p, l, m)
        || !check_grid_geometry(s, l) {
        return false;
    }
    proof {
        reveal(g::abi_valid);
    }
    true
}

} // verus!
