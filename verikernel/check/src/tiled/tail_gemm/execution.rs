//! Lift a grid return for every memory image and rounding stream into the
//! model's symbolic-ABI kernel contract.
use super::grid::*;
use crate::tiled::prelude::*;
use verikernel_model::effects::element::ownership as cells;
use verikernel_model::geometry as static_geom;
use verikernel_model::satisfaction::{grid as static_grid, *};

verus! {

pub open spec fn independent(ls: Seq<FlatPtxLine>) -> bool {
    !needs_cta(ls) && !has_joint_site(ls) && !gen_grid::has_tma_or_mbar_site(ls)
}

pub(crate) fn scalar_lines(lines: &[FlatPtxLine]) -> (ok: bool)
    ensures
        ok ==> independent(lines@),
{
    let mut i = 0;
    while i < lines.len()
        invariant
            i <= lines@.len(),
            forall|j: int|
                0 <= j < i ==> match #[trigger] lines@[j] {
                    FlatPtxLine::Inst { inst } => !cta_instruction(inst) && !(
                    inst is ShflSyncBflyF32) && !gen_grid::async_tma_opcode(inst),
                    _ => true,
                },
        decreases lines.len() - i,
    {
        if let FlatPtxLine::Inst { inst } = &lines[i] {
            if !matches!(inst,KernelInst::LoadParamU32 {..} | KernelInst::LoadParamU64 {..}
                | KernelInst::ReadSpecial {..} | KernelInst::MovU32 {..} | KernelInst::MovF32 {..}
                | KernelInst::LdGlobalBf16ToF32 {..} | KernelInst::LdGlobalF32 {..}
                | KernelInst::StGlobalF32 {..} | KernelInst::LdGlobalU32 {..}
                | KernelInst::AddU32 {..} | KernelInst::SubU32 {..} | KernelInst::MadLoU32 {..}
                | KernelInst::AddU64 {..} | KernelInst::MulWideU32 {..}
                | KernelInst::MinU32 {..} | KernelInst::AndB32 {..} | KernelInst::ShrU32 {..} | KernelInst::SetpU32 {..}
                | KernelInst::AddRnF32 {..} | KernelInst::SubRnF32 {..} | KernelInst::MulRnF32 {..}
                | KernelInst::FmaRnF32 {..} | KernelInst::MaxF32 {..} | KernelInst::SelpF32 {..}
                | KernelInst::Ex2ApproxF32 {..} | KernelInst::RcpApproxFtzF32 {..}) {
                return false;
            }
        }
        i += 1;
    }
    true
}

pub open spec fn ready_grid(s: &OpSpec, p: &KernelProgram, l: &CoreLaunch) -> bool {
    &&& s.domain.dims@.len() > 0
    &&& independent(kernel_lines(p))
    &&& gen_grid::abi_valid(s, p, l)
    &&& gen_grid::program_valid(p, l)
    &&& gen_grid::block_register_budget(p, l)
    &&& forall|inp: InputState| #[trigger]
        input_valid(s, &inp) ==> gen_grid::grid_geometry(s, l, &inp)
    &&& forall|inp: InputState| #[trigger]
        input_valid(s, &inp) ==> exists|base: ThreadContext, mem: Map<int, int>|
            gen_grid::binding(s, l, &inp, base, mem)
}

pub(crate) fn check_float_grid(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    ast: &VerifiedPtxModule,
) -> (ok: bool)
    requires
        spec_ast_refines_program(*l, *p, *ast),
        ast.lines@ == kernel_lines(p),
    ensures
        ok ==> ready_grid(s, p, l),
{
    !s.domain.dims.is_empty() && scalar_lines(&ast.lines) && check_program_valid(p, l, ast)
        && check_abi_valid(s, p, l, &ast.lines) && check_grid_geometry(s, l)
        && check_binding_realizable(s, l)
}

pub proof fn physical(s: &OpSpec, p: &KernelProgram, l: &CoreLaunch)
    requires
        spec_valid(s),
        ready_grid(s, p, l),
        forall|
            inp: InputState,
            base: ThreadContext,
            mem: Map<int, int>,
            choices: spec_fn(nat, nat) -> int,
        | #[trigger]
            gen_grid::binding(s, l, &inp, base, mem) ==> gen_grid::execution(
                s,
                p,
                l,
                &inp,
                #[trigger] gen_grid::grid_contexts(l, &inp, base, choices),
                mem,
            ),
    ensures
        kernel_satisfies_spec(s, p, l),
{
    assert(gen_grid::kernel_satisfies_spec(s, p, l));
    assert forall|
        inp: InputState,
        base: ThreadContext,
        mem: Map<int, int>,
        choices: spec_fn(nat, nat) -> int,
    | #[trigger]
        cells::binding(s, &inp, l.params@, base, mem) implies static_grid::grid_execution(
        s,
        p,
        &inp,
        #[trigger] static_geom::grid_contexts(l, base, choices),
        mem,
    ) by {
        assert(cells::pointers(s, l.params@));
    }
}

} // verus!
