//! The existing pipeline checker certifies the reference loop. Comparing
//! both lowered instruction streams constructs the change of schedule
//! required to transfer its execution theorem to the actual program.
use super::reference_loop::*;
use super::service;
use super::simulation::*;
use super::wait_lowering::*;
use super::wait_sites::*;
use crate::tiled::{
    pipeline,
    prelude::{check_abi_valid, check_program_valid},
};
use verikernel_format::lower_ptx;
use verikernel_model::effects::element::ownership as cells;
use verikernel_model::launch::CoreParamKind;
use verikernel_model::satisfaction::{self, *};
use verikernel_model::*;

verus! {

fn tensor_parameters(s: &OpSpec, l: &CoreLaunch) -> (ok: bool)
    ensures
        ok ==> !cells::pointers(s, l.params@),
{
    let mut i = 0;
    while i < l.params.len()
        invariant
            i <= l.params@.len(),
        decreases l.params@.len() - i,
    {
        if matches!(&l.params[i].kind,CoreParamKind::TensorMap{..}) {
            return true;
        }
        i += 1;
    }
    false
}

pub(super) fn verify(s: &OpSpec, p: KernelProgram, l: &CoreLaunch, ast: &VerifiedPtxModule) -> (ok:
    bool)
    requires
        spec_ast_refines_program(*l, p, *ast),
        ast.lines@ == kernel_lines(&p),
    ensures
        ok ==> satisfaction::kernel_satisfies_spec(s, &p, l),
{
    if l.block[0] != 128 || l.block[1] != 1 || l.block[2] != 1 || l.tensor_maps.is_empty() {
        return false;
    }
    let Some((j, k)) = scan(&ast.lines) else {
        return false;
    };
    if !tensor_parameters(s, l) || !check_abi_valid(s, &p, l, &ast.lines) || !check_program_valid(
        &p,
        l,
        ast,
    ) {
        return false;
    }
    let Some(q) = reference(p) else {
        return false;
    };
    let Ok(module) = lower_ptx(l, &q) else {
        return false;
    };
    if !pipeline::verify_contraction_pipeline(s, &q, l, &module) {
        return false;
    }
    let ghost a = ring(ast.lines@, j, k);
    if !compare(&module.lines, j, k, Ghost(a)) {
        return false;
    }
    proof {
        let b = ring(module.lines@, j, k);
        assert forall|mem: Map<int, int>| #[trigger]
            spec_initial_state_for_program(&p, mem) == spec_initial_state_for_program(&q, mem) by {}
        service::transfer(s, &p, &q, l, Change { a, b });
    }
    true
}

} // verus!
