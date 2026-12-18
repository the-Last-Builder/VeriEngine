//! Declaration binding must not depend on which paths execute.
use verikernel_model::encoding::*;
use verikernel_model::ir::*;
use verikernel_model::launch::CoreLaunch;
use verikernel_model::satisfaction::*;
use verimath_model::opspec::OpSpec;
use vstd::prelude::*;

verus! {

proof fn undeclared_shared_address(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    pc: int,
    id: u32,
    dst: Reg32,
)
    requires
        0 <= pc < kernel_lines(p).len(),
        kernel_lines(p)[pc] == (FlatPtxLine::Inst {
            inst: KernelInst::SmemBase { region_id: id, dst_r: dst },
        }),
        spec_find_shared_decl(l, id) is None,
    ensures
        !kernel_program_valid(p, l),
        !kernel_satisfies_spec(s, p, l),
{
    assert(!kernel_program_valid(p, l));
}

} // verus!
