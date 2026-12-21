//! Combine the expression, mixed-dtype ABI and physical grid certificates.
use super::binding::*;
use super::domain::*;
use super::inputs;
use super::output::*;
use super::ownership::*;
use super::{direct, materialized, merge_exec, parameters, parts, reference};
use crate::tiled::prelude::*;
use crate::tiled::tail_gemm::{execution::*, grid::*, image::*};
use verikernel_model::satisfaction::*;

verus! {

proof fn grid(g: Grid, k: Stage)
    requires
        gen_grid::binding(&g.s, &g.l, &g.inp, g.base, g.mem),
        semantics(&g.s, k),
        k.declares(&g.s),
        parameters::signature(&g.s, &g.l),
        k.launch(&g.l),
        k.room(&g.p),
        k.code(g.lines()),
        spec_labels_unique(g.lines()),
        g.owner == owner(g.inp, k),
    ensures
        exists|ns: Seq<nat>, after: Map<int, int>|
            gen_grid::grid_return(&g.s, &g.p, &g.inp, g.ctxs(), g.mem, ns, after),
{
    assemble(g, k);
    assert forall|t: int| 0 <= t < g.ctxs().len() implies #[trigger] terminates(g, t) by {
        let l = Work { g, k, t };
        let z = if k is Merge {
            merge_exec::execute(l)
        } else if k is Parts {
            parts::execute(l)
        } else {
            direct::execute(l)
        };
        assert(g.finished(t, z));
    }
    crate::tiled::tail_gemm::image::returns(g);
}

proof fn certify(s: &OpSpec, p: &KernelProgram, l: &CoreLaunch, k: Stage)
    requires
        semantics(s, k),
        spec_valid(s),
        k.declares(s),
        parameters::signature(s, l),
        k.launch(l),
        k.room(p),
        k.code(kernel_lines(p)),
        ready_grid(s, p, l),
    ensures
        kernel_satisfies_spec(s, p, l),
{
    assert forall|
        inp: InputState,
        base: ThreadContext,
        mem: Map<int, int>,
        choices: spec_fn(nat, nat) -> int,
    | #[trigger]
        gen_grid::binding(s, l, &inp, base, mem) implies gen_grid::execution(
        s,
        p,
        l,
        &inp,
        #[trigger] gen_grid::grid_contexts(l, &inp, base, choices),
        mem,
    ) by {
        reveal(gen_grid::execution);
        let g = Grid { s: *s, p: *p, l: *l, inp, base, mem, choices, owner: owner(inp, k) };
        grid(g, k);
    }
    physical(s, p, l);
}

pub(crate) fn verify(s: &OpSpec, p: &KernelProgram, l: &CoreLaunch, ast: &VerifiedPtxModule) -> (ok:
    bool)
    requires
        spec_ast_refines_program(*l, *p, *ast),
        ast.lines@ == kernel_lines(p),
    ensures
        ok ==> kernel_satisfies_spec(s, p, l),
{
    let k = match ast.lines.len() {
        124 => {
            if s.domain.dims.len() != 1 {
                return false;
            }
            Stage::Direct(s.domain.dims[0].max)
        },
        133 => Stage::Parts,
        51 => Stage::Merge,
        _ => return false,
    };
    if !k.matches(l, p, &ast.lines) {
        return false;
    }
    let valid = if matches!(k,Stage::Merge) {
        materialized::check(s)
    } else {
        reference::check(s, k)
    };
    if !valid || !scalar_lines(&ast.lines) || !check_program_valid(p, l, ast) || !parameters::check(
        s,
        p,
        l,
    ) || !check_grid_geometry(s, l) {
        return false;
    }
    proof {
        assert forall|inp: InputState| #[trigger] input_valid(s, &inp) implies exists|
            base: ThreadContext,
            mem: Map<int, int>,
        |
            gen_grid::binding(s, l, &inp, base, mem) by {
            inputs::shapes(s, k, inp);
            realize(s, l, &inp);
        }
        certify(s, p, l, k);
    }
    true
}

} // verus!
