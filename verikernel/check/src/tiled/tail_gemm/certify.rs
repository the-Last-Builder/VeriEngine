//! Certify either a projection (including split-major partials) or its reduction.
use super::contract::*;
use super::epilogue;
use super::execution::*;
use super::formula::*;
use super::grid::*;
use super::image::*;
use super::matrix::*;
use super::plan::*;
use super::{combine, join_contract::*, join_math, split_layout, split_math};
use crate::tiled::contraction_eval::ContractionSpec;
use verikernel_model::satisfaction::*;

verus! {

pub open spec fn stage(s: &OpSpec, p: Plan, c: Option<ContractionSpec>) -> bool {
    match c {
        Some(spec) => dot_spec(s, &spec, p),
        None => if p.k == 0 {
            join_spec(s, p)
        } else {
            split_layout::split_spec(s, p)
        },
    }
}

proof fn contraction(g: Grid, c: Option<ContractionSpec>, p: Plan)
    requires
        gen_grid::binding(&g.s, &g.l, &g.inp, g.base, g.mem),
        spec_labels_unique(g.lines()),
        p.launch(&g.l),
        p.room(&g.p),
        p.code(g.lines()),
        stage(&g.s, p, c),
        g.owner == (|_b: u32, q: Shape| p.tile(g.inp).owner(q)),
    ensures
        exists|ns: Seq<nat>, after: Map<int, int>|
            gen_grid::grid_return(&g.s, &g.p, &g.inp, g.ctxs(), g.mem, ns, after),
{
    reveal(gen_grid::binding);
    if let Some(spec) = c {
        math(g, spec, p);
    } else if p.k == 0 {
        join_math::layout(g, p);
    } else {
        split(g, p);
    }
    assemble(g, p);
    assert forall|t: int| 0 <= t < g.ctxs().len() implies #[trigger] terminates(g, t) by {
        let lane = Lane { g, plan: p, t };
        let z = if p.k > 0 {
            epilogue::execute(lane)
        } else {
            combine::execute(lane)
        };
        assert(g.finished(t, z));
    }
    super::image::returns(g);
}

proof fn certify(s: &OpSpec, k: &KernelProgram, l: &CoreLaunch, c: Option<ContractionSpec>, p: Plan)
    requires
        stage(s, p, c),
        p.launch(l),
        p.room(k),
        p.code(kernel_lines(k)),
        ready_grid(s, k, l),
    ensures
        kernel_satisfies_spec(s, k, l),
{
    assert forall|
        inp: InputState,
        base: ThreadContext,
        mem: Map<int, int>,
        choices: spec_fn(nat, nat) -> int,
    | #[trigger]
        gen_grid::binding(s, l, &inp, base, mem) implies gen_grid::execution(
        s,
        k,
        l,
        &inp,
        #[trigger] gen_grid::grid_contexts(l, &inp, base, choices),
        mem,
    ) by {
        reveal(gen_grid::execution);
        let g = Grid {
            s: *s,
            l: *l,
            p: *k,
            inp,
            base,
            mem,
            choices,
            owner: |_b: u32, q: Shape| p.tile(inp).owner(q),
        };
        assert(g.owner =~= (|_b: u32, q: Shape| p.tile(g.inp).owner(q)));
        contraction(g, c, p);
    }
    if p.k == 0 {
        join_math::valid(s, p);
    } else if c is None {
        split_math::valid(s, p);
    }
    physical(s, k, l);
}

pub(super) fn verify(s: &OpSpec, k: &KernelProgram, l: &CoreLaunch, ast: &VerifiedPtxModule) -> (ok:
    bool)
    requires
        spec_ast_refines_program(*l, *k, *ast),
        ast.lines@ == kernel_lines(k),
    ensures
        ok ==> kernel_satisfies_spec(s, k, l),
{
    let single_warp = l.block[1] == 1;
    let (c, p) = match ast.lines.len() {
        49 => {
            if let Some((spec, plan)) = parse_dot(s, single_warp) {
                (Some(spec), plan)
            } else {
                let Some(plan) = split_layout::parse(s, single_warp) else {
                    return false;
                };
                (None, plan)
            }
        },
        26 => {
            let Some(p) = parse_join(s, single_warp) else {
                return false;
            };
            (None, p)
        },
        _ => return false,
    };
    if !p.matches(l, k, &ast.lines) || !check_float_grid(s, k, l, ast) {
        return false;
    }
    proof {
        certify(s, k, l, c, p);
    }
    true
}

} // verus!
