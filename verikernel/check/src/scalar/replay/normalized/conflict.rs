//! Pairwise thread conflict-freedom proof for normalized replay.
use super::geometry::*;
use super::program::*;
use super::spec::*;
use crate::model_proofs::geometry::core::*;
use crate::model_proofs::global_effects::core::*;
use crate::model_proofs::ideal::grid::*;
use crate::model_proofs::interference::*;
use crate::model_proofs::satisfaction_grid::grid::*;
use verikernel_model::effects::element::ownership as cells;
use verikernel_model::effects::*;
use verikernel_model::geometry::*;
use verikernel_model::global_effects::*;
use verikernel_model::ideal::grid::*;
use verikernel_model::ideal::*;
use verikernel_model::interference::{self, *};
use verikernel_model::ir::*;
use verikernel_model::launch::CoreLaunch;
use verikernel_model::machine::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::grid::*;
use verikernel_model::satisfaction::*;
use verimath_check::graph::domain::*;
use verimath_check::graph::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::expr::weighted::application::grouped::score;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::{Access, Expr, OpSpec, Sort, Storage, ValueId};
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

pub(super) proof fn lemma_conflict_free(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    ms: &MatchedSpec,
    mp: &MatchedProgram,
    inp: &InputState,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    ns: Seq<nat>,
)
    requires
        spec_valid(s),
        ms.valid(s, l),
        contexts.len() == grid_threads(l),
        ns.len() == contexts.len(),
        cells::binding(s, inp, l.params@, contexts[0], mem),
        forall|t: int|
            0 <= t < contexts.len() ==> (#[trigger] contexts[t]).params_u64
                == contexts[0].params_u64,
        ({
            let lines = kernel_lines(p);
            let init = spec_initial_state_for_program(p, mem);
            let traces = isolated_traces(lines, contexts, init, ns);
            forall|t: int|
                0 <= t < contexts.len() ==> {
                    let evs = #[trigger] traces[t];
                    let r = ms.geom.row_at(l, t as nat);
                    &&& cells::accesses_allowed(s, inp, contexts[t], evs)
                    &&& evs.len() > 0
                    &&& (forall|ei: int| 0 <= ei < evs.len() - 1 ==> !(#[trigger] evs[ei]).is_write)
                    &&& evs.last().is_write
                    &&& evs.last().addr == element::at(s, contexts[0], ms.o_buf, seq![r.output])
                    &&& evs.last().width == 2
                }
        }),
    ensures
        conflict_free(
            isolated_traces(kernel_lines(p), contexts, spec_initial_state_for_program(p, mem), ns),
        ),
{
    hide(spec_valid);
    hide(cells::binding);
    hide(spec_step);
    hide(spec_collect_trace_events);
    let lines = kernel_lines(p);
    let init = spec_initial_state_for_program(p, mem);
    let traces = isolated_traces(lines, contexts, init, ns);
    assert forall|t: int, i: int, u: int, j: int|
        occurrence(traces, t, i) && occurrence(traces, u, j) && t != u implies !conflicts(
        #[trigger] traces[t][i],
        #[trigger] traces[u][j],
    ) by {
        let e = traces[t][i];
        let f = traces[u][j];
        if conflicts(e, f) {
            let a = if e.addr >= f.addr {
                e.addr
            } else {
                f.addr
            };
            assert(e.addr <= a < e.addr + e.width && f.addr <= a < f.addr + f.width);
            assert(cells::accesses_allowed(s, inp, contexts[0], traces[t])) by {
                assert forall|ei: int| 0 <= ei < traces[t].len() implies exists|b: u32, pos: Shape|
                    cells::permitted_at(s, inp, contexts[0], #[trigger] traces[t][ei], b, pos) by {
                    let (b, pos) = choose|b: u32, pos: Shape|
                        cells::permitted_at(s, inp, contexts[t], traces[t][ei], b, pos);
                    assert(cells::permitted_at(s, inp, contexts[0], traces[t][ei], b, pos));
                }
            }
            assert(cells::accesses_allowed(s, inp, contexts[0], traces[u])) by {
                assert forall|ei: int| 0 <= ei < traces[u].len() implies exists|b: u32, pos: Shape|
                    cells::permitted_at(s, inp, contexts[0], #[trigger] traces[u][ei], b, pos) by {
                    let (b, pos) = choose|b: u32, pos: Shape|
                        cells::permitted_at(s, inp, contexts[u], traces[u][ei], b, pos);
                    assert(cells::permitted_at(s, inp, contexts[0], traces[u][ei], b, pos));
                }
            }
            let (b1, p1) = choose|b: u32, pos: Shape|
                cells::permitted_at(s, inp, contexts[0], e, b, pos);
            let (b2, p2) = choose|b: u32, pos: Shape|
                cells::permitted_at(s, inp, contexts[0], f, b, pos);
            assert(cells::owns_byte(s, inp, contexts[0], b1, p1, a));
            assert(cells::owns_byte(s, inp, contexts[0], b2, p2, a));
            crate::model_proofs::effects_ownership::ownership::lemma_unique_owner(
                s,
                inp,
                l.params@,
                contexts[0],
                mem,
                b1,
                p1,
                b2,
                p2,
                a,
            );
            assert(b1 == b2 && p1 == p2);
            // Both events access the same cell; since at least one is a write, the cell's buffer
            // must be `ms.o_buf` (the sole non-`In` buffer), which is not readable.
            assert(b1 == ms.o_buf);
            assert(!readable_buffer(s, ms.o_buf as int));
            assert(e.is_write && f.is_write);
            assert(i == traces[t].len() - 1 && j == traces[u].len() - 1);
            let rt = ms.geom.row_at(l, t as nat);
            let ru = ms.geom.row_at(l, u as nat);
            assert(e.addr == f.addr);
            assert(rt.output == ru.output);
            lemma_output_injective(ms.geom, l, t as nat, u as nat);
        }
    }
}

} // verus!
