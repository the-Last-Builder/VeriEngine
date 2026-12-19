//! Exercise the actual lowering, grid slice, and empty register banks. The
//! argument table includes a pointer; its contents do not supply the map.
use super::*;
use crate::encoding::*;

verus! {

spec fn declarations(l: &CoreLaunch) -> bool {
    let ps = l.params@;
    let ms = l.tensor_maps@;
    &&& l.entry_name@ == seq![b'k'] && l.target_arch == TargetArch::Sm90a
    &&& l.block[0] == 64 && l.block[1] == 1 && l.block[2] == 1
    &&& l.grid[0] == (DimExpr::Const { val: 2 }) && l.grid[1] == (DimExpr::Const { val: 1 })
        && l.grid[2] == l.grid[1]
    &&& ps.len() == 2 && ps[0].name@ == seq![b'a'] && ps[1].name@ == seq![b'b']
    &&& ps[0].param_id == 12 && ps[0].kind == (CoreParamKind::Ptr { buf_id: 2 })
    &&& ps[1].param_id == 6 && ps[1].kind == (CoreParamKind::TensorMap { map_id: 17 })
    &&& ms.len() == 1 && ms[0].map_id == 17 && ms[0].buf_id == 2
    &&& l.shared_regions@.len() == 0 && l.static_smem_bytes == 0 && l.dynamic_smem_bytes == 0
        && l.max_smem_limit == 64
}

spec fn arguments() -> Binding {
    Binding { origin: 1024, offsets: seq![0nat, 64nat], buffers: Map::empty() }
}

spec fn place() -> Placement {
    Placement { origin: 0, offsets: Seq::empty() }
}

spec fn cvta(id: u32) -> KernelInst {
    KernelInst::LoadParamTensorMap { dst_rd: Reg64 { id: 1 }, param_id: id }
}

proof fn placed(l: &CoreLaunch)
    requires
        declarations(l),
    ensures
        grid_geometry(l),
        placement::admissible(l, place()),
        descriptor(l, arguments(), 17) == Some(
            Descriptor { param_id: 6, address: 1088, map: l.tensor_maps@[0] },
        ),
        spec_find_param_decl(l, 12) == Some(l.params@[0]),
{
    reveal_with_fuel(spec_find_param_rec, 3);
    assert forall|i: int| 0 <= i < 2 implies satisfaction::kernel_symbol(
        (#[trigger] l.params@[i]).name@,
    ) by {
        assert(i == 0 || i == 1);
    }
    assert(binding::layout(l, arguments()));
    lemma_lookup(l, arguments(), 17, 1, 0);
}

proof fn entry(l: &CoreLaunch, prog: &KernelProgram, base: ThreadContext)
    requires
        declarations(l),
        prog.reg_rd_count == 2,
        prog.body@ == seq![KernelStmt::Inst { site_id: 42, inst: cvta(6) }],
{
    hide(load_param);
    hide(descriptor);
    hide(placement::admissible);
    hide(words::advance);
    placed(l);
    reveal_with_fuel(spec_lower_body, 2);
    let choices = |_: nat, _: nat| 0int;
    let mem = Map::<int, int>::empty();
    let b = cta::launch(l, prog, cta::members(l, grid_contexts(l, base, choices), 1), mem);
    let z = realization::initial(b);
    let dst = Reg64 { id: 1 };
    let d = descriptor(l, arguments(), 17)->Some_0;
    assert(b.lines =~= seq![FlatPtxLine::Inst { inst: cvta(6) }, FlatPtxLine::Ret]);
    let y = lemma_entry(l, prog, base, choices, mem, 1, 1, place(), arguments(), dst, d);
    assert(y.xs[0] == z.xs[0] && y.xs[0].group.round == 0);
    assert(y.xs[0].group.warp.threads[31].rd[1] is None);
    let w = y.xs[1].group.warp;
    assert(w.threads[31].pc == 1 && spec_current_rd(w.threads[31], dst) == Ok(1088int));
    assert(w.threads[31].rd[0] is None && w.threads[31].mem == mem);
    // One lane has already reached Ret; the other 31 still fetch the map.
    let x = z.xs[1];
    let u = x.group.warp;
    let warp = rounds::WarpState { threads: u.threads.update(31, w.threads[31]), ..u };
    let mixed = Local { group: Group { warp, ..x.group }, ..x };
    let stale = Live { xs: z.xs.update(1, mixed), ..z };
    assert(!warp::warp_ready(b.lines, warp.threads)) by {
        assert(warp.threads[31].pc != warp.threads[0].pc);
    }
    assert(step(l, place(), arguments(), b, stale, 1) is None);
    let other = CoreLaunch { target_arch: TargetArch::Sm120a, ..*l };
    assert(step(&other, place(), arguments(), b, z, 1) is None);
    if let Some(t) = step(l, place(), arguments(), b, y, 1) {
        lemma_step(l, place(), arguments(), b, y, 1, t);
        assert(t.xs[1].group.warp.threads[0].pc == 2);
        assert(false);
    }
}

/// Both malformed instructions are fetched at PC zero. The pointer
/// parameter is present, and the destination at the bank bound is absent.
proof fn rejected(l: &CoreLaunch, prog: &KernelProgram, base: ThreadContext, id: u32)
    requires
        declarations(l),
        (id == 12 && prog.reg_rd_count == 2) || (id == 6 && prog.reg_rd_count == 1),
        prog.body@ == seq![KernelStmt::Inst { site_id: 42, inst: cvta(id) }],
{
    hide(descriptor);
    hide(placement::admissible);
    placed(l);
    reveal_with_fuel(spec_lower_body, 2);
    let contexts = cta::members(l, grid_contexts(l, base, |_, _| 0int), 1);
    let b = cta::launch(l, prog, contexts, Map::empty());
    let z = realization::initial(b);
    assert(b.lines[0] == (FlatPtxLine::Inst { inst: cvta(id) }));
    assert(load_param(l, arguments(), b.lines, b.contexts[32], b.init) is None);
    let loads = Seq::new(
        32,
        |a: int|
            load_param(l, arguments(), b.lines, b.contexts[32 + a], z.xs[1].group.warp.threads[a]),
    );
    assert(loads[0] is None);
    assert(step(l, place(), arguments(), b, z, 1) is None);
}

} // verus!
