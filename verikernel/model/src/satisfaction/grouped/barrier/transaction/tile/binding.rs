//! The address returned by `cvta.param` names an argument, not the buffer
//! base or the contents of a pointer parameter. Offsets follow declaration
//! order. IDs in the parameter, tensor map, and buffer tables are independent.
use super::*;
use crate::encoding::*;
use crate::satisfaction::*;

pub mod arguments;

verus! {

pub ghost struct Allocation {
    pub base: u64,
    pub bytes: nat,
}

/// Physical inputs to check, not evidence of readability or write permission.
pub ghost struct Binding {
    pub origin: u64,
    pub offsets: Seq<nat>,
    pub buffers: Map<u32, Allocation>,
}

pub ghost struct Descriptor {
    pub param_id: u32,
    pub address: int,
    pub map: CoreTensorMapDecl,
}

pub open spec fn argument_bytes(k: CoreParamKind) -> int {
    match k {
        CoreParamKind::Ptr { .. } => 8,
        CoreParamKind::ScalarDim { .. } => 4,
        CoreParamKind::TensorMap { .. } => 128,
    }
}

/// Bound the entire argument, not just its start. The descriptor profile
/// uses one argument per map ID; different maps can name the same buffer.
pub open spec fn layout(l: &CoreLaunch, b: Binding) -> bool {
    let ps = l.params@;
    let ms = l.tensor_maps@;
    &&& b.offsets.len() == ps.len() && b.origin > 0 && b.origin % 64 == 0
    &&& kernel_symbol(l.entry_name@)
    &&& forall|i: int|
        0 <= i < ps.len() ==> {
            let d = #[trigger] ps[i];
            let n = argument_bytes(d.kind);
            &&& kernel_symbol(d.name@) && d.name@ != l.entry_name@
            &&& spec_find_param_decl(l, d.param_id) == Some(d)
            &&& b.offsets[i] as int % (if d.kind is TensorMap {
                64int
            } else {
                n
            }) == 0
            &&& b.offsets[i] + n <= 32764 && b.origin + b.offsets[i] + n <= 18446744073709551616
        }
    &&& forall|i: int, j: int|
        #![trigger ps[i], ps[j]]
        0 <= i < j < ps.len() ==> {
            &&& ps[i].param_id != ps[j].param_id && ps[i].name@ != ps[j].name@
            &&& ps[i].kind is TensorMap ==> ps[i].kind != ps[j].kind
            &&& b.offsets[i] + argument_bytes(ps[i].kind) <= b.offsets[j]
        }
    &&& forall|i: int, j: int|
        #![trigger ms[i], ms[j]]
        0 <= i < j < ms.len() ==> ms[i].map_id != ms[j].map_id
}

pub open spec fn declares(l: &CoreLaunch, id: u32, key: (int, int)) -> bool {
    &&& 0 <= key.0 < l.params@.len() && 0 <= key.1 < l.tensor_maps@.len()
    &&& l.params@[key.0].kind == (CoreParamKind::TensorMap { map_id: id })
    &&& l.tensor_maps@[key.1].map_id == id
}

pub open spec fn descriptor(l: &CoreLaunch, b: Binding, id: u32) -> Option<Descriptor> {
    if layout(l, b) && (exists|k: (int, int)| declares(l, id, k)) {
        let k = choose|k: (int, int)| declares(l, id, k);
        Some(
            Descriptor {
                param_id: l.params@[k.0].param_id,
                address: b.origin + b.offsets[k.0],
                map: l.tensor_maps@[k.1],
            },
        )
    } else {
        None
    }
}

pub proof fn lemma_lookup(l: &CoreLaunch, b: Binding, id: u32, i: int, j: int)
    requires
        layout(l, b),
        declares(l, id, (i, j)),
    ensures
        descriptor(l, b, id) == Some(
            Descriptor {
                param_id: l.params@[i].param_id,
                address: b.origin + b.offsets[i],
                map: l.tensor_maps@[j],
            },
        ),
{
    let k = choose|k: (int, int)| declares(l, id, k);
    assert(declares(l, id, k));
    assert(i == k.0 && j == k.1);
}

pub proof fn lemma_descriptor(l: &CoreLaunch, b: Binding, id: u32, d: Descriptor) -> (k: (int, int))
    requires
        descriptor(l, b, id) == Some(d),
    ensures
        layout(l, b),
        declares(l, id, k),
        d.map == l.tensor_maps@[k.1] && d.map.map_id == id,
        d.param_id == l.params@[k.0].param_id,
        spec_find_param_decl(l, d.param_id) == Some(l.params@[k.0]),
        d.address == b.origin + b.offsets[k.0],
        d.address % 64 == 0 && 0 < d.address && d.address + 128 <= 18446744073709551616,
        d.address + 128 <= b.origin + 32764,
{
    let k = choose|k: (int, int)| declares(l, id, k);
    assert(declares(l, id, k));
    k
}

pub proof fn lemma_identity(l: &CoreLaunch, b: Binding, d: Descriptor, e: Descriptor)
    requires
        descriptor(l, b, d.map.map_id) == Some(d),
        descriptor(l, b, e.map.map_id) == Some(e),
    ensures
        d == e || d.address + 128 <= e.address || e.address + 128 <= d.address,
        d.address == e.address <==> d.param_id == e.param_id,
        d.address == e.address <==> d.map.map_id == e.map.map_id,
{
    let i = lemma_descriptor(l, b, d.map.map_id, d);
    let j = lemma_descriptor(l, b, e.map.map_id, e);
    if i.0 == j.0 {
        assert(d.map.map_id == e.map.map_id);
    }
}

/// Resolve the reached `cvta.param.u64` by its parameter symbol. A later
/// transfer independently reads its descriptor register, even after reuse.
pub open spec fn load_param(
    l: &CoreLaunch,
    b: Binding,
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
) -> Option<ThreadState> {
    if s.pc >= lines.len() || ctx.target_arch != l.target_arch || !spec_state_well_formed(s) {
        None
    } else {
        match lines[s.pc as int] {
            FlatPtxLine::Inst { inst: KernelInst::LoadParamTensorMap { dst_rd, param_id } } => {
                match spec_find_param_decl(l, param_id) {
                    Some(CoreParamDecl { kind: CoreParamKind::TensorMap { map_id }, .. }) => {
                        match descriptor(l, b, map_id) {
                            Some(d) if d.param_id == param_id && dst_rd.id < s.rd.len() => Some(
                                spec_with_pc(spec_set_rd(s, dst_rd.id, d.address), s.pc + 1),
                            ),
                            _ => None,
                        }
                    },
                    _ => None,
                }
            },
            _ => None,
        }
    }
}

/// Recover the declared identity from the successful step, without a
/// caller-selected descriptor or a promise about what the register holds.
pub proof fn lemma_loaded(
    l: &CoreLaunch,
    b: Binding,
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
    t: ThreadState,
) -> (d: Descriptor)
    requires
        load_param(l, b, lines, ctx, s) == Some(t),
    ensures
        s.pc < lines.len() && ctx.target_arch == l.target_arch,
        descriptor(l, b, d.map.map_id) == Some(d),
        match lines[s.pc as int] {
            FlatPtxLine::Inst { inst: KernelInst::LoadParamTensorMap { dst_rd, param_id } } => {
                &&& param_id == d.param_id && dst_rd.id < s.rd.len()
                &&& t == spec_with_pc(spec_set_rd(s, dst_rd.id, d.address), s.pc + 1)
                &&& spec_current_rd(t, dst_rd) == Ok(d.address)
            },
            _ => false,
        },
{
    hide(descriptor);
    let id = lines[s.pc as int]->Inst_inst->LoadParamTensorMap_param_id;
    let map_id = spec_find_param_decl(l, id)->Some_0.kind->TensorMap_map_id;
    let d = descriptor(l, b, map_id)->Some_0;
    lemma_descriptor(l, b, map_id, d);
    d
}

pub proof fn lemma_load_param(
    l: &CoreLaunch,
    b: Binding,
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
    dst: Reg64,
    d: Descriptor,
) -> (t: ThreadState)
    requires
        descriptor(l, b, d.map.map_id) == Some(d),
        ctx.target_arch == l.target_arch,
        spec_state_well_formed(s),
        dst.id < s.rd.len(),
        s.pc < lines.len(),
        lines[s.pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::LoadParamTensorMap { dst_rd: dst, param_id: d.param_id },
        }),
    ensures
        load_param(l, b, lines, ctx, s) == Some(t),
        t == spec_with_pc(spec_set_rd(s, dst.id, d.address), s.pc + 1),
        spec_current_rd(t, dst) == Ok(d.address),
        spec_state_well_formed(t) && spec_same_register_shape(s, t),
{
    lemma_descriptor(l, b, d.map.map_id, d);
    let t = spec_with_pc(spec_set_rd(s, dst.id, d.address), s.pc + 1);
    assert forall|i: int| 0 <= i < t.rd.len() implies match #[trigger] t.rd[i] {
        Some(v) => 0 <= v < 18446744073709551616,
        None => true,
    } by {
        if i != dst.id {
            assert(t.rd[i] == s.rd[i]);
        }
    }
    t
}

} // verus!
