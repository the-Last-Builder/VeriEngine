//! Verified cut extraction (`extract_cut_spec`) with exact live-out completeness proofs.
//!
//! Given an untouched reference `OpSpec` and a declarative `CutRegion`, computes exact
//! backwards liveness against the rest of `ref_spec`, exports every node required by
//! external outputs or downstream consumers outside the cut, and synthesizes a
//! well-formed standalone `OpSpec` for the cut.
use super::types::*;
use super::well_formed::*;
use verimath_model::graph::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

fn mark_operands(op: Expr, flags: &mut Vec<bool>, limit: usize)
    requires
        limit <= old(flags).len(),
        limit <= u32::MAX,
        operands_before(op, limit as int),
    ensures
        final(flags).len() == old(flags).len(),
        forall|j: int|
            0 <= j < old(flags).len() ==> final(flags)@[j] == (old(flags)@[j] || (j < limit
                && expr_uses_node(op, j as u32))),
{
    match op {
        Expr::BoolLit { .. }
        | Expr::IntLit { .. }
        | Expr::RealLit { .. }
        | Expr::Dim { .. }
        | Expr::Scalar { .. }
        | Expr::Coord { .. }
        | Expr::Local { .. }
        | Expr::Length { .. } => {},
        Expr::Read { index: a, .. }
        | Expr::Unary { arg: a, .. }
        | Expr::Cast { arg: a, .. }
        | Expr::Quantize { arg: a, .. }
        | Expr::Decode { bits: a, .. } => {
            flags[a.node as usize] = true;
        },
        Expr::At { value: a, index: b, .. }
        | Expr::Binary { lhs: a, rhs: b, .. }
        | Expr::Let { value: a, body: b } => {
            flags[a.node as usize] = true;
            flags[b.node as usize] = true;
        },
        Expr::If { cond: a, then_expr: b, else_expr: c }
        | Expr::Reduce { lo: a, hi: b, body: c, .. } => {
            flags[a.node as usize] = true;
            flags[b.node as usize] = true;
            flags[c.node as usize] = true;
        },
        Expr::Fold { init: a, lo: b, hi: c, step: d } => {
            flags[a.node as usize] = true;
            flags[b.node as usize] = true;
            flags[c.node as usize] = true;
            flags[d.node as usize] = true;
        },
    }
}

/// Compute exact backwards liveness `live[i] == node_live_in_spec(ref_spec, i)` for all nodes.
fn compute_spec_liveness(ref_spec: &OpSpec) -> (live: Vec<bool>)
    requires
        well_formed(ref_spec),
        ref_spec.math.nodes@.len() <= u32::MAX,
    ensures
        live@.len() == ref_spec.math.nodes@.len(),
        forall|i: int|
            0 <= i < live@.len() ==> (#[trigger] live@[i]) == node_live_in_spec(ref_spec, i),
{
    let n = ref_spec.math.nodes.len();
    let mut live: Vec<bool> = Vec::with_capacity(n);
    let mut is_out: Vec<bool> = Vec::with_capacity(n);
    let mut k = 0;
    while k < n
        invariant
            k <= n,
            live.len() == k,
            is_out.len() == k,
            forall|j: int| 0 <= j < k ==> !live@[j] && !is_out@[j],
        decreases n - k,
    {
        live.push(false);
        is_out.push(false);
        k += 1;
    }
    let mut oi = 0;
    while oi < ref_spec.math.outputs.len()
        invariant
            well_formed(ref_spec),
            n == ref_spec.math.nodes.len(),
            n <= u32::MAX,
            live.len() == n,
            is_out.len() == n,
            oi <= ref_spec.math.outputs.len(),
            forall|j: int|
                0 <= j < n ==> live@[j] == is_out@[j] && is_out@[j] == (exists|o: int|
                    0 <= o < oi && (#[trigger] ref_spec.math.outputs@[o]).body.node == j as u32),
        decreases ref_spec.math.outputs.len() - oi,
    {
        let node = ref_spec.math.outputs[oi].body.node as usize;
        assert(node < n) by {
            let o = ref_spec.math.outputs@[oi as int];
            assert(output_def_well_formed(ref_spec, o.target, &o.body));
            assert(node_at(ref_spec.math.nodes@, o.body) is Some);
        };
        live[node] = true;
        is_out[node] = true;
        oi += 1;
    }

    let mut cur = n;
    while cur > 0
        invariant
            well_formed(ref_spec),
            n == ref_spec.math.nodes.len(),
            n <= u32::MAX,
            live.len() == n,
            is_out.len() == n,
            cur <= n,
            forall|j: int| 0 <= j < n ==> is_out@[j] == is_ref_output_node(ref_spec, j as u32),
            forall|j: int|
                0 <= j < n ==> live@[j] == (is_ref_output_node(ref_spec, j as u32) || exists|k: int|

                    cur <= k < n && j < k && expr_uses_node(
                        #[trigger] ref_spec.math.nodes@[k],
                        j as u32,
                    ) && node_live_in_spec(ref_spec, k)),
            forall|j: int| cur <= j < n ==> live@[j] == node_live_in_spec(ref_spec, j),
        decreases cur,
    {
        cur -= 1;
        assert(live@[cur as int] == node_live_in_spec(ref_spec, cur as int)) by {
            assert forall|k: int|
                cur < k < n && expr_uses_node(
                    #[trigger] ref_spec.math.nodes@[k],
                    cur as u32,
                ) implies cur <= k < n by {};
        };
        if live[cur] {
            let op = ref_spec.math.nodes[cur];
            assert(operands_before(op, cur as int));
            let ghost prev_live = live@;
            mark_operands(op, &mut live, cur);
            assert forall|j: int| 0 <= j < n implies live@[j] == (is_ref_output_node(
                ref_spec,
                j as u32,
            ) || exists|k: int|
                cur <= k < n && j < k && expr_uses_node(
                    #[trigger] ref_spec.math.nodes@[k],
                    j as u32,
                ) && node_live_in_spec(ref_spec, k)) by {
                if live@[j] {
                    if prev_live[j] {
                        if !is_ref_output_node(ref_spec, j as u32) {
                            let kw = choose|k: int|
                                cur + 1 <= k < n && j < k && expr_uses_node(
                                    #[trigger] ref_spec.math.nodes@[k],
                                    j as u32,
                                ) && node_live_in_spec(ref_spec, k);
                            assert(cur <= kw < n && j < kw);
                        }
                    } else {
                        assert(j < cur && expr_uses_node(
                            ref_spec.math.nodes@[cur as int],
                            j as u32,
                        ));
                        assert(node_live_in_spec(ref_spec, cur as int));
                    }
                } else {
                    assert(!prev_live[j]);
                    if j < cur {
                        assert(!expr_uses_node(ref_spec.math.nodes@[cur as int], j as u32));
                    }
                }
            };
        }
    }
    live
}

fn build_read_expr(nodes: &mut Vec<Expr>, buf: u32, shape: &Vec<Extent>) -> (res: Result<
    ValueId,
    CutExtractError,
>)
    requires
        shape@.len() > 0,
        graph_ordered(old(nodes)@),
    ensures
        res is Ok ==> {
            &&& graph_ordered(final(nodes)@)
            &&& final(nodes)@.len() >= old(nodes)@.len()
            &&& before(res->Ok_0, final(nodes)@.len() as int)
            &&& forall|j: int| 0 <= j < old(nodes)@.len() ==> final(nodes)@[j] == old(nodes)@[j]
        },
{
    let rank = shape.len();
    let mut index_opt: Option<ValueId> = None;
    let mut axis: usize = 0;
    while axis < rank
        invariant
            axis <= rank,
            rank == shape@.len(),
            graph_ordered(nodes@),
            nodes@.len() >= old(nodes)@.len(),
            match index_opt {
                Some(v) => before(v, nodes@.len() as int),
                None => true,
            },
            forall|j: int| 0 <= j < old(nodes)@.len() ==> nodes@[j] == old(nodes)@[j],
        decreases rank - axis,
    {
        if !matches!(shape[axis], Extent::Const { val: 1 }) {
            if (nodes.len() as u64) + 5u64 >= u32::MAX as u64 || axis > u32::MAX as usize {
                return Err(CutExtractError::Capacity);
            }
            match index_opt {
                None => {
                    let c_id = ValueId { node: nodes.len() as u32, output: 0 };
                    nodes.push(Expr::Coord { axis: axis as u32 });
                    index_opt = Some(c_id);
                },
                Some(prev) => {
                    let len_id = ValueId { node: nodes.len() as u32, output: 0 };
                    nodes.push(Expr::Length { buf, axis: axis as u32 });
                    let mul_id = ValueId { node: nodes.len() as u32, output: 0 };
                    nodes.push(Expr::Binary { binary_op: BinaryOp::Mul, lhs: prev, rhs: len_id });
                    let c_id = ValueId { node: nodes.len() as u32, output: 0 };
                    nodes.push(Expr::Coord { axis: axis as u32 });
                    let add_id = ValueId { node: nodes.len() as u32, output: 0 };
                    nodes.push(Expr::Binary { binary_op: BinaryOp::Add, lhs: mul_id, rhs: c_id });
                    index_opt = Some(add_id);
                },
            }
        }
        axis += 1;
    }
    let index = match index_opt {
        Some(v) => v,
        None => {
            if nodes.len() as u64 >= u32::MAX as u64 {
                return Err(CutExtractError::Capacity);
            }
            let z_id = ValueId { node: nodes.len() as u32, output: 0 };
            nodes.push(Expr::IntLit { int_val: 0 });
            z_id
        },
    };
    if nodes.len() as u64 >= u32::MAX as u64 {
        return Err(CutExtractError::Capacity);
    }
    let read_id = ValueId { node: nodes.len() as u32, output: 0 };
    nodes.push(Expr::Read { buf, index });
    Ok(read_id)
}

fn remap_id(v: ValueId, map: &Vec<Option<ValueId>>) -> (res: Result<ValueId, CutExtractError>)
    ensures
        res is Ok ==> (v.node as int) < map@.len() && map@[v.node as int] == Some(res->Ok_0),
{
    let idx = v.node as usize;
    if v.output != 0 || idx >= map.len() {
        return Err(CutExtractError::MissingCutInputForExternalNode { node: v.node });
    }
    match map[idx] {
        Some(mapped) => Ok(mapped),
        None => Err(CutExtractError::MissingCutInputForExternalNode { node: v.node }),
    }
}

fn find_buf_in_list(list: &Vec<u32>, target: u32) -> (out: Option<u32>)
    ensures
        out is Some ==> (out->Some_0 as int) < list@.len() && list@[out->Some_0 as int] == target,
{
    let mut i = 0;
    while i < list.len()
        invariant
            i <= list.len(),
        decreases list.len() - i,
    {
        if list[i] == target {
            if i <= u32::MAX as usize {
                return Some(i as u32);
            } else {
                return None;
            }
        }
        i += 1;
    }
    None
}

/// Verified cut extractor: computes exact required live-outs against the untouched `ref_spec`
/// and builds a standalone well-formed `OpSpec` for `cut`.
pub fn extract_cut_spec(ref_spec: &OpSpec, cut: &CutRegion) -> (res: Result<
    ExtractedCut,
    CutExtractError,
>)
    ensures
        res is Ok ==> {
            let ex = res->Ok_0;
            &&& well_formed(ref_spec)
            &&& well_formed(
                &ex.spec,
            )
            // Exact live-out biconditional: every node required outside the cut IS exported,
            // and no internal-only node is exported.
            &&& forall|id: u32|
                cut_requires_live_out(ref_spec, cut.nodes@, id) == (exists|oi: int|
                    0 <= oi < ex.live_outs@.len() && (#[trigger] ex.live_outs@[oi]).node == id)
        },
{
    match check_spec_well_formed(ref_spec) {
        Ok(_) => {},
        Err(code) => return Err(CutExtractError::MalformedReference(code)),
    }
    let n = ref_spec.math.nodes.len();
    if n > u32::MAX as usize {
        return Err(CutExtractError::Capacity);
    }
    let live = compute_spec_liveness(ref_spec);

    // Build membership bitmap for `cut.nodes`.
    let mut in_cut: Vec<bool> = Vec::with_capacity(n);
    let mut k = 0;
    while k < n
        invariant
            k <= n,
            in_cut.len() == k,
            forall|j: int| 0 <= j < k ==> !in_cut@[j],
        decreases n - k,
    {
        in_cut.push(false);
        k += 1;
    }
    let mut ci = 0;
    while ci < cut.nodes.len()
        invariant
            n == ref_spec.math.nodes.len(),
            n <= u32::MAX,
            in_cut.len() == n,
            ci <= cut.nodes.len(),
            forall|m: int| 0 <= m < ci ==> (#[trigger] cut.nodes@[m] as int) < n,
            forall|j: int|
                0 <= j < n ==> in_cut@[j] == (exists|m: int|
                    0 <= m < ci && (#[trigger] cut.nodes@[m]) == j as u32),
        decreases cut.nodes.len() - ci,
    {
        let node = cut.nodes[ci];
        if (node as usize) >= n {
            return Err(CutExtractError::InvalidCutNode { node });
        }
        in_cut[node as usize] = true;
        ci += 1;
    }

    // Mark nodes directly used by live reference nodes outside `cut.nodes`.
    let mut used_outside: Vec<bool> = Vec::with_capacity(n);
    let mut u = 0;
    while u < n
        invariant
            u <= n,
            used_outside.len() == u,
            forall|j: int| 0 <= j < u ==> !used_outside@[j],
        decreases n - u,
    {
        used_outside.push(false);
        u += 1;
    }
    let mut idx = 0;
    while idx < n
        invariant
            well_formed(ref_spec),
            n == ref_spec.math.nodes.len(),
            n <= u32::MAX,
            live.len() == n,
            in_cut.len() == n,
            used_outside.len() == n,
            idx <= n,
            forall|j: int| 0 <= j < n ==> live@[j] == node_live_in_spec(ref_spec, j),
            forall|j: int| 0 <= j < n ==> in_cut@[j] == node_in_set(cut.nodes@, j as u32),
            forall|j: int|
                0 <= j < n ==> used_outside@[j] == (exists|k: int|
                    0 <= k < idx && j < k && !node_in_set(cut.nodes@, k as u32) && expr_uses_node(
                        #[trigger] ref_spec.math.nodes@[k],
                        j as u32,
                    ) && node_live_in_spec(ref_spec, k)),
        decreases n - idx,
    {
        if live[idx] && !in_cut[idx] {
            let op = ref_spec.math.nodes[idx];
            assert(operands_before(op, idx as int));
            let ghost prev_u = used_outside@;
            mark_operands(op, &mut used_outside, idx);
            assert forall|j: int| 0 <= j < n implies used_outside@[j] == (exists|k: int|
                0 <= k < idx + 1 && j < k && !node_in_set(cut.nodes@, k as u32) && expr_uses_node(
                    #[trigger] ref_spec.math.nodes@[k],
                    j as u32,
                ) && node_live_in_spec(ref_spec, k)) by {
                if used_outside@[j] {
                    if prev_u[j] {
                        let kw = choose|k: int|
                            0 <= k < idx && j < k && !node_in_set(cut.nodes@, k as u32)
                                && expr_uses_node(#[trigger] ref_spec.math.nodes@[k], j as u32)
                                && node_live_in_spec(ref_spec, k);
                        assert(0 <= kw < idx + 1);
                    } else {
                        assert(j < idx && !node_in_set(cut.nodes@, idx as u32) && expr_uses_node(
                            ref_spec.math.nodes@[idx as int],
                            j as u32,
                        ) && node_live_in_spec(ref_spec, idx as int));
                    }
                }
            };
        }
        idx += 1;
    }

    // Mark external reference output bodies (`node -> Some(ref_buf)`).
    let mut ref_out_buf: Vec<Option<u32>> = Vec::with_capacity(n);
    let mut r0 = 0;
    while r0 < n
        invariant
            r0 <= n,
            ref_out_buf.len() == r0,
            forall|j: int| 0 <= j < r0 ==> (#[trigger] ref_out_buf@[j]) is None,
        decreases n - r0,
    {
        ref_out_buf.push(None);
        r0 += 1;
    }
    let mut oi = 0;
    while oi < ref_spec.math.outputs.len()
        invariant
            well_formed(ref_spec),
            n == ref_spec.math.nodes.len(),
            n <= u32::MAX,
            ref_out_buf.len() == n,
            oi <= ref_spec.math.outputs.len(),
            forall|j: int|
                0 <= j < n ==> (ref_out_buf@[j] is Some) == (exists|o: int|
                    0 <= o < oi && (#[trigger] ref_spec.math.outputs@[o]).body.node == j as u32),
            forall|j: int|
                0 <= j < n ==> match #[trigger] ref_out_buf@[j] {
                    Some(rb) => (rb as int) < ref_spec.domain.buffers@.len(),
                    None => true,
                },
        decreases ref_spec.math.outputs.len() - oi,
    {
        let o = &ref_spec.math.outputs[oi];
        assert((o.body.node as int) < n) by {
            assert(output_def_well_formed(ref_spec, o.target, &o.body));
            assert(node_at(ref_spec.math.nodes@, o.body) is Some);
        };
        assert((o.target as int) < ref_spec.domain.buffers@.len()) by {
            assert(output_def_well_formed(ref_spec, o.target, &o.body));
        };
        ref_out_buf[o.body.node as usize] = Some(o.target);
        oi += 1;
    }

    // Collect exact deterministic `live_outs` in ascending node order.
    let mut live_outs: Vec<ValueId> = Vec::new();
    let mut external_out_bufs: Vec<Option<u32>> = Vec::new();
    let mut j = 0;
    while j < n
        invariant
            n == ref_spec.math.nodes.len(),
            n <= u32::MAX,
            in_cut.len() == n,
            used_outside.len() == n,
            ref_out_buf.len() == n,
            j <= n,
            live_outs.len() == external_out_bufs.len(),
            forall|i: int| 0 <= i < n ==> in_cut@[i] == node_in_set(cut.nodes@, i as u32),
            forall|i: int|
                0 <= i < n ==> used_outside@[i] == (exists|k: int|
                    i < k < n && !node_in_set(cut.nodes@, k as u32) && expr_uses_node(
                        #[trigger] ref_spec.math.nodes@[k],
                        i as u32,
                    ) && node_live_in_spec(ref_spec, k)),
            forall|i: int|
                0 <= i < n ==> (ref_out_buf@[i] is Some) == is_ref_output_node(ref_spec, i as u32),
            forall|i: int|
                0 <= i < n ==> match #[trigger] ref_out_buf@[i] {
                    Some(rb) => (rb as int) < ref_spec.domain.buffers@.len(),
                    None => true,
                },
            forall|oi: int|
                0 <= oi < live_outs@.len() ==> {
                    let v = #[trigger] live_outs@[oi];
                    v.output == 0 && (v.node as int) < j && cut_requires_live_out(
                        ref_spec,
                        cut.nodes@,
                        v.node,
                    ) && match external_out_bufs@[oi] {
                        Some(rb) => (rb as int) < ref_spec.domain.buffers@.len(),
                        None => true,
                    }
                },
            forall|id: u32|
                (id as int) < j && cut_requires_live_out(ref_spec, cut.nodes@, id) ==> exists|
                    oi: int,
                |
                    0 <= oi < live_outs@.len() && (#[trigger] live_outs@[oi]).node == id,
        decreases n - j,
    {
        let ghost prev_lo = live_outs@;
        if in_cut[j] && (ref_out_buf[j].is_some() || used_outside[j]) {
            live_outs.push(ValueId { node: j as u32, output: 0 });
            external_out_bufs.push(ref_out_buf[j]);
        }
        proof {
            assert forall|id: u32|
                (id as int) < j + 1 && cut_requires_live_out(
                    ref_spec,
                    cut.nodes@,
                    id,
                ) implies exists|oi: int|
                0 <= oi < live_outs@.len() && (#[trigger] live_outs@[oi]).node == id by {
                if (id as int) < j {
                    let oi = choose|oi: int|
                        0 <= oi < prev_lo.len() && (#[trigger] prev_lo[oi]).node == id;
                    assert(live_outs@[oi] == prev_lo[oi]);
                } else {
                    assert(id == j as u32);
                    assert(in_cut@[j as int]);
                    assert(ref_out_buf@[j as int] is Some || used_outside@[j as int]);
                    let last = live_outs@.len() - 1;
                    assert(live_outs@[last].node == id);
                }
            };
        }
        j += 1;
    }
    proof {
        assert forall|id: u32|
            cut_requires_live_out(ref_spec, cut.nodes@, id) == (exists|oi: int|
                0 <= oi < live_outs@.len() && (#[trigger] live_outs@[oi]).node == id) by {
            if cut_requires_live_out(ref_spec, cut.nodes@, id) {
                assert(node_in_set(cut.nodes@, id));
                let m = choose|m: int|
                    0 <= m < cut.nodes@.len() && (#[trigger] cut.nodes@[m]) == id;
                assert((id as int) < n);
            }
        };
    }
    let ghost lo_seq = live_outs@;
    assert(forall|id: u32|
        cut_requires_live_out(ref_spec, cut.nodes@, id) == (exists|oi: int|
            0 <= oi < lo_seq.len() && (#[trigger] lo_seq[oi]).node == id));
    if live_outs.is_empty() {
        return Err(CutExtractError::EmptyCutOutputs);
    }
    // Collect external reference buffers referenced by `Read` or `Length` inside `cut.nodes`.

    let mut external_in_bufs: Vec<u32> = Vec::new();
    let mut buffers: Vec<BufferDecl> = Vec::new();
    let mut access: Vec<Access> = Vec::new();
    let mut null_slot_protected: Vec<bool> = Vec::new();
    let mut output_tolerance: Vec<Option<TolerancePolicy>> = Vec::new();

    let mut scan = 0;
    while scan < n
        invariant
            well_formed(ref_spec),
            n == ref_spec.math.nodes.len(),
            in_cut.len() == n,
            scan <= n,
            buffers.len() == external_in_bufs.len(),
            access.len() == buffers.len(),
            null_slot_protected.len() == buffers.len(),
            output_tolerance.len() == buffers.len(),
        decreases n - scan,
    {
        if in_cut[scan] {
            let maybe_buf = match ref_spec.math.nodes[scan] {
                Expr::Read { buf, .. } | Expr::Length { buf, .. } => Some(buf),
                _ => None,
            };
            if let Some(rb) = maybe_buf {
                if (rb as usize) < ref_spec.domain.buffers.len() && find_buf_in_list(
                    &external_in_bufs,
                    rb,
                ).is_none() {
                    let decl = &ref_spec.domain.buffers[rb as usize];
                    external_in_bufs.push(rb);
                    buffers.push(
                        BufferDecl {
                            dtype: decl.dtype,
                            shape: clone_shape(&decl.shape),
                            value_range: decl.value_range,
                            elem_invariant: decl.elem_invariant,
                        },
                    );
                    access.push(Access::In);
                    null_slot_protected.push(false);
                    output_tolerance.push(None);
                }
            }
        }
        scan += 1;
    }

    // Map cut inputs to `In` buffers and initialize node remapping table.
    let mut node_map: Vec<Option<ValueId>> = Vec::with_capacity(n);
    let mut nm = 0;
    while nm < n
        invariant
            nm <= n,
            node_map.len() == nm,
            forall|k: int| 0 <= k < nm ==> (#[trigger] node_map@[k]) is None,
        decreases n - nm,
    {
        node_map.push(None);
        nm += 1;
    }
    let mut cut_nodes_out: Vec<Expr> = Vec::new();
    let mut live_ins: Vec<ValueId> = Vec::new();
    let mut inp_i = 0;
    while inp_i < cut.cut_inputs.len()
        invariant
            n == ref_spec.math.nodes.len(),
            n <= u32::MAX,
            in_cut.len() == n,
            node_map.len() == n,
            inp_i <= cut.cut_inputs.len(),
            graph_ordered(cut_nodes_out@),
            access.len() == buffers.len(),
            null_slot_protected.len() == buffers.len(),
            output_tolerance.len() == buffers.len(),
            external_in_bufs.len() <= buffers.len(),
            forall|k: int|
                0 <= k < n ==> match #[trigger] node_map@[k] {
                    Some(v) => before(v, cut_nodes_out@.len() as int),
                    None => true,
                },
        decreases cut.cut_inputs.len() - inp_i,
    {
        let ci_spec = &cut.cut_inputs[inp_i];
        let v = ci_spec.value;
        if v.output != 0 || (v.node as usize) >= n || ci_spec.shape.is_empty() {
            return Err(CutExtractError::InvalidCutInput { node: v.node });
        }
        if in_cut[v.node as usize] {
            return Err(CutExtractError::CutInputInsideRegion { node: v.node });
        }
        if node_map[v.node as usize].is_some() {
            return Err(CutExtractError::DuplicateCutInput { node: v.node });
        }
        if buffers.len() >= u32::MAX as usize {
            return Err(CutExtractError::Capacity);
        }
        let buf_id = buffers.len() as u32;
        buffers.push(
            BufferDecl {
                dtype: ci_spec.dtype,
                shape: clone_shape(&ci_spec.shape),
                value_range: ci_spec.value_range,
                elem_invariant: None,
            },
        );
        access.push(Access::In);
        null_slot_protected.push(false);
        output_tolerance.push(None);
        let read_id = build_read_expr(&mut cut_nodes_out, buf_id, &ci_spec.shape)?;
        node_map[v.node as usize] = Some(read_id);
        live_ins.push(v);
        inp_i += 1;
    }

    // Translate every node inside `cut.nodes` in topological order.
    let mut ti = 0;
    while ti < n
        invariant
            n == ref_spec.math.nodes.len(),
            n <= u32::MAX,
            in_cut.len() == n,
            node_map.len() == n,
            ti <= n,
            graph_ordered(cut_nodes_out@),
            forall|k: int|
                0 <= k < n ==> match #[trigger] node_map@[k] {
                    Some(v) => before(v, cut_nodes_out@.len() as int),
                    None => true,
                },
        decreases n - ti,
    {
        if in_cut[ti] {
            if cut_nodes_out.len() >= u32::MAX as usize {
                return Err(CutExtractError::Capacity);
            }
            let op = ref_spec.math.nodes[ti];
            let translated = match op {
                Expr::BoolLit { bool_val } => Expr::BoolLit { bool_val },
                Expr::IntLit { int_val } => Expr::IntLit { int_val },
                Expr::RealLit { real_val } => Expr::RealLit { real_val },
                Expr::Dim { id } => Expr::Dim { id },
                Expr::Scalar { id } => Expr::Scalar { id },
                Expr::Coord { axis } => Expr::Coord { axis },
                Expr::Local { depth } => Expr::Local { depth },
                Expr::Length { buf, axis } => {
                    let Some(mapped_buf) = find_buf_in_list(&external_in_bufs, buf) else {
                        return Err(
                            CutExtractError::MissingCutInputForExternalNode { node: ti as u32 },
                        );
                    };
                    Expr::Length { buf: mapped_buf, axis }
                },
                Expr::Read { buf, index } => {
                    let Some(mapped_buf) = find_buf_in_list(&external_in_bufs, buf) else {
                        return Err(
                            CutExtractError::MissingCutInputForExternalNode { node: ti as u32 },
                        );
                    };
                    let idx_v = remap_id(index, &node_map)?;
                    Expr::Read { buf: mapped_buf, index: idx_v }
                },
                Expr::At { value, extent, index } => Expr::At {
                    value: remap_id(value, &node_map)?,
                    extent,
                    index: remap_id(index, &node_map)?,
                },
                Expr::If { cond, then_expr, else_expr } => Expr::If {
                    cond: remap_id(cond, &node_map)?,
                    then_expr: remap_id(then_expr, &node_map)?,
                    else_expr: remap_id(else_expr, &node_map)?,
                },
                Expr::Unary { unary_op, arg } => Expr::Unary {
                    unary_op,
                    arg: remap_id(arg, &node_map)?,
                },
                Expr::Binary { binary_op, lhs, rhs } => Expr::Binary {
                    binary_op,
                    lhs: remap_id(lhs, &node_map)?,
                    rhs: remap_id(rhs, &node_map)?,
                },
                Expr::Cast { to, arg } => Expr::Cast { to, arg: remap_id(arg, &node_map)? },
                Expr::Quantize { to, arg } => Expr::Quantize { to, arg: remap_id(arg, &node_map)? },
                Expr::Decode { from, bits } => Expr::Decode {
                    from,
                    bits: remap_id(bits, &node_map)?,
                },
                Expr::Reduce { kind, lo, hi, body } => Expr::Reduce {
                    kind,
                    lo: remap_id(lo, &node_map)?,
                    hi: remap_id(hi, &node_map)?,
                    body: remap_id(body, &node_map)?,
                },
                Expr::Fold { init, lo, hi, step } => Expr::Fold {
                    init: remap_id(init, &node_map)?,
                    lo: remap_id(lo, &node_map)?,
                    hi: remap_id(hi, &node_map)?,
                    step: remap_id(step, &node_map)?,
                },
                Expr::Let { value, body } => Expr::Let {
                    value: remap_id(value, &node_map)?,
                    body: remap_id(body, &node_map)?,
                },
            };
            let new_id = ValueId { node: cut_nodes_out.len() as u32, output: 0 };
            cut_nodes_out.push(translated);
            node_map[ti] = Some(new_id);
        }
        ti += 1;
    }

    // Create an `Out` buffer and `OutputDef` for every live-out node.
    let mut outputs: Vec<OutputDef> = Vec::with_capacity(live_outs.len());
    let mut lo_i = 0;
    while lo_i < live_outs.len()
        invariant
            well_formed(ref_spec),
            n == ref_spec.math.nodes.len(),
            node_map.len() == n,
            live_outs.len() == external_out_bufs.len(),
            lo_i <= live_outs.len(),
            forall|k: int|
                0 <= k < live_outs@.len() ==> (live_outs@[k].node as int) < n
                    && match external_out_bufs@[k] {
                    Some(rb) => (rb as int) < ref_spec.domain.buffers@.len(),
                    None => true,
                },
            access.len() == buffers.len(),
            null_slot_protected.len() == buffers.len(),
            output_tolerance.len() == buffers.len(),
            external_in_bufs.len() <= buffers.len(),
        decreases live_outs.len() - lo_i,
    {
        let lo_val = live_outs[lo_i];
        let body = remap_id(lo_val, &node_map)?;
        if let Some(rb) = external_out_bufs[lo_i] {
            let is_inout = matches!(ref_spec.effects.access[rb as usize], Access::InOut);
            let prot = is_inout && ref_spec.effects.null_slot_protected[rb as usize];
            let target = if is_inout {
                if let Some(local_id) = find_buf_in_list(&external_in_bufs, rb) {
                    access[local_id as usize] = Access::InOut;
                    null_slot_protected[local_id as usize] = prot;
                    local_id
                } else {
                    if buffers.len() >= u32::MAX as usize {
                        return Err(CutExtractError::Capacity);
                    }
                    let t = buffers.len() as u32;
                    let decl = &ref_spec.domain.buffers[rb as usize];
                    buffers.push(
                        BufferDecl {
                            dtype: decl.dtype,
                            shape: clone_shape(&decl.shape),
                            value_range: None,
                            elem_invariant: None,
                        },
                    );
                    access.push(Access::InOut);
                    null_slot_protected.push(prot);
                    output_tolerance.push(None);
                    t
                }
            } else {
                if buffers.len() >= u32::MAX as usize {
                    return Err(CutExtractError::Capacity);
                }
                let t = buffers.len() as u32;
                let decl = &ref_spec.domain.buffers[rb as usize];
                buffers.push(
                    BufferDecl {
                        dtype: decl.dtype,
                        shape: clone_shape(&decl.shape),
                        value_range: None,
                        elem_invariant: None,
                    },
                );
                access.push(Access::Out);
                null_slot_protected.push(false);
                output_tolerance.push(None);
                t
            };
            outputs.push(OutputDef { target, body });
        } else {
            if buffers.len() >= u32::MAX as usize {
                return Err(CutExtractError::Capacity);
            }
            let target = buffers.len() as u32;
            let mut found: Option<usize> = None;
            let mut ov = 0;
            while ov < cut.intermediate_outputs.len()
                invariant
                    ov <= cut.intermediate_outputs.len(),
                    found is Some ==> (found->Some_0 as int) < cut.intermediate_outputs@.len(),
                decreases cut.intermediate_outputs.len() - ov,
            {
                if cut.intermediate_outputs[ov].value == lo_val {
                    found = Some(ov);
                    break;
                }
                ov += 1;
            }
            let Some(ov_idx) = found else {
                return Err(CutExtractError::MissingLiveOutSpec { node: lo_val.node });
            };
            let ov_decl = &cut.intermediate_outputs[ov_idx];
            buffers.push(
                BufferDecl {
                    dtype: ov_decl.dtype,
                    shape: clone_shape(&ov_decl.shape),
                    value_range: None,
                    elem_invariant: None,
                },
            );
            access.push(Access::Out);
            null_slot_protected.push(false);
            output_tolerance.push(ov_decl.tolerance);
            outputs.push(OutputDef { target, body });
        }
        lo_i += 1;
    }

    let mut dims_copy: Vec<DimBound> = Vec::with_capacity(ref_spec.domain.dims.len());
    let mut di = 0;
    while di < ref_spec.domain.dims.len()
        invariant
            di <= ref_spec.domain.dims.len(),
        decreases ref_spec.domain.dims.len() - di,
    {
        dims_copy.push(ref_spec.domain.dims[di]);
        di += 1;
    }
    let mut scalars_copy: Vec<ScalarDecl> = Vec::with_capacity(ref_spec.domain.scalars.len());
    let mut si = 0;
    while si < ref_spec.domain.scalars.len()
        invariant
            si <= ref_spec.domain.scalars.len(),
        decreases ref_spec.domain.scalars.len() - si,
    {
        scalars_copy.push(ref_spec.domain.scalars[si]);
        si += 1;
    }

    let spec = OpSpec {
        domain: Domain { dims: dims_copy, scalars: scalars_copy, buffers, constraints: vec![] },
        math: Math { nodes: cut_nodes_out, outputs },
        numerics: Numerics {
            mode: cut.mode,
            min_acc_dtype: cut.min_acc_dtype,
            require_finite: ref_spec.numerics.require_finite,
            default_tolerance: Some(cut.default_tolerance),
            output_tolerance,
        },
        effects: Effects { access, null_slot_protected },
    };
    match check_spec_well_formed(&spec) {
        Ok(_) => {},
        Err(_) => return Err(CutExtractError::InvalidCutPolicy),
    }
    assert(well_formed(ref_spec));
    assert(well_formed(&spec));
    let ex = ExtractedCut { spec, live_ins, live_outs, external_in_bufs, external_out_bufs };
    assert forall|id: u32|
        cut_requires_live_out(ref_spec, cut.nodes@, id) == (exists|oi: int|
            0 <= oi < ex.live_outs@.len() && (#[trigger] ex.live_outs@[oi]).node == id) by {
        assert(ex.live_outs@ == lo_seq);
        if exists|oi: int| 0 <= oi < lo_seq.len() && (#[trigger] lo_seq[oi]).node == id {
            let oi = choose|oi: int| 0 <= oi < lo_seq.len() && (#[trigger] lo_seq[oi]).node == id;
            assert(ex.live_outs@[oi].node == id);
        }
        if exists|oi: int|
            0 <= oi < ex.live_outs@.len() && (#[trigger] ex.live_outs@[oi]).node == id {
            let oi = choose|oi: int|
                0 <= oi < ex.live_outs@.len() && (#[trigger] ex.live_outs@[oi]).node == id;
            assert(lo_seq[oi].node == id);
        }
    };
    Ok(ex)
}

} // verus!
