//! Unique producers in both the ideal evaluator and concrete graph memory.
use super::wiring::*;

verus! {

pub proof fn field(s: &OpSpec, k: Stage, b: int)
    requires
        k.declares(s),
        0 <= b < k.count(),
    ensures
        declared(s, k, b),
        out_or_inout_at(s, b) == (b >= k.inputs()),
        readable_buffer(s, b) == (b < k.inputs()),
{
    assert(s.domain.buffers@[b].shape@ == k.layout(b).axes());
}

pub proof fn first(c: Chain, sid: u32)
    requires
        c.wired(),
        sid < 9,
    ensures
        call_writable_buf_for_slot(&c.g.calls@[0], sid) == if sid >= 6 {
            Some((sid - 1) as u32)
        } else {
            None
        },
        call_writes_slot(&c.g.calls@[0], sid) == if sid >= 6 {
            Some(sid - 6)
        } else {
            None
        },
{
    hide(well_formed);
    hide(graph_well_formed);
    hide(spec_valid);
    let call = c.g.calls@[0];
    let v = call.binding.buffers@;
    let s = c.first();
    assert forall|i: int| 0 <= i < 8 implies out_or_inout_at(&s, i) == (i >= 5) && (#[trigger] v[i])
        == if i < 5 {
        i
    } else {
        i + 1
    } by {
        field(&s, Stage::Parts, i);
        assert(i == 0 || i == 1 || i == 2 || i == 3 || i == 4 || i == 5 || i == 6 || i == 7);
    }
    assert forall|j: int| 0 <= j < 3 implies (#[trigger] s.math.outputs@[j]).target == j + 5 && v[j
        + 5] == j + 6 by {
        field(&s, Stage::Parts, j + 5);
    }
    if sid >= 6 {
        assert(v[sid - 1] == sid && out_or_inout_at(&s, sid - 1));
        assert(s.math.outputs@[sid - 6].target == sid - 1);
    }
}

pub proof fn second(c: Chain, sid: u32)
    requires
        c.wired(),
        sid < 9,
    ensures
        call_writable_buf_for_slot(&c.g.calls@[1], sid) == if sid == 5 {
            Some(3u32)
        } else {
            None
        },
        call_writes_slot(&c.g.calls@[1], sid) == if sid == 5 {
            Some(0int)
        } else {
            None
        },
{
    hide(well_formed);
    hide(graph_well_formed);
    hide(spec_valid);
    let call = c.g.calls@[1];
    let v = call.binding.buffers@;
    let s = c.second();
    assert forall|i: int| 0 <= i < 4 implies out_or_inout_at(&s, i) == (i == 3) && (#[trigger] v[i])
        == if i == 3 {
        5
    } else {
        i + 6
    } by {
        field(&s, Stage::Merge, i);
        assert(i == 0 || i == 1 || i == 2 || i == 3);
    }
    field(&s, Stage::Merge, 3);
    assert(s.math.outputs@[0].target == 3);
    assert(v[3] == 5 && out_or_inout_at(&s, 3));
}

#[verifier::rlimit(24)]
pub proof fn external(c: Chain)
    requires
        c.wired(),
    ensures
        graph_external_write_multiplicity(&c.g),
        slot_for_ref_buf(&c.g, 5) == Some(5u32),
        ref_output_for_buf(&c.r, 5) == Some(c.r.math.outputs@[0]),
{
    hide(well_formed);
    hide(graph_well_formed);
    hide(spec_valid);
    reveal(graph_external_write_multiplicity);
    let g = c.g;
    first(c, 5);
    second(c, 5);
    field(&c.r, Stage::Reference, 5);
    assert(slot_ref_buf(g.slots@[5].kind) == Some(5u32));
    assert(c.r.math.outputs@[0].target == 5);
    assert forall|i: int| 0 <= i < g.slots@.len() implies {
        let s = #[trigger] g.slots@[i];
        (s.kind is ExternalOut || s.kind is State) ==> i == 5
    } by {
        assert(slot_ok(g.slots@[i], i));
    }
    assert(exists|ci: int|
        0 <= ci < g.calls@.len() && #[trigger] call_writable_buf_for_slot(&g.calls@[ci], 5) is Some
            && forall|cj: int|
            0 <= cj < g.calls@.len() && cj != ci ==> #[trigger] call_writable_buf_for_slot(
                &g.calls@[cj],
                5,
            ) is None);
}

} // verus!
