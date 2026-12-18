use super::*;
use verimath_model::opspec::{Access, Extent};

verus! {

spec fn store(step: nat, d: Storage) -> MemoryEvent {
    MemoryEvent {
        step_index: step,
        pc: 0,
        is_write: true,
        addr: 4,
        width: width(d),
        bytes: bytes(d, 0),
    }
}

/// One required F32 word. A halfword at its start has the right address
/// but no owner; two full stores have owners but duplicate the write.
proof fn one_output(s: &OpSpec, inp: &InputState, base: ThreadContext)
    requires
        s.domain.buffers@.len() == 1,
        s.domain.buffers@[0].dtype == Storage::F32,
        s.domain.buffers@[0].shape@ == seq![Extent::Const { val: 1 }],
        s.effects.access@ == seq![Access::Out],
        s.effects.null_slot_protected@ == seq![false],
{
    let ctx = ThreadContext { params_u64: map![0u32 => 4u64], ..base };
    let zero = seq![0int];
    assert(all(s)) by {
        assert forall|i: int| 0 <= i < s.domain.buffers@.len() implies #[trigger] buffer_dtype_at(
            s,
            i,
        ) == Storage::F32 by {
            assert(i == 0);
        }
    }
    assert(buffer_shape(s, inp, 0) =~= seq![1int]);
    assert(f32_cell(s, inp, 0, zero));
    assert(!protected_location(s, 0, zero));
    let half = seq![store(0, Storage::Bf16)];
    lemma_permissions(s, inp, ctx, half);
    assert forall|b: u32, p: Shape| #[trigger]
        f32_cell(s, inp, b, p) && !protected_location(s, b as int, p) implies exists|i: int|
        0 <= i < half.len() && #[trigger] half[i].is_write && half[i].addr == f32_address(
            ctx,
            b,
            p,
        ) by {
        assert(b == 0);
        assert(0 <= p[0] < buffer_shape(s, inp, 0)[0]);
        assert(half[0].is_write && half[0].addr == f32_address(ctx, b, p));
    }
    assert(f32_store_coverage(s, inp, ctx, half));
    assert(!f32_accesses_allowed(s, inp, ctx, half)) by {
        assert(half[0].width == 2);
    }
    assert(!accesses_allowed(s, inp, ctx, half));
    assert(!store_coverage(s, inp, ctx, half)) by {
        assert forall|i: int| 0 <= i < half.len() implies !event_at(
            s,
            inp,
            ctx,
            #[trigger] half[i],
            0,
            zero,
        ) by {
            assert(i == 0);
        }
    }
    let twice = seq![store(0, Storage::F32), store(1, Storage::F32)];
    lemma_permissions(s, inp, ctx, twice);
    assert(twice[0].bytes == twice[1].bytes);
    assert forall|i: int| 0 <= i < twice.len() implies permitted_at(
        s,
        inp,
        ctx,
        #[trigger] twice[i],
        0,
        zero,
    ) by {
        assert(i == 0 || i == 1);
    }
    assert(accesses_allowed(s, inp, ctx, twice));
    assert(f32_accesses_allowed(s, inp, ctx, twice));
    assert(!store_coverage(s, inp, ctx, twice)) by {
        assert(twice[0].is_write && twice[1].is_write);
    }
    assert(!f32_store_coverage(s, inp, ctx, twice));
    lemma_write_index(s, inp, ctx, twice, 0, zero);
    assert(write_indices(s, inp, ctx, twice, 0, zero) =~= set![0int, 1int]);
    assert(f32_write_indices(s, inp, ctx, twice, 0, zero) == set![0int, 1int]);
}

/// The same halfword is a legitimate store to the second, BF16 buffer.
proof fn mixed(s: &OpSpec, inp: &InputState, base: ThreadContext)
    requires
        s.domain.buffers@.len() == 2,
        s.domain.buffers@[0].dtype == Storage::F32,
        s.domain.buffers@[1].dtype == Storage::Bf16,
        s.domain.buffers@[1].shape@ == seq![Extent::Const { val: 1 }],
        s.effects.access@ == seq![Access::In, Access::Out],
        s.effects.null_slot_protected@ == seq![false, false],
{
    let ctx = ThreadContext { params_u64: map![0u32 => 0u64, 1u32 => 4u64], ..base };
    let half = seq![store(0, Storage::Bf16)];
    assert(buffer_dtype_at(s, 1) == Storage::Bf16);
    assert(!all(s));
    assert(buffer_shape(s, inp, 1) =~= seq![1int]);
    assert(permitted_at(s, inp, ctx, half[0], 1, seq![0int]));
    assert(accesses_allowed(s, inp, ctx, half));
    assert(!f32_accesses_allowed(s, inp, ctx, half)) by {
        assert(half[0].width == 2);
    }
}

} // verus!
