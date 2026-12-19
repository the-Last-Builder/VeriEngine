//! One F32 transfer for all coordinates. Address provenance is separate:
//! the caller resolves the operand to `buffer[t]` for each thread `t`.
use crate::scalar::image::coordinate::*;
use verikernel_model::ir::KernelInst;
use verimath_check::graph::domain::*;
use verimath_check::numerics::affine::Cell;
use verimath_model::opspec::{expr, semantics, Access, Extent, OpSpec, Storage};
use vstd::prelude::*;

verus! {

pub open spec fn transfer(
    s: &OpSpec,
    n: u64,
    before: Seq<Option<u32>>,
    w: Seq<Store>,
    after: Seq<Option<u32>>,
    u: Seq<Store>,
    inst: KernelInst,
    buffer: u32,
) -> bool
    recommends
        static_vectors(s),
{
    let b = buffer as int;
    &&& b < s.domain.buffers@.len()
    &&& expr::buffer_dtype_at(s, b) == Storage::F32
    &&& n <= vector_len(s, b)
    &&& forall|j: int| 0 <= j < w.len() ==> (#[trigger] w[j]).target != buffer
    &&& match inst {
        KernelInst::LdGlobalF32 { dst_f, .. } => {
            let i = dst_f.id as int;
            &&& expr::access_at(s, b) == Some(Access::In)
            &&& i < before.len()
            &&& after == before.update(i, Some(buffer))
            &&& u == w
        },
        KernelInst::StGlobalF32 { val_f, .. } => {
            let i = val_f.id as int;
            &&& expr::access_at(s, b) == Some(Access::Out)
            &&& !semantics::null_slot_protected_at(s, b)
            &&& i < before.len() && before[i] is Some
            &&& expr::access_at(s, before[i]->Some_0 as int) == Some(Access::In)
            &&& after == before
            &&& u == w.push(Store { target: buffer, source: before[i]->Some_0 })
        },
        _ => false,
    }
}

fn permitted(s: &OpSpec, n: u64, buffer: u32, write: bool) -> (ok: bool)
    ensures
        ok && static_vectors(s) ==> {
            let b = buffer as int;
            &&& b < s.domain.buffers@.len()
            &&& expr::buffer_dtype_at(s, b) == Storage::F32
            &&& n <= vector_len(s, b)
            &&& if write {
                expr::access_at(s, b) == Some(Access::Out) && !semantics::null_slot_protected_at(
                    s,
                    b,
                )
            } else {
                expr::access_at(s, b) == Some(Access::In)
            }
        },
{
    let b = buffer as usize;
    if b >= s.domain.buffers.len() || b >= s.effects.access.len() {
        return false;
    }
    let decl = &s.domain.buffers[b];
    if !matches!(decl.dtype, Storage::F32) || decl.shape.len() != 1
        || !matches!(&decl.shape[0], Extent::Const { val } if n <= *val) {
        return false;
    }
    if write {
        // The family includes coordinate zero.
        matches!(s.effects.access[b], Access::Out) && b < s.effects.null_slot_protected.len()
            && !s.effects.null_slot_protected[b]
    } else {
        matches!(s.effects.access[b], Access::In)
    }
}

fn untouched(stores: &Vec<Store>, buffer: u32) -> (ok: bool)
    ensures
        ok ==> forall|j: int| 0 <= j < stores@.len() ==> (#[trigger] stores@[j]).target != buffer,
{
    let mut i = 0;
    while i < stores.len()
        invariant
            i <= stores.len(),
            forall|j: int| 0 <= j < i ==> (#[trigger] stores@[j]).target != buffer,
        decreases stores.len() - i,
    {
        if stores[i].target == buffer {
            return false;
        }
        i += 1;
    }
    true
}

/// A register names the original input, not a slot to look up again after reuse.
pub fn step(
    s: &OpSpec,
    n: u64,
    regs: &mut Vec<Option<u32>>,
    stores: &mut Vec<Store>,
    inst: &KernelInst,
    buffer: u32,
) -> (ok: bool)
    ensures
        ok && static_vectors(s) && 1 <= n <= 4294967296 ==> transfer(
            s,
            n,
            old(regs)@,
            old(stores)@,
            final(regs)@,
            final(stores)@,
            *inst,
            buffer,
        ),
        !ok ==> final(regs)@ == old(regs)@ && final(stores)@ == old(stores)@,
{
    let (i, write) = match inst {
        KernelInst::LdGlobalF32 { dst_f, .. } => (dst_f.id as usize, false),
        KernelInst::StGlobalF32 { val_f, .. } => (val_f.id as usize, true),
        _ => return false,
    };
    if n == 0 || n > 4294967296u64 || i >= regs.len() || !permitted(s, n, buffer, write)
        || !untouched(stores, buffer) {
        return false;
    }
    if write {
        let Some(source) = regs[i] else { return false };
        if !permitted(s, n, source, false) {
            return false;
        }
        stores.push(Store { target: buffer, source });
    } else {
        regs.set(i, Some(buffer));
    }
    true
}

/// Project a compact update to the ordinary scalar register and image change.
pub proof fn lemma_change(
    s: &OpSpec,
    n: u64,
    before: Seq<Option<u32>>,
    w: Seq<Store>,
    after: Seq<Option<u32>>,
    u: Seq<Store>,
    inst: KernelInst,
    buffer: u32,
    t: u32,
)
    requires
        static_vectors(s),
        t < n <= 4294967296,
        transfer(s, n, before, w, after, u, inst, buffer),
    ensures
        inst is LdGlobalF32 || inst is StGlobalF32,
        super::change(
            s,
            bank(before, t),
            writes(w, t),
            values(w, t),
            bank(after, t),
            writes(u, t),
            values(u, t),
            inst,
            Cell { buffer, index: t },
        ),
{
    hide(crate::scalar::image::value);
    hide(sample);
    let c = Cell { buffer, index: t };
    let cells = writes(w, t);
    assert forall|j: int| 0 <= j < cells.len() implies #[trigger] cells[j] != c by {
        assert(w[j].target != buffer);
    }
    assert(!cells.contains(c));
    match inst {
        KernelInst::LdGlobalF32 { dst_f, .. } => {
            let i = dst_f.id as int;
            lemma_value(s, cells, values(w, t), c);
            assert(bank(after, t)[i] == Some(sample(c)));
            assert(bank(after, t) =~= bank(before, t).update(i, Some(sample(c))));
        },
        KernelInst::StGlobalF32 { val_f, .. } => {
            let i = val_f.id as int;
            let x = sample(Cell { buffer: before[i]->Some_0, index: t });
            assert(bank(before, t)[i] == Some(x));
            assert(writes(u, t) =~= cells.push(c));
            assert(values(u, t) =~= values(w, t).push(x));
        },
        _ => {},
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use verikernel_model::ir::{Reg16, Reg64, RegF32};
    use verimath_model::opspec::{BufferDecl, Domain, Effects, Math, Mode, Numerics};

    const N: u64 = 1 << 32;
    const ADDR: Reg64 = Reg64 { id: 7 };

    fn contract() -> OpSpec {
        let access = vec![
            Access::In,
            Access::In,
            Access::Out,
            Access::Out,
            Access::InOut,
        ];
        OpSpec {
            domain: Domain {
                dims: vec![],
                scalars: vec![],
                constraints: vec![],
                buffers: (0..access.len())
                    .map(|_| BufferDecl {
                        dtype: Storage::F32,
                        shape: vec![Extent::Const { val: N }],
                        value_range: None,
                        elem_invariant: None,
                    })
                    .collect(),
            },
            effects: Effects {
                null_slot_protected: vec![false; access.len()],
                access,
            },
            math: Math {
                nodes: vec![],
                outputs: vec![],
            },
            numerics: Numerics {
                mode: Mode::ExactBitwise,
                min_acc_dtype: Storage::F32,
                require_finite: true,
                default_tolerance: None,
                output_tolerance: vec![],
            },
        }
    }

    fn load(id: u32) -> KernelInst {
        KernelInst::LdGlobalF32 {
            dst_f: RegF32 { id },
            addr_rd: ADDR,
        }
    }

    fn store(id: u32) -> KernelInst {
        KernelInst::StGlobalF32 {
            addr_rd: ADDR,
            val_f: RegF32 { id },
        }
    }

    #[test]
    fn stores_capture_sources_at_issue_time_across_register_reuse() {
        let s = contract();
        let mut regs = vec![None; 4];
        let mut stores = vec![];
        for (inst, buffer) in [
            (load(3), 1),
            (load(0), 1),
            (store(3), 3),
            (load(3), 0),
            (store(3), 2),
        ] {
            assert!(step(&s, N, &mut regs, &mut stores, &inst, buffer));
        }
        assert_eq!(regs, [Some(1), None, None, Some(0)]);
        assert!(!step(&s, N, &mut regs, &mut stores, &store(0), 2));
        assert_eq!(
            stores,
            [
                Store {
                    target: 3,
                    source: 1
                },
                Store {
                    target: 2,
                    source: 0
                }
            ]
        );
    }

    #[test]
    fn rejects_missing_uninitialized_and_aliased_operands() {
        let s = contract();
        let mut regs = vec![None, Some(2), Some(0)];
        let mut stores = vec![];
        for (inst, buffer) in [
            (load(3), 0),
            (store(3), 2),
            (store(0), 2),
            (store(1), 2),
            (load(0), 2),
            (store(2), 0),
            (load(0), 4),
            (store(2), 4),
            (load(0), u32::MAX),
        ] {
            assert!(!step(&s, N, &mut regs, &mut stores, &inst, buffer));
        }
        assert!(stores.is_empty());
        // Even an In declaration cannot justify treating a written word as original.
        stores.push(Store {
            target: 1,
            source: 0,
        });
        assert!(!step(&s, N, &mut regs, &mut stores, &load(2), 1));
        assert_eq!(regs, [None, Some(2), Some(0)]);
    }

    #[test]
    fn rejects_protected_short_and_non_f32_accesses_before_mutation() {
        let mut s = contract();
        let mut regs = vec![Some(0)];
        let mut stores = vec![];
        s.effects.null_slot_protected[2] = true;
        s.domain.buffers[3].shape[0] = Extent::Const { val: N - 1 };
        s.domain.buffers[1].dtype = Storage::Bf16;
        let widen = KernelInst::LdGlobalBf16ToF32 {
            dst_f: RegF32 { id: 0 },
            tmp_h: Reg16 { id: 0 },
            addr_rd: ADDR,
        };
        for (inst, buffer) in [(store(0), 2), (store(0), 3), (load(0), 1), (widen, 0)] {
            assert!(!step(&s, N, &mut regs, &mut stores, &inst, buffer));
        }
        assert!(stores.is_empty());
        assert!(step(&s, N - 1, &mut regs, &mut stores, &store(0), 3));
        assert_eq!(
            stores,
            [Store {
                target: 3,
                source: 0
            }]
        );
    }
}
