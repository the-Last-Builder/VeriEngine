//! Bind both physical calls to the exact operator frames of the split graph.
//! The general graph error propagator does not handle U32 gathers or exp.
//! This route proves the same graph predicates with attention-specific bounds.
use super::{certificate, certify, realization, wiring};
use crate::graph_bind::*;
use crate::scalar::verdict::*;
use verikernel_format::{launch::*, lower_ptx, operator::*, program::*};
use verikernel_model::ir::KernelProgram;
use verikernel_model::launch::{CoreLaunch, TargetArch};
use verikernel_model::satisfaction::*;
use verikernel_model::theorems::*;
use verimath_check::verigraph::GraphCertificate;
use verimath_model::graph::GraphSpec;
use verimath_model::opspec::OpSpec;
use vstd::prelude::*;

verus! {

fn equal(a: &[u8], b: &[u8]) -> (ok: bool)
    ensures
        ok == (a@ == b@),
{
    if a.len() != b.len() {
        return false;
    }
    let mut i = 0;
    while i < a.len()
        invariant
            i <= a@.len() == b@.len(),
            forall|j: int| 0 <= j < i ==> a@[j] == b@[j],
        decreases a@.len() - i,
    {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    proof {
        assert(a@ =~= b@);
    }
    true
}

pub(super) open spec fn cut(s: OpSpec, frame: Seq<u8>, k: CheckedKernel) -> bool {
    &&& canonical_spec(s, frame)
    &&& forall|v: OpSpec| #[trigger] canonical_spec(v, frame) ==> same_spec(v, s)
    &&& forall|r: Seq<u8>, p: Seq<u8>, l: Seq<u8>| #[trigger]
        k.bound_to(r, p, l) ==> {
            &&& r == frame
            &&& exists|ptx: Seq<u8>| #[trigger] call_kernel_certified(s, r, p, l, ptx)
        }
}

pub(super) proof fn link(s: OpSpec, r: Seq<u8>, p: Seq<u8>, l: Seq<u8>, ptx: Seq<u8>)
    requires
        canonical_spec(s, r),
        forall|v: OpSpec| #[trigger] canonical_spec(v, r) ==> same_spec(v, s),
        crate::scalar::verdict::certified(r, p, l, ptx),
    ensures
        call_kernel_certified(s, r, p, l, ptx),
{
    reveal(call_kernel_certified);
    let (v, q, a) = choose|v: OpSpec, q: KernelProgram, a: CoreLaunch|
        #![trigger canonical_spec(v,r),canonical_program(q,p),canonical_launch(a,l)]
        canonical_spec(v, r) && canonical_program(q, p) && canonical_launch(a, l)
            && kernel_satisfies_spec(&v, &q, &a) && spec_ptx_refines_program(a, q, ptx);
    assert(same_spec(v, s));
}

pub(super) open spec fn bad_cut(
    s: OpSpec,
    k: CheckedKernel,
    index: usize,
    err: GraphBindError,
) -> bool {
    match err {
        GraphBindError::CutSpecCodec { call, .. } => call == index && !spec_capacity(s),
        GraphBindError::CutSpecMismatch { call } => call == index && forall|
            r: Seq<u8>,
            p: Seq<u8>,
            l: Seq<u8>,
        | #[trigger]
            k.bound_to(r, p, l) ==> !canonical_spec(s, r),
        _ => false,
    }
}

fn bind<'a>(s: &OpSpec, k: &CheckedKernel<'a>, call: usize) -> (res: Result<
    &'a [u8],
    GraphBindError,
>)
    ensures
        res is Ok ==> cut(*s, res->Ok_0@, *k),
        res is Err ==> bad_cut(*s, *k, call, res->Err_0),
{
    let f = k.frames();
    let bytes = match freeze_spec(s) {
        Ok(bytes) => bytes,
        Err(error) => return Err(GraphBindError::CutSpecCodec { call, error }),
    };
    if !equal(f.0, &bytes) {
        return Err(GraphBindError::CutSpecMismatch { call });
    }
    if let Err(error) = read_spec(f.0) {
        return Err(GraphBindError::CutSpecCodec { call, error });
    }
    let bytes = k.emit();
    proof {
        assert forall|r: Seq<u8>, p: Seq<u8>, l: Seq<u8>| #[trigger] k.bound_to(r, p, l) implies {
            &&& r == f.0@
            &&& exists|ptx: Seq<u8>| #[trigger] call_kernel_certified(*s, r, p, l, ptx)
        } by {
            assert(r == f.0@);
            link(*s, r, p, l, bytes@);
        }
    }
    Ok(f.0)
}

fn executable_target(s: &OpSpec, k: &CheckedKernel) -> (res: Option<TargetArch>)
    ensures
        res is Some ==> realization::executable(*s),
{
    let f = k.frames();
    // Instantiate the execution witness on the actual cut object. A byte
    // round trip alone only establishes allocation-insensitive equality.
    let Ok(p) = read_program(f.1) else {
        return None;
    };
    let Ok(l) = read_launch(f.2) else {
        return None;
    };
    let Ok(ast) = lower_ptx(&l, &p) else {
        return None;
    };
    if !certify::verify(s, &p, &l, &ast) {
        return None;
    }
    Some(l.target_arch)
}

pub(super) struct Binding<'a> {
    pub(super) reference: &'a [u8],
    pub(super) specs: [&'a [u8]; 2],
    pub(super) certificate: GraphCertificate,
}

impl Binding<'_> {
    pub(super) open spec fn bound_to(
        &self,
        r: Seq<u8>,
        g: &GraphSpec,
        ks: Seq<CheckedKernel>,
    ) -> bool {
        &&& self.reference@ == r
        &&& g.calls@.len() == 2 && ks.len() == 2
        &&& graph_ref_satisfied(r, g) && graph_ref_realizable(r, g)
        &&& exists|spec: OpSpec| #[trigger]
            canonical_spec(spec, r) && certificate::describes(
                self.certificate,
                wiring::Chain { r: spec, g: *g },
            )
        &&& forall|i: int| 0 <= i < 2 ==> cut(g.calls@[i].spec, self.specs@[i]@, #[trigger] ks[i])
    }
}

/// Unrecognized graphs remain available to the general binder. Once
/// the graph matches, distinguish binding errors from unsupported code.
pub(super) fn try_bind<'a>(reference: &'a [u8], g: &GraphSpec, ks: &[CheckedKernel<'a>]) -> (out:
    Result<Option<Binding<'a>>, GraphBindError>)
    ensures
        out is Ok && out->Ok_0 is Some ==> out->Ok_0->Some_0.bound_to(reference@, g, ks@),
        out is Err ==> match out->Err_0 {
            GraphBindError::KernelCountMismatch { expected, actual } => expected == g.calls@.len()
                && actual == ks@.len() && actual != expected,
            e => g.calls@.len() == 2 && ks@.len() == 2 && (bad_cut(g.calls@[0].spec, ks@[0], 0, e)
                || bad_cut(g.calls@[1].spec, ks@[1], 1, e)),
        },
{
    if g.calls.len() != 2 || g.slots.len() != 9 {
        return Ok(None);
    }
    let Ok(r) = read_spec(reference) else {
        return Ok(None);
    };
    if !wiring::check(&r, g) {
        return Ok(None);
    }
    if ks.len() != 2 {
        return Err(GraphBindError::KernelCountMismatch { expected: 2, actual: ks.len() });
    }
    let a = bind(&g.calls[0].spec, &ks[0], 0)?;
    let b = bind(&g.calls[1].spec, &ks[1], 1)?;
    let Some(first) = executable_target(&g.calls[0].spec, &ks[0]) else {
        return Ok(None);
    };
    let Some(second) = executable_target(&g.calls[1].spec, &ks[1]) else {
        return Ok(None);
    };
    if !matches!((first,second),(TargetArch::Sm90a,TargetArch::Sm90a)
        |(TargetArch::Sm120a,TargetArch::Sm120a)) {
        return Ok(None);
    }
    proof {
        realization::realizable(wiring::Chain { r, g: *g }, reference@);
    }
    let certificate = certificate::summarize(&r, g);
    let binding = Binding { reference, specs: [a, b], certificate };
    proof {
        assert forall|i: int| 0 <= i < 2 implies cut(
            g.calls@[i].spec,
            binding.specs@[i]@,
            #[trigger] ks@[i],
        ) by {
            assert(i == 0 || i == 1);
        }
    }
    Ok(Some(binding))
}

} // verus!
