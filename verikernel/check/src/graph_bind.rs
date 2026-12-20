//! Verified cut-to-kernel binder coupling a `VeriGraph` decomposition proof
//! (`graph_satisfied`) to one formally certified `CheckedKernel` per graph call.
//!
//! Only `verify_certified_graph` can construct a `CheckedGraph`. No caller
//! boolean, hash string, or unverified spec frame can bypass canonical byte
//! binding between each `GraphSpec` call and its `CheckedKernel`.
use crate::scalar::verdict::*;
use verikernel_format::launch::*;
use verikernel_format::operator::*;
use verikernel_format::program::*;
use verikernel_format::WireError;
use verikernel_model::ir::KernelProgram;
use verikernel_model::launch::CoreLaunch;
use verikernel_model::satisfaction::*;
use verikernel_model::theorems::*;
use verimath_check::verigraph::{
    verify_graph_decomposition, GraphCertificate, GraphInconclusive, GraphVerdict, GraphViolation,
};
use verimath_model::graph::*;
use verimath_model::opspec::OpSpec;
use vstd::prelude::*;

mod realizability;
mod same_spec;
mod same_spec_eval;

pub use realizability::*;

verus! {

/// Structured rejection reason when binding certified kernels to a graph decomposition.
#[derive(Debug, PartialEq, Eq)]
pub enum GraphBindError {
    /// Reference specification frame failed canonical decoding.
    ReferenceSpecDecode(WireError),
    /// Cut specification at `call` failed canonical encoding or decoding.
    CutSpecCodec { call: usize, error: WireError },
    /// Number of supplied certified kernels did not equal `graph.calls.len()`.
    KernelCountMismatch { expected: usize, actual: usize },
    /// Certified kernel `call` was bound to different canonical spec bytes than `graph.calls[call].spec`.
    CutSpecMismatch { call: usize },
    /// `VeriGraph` decomposition was formally refuted.
    DecompositionFailed(Box<GraphViolation>),
    /// `VeriGraph` decomposition returned `Inconclusive`.
    DecompositionInconclusive(Box<GraphInconclusive>),
}

/// Every certified call kernel bound to `(s, p, l)` satisfies the exact cut
/// specification `call_spec` (up to canonical allocation-insensitive `same_spec`)
/// and emits PTX refining its lowered program and launch.
#[verifier::opaque]
pub open spec fn call_kernel_certified(
    call_spec: OpSpec,
    s_bytes: Seq<u8>,
    p_bytes: Seq<u8>,
    l_bytes: Seq<u8>,
    ptx: Seq<u8>,
) -> bool {
    exists|spec: OpSpec, program: KernelProgram, launch: CoreLaunch|
        #![trigger canonical_spec(spec, s_bytes), canonical_program(program, p_bytes), canonical_launch(launch, l_bytes)]
        {
            &&& canonical_spec(call_spec, s_bytes)
            &&& canonical_spec(spec, s_bytes)
            &&& same_spec(spec, call_spec)
            &&& canonical_program(program, p_bytes)
            &&& canonical_launch(launch, l_bytes)
            &&& kernel_satisfies_spec(&spec, &program, &launch)
            &&& spec_ptx_refines_program(launch, program, ptx)
        }
}

/// Canonical byte frame `ks` uniquely decodes `OpSpec`s up to `same_spec`.
#[verifier::opaque]
spec fn spec_frame_unique(ks: Seq<u8>) -> bool {
    forall|a: OpSpec, b: OpSpec|
        #![trigger canonical_spec(a, ks), canonical_spec(b, ks)]
        canonical_spec(a, ks) && canonical_spec(b, ks) ==> same_spec(a, b)
}

/// Reference frame `ref_s` canonically encodes an `OpSpec` satisfied by `graph`.
#[verifier::opaque]
pub open spec fn graph_ref_satisfied(ref_s: Seq<u8>, graph: &GraphSpec) -> bool {
    exists|ref_spec: OpSpec|
        #![trigger canonical_spec(ref_spec, ref_s)]
        canonical_spec(ref_spec, ref_s) && graph_satisfied(&ref_spec, graph)
}

/// Reference frame `ref_s` canonically encodes an `OpSpec` refuted by `graph`.
#[verifier::opaque]
pub open spec fn graph_ref_violated(ref_s: Seq<u8>, graph: &GraphSpec) -> bool {
    exists|ref_spec: OpSpec|
        #![trigger canonical_spec(ref_spec, ref_s)]
        canonical_spec(ref_spec, ref_s) && !graph_satisfied(&ref_spec, graph)
}

proof fn lemma_bind_call_ptx(
    call_spec: OpSpec,
    ks: Seq<u8>,
    s: Seq<u8>,
    p: Seq<u8>,
    l: Seq<u8>,
    ptx: Seq<u8>,
)
    requires
        canonical_spec(call_spec, ks),
        spec_frame_unique(ks),
        s == ks,
        crate::scalar::verdict::certified(s, p, l, ptx),
    ensures
        call_kernel_certified(call_spec, s, p, l, ptx),
{
    reveal(spec_frame_unique);
    reveal(call_kernel_certified);
    let (spec, program, launch) = choose|spec: OpSpec, program: KernelProgram, launch: CoreLaunch|
        #![trigger canonical_spec(spec, s), canonical_program(program, p), canonical_launch(launch, l)]
        {
            &&& canonical_spec(spec, s)
            &&& canonical_program(program, p)
            &&& canonical_launch(launch, l)
            &&& kernel_satisfies_spec(&spec, &program, &launch)
            &&& spec_ptx_refines_program(launch, program, ptx)
        };
    assert(canonical_spec(spec, ks));
    assert(canonical_spec(call_spec, ks));
    assert(same_spec(spec, call_spec));
}

/// Unforgeable proof-carrying graph handle binding a verified `VeriGraph`
/// decomposition to one certified `CheckedKernel` per graph call.
///
/// All fields are private; only `verify_certified_graph` can construct a `CheckedGraph`.
pub struct CheckedGraph<'a> {
    ref_spec_bytes: &'a [u8],
    call_spec_frames: Vec<&'a [u8]>,
    certificate: GraphCertificate,
    kernels: Vec<CheckedKernel<'a>>,
}

impl<'a> CheckedGraph<'a> {
    pub closed spec fn ref_bytes(&self) -> Seq<u8> {
        self.ref_spec_bytes@
    }

    pub closed spec fn call_count_spec(&self) -> nat {
        self.kernels@.len()
    }

    pub closed spec fn kernel_at_spec(&self, i: int) -> CheckedKernel<'a> {
        self.kernels@[i]
    }

    pub closed spec fn call_spec_count(&self) -> nat {
        self.call_spec_frames@.len()
    }

    pub closed spec fn call_spec_bytes(&self, i: int) -> Seq<u8> {
        self.call_spec_frames@[i]@
    }

    /// Complete binding invariant guaranteed on every `CheckedGraph` returned by
    /// `verify_certified_graph`:
    /// 1. `ref_s` canonically encodes a reference `OpSpec` satisfying `graph_satisfied`.
    /// 2. Call count equals `graph.calls.len()`.
    /// 3. Each call `i` carries canonical spec bytes uniquely encoding `graph.calls[i].spec`.
    /// 4. Whenever `self.kernel_at_spec(i).bound_to(s, p, l)` holds (as guaranteed for
    ///    every `CheckedKernel` produced by `verikernel_check::verify`), `s` equals those
    ///    canonical cut spec bytes and `call_kernel_certified` holds for its certified PTX.
    pub closed spec fn bound_to(&self, ref_s: Seq<u8>, graph: &GraphSpec) -> bool {
        &&& self.ref_spec_bytes@ == ref_s
        &&& graph_ref_satisfied(ref_s, graph)
        &&& self.kernels@.len() == graph.calls@.len()
        &&& self.call_spec_frames@.len() == graph.calls@.len()
        &&& forall|i: int|
            0 <= i < graph.calls@.len() ==> {
                &&& #[trigger] canonical_spec(graph.calls@[i].spec, self.call_spec_frames@[i]@)
                &&& spec_frame_unique(self.call_spec_frames@[i]@)
            }
        &&& forall|i: int, s: Seq<u8>, p: Seq<u8>, l: Seq<u8>|
            0 <= i < graph.calls@.len() && #[trigger] self.kernels@[i].bound_to(s, p, l) ==> {
                &&& s == self.call_spec_frames@[i]@
                &&& exists|ptx: Seq<u8>| #[trigger]
                    call_kernel_certified(graph.calls@[i].spec, s, p, l, ptx)
            }
    }

    pub(in crate::graph_bind) proof fn lemma_unpack_bound_to(
        &self,
        ref_s: Seq<u8>,
        graph: &GraphSpec,
    )
        requires
            self.bound_to(ref_s, graph),
        ensures
            graph_ref_satisfied(ref_s, graph),
            forall|i: int, s: Seq<u8>, p: Seq<u8>, l: Seq<u8>|
                0 <= i < graph.calls@.len() && #[trigger] self.kernel_at_spec(i).bound_to(s, p, l)
                    ==> exists|ptx: Seq<u8>| #[trigger]
                    call_kernel_certified(graph.calls@[i].spec, s, p, l, ptx),
    {
        assert forall|i: int, s: Seq<u8>, p: Seq<u8>, l: Seq<u8>|
            0 <= i < graph.calls@.len() && #[trigger] self.kernel_at_spec(i).bound_to(
                s,
                p,
                l,
            ) implies exists|ptx: Seq<u8>| #[trigger]
            call_kernel_certified(graph.calls@[i].spec, s, p, l, ptx) by {
            assert(self.kernels@[i].bound_to(s, p, l));
        };
    }

    /// Canonical frozen reference specification bytes bound to this graph.
    pub fn ref_spec_bytes(&self) -> (bytes: &'a [u8])
        ensures
            bytes@ == self.ref_bytes(),
    {
        self.ref_spec_bytes
    }

    /// Verified `VeriGraph` decomposition certificate.
    pub fn certificate(&self) -> (cert: &GraphCertificate) {
        &self.certificate
    }

    /// Certified per-call kernels in exact `graph.calls` order.
    pub fn kernels(&self) -> (ks: &[CheckedKernel<'a>])
        ensures
            ks@.len() == self.call_count_spec(),
            forall|i: int| 0 <= i < ks@.len() ==> #[trigger] ks@[i] == self.kernel_at_spec(i),
    {
        self.kernels.as_slice()
    }

    /// Access the certified kernel for call `index`, if in range.
    pub fn kernel(&self, index: usize) -> (k: Option<&CheckedKernel<'a>>)
        ensures
            index < self.call_count_spec() ==> k == Some(&self.kernel_at_spec(index as int)),
            index >= self.call_count_spec() ==> k is None,
    {
        if index < self.kernels.len() {
            Some(&self.kernels[index])
        } else {
            None
        }
    }

    /// Canonical frozen specification frame bound to call `index`, if in range.
    pub fn call_spec_frame(&self, index: usize) -> (frame: Option<&'a [u8]>)
        ensures
            (index < self.call_spec_count()) == (frame is Some),
            index < self.call_spec_count() ==> frame->Some_0@ == self.call_spec_bytes(index as int),
    {
        if index < self.call_spec_frames.len() {
            Some(self.call_spec_frames[index])
        } else {
            None
        }
    }

    /// Emit the certified canonical PTX bytes for call `index`, guaranteeing
    /// `call_kernel_certified` directly for those exact returned bytes.
    pub fn emit_call(&self, index: usize) -> (res: Option<&[u8]>)
        ensures
            (index < self.call_count_spec()) == (res is Some),
            res is Some ==> forall|
                ref_s: Seq<u8>,
                graph: &GraphSpec,
                s: Seq<u8>,
                p: Seq<u8>,
                l: Seq<u8>,
            |
                #![trigger self.bound_to(ref_s, graph), self.kernel_at_spec(index as int).bound_to(s, p, l)]
                self.bound_to(ref_s, graph) && self.kernel_at_spec(index as int).bound_to(s, p, l)
                    ==> call_kernel_certified(
                    graph.calls@[index as int].spec,
                    s,
                    p,
                    l,
                    res->Some_0@,
                ),
    {
        if index < self.kernels.len() {
            let bytes = self.kernels[index].emit();
            proof {
                assert forall|ref_s: Seq<u8>, graph: &GraphSpec, s: Seq<u8>, p: Seq<u8>, l: Seq<u8>|

                    #![trigger self.bound_to(ref_s, graph), self.kernel_at_spec(index as int).bound_to(s, p, l)]
                    self.bound_to(ref_s, graph) && self.kernel_at_spec(index as int).bound_to(
                        s,
                        p,
                        l,
                    ) implies call_kernel_certified(
                    graph.calls@[index as int].spec,
                    s,
                    p,
                    l,
                    bytes@,
                ) by {
                    let ks = self.call_spec_frames@[index as int]@;
                    assert(canonical_spec(graph.calls@[index as int].spec, ks));
                    assert(spec_frame_unique(ks));
                    assert(s == ks);
                    assert(crate::scalar::verdict::certified(s, p, l, bytes@));
                    lemma_bind_call_ptx(graph.calls@[index as int].spec, ks, s, p, l, bytes@);
                };
            }
            Some(bytes)
        } else {
            None
        }
    }

    /// Number of certified call kernels in this graph.
    pub fn len(&self) -> (n: usize)
        ensures
            n as nat == self.call_count_spec(),
    {
        self.kernels.len()
    }

    /// Whether this certified graph contains zero call kernels.
    pub fn is_empty(&self) -> (empty: bool)
        ensures
            empty == (self.call_count_spec() == 0),
    {
        self.kernels.is_empty()
    }
}

fn slices_equal(a: &[u8], b: &[u8]) -> (same: bool)
    ensures
        same == (a@ == b@),
{
    if a.len() != b.len() {
        return false;
    }
    let mut i = 0;
    while i < a.len()
        invariant
            a@.len() == b@.len(),
            i <= a@.len(),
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

/// Verify a complete `VeriGraph` decomposition and bind every cut call to its
/// independently certified `CheckedKernel` with zero caller proof obligations.
///
/// Guarantees:
/// - `Ok(cg)` proves `cg.bound_to(ref_spec_bytes@, graph)` (both `graph_satisfied`
///   against the canonically decoded reference spec AND canonical cut-spec binding
///   for every call kernel in `kernels`).
/// - `Err(GraphBindError::DecompositionFailed(_))` proves `graph_ref_violated`.
pub fn verify_certified_graph<'a>(
    ref_spec_bytes: &'a [u8],
    graph: &GraphSpec,
    kernels: Vec<CheckedKernel<'a>>,
) -> (res: Result<CheckedGraph<'a>, GraphBindError>)
    ensures
        res is Ok ==> {
            let cg = res->Ok_0;
            &&& cg.bound_to(ref_spec_bytes@, graph)
            &&& cg.call_count_spec() == graph.calls@.len()
            &&& forall|i: int|
                0 <= i < graph.calls@.len() ==> #[trigger] cg.kernel_at_spec(i) == kernels@[i]
            &&& forall|i: int, s: Seq<u8>, p: Seq<u8>, l: Seq<u8>|
                0 <= i < graph.calls@.len() && #[trigger] kernels@[i].bound_to(s, p, l) ==> {
                    &&& s == cg.call_spec_bytes(i)
                    &&& exists|ptx: Seq<u8>|
                        call_kernel_certified(graph.calls@[i].spec, s, p, l, ptx)
                }
        },
        res is Err ==> match res->Err_0 {
            GraphBindError::DecompositionFailed(_) => graph_ref_violated(ref_spec_bytes@, graph),
            _ => true,
        },
{
    let ref_spec = match read_spec(ref_spec_bytes) {
        Ok(spec) => spec,
        Err(err) => return Err(GraphBindError::ReferenceSpecDecode(err)),
    };
    let certificate = match verify_graph_decomposition(&ref_spec, graph) {
        GraphVerdict::Pass(cert) => cert,
        GraphVerdict::Fail(violation) => {
            proof {
                reveal(graph_ref_violated);
            }
            assert(graph_ref_violated(ref_spec_bytes@, graph));
            return Err(GraphBindError::DecompositionFailed(Box::new(violation)));
        },
        GraphVerdict::Inconclusive(reason) => {
            return Err(GraphBindError::DecompositionInconclusive(Box::new(reason)));
        },
    };
    if kernels.len() != graph.calls.len() {
        return Err(
            GraphBindError::KernelCountMismatch {
                expected: graph.calls.len(),
                actual: kernels.len(),
            },
        );
    }
    let mut call_spec_frames: Vec<&'a [u8]> = Vec::with_capacity(graph.calls.len());
    let mut i = 0;
    while i < graph.calls.len()
        invariant
            i <= graph.calls@.len(),
            kernels@.len() == graph.calls@.len(),
            call_spec_frames@.len() == i,
            forall|j: int|
                0 <= j < i ==> {
                    &&& #[trigger] canonical_spec(graph.calls@[j].spec, call_spec_frames@[j]@)
                    &&& spec_frame_unique(call_spec_frames@[j]@)
                },
            forall|j: int, s: Seq<u8>, p: Seq<u8>, l: Seq<u8>|
                0 <= j < i && #[trigger] kernels@[j].bound_to(s, p, l) ==> {
                    &&& s == call_spec_frames@[j]@
                    &&& exists|ptx: Seq<u8>|
                        call_kernel_certified(graph.calls@[j].spec, s, p, l, ptx)
                },
        decreases graph.calls@.len() - i,
    {
        let expected_s = match freeze_spec(&graph.calls[i].spec) {
            Ok(bytes) => bytes,
            Err(error) => return Err(GraphBindError::CutSpecCodec { call: i, error }),
        };
        let (ks, _kp, _kl) = kernels[i].frames();
        if !slices_equal(ks, expected_s.as_slice()) {
            return Err(GraphBindError::CutSpecMismatch { call: i });
        }
        let _decoded = match read_spec(ks) {
            Ok(s) => s,
            Err(error) => return Err(GraphBindError::CutSpecCodec { call: i, error }),
        };
        let ptx = kernels[i].emit();
        proof {
            reveal(spec_frame_unique);
            assert(spec_frame_unique(ks@));
            assert forall|s: Seq<u8>, p: Seq<u8>, l: Seq<u8>| #[trigger]
                kernels@[i as int].bound_to(s, p, l) implies {
                &&& s == ks@
                &&& exists|ptx_b: Seq<u8>|
                    call_kernel_certified(graph.calls@[i as int].spec, s, p, l, ptx_b)
            } by {
                assert(s == ks@);
                assert(crate::scalar::verdict::certified(s, p, l, ptx@));
                lemma_bind_call_ptx(graph.calls@[i as int].spec, ks@, s, p, l, ptx@);
                assert(call_kernel_certified(graph.calls@[i as int].spec, s, p, l, ptx@));
            };
        }
        call_spec_frames.push(ks);
        i += 1;
    }

    let cg = CheckedGraph { ref_spec_bytes, call_spec_frames, certificate, kernels };
    proof {
        reveal(graph_ref_satisfied);
    }
    assert(graph_ref_satisfied(ref_spec_bytes@, graph));
    assert(cg.bound_to(ref_spec_bytes@, graph));
    Ok(cg)
}

} // verus!
