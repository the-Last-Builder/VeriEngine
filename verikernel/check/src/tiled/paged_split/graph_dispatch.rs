//! Public graph entry point. A sealed handle keeps each decomposition
//! together with its original kernels, canonical cut frames and certificate.
use super::graph;
use crate::graph_bind::{self, GraphBindError};
use crate::scalar::verdict::CheckedKernel;
use verimath_check::verigraph::GraphCertificate;
use verimath_model::graph::GraphSpec;
use vstd::prelude::*;

verus! {

enum Evidence<'a> {
    General(graph_bind::CheckedGraph<'a>),
    Attention(graph::Binding<'a>, Vec<CheckedKernel<'a>>),
}

/// Complete graph proof with the certified kernels in execution order.
pub struct CheckedGraph<'a> {
    evidence: Evidence<'a>,
}

impl<'a> CheckedGraph<'a> {
    pub closed spec fn ref_bytes(&self) -> Seq<u8> {
        match &self.evidence {
            Evidence::General(g) => g.ref_bytes(),
            Evidence::Attention(b, _) => b.reference@,
        }
    }

    pub closed spec fn call_count_spec(&self) -> nat {
        match &self.evidence {
            Evidence::General(g) => g.call_count_spec(),
            Evidence::Attention(_, ks) => ks@.len(),
        }
    }

    pub closed spec fn kernel_at_spec(&self, i: int) -> CheckedKernel<'a> {
        match &self.evidence {
            Evidence::General(g) => g.kernel_at_spec(i),
            Evidence::Attention(_, ks) => ks@[i],
        }
    }

    pub closed spec fn call_spec_count(&self) -> nat {
        match &self.evidence {
            Evidence::General(g) => g.call_spec_count(),
            Evidence::Attention(b, _) => b.specs@.len(),
        }
    }

    pub closed spec fn call_spec_bytes(&self, i: int) -> Seq<u8> {
        match &self.evidence {
            Evidence::General(g) => g.call_spec_bytes(i),
            Evidence::Attention(b, _) => b.specs@[i]@,
        }
    }

    /// Both routes prove the reference semantics and the call-to-PTX relation.
    pub closed spec fn bound_to(&self, r: Seq<u8>, spec: &GraphSpec) -> bool {
        match &self.evidence {
            Evidence::General(g) => g.bound_to(r, spec),
            Evidence::Attention(b, ks) => b.bound_to(r, spec, ks@),
        }
    }

    /// Canonical reference specification.
    pub fn ref_spec_bytes(&self) -> (frame: &'a [u8])
        ensures
            frame@ == self.ref_bytes(),
    {
        match &self.evidence {
            Evidence::General(g) => g.ref_spec_bytes(),
            Evidence::Attention(b, _) => b.reference,
        }
    }

    /// Verified output and state bindings and numerical envelopes.
    pub fn certificate(&self) -> (cert: &GraphCertificate) {
        match &self.evidence {
            Evidence::General(g) => g.certificate(),
            Evidence::Attention(b, _) => &b.certificate,
        }
    }

    /// Kernels exactly as supplied to the binder.
    pub fn kernels(&self) -> (out: &[CheckedKernel<'a>])
        ensures
            out@.len() == self.call_count_spec(),
            forall|i: int| 0 <= i < out@.len() ==> #[trigger] out@[i] == self.kernel_at_spec(i),
    {
        match &self.evidence {
            Evidence::General(g) => g.kernels(),
            Evidence::Attention(_, ks) => ks.as_slice(),
        }
    }

    /// Kernel for the requested call.
    pub fn kernel(&self, i: usize) -> (out: Option<&CheckedKernel<'a>>)
        ensures
            i < self.call_count_spec() ==> out == Some(&self.kernel_at_spec(i as int)),
            i >= self.call_count_spec() ==> out is None,
    {
        let ks = self.kernels();
        if i < ks.len() {
            Some(&ks[i])
        } else {
            None
        }
    }

    /// Frozen operator frame bound to a call.
    pub fn call_spec_frame(&self, i: usize) -> (frame: Option<&'a [u8]>)
        ensures
            (i < self.call_spec_count()) == (frame is Some),
            i < self.call_spec_count() ==> frame->Some_0@ == self.call_spec_bytes(i as int),
    {
        match &self.evidence {
            Evidence::General(g) => g.call_spec_frame(i),
            Evidence::Attention(b, _) => if i < 2 {
                Some(b.specs[i])
            } else {
                None
            },
        }
    }

    /// Return PTX with the canonical binding for these exact bytes.
    pub fn emit_call(&self, i: usize) -> (out: Option<&[u8]>)
        ensures
            (i < self.call_count_spec()) == (out is Some),
            out is Some ==> forall|r: Seq<u8>, g: &GraphSpec, s: Seq<u8>, p: Seq<u8>, l: Seq<u8>|
                #![trigger self.bound_to(r,g), self.kernel_at_spec(i as int).bound_to(s,p,l)]
                self.bound_to(r, g) && self.kernel_at_spec(i as int).bound_to(s, p, l)
                    ==> graph_bind::call_kernel_certified(
                    g.calls@[i as int].spec,
                    s,
                    p,
                    l,
                    out->Some_0@,
                ),
    {
        match &self.evidence {
            Evidence::General(v) => v.emit_call(i),
            Evidence::Attention(b, ks) => {
                if i >= ks.len() {
                    return None;
                }
                let bytes = ks[i].emit();
                proof {
                    assert forall|r: Seq<u8>, g: &GraphSpec, s: Seq<u8>, p: Seq<u8>, l: Seq<u8>|
                        #![trigger self.bound_to(r,g), self.kernel_at_spec(i as int).bound_to(s,p,l)]
                        self.bound_to(r, g) && self.kernel_at_spec(i as int).bound_to(
                            s,
                            p,
                            l,
                        ) implies graph_bind::call_kernel_certified(
                        g.calls@[i as int].spec,
                        s,
                        p,
                        l,
                        bytes@,
                    ) by {
                        assert(b.bound_to(r, g, ks@));
                        assert(ks@[i as int].bound_to(s, p, l));
                        graph::link(g.calls@[i as int].spec, s, p, l, bytes@);
                    }
                }
                Some(bytes)
            },
        }
    }

    /// Number of certified calls.
    pub fn len(&self) -> (n: usize)
        ensures
            n == self.call_count_spec(),
    {
        self.kernels().len()
    }

    /// True for a graph with no calls.
    pub fn is_empty(&self) -> (empty: bool)
        ensures
            empty == (self.call_count_spec() == 0),
    {
        self.kernels().is_empty()
    }

    /// A two-stage computation admits a concrete execution for every
    /// legal reference input when both checked calls carry their bindings.
    pub proof fn lemma_two_stage_execution(&self, r: Seq<u8>, g: &GraphSpec)
        requires
            self.bound_to(r, g),
            g.calls@.len() == 2,
            forall|i: int|
                #![trigger self.kernel_at_spec(i)]
                0 <= i < g.calls@.len() ==> exists|s: Seq<u8>, p: Seq<u8>, l: Seq<u8>| #[trigger]
                    self.kernel_at_spec(i).bound_to(s, p, l),
        ensures
            graph_bind::graph_ref_realizable(r, g),
    {
        match &self.evidence {
            Evidence::General(v) => {
                let (s, p, l) = choose|s: Seq<u8>, p: Seq<u8>, l: Seq<u8>| #[trigger]
                    self.kernel_at_spec(0).bound_to(s, p, l);
                assert(v.kernel_at_spec(0).bound_to(s, p, l));
                let (s, p, l) = choose|s: Seq<u8>, p: Seq<u8>, l: Seq<u8>| #[trigger]
                    self.kernel_at_spec(1).bound_to(s, p, l);
                assert(v.kernel_at_spec(1).bound_to(s, p, l));
                graph_bind::lemma_checked_graph_non_vacuous(v, r, g);
            },
            Evidence::Attention(..) => {},
        }
    }

    /// Expose the underlying general proof when present. Its existing
    /// realizability lemma applies to the same kernels and specification.
    /// The attention proof already includes a witness for every valid input.
    pub fn general_binding(&self) -> (out: Option<&graph_bind::CheckedGraph<'a>>)
        ensures
            forall|r: Seq<u8>, g: &GraphSpec| #[trigger]
                self.bound_to(r, g) ==> match out {
                    Some(v) => {
                        &&& v.bound_to(r, g)
                        &&& forall|i: int| #[trigger] v.kernel_at_spec(i) == self.kernel_at_spec(i)
                    },
                    None => graph_bind::graph_ref_realizable(r, g),
                },
    {
        match &self.evidence {
            Evidence::General(v) => Some(v),
            Evidence::Attention(..) => None,
        }
    }
}

/// Bind a decomposition to its canonical reference and original checked
/// kernels. The specialized proof is applicable only to the two-call
/// paged attention pattern. All other graphs use the general binder.
pub fn verify_certified_graph<'a>(
    reference: &'a [u8],
    g: &GraphSpec,
    kernels: Vec<CheckedKernel<'a>>,
) -> (res: Result<CheckedGraph<'a>, GraphBindError>)
    ensures
        res is Ok ==> {
            let cg = res->Ok_0;
            &&& cg.bound_to(reference@, g)
            &&& cg.call_count_spec() == g.calls@.len()
            &&& forall|i: int|
                0 <= i < g.calls@.len() ==> #[trigger] cg.kernel_at_spec(i) == kernels@[i]
            &&& forall|i: int, s: Seq<u8>, p: Seq<u8>, l: Seq<u8>|
                0 <= i < g.calls@.len() && #[trigger] kernels@[i].bound_to(s, p, l) ==> {
                    &&& s == cg.call_spec_bytes(i)
                    &&& exists|ptx: Seq<u8>|
                        graph_bind::call_kernel_certified(g.calls@[i].spec, s, p, l, ptx)
                }
        },
        res is Err && res->Err_0 is DecompositionFailed ==> graph_bind::graph_ref_violated(
            reference@,
            g,
        ),
{
    let evidence = match graph::try_bind(reference, g, kernels.as_slice())? {
        Some(b) => Evidence::Attention(b, kernels),
        None => Evidence::General(graph_bind::verify_certified_graph(reference, g, kernels)?),
    };
    Ok(CheckedGraph { evidence })
}

} // verus!
