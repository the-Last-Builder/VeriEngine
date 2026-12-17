//! Replay the three untrusted projections. There is no refinement relation between
//! these IRs and the original PTX here, so success cannot issue a CheckedProgram.
use super::arith_cert::{replay_obligations, ArithProofCert, GeneralCheckErr};
use super::context::ProgramArithContext;
use super::ir::{ArithObligation, CoreProgram};
use crate::func_dag::{
    check_batch_func_cert, check_func_proof, BatchFuncCert, FuncEquivCert, FuncProof,
};
use crate::general_num::{check_cfg_numerics_cert, CfgNumericsCert, NumCfgProgram};
use crate::types::{reject, CheckDomain, CoreValueRange, RejectCode, RejectVerdict};
use vstd::prelude::*;

verus! {

pub struct LiftedProjections {
    pub program: CoreProgram,
    pub context: ProgramArithContext,
    pub safety: Vec<ArithProofCert>,
    pub buf_ranges: Vec<(u32, Option<CoreValueRange>, bool)>,
    pub cfg: NumCfgProgram,
    pub numerics: CfgNumericsCert,
    pub literals: Vec<FuncEquivCert>,
    pub functional: BatchFuncCert,
}

/// A scale literal may move by at most one binary32 ULP. This enclosure is
/// separate from the exact equivalences for stores, never a rewrite in one.
pub open spec fn literal_valid(c: &FuncEquivCert) -> bool {
    &&& c.witness is ConstApproxEq
    &&& c.witness->ConstApproxEq_max_rel_ulps <= 1
    &&& crate::func_dag::spec_func_proof_valid(&c.lhs, &c.rhs, &c.witness)
}

pub fn check_lifted_projections(p: &LiftedProjections, require_finite: bool) -> (res: Result<
    (Vec<ArithObligation>, usize),
    GeneralCheckErr,
>)
    ensures
        res is Ok ==> {
            &&& res->Ok_0.0.len() == p.safety.len()
            &&& super::arith_cert::checked_obligations(p.program.launch, p.context, res->Ok_0.0@)
            &&& crate::general_num::spec_cfg_numerics_valid(
                p.program.launch.target_sm,
                require_finite,
                p.buf_ranges@,
                &p.cfg,
                &p.numerics,
            )
            &&& forall|i: int|
                0 <= i < p.literals.len() ==> literal_valid(&#[trigger] p.literals@[i])
            &&& crate::func_dag::spec_batch_func_valid(&p.functional)
            &&& res->Ok_0.1 == p.functional.stores.len() + p.functional.specialized.len()
        },
{
    let obligations = replay_obligations(&p.program, &p.context, &p.safety)?;
    if let Err(e) = check_cfg_numerics_cert(
        p.program.launch.target_sm,
        require_finite,
        &p.buf_ranges,
        &p.cfg,
        &p.numerics,
    ) {
        return Err(GeneralCheckErr::Rejected(e));
    }
    let mut i = 0usize;
    while i < p.literals.len()
        invariant
            i <= p.literals.len(),
            forall|j: int| 0 <= j < i ==> literal_valid(&#[trigger] p.literals@[j]),
        decreases p.literals.len() - i,
    {
        let c = &p.literals[i];
        if !matches!(c.witness, FuncProof::ConstApproxEq { max_rel_ulps: 0..=1, .. })
            || !check_func_proof(&c.lhs, &c.rhs, &c.witness) {
            return Err(
                GeneralCheckErr::Rejected(
                    reject(
                        RejectVerdict::Fail,
                        CheckDomain::Numerics,
                        c.site_id,
                        RejectCode::ErrorExceedsTolerance,
                    ),
                ),
            );
        }
        i += 1;
    }
    match check_batch_func_cert(&p.functional) {
        Ok(count) => Ok((obligations, count)),
        Err(e) => Err(GeneralCheckErr::Rejected(e)),
    }
}

} // verus!
