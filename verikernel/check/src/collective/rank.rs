//! Decode complete canonical frames before matching the emitted program.
//! Only the checker can construct a rank artifact.
use super::abi;
use super::contract;
use super::layout::*;
use super::protocol;
use verikernel_format::emit::lower_and_encode_ptx;
use verikernel_format::{launch::*, operator::*, program::*};
use verikernel_model::ir::KernelProgram;
use verikernel_model::launch::{CoreLaunch, TargetArch};
use verikernel_model::satisfaction::*;
use verikernel_model::theorems::*;
use verimath_model::opspec::OpSpec;
use vstd::prelude::*;

verus! {

/// Canonical local storage specification, rank program and launch, in wire order.
pub type RankFrames<'a> = (&'a [u8], &'a [u8], &'a [u8]);

#[derive(Debug,Clone,Copy,PartialEq,Eq)]
pub enum Error {
    Layout,
    RankCount { expected: u32, actual: usize },
    Specification { rank: u32 },
    Program { rank: u32 },
    Launch { rank: u32 },
    Operands { rank: u32 },
    Encoding { rank: u32 },
    Protocol { rank: u32 },
}

pub struct CertifiedRank {
    spec: OpSpec,
    program: KernelProgram,
    launch: CoreLaunch,
    ptx: Vec<u8>,
}

impl CertifiedRank {
    pub closed spec fn contract(self) -> OpSpec {
        self.spec
    }

    pub closed spec fn code(self) -> KernelProgram {
        self.program
    }

    pub closed spec fn descriptor(self) -> CoreLaunch {
        self.launch
    }

    pub closed spec fn bytes(self) -> Seq<u8> {
        self.ptx@
    }

    pub open spec fn bound(self, f: RankFrames) -> bool {
        &&& canonical_spec(self.contract(), f.0@)
        &&& canonical_program(self.code(), f.1@)
        &&& canonical_launch(self.descriptor(), f.2@)
    }

    pub open spec fn verified(self, p: Plan, rank: int, target: TargetArch) -> bool {
        let k = self.code();
        &&& contract::storage(p, &self.contract())
        &&& abi::launch_ok(p, &self.contract(), &self.descriptor(), target)
        &&& spec_ptx_refines_program(self.descriptor(), k, self.bytes())
        &&& k.reg_rd_count == 4 && k.reg_f_count == p.world_size
        &&& k.reg_p_count == 1 && k.reg_h_count == 1 && k.reg_r_count == 4
        &&& p.code(kernel_lines(&k), rank)
    }

    /// The local storage contract. The exchange plan supplies the cross-rank operation.
    pub fn spec(&self) -> (s: &OpSpec)
        ensures
            *s == self.contract(),
    {
        &self.spec
    }

    pub fn program(&self) -> (k: &KernelProgram)
        ensures
            *k == self.code(),
    {
        &self.program
    }

    pub fn launch(&self) -> (l: &CoreLaunch)
        ensures
            *l == self.descriptor(),
    {
        &self.launch
    }

    /// Exact encoder output for this rank in its checked group.
    pub fn emit(&self) -> (bytes: &[u8])
        ensures
            bytes@ == self.bytes(),
    {
        self.ptx.as_slice()
    }
}

fn check(f: RankFrames, p: Plan, rank: u32, target: TargetArch) -> (out: Result<
    CertifiedRank,
    Error,
>)
    requires
        p.valid(),
        rank < p.world_size,
    ensures
        out is Ok ==> out->Ok_0.bound(f) && out->Ok_0.verified(p, rank as int, target),
{
    let Ok(spec) = read_spec(f.0) else {
        return Err(Error::Specification { rank });
    };
    if !contract::check(p, &spec) {
        return Err(Error::Specification { rank });
    }
    let Ok(launch) = read_launch(f.2) else {
        return Err(Error::Launch { rank });
    };
    if !abi::check(p, &spec, &launch, target) {
        return Err(Error::Launch { rank });
    }
    let Ok(program) = read_program(f.1) else {
        return Err(Error::Program { rank });
    };
    // The scalar operand checker accepts only ordinary pointer loads.
    // Here the peer ABI and exact instruction match cover every operand.
    if program.reg_rd_count != 4 || program.reg_f_count != p.world_size || program.reg_p_count != 1
        || program.reg_h_count != 1 || program.reg_r_count != 4 {
        return Err(Error::Operands { rank });
    }
    let Ok((ast, ptx)) = lower_and_encode_ptx(&launch, &program) else {
        return Err(Error::Encoding { rank });
    };
    if !protocol::check(&ast.lines, p, rank) {
        return Err(Error::Protocol { rank });
    }
    Ok(CertifiedRank { spec, program, launch, ptx })
}

pub open spec fn programs(ranks: Seq<CertifiedRank>) -> Seq<KernelProgram> {
    Seq::new(ranks.len(), |r: int| ranks[r].code())
}

pub open spec fn verified(ranks: Seq<CertifiedRank>, p: Plan, target: TargetArch) -> bool {
    &&& ranks.len() == p.world_size
    &&& forall|r: int| 0 <= r < ranks.len() ==> #[trigger] ranks[r].verified(p, r, target)
}

pub open spec fn bound(ranks: Seq<CertifiedRank>, frames: Seq<RankFrames>) -> bool {
    &&& ranks.len() == frames.len()
    &&& forall|r: int| 0 <= r < ranks.len() ==> #[trigger] ranks[r].bound(frames[r])
}

pub(super) fn group(frames: &[RankFrames], p: Plan, target: TargetArch) -> (out: Result<
    Vec<CertifiedRank>,
    Error,
>)
    requires
        p.valid(),
    ensures
        out is Ok ==> verified(out->Ok_0@, p, target) && bound(out->Ok_0@, frames@),
{
    if frames.len() != p.world_size as usize {
        return Err(Error::RankCount { expected: p.world_size, actual: frames.len() });
    }
    let mut ranks = Vec::<CertifiedRank>::new();
    let mut r = 0usize;
    while r < frames.len()
        invariant
            p.valid(),
            r == ranks.len(),
            r <= frames.len() == p.world_size,
            forall|i: int| 0 <= i < r ==> #[trigger] ranks@[i].verified(p, i, target),
            forall|i: int| 0 <= i < r ==> #[trigger] ranks@[i].bound(frames@[i]),
        decreases frames.len() - r,
    {
        let rank = check(frames[r], p, r as u32, target)?;
        ranks.push(rank);
        r += 1;
    }
    Ok(ranks)
}

} // verus!
