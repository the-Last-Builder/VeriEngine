use super::{
    CmpOp, Error, HintScope, OwnedTrack, Pred, ReadsFrom, Reg32, Reg64, RegF32, Represents, Result,
    ScopedRepresents, SpecialReg, Storage, SwizzleKind, TargetArch, arch_max_smem_bytes,
    is_valid_ptx_symbol,
};
use std::marker::PhantomData;
use std::mem;
use std::sync::Arc;
use verikernel_format::emit::{MAX_STMT_DEPTH, wgmma_bf16_shape};
use verikernel_model::ir::{
    Constant, F32Operand, KernelInst, KernelProgram, KernelStmt, Reg16, U32Operand,
    WGMMA_MAX_PENDING,
};
use verikernel_model::launch::{
    CoreLaunch, CoreParamDecl, CoreParamKind, CoreSharedDecl, SharedElemKind,
};
use verimath::{Int, Location, Port};

mod hints;
mod pipeline;
mod transfer;
mod word;
pub use hints::{Hint, HintSite, TrackBuilder, TrackExpr};
pub use pipeline::{MbarrierRing, SharedArena, SharedSlice};
pub use transfer::{Mbarrier, TensorDescriptor, TensorMap};

type Owner<'k> = PhantomData<fn(&'k ()) -> &'k ()>;

/// A static, 16-byte-aligned `.shared .b8` array in one kernel opening.
///
/// ```compile_fail
/// use verikernel::{Kernel, SharedB8};
/// fn foreign<'a, 'b>(k: &mut Kernel<'a>, region: SharedB8<'b>) -> verikernel::Result<()> {
///     let r = k.r()?;
///     k.smem_base(r, region)?;
///     Ok(())
/// }
/// ```
#[derive(Clone, Copy, Debug)]
pub struct SharedB8<'k> {
    id: u32,
    owner: Owner<'k>,
}

/// A reusable destination in one virtual register bank of one kernel.
#[derive(Clone, Copy, Debug)]
pub struct Reg<'k, T> {
    id: u32,
    scope: u32,
    owner: Owner<'k>,
    kind: PhantomData<T>,
}

/// One static definition. Superseded definitions remain valid observations,
/// but cannot stand for operands read after the register was overwritten.
#[derive(Clone, Copy, Debug)]
pub struct Def<'k, T> {
    reg: Reg<'k, T>,
    write: Write,
    statement: Option<u32>,
    hint_site: Option<(u32, HintScope)>,
}

impl<'k, T> Def<'k, T> {
    /// Underlying virtual register slot targeted by this definition.
    pub fn reg(self) -> Reg<'k, T> {
        self.reg
    }
}

/// Live U32 and F32 definitions, in the same order at entry, backedge and exit.
pub type LoopState<'k, const U: usize, const F: usize> =
    ([Def<'k, Reg32>; U], [Def<'k, RegF32>; F]);

/// Ordered F32 destinations for `m64nNk16`, with `D = N / 2` slots per lane.
/// `D` must be a multiple of four in `4..=128`. Each register occurs once.
#[derive(Clone, Copy, Debug)]
pub enum WgmmaAcc<'k, const D: usize> {
    /// `scale-d = 0`: write the product without reading D.
    New([Reg<'k, RegF32>; D]),
    /// `scale-d = 1`: add the product to these current definitions in place.
    InPlace([Def<'k, RegF32>; D]),
}

/// The payload of a rounded immediate is fixed by its instruction bank.
pub trait SourceBank {
    /// Compile-time rounded constant representation valid for this bank.
    type Constant: Copy;
}

impl SourceBank for Reg32 {
    type Constant = std::convert::Infallible;
}

impl SourceBank for RegF32 {
    type Constant = Constant;
}

/// A register value or an immediate word in the instruction's actual bank.
///
/// ```compile_fail,E0308
/// use verikernel::{Constant, Reg32, Source};
/// fn wrong_bank<'k>() -> Source<'k, Reg32> {
///     Source::Rounded { value: Constant::InvSqrt { n: 4 }, bits: 0x3f00_0000 }
/// }
/// ```
#[derive(Clone, Copy)]
pub enum Source<'k, T: SourceBank> {
    /// Live register definition in the matching bank.
    Def(Def<'k, T>),
    /// Raw 32-bit immediate word.
    Bits(u32),
    /// The F32 word is part of the executable instruction. Its exact source
    /// is checked during operand validation, not inferred from the word.
    Rounded {
        /// Exact symbolic constant rounded into `bits`.
        value: T::Constant,
        /// IEEE-754 F32 bit pattern emitted in the PTX instruction.
        bits: u32,
    },
}

impl<'k, T: SourceBank> From<Def<'k, T>> for Source<'k, T> {
    fn from(value: Def<'k, T>) -> Self {
        Self::Def(value)
    }
}

impl<T: SourceBank> From<u32> for Source<'_, T> {
    fn from(bits: u32) -> Self {
        Self::Bits(bits)
    }
}

// Site numbers and physical registers can be reused after an aborted arm.
// Scope numbers are private to the builder and never rolled back.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Write {
    scope: u32,
    site: u32,
}

#[derive(Clone, Copy)]
struct Slot {
    scope: u32,
    // Only declarations local to the innermost loop and its explicit
    // carries are writable, including through branches and inner loops.
    writable_in: u32,
    latest: Option<Write>,
}

#[derive(Clone, Copy)]
struct Checkpoint {
    slots: usize,
    changes: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Exit {
    Sibling,
    Join,
    Rollback,
}

const BANK_CAPACITY: usize = 4096;

struct Bank<T> {
    slots: Vec<Option<Slot>>,
    changes: Vec<(u32, Slot)>,
    kind: PhantomData<T>,
}

impl<T: Copy> Bank<T> {
    fn new() -> Self {
        Self {
            slots: Vec::new(),
            changes: Vec::new(),
            kind: PhantomData,
        }
    }

    fn checkpoint(&self) -> Checkpoint {
        Checkpoint {
            slots: self.slots.len(),
            changes: self.changes.len(),
        }
    }

    // Keep both arms' undo entries until the join. An enclosing guard still
    // needs them to restore its own incoming definitions, in reverse order.
    fn exit(&mut self, start: Checkpoint, exit: Exit, outermost: bool) {
        for &(id, old) in self.changes[start.changes..].iter().rev() {
            if let Some(slot) = &mut self.slots[id as usize] {
                *slot = old;
                if exit == Exit::Join {
                    slot.latest = None;
                }
            }
        }
        if exit == Exit::Rollback || (exit == Exit::Join && outermost) {
            self.changes.truncate(start.changes);
        }
        if exit == Exit::Rollback {
            self.slots.truncate(start.slots);
        } else {
            // Retain the physical ids, not the local declarations.
            self.slots[start.slots..].fill(None);
        }
    }

    fn allocate<'k>(&mut self, body: &Body) -> Result<Reg<'k, T>> {
        if self.slots.len() >= BANK_CAPACITY {
            return Err(Error::Capacity);
        }
        let id = self.slots.len() as u32;
        self.slots.push(Some(Slot {
            scope: body.scope,
            writable_in: body.loop_scope,
            latest: None,
        }));
        Ok(Reg {
            id,
            scope: body.scope,
            owner: PhantomData,
            kind: PhantomData,
        })
    }

    fn slot(&self, reg: Reg<'_, T>) -> Result<Slot> {
        self.slots
            .get(reg.id as usize)
            .copied()
            .flatten()
            .filter(|slot| slot.scope == reg.scope)
            .ok_or(Error::OutOfScope)
    }

    fn current(&self, source: Def<'_, T>) -> Result<u32> {
        let latest = self.slot(source.reg)?.latest.ok_or(Error::OutOfScope)?;
        if latest.scope != source.write.scope {
            return Err(Error::OutOfScope);
        }
        if latest.site != source.write.site {
            return Err(Error::Superseded {
                definition: source.write.site,
                replacement: latest.site,
            });
        }
        Ok(source.reg.id)
    }

    fn writable(&self, reg: Reg<'_, T>, body: &Body) -> Result<Slot> {
        let slot = self.slot(reg)?;
        if slot.writable_in != body.loop_scope {
            return Err(Error::LoopInvariant);
        }
        Ok(slot)
    }

    // Loop boundaries define values at the loop site, not by inserting
    // copies. They have no instruction ordinal for a scalar observation.
    fn bind<'k>(
        &mut self,
        reg: Reg<'k, T>,
        write: Write,
        writable_in: u32,
        statement: Option<u32>,
        hint_site: Option<(u32, HintScope)>,
    ) -> Def<'k, T> {
        self.slots[reg.id as usize] = Some(Slot {
            scope: reg.scope,
            writable_in,
            latest: Some(write),
        });
        Def {
            reg,
            write,
            statement,
            hint_site,
        }
    }

    fn loop_head<'k>(
        &mut self,
        incoming: Def<'k, T>,
        parent: &Body,
        head: Write,
        carried: bool,
        hint_site: Option<(u32, HintScope)>,
    ) -> Result<Def<'k, T>> {
        // Rebinding also invalidates a duplicate incoming definition.
        let id = self.current(incoming)?;
        let slot = self.writable(incoming.reg, parent)?;
        self.changes.push((id, slot));
        let writable_in = if carried {
            head.scope
        } else {
            slot.writable_in
        };
        Ok(self.bind(incoming.reg, head, writable_in, None, hint_site))
    }

    fn backedge(&self, heads: &[Def<'_, T>], next: &[Def<'_, T>]) -> Result<()> {
        for (head, value) in heads.iter().zip(next) {
            if self.current(*value)? != head.reg.id {
                return Err(Error::InvalidLoopState);
            }
        }
        Ok(())
    }

    fn check_branch_state(&self, state: &[Def<'_, T>], body: &Body) -> Result<()> {
        let mut seen = [0_u64; BANK_CAPACITY / 64];
        for &def in state {
            let id = self.current(def)?;
            self.writable(def.reg, body)?;
            let word = &mut seen[id as usize / 64];
            let bit = 1 << (id % 64);
            if *word & bit != 0 {
                return Err(Error::InvalidBranchState);
            }
            *word |= bit;
        }
        Ok(())
    }

    fn branch_exit(&self, incoming: &[Def<'_, T>], outgoing: &[Def<'_, T>]) -> Result<()> {
        for (orig, value) in incoming.iter().zip(outgoing) {
            if self.current(*value)? != orig.reg.id {
                return Err(Error::InvalidBranchState);
            }
        }
        Ok(())
    }

    fn define<'k>(
        &mut self,
        body: &mut Body,
        reg: Reg<'k, T>,
        inst: KernelInst,
    ) -> Result<Def<'k, T>> {
        self.writable(reg, body)?;
        let site = append(body, inst)?;
        Ok(self.result(body, site, reg))
    }

    fn define_many<'k, const N: usize>(
        &mut self,
        body: &mut Body,
        dst: [Reg<'k, T>; N],
        instruction: impl FnOnce(&[Reg<'k, T>; N]) -> KernelInst,
    ) -> Result<[Def<'k, T>; N]> {
        // No instruction allocation, append, journal entry or binding until
        // every destination passes. Register ids can be sparse and unordered.
        for &reg in &dst {
            self.writable(reg, body)?;
        }
        let mut seen = [0_u64; BANK_CAPACITY / 64];
        for reg in &dst {
            let word = &mut seen[reg.id as usize / 64];
            let bit = 1 << (reg.id % 64);
            if *word & bit != 0 {
                return Err(Error::DuplicateDestination);
            }
            *word |= bit;
        }
        let site = append(body, instruction(&dst))?;
        Ok(dst.map(|reg| self.result(body, site, reg)))
    }

    fn result<'k>(&mut self, body: &Body, site: u32, reg: Reg<'k, T>) -> Def<'k, T> {
        let statement = body.last_statement();
        let hint_site = body.last_hint_site();
        let write = Write {
            scope: body.scope,
            site,
        };
        // Local slots disappear on exit. For an inherited slot, consecutive
        // writes in this arm only need the value preceding the first one.
        if let Some(slot) = self.slots[reg.id as usize]
            && slot.scope != body.scope
            && slot.latest.is_none_or(|w| w.scope != body.scope)
        {
            self.changes.push((reg.id, slot));
        }
        // Every destination was checked writable in this loop before append.
        self.bind(reg, write, body.loop_scope, statement, hint_site)
    }
}

// Each BF16 transfer is one indivisible IR instruction. Its two PTX lines
// define and consume this private register; no author handle can name it.
const BF16_SCRATCH: Reg16 = Reg16 { id: 0 };

#[derive(Clone, Copy, Debug, Default)]
enum HintContext {
    #[default]
    TopLevel,
    LoopBody {
        loop_statement: u32,
    },
    Nested {
        statement: u32,
        scope: HintScope,
        loop_statement: Option<u32>,
    },
}

#[derive(Default)]
struct Body {
    scope: u32,
    loop_scope: u32,
    stmts: Vec<KernelStmt>,
    next: u32,
    depth: u32,
    uses_bf16_scratch: bool,
    hint_ctx: HintContext,
}

impl Body {
    // Called after committing the defining instruction or structured statement.
    fn last_statement(&self) -> Option<u32> {
        (self.scope == 0).then(|| (self.stmts.len() - 1) as u32)
    }

    fn last_hint_site(&self) -> Option<(u32, HintScope)> {
        match self.hint_ctx {
            HintContext::TopLevel => (!self.stmts.is_empty())
                .then(|| ((self.stmts.len() - 1) as u32, HintScope::TopLevel)),
            HintContext::LoopBody { loop_statement } => {
                if self.stmts.is_empty() {
                    Some((loop_statement, HintScope::LoopHeader { loop_statement }))
                } else {
                    let body_statement = (self.stmts.len() - 1) as u32;
                    Some((
                        body_statement,
                        HintScope::LoopBody {
                            loop_statement,
                            body_statement,
                        },
                    ))
                }
            }
            HintContext::Nested {
                statement, scope, ..
            } => Some((statement, scope)),
        }
    }

    fn enclosing_loop(&self) -> Option<u32> {
        match self.hint_ctx {
            HintContext::TopLevel => None,
            HintContext::LoopBody { loop_statement } => Some(loop_statement),
            HintContext::Nested { loop_statement, .. } => loop_statement,
        }
    }

    fn child_branch_ctx(&self) -> HintContext {
        match self.hint_ctx {
            HintContext::TopLevel => HintContext::Nested {
                statement: self.stmts.len() as u32,
                scope: HintScope::TopLevel,
                loop_statement: None,
            },
            HintContext::LoopBody { loop_statement } => {
                let body_statement = self.stmts.len() as u32;
                HintContext::Nested {
                    statement: body_statement,
                    scope: HintScope::LoopBody {
                        loop_statement,
                        body_statement,
                    },
                    loop_statement: Some(loop_statement),
                }
            }
            nested @ HintContext::Nested { .. } => nested,
        }
    }

    fn child_loop_ctx(&self) -> (HintContext, Option<(u32, HintScope)>) {
        match self.hint_ctx {
            HintContext::TopLevel => {
                let loop_statement = self.stmts.len() as u32;
                (
                    HintContext::LoopBody { loop_statement },
                    Some((loop_statement, HintScope::LoopHeader { loop_statement })),
                )
            }
            HintContext::LoopBody { loop_statement } => {
                let body_statement = self.stmts.len() as u32;
                let scope = HintScope::LoopBody {
                    loop_statement,
                    body_statement,
                };
                (
                    HintContext::Nested {
                        statement: body_statement,
                        scope,
                        loop_statement: Some(loop_statement),
                    },
                    Some((body_statement, scope)),
                )
            }
            nested @ HintContext::Nested {
                statement, scope, ..
            } => (nested, Some((statement, scope))),
        }
    }
}

fn append(body: &mut Body, inst: KernelInst) -> Result<u32> {
    let site_id = body.next;
    body.next = site_id.checked_add(1).ok_or(Error::Capacity)?;
    body.stmts.push(KernelStmt::Inst { site_id, inst });
    Ok(site_id)
}

pub(super) struct CollectedHints {
    pub(super) observations: Vec<Represents>,
    pub(super) scoped: Vec<ScopedRepresents>,
    pub(super) reads_from: Vec<ReadsFrom>,
    pub(super) tracks: Vec<OwnedTrack>,
}

/// Typed PTX with structured control flow. Hints never mutate the physical body.
pub struct Kernel<'k> {
    owner: Owner<'k>,
    launch: CoreLaunch,
    scalar_param_base: u32,
    op_bound: bool,
    has_extern_shared: bool,
    extern_align: u32,
    body: Body,
    next_scope: u32,
    nested_observation: bool,
    p: Bank<Pred>,
    f: Bank<RegF32>,
    r: Bank<Reg32>,
    rd: Bank<Reg64>,
    observations: Vec<Represents>,
    scoped: Vec<ScopedRepresents>,
    reads_from: Vec<ReadsFrom>,
    tracks: Vec<OwnedTrack>,
}

// The guard owns the parent body while callbacks append into an empty body.
// Drop restores it even when an author catches a panic outside the callback.
struct Guard<'a, 'k> {
    kernel: &'a mut Kernel<'k>,
    parent: Body,
    p: Checkpoint,
    f: Checkpoint,
    r: Checkpoint,
    rd: Checkpoint,
    observations: usize,
    scoped: usize,
    reads_from: usize,
    tracks: usize,
    nested_observation: bool,
    committed: bool,
}

impl Guard<'_, '_> {
    fn exit(&mut self, exit: Exit) {
        let outermost = self.parent.depth == 0;
        self.kernel.p.exit(self.p, exit, outermost);
        self.kernel.f.exit(self.f, exit, outermost);
        self.kernel.r.exit(self.r, exit, outermost);
        self.kernel.rd.exit(self.rd, exit, outermost);
    }
}

impl Drop for Guard<'_, '_> {
    fn drop(&mut self) {
        if self.committed {
            self.exit(Exit::Join);
            self.parent.next = self.kernel.body.next;
            self.parent.uses_bf16_scratch |= self.kernel.body.uses_bf16_scratch;
        } else {
            self.exit(Exit::Rollback);
            self.kernel.observations.truncate(self.observations);
            self.kernel.scoped.truncate(self.scoped);
            self.kernel.reads_from.truncate(self.reads_from);
            self.kernel.tracks.truncate(self.tracks);
            self.kernel.nested_observation = self.nested_observation;
        }
        self.kernel.body = mem::take(&mut self.parent);
    }
}

impl<'k> Kernel<'k> {
    pub(super) fn new(launch: CoreLaunch, scalar_param_base: u32, op_bound: bool) -> Self {
        Self {
            owner: PhantomData,
            launch,
            scalar_param_base,
            op_bound,
            has_extern_shared: false,
            extern_align: 16,
            body: Body::default(),
            next_scope: 1,
            nested_observation: false,
            p: Bank::new(),
            f: Bank::new(),
            r: Bank::new(),
            rd: Bank::new(),
            observations: vec![],
            scoped: vec![],
            reads_from: vec![],
            tracks: vec![],
        }
    }

    pub(super) fn finish(self) -> Result<(KernelProgram, CoreLaunch, CollectedHints)> {
        if self.nested_observation {
            return Err(Error::NestedObservation);
        }
        let program = KernelProgram {
            reg_p_count: self.p.slots.len() as u32,
            reg_h_count: u32::from(self.body.uses_bf16_scratch),
            reg_r_count: self.r.slots.len() as u32,
            reg_rd_count: self.rd.slots.len() as u32,
            reg_f_count: self.f.slots.len() as u32,
            body: self.body.stmts,
        };
        let hints = CollectedHints {
            observations: self.observations,
            scoped: self.scoped,
            reads_from: self.reads_from,
            tracks: self.tracks,
        };
        Ok((program, self.launch, hints))
    }

    /// Observe an F32 definition for top-level `represents` or scoped
    /// (`represents_point`, `represents_symbolic`, `represents_prefix`) hints.
    /// Top-level `represents` on a nested definition fails finalization with
    /// `NestedObservation`; scoped variants work across `TopLevel`, `LoopHeader`,
    /// and `LoopBody`.
    pub fn hint(&mut self, result: Def<'k, RegF32>) -> Hint<'_, 'k> {
        Hint {
            result,
            observations: &mut self.observations,
            scoped: &mut self.scoped,
            nested: &mut self.nested_observation,
        }
    }

    /// Capture the static `(statement, scope)` handle of the most recently emitted
    /// statement in the active top-level, loop, or `warpgroup_specialize` scope.
    pub fn hint_site(&self) -> Result<HintSite<'k>> {
        let Some((statement, scope)) = self.body.last_hint_site() else {
            return Err(Error::OutOfScope);
        };
        Ok(HintSite {
            statement,
            scope,
            owner: PhantomData,
        })
    }

    /// Attach an advisory [`ReadsFrom`] producer-consumer link with affine
    /// generation lag `consumer_gen = generation_stride * producer_gen + generation_offset`.
    /// Emits zero PTX instructions and never mutates the physical body.
    pub fn hint_reads_from(
        &mut self,
        consumer: HintSite<'k>,
        producer: HintSite<'k>,
        generation_stride: i32,
        generation_offset: i32,
    ) {
        self.reads_from.push(ReadsFrom {
            consumer_statement: consumer.statement,
            consumer_scope: consumer.scope,
            producer_statement: producer.statement,
            producer_scope: producer.scope,
            generation_stride,
            generation_offset,
        });
    }

    /// Attach an advisory [`Track`] loop-header invariant DAG to the enclosing
    /// top-level counted loop. Fails with `OutOfScope` if called outside a loop.
    pub fn hint_track(
        &mut self,
        build: impl FnOnce(&mut TrackBuilder<'k>) -> TrackExpr<'k>,
    ) -> Result<()> {
        let Some(loop_statement) = self.body.enclosing_loop() else {
            return Err(Error::OutOfScope);
        };
        let mut builder = TrackBuilder::new(loop_statement);
        let root = build(&mut builder);
        self.tracks.push(builder.finish(root));
        Ok(())
    }

    /// Attach an advisory [`Track`] loop-header invariant DAG to the loop
    /// identified by `loop_site` (captured at loop entry or immediately after exit).
    pub fn hint_track_at(
        &mut self,
        loop_site: HintSite<'k>,
        build: impl FnOnce(&mut TrackBuilder<'k>) -> TrackExpr<'k>,
    ) -> Result<()> {
        let loop_statement = match loop_site.scope {
            HintScope::TopLevel => loop_site.statement,
            HintScope::LoopHeader { loop_statement }
            | HintScope::LoopBody { loop_statement, .. } => loop_statement,
        };
        let mut builder = TrackBuilder::new(loop_statement);
        let root = build(&mut builder);
        self.tracks.push(builder.finish(root));
        Ok(())
    }

    /// Allocate a fresh virtual predicate register in the current scope.
    pub fn pred(&mut self) -> Result<Reg<'k, Pred>> {
        self.p.allocate(&self.body)
    }

    /// Compare two 32-bit unsigned operands with `setp.<op>.u32`.
    pub fn setp_u32(
        &mut self,
        dst: Reg<'k, Pred>,
        op: CmpOp,
        lhs: Def<'k, Reg32>,
        rhs: impl Into<Source<'k, Reg32>>,
    ) -> Result<Def<'k, Pred>> {
        let lhs_r = self.word_reg(lhs)?;
        let rhs_u32 = self.word(rhs.into())?;
        self.p.define(
            &mut self.body,
            dst,
            KernelInst::SetpU32 {
                dst_p: Pred { id: dst.id },
                op,
                lhs_r,
                rhs_u32,
            },
        )
    }

    fn nested(&mut self, scopes: u32, hint_ctx: HintContext) -> Result<Guard<'_, 'k>> {
        if self.body.depth >= MAX_STMT_DEPTH {
            return Err(Error::Capacity);
        }
        let site_id = self.body.next;
        let next = site_id.checked_add(1).ok_or(Error::Capacity)?;
        let scope = self.next_scope;
        self.next_scope = scope.checked_add(scopes).ok_or(Error::Capacity)?;
        let child = Body {
            scope,
            loop_scope: self.body.loop_scope,
            depth: self.body.depth + 1,
            next,
            hint_ctx,
            ..Body::default()
        };
        Ok(Guard {
            parent: mem::replace(&mut self.body, child),
            p: self.p.checkpoint(),
            f: self.f.checkpoint(),
            r: self.r.checkpoint(),
            rd: self.rd.checkpoint(),
            observations: self.observations.len(),
            scoped: self.scoped.len(),
            reads_from: self.reads_from.len(),
            tracks: self.tracks.len(),
            nested_observation: self.nested_observation,
            committed: false,
            kernel: self,
        })
    }

    /// Author both arms from the same incoming definitions. Local declarations
    /// stay local; write an incoming register again after the join if either
    /// arm changed it. A failed arm commits neither branch nor its hints.
    pub fn if_else(
        &mut self,
        cond: Def<'k, Pred>,
        then_arm: impl FnOnce(&mut Self) -> Result<()>,
        else_arm: impl FnOnce(&mut Self) -> Result<()>,
    ) -> Result<()> {
        let cond = Pred {
            id: self.p.current(cond)?,
        };
        let child_ctx = self.body.child_branch_ctx();
        let mut guard = self.nested(2, child_ctx)?;
        let site_id = guard.parent.next;
        then_arm(guard.kernel)?;
        let then_body = mem::take(&mut guard.kernel.body.stmts);
        guard.exit(Exit::Sibling);
        guard.kernel.body.scope += 1;
        else_arm(guard.kernel)?;
        let else_body = mem::take(&mut guard.kernel.body.stmts);
        guard.parent.stmts.push(KernelStmt::If {
            site_id,
            cond,
            then_body,
            else_body,
        });
        guard.committed = true;
        Ok(())
    }

    /// Author a single-arm conditional statement with an empty else branch.
    pub fn if_then(
        &mut self,
        cond: Def<'k, Pred>,
        then_arm: impl FnOnce(&mut Self) -> Result<()>,
    ) -> Result<()> {
        self.if_else(cond, then_arm, |_| Ok(()))
    }

    /// Author a two-arm conditional that carries live U32 and F32 register state
    /// across the join without inserting copies. Both arms receive the same
    /// incoming definitions and must return current definitions of those exact
    /// registers in order. Returned definitions are fresh at the join site.
    pub fn if_else_state<const U: usize, const F: usize>(
        &mut self,
        cond: Def<'k, Pred>,
        (mut words, mut floats): LoopState<'k, U, F>,
        then_arm: impl FnOnce(&mut Self, LoopState<'k, U, F>) -> Result<LoopState<'k, U, F>>,
        else_arm: impl FnOnce(&mut Self, LoopState<'k, U, F>) -> Result<LoopState<'k, U, F>>,
    ) -> Result<LoopState<'k, U, F>> {
        let cond = Pred {
            id: self.p.current(cond)?,
        };
        self.r.check_branch_state(&words, &self.body)?;
        self.f.check_branch_state(&floats, &self.body)?;
        let child_ctx = self.body.child_branch_ctx();
        let mut guard = self.nested(2, child_ctx)?;
        let site_id = guard.parent.next;
        for &w in &words {
            if let Some(slot) = guard.kernel.r.slots[w.reg.id as usize] {
                guard.kernel.r.changes.push((w.reg.id, slot));
            }
        }
        for &f in &floats {
            if let Some(slot) = guard.kernel.f.slots[f.reg.id as usize] {
                guard.kernel.f.changes.push((f.reg.id, slot));
            }
        }
        let (then_w, then_f) = then_arm(guard.kernel, (words, floats))?;
        guard.kernel.r.branch_exit(&words, &then_w)?;
        guard.kernel.f.branch_exit(&floats, &then_f)?;
        let then_body = mem::take(&mut guard.kernel.body.stmts);
        guard.exit(Exit::Sibling);
        guard.kernel.body.scope += 1;
        let (else_w, else_f) = else_arm(guard.kernel, (words, floats))?;
        guard.kernel.r.branch_exit(&words, &else_w)?;
        guard.kernel.f.branch_exit(&floats, &else_f)?;
        let else_body = mem::take(&mut guard.kernel.body.stmts);
        guard.parent.stmts.push(KernelStmt::If {
            site_id,
            cond,
            then_body,
            else_body,
        });
        guard.committed = true;
        drop(guard);

        let join = Write {
            scope: self.body.scope,
            site: site_id,
        };
        let outer = self.body.loop_scope;
        for word in &mut words {
            *word = self.r.bind(word.reg, join, outer, None, None);
        }
        let statement = self.body.last_statement();
        let hint_site = self.body.last_hint_site();
        for float in &mut floats {
            *float = self.f.bind(float.reg, join, outer, statement, hint_site);
        }
        Ok((words, floats))
    }

    /// Author a single-arm conditional that carries live U32 and F32 register
    /// state across the join, preserving incoming definitions when `cond` is false.
    pub fn if_then_state<const U: usize, const F: usize>(
        &mut self,
        cond: Def<'k, Pred>,
        state: LoopState<'k, U, F>,
        then_arm: impl FnOnce(&mut Self, LoopState<'k, U, F>) -> Result<LoopState<'k, U, F>>,
    ) -> Result<LoopState<'k, U, F>> {
        self.if_else_state(cond, state, then_arm, |_, state| Ok(state))
    }

    /// Partition a multi-warpgroup CTA into warpgroup 0 (`producer`) and
    /// remaining warpgroups (`consumer`), passing `wg = tid_x >> 7` to the
    /// consumer callback.
    pub fn warpgroup_specialize(
        &mut self,
        tid_x: Def<'k, Reg32>,
        producer: impl FnOnce(&mut Self) -> Result<()>,
        consumer: impl FnOnce(&mut Self, Def<'k, Reg32>) -> Result<()>,
    ) -> Result<()> {
        self.word_reg(tid_x)?;
        let (wg_r, pred_r) = (self.r()?, self.pred()?);
        let wg = self.shr_u32(wg_r, tid_x, 7)?;
        let is_prod = self.setp_u32(pred_r, CmpOp::Eq, wg, 0)?;
        self.if_else(is_prod, producer, |k| consumer(k, wg))
    }

    /// Author `while iv < limit { body; iv += step; }` once. The step must
    /// be positive; construction does not prove absence of wrap or termination.
    ///
    /// Pass `([], [])` for no carries. The callback receives fresh definitions
    /// of the induction variable and carries. Only the carries and body locals
    /// are writable. Return the current definitions of the same carry registers
    /// in order: the backedge performs no moves. The returned induction variable
    /// and carries are fresh at exit, including when the body runs zero times.
    pub fn while_lt_u32<const U: usize, const F: usize>(
        &mut self,
        iv: Def<'k, Reg32>,
        limit: Def<'k, Reg32>,
        step: u32,
        (mut words, mut floats): LoopState<'k, U, F>,
        body: impl FnOnce(&mut Self, Def<'k, Reg32>, LoopState<'k, U, F>) -> Result<LoopState<'k, U, F>>,
    ) -> Result<(Def<'k, Reg32>, LoopState<'k, U, F>)> {
        if step == 0 {
            return Err(Error::ZeroStep);
        }
        let limit = self.word_reg(limit)?;
        if iv.reg.id == limit.id || words.iter().any(|w| w.reg.id == limit.id) {
            return Err(Error::InvalidLoopState);
        }
        let (child_ctx, head_hint_site) = self.body.child_loop_ctx();
        let mut guard = self.nested(1, child_ctx)?;
        let k = &mut *guard.kernel;
        let head = Write {
            scope: k.body.scope,
            site: guard.parent.next,
        };
        k.body.loop_scope = head.scope;
        let cond_pred = Pred { id: k.pred()?.id };
        let iv = k.r.loop_head(iv, &guard.parent, head, false, None)?;
        for word in &mut words {
            *word = k.r.loop_head(*word, &guard.parent, head, true, None)?;
        }
        for float in &mut floats {
            *float =
                k.f.loop_head(*float, &guard.parent, head, true, head_hint_site)?;
        }
        let (next_words, next_floats) = body(k, iv, (words, floats))?;
        k.r.backedge(&words, &next_words)?;
        k.f.backedge(&floats, &next_floats)?;
        guard.parent.stmts.push(KernelStmt::WhileLtU32 {
            site_id: head.site,
            iv: Reg32 { id: iv.reg.id },
            limit,
            step,
            cond_pred,
            loop_state_u32: words.iter().map(|w| Reg32 { id: w.reg.id }).collect(),
            loop_state_f32: floats.iter().map(|f| RegF32 { id: f.reg.id }).collect(),
            body: mem::take(&mut k.body.stmts),
        });
        guard.committed = true;
        drop(guard);

        // Joining retires all body definitions. The head entries already
        // journaled these slots for any enclosing rollback or branch join.
        let exit = Write {
            scope: self.body.scope,
            site: head.site,
        };
        let outer = self.body.loop_scope;
        let iv = self.r.bind(iv.reg, exit, outer, None, None);
        for word in &mut words {
            *word = self.r.bind(word.reg, exit, outer, None, None);
        }
        let statement = self.body.last_statement();
        let hint_site = self.body.last_hint_site();
        for float in &mut floats {
            *float = self.f.bind(float.reg, exit, outer, statement, hint_site);
        }
        Ok((iv, (words, floats)))
    }

    /// Allocate a fresh virtual 32-bit unsigned register in the current scope.
    pub fn r(&mut self) -> Result<Reg<'k, Reg32>> {
        self.r.allocate(&self.body)
    }
    /// Allocate a fresh virtual 64-bit unsigned register in the current scope.
    pub fn rd(&mut self) -> Result<Reg<'k, Reg64>> {
        self.rd.allocate(&self.body)
    }
    /// Allocate a fresh virtual 32-bit floating-point register in the current scope.
    pub fn f32(&mut self) -> Result<Reg<'k, RegF32>> {
        self.f.allocate(&self.body)
    }

    fn symbol_in_use(&self, bytes: &[u8]) -> bool {
        self.launch.entry_name == bytes
            || self.launch.params.iter().any(|p| p.name == bytes)
            || self.launch.shared_regions.iter().any(|s| s.name == bytes)
    }

    pub(super) fn check_standalone_param_name(&self, name: &str) -> Result<Vec<u8>> {
        let bytes = name.as_bytes();
        if !is_valid_ptx_symbol(bytes) || self.symbol_in_use(bytes) {
            return Err(Error::InvalidParamName);
        }
        Ok(bytes.to_vec())
    }

    /// Declare and load a named 64-bit pointer parameter in a standalone
    /// `build_unverified` kernel opening. Rejected in `OpSpec`-bound `build`.
    pub fn param_u64(&mut self, dst: Reg<'k, Reg64>, name: &str) -> Result<Def<'k, Reg64>> {
        if self.op_bound {
            return Err(Error::OpBoundAbi);
        }
        if self.body.scope != 0 {
            return Err(Error::NestedParamDeclaration);
        }
        let sym = self.check_standalone_param_name(name)?;
        self.rd.writable(dst, &self.body)?;
        let param_id = u32::try_from(self.launch.params.len()).map_err(|_| Error::Capacity)?;
        self.launch.params.push(CoreParamDecl {
            param_id,
            name: sym,
            kind: CoreParamKind::Ptr { buf_id: param_id },
        });
        self.rd.define(
            &mut self.body,
            dst,
            KernelInst::LoadParamU64 {
                dst_rd: Reg64 { id: dst.id },
                param_id,
            },
        )
    }

    /// Declare and load a named 32-bit unsigned scalar parameter in a standalone
    /// kernel opening. Rejected in `OpSpec`-bound `build`.
    pub fn param_u32(&mut self, dst: Reg<'k, Reg32>, name: &str) -> Result<Def<'k, Reg32>> {
        if self.op_bound {
            return Err(Error::OpBoundAbi);
        }
        if self.body.scope != 0 {
            return Err(Error::NestedParamDeclaration);
        }
        let sym = self.check_standalone_param_name(name)?;
        self.r.writable(dst, &self.body)?;
        let param_id = u32::try_from(self.launch.params.len()).map_err(|_| Error::Capacity)?;
        self.launch.params.push(CoreParamDecl {
            param_id,
            name: sym,
            kind: CoreParamKind::ScalarDim { dim_id: param_id },
        });
        self.r.define(
            &mut self.body,
            dst,
            KernelInst::LoadParamU32 {
                dst_r: Reg32 { id: dst.id },
                param_id,
            },
        )
    }

    fn word_reg(&self, src: Def<'k, Reg32>) -> Result<Reg32> {
        Ok(Reg32 {
            id: self.r.current(src)?,
        })
    }
    fn check_r_writable(&self, dst: Reg<'k, Reg32>) -> Result<()> {
        self.r.writable(dst, &self.body)?;
        Ok(())
    }
    fn word(&self, src: Source<'k, Reg32>) -> Result<U32Operand> {
        Ok(match src {
            Source::Bits(val) => U32Operand::Imm { val },
            Source::Def(val) => U32Operand::Reg {
                reg: self.word_reg(val)?,
            },
        })
    }
    fn single(&self, src: Source<'k, RegF32>) -> Result<F32Operand> {
        Ok(match src {
            Source::Bits(bits) => F32Operand::Bits { bits },
            Source::Rounded { value, bits } => F32Operand::Rounded { value, bits },
            Source::Def(val) => F32Operand::Reg {
                reg: RegF32 {
                    id: self.f.current(val)?,
                },
            },
        })
    }

    /// Load a 32-bit unsigned scalar parameter (`Storage::U32`) into a 32-bit register.
    ///
    /// ```compile_fail
    /// use verikernel::Kernel;
    /// use verimath::{Input, Int, Port};
    /// fn foreign<'a, 'b>(k: &mut Kernel<'a>, port: Port<'b, Input, Int, 0>) -> verikernel::Result<()> {
    ///     let r = k.r()?;
    ///     k.ld_param_u32(r, port)?;
    ///     Ok(())
    /// }
    /// ```
    /// ```compile_fail,E0308
    /// use verikernel::Kernel;
    /// use verimath::{Input, Port, Real};
    /// fn wrong_kind<'k>(k: &mut Kernel<'k>, port: Port<'k, Input, Real, 0>) -> verikernel::Result<()> {
    ///     let r = k.r()?;
    ///     k.ld_param_u32(r, port)?;
    ///     Ok(())
    /// }
    /// ```
    /// ```compile_fail,E0308
    /// use verikernel::Kernel;
    /// use verimath::{Input, Int, Port};
    /// fn wrong_rank<'k>(k: &mut Kernel<'k>, port: Port<'k, Input, Int, 1>) -> verikernel::Result<()> {
    ///     let r = k.r()?;
    ///     k.ld_param_u32(r, port)?;
    ///     Ok(())
    /// }
    /// ```
    pub fn ld_param_u32<A>(
        &mut self,
        dst: Reg<'k, Reg32>,
        port: Port<'k, A, Int, 0>,
    ) -> Result<Def<'k, Reg32>> {
        if port.storage() != Storage::U32 {
            return Err(Error::ScalarParameters);
        }
        let Location::Scalar(scalar_id) = port.location() else {
            return Err(Error::ScalarParameters);
        };
        let param_id = self
            .scalar_param_base
            .checked_add(scalar_id)
            .ok_or(Error::Capacity)?;
        let valid = self.launch.params.get(param_id as usize).is_some_and(|p| {
            p.param_id == param_id && matches!(p.kind, CoreParamKind::ScalarDim { .. })
        });
        if !valid {
            return Err(Error::ScalarParameters);
        }
        self.r.define(
            &mut self.body,
            dst,
            KernelInst::LoadParamU32 {
                dst_r: Reg32 { id: dst.id },
                param_id,
            },
        )
    }

    /// Load the global byte address of an F32, BF16, U32 or I32 buffer.
    /// For a table of 64-bit peer addresses, use `peer_ptr_table` or
    /// `param_peer_ptr_table`.
    pub fn ld_param_u64<A, D, const R: usize>(
        &mut self,
        dst: Reg<'k, Reg64>,
        port: Port<'k, A, D, R>,
    ) -> Result<Def<'k, Reg64>> {
        if !matches!(
            port.storage(),
            Storage::F32 | Storage::Bf16 | Storage::U32 | Storage::I32
        ) {
            return Err(Error::UnsupportedPointerStorage(port.storage()));
        }
        let Location::Buffer(param_id) = port.location() else {
            return Err(Error::ScalarParameters);
        };
        self.rd.define(
            &mut self.body,
            dst,
            KernelInst::LoadParamU64 {
                dst_rd: Reg64 { id: dst.id },
                param_id,
            },
        )
    }

    /// Read a PTX special register such as thread or CTA coordinates.
    pub fn read_special(&mut self, dst: Reg<'k, Reg32>, reg: SpecialReg) -> Result<Def<'k, Reg32>> {
        self.r.define(
            &mut self.body,
            dst,
            KernelInst::ReadSpecial {
                dst_r: Reg32 { id: dst.id },
                reg,
            },
        )
    }
    /// Copy or materialize a 32-bit unsigned value (`mov.u32`).
    pub fn mov_u32(
        &mut self,
        dst: Reg<'k, Reg32>,
        src: impl Into<Source<'k, Reg32>>,
    ) -> Result<Def<'k, Reg32>> {
        let src_u32 = self.word(src.into())?;
        self.r.define(
            &mut self.body,
            dst,
            KernelInst::MovU32 {
                dst_r: Reg32 { id: dst.id },
                src_u32,
            },
        )
    }
    /// Unsigned 32-bit wrapping addition (`add.u32`).
    pub fn add_u32(
        &mut self,
        dst: Reg<'k, Reg32>,
        a: Def<'k, Reg32>,
        b: impl Into<Source<'k, Reg32>>,
    ) -> Result<Def<'k, Reg32>> {
        let lhs_r = self.word_reg(a)?;
        let rhs_u32 = self.word(b.into())?;
        self.r.define(
            &mut self.body,
            dst,
            KernelInst::AddU32 {
                dst_r: Reg32 { id: dst.id },
                lhs_r,
                rhs_u32,
            },
        )
    }
    /// Unsigned 32-bit wrapping subtraction (`sub.u32`).
    pub fn sub_u32(
        &mut self,
        dst: Reg<'k, Reg32>,
        a: Def<'k, Reg32>,
        b: impl Into<Source<'k, Reg32>>,
    ) -> Result<Def<'k, Reg32>> {
        let lhs_r = self.word_reg(a)?;
        let rhs_u32 = self.word(b.into())?;
        self.r.define(
            &mut self.body,
            dst,
            KernelInst::SubU32 {
                dst_r: Reg32 { id: dst.id },
                lhs_r,
                rhs_u32,
            },
        )
    }
    /// Low 32 bits of unsigned 32-bit multiplication (`mul.lo.u32`).
    pub fn mul_lo_u32(
        &mut self,
        dst: Reg<'k, Reg32>,
        a: Def<'k, Reg32>,
        b: impl Into<Source<'k, Reg32>>,
    ) -> Result<Def<'k, Reg32>> {
        let lhs_r = self.word_reg(a)?;
        let rhs_u32 = self.word(b.into())?;
        self.r.define(
            &mut self.body,
            dst,
            KernelInst::MulLoU32 {
                dst_r: Reg32 { id: dst.id },
                lhs_r,
                rhs_u32,
            },
        )
    }
    /// Low 32 bits of unsigned multiply-add (`mad.lo.u32`).
    pub fn mad_lo_u32(
        &mut self,
        dst: Reg<'k, Reg32>,
        a: Def<'k, Reg32>,
        b: impl Into<Source<'k, Reg32>>,
        c: Def<'k, Reg32>,
    ) -> Result<Def<'k, Reg32>> {
        let a_r = self.word_reg(a)?;
        let b_u32 = self.word(b.into())?;
        let c_r = self.word_reg(c)?;
        self.r.define(
            &mut self.body,
            dst,
            KernelInst::MadLoU32 {
                dst_r: Reg32 { id: dst.id },
                a_r,
                b_u32,
                c_r,
            },
        )
    }
    /// Unsigned 32-bit minimum (`min.u32`).
    ///
    /// ```compile_fail
    /// use verikernel::{Def, Kernel, Reg32};
    /// fn foreign<'a, 'b>(k: &mut Kernel<'a>, lhs: Def<'a, Reg32>, rhs: Def<'b, Reg32>) -> verikernel::Result<()> {
    ///     let dst = k.r()?;
    ///     k.min_u32(dst, lhs, rhs)?;
    ///     Ok(())
    /// }
    /// ```
    pub fn min_u32(
        &mut self,
        dst: Reg<'k, Reg32>,
        lhs: Def<'k, Reg32>,
        rhs: Def<'k, Reg32>,
    ) -> Result<Def<'k, Reg32>> {
        let lhs_r = self.word_reg(lhs)?;
        let rhs_r = self.word_reg(rhs)?;
        self.r.define(
            &mut self.body,
            dst,
            KernelInst::MinU32 {
                dst_r: Reg32 { id: dst.id },
                lhs_r,
                rhs_r,
            },
        )
    }
    /// Select one 32-bit unsigned source using the current predicate (`selp.u32`).
    ///
    /// ```compile_fail
    /// use verikernel::{Def, Kernel, Pred, Reg32};
    /// fn foreign<'a, 'b>(k: &mut Kernel<'a>, x: Def<'a, Reg32>, cond: Def<'b, Pred>) -> verikernel::Result<()> {
    ///     let dst = k.r()?;
    ///     k.selp_u32(dst, x, 0, cond)?;
    ///     Ok(())
    /// }
    /// ```
    pub fn selp_u32(
        &mut self,
        dst: Reg<'k, Reg32>,
        when_true: impl Into<Source<'k, Reg32>>,
        when_false: impl Into<Source<'k, Reg32>>,
        condition: Def<'k, Pred>,
    ) -> Result<Def<'k, Reg32>> {
        let pred = Pred {
            id: self.p.current(condition)?,
        };
        let a_u32 = self.word(when_true.into())?;
        let b_u32 = self.word(when_false.into())?;
        self.r.define(
            &mut self.body,
            dst,
            KernelInst::SelpU32 {
                dst_r: Reg32 { id: dst.id },
                a_u32,
                b_u32,
                pred,
            },
        )
    }
    /// Shift left, producing zero for counts of 32 or more.
    ///
    /// ```compile_fail
    /// use verikernel::{Def, Kernel, Reg32};
    /// fn foreign<'a, 'b>(k: &mut Kernel<'a>, src: Def<'b, Reg32>) -> verikernel::Result<()> {
    ///     let dst = k.r()?;
    ///     k.shl_b32(dst, src, 2)?;
    ///     Ok(())
    /// }
    /// ```
    pub fn shl_b32(
        &mut self,
        dst: Reg<'k, Reg32>,
        src: Def<'k, Reg32>,
        shift: u32,
    ) -> Result<Def<'k, Reg32>> {
        let src_r = self.word_reg(src)?;
        self.r.define(
            &mut self.body,
            dst,
            KernelInst::ShlB32 {
                dst_r: Reg32 { id: dst.id },
                src_r,
                shift,
            },
        )
    }
    /// Shift right logically, producing zero for counts of 32 or more.
    ///
    /// ```compile_fail
    /// use verikernel::{Def, Kernel, Reg32};
    /// fn foreign<'a, 'b>(k: &mut Kernel<'a>, src: Def<'b, Reg32>) -> verikernel::Result<()> {
    ///     let dst = k.r()?;
    ///     k.shr_u32(dst, src, 3)?;
    ///     Ok(())
    /// }
    /// ```
    pub fn shr_u32(
        &mut self,
        dst: Reg<'k, Reg32>,
        src: Def<'k, Reg32>,
        shift: u32,
    ) -> Result<Def<'k, Reg32>> {
        let src_r = self.word_reg(src)?;
        self.r.define(
            &mut self.body,
            dst,
            KernelInst::ShrU32 {
                dst_r: Reg32 { id: dst.id },
                src_r,
                shift,
            },
        )
    }
    /// Mask a word with an immediate.
    ///
    /// ```compile_fail
    /// use verikernel::{Def, Kernel, Reg32};
    /// fn foreign<'a, 'b>(k: &mut Kernel<'a>, src: Def<'b, Reg32>) -> verikernel::Result<()> {
    ///     let dst = k.r()?;
    ///     k.and_b32(dst, src, 7)?;
    ///     Ok(())
    /// }
    /// ```
    pub fn and_b32(
        &mut self,
        dst: Reg<'k, Reg32>,
        src: Def<'k, Reg32>,
        mask: u32,
    ) -> Result<Def<'k, Reg32>> {
        let src_r = self.word_reg(src)?;
        self.r.define(
            &mut self.body,
            dst,
            KernelInst::AndB32 {
                dst_r: Reg32 { id: dst.id },
                src_r,
                mask,
            },
        )
    }
    /// XOR a word with a register or immediate.
    ///
    /// ```compile_fail
    /// use verikernel::{Def, Kernel, Reg32};
    /// fn foreign<'a, 'b>(k: &mut Kernel<'a>, lhs: Def<'b, Reg32>) -> verikernel::Result<()> {
    ///     let dst = k.r()?;
    ///     k.xor_b32(dst, lhs, 1)?;
    ///     Ok(())
    /// }
    /// ```
    ///
    /// ```compile_fail
    /// use verikernel::{Def, Kernel, Reg32};
    /// fn foreign<'a, 'b>(k: &mut Kernel<'a>, rhs: Def<'b, Reg32>) -> verikernel::Result<()> {
    ///     let dst = k.r()?;
    ///     let lhs = k.mov_u32(dst, 1)?;
    ///     k.xor_b32(dst, lhs, rhs)?;
    ///     Ok(())
    /// }
    /// ```
    pub fn xor_b32(
        &mut self,
        dst: Reg<'k, Reg32>,
        lhs: Def<'k, Reg32>,
        rhs: impl Into<Source<'k, Reg32>>,
    ) -> Result<Def<'k, Reg32>> {
        let lhs_r = self.word_reg(lhs)?;
        let rhs_u32 = self.word(rhs.into())?;
        self.r.define(
            &mut self.body,
            dst,
            KernelInst::XorB32 {
                dst_r: Reg32 { id: dst.id },
                lhs_r,
                rhs_u32,
            },
        )
    }
    /// Zero-extend a 32-bit word to a 64-bit register.
    pub fn cvt_u64_u32(
        &mut self,
        dst: Reg<'k, Reg64>,
        src: Def<'k, Reg32>,
    ) -> Result<Def<'k, Reg64>> {
        let src_r = self.word_reg(src)?;
        self.rd.define(
            &mut self.body,
            dst,
            KernelInst::CvtU64U32 {
                dst_rd: Reg64 { id: dst.id },
                src_r,
            },
        )
    }
    /// Bitwise OR with a 64-bit immediate.
    pub fn or_b64_imm(
        &mut self,
        dst: Reg<'k, Reg64>,
        src: Def<'k, Reg64>,
        imm64: u64,
    ) -> Result<Def<'k, Reg64>> {
        let src_rd = Reg64 {
            id: self.rd.current(src)?,
        };
        self.rd.define(
            &mut self.body,
            dst,
            KernelInst::OrB64Imm {
                dst_rd: Reg64 { id: dst.id },
                src_rd,
                imm64,
            },
        )
    }
    /// Widening unsigned 32x32 to 64-bit multiplication (`mul.wide.u32`).
    pub fn mul_wide_u32(
        &mut self,
        dst: Reg<'k, Reg64>,
        a: Def<'k, Reg32>,
        b: impl Into<Source<'k, Reg32>>,
    ) -> Result<Def<'k, Reg64>> {
        let lhs_r = self.word_reg(a)?;
        let rhs_u32 = self.word(b.into())?;
        self.rd.define(
            &mut self.body,
            dst,
            KernelInst::MulWideU32 {
                dst_rd: Reg64 { id: dst.id },
                lhs_r,
                rhs_u32,
            },
        )
    }
    /// Unsigned 64-bit register addition (`add.u64`).
    pub fn add_u64(
        &mut self,
        dst: Reg<'k, Reg64>,
        a: Def<'k, Reg64>,
        b: Def<'k, Reg64>,
    ) -> Result<Def<'k, Reg64>> {
        let lhs_rd = Reg64 {
            id: self.rd.current(a)?,
        };
        let rhs_rd = Reg64 {
            id: self.rd.current(b)?,
        };
        self.rd.define(
            &mut self.body,
            dst,
            KernelInst::AddU64 {
                dst_rd: Reg64 { id: dst.id },
                lhs_rd,
                rhs_rd,
            },
        )
    }
    /// Unsigned 64-bit addition with a 64-bit immediate (`add.u64`).
    pub fn add_u64_imm(
        &mut self,
        dst: Reg<'k, Reg64>,
        a: Def<'k, Reg64>,
        imm64: u64,
    ) -> Result<Def<'k, Reg64>> {
        let lhs_rd = Reg64 {
            id: self.rd.current(a)?,
        };
        self.rd.define(
            &mut self.body,
            dst,
            KernelInst::AddU64Imm {
                dst_rd: Reg64 { id: dst.id },
                lhs_rd,
                imm64,
            },
        )
    }
    /// Load a 32-bit floating-point word from global memory (`ld.global.f32`).
    pub fn ld_global_f32(
        &mut self,
        dst: Reg<'k, RegF32>,
        addr: Def<'k, Reg64>,
    ) -> Result<Def<'k, RegF32>> {
        let addr_rd = Reg64 {
            id: self.rd.current(addr)?,
        };
        self.f.define(
            &mut self.body,
            dst,
            KernelInst::LdGlobalF32 {
                dst_f: RegF32 { id: dst.id },
                addr_rd,
            },
        )
    }
    /// Store a 32-bit floating-point word to global memory (`st.global.f32`).
    pub fn st_global_f32(&mut self, addr: Def<'k, Reg64>, value: Def<'k, RegF32>) -> Result<()> {
        let addr_rd = Reg64 {
            id: self.rd.current(addr)?,
        };
        let val_f = RegF32 {
            id: self.f.current(value)?,
        };
        append(&mut self.body, KernelInst::StGlobalF32 { addr_rd, val_f })?;
        Ok(())
    }
    /// Load a BF16 word at a global byte address and widen it to F32.
    /// The pair defines one observable result.
    ///
    /// ```compile_fail
    /// use verikernel::{Def, Kernel, Reg64};
    /// fn foreign<'a, 'b>(k: &mut Kernel<'a>, addr: Def<'b, Reg64>) -> verikernel::Result<()> {
    ///     let dst = k.f32()?;
    ///     k.ld_global_bf16_to_f32(dst, addr)?;
    ///     Ok(())
    /// }
    /// ```
    pub fn ld_global_bf16_to_f32(
        &mut self,
        dst: Reg<'k, RegF32>,
        addr: Def<'k, Reg64>,
    ) -> Result<Def<'k, RegF32>> {
        let addr_rd = Reg64 {
            id: self.rd.current(addr)?,
        };
        let result = self.f.define(
            &mut self.body,
            dst,
            KernelInst::LdGlobalBf16ToF32 {
                dst_f: RegF32 { id: dst.id },
                tmp_h: BF16_SCRATCH,
                addr_rd,
            },
        )?;
        self.body.uses_bf16_scratch = true;
        Ok(result)
    }
    /// Round an F32 value to BF16 with `cvt.rn.bf16.f32` and store the
    /// resulting word at a global byte address.
    ///
    /// ```compile_fail,E0308
    /// use verikernel::{Def, Kernel, Reg64, RegF32};
    /// fn reversed<'k>(k: &mut Kernel<'k>, addr: Def<'k, Reg64>, value: Def<'k, RegF32>) {
    ///     k.st_global_f32_as_bf16(value, addr).unwrap();
    /// }
    /// ```
    pub fn st_global_f32_as_bf16(
        &mut self,
        addr: Def<'k, Reg64>,
        value: Def<'k, RegF32>,
    ) -> Result<()> {
        let addr_rd = Reg64 {
            id: self.rd.current(addr)?,
        };
        let val_f = self.float_reg(value)?;
        append(
            &mut self.body,
            KernelInst::StGlobalF32AsBf16 {
                addr_rd,
                tmp_h: BF16_SCRATCH,
                val_f,
            },
        )?;
        self.body.uses_bf16_scratch = true;
        Ok(())
    }
    /// Copy or materialize a 32-bit floating-point value (`mov.f32`).
    pub fn mov_f32(
        &mut self,
        dst: Reg<'k, RegF32>,
        src: impl Into<Source<'k, RegF32>>,
    ) -> Result<Def<'k, RegF32>> {
        let src_f32 = self.single(src.into())?;
        self.f.define(
            &mut self.body,
            dst,
            KernelInst::MovF32 {
                dst_f: RegF32 { id: dst.id },
                src_f32,
            },
        )
    }
    /// Select one F32 source using the current predicate. Both sources must
    /// be live, even if one will not be selected on any lane.
    pub fn selp_f32(
        &mut self,
        dst: Reg<'k, RegF32>,
        when_true: impl Into<Source<'k, RegF32>>,
        when_false: Def<'k, RegF32>,
        condition: Def<'k, Pred>,
    ) -> Result<Def<'k, RegF32>> {
        let pred = Pred {
            id: self.p.current(condition)?,
        };
        let a_f32 = self.single(when_true.into())?;
        let b_f = RegF32 {
            id: self.f.current(when_false)?,
        };
        self.f.define(
            &mut self.body,
            dst,
            KernelInst::SelpF32 {
                dst_f: RegF32 { id: dst.id },
                a_f32,
                b_f,
                pred,
            },
        )
    }
    fn combined_smem_limit(
        &self,
        static_bytes: u32,
        dynamic_bytes: u32,
        extern_align: u32,
    ) -> Result<u32> {
        let cap = arch_max_smem_bytes(self.launch.target_arch);
        if dynamic_bytes == 0 {
            if static_bytes > cap {
                return Err(Error::Capacity);
            }
            return Ok(static_bytes);
        }
        let aligned_static = static_bytes
            .checked_next_multiple_of(extern_align)
            .ok_or(Error::Capacity)?;
        let total = aligned_static
            .checked_add(dynamic_bytes)
            .filter(|&total| total <= cap)
            .ok_or(Error::Capacity)?;
        Ok(total)
    }

    fn check_static_shared_pair(&self, bytes: u32, align: u32) -> Result<()> {
        if self.body.scope != 0 {
            return Err(Error::NestedSharedDeclaration);
        }
        if bytes == 0 {
            return Err(Error::EmptySharedRegion);
        }
        if !pipeline::is_valid_shared_align(align) {
            return Err(Error::InvalidSharedAlignment(align));
        }
        let first = self
            .launch
            .static_smem_bytes
            .checked_next_multiple_of(align)
            .and_then(|start| start.checked_add(bytes))
            .ok_or(Error::Capacity)?;
        let second = first
            .checked_next_multiple_of(align)
            .and_then(|start| start.checked_add(bytes))
            .filter(|&end| end <= 48 * 1024)
            .ok_or(Error::Capacity)?;
        self.combined_smem_limit(second, self.launch.dynamic_smem_bytes, self.extern_align)?;
        Ok(())
    }

    /// Declare a static `.shared .align 16 .b8` array at kernel scope only.
    /// Visible in all subsequent bodies. The aligned footprint, including
    /// inter-array padding, must fit the 48 KiB static (non-opt-in) budget.
    pub fn shared_b8(&mut self, bytes: u32) -> Result<SharedB8<'k>> {
        self.shared_b8_aligned(bytes, 16)
    }

    /// Declare a static `.shared .align <align_bytes> .b8` array at kernel
    /// scope only, where `align_bytes` is a power of two in `16..=1024`.
    pub fn shared_b8_aligned(&mut self, bytes: u32, align_bytes: u32) -> Result<SharedB8<'k>> {
        if self.body.scope != 0 {
            return Err(Error::NestedSharedDeclaration);
        }
        if bytes == 0 {
            return Err(Error::EmptySharedRegion);
        }
        if !pipeline::is_valid_shared_align(align_bytes) {
            return Err(Error::InvalidSharedAlignment(align_bytes));
        }
        let end = self
            .launch
            .static_smem_bytes
            .checked_next_multiple_of(align_bytes)
            .and_then(|start| start.checked_add(bytes))
            .filter(|&end| end <= 48 * 1024)
            .ok_or(Error::Capacity)?;
        let max_limit =
            self.combined_smem_limit(end, self.launch.dynamic_smem_bytes, self.extern_align)?;
        let id = self.launch.shared_regions.len() as u32;
        let mut name = format!("smem_{id}");
        while self.symbol_in_use(name.as_bytes()) {
            name.push('_');
        }
        let launch = &mut self.launch;
        launch.shared_regions.push(CoreSharedDecl {
            region_id: id,
            name: name.into_bytes(),
            align_bytes,
            elem_bytes: 1,
            count: bytes,
            is_extern: false,
            elem_kind: SharedElemKind::B8,
        });
        launch.static_smem_bytes = end;
        launch.max_smem_limit = max_limit;
        Ok(SharedB8 {
            id,
            owner: PhantomData,
        })
    }

    /// Declare the single `.extern .shared .align <align_bytes> .b8` dynamic
    /// shared-memory region at kernel scope (`> 48 KiB` opt-in capacity up to
    /// the target hardware limit). A second extern declaration is rejected
    /// because PTX aliases multiple `.extern .shared` symbols at offset 0.
    pub fn extern_shared_b8(&mut self, bytes: u32, align_bytes: u32) -> Result<SharedB8<'k>> {
        if self.body.scope != 0 {
            return Err(Error::NestedSharedDeclaration);
        }
        if self.has_extern_shared {
            return Err(Error::DuplicateExternShared);
        }
        if bytes == 0 {
            return Err(Error::EmptySharedRegion);
        }
        if !pipeline::is_valid_shared_align(align_bytes) {
            return Err(Error::InvalidSharedAlignment(align_bytes));
        }
        let dynamic_bytes = if self.launch.dynamic_smem_bytes == 0 {
            bytes
        } else if bytes <= self.launch.dynamic_smem_bytes {
            self.launch.dynamic_smem_bytes
        } else {
            return Err(Error::Capacity);
        };
        let max_limit =
            self.combined_smem_limit(self.launch.static_smem_bytes, dynamic_bytes, align_bytes)?;
        let id = self.launch.shared_regions.len() as u32;
        let mut name = format!("smem_{id}");
        while self.symbol_in_use(name.as_bytes()) {
            name.push('_');
        }
        let launch = &mut self.launch;
        launch.shared_regions.push(CoreSharedDecl {
            region_id: id,
            name: name.into_bytes(),
            align_bytes,
            elem_bytes: 1,
            count: bytes,
            is_extern: true,
            elem_kind: SharedElemKind::B8,
        });
        launch.dynamic_smem_bytes = dynamic_bytes;
        launch.max_smem_limit = max_limit;
        self.has_extern_shared = true;
        self.extern_align = align_bytes;
        Ok(SharedB8 {
            id,
            owner: PhantomData,
        })
    }

    /// Declare a single `.extern .shared` dynamic byte arena and return a
    /// lifetime-branded sub-allocator for disjoint aligned tiles.
    pub fn shared_arena(&mut self, bytes: u32, align_bytes: u32) -> Result<SharedArena<'k>> {
        let region = self.extern_shared_b8(bytes, align_bytes)?;
        Ok(SharedArena::new(region, bytes, align_bytes))
    }

    /// Compute a canonical swizzled CTA shared-memory address for `(row, col_bytes)`.
    pub fn swizzled_smem_addr(
        &mut self,
        dst: Reg<'k, Reg32>,
        base: Def<'k, Reg32>,
        row: Def<'k, Reg32>,
        col_bytes: Def<'k, Reg32>,
        row_bytes: u32,
        swizzle: SwizzleKind,
    ) -> Result<Def<'k, Reg32>> {
        let (pitch, mask) = match swizzle {
            SwizzleKind::Linear if row_bytes > 0 && row_bytes.is_multiple_of(16) => {
                (row_bytes, 0u32)
            }
            SwizzleKind::Pad16B if row_bytes > 0 && row_bytes.is_multiple_of(64) => {
                (row_bytes.checked_add(16).ok_or(Error::Capacity)?, 0u32)
            }
            SwizzleKind::Xor32B if row_bytes > 0 && row_bytes.is_multiple_of(32) => {
                (row_bytes, 1u32)
            }
            SwizzleKind::Xor64B if row_bytes > 0 && row_bytes.is_multiple_of(64) => {
                (row_bytes, 3u32)
            }
            SwizzleKind::Xor128B if row_bytes > 0 && row_bytes.is_multiple_of(128) => {
                (row_bytes, 7u32)
            }
            _ => return Err(Error::InvalidSwizzleStride(row_bytes)),
        };
        self.word_reg(base)?;
        self.word_reg(row)?;
        self.word_reg(col_bytes)?;
        self.r.writable(dst, &self.body)?;
        let lin_r = self.r()?;
        let off = self.mad_lo_u32(lin_r, row, pitch, col_bytes)?;
        if mask == 0 {
            return self.add_u32(dst, base, off);
        }
        let swz_r = self.r()?;
        let atom = self.shr_u32(swz_r, off, 7)?;
        let bits = self.and_b32(swz_r, atom, mask)?;
        let swz = self.shl_b32(swz_r, bits, 4)?;
        let swz_off = self.xor_b32(lin_r, off, swz)?;
        self.add_u32(dst, base, swz_off)
    }

    /// Materialize the region's shared address in a 32-bit register.
    pub fn smem_base(
        &mut self,
        dst: Reg<'k, Reg32>,
        region: SharedB8<'k>,
    ) -> Result<Def<'k, Reg32>> {
        self.r.define(
            &mut self.body,
            dst,
            KernelInst::SmemBase {
                dst_r: Reg32 { id: dst.id },
                region_id: region.id,
            },
        )
    }

    fn float_reg(&self, src: Def<'k, RegF32>) -> Result<RegF32> {
        Ok(RegF32 {
            id: self.f.current(src)?,
        })
    }

    fn words4(&self, [a, b, c, d]: [Def<'k, Reg32>; 4]) -> Result<[Reg32; 4]> {
        Ok([
            self.word_reg(a)?,
            self.word_reg(b)?,
            self.word_reg(c)?,
            self.word_reg(d)?,
        ])
    }

    /// Pack two F32 definitions into BF16 halves, high operand first.
    ///
    /// ```compile_fail
    /// use verikernel::{Def, Kernel, RegF32};
    /// fn foreign<'a, 'b>(k: &mut Kernel<'a>, value: Def<'b, RegF32>) -> verikernel::Result<()> {
    ///     let dst = k.r()?;
    ///     k.cvt_rn_bf16x2_f32(dst, value, value)?;
    ///     Ok(())
    /// }
    /// ```
    pub fn cvt_rn_bf16x2_f32(
        &mut self,
        dst: Reg<'k, Reg32>,
        hi: Def<'k, RegF32>,
        lo: Def<'k, RegF32>,
    ) -> Result<Def<'k, Reg32>> {
        let hi_f = self.float_reg(hi)?;
        let lo_f = self.float_reg(lo)?;
        self.r.define(
            &mut self.body,
            dst,
            KernelInst::CvtRnBf16x2F32 {
                dst_r: Reg32 { id: dst.id },
                hi_f,
                lo_f,
            },
        )
    }

    /// Store four m8n8 B16 matrices to shared memory, optionally transposed.
    pub fn stmatrix_x4_b16(
        &mut self,
        addr: Def<'k, Reg32>,
        vals: [Def<'k, Reg32>; 4],
        trans: bool,
    ) -> Result<()> {
        let addr_r = self.word_reg(addr)?;
        let vals_r4 = self.words4(vals)?;
        append(
            &mut self.body,
            KernelInst::StMatrixX4B16 {
                addr_r,
                vals_r4,
                trans,
            },
        )?;
        Ok(())
    }

    /// Load four m8n8 B16 matrices in destination order, optionally transposed.
    /// The address may alias one of the four distinct destinations.
    pub fn ldmatrix_x4_b16(
        &mut self,
        dst: [Reg<'k, Reg32>; 4],
        addr: Def<'k, Reg32>,
        trans: bool,
    ) -> Result<[Def<'k, Reg32>; 4]> {
        let addr_r = self.word_reg(addr)?;
        self.r
            .define_many(&mut self.body, dst, |dst| KernelInst::LdMatrixX4B16 {
                dst_r4: dst.map(|reg| Reg32 { id: reg.id }),
                addr_r,
                trans,
            })
    }

    /// Append `bar.sync 0` without checking CTA participation.
    pub fn bar_sync(&mut self) -> Result<()> {
        append(&mut self.body, KernelInst::BarSync)?;
        Ok(())
    }

    /// Compute D = A × B + C with packed BF16 inputs and F32 accumulators.
    /// All sources precede writes, so C may overlap the four distinct D
    /// registers in any order. Returns definitions in D order.
    pub fn mma_sync_bf16_m16n8k16(
        &mut self,
        dst: [Reg<'k, RegF32>; 4],
        a: [Def<'k, Reg32>; 4],
        b: [Def<'k, Reg32>; 2],
        c: [Def<'k, RegF32>; 4],
    ) -> Result<[Def<'k, RegF32>; 4]> {
        let a_r4 = self.words4(a)?;
        let b_r2 = [self.word_reg(b[0])?, self.word_reg(b[1])?];
        let [p, q, r, s] = c.map(|v| self.float_reg(v));
        let c_f4 = [p?, q?, r?, s?];
        self.f
            .define_many(&mut self.body, dst, |dst| KernelInst::MmaSyncBf16M16N8K16 {
                d_f4: dst.map(|reg| RegF32 { id: reg.id }),
                a_r4,
                b_r2,
                c_f4,
            })
    }

    /// Order shared CTA accesses across the generic and asynchronous proxies.
    pub fn fence_proxy_async_shared_cta(&mut self) -> Result<()> {
        append(&mut self.body, KernelInst::FenceProxyAsyncSharedCta)?;
        Ok(())
    }

    fn require_wgmma(&self) -> Result<()> {
        match self.launch.target_arch {
            TargetArch::Sm90a => Ok(()),
            target => Err(Error::UnsupportedWgmmaTarget(target)),
        }
    }

    fn setmaxnreg(&mut self, regs: u32, is_inc: bool) -> Result<()> {
        if !matches!(
            self.launch.target_arch,
            TargetArch::Sm90a | TargetArch::Sm120a
        ) {
            return Err(Error::UnsupportedSetMaxNRegTarget(self.launch.target_arch));
        }
        if !(24..=256).contains(&regs) || !regs.is_multiple_of(8) {
            return Err(Error::InvalidMaxNReg(regs));
        }
        append(&mut self.body, KernelInst::SetMaxNReg { regs, is_inc })?;
        Ok(())
    }

    /// Increase per-thread register allocation for consumer warpgroups
    /// (`setmaxnreg.inc.sync.aligned.u32`). Requires `Sm90a` or `Sm120a`.
    pub fn setmaxnreg_inc(&mut self, regs: u32) -> Result<()> {
        self.setmaxnreg(regs, true)
    }

    /// Decrease per-thread register allocation for producer warpgroups
    /// (`setmaxnreg.dec.sync.aligned.u32`). Requires `Sm90a` or `Sm120a`.
    pub fn setmaxnreg_dec(&mut self, regs: u32) -> Result<()> {
        self.setmaxnreg(regs, false)
    }

    /// Encode a canonical 64-bit Hopper WGMMA shared-memory matrix descriptor
    /// from CTA shared address `smem_addr` and `swizzle` (`Linear`, `Xor32B`,
    /// `Xor64B`, `Xor128B`).
    pub fn gmma_smem_desc(
        &mut self,
        dst: Reg<'k, Reg64>,
        smem_addr: Def<'k, Reg32>,
        swizzle: SwizzleKind,
    ) -> Result<Def<'k, Reg64>> {
        self.require_wgmma()?;
        let upper = match swizzle {
            SwizzleKind::Linear => (8u64 << 16) | (16u64 << 32),
            SwizzleKind::Xor128B => (1u64 << 16) | (64u64 << 32) | (1u64 << 62),
            SwizzleKind::Xor64B => (1u64 << 16) | (32u64 << 32) | (2u64 << 62),
            SwizzleKind::Xor32B => (1u64 << 16) | (16u64 << 32) | (3u64 << 62),
            SwizzleKind::Pad16B => return Err(Error::UnsupportedWgmmaSwizzle(swizzle)),
        };
        self.word_reg(smem_addr)?;
        self.rd.writable(dst, &self.body)?;
        let tmp = self.r()?;
        let sh = self.shr_u32(tmp, smem_addr, 4)?;
        let lo = self.and_b32(tmp, sh, 0x3fff)?;
        let wide = self.cvt_u64_u32(dst, lo)?;
        self.or_b64_imm(dst, wide, upper)
    }

    /// Advance a 64-bit Hopper WGMMA descriptor start address by `byte_delta`
    /// bytes (must be a multiple of 16 bytes).
    pub fn gmma_desc_add_byte_offset(
        &mut self,
        dst: Reg<'k, Reg64>,
        desc: Def<'k, Reg64>,
        byte_delta: u32,
    ) -> Result<Def<'k, Reg64>> {
        self.require_wgmma()?;
        if !byte_delta.is_multiple_of(16) {
            return Err(Error::UnalignedDescriptorOffset(byte_delta));
        }
        self.add_u64_imm(dst, desc, u64::from(byte_delta >> 4))
    }

    /// Order prior register accesses before subsequent WGMMA accesses.
    pub fn wgmma_fence(&mut self) -> Result<()> {
        self.require_wgmma()?;
        append(&mut self.body, KernelInst::WgmmaFence)?;
        Ok(())
    }

    /// Commit prior uncommitted WGMMA operations, without waiting for completion.
    pub fn wgmma_commit_group(&mut self) -> Result<()> {
        self.require_wgmma()?;
        append(&mut self.body, KernelInst::WgmmaCommitGroup)?;
        Ok(())
    }

    /// Wait until at most `max_pending` (0 through 7) committed groups remain.
    /// Construction does not track outstanding operations or prove readiness.
    pub fn wgmma_wait_group(&mut self, max_pending: u32) -> Result<()> {
        self.require_wgmma()?;
        if max_pending > WGMMA_MAX_PENDING {
            return Err(Error::InvalidWgmmaPending(max_pending));
        }
        append(&mut self.body, KernelInst::WgmmaWaitGroup { max_pending })?;
        Ok(())
    }

    fn wgmma<const D: usize>(
        &mut self,
        acc: WgmmaAcc<'k, D>,
        issue: impl FnOnce(Arc<Vec<RegF32>>, u32, bool) -> KernelInst,
    ) -> Result<[Def<'k, RegF32>; D]> {
        self.require_wgmma()?;
        let n_dim = u32::try_from(D.saturating_mul(2))
            .ok()
            .filter(|&n| wgmma_bf16_shape(n, D))
            .ok_or(Error::InvalidWgmmaSlots(D))?;
        let (dst, scale_d) = match acc {
            WgmmaAcc::New(regs) => (regs, false),
            WgmmaAcc::InPlace(values) => {
                for &value in &values {
                    self.f.current(value)?;
                }
                (values.map(Def::reg), true)
            }
        };
        self.f.define_many(&mut self.body, dst, |dst| {
            let d_regs = dst.iter().map(|reg| RegF32 { id: reg.id }).collect();
            issue(Arc::new(d_regs), n_dim, scale_d)
        })
    }

    /// Issue BF16 `m64nNk16` with shared descriptors for A and B.
    /// Returned definitions name issued results in D order, not completion.
    /// Construction does not check descriptor contents or warpgroup participation.
    pub fn wgmma_mma_async_ss_bf16<const D: usize>(
        &mut self,
        acc: WgmmaAcc<'k, D>,
        desc_a: Def<'k, Reg64>,
        desc_b: Def<'k, Reg64>,
        trans_a: bool,
        trans_b: bool,
    ) -> Result<[Def<'k, RegF32>; D]> {
        let desc_a = Reg64 {
            id: self.rd.current(desc_a)?,
        };
        let desc_b = Reg64 {
            id: self.rd.current(desc_b)?,
        };
        self.wgmma(acc, |d_regs, n_dim, scale_d| {
            KernelInst::WgmmaMmaAsyncSsBf16 {
                d_regs,
                desc_a,
                desc_b,
                n_dim,
                scale_d,
                trans_a,
                trans_b,
            }
        })
    }

    /// Issue BF16 `m64nNk16` with four packed A words and a shared B descriptor.
    /// Only B can be transposed. Returned definitions name issued results in D
    /// order; they do not establish that A or D is ready for other accesses.
    pub fn wgmma_mma_async_rs_bf16<const D: usize>(
        &mut self,
        acc: WgmmaAcc<'k, D>,
        a: [Def<'k, Reg32>; 4],
        desc_b: Def<'k, Reg64>,
        trans_b: bool,
    ) -> Result<[Def<'k, RegF32>; D]> {
        let a_r4 = self.words4(a)?;
        let desc_b = Reg64 {
            id: self.rd.current(desc_b)?,
        };
        self.wgmma(acc, |d_regs, n_dim, scale_d| {
            KernelInst::WgmmaMmaAsyncRsBf16 {
                d_regs,
                a_r4,
                desc_b,
                n_dim,
                scale_d,
                trans_b,
            }
        })
    }

    /// Shuffle F32 bits from lane `lane_id ^ offset` with all 32 lanes named.
    /// The offset must be in `0..32`. Construction does not check participation.
    pub fn shfl_bfly_f32(
        &mut self,
        dst: Reg<'k, RegF32>,
        src: Def<'k, RegF32>,
        offset: u32,
    ) -> Result<Def<'k, RegF32>> {
        if offset >= 32 {
            return Err(Error::InvalidShuffleOffset(offset));
        }
        let src_f = self.float_reg(src)?;
        self.f.define(
            &mut self.body,
            dst,
            KernelInst::ShflSyncBflyF32 {
                dst_f: RegF32 { id: dst.id },
                src_f,
                offset,
                clamp: 31,
                membermask: u32::MAX,
            },
        )
    }
    /// Compute `max.f32` from two live registers. Either may also be `dst`.
    ///
    /// ```compile_fail,E0308
    /// use verikernel::{Def, Kernel, RegF32};
    /// fn immediate<'k>(k: &mut Kernel<'k>, x: Def<'k, RegF32>) {
    ///     k.max_f32(x.reg(), x, 0).unwrap();
    /// }
    /// ```
    pub fn max_f32(
        &mut self,
        dst: Reg<'k, RegF32>,
        lhs: Def<'k, RegF32>,
        rhs: Def<'k, RegF32>,
    ) -> Result<Def<'k, RegF32>> {
        let lhs_f = self.float_reg(lhs)?;
        let rhs_f = self.float_reg(rhs)?;
        self.f.define(
            &mut self.body,
            dst,
            KernelInst::MaxF32 {
                dst_f: RegF32 { id: dst.id },
                lhs_f,
                rhs_f,
            },
        )
    }
    /// Approximate the base-two exponential with `ex2.approx.ftz.f32`.
    pub fn ex2_approx_ftz_f32(
        &mut self,
        dst: Reg<'k, RegF32>,
        src: Def<'k, RegF32>,
    ) -> Result<Def<'k, RegF32>> {
        let src_f = self.float_reg(src)?;
        self.f.define(
            &mut self.body,
            dst,
            KernelInst::Ex2ApproxF32 {
                dst_f: RegF32 { id: dst.id },
                src_f,
                ftz: true,
            },
        )
    }
    /// Approximate the reciprocal with `rcp.approx.ftz.f32`.
    pub fn rcp_approx_ftz_f32(
        &mut self,
        dst: Reg<'k, RegF32>,
        src: Def<'k, RegF32>,
    ) -> Result<Def<'k, RegF32>> {
        let src_f = self.float_reg(src)?;
        self.f.define(
            &mut self.body,
            dst,
            KernelInst::RcpApproxFtzF32 {
                dst_f: RegF32 { id: dst.id },
                src_f,
            },
        )
    }
    /// Fused multiply-add rounded to nearest-even (`fma.rn.f32`).
    pub fn fma_rn_f32(
        &mut self,
        dst: Reg<'k, RegF32>,
        a: Def<'k, RegF32>,
        b: Def<'k, RegF32>,
        c: Def<'k, RegF32>,
    ) -> Result<Def<'k, RegF32>> {
        let a_f = RegF32 {
            id: self.f.current(a)?,
        };
        let b_f = RegF32 {
            id: self.f.current(b)?,
        };
        let c_f = RegF32 {
            id: self.f.current(c)?,
        };
        self.f.define(
            &mut self.body,
            dst,
            KernelInst::FmaRnF32 {
                dst_f: RegF32 { id: dst.id },
                a_f,
                b_f,
                c_f,
            },
        )
    }
    /// Floating-point addition rounded to nearest-even (`add.rn.f32`).
    pub fn add_rn_f32(
        &mut self,
        dst: Reg<'k, RegF32>,
        a: Def<'k, RegF32>,
        b: impl Into<Source<'k, RegF32>>,
    ) -> Result<Def<'k, RegF32>> {
        let lhs_f = RegF32 {
            id: self.f.current(a)?,
        };
        let rhs_f32 = self.single(b.into())?;
        self.f.define(
            &mut self.body,
            dst,
            KernelInst::AddRnF32 {
                dst_f: RegF32 { id: dst.id },
                lhs_f,
                rhs_f32,
            },
        )
    }
    /// Floating-point subtraction rounded to nearest-even (`sub.rn.f32`).
    pub fn sub_rn_f32(
        &mut self,
        dst: Reg<'k, RegF32>,
        a: Def<'k, RegF32>,
        b: Def<'k, RegF32>,
    ) -> Result<Def<'k, RegF32>> {
        let lhs_f = RegF32 {
            id: self.f.current(a)?,
        };
        let rhs_f = RegF32 {
            id: self.f.current(b)?,
        };
        self.f.define(
            &mut self.body,
            dst,
            KernelInst::SubRnF32 {
                dst_f: RegF32 { id: dst.id },
                lhs_f,
                rhs_f,
            },
        )
    }
    /// Floating-point multiplication rounded to nearest-even (`mul.rn.f32`).
    pub fn mul_rn_f32(
        &mut self,
        dst: Reg<'k, RegF32>,
        a: Def<'k, RegF32>,
        b: impl Into<Source<'k, RegF32>>,
    ) -> Result<Def<'k, RegF32>> {
        let lhs_f = RegF32 {
            id: self.f.current(a)?,
        };
        let rhs_f32 = self.single(b.into())?;
        self.f.define(
            &mut self.body,
            dst,
            KernelInst::MulRnF32 {
                dst_f: RegF32 { id: dst.id },
                lhs_f,
                rhs_f32,
            },
        )
    }
}
