//! Ergonomic typed-ID Rust builders for constructing [`StepGraph`], [`OpDecl`],
//! [`ProgramDecl`], and [`CallDecl`] specifications with compile-time handle safety.

use crate::ir::{
    Access, BufId, BufferDecl, BufferKind, CallArg, CallDecl, CallId, CollectiveOp, DType,
    Diagnostic, DimExpr, GroupDecl, GroupId, KernelArg, LaunchAction, LaunchSpec, LocalIdx,
    LocalTempDecl, ModuleDecl, ModuleId, ModuleKind, OpDecl, OpId, OpParam, ParamIdx, ParamKind,
    ProgramDecl, ProgramId, ProgramKind, ResourceSlice, ScalarConst, StateDecl, StateId, StateKind,
    StateShardDecl, StepGraph, StepGraphIr, VarDecl, VarId, VerifyErrors, WeightOrigin, WhenRange,
};
use crate::verify::{VerifiedStepGraph, verify};

fn next_u32(len: usize) -> u32 {
    u32::try_from(len).unwrap_or(u32::MAX)
}

fn next_u16(len: usize) -> u16 {
    u16::try_from(len).unwrap_or(u16::MAX)
}

/// Ergonomic typed-ID builder for assembling [`StepGraph`] objects programmatically.
#[must_use]
#[derive(Clone, Debug, Default)]
pub struct StepBuilder {
    graph: StepGraphIr,
}

impl StepBuilder {
    /// Creates an empty [`StepBuilder`].
    pub fn new() -> Self {
        Self {
            graph: StepGraphIr::default(),
        }
    }

    /// Declares a dynamic runtime scalar dimension in `1..=max` and returns its [`VarId`].
    pub fn var(&mut self, name: impl Into<String>, max: u64) -> VarId {
        let id = VarId(next_u32(self.graph.vars.len()));
        self.graph.vars.push(VarDecl {
            name: name.into(),
            min: 1,
            max,
        });
        id
    }

    /// Declares a dynamic runtime scalar dimension in `0..=max` (permitting `0` for optional
    /// `when`-guarded subgraphs such as multimodal vision encoders) and returns its [`VarId`].
    pub fn var_from_zero(&mut self, name: impl Into<String>, max: u64) -> VarId {
        let id = VarId(next_u32(self.graph.vars.len()));
        self.graph.vars.push(VarDecl {
            name: name.into(),
            min: 0,
            max,
        });
        id
    }

    /// Declares an SPMD topology rank group and returns its [`GroupId`].
    pub fn group(&mut self, name: impl Into<String>, size: u32) -> GroupId {
        let id = GroupId(next_u32(self.graph.groups.len()));
        self.graph.groups.push(GroupDecl {
            name: name.into(),
            size,
        });
        id
    }

    fn push_buffer(
        &mut self,
        name: impl Into<String>,
        kind: BufferKind,
        dtype: DType,
        shape: impl IntoIterator<Item = impl Into<DimExpr>>,
        export: bool,
    ) -> BufId {
        let id = BufId(next_u32(self.graph.buffers.len()));
        self.graph.buffers.push(BufferDecl {
            name: name.into(),
            kind,
            dtype,
            shape: shape.into_iter().map(Into::into).collect(),
            export,
        });
        id
    }

    /// Marks a previously declared GPU buffer as exported (`export = true`) for peer access.
    pub fn export_buffer(&mut self, buf: BufId) {
        if let Some(decl) = self.graph.buffers.get_mut(buf.index()) {
            decl.export = true;
        }
    }

    /// Declares a read-only `Io(In)` step input buffer.
    pub fn input(
        &mut self,
        name: impl Into<String>,
        dtype: DType,
        shape: impl IntoIterator<Item = impl Into<DimExpr>>,
    ) -> BufId {
        self.push_buffer(name, BufferKind::Io(Access::In), dtype, shape, false)
    }

    /// Declares a write-only `Io(Out)` step output buffer.
    pub fn output(
        &mut self,
        name: impl Into<String>,
        dtype: DType,
        shape: impl IntoIterator<Item = impl Into<DimExpr>>,
    ) -> BufId {
        self.push_buffer(name, BufferKind::Io(Access::Out), dtype, shape, false)
    }

    /// Declares a read-write `Io(InOut)` step buffer.
    pub fn inout(
        &mut self,
        name: impl Into<String>,
        dtype: DType,
        shape: impl IntoIterator<Item = impl Into<DimExpr>>,
    ) -> BufId {
        self.push_buffer(name, BufferKind::Io(Access::InOut), dtype, shape, false)
    }

    /// Declares an externally loaded resident `Weight` buffer with static shape.
    pub fn weight(
        &mut self,
        name: impl Into<String>,
        dtype: DType,
        shape: impl IntoIterator<Item = u64>,
    ) -> BufId {
        self.push_buffer(
            name,
            BufferKind::Weight {
                origin: WeightOrigin::External,
            },
            dtype,
            shape.into_iter().map(DimExpr::Const),
            false,
        )
    }

    /// Declares an externally loaded, device-mapped (`UVA`) pinned host-memory `Weight` buffer
    /// with static shape (zero HBM footprint; readable via scalar kernel pointers only).
    pub fn host_weight(
        &mut self,
        name: impl Into<String>,
        dtype: DType,
        shape: impl IntoIterator<Item = u64>,
    ) -> BufId {
        self.push_buffer(
            name,
            BufferKind::Weight {
                origin: WeightOrigin::HostMapped,
            },
            dtype,
            shape.into_iter().map(DimExpr::Const),
            false,
        )
    }

    /// Declares a GPU-derived resident `Weight` buffer initialized by a `ProgramKind::Init` program.
    pub fn weight_derived(
        &mut self,
        name: impl Into<String>,
        dtype: DType,
        shape: impl IntoIterator<Item = u64>,
    ) -> BufId {
        self.push_buffer(
            name,
            BufferKind::Weight {
                origin: WeightOrigin::Derived,
            },
            dtype,
            shape.into_iter().map(DimExpr::Const),
            false,
        )
    }

    /// Declares a load-time temporary `Staging` checkpoint buffer (readable only in `Init`).
    pub fn staging(
        &mut self,
        name: impl Into<String>,
        dtype: DType,
        shape: impl IntoIterator<Item = u64>,
    ) -> BufId {
        self.push_buffer(
            name,
            BufferKind::Staging,
            dtype,
            shape.into_iter().map(DimExpr::Const),
            false,
        )
    }

    /// Declares a step-local `Workspace` scratch buffer eligible for shared-arena reuse.
    pub fn workspace(
        &mut self,
        name: impl Into<String>,
        dtype: DType,
        shape: impl IntoIterator<Item = impl Into<DimExpr>>,
    ) -> BufId {
        self.push_buffer(name, BufferKind::Workspace, dtype, shape, false)
    }

    /// Declares a persistent cross-step `Carry` buffer with static shape.
    pub fn carry(
        &mut self,
        name: impl Into<String>,
        dtype: DType,
        shape: impl IntoIterator<Item = u64>,
    ) -> BufId {
        self.push_buffer(
            name,
            BufferKind::Carry,
            dtype,
            shape.into_iter().map(DimExpr::Const),
            false,
        )
    }

    /// Declares a read-only multi-GPU `Peer` base-address table (`u64[group.size]`) targeting the
    /// exported unicast VMM buffer `target`.
    pub fn peer_table(&mut self, name: impl Into<String>, group: GroupId, target: BufId) -> BufId {
        let size = self.graph.group(group).map_or(1, |g| u64::from(g.size));
        self.push_buffer(
            name,
            BufferKind::Peer { group, target },
            DType::U64,
            [DimExpr::Const(size)],
            false,
        )
    }

    /// Declares a hardware NVSwitch `Multicast` VA alias (`cuMulticast*`) targeting the exported
    /// unicast VMM buffer `target` across topology `group`.
    pub fn multicast_buffer(
        &mut self,
        name: impl Into<String>,
        group: GroupId,
        target: BufId,
    ) -> BufId {
        let (dtype, shape) = self
            .graph
            .buf(target)
            .map_or((DType::U8, Vec::new()), |b| (b.dtype, b.shape.clone()));
        self.push_buffer(
            name,
            BufferKind::Multicast { group, target },
            dtype,
            shape,
            false,
        )
    }

    /// Declares an opaque dynamic persistent state pool (`Paged` or `PerSeq`).
    pub fn state(
        &mut self,
        name: impl Into<String>,
        kind: StateKind,
        export: bool,
        shard: Option<StateShardDecl>,
    ) -> StateId {
        let id = StateId(next_u32(self.graph.states.len()));
        self.graph.states.push(StateDecl {
            name: name.into(),
            kind,
            export,
            shard,
        });
        id
    }

    /// Declares a local non-exported, unsharded [`StateKind::Paged`] persistent state pool.
    pub fn paged_state(
        &mut self,
        name: impl Into<String>,
        bytes_per_token: u64,
        tokens_per_page: u32,
    ) -> StateId {
        self.state(
            name,
            StateKind::Paged {
                bytes_per_token,
                tokens_per_page,
            },
            false,
            None,
        )
    }

    /// Declares a local non-exported, unsharded [`StateKind::PerSeq`] persistent state pool.
    pub fn per_seq_state(&mut self, name: impl Into<String>, bytes_per_seq: u64) -> StateId {
        self.state(name, StateKind::PerSeq { bytes_per_seq }, false, None)
    }

    /// Computes the merged physical frame stride in bytes across all [`StateKind::Paged`] states
    /// declared so far (128 B plane alignment, 4096 B frame alignment).
    pub fn paged_frame_bytes(&self) -> Result<Option<u64>, Diagnostic> {
        self.graph.paged_frame_bytes()
    }

    /// Computes the merged physical frame stride in bytes across all [`StateKind::PerSeq`] states
    /// declared so far (128 B plane alignment, 4096 B frame alignment).
    pub fn per_seq_frame_bytes(&self) -> Result<Option<u64>, Diagnostic> {
        self.graph.per_seq_frame_bytes()
    }

    /// Declares a content-addressed `.cubin` or `.nv_fatbin` device module.
    pub fn module(
        &mut self,
        name: impl Into<String>,
        sha256: impl Into<String>,
        source: impl Into<String>,
        kind: ModuleKind,
        target_sm: impl Into<String>,
    ) -> ModuleId {
        let id = ModuleId(next_u32(self.graph.modules.len()));
        self.graph.modules.push(ModuleDecl {
            name: name.into(),
            sha256: sha256.into(),
            source: source.into(),
            kind,
            target_sm: target_sm.into(),
        });
        id
    }

    /// Declares a self-contained reusable op using an [`OpBuilder`] closure and returns its [`OpId`].
    pub fn op(&mut self, name: impl Into<String>, build: impl FnOnce(&mut OpBuilder)) -> OpId {
        let mut ob = OpBuilder::new(name.into());
        build(&mut ob);
        let id = OpId(next_u32(self.graph.ops.len()));
        self.graph.ops.push(ob.finish());
        id
    }

    /// Declares a load-time `ProgramKind::Init` program and returns its [`ProgramId`].
    pub fn init_program(
        &mut self,
        name: impl Into<String>,
        build: impl FnOnce(&mut ProgramBuilder),
    ) -> ProgramId {
        let mut pb = ProgramBuilder::new(name.into(), ProgramKind::Init);
        build(&mut pb);
        let id = ProgramId(next_u32(self.graph.programs.len()));
        self.graph.programs.push(pb.finish());
        id
    }

    /// Declares a per-step `ProgramKind::Step` program and returns its [`ProgramId`].
    pub fn step_program(
        &mut self,
        name: impl Into<String>,
        graph_capture: bool,
        build: impl FnOnce(&mut ProgramBuilder),
    ) -> ProgramId {
        let mut pb = ProgramBuilder::new(name.into(), ProgramKind::Step { graph_capture });
        build(&mut pb);
        let id = ProgramId(next_u32(self.graph.programs.len()));
        self.graph.programs.push(pb.finish());
        id
    }

    /// Returns the built unverified [`StepGraph`].
    pub fn build(self) -> StepGraph {
        StepGraph(self.graph)
    }

    /// Builds and runs exhaustive static verification, returning [`VerifiedStepGraph`].
    pub fn verify(self) -> Result<VerifiedStepGraph, VerifyErrors> {
        verify(self.build())
    }
}

/// Fluent builder for constructing a self-contained `OpDecl`.
#[must_use]
#[derive(Clone, Debug)]
pub struct OpBuilder {
    name: String,
    params: Vec<OpParam>,
    locals: Vec<LocalTempDecl>,
    launches: Vec<LaunchSpec>,
}

impl OpBuilder {
    fn new(name: String) -> Self {
        Self {
            name,
            params: Vec::new(),
            locals: Vec::new(),
            launches: Vec::new(),
        }
    }

    /// Adds a typed `Buffer` formal parameter and returns its [`ParamIdx`].
    pub fn buf(&mut self, name: impl Into<String>, dtype: DType, access: Access) -> ParamIdx {
        let idx = ParamIdx(next_u16(self.params.len()));
        self.params.push(OpParam {
            name: name.into(),
            kind: ParamKind::Buffer { dtype },
            access,
        });
        idx
    }

    /// Adds a `State` formal parameter and returns its [`ParamIdx`].
    pub fn state(&mut self, name: impl Into<String>, access: Access) -> ParamIdx {
        let idx = ParamIdx(next_u16(self.params.len()));
        self.params.push(OpParam {
            name: name.into(),
            kind: ParamKind::State,
            access,
        });
        idx
    }

    /// Adds an unsigned `Dim` formal parameter and returns its [`ParamIdx`].
    pub fn dim(&mut self, name: impl Into<String>) -> ParamIdx {
        let idx = ParamIdx(next_u16(self.params.len()));
        self.params.push(OpParam {
            name: name.into(),
            kind: ParamKind::Dim,
            access: Access::In,
        });
        idx
    }

    /// Adds a per-call typed scalar `Const` parameter and returns its [`ParamIdx`].
    pub fn scalar_const(&mut self, name: impl Into<String>, dtype: DType) -> ParamIdx {
        let idx = ParamIdx(next_u16(self.params.len()));
        self.params.push(OpParam {
            name: name.into(),
            kind: ParamKind::Const { dtype },
            access: Access::In,
        });
        idx
    }

    /// Declares an op-local temporary buffer unified into the shared workspace arena.
    pub fn local(
        &mut self,
        name: impl Into<String>,
        dtype: DType,
        shape: impl IntoIterator<Item = impl Into<DimExpr>>,
    ) -> LocalIdx {
        let idx = LocalIdx(next_u16(self.locals.len()));
        self.locals.push(LocalTempDecl {
            name: name.into(),
            dtype,
            shape: shape.into_iter().map(Into::into).collect(),
        });
        idx
    }

    /// Appends a bare CUDA kernel launch and returns a typed [`KernelLaunchBuilder`].
    pub fn kernel(
        &mut self,
        module: ModuleId,
        entry: impl Into<String>,
        grid: [DimExpr; 3],
        block: [u32; 3],
        args: Vec<KernelArg>,
    ) -> KernelLaunchBuilder<'_> {
        self.launches.push(LaunchSpec {
            when: None,
            action: LaunchAction::Kernel {
                module,
                entry: entry.into(),
                grid,
                block,
                shared_mem: DimExpr::Const(0),
                cluster: None,
                pdl: false,
                args,
            },
        });
        let last = self.launches.len() - 1;
        KernelLaunchBuilder(&mut self.launches[last])
    }

    /// Appends a 1D-grid/1D-block bare CUDA kernel launch (`grid = [gx, 1, 1]`, `block = [bx, 1, 1]`).
    pub fn kernel_1d(
        &mut self,
        module: ModuleId,
        entry: impl Into<String>,
        grid_x: impl Into<DimExpr>,
        block_x: u32,
        args: Vec<KernelArg>,
    ) -> KernelLaunchBuilder<'_> {
        self.kernel(
            module,
            entry,
            [grid_x.into(), DimExpr::Const(1), DimExpr::Const(1)],
            [block_x, 1, 1],
            args,
        )
    }

    /// Appends a structured cuBLASLt GEMM action (`D = op(A) @ op(B)`) and returns a typed
    /// [`GemmLaunchBuilder`].
    pub fn gemm(
        &mut self,
        a: ResourceSlice,
        b: ResourceSlice,
        d: ResourceSlice,
        m: impl Into<DimExpr>,
        n: impl Into<DimExpr>,
        k: impl Into<DimExpr>,
    ) -> GemmLaunchBuilder<'_> {
        self.launches.push(LaunchSpec {
            when: None,
            action: LaunchAction::Gemm {
                a,
                b,
                d,
                m: m.into(),
                n: n.into(),
                k: k.into(),
                trans_a: false,
                trans_b: false,
                accumulate: false,
                scale_a: None,
                scale_b: None,
                fast_accum: false,
            },
        });
        let last = self.launches.len() - 1;
        GemmLaunchBuilder(&mut self.launches[last])
    }

    /// Appends a structured cross-GPU collective action (`lane 0` enforced by verifier) and
    /// returns a typed [`CollectiveLaunchBuilder`].
    pub fn collective(
        &mut self,
        op: CollectiveOp,
        group: GroupId,
        src: ResourceSlice,
        dst: ResourceSlice,
        count: impl Into<DimExpr>,
    ) -> CollectiveLaunchBuilder<'_> {
        self.launches.push(LaunchSpec {
            when: None,
            action: LaunchAction::Collective {
                op,
                group,
                src,
                dst,
                count: count.into(),
            },
        });
        let last = self.launches.len() - 1;
        CollectiveLaunchBuilder(&mut self.launches[last])
    }

    /// Appends a point-to-point send to `peer` in `group` (`lane 0` enforced by verifier) and
    /// returns a typed [`CollectiveLaunchBuilder`].
    pub fn send(
        &mut self,
        group: GroupId,
        peer: u32,
        src: ResourceSlice,
        count: impl Into<DimExpr>,
    ) -> CollectiveLaunchBuilder<'_> {
        self.launches.push(LaunchSpec {
            when: None,
            action: LaunchAction::Send {
                group,
                peer,
                src,
                count: count.into(),
            },
        });
        let last = self.launches.len() - 1;
        CollectiveLaunchBuilder(&mut self.launches[last])
    }

    /// Appends a point-to-point receive from `peer` in `group` (`lane 0` enforced by verifier) and
    /// returns a typed [`CollectiveLaunchBuilder`].
    pub fn recv(
        &mut self,
        group: GroupId,
        peer: u32,
        dst: ResourceSlice,
        count: impl Into<DimExpr>,
    ) -> CollectiveLaunchBuilder<'_> {
        self.launches.push(LaunchSpec {
            when: None,
            action: LaunchAction::Recv {
                group,
                peer,
                dst,
                count: count.into(),
            },
        });
        let last = self.launches.len() - 1;
        CollectiveLaunchBuilder(&mut self.launches[last])
    }

    fn finish(self) -> OpDecl {
        OpDecl {
            name: self.name,
            params: self.params,
            locals: self.locals,
            launches: self.launches,
        }
    }
}

/// Typed configurator for a bare CUDA kernel `LaunchSpec` appended via [`OpBuilder::kernel`].
pub struct KernelLaunchBuilder<'a>(&'a mut LaunchSpec);

impl KernelLaunchBuilder<'_> {
    /// Attaches an inclusive `when` range on op `Dim` parameter `param`.
    pub fn when(&mut self, param: ParamIdx, min: u64, max: u64) -> &mut Self {
        self.0.when = Some(WhenRange { param, min, max });
        self
    }

    /// Configures dynamic shared memory bytes on this kernel launch.
    pub fn shared_mem(&mut self, bytes: impl Into<DimExpr>) -> &mut Self {
        if let LaunchAction::Kernel { shared_mem, .. } = &mut self.0.action {
            *shared_mem = bytes.into();
        }
        self
    }

    /// Configures thread-block cluster dimensions on this kernel launch.
    pub fn cluster(&mut self, dims: [u32; 3]) -> &mut Self {
        if let LaunchAction::Kernel { cluster, .. } = &mut self.0.action {
            *cluster = Some(dims);
        }
        self
    }

    /// Enables or disables Programmatic Dependent Launch (`pdl`) on this kernel launch.
    pub fn pdl(&mut self, enable: bool) -> &mut Self {
        if let LaunchAction::Kernel { pdl, .. } = &mut self.0.action {
            *pdl = enable;
        }
        self
    }
}

/// Typed configurator for a cuBLASLt GEMM `LaunchSpec` appended via [`OpBuilder::gemm`].
pub struct GemmLaunchBuilder<'a>(&'a mut LaunchSpec);

impl GemmLaunchBuilder<'_> {
    /// Attaches an inclusive `when` range on op `Dim` parameter `param`.
    pub fn when(&mut self, param: ParamIdx, min: u64, max: u64) -> &mut Self {
        self.0.when = Some(WhenRange { param, min, max });
        self
    }

    /// Enables or disables transposition of operand `A`.
    pub fn trans_a(&mut self, enable: bool) -> &mut Self {
        if let LaunchAction::Gemm { trans_a, .. } = &mut self.0.action {
            *trans_a = enable;
        }
        self
    }

    /// Enables or disables transposition of operand `B`.
    pub fn trans_b(&mut self, enable: bool) -> &mut Self {
        if let LaunchAction::Gemm { trans_b, .. } = &mut self.0.action {
            *trans_b = enable;
        }
        self
    }

    /// Enables or disables accumulation into output `D` (`D += op(A) @ op(B)`).
    pub fn accumulate(&mut self, enable: bool) -> &mut Self {
        if let LaunchAction::Gemm { accumulate, .. } = &mut self.0.action {
            *accumulate = enable;
        }
        self
    }

    /// Attaches an optional device `F32` scalar tensor scale for FP8 operand `A`.
    pub fn scale_a(&mut self, scale: ResourceSlice) -> &mut Self {
        if let LaunchAction::Gemm { scale_a, .. } = &mut self.0.action {
            *scale_a = Some(scale);
        }
        self
    }

    /// Attaches an optional device `F32` scalar tensor scale for FP8 operand `B`.
    pub fn scale_b(&mut self, scale: ResourceSlice) -> &mut Self {
        if let LaunchAction::Gemm { scale_b, .. } = &mut self.0.action {
            *scale_b = Some(scale);
        }
        self
    }

    /// Enables or disables Hopper FP8 fast accumulation (`CUBLASLT_MATMUL_DESC_FAST_ACCUM`).
    pub fn fast_accum(&mut self, enable: bool) -> &mut Self {
        if let LaunchAction::Gemm { fast_accum, .. } = &mut self.0.action {
            *fast_accum = enable;
        }
        self
    }
}

/// Typed configurator for a cross-GPU collective `LaunchSpec` appended via [`OpBuilder::collective`].
pub struct CollectiveLaunchBuilder<'a>(&'a mut LaunchSpec);

impl CollectiveLaunchBuilder<'_> {
    /// Attaches an inclusive `when` range on op `Dim` parameter `param`.
    pub fn when(&mut self, param: ParamIdx, min: u64, max: u64) -> &mut Self {
        self.0.when = Some(WhenRange { param, min, max });
        self
    }
}

impl LaunchSpec {
    /// Attaches an inclusive `when` range on op `Dim` parameter `param`.
    pub fn with_when(&mut self, param: ParamIdx, min: u64, max: u64) -> &mut Self {
        self.when = Some(WhenRange { param, min, max });
        self
    }
}

/// Fluent builder for constructing a `ProgramDecl`'s call DAG.
#[must_use]
#[derive(Clone, Debug)]
pub struct ProgramBuilder {
    name: String,
    kind: ProgramKind,
    calls: Vec<CallDecl>,
    next_call_id: u32,
}

impl ProgramBuilder {
    fn new(name: String, kind: ProgramKind) -> Self {
        Self {
            name,
            kind,
            calls: Vec::new(),
            next_call_id: 0,
        }
    }

    /// Returns the number of calls appended so far.
    #[must_use]
    pub fn len(&self) -> usize {
        self.calls.len()
    }

    /// Returns `true` when no calls have been appended yet.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.calls.is_empty()
    }

    /// Appends one op invocation configured via [`CallBuilder`] and returns its stable [`CallId`].
    pub fn call(&mut self, op: OpId, build: impl FnOnce(&mut CallBuilder)) -> CallId {
        let id = CallId(self.next_call_id);
        self.next_call_id += 1;
        let mut cb = CallBuilder::new(id, op);
        build(&mut cb);
        self.calls.push(cb.finish());
        id
    }

    fn finish(self) -> ProgramDecl {
        ProgramDecl {
            name: self.name,
            kind: self.kind,
            calls: self.calls,
        }
    }
}

/// Fluent builder for one `CallDecl`.
#[must_use]
#[derive(Clone, Debug)]
pub struct CallBuilder {
    id: CallId,
    op: OpId,
    args: Vec<CallArg>,
    lane: u32,
    after: Vec<CallId>,
}

impl CallBuilder {
    fn new(id: CallId, op: OpId) -> Self {
        Self {
            id,
            op,
            args: Vec::new(),
            lane: 0,
            after: Vec::new(),
        }
    }

    /// Appends a zero-offset buffer argument.
    pub fn buf(&mut self, buf: BufId) -> &mut Self {
        self.args.push(CallArg::buf(buf));
        self
    }

    /// Appends a byte-offset buffer argument.
    pub fn buf_at(&mut self, buf: BufId, byte_offset: impl Into<DimExpr>) -> &mut Self {
        self.args.push(CallArg::Buffer {
            buf,
            byte_offset: byte_offset.into(),
        });
        self
    }

    /// Appends a zero-offset persistent state pool argument.
    pub fn state(&mut self, state: StateId) -> &mut Self {
        self.args.push(CallArg::state(state));
        self
    }

    /// Appends a byte-offset persistent state pool argument.
    pub fn state_at(&mut self, state: StateId, byte_offset: impl Into<DimExpr>) -> &mut Self {
        self.args.push(CallArg::State {
            state,
            byte_offset: byte_offset.into(),
        });
        self
    }

    /// Appends a `Dim` argument.
    pub fn dim(&mut self, expr: impl Into<DimExpr>) -> &mut Self {
        self.args.push(CallArg::Dim(expr.into()));
        self
    }

    /// Appends a typed scalar constant argument.
    pub fn scalar_const(&mut self, val: ScalarConst) -> &mut Self {
        self.args.push(CallArg::Const(val));
        self
    }

    /// Appends an `f32` constant argument.
    pub fn const_f32(&mut self, val: f32) -> &mut Self {
        self.scalar_const(ScalarConst::f32(val))
    }

    /// Sets the concurrency lane for this call (default `0`).
    pub fn lane(&mut self, lane: u32) -> &mut Self {
        self.lane = lane;
        self
    }

    /// Adds explicit cross-lane happens-before dependencies on earlier [`CallId`]s.
    pub fn after(&mut self, deps: impl IntoIterator<Item = CallId>) -> &mut Self {
        self.after.extend(deps);
        self
    }

    fn finish(self) -> CallDecl {
        CallDecl {
            id: self.id,
            op: self.op,
            args: self.args,
            lane: self.lane,
            after: self.after,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::workspace_plan::plan_workspace_reuse;

    #[test]
    fn typed_id_builder_constructs_and_verifies_multi_lane_graph_with_shared_locals() {
        let sha = "c".repeat(64);
        let mut g = StepBuilder::new();
        let n = g.var("n", 32);
        let tp = g.group("tp", 2);
        let in_a = g.input("in_a", DType::F32, [DimExpr::var(n), DimExpr::Const(4)]);
        let src_w = g.staging("src_w", DType::F32, [16]);
        let derived_w = g.weight_derived("derived_w", DType::F32, [16]);
        let once_w = g.weight_derived("once_w", DType::F32, [16]);
        let carry_buf = g.carry("carry_state", DType::F32, [64]);
        let ws_a = g.workspace("ws_a", DType::F32, [DimExpr::var(n), DimExpr::Const(4)]);
        let ws_b = g.workspace("ws_b", DType::F32, [DimExpr::var(n), DimExpr::Const(4)]);
        let out_y = g.output("out_y", DType::F32, [DimExpr::var(n), DimExpr::Const(4)]);
        let st_kv = g.state(
            "st_kv",
            StateKind::Paged {
                bytes_per_token: 64,
                tokens_per_page: 2,
            },
            false,
            Some(StateShardDecl::ByHeads {
                group: tp,
                segments: 2,
            }),
        );
        let m0 = g.module("main_mod", sha, "main.cubin", ModuleKind::Cubin, "sm_120");

        let init_w = g.op("init_w", |op| {
            let dst = op.buf("dst", DType::F32, Access::Out);
            op.kernel_1d(m0, "k_init", 1u64, 64, vec![KernelArg::param(dst)]);
        });
        let derive_w = g.op("derive_w", |op| {
            let src = op.buf("src", DType::F32, Access::In);
            let dst = op.buf("dst", DType::F32, Access::Out);
            op.kernel_1d(
                m0,
                "k_derive",
                1u64,
                64,
                vec![KernelArg::param(src), KernelArg::param(dst)],
            );
        });
        let branch_op = g.op("branch_op", |op| {
            let x = op.buf("x", DType::F32, Access::In);
            let w = op.buf("w", DType::F32, Access::In);
            let st = op.state("st", Access::InOut);
            let y = op.buf("y", DType::F32, Access::Out);
            let count = op.dim("count");
            let scale = op.scalar_const("scale", DType::F32);
            let tmp = op.local(
                "tmp",
                DType::F32,
                [DimExpr::param(count), DimExpr::Const(4)],
            );
            op.kernel_1d(
                m0,
                "k_branch",
                count,
                64,
                vec![
                    KernelArg::param(x),
                    KernelArg::param(w),
                    KernelArg::param(st),
                    KernelArg::local(tmp),
                    KernelArg::param(y),
                    KernelArg::dim_u32(count),
                    KernelArg::ParamConst(scale),
                ],
            );
        });
        let merge_op = g.op("merge_op", |op| {
            let a = op.buf("a", DType::F32, Access::In);
            let b = op.buf("b", DType::F32, Access::In);
            let carry = op.buf("carry", DType::F32, Access::InOut);
            let out = op.buf("out", DType::F32, Access::Out);
            let count = op.dim("count");
            op.kernel_1d(
                m0,
                "k_merge",
                count,
                64,
                vec![
                    KernelArg::param(a),
                    KernelArg::param(b),
                    KernelArg::param(carry),
                    KernelArg::param(out),
                ],
            );
        });

        g.init_program("init", |p| {
            p.call(init_w, |c| {
                c.buf(once_w);
            });
            p.call(derive_w, |c| {
                c.buf(src_w).buf(derived_w);
            });
        });

        g.step_program("forward", true, |p| {
            let c0 = p.call(branch_op, |c| {
                c.buf(in_a)
                    .buf(once_w)
                    .state(st_kv)
                    .buf(ws_a)
                    .dim(n)
                    .const_f32(1.0)
                    .lane(0);
            });
            let c1 = p.call(branch_op, |c| {
                c.buf(in_a)
                    .buf(derived_w)
                    .state(st_kv)
                    .buf(ws_b)
                    .dim(n)
                    .const_f32(2.0)
                    .lane(1)
                    .after([c0]);
            });
            p.call(merge_op, |c| {
                c.buf(ws_a)
                    .buf(ws_b)
                    .buf(carry_buf)
                    .buf(out_y)
                    .dim(n)
                    .lane(0)
                    .after([c0, c1]);
            });
        });

        let verified = g.verify().expect("typed-ID StepGraph must verify");
        let plan = plan_workspace_reuse(&verified);
        // ws_a and ws_b interfere across c0/c1->c2, while the two serial call-locals can share!
        assert_eq!(plan.slots.len(), 2);
        assert_eq!(plan.local_slots.len(), 2);
        assert!(plan.saved_bytes() > 0);
    }

    #[test]
    fn builder_state_frame_strides_and_typed_launch_builders_match_expected_ir() {
        let sha = "a".repeat(64);
        let mut g = StepBuilder::new();
        assert_eq!(g.paged_frame_bytes().unwrap(), None);
        assert_eq!(g.per_seq_frame_bytes().unwrap(), None);

        g.paged_state("kv_b", 256, 8); // 2048 B
        g.paged_state("kv_a", 64, 8); // 512 B
        g.per_seq_state("rec", 128);
        assert_eq!(g.paged_frame_bytes().unwrap(), Some(4096));
        assert_eq!(g.per_seq_frame_bytes().unwrap(), Some(4096));

        let m0 = g.module("m0", sha, "m0.cubin", ModuleKind::Cubin, "sm_120");
        let op = g.op("typed_launches", |o| {
            let a = o.buf("a", DType::F32, Access::In);
            let b = o.buf("b", DType::F32, Access::In);
            let d = o.buf("d", DType::F32, Access::Out);
            let m = o.dim("m");
            o.kernel_1d(m0, "k", m, 64, vec![KernelArg::param(a)])
                .when(m, 1, 16)
                .shared_mem(1024u64)
                .cluster([2, 1, 1])
                .pdl(true);
            o.gemm(
                ResourceSlice::param(a),
                ResourceSlice::param(b),
                ResourceSlice::param(d),
                m,
                8,
                8,
            )
            .when(m, 17, 64)
            .trans_a(false)
            .trans_b(true)
            .accumulate(true);
        });
        let graph = g.build();
        let decl = crate::graph_ir(&graph).op(op).expect("op decl");
        assert_eq!(decl.launches.len(), 2);
        assert!(matches!(
            &decl.launches[0].action,
            LaunchAction::Kernel {
                shared_mem: DimExpr::Const(1024),
                cluster: Some([2, 1, 1]),
                pdl: true,
                ..
            }
        ));
        assert!(matches!(
            &decl.launches[1].action,
            LaunchAction::Gemm {
                trans_a: false,
                trans_b: true,
                accumulate: true,
                ..
            }
        ));
    }
}
