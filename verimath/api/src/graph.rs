//! Author-side graph and cut-region builders over untouched frozen `OpSpec` references.
//!
//! These builders assemble canonical `verimath_model::graph::GraphSpec` and `CutRegion`
//! values from `Frozen<F>` interfaces without modifying the reference definition or
//! granting any verification authority.
use super::*;
use std::collections::BTreeSet;
use verimath_model::graph::{
    CallBinding, CallCut, CutInputSpec, CutOutputOverride, CutRegion, GraphSpec, SlotDecl,
    SlotKind, StateTransition,
};
use verimath_model::opspec::{Access, Expr, Extent};

/// Typed handle to a tensor slot in a [`GraphBuilder`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct SlotId(u32);

impl SlotId {
    pub const fn index(self) -> u32 {
        self.0
    }
}

fn clone_extent(e: &Extent) -> Extent {
    match e {
        Extent::Const { val } => Extent::Const { val: *val },
        Extent::Dim { dim_id } => Extent::Dim { dim_id: *dim_id },
        Extent::Div { dim_id, divisor } => Extent::Div {
            dim_id: *dim_id,
            divisor: *divisor,
        },
        Extent::Cdiv { dim_id, divisor } => Extent::Cdiv {
            dim_id: *dim_id,
            divisor: *divisor,
        },
        Extent::CeilDiv(inner, divisor) => Extent::CeilDiv(Box::new(clone_extent(inner)), *divisor),
        Extent::Add(a, b) => Extent::Add(Box::new(clone_extent(a)), Box::new(clone_extent(b))),
        Extent::Mul(a, b) => Extent::Mul(Box::new(clone_extent(a)), Box::new(clone_extent(b))),
    }
}

fn clone_shape(shape: &[Extent]) -> Vec<Extent> {
    shape.iter().map(clone_extent).collect()
}

fn const_shape(shape: &[u64]) -> Result<Vec<Extent>> {
    if shape.is_empty() {
        return Err(Error::ScalarOutput);
    }
    if let Some(axis) = shape.iter().position(|&v| v == 0) {
        return Err(Error::EmptyAxis { axis });
    }
    Ok(shape.iter().map(|&val| Extent::Const { val }).collect())
}

fn node_operands(op: Expr) -> Vec<u32> {
    match op {
        Expr::BoolLit { .. }
        | Expr::IntLit { .. }
        | Expr::RealLit { .. }
        | Expr::Dim { .. }
        | Expr::Scalar { .. }
        | Expr::Coord { .. }
        | Expr::Local { .. }
        | Expr::Length { .. } => vec![],
        Expr::Read { index, .. } => vec![index.node],
        Expr::At { value, index, .. } => vec![value.node, index.node],
        Expr::If {
            cond,
            then_expr,
            else_expr,
        } => vec![cond.node, then_expr.node, else_expr.node],
        Expr::Unary { arg, .. } | Expr::Cast { arg, .. } | Expr::Quantize { arg, .. } => {
            vec![arg.node]
        }
        Expr::Binary { lhs, rhs, .. } => vec![lhs.node, rhs.node],
        Expr::Decode { bits, .. } => vec![bits.node],
        Expr::Reduce { lo, hi, body, .. } => vec![lo.node, hi.node, body.node],
        Expr::Fold { init, lo, hi, step } => vec![init.node, lo.node, hi.node, step.node],
        Expr::Let { value, body } => vec![value.node, body.node],
    }
}

/// Ergonomic builder for candidate multi-kernel [`GraphSpec`] realizations of a reference `OpSpec`.
pub struct GraphBuilder<'r> {
    ref_spec: &'r OpSpec,
    slots: Vec<SlotDecl>,
    states: Vec<StateTransition>,
    calls: Vec<CallCut>,
}

impl<'r> GraphBuilder<'r> {
    /// Initialize external input, output, and persistent state slots directly from a frozen reference.
    pub fn from_reference<F: definition::Function>(reference: &'r Frozen<F>) -> Self {
        Self::new(reference.data())
    }

    /// Initialize external slots and state transitions directly from a reference `OpSpec`.
    pub fn new(ref_spec: &'r OpSpec) -> Self {
        let mut slots = Vec::with_capacity(ref_spec.domain.buffers.len());
        let mut states = Vec::new();
        for (i, buf) in ref_spec.domain.buffers.iter().enumerate() {
            let ref_buf = i as u32;
            let access = ref_spec
                .effects
                .access
                .get(i)
                .copied()
                .unwrap_or(Access::In);
            let kind = match access {
                Access::In => SlotKind::ExternalIn { ref_buf },
                Access::Out => SlotKind::ExternalOut { ref_buf },
                Access::InOut => {
                    let protected = ref_spec
                        .effects
                        .null_slot_protected
                        .get(i)
                        .copied()
                        .unwrap_or(false);
                    states.push(StateTransition {
                        ref_state_buf: ref_buf,
                        read_slot: ref_buf,
                        write_slot: ref_buf,
                        null_slot_protected: protected,
                    });
                    SlotKind::State { ref_buf }
                }
            };
            slots.push(SlotDecl {
                kind,
                dtype: buf.dtype,
                shape: clone_shape(&buf.shape),
                value_range: buf.value_range,
            });
        }
        Self {
            ref_spec,
            slots,
            states,
            calls: Vec::new(),
        }
    }

    /// Resolve a typed reference [`Port`] to its external graph [`SlotId`].
    pub fn slot_for_port<A, D, const R: usize>(&self, port: Port<'_, A, D, R>) -> Result<SlotId> {
        match port.location() {
            Location::Buffer(b) => self.slot_for_ref_buf(b),
            Location::Scalar(s) => Err(Error::InvalidPosition { slot: s as usize }),
        }
    }

    /// Resolve a reference buffer ordinal to its external graph [`SlotId`].
    pub fn slot_for_ref_buf(&self, ref_buf: u32) -> Result<SlotId> {
        let idx = ref_buf as usize;
        if idx >= self.ref_spec.domain.buffers.len() {
            return Err(Error::InvalidPosition { slot: idx });
        }
        Ok(SlotId(ref_buf))
    }

    /// Allocate an internal intermediate slot materialized across a cut boundary.
    pub fn intermediate(
        &mut self,
        dtype: Storage,
        shape: &[u64],
        value_range: Option<CoreValueRange>,
    ) -> Result<SlotId> {
        let extents = const_shape(shape)?;
        self.intermediate_extents(dtype, extents, value_range)
    }

    /// Allocate an internal intermediate slot with symbolic extents.
    pub fn intermediate_extents(
        &mut self,
        dtype: Storage,
        shape: Vec<Extent>,
        value_range: Option<CoreValueRange>,
    ) -> Result<SlotId> {
        if shape.is_empty() {
            return Err(Error::ScalarOutput);
        }
        let id = u32::try_from(self.slots.len()).map_err(|_| Error::Capacity)?;
        self.slots.push(SlotDecl {
            kind: SlotKind::Intermediate,
            dtype,
            shape,
            value_range,
        });
        Ok(SlotId(id))
    }

    /// Append one kernel call cut bound to graph dimensions, scalars, and slots.
    pub fn call(
        &mut self,
        spec: OpSpec,
        dims: Vec<u32>,
        scalars: Vec<u32>,
        buffers: &[SlotId],
    ) -> Result<&mut Self> {
        if dims.len() != spec.domain.dims.len()
            || scalars.len() != spec.domain.scalars.len()
            || buffers.len() != spec.domain.buffers.len()
        {
            return Err(Error::InvalidBinding);
        }
        let mut buf_ids = Vec::with_capacity(buffers.len());
        for &slot in buffers {
            if (slot.0 as usize) >= self.slots.len() {
                return Err(Error::InvalidPosition {
                    slot: slot.0 as usize,
                });
            }
            buf_ids.push(slot.0);
        }
        self.calls.push(CallCut {
            spec,
            binding: CallBinding {
                dims,
                scalars,
                buffers: buf_ids,
            },
        });
        Ok(self)
    }

    /// Append one kernel call cut built from a frozen `#[function]` kernel specification.
    pub fn call_frozen<K: definition::Function>(
        &mut self,
        kernel: Frozen<K>,
        dims: Vec<u32>,
        scalars: Vec<u32>,
        buffers: &[SlotId],
    ) -> Result<&mut Self> {
        self.call(kernel.into_data(), dims, scalars, buffers)
    }

    /// Override the recorded write slot for a persistent state transition.
    pub fn set_state_write_slot(
        &mut self,
        ref_state_buf: u32,
        write_slot: SlotId,
    ) -> Result<&mut Self> {
        if (write_slot.0 as usize) >= self.slots.len() {
            return Err(Error::InvalidPosition {
                slot: write_slot.0 as usize,
            });
        }
        let Some(tr) = self
            .states
            .iter_mut()
            .find(|t| t.ref_state_buf == ref_state_buf)
        else {
            return Err(Error::InvalidPosition {
                slot: ref_state_buf as usize,
            });
        };
        tr.write_slot = write_slot.0;
        Ok(self)
    }

    /// Finish building the candidate [`GraphSpec`].
    pub fn build(self) -> GraphSpec {
        GraphSpec {
            slots: self.slots,
            states: self.states,
            calls: self.calls,
        }
    }
}

/// Author-side cut-region builder and liveness projector over an untouched reference `OpSpec`.
pub struct CutBuilder<'r> {
    ref_spec: &'r OpSpec,
    nodes: BTreeSet<u32>,
    cut_inputs: Vec<CutInputSpec>,
    cut_input_nodes: BTreeSet<u32>,
    intermediate_outputs: Vec<CutOutputOverride>,
    mode: Mode,
    min_acc_dtype: Storage,
    default_tolerance: TolerancePolicy,
}

impl<'r> CutBuilder<'r> {
    /// Start a cut projection over a frozen reference without editing it.
    pub fn from_reference<F: definition::Function>(reference: &'r Frozen<F>) -> Self {
        Self::new(reference.data())
    }

    /// Start a cut projection over a reference `OpSpec`.
    pub fn new(ref_spec: &'r OpSpec) -> Self {
        Self {
            ref_spec,
            nodes: BTreeSet::new(),
            cut_inputs: Vec::new(),
            cut_input_nodes: BTreeSet::new(),
            intermediate_outputs: Vec::new(),
            mode: ref_spec.numerics.mode,
            min_acc_dtype: ref_spec.numerics.min_acc_dtype,
            default_tolerance: ref_spec
                .numerics
                .default_tolerance
                .unwrap_or(TolerancePolicy::ExactBits),
        }
    }

    /// Configure the extracted cut's comparison mode, accumulator floor, and default tolerance.
    pub fn with_policy(
        mut self,
        mode: Mode,
        min_acc_dtype: Storage,
        default_tolerance: TolerancePolicy,
    ) -> Self {
        self.mode = mode;
        self.min_acc_dtype = min_acc_dtype;
        self.default_tolerance = default_tolerance;
        self
    }

    /// Declare an intermediate reference `ValueId` materialized outside this cut as a cut input.
    pub fn cut_input(
        &mut self,
        value: ValueId,
        dtype: Storage,
        shape: &[u64],
        value_range: Option<CoreValueRange>,
    ) -> Result<&mut Self> {
        if value.output != 0 || (value.node as usize) >= self.ref_spec.math.nodes.len() {
            return Err(Error::InvalidPosition {
                slot: value.node as usize,
            });
        }
        let shape = const_shape(shape)?;
        if !self.cut_input_nodes.insert(value.node) {
            return Err(Error::InvalidBinding);
        }
        self.cut_inputs.push(CutInputSpec {
            value,
            dtype,
            shape,
            value_range,
        });
        Ok(self)
    }

    /// Declare storage/shape/tolerance for an intermediate live-out exported by this cut.
    pub fn intermediate_output(
        &mut self,
        value: ValueId,
        dtype: Storage,
        shape: &[u64],
        tolerance: Option<TolerancePolicy>,
    ) -> Result<&mut Self> {
        if value.output != 0 || (value.node as usize) >= self.ref_spec.math.nodes.len() {
            return Err(Error::InvalidPosition {
                slot: value.node as usize,
            });
        }
        let shape = const_shape(shape)?;
        self.intermediate_outputs.push(CutOutputOverride {
            value,
            dtype,
            shape,
            tolerance,
        });
        Ok(self)
    }

    /// Include all reference nodes reachable backwards from `roots`, stopping at declared `cut_inputs`.
    pub fn include_subgraph(&mut self, roots: &[ValueId]) -> Result<&mut Self> {
        let total = self.ref_spec.math.nodes.len();
        let mut stack = Vec::new();
        for &r in roots {
            if r.output != 0 || (r.node as usize) >= total {
                return Err(Error::InvalidPosition {
                    slot: r.node as usize,
                });
            }
            if !self.cut_input_nodes.contains(&r.node) {
                stack.push(r.node);
            }
        }
        while let Some(n) = stack.pop() {
            if !self.nodes.insert(n) {
                continue;
            }
            for child in node_operands(self.ref_spec.math.nodes[n as usize]) {
                if !self.cut_input_nodes.contains(&child) && !self.nodes.contains(&child) {
                    stack.push(child);
                }
            }
        }
        Ok(self)
    }

    /// Compute the exact deterministic set of live-out `ValueId`s required by `ref_spec`
    /// outside this cut region.
    pub fn required_live_outs(&self) -> Vec<ValueId> {
        let total = self.ref_spec.math.nodes.len();
        let mut live = vec![false; total];
        let mut is_out = vec![false; total];
        for o in &self.ref_spec.math.outputs {
            let n = o.body.node as usize;
            if n < total {
                live[n] = true;
                is_out[n] = true;
            }
        }
        for i in (0..total).rev() {
            if live[i] {
                for child in node_operands(self.ref_spec.math.nodes[i]) {
                    if (child as usize) < total {
                        live[child as usize] = true;
                    }
                }
            }
        }
        let mut used_outside = BTreeSet::new();
        for (i, &is_live) in live.iter().enumerate() {
            if is_live && !self.nodes.contains(&(i as u32)) {
                for child in node_operands(self.ref_spec.math.nodes[i]) {
                    if self.nodes.contains(&child) {
                        used_outside.insert(child);
                    }
                }
            }
        }
        let mut outs = Vec::new();
        for &n in &self.nodes {
            if is_out[n as usize] || used_outside.contains(&n) {
                outs.push(ValueId { node: n, output: 0 });
            }
        }
        outs
    }

    /// Finish building the [`CutRegion`].
    pub fn build(self) -> CutRegion {
        CutRegion {
            nodes: self.nodes.into_iter().collect(),
            cut_inputs: self.cut_inputs,
            intermediate_outputs: self.intermediate_outputs,
            default_tolerance: self.default_tolerance,
            mode: self.mode,
            min_acc_dtype: self.min_acc_dtype,
        }
    }
}
