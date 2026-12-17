//! Lower the structured, single-device PTX subset. Keep the launch and integer
//! domains separate: CoreProgram has no field for additional arithmetic axioms.
mod control;
mod dataflow;
mod memory;

use super::{ProgramArithContext, add, cmp, constant, empty_context, scale, variable};
use crate::ptx::{
    Operand, PtxEntry, PtxInst, PtxStmt,
    abi::{ResolvedParamTarget, resolve_entry_params},
    ast::ptx_type_bytes,
    cfg::validate_cfg,
    normalize::normalize_entry,
    parse_ptx,
};
use std::collections::BTreeMap;
use verikernel_certified::{
    general::{ArrayElemInvariant, ArrayReadDef, ChunkPartitionInvariant, THREAD_ID, ir::*},
    linear::{expr_div_exact_checked as divide, expr_interval_bounds, expr_sub_checked as sub},
};
use verikernel_spec_io::{
    BufferAccess, BufferElemInvariant, LaunchBinding, MathOp, OpSpec, ParamSpec, ShapeDimExpr,
    SpecDType,
};

/// Untrusted domain recovered alongside the structured IR. `premises` contains
/// relational constraints such as `ctaid.x < grid.x`, not PTX branch guards.
/// Only the explicit context-aware replay API consumes this contract.
#[derive(Debug)]
pub struct LiftedSafetyContext {
    pub arithmetic: ArithContext,
    pub linear_defs: Vec<(u32, LinearExpr)>,
    pub premises: Vec<LinearCmp>,
    pub dimensions: BTreeMap<String, LinearExpr>,
    pub grid: Vec<LinearExpr>,
    pub cta_coords: Vec<LinearExpr>,
    /// Normalized PTX load site to integer symbol ID.
    pub loaded_indices: BTreeMap<u32, u32>,
    pub array_reads: Vec<ArrayReadDef>,
    pub chunk_partitions: Vec<ChunkPartitionInvariant>,
}

fn id(n: usize) -> Result<u32, String> {
    u32::try_from(n).map_err(|e| e.to_string())
}
fn number(n: u64) -> Result<i64, String> {
    i64::try_from(n).map_err(|e| e.to_string())
}
fn checked(value: Option<LinearExpr>) -> Result<LinearExpr, String> {
    value.ok_or_else(|| "non-affine expression or integer overflow".to_owned())
}
fn scope(e: &LinearExpr) -> VarScope {
    if e.is_world_uniform() {
        VarScope::WorldUniform
    } else if e.is_cta_uniform() {
        VarScope::CtaUniform
    } else if e.is_warp_uniform() {
        VarScope::WarpUniform
    } else {
        VarScope::ThreadLocal
    }
}

impl LiftedSafetyContext {
    /// Build the conditional arithmetic contract separately from PTX path guards.
    pub fn program_arith_context(&self) -> Result<ProgramArithContext, String> {
        let mut p = ProgramArithContext::default();
        for b in &self.arithmetic.bounds {
            p.var_bounds.push((b.var_id, b.lo, b.hi));
            match b.scope {
                VarScope::WorldUniform => (),
                VarScope::CtaUniform => p.cta_local_vars.push(b.var_id),
                _ => p.thread_local_vars.push(b.var_id),
            }
        }
        for axis in &self.cta_coords {
            if let [term] = axis.terms.as_slice() {
                p.cta_coord_vars.push(term.var_id);
            } else if axis != &constant(0) {
                return Err("invalid CTA coordinate".into());
            }
        }
        // A one-CTA launch needs a positive declaration too: an absent grid
        // never authorizes a proof about distinct CTAs.
        if p.cta_coord_vars.is_empty() {
            let singleton = id(p.var_bounds.len())?;
            p.var_bounds.push((singleton, 0, 0));
            p.cta_coord_vars.push(singleton);
            p.cta_local_vars.push(singleton);
        }
        for d in &self.arithmetic.definitions {
            p.euclidean_defs
                .push((d.q_var, d.r_var, d.dividend.duplicate(), d.divisor));
        }
        p.linear_defs = self
            .linear_defs
            .iter()
            .map(|(id, e)| (*id, e.duplicate()))
            .collect();
        p.dim_assumptions = duplicate_guards(&self.premises);
        p.array_reads = self
            .array_reads
            .iter()
            .map(|a| ArrayReadDef {
                val_var: a.val_var,
                buf_id: a.buf_id,
                flat_index: a.flat_index.duplicate(),
                invariant: a.invariant,
            })
            .collect();
        p.chunk_partitions.clone_from(&self.chunk_partitions);
        Ok(p)
    }

    fn fresh(&mut self, scope: VarScope, lo: i64, hi: i64) -> Result<LinearExpr, String> {
        if lo > hi {
            return Err(format!("empty integer interval {lo}..={hi}"));
        }
        let var_id = id(self.arithmetic.bounds.len())?;
        self.arithmetic.bounds.push(VarIntervalBound {
            var_id,
            scope,
            lo,
            hi,
        });
        Ok(LinearExpr::single_var(var_id, scope))
    }

    fn interval(&self, x: &LinearExpr) -> Result<(i64, i64), String> {
        expr_interval_bounds(x, &self.arithmetic.bounds)
            .ok_or_else(|| "unbounded integer expression".to_owned())
    }

    fn div_mod(&mut self, e: &LinearExpr, d: i64) -> Result<(LinearExpr, LinearExpr), String> {
        if d <= 0 {
            return Err(format!("nonpositive divisor {d}"));
        }
        if let Some(q) = divide(e, d) {
            return Ok((q, constant(0)));
        }
        let (lo, hi) = self.interval(e)?;
        if lo >= 0 && hi < d {
            return Ok((constant(0), e.duplicate()));
        }
        // Factor a common element stride before introducing a remainder. For
        // n = g*m+c, 0 <= c < g, divmod(n,g*d) = (m/d, g*(m%d)+c).
        let mut g = d;
        for t in &e.terms {
            let mut r = t.coeff.rem_euclid(g);
            while r != 0 {
                (g, r) = (r, g % r);
            }
        }
        if g > 1 {
            let mut reduced = e.duplicate();
            reduced.constant = e.constant.div_euclid(g);
            for t in &mut reduced.terms {
                t.coeff /= g;
            }
            let (q, r) = self.div_mod(&reduced, d / g)?;
            return Ok((
                q,
                checked(add(
                    &checked(scale(&r, g))?,
                    &constant(e.constant.rem_euclid(g)),
                ))?,
            ));
        }
        let mut q_scope = scope(e);
        if e == &variable(THREAD_ID) && d % 32 == 0 {
            q_scope = VarScope::WarpUniform;
        }
        if let Some(def) = self
            .arithmetic
            .definitions
            .iter()
            .find(|def| def.divisor == d as u64 && def.dividend == *e)
        {
            return Ok((
                LinearExpr::single_var(def.q_var, q_scope),
                LinearExpr::single_var(def.r_var, scope(e)),
            ));
        }
        // Reuse a lower digit of an existing lane decomposition. The new
        // quotient and remainder then share the exact same digit variables.
        if e != &variable(THREAD_ID)
            && let Some(prev) = self
                .arithmetic
                .definitions
                .iter()
                .find(|def| def.dividend == *e && (d as u64).is_multiple_of(def.divisor))
        {
            let base = number(prev.divisor)?;
            let low = LinearExpr::single_var(prev.r_var, scope(e));
            let high = LinearExpr::single_var(prev.q_var, q_scope);
            let (q, r) = self.div_mod(&high, d / base)?;
            let combined = checked(add(&checked(scale(&r, base))?, &low))?;
            // Preserve a single row variable for the matrix stride recognizer.
            if let Some((id, _)) = self.linear_defs.iter().find(|(_, x)| *x == combined) {
                return Ok((q, LinearExpr::single_var(*id, scope(e))));
            }
            let rem = self.fresh(scope(e), 0, d - 1)?;
            self.linear_defs.push((rem.terms[0].var_id, combined));
            return Ok((q, rem));
        }
        let q = self.fresh(q_scope, lo.div_euclid(d), hi.div_euclid(d))?;
        let r = self.fresh(scope(e), 0, d - 1)?;
        self.arithmetic.definitions.push(EuclideanBinding {
            dividend: e.duplicate(),
            divisor: d as u64,
            q_var: q.terms[0].var_id,
            r_var: r.terms[0].var_id,
        });
        Ok((q, r))
    }

    fn dimension(&self, name: &str) -> Result<LinearExpr, String> {
        self.dimensions
            .get(name)
            .map(LinearExpr::duplicate)
            .ok_or_else(|| format!("unknown dimension `{name}`"))
    }

    fn shape(&mut self, expr: &ShapeDimExpr) -> Result<LinearExpr, String> {
        match expr {
            ShapeDimExpr::Const(n) => Ok(constant(number(*n)?)),
            ShapeDimExpr::Sym(name) => self.dimension(name),
            ShapeDimExpr::DivConst { sym, divisor } => {
                Ok(self.div_mod(&self.dimension(sym)?, number(*divisor)?)?.0)
            }
            ShapeDimExpr::CeilDiv(x, d) => {
                let d = number(*d)?;
                let dim = self.shape(x)?;
                let n = checked(add(&dim, &constant(d - 1)))?;
                let q = self.div_mod(&n, d)?.0;
                let tile_end = checked(scale(&q, d))?;
                self.premises
                    .push(cmp(dim, CmpOp::Le, tile_end.duplicate()));
                self.premises.push(cmp(tile_end, CmpOp::Le, n));
                Ok(q)
            }
            ShapeDimExpr::Mul(a, b) => {
                let (a, b) = (self.shape(a)?, self.shape(b)?);
                if a.terms.is_empty() {
                    checked(scale(&b, a.constant))
                } else if b.terms.is_empty() {
                    checked(scale(&a, b.constant))
                } else {
                    Err(format!("non-affine dimension `{expr}`"))
                }
            }
            ShapeDimExpr::Add(xs) => xs
                .iter()
                .try_fold(constant(0), |acc, x| checked(add(&acc, &self.shape(x)?))),
        }
    }

    fn bind_partitions(&mut self, spec: &OpSpec) -> Result<(), String> {
        let input = |role: &str| {
            spec.params
                .iter()
                .enumerate()
                .find_map(|(i, p)| match p {
                    ParamSpec::Buffer {
                        name,
                        access: BufferAccess::In,
                        shape,
                        dtype,
                        ..
                    } if name == role => Some((i, shape, *dtype)),
                    _ => None,
                })
                .ok_or_else(|| format!("expected immutable chunk input `{role}`"))
        };
        for op in &spec.math {
            let MathOp::ChunkedWy {
                seq_starts,
                seq_counts,
                u,
                ..
            } = op
            else {
                continue;
            };
            let (starts, shape, a) = input(seq_starts)?;
            let (counts, other, b) = input(seq_counts)?;
            if starts == counts
                || shape.len() != 1
                || shape != other
                || a != SpecDType::U32
                || b != SpecDType::U32
            {
                return Err("expected distinct, matching rank-one u32 partition inputs".into());
            }
            // The leading axis of the recurrence input indexes chunks, not sequences.
            let (_, dims, _) = input(u)?;
            let total = self.shape(&ShapeDimExpr::parse(
                dims.first().ok_or("missing chunk axis")?,
            )?)?;
            let total_chunks_var = if let [t] = total.terms.as_slice()
                && t.coeff == 1
                && total.constant == 0
            {
                t.var_id
            } else {
                let (lo, hi) = self.interval(&total)?;
                let var = self.fresh(VarScope::WorldUniform, lo, hi)?.terms[0].var_id;
                self.linear_defs.push((var, total));
                var
            };
            self.chunk_partitions.push(ChunkPartitionInvariant {
                starts_buf: id(starts)?,
                counts_buf: id(counts)?,
                total_chunks_var,
            });
        }
        Ok(())
    }

    fn launch(spec: &OpSpec, launch: &LaunchBinding) -> Result<Self, String> {
        let mut ctx = Self {
            arithmetic: empty_context(),
            linear_defs: vec![],
            premises: vec![],
            dimensions: BTreeMap::new(),
            grid: vec![],
            cta_coords: vec![],
            loaded_indices: BTreeMap::new(),
            array_reads: vec![],
            chunk_partitions: vec![],
        };
        ctx.fresh(
            VarScope::ThreadLocal,
            0,
            i64::from(launch.block_threads()) - 1,
        )?;
        for (name, bound) in &spec.dims {
            let (lo, hi) = bound
                .admissible_bounds()
                .ok_or_else(|| format!("empty dimension `{name}`"))?;
            let value = if lo == hi {
                constant(number(lo)?)
            } else {
                ctx.fresh(VarScope::WorldUniform, number(lo)?, number(hi)?)?
            };
            if let Some(d) = bound.multiple_of
                && d > 1
            {
                let (_, rem) = ctx.div_mod(&value, number(d)?)?;
                ctx.premises.push(cmp(rem, CmpOp::Eq, constant(0)));
            }
            ctx.dimensions.insert(name.clone(), value);
        }
        for axis in &launch.grid {
            let size = ctx.shape(&ShapeDimExpr::parse(axis)?)?;
            let (_, hi) = ctx.interval(&size)?;
            if hi < 1 {
                return Err(format!("empty grid axis `{axis}`"));
            }
            let coord = if hi == 1 {
                constant(0)
            } else {
                ctx.fresh(VarScope::CtaUniform, 0, hi - 1)?
            };
            ctx.premises
                .push(cmp(coord.duplicate(), CmpOp::Lt, size.duplicate()));
            ctx.grid.push(size);
            ctx.cta_coords.push(coord);
        }
        Ok(ctx)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Base {
    Global(u32),
    Shared(u32),
}

#[derive(Debug, PartialEq, Eq)]
struct Value {
    expr: LinearExpr,
    base: Option<Base>,
    // Separated term `row * symbolic_row_stride` in a global pointer.
    row: Option<LinearExpr>,
    swizzle: SwizzleKind,
    swizzle_row: Option<LinearExpr>,
    narrow: bool,
}
impl Value {
    fn integer(expr: LinearExpr) -> Self {
        Self {
            expr,
            base: None,
            row: None,
            swizzle: SwizzleKind::Linear,
            swizzle_row: None,
            narrow: false,
        }
    }
    fn pointer(base: Base) -> Self {
        Self {
            base: Some(base),
            ..Self::integer(constant(0))
        }
    }
    fn scalar(&self) -> Result<&LinearExpr, String> {
        if self.base.is_some() || self.row.is_some() {
            Err("expected scalar, found pointer".into())
        } else {
            Ok(&self.expr)
        }
    }
    fn literal(&self) -> Result<i64, String> {
        let x = self.scalar()?;
        if x.terms.is_empty() {
            Ok(x.constant)
        } else {
            Err("expected constant operand".into())
        }
    }
}
impl Clone for Value {
    fn clone(&self) -> Self {
        Self {
            expr: self.expr.duplicate(),
            base: self.base,
            row: dup_opt_linear_expr(&self.row),
            swizzle: self.swizzle,
            swizzle_row: dup_opt_linear_expr(&self.swizzle_row),
            narrow: self.narrow,
        }
    }
}

#[derive(Default)]
struct Env {
    values: BTreeMap<String, Value>,
    predicates: BTreeMap<String, BranchCond>,
}
impl Env {
    fn forget(&mut self, name: &str) {
        self.values.remove(name);
        self.predicates.remove(name);
    }
}

struct Lifter<'a> {
    contract: LaunchContract,
    spec: &'a OpSpec,
    ctx: LiftedSafetyContext,
    symbols: BTreeMap<String, Value>,
    params: BTreeMap<String, Value>,
    // Exact nonzero conditions of selected copy sizes, keyed by fresh symbol.
    nonzero_guards: BTreeMap<u32, LinearCmp>,
}

impl<'a> Lifter<'a> {
    fn new(spec: &'a OpSpec, launch: &LaunchBinding, entry: &PtxEntry) -> Result<Self, String> {
        if launch.multi_gpu.is_some() || !launch.tensor_maps.is_empty() || launch.cluster_ctas != 1
        {
            return Err("expected a single-device, non-cluster launch without tensor maps".into());
        }
        if launch.block[1..] != [1, 1]
            || entry.reqntid.is_some_and(|n| n != launch.block)
            || entry.maxntid.is_some_and(|n| n[0] < launch.block[0])
        {
            return Err("expected matching one-dimensional CTA".into());
        }
        let mut ctx = LiftedSafetyContext::launch(spec, launch)?;
        ctx.bind_partitions(spec)?;
        let mut buffers = vec![];
        for (i, p) in spec.params.iter().enumerate() {
            if let ParamSpec::Buffer {
                name,
                dtype,
                shape,
                access,
                null_slot_protected,
                ..
            } = p
            {
                let dims = shape
                    .iter()
                    .rev()
                    .map(|s| ctx.shape(&ShapeDimExpr::parse(s)?))
                    .collect::<Result<_, String>>()?;
                buffers.push(BufferContract {
                    buf_id: id(i)?,
                    writable: *access != BufferAccess::In,
                    pdl_dependent: launch.pdl_dependent.contains(name),
                    null_slot_protected: *null_slot_protected,
                    elem_bytes: dtype.elem_bytes(),
                    dims,
                });
            }
        }
        let mut params = BTreeMap::new();
        let mut entry_params = vec![];
        for (i, p) in resolve_entry_params(entry, spec, launch)
            .map_err(|e| e.to_string())?
            .into_iter()
            .enumerate()
        {
            let (bound_buf_id, value) = match p.target {
                ResolvedParamTarget::SpecParam { spec_idx } => match &spec.params[spec_idx] {
                    ParamSpec::Buffer { .. } => (
                        Some(id(spec_idx)?),
                        Value::pointer(Base::Global(id(spec_idx)?)),
                    ),
                    ParamSpec::Scalar {
                        binds_dim: Some(name),
                        ..
                    } => (None, Value::integer(ctx.dimension(name)?)),
                    ParamSpec::Scalar {
                        dtype: SpecDType::U32,
                        positive,
                        value_range,
                        ..
                    } => {
                        let (lo, hi) = value_range.map_or((0, i64::from(u32::MAX)), |r| {
                            (r.min.ceil() as i64, r.max.floor() as i64)
                        });
                        (
                            None,
                            Value::integer(ctx.fresh(
                                VarScope::WorldUniform,
                                lo.max(i64::from(*positive)),
                                hi,
                            )?),
                        )
                    }
                    _ => return Err(format!("unsupported scalar parameter `{}`", p.ptx_name)),
                },
                ResolvedParamTarget::ZeroConst => (None, Value::integer(constant(0))),
                _ => return Err(format!("unsupported binding `{}`", p.ptx_name)),
            };
            entry_params.push(EntryParamContract {
                param_idx: id(i)?,
                bound_buf_id,
                is_tensor_map: false,
                view_kind: BufferViewKind::DefaultOrLocal,
            });
            params.insert(p.ptx_name, value);
        }
        let mut shared_regions = vec![];
        let mut symbols = BTreeMap::new();
        let mut static_size = 0u32;
        for (i, decl) in entry.shared.iter().enumerate() {
            let region_id = id(i)?;
            let size_bytes = if decl.is_extern {
                launch.dynamic_smem_bytes
            } else {
                let size = decl
                    .count
                    .and_then(|n| n.checked_mul(ptx_type_bytes(&decl.elem_type)?))
                    .ok_or("invalid shared declaration")?;
                if !decl.align.is_power_of_two() {
                    return Err("invalid shared alignment".into());
                }
                static_size = static_size
                    .checked_next_multiple_of(decl.align)
                    .and_then(|x| x.checked_add(size))
                    .ok_or("static shared size overflow")?;
                size
            };
            shared_regions.push(SharedRegionContract {
                region_id,
                size_bytes,
                align_bytes: decl.align,
                is_dynamic: decl.is_extern,
            });
            symbols.insert(decl.name.clone(), Value::pointer(Base::Shared(region_id)));
        }
        let (warp, lane) = ctx.div_mod(&variable(THREAD_ID), 32)?;
        let warp_id_var = warp.terms.first().map(|t| t.var_id);
        symbols.insert("%laneid".into(), Value::integer(lane));
        symbols.insert("%tid.x".into(), Value::integer(variable(THREAD_ID)));
        for (axis, cta) in ["x", "y", "z"].into_iter().zip(&ctx.cta_coords) {
            symbols.insert(format!("%ctaid.{axis}"), Value::integer(cta.duplicate()));
        }
        let contract = LaunchContract {
            target_sm: launch
                .parsed_target_arch()
                .ok_or("unsupported launch architecture")?,
            cuda_minor_version: launch.cuda_minor_version,
            block_threads: launch.block_threads(),
            static_smem_bytes: launch.static_smem_bytes.max(static_size),
            dynamic_smem_bytes: launch.dynamic_smem_bytes,
            max_smem_limit: launch.max_smem_limit,
            cluster_ctas: launch.cluster_ctas,
            non_portable_cluster_optin: launch.non_portable_cluster_optin,
            pdl_enabled: launch.pdl,
            buffers,
            entry_params,
            shared_regions,
            tensor_maps: vec![],
            warpgroup_id_var: None,
            warp_id_var,
            world_size: None,
            rank_var: None,
            sync_channels: vec![],
        };
        Ok(Self {
            contract,
            spec,
            ctx,
            symbols,
            params,
            nonzero_guards: BTreeMap::new(),
        })
    }

    fn buffer(&self, id: u32) -> Result<&BufferContract, String> {
        self.contract
            .buffers
            .iter()
            .find(|b| b.buf_id == id)
            .ok_or_else(|| format!("unknown buffer {id}"))
    }

    fn value(&self, env: &Env, op: &Operand) -> Result<Value, String> {
        match op {
            Operand::Reg(name) | Operand::Ident(name) => env
                .values
                .get(name)
                .or_else(|| self.symbols.get(name))
                .cloned()
                .ok_or_else(|| format!("unresolved integer or pointer `{name}`")),
            Operand::ImmInt(n) => Ok(Value::integer(constant(*n))),
            _ => Err(format!("expected scalar operand, got {op}")),
        }
    }
}

/// Lift and retain the symbolic domain for diagnostics. The domain is not a proof.
pub fn lift_ptx_with_context(
    ptx: &str,
    spec: &OpSpec,
    launch: &LaunchBinding,
) -> Result<(CoreProgram, LiftedSafetyContext), String> {
    let module = parse_ptx(ptx).map_err(|errs| {
        errs.iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join("; ")
    })?;
    if module.target.to_string() != launch.target_sm || module.address_size != 64 {
        return Err(format!(
            "expected {} with 64-bit addresses",
            launch.target_sm
        ));
    }
    let mut entries = module
        .entries
        .iter()
        .filter(|entry| entry.name == launch.entry);
    let entry = entries
        .next()
        .ok_or_else(|| format!("missing PTX entry `{}`", launch.entry))?;
    if entries.next().is_some() {
        return Err(format!("duplicate PTX entry `{}`", launch.entry));
    }
    let normalized = normalize_entry(&module, entry).map_err(|e| e.to_string())?;
    let entry = &normalized.entry;
    validate_cfg(entry).map_err(|e| e.to_string())?;
    let mut lifter = Lifter::new(spec, launch, entry)?;
    let body = lifter.lower(entry)?;
    Ok((
        CoreProgram {
            launch: lifter.contract,
            body,
        },
        lifter.ctx,
    ))
}
