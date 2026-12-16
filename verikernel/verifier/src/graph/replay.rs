//! Concrete checks are separate from the all-input proof. Evaluate the model
//! once, then replay the actual stage arguments and stored bytes in order.

use crate::ptx::parse_ptx;
use crate::sim::{SimConfig, simulate_grid_with_spec};
use crate::spec::eval::{decode_buffer_f64, encode_buffer_f64, resolve_dim};
use crate::spec::{
    BufferAccess, ConcreteInputs, ErrorTolerance, EvalError, EvalOutputWithMagnitude, FusionStage,
    LaunchBinding, OpSpec, ParamSpec, SpecDType, ToleranceScale, eval_op_spec_with_magnitude,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

fn error(reason: impl ToString) -> EvalError {
    EvalError {
        message: reason.to_string(),
    }
}

type Dims = BTreeMap<String, usize>;

fn elements(name: &str, shape: &[String], dims: &Dims) -> Result<usize, EvalError> {
    shape.iter().try_fold(1usize, |n, axis| {
        n.checked_mul(resolve_dim(axis, dims)?)
            .ok_or_else(|| error(format!("element count overflow for `{name}`")))
    })
}

fn resolve_dims(spec: &OpSpec, mut dims: Dims) -> Result<Dims, EvalError> {
    if let Some(key) = dims.keys().find(|key| !spec.dims.contains_key(*key)) {
        return Err(error(format!("unknown sample dimension `{key}`")));
    }
    for (name, bound) in &spec.dims {
        if let Some(v) = bound.eq {
            dims.entry(name.clone())
                .or_insert(usize::try_from(v).map_err(error)?);
        }
        let v = *dims
            .get(name)
            .ok_or_else(|| error(format!("missing dimension `{name}`")))? as u64;
        if !bound
            .admissible_bounds()
            .is_some_and(|(lo, hi)| (lo..=hi).contains(&v))
            || !v.is_multiple_of(bound.multiple_of.unwrap_or(1))
        {
            return Err(error(format!(
                "dimension `{name}` expected {bound:?}, got {v}"
            )));
        }
    }
    Ok(dims)
}

/// A concrete model input and its independently evaluated f64 reference.
pub struct Sample<'a> {
    model: &'a OpSpec,
    input: ConcreteInputs,
    reference: BTreeMap<String, EvalOutputWithMagnitude>,
}

impl<'a> Sample<'a> {
    /// Read flat row-major inputs, encoding each once in its model storage
    /// dtype. Scalars are derived from the same dimensions as the buffers.
    pub fn from_json_str(model: &'a OpSpec, json: &str) -> Result<Self, EvalError> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Data {
            dims: Dims,
            buffers: BTreeMap<String, Vec<f64>>,
        }
        let Data { dims, mut buffers } = serde_json::from_str(json).map_err(error)?;
        let mut input = ConcreteInputs {
            dims: resolve_dims(model, dims)?,
            ..Default::default()
        };
        for p in &model.params {
            match p {
                ParamSpec::Scalar {
                    name,
                    binds_dim: Some(dim),
                    positive,
                    ..
                } => {
                    let n = *input
                        .dims
                        .get(dim)
                        .ok_or_else(|| error(format!("unknown dimension `{dim}`")))?;
                    if *positive && n == 0 {
                        return Err(error(format!("scalar `{name}` must be positive")));
                    }
                    input.scalars_u64.insert(name.clone(), n as u64);
                }
                ParamSpec::Scalar { name, .. } => {
                    return Err(error(format!("unbound scalar `{name}`")));
                }
                ParamSpec::Buffer {
                    access: BufferAccess::Out,
                    ..
                } => {}
                ParamSpec::Buffer {
                    name, dtype, shape, ..
                } => {
                    let values = buffers
                        .remove(name)
                        .ok_or_else(|| error(format!("missing input `{name}`")))?;
                    if matches!(dtype, SpecDType::U64 | SpecDType::E2m1x2) {
                        return Err(error(format!(
                            "numeric arrays cannot represent `{name}` of dtype {dtype:?}"
                        )));
                    }
                    let count = elements(name, shape, &input.dims)?;
                    let bytes = encode_buffer_f64(name, &values, *dtype, count)?;
                    let decoded = decode_buffer_f64(&bytes, *dtype, count)?;
                    for (i, (&v, &encoded)) in values.iter().zip(&decoded).enumerate() {
                        if !encoded.is_finite() || (!dtype.is_float_or_quant() && v != encoded) {
                            return Err(error(format!(
                                "input `{name}`[{i}]={v} cannot be stored as {dtype:?}"
                            )));
                        }
                    }
                    input.raw_buffers.insert(name.clone(), bytes);
                }
            }
        }
        if !buffers.is_empty() {
            return Err(error(format!(
                "unexpected input buffers {:?}",
                buffers.keys()
            )));
        }
        let reference = eval_op_spec_with_magnitude(model, &input)?;
        Ok(Self {
            model,
            input,
            reference,
        })
    }

    /// Dimensions for dispatch, including author-defined constants.
    pub fn dims(&self) -> &BTreeMap<String, usize> {
        &self.input.dims
    }

    /// Simulate the selected physical launches on the supplied input. The
    /// caller verifies their ABI and artifact identity independently.
    pub fn replay(
        self,
        stages: &[FusionStage],
        kernels: &[(&str, &LaunchBinding)],
    ) -> Result<BTreeMap<String, SampleOutput>, EvalError> {
        if stages.len() != kernels.len() {
            return Err(error(format!(
                "expected {} kernels, got {}",
                stages.len(),
                kernels.len()
            )));
        }
        let mut input = self.input;
        for (i, (stage, &(ptx, launch))) in stages.iter().zip(kernels).enumerate() {
            simulate_stage(&mut input, stage, ptx, launch)
                .map_err(|e| error(format!("stage[{i}] `{}`: {}", launch.entry, e.message)))?;
        }
        let mut out = BTreeMap::new();
        for p in &self.model.params {
            let ParamSpec::Buffer {
                name,
                dtype,
                access: BufferAccess::Out | BufferAccess::InOut,
                ..
            } = p
            else {
                continue;
            };
            let expected = self
                .reference
                .get(name)
                .ok_or_else(|| error(format!("missing reference output `{name}`")))?;
            let bytes = input
                .raw_buffers
                .get(name)
                .ok_or_else(|| error(format!("missing simulated output `{name}`")))?;
            let stored = decode_buffer_f64(bytes, *dtype, expected.exact.len())?;
            out.insert(
                name.clone(),
                compare(
                    name,
                    expected,
                    &stored,
                    self.model.effective_tolerance(name),
                )?,
            );
        }
        Ok(out)
    }
}

fn simulate_stage(
    input: &mut ConcreteInputs,
    stage: &FusionStage,
    ptx: &str,
    launch: &LaunchBinding,
) -> Result<(), EvalError> {
    let binding = |name: &str| {
        stage
            .args
            .get(name)
            .ok_or_else(|| error(format!("unbound parameter `{name}`")))
    };
    let mut cfg = SimConfig {
        block: launch.block,
        cluster_ctas: launch.cluster_ctas,
        smem_bytes: launch.static_smem_bytes as usize + launch.dynamic_smem_bytes as usize,
        ..Default::default()
    };
    let mut dims = Dims::new();
    for p in &stage.spec.params {
        if let ParamSpec::Scalar {
            name, binds_dim, ..
        } = p
        {
            let key = binding(name)?;
            let v = *input
                .scalars_u64
                .get(key)
                .ok_or_else(|| error(format!("missing scalar `{key}`")))?;
            cfg.scalars.insert(name.clone(), v);
            if let Some(dim) = binds_dim {
                dims.insert(dim.clone(), usize::try_from(v).map_err(error)?);
            }
        }
    }
    let dims = resolve_dims(&stage.spec, dims)?;
    for (d, expr) in cfg.grid.iter_mut().zip(&launch.grid) {
        *d = u32::try_from(resolve_dim(expr, &dims)?).map_err(error)?;
    }
    let mut writes = Vec::new();
    for p in &stage.spec.params {
        let ParamSpec::Buffer {
            name,
            access,
            dtype,
            shape,
            ..
        } = p
        else {
            continue;
        };
        let key = binding(name)?;
        let size = elements(name, shape, &dims)?
            .checked_mul(dtype.elem_bytes() as usize)
            .ok_or_else(|| error(format!("size overflow for `{name}`")))?;
        let bytes = if *access == BufferAccess::Out {
            let mut bytes = Vec::new();
            bytes.try_reserve_exact(size).map_err(error)?;
            bytes.resize(size, 0);
            bytes
        } else {
            let bytes = input
                .raw_buffers
                .get(key)
                .ok_or_else(|| error(format!("missing buffer `{key}`")))?;
            if bytes.len() != size {
                return Err(error(format!(
                    "buffer `{key}` expected {size} bytes, got {}",
                    bytes.len()
                )));
            }
            bytes.clone()
        };
        cfg.buffers.insert(name.clone(), bytes);
        if *access != BufferAccess::In {
            writes.push((name, key));
        }
    }
    let module = parse_ptx(ptx).map_err(|e| error(format!("PTX parse error: {e:?}")))?;
    let mut result =
        simulate_grid_with_spec(&module, &stage.spec, launch, &dims, &cfg).map_err(error)?;
    for (name, key) in writes {
        let bytes = result
            .buffers
            .remove(name)
            .ok_or_else(|| error(format!("missing store to `{name}`")))?;
        input.raw_buffers.insert(key.clone(), bytes);
    }
    Ok(())
}

/// The element with the largest excess over the requested budget. Without
/// a budget this is the largest observed absolute difference, for diagnosis.
#[derive(Debug, Serialize)]
pub struct SampleOutput {
    pub flat_index: usize,
    pub reference: f64,
    pub stored: f64,
    pub absolute_error: f64,
    pub allowed_error: Option<f64>,
}

fn compare(
    name: &str,
    expected: &EvalOutputWithMagnitude,
    stored: &[f64],
    tolerance: Option<ErrorTolerance>,
) -> Result<SampleOutput, EvalError> {
    let mut worst = None;
    let mut margin = f64::NEG_INFINITY;
    for (i, (&reference, &actual)) in expected.exact.iter().zip(stored).enumerate() {
        let absolute_error = (actual - reference).abs();
        let allowed_error = tolerance.map(|t| {
            let scale = match t.scale {
                ToleranceScale::Exact => reference.abs(),
                ToleranceScale::Magnitude => expected.magnitude[i],
            };
            t.abs_tol + t.rel_tol * scale
        });
        if !absolute_error.is_finite() || allowed_error.is_some_and(|v| !v.is_finite()) {
            return Err(error(format!(
                "nonfinite comparison at `{name}`[{i}] reference={reference} stored={actual}"
            )));
        }
        let excess = absolute_error - allowed_error.unwrap_or(0.);
        if excess > margin {
            margin = excess;
            worst = Some(SampleOutput {
                flat_index: i,
                reference,
                stored: actual,
                absolute_error,
                allowed_error,
            });
        }
    }
    worst.ok_or_else(|| error(format!("empty sample output `{name}`")))
}
