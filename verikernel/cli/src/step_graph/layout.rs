//! Lower checked slots and launches to the StepGraph ABI.
use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Value, json};
use verikernel_check::CheckedKernel;
use verikernel_check::step_cert::{
    self, Axis, CheckedStep, Issue, Reduction, Role, Stage, StepError,
};
use verikernel_format::{read_launch, read_spec};
use verikernel_model::launch::CoreParamKind;

use super::{Error, Layer, Manifest};
use crate::{DTypeJson, StorageJson, build_candidate, sha256_hex};

fn dtype(t: StorageJson) -> Result<DTypeJson, Error> {
    Ok(match t {
        StorageJson::F32 => DTypeJson::F32,
        StorageJson::Bf16 => DTypeJson::BF16,
        StorageJson::F16 => DTypeJson::F16,
        StorageJson::U8 => DTypeJson::U8,
        StorageJson::U16 => DTypeJson::U16,
        StorageJson::U32 => DTypeJson::U32,
        StorageJson::I32 => DTypeJson::I32,
        StorageJson::U64 => DTypeJson::U64,
        StorageJson::E4m3 => DTypeJson::FP8E4M3,
        StorageJson::E5m2 => DTypeJson::FP8E5M2,
        StorageJson::Ue8m0 => DTypeJson::FP8E8M0,
        _ => return Err(Error::Input(format!("unsupported byte layout {t:?}"))),
    })
}

/// Derive launch geometry and ABI before invoking the assembler. Module
/// references are filled in only after we have content-addressed cubins.
pub(super) struct LaunchTable {
    pub(super) dimensions: BTreeMap<u32, u32>,
    pub(super) launches: Vec<Value>,
}

impl LaunchTable {
    fn lower(
        layer: &Layer,
        st: &Stage<'_>,
        ks: &[CheckedKernel<'_>],
        dims: usize,
    ) -> Result<Self, Error> {
        let name = &layer.name;
        // The manifest caps the total number of parameters at u16::MAX.
        let dimensions = (0..dims)
            .map(|d| (d as u32, (st.bindings.len() + d) as u32))
            .collect();
        let mut launches = Vec::with_capacity(ks.len());
        for (b, kernel) in st.buckets.iter().zip(ks) {
            let (s, _, l) = kernel.frames();
            let op = read_spec(s).map_err(|e| Error::Artifact(format!("{name} spec: {e:?}")))?;
            let launch =
                read_launch(l).map_err(|e| Error::Artifact(format!("{name} launch: {e:?}")))?;
            if launch
                .params
                .iter()
                .any(|p| matches!(p.kind, CoreParamKind::PeerPtrTable { .. }))
            {
                return Err(Error::Input(format!("{name} needs a peer table")));
            }
            let id = sha256_hex(kernel.emit());
            let candidate =
                build_candidate(&op, &launch, name, name, &id, "verify-step", &dimensions)
                    .map_err(|e| Error::Input(format!("{name}: {e}")))?;
            let [decl] = candidate.launches.as_slice() else {
                return Err(Error::Artifact(format!("{name} expected one launch")));
            };
            let mut action = json!(decl);
            let param = st.bindings.len() + st.axis;
            if layer.grid_from_axis {
                // The checker established equality of the launch frames after
                // substitution. Check the wire encoding as well, since it
                // includes fields derived from each individual operator spec.
                let x = &mut action["action"]["Kernel"]["grid"][0];
                if *x != json!({"Const":b.min}) {
                    return Err(Error::Artifact(format!(
                        "{name} grid mismatch at {}",
                        b.min
                    )));
                }
                *x = json!({"Param":param});
            } else if st.buckets.len() > 1 {
                action["when"] = json!({"param":param,"min":b.min,"max":b.max});
            }
            if let Some(r) = &st.reduction {
                shard(&mut action["action"]["Kernel"], r)?;
            }
            if layer.grid_from_axis && launches.first().is_some_and(|first| first != &action) {
                return Err(Error::Artifact(format!("{name} ABI mismatch at {}", b.min)));
            }
            launches.push(action);
        }
        Ok(Self {
            dimensions,
            launches,
        })
    }
}

pub(super) struct Layout {
    pub(super) tables: Vec<LaunchTable>,
    pub(super) buffers: Vec<Value>,
    pub(super) states: Vec<Value>,
    pub(super) ids: Vec<usize>,
    offsets: Vec<Value>,
}

impl Layout {
    pub(super) fn new(manifest: &Manifest, checked: &CheckedStep<'_>) -> Result<Self, Error> {
        let step = checked.step();
        let mut used = BTreeSet::new();
        let mut tables = Vec::with_capacity(step.stages.len());
        for (i, (stage, ks)) in step.stages.iter().zip(checked.kernels()).enumerate() {
            used.extend(stage.bindings.iter().map(|b| b.slot));
            if manifest.stages[i].grid_from_axis
                && step_cert::specialization::parameterize(checked, i).is_none()
            {
                return Err(Error::Check(StepError {
                    stage: i,
                    issue: Issue::NonuniformGrid,
                }));
            }
            tables.push(LaunchTable::lower(
                &manifest.stages[i],
                stage,
                ks,
                step.maxima.len(),
            )?);
        }
        let mut out = Self {
            tables,
            buffers: vec![],
            states: vec![],
            ids: vec![0; step.slots.len()],
            offsets: vec![json!({"Const":0}); step.slots.len()],
        };
        let mut components = BTreeSet::new();
        for slot in &step.slots {
            if let Role::Concat { left, right } = slot.role {
                components.extend([left, right]);
            }
        }
        for (i, (decl, slot)) in manifest.slots.iter().zip(&step.slots).enumerate() {
            if !used.contains(&i) {
                return Err(Error::Input(format!(
                    "slot {i} ({}) is never bound",
                    decl.name
                )));
            }
            if components.contains(&i) {
                continue;
            }
            let name = &decl.name;
            let kind = match slot.role {
                Role::Input => json!({"Io":"In"}),
                Role::Output => json!({"Io":"Out"}),
                Role::Scratch | Role::Concat { .. } => json!("Workspace"),
                Role::Paged { .. } => {
                    let [Axis::Fixed(words)] = slot.shape.as_slice() else {
                        return Err(Error::Input(format!("{name} needs a fixed page shape")));
                    };
                    let bytes = words * 4;
                    out.ids[i] = out.states.len();
                    out.states
                        .push(json!({"name":name, "export":false, "shard":null,
                        "kind":{"Paged":{"bytes_per_token":bytes,"tokens_per_page":1}}}));
                    continue;
                }
            };
            let dtype = dtype(decl.dtype)?;
            let mut bytes = dtype
                .byte_width()
                .ok_or_else(|| Error::Input(format!("{name} storage")))?;
            let mut shape = Vec::new();
            for &axis in &slot.shape {
                let (bound, dim) = match axis {
                    Axis::Fixed(n) => (Some(n), json!({"Const":n})),
                    Axis::Rows { dim, width } => {
                        let expr = if width == 1 {
                            json!({"Var":dim})
                        } else {
                            json!({"Mul":[{"Var":dim},{"Const":width}]})
                        };
                        (step.maxima[dim].checked_mul(width), expr)
                    }
                };
                bytes = bound
                    .and_then(|n| bytes.checked_mul(n))
                    .ok_or_else(|| Error::Input(format!("{name} size exceeds u64")))?;
                shape.push(dim);
            }
            out.ids[i] = out.buffers.len();
            if let Role::Concat { left, right } = slot.role {
                out.ids[left] = out.ids[i];
                out.ids[right] = out.ids[i];
                // A checked F32 pair has two equally sized, contiguous halves.
                out.offsets[right] = json!({"Mul":[shape[0],{"Const":2}]});
            }
            out.buffers.push(
                json!({"name":name, "kind":kind, "dtype":dtype, "shape":shape, "export":false}),
            );
        }
        Ok(out)
    }

    pub(super) fn signature(
        &self,
        manifest: &Manifest,
        st: &Stage<'_>,
        physical: &step_cert::layout::Layout,
    ) -> Result<(Vec<Value>, Vec<Value>), Error> {
        let mut params = Vec::new();
        let mut args = Vec::new();
        for binding in &st.bindings {
            let d = &manifest.slots[binding.slot];
            let id = self.ids[binding.slot];
            let (kind, arg) = if let Some(page) = binding.page {
                let offset = physical
                    .page_offset(page)
                    .ok_or_else(|| Error::Input(format!("{} state offset overflow", d.name)))?;
                (
                    json!("State"),
                    json!({"State":{"state":id,"byte_offset":{"Const":offset}}}),
                )
            } else {
                (
                    json!({"Buffer":{"dtype":dtype(d.dtype)?}}),
                    json!({"Buffer":{"buf":id,"byte_offset":self.offsets[binding.slot]}}),
                )
            };
            params.push(json!({"name":d.name,"kind":kind,"access":format!("{:?}",binding.access)}));
            args.push(arg);
        }
        for (i, d) in manifest.domains.iter().enumerate() {
            params.push(json!({"name":d.name,"kind":"Dim","access":"In"}));
            args.push(json!({"Dim":{"Var":i}}));
        }
        Ok((params, args))
    }
}

fn shard(kernel: &mut Value, r: &Reduction) -> Result<(), Error> {
    let stride = step_cert::tensor::rank_stride(r)
        .ok_or_else(|| Error::Input("rank stride overflow".into()))?;
    let args = kernel["args"]
        .as_array_mut()
        .ok_or_else(|| Error::Artifact("missing partial sum arguments".into()))?;
    let mut ports = [false; 2];
    for arg in args {
        let port = arg.pointer("/Slice/resource/Param").and_then(Value::as_u64);
        match port {
            Some(0) => {
                ports[0] = true;
                arg["Slice"]["byte_offset"] = json!({"Mul":[{"Rank":0},{"Const":stride}]});
            }
            Some(1) => {
                ports[1] = true;
                arg["Slice"]["resource"] = json!({"Local":0});
            }
            _ => {
                return Err(Error::Input(
                    "expected two ordinary F32 partial sum pointers".into(),
                ));
            }
        }
    }
    if ports != [true, true] {
        return Err(Error::Input(
            "partial sum needs both input and output".into(),
        ));
    }
    Ok(())
}
