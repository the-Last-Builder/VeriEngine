//! Parameter ABI binding resolution.

use super::ParseError;
use crate::ptx::ast::{PtxEntry, ptx_param_width_bits};
use std::collections::{BTreeMap, BTreeSet};
use verikernel_spec_io::{
    BufferAccess, LaunchBinding, OpSpec, ParamSpec, SpecDType, SymmetricBufferView, SyncChannelKind,
};

/// Role of an auxiliary multi-GPU `.sys` synchronization channel parameter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SyncParamRole {
    /// Per-CTA persistent monotonic step-epoch array (`u32[max_ctas]`).
    Epoch,
    /// `u64[W]` peer mailbox pointer table (`BufferKind::Peer`).
    MailboxPeerTable,
    /// Local persistent mailbox array (`u32[max_ctas * W]`).
    MailboxLocalBuf,
    /// Hopper `sm_90a` NVSwitch multicast counter pointer (`u32[max_ctas]`).
    MulticastCounter,
    /// Local unicast view of the multicast counter (`u32[max_ctas]`).
    MulticastLocalBuf,
}

/// Resolved ABI binding target for a single PTX `.entry` parameter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ResolvedParamTarget {
    /// Bound to `spec.params[spec_idx]`.
    SpecParam { spec_idx: usize },
    /// Constant zero scalar injected via `launch.arg_map` (`"zero"`).
    ZeroConst,
    /// Host-encoded 128-byte `CUtensorMap` descriptor bound to `launch.tensor_maps[&map_name]`,
    /// backed by `spec.params[spec_idx]` (`ParamSpec::Buffer`).
    TensorMap { spec_idx: usize, map_name: String },
    /// Multi-GPU SPMD device rank scalar (`0 <= rank < W`).
    MultiGpuRank,
    /// Multi-GPU symmetric buffer view (`LocalSlice`, `PeerTable`, or `Multicast`) backed by
    /// `spec.params[spec_idx]`.
    MultiGpuView {
        spec_idx: usize,
        view: SymmetricBufferView,
    },
    /// Multi-GPU persistent `.sys` sync channel or step-epoch parameter.
    MultiGpuSyncParam {
        channel_name: String,
        role: SyncParamRole,
    },
}

/// Resolved target for one positional PTX entry parameter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedEntryParam {
    pub ptx_name: String,
    pub target: ResolvedParamTarget,
}

/// Resolves every positional `.entry` parameter in `entry.params` against `spec.params` and
/// `launch.arg_map`, enforcing ABI bit-width and scalar-type soundness.
pub fn resolve_entry_params(
    entry: &PtxEntry,
    spec: &OpSpec,
    launch: &LaunchBinding,
) -> Result<Vec<ResolvedEntryParam>, ParseError> {
    if !launch.arg_map.is_empty() && launch.arg_map.len() != entry.params.len() {
        return Err(ParseError::new(
            1,
            format!(
                "launch.arg_map length ({}) disagrees with PTX `.entry {}` param count ({})",
                launch.arg_map.len(),
                entry.name,
                entry.params.len()
            ),
        ));
    }

    let spec_index_by_name: BTreeMap<&str, usize> = spec
        .params
        .iter()
        .enumerate()
        .map(|(idx, p)| (p.name(), idx))
        .collect();

    let mut sync_param_map: BTreeMap<&str, (String, SyncParamRole)> = BTreeMap::new();
    if let Some(mg) = &launch.multi_gpu {
        if mg.sync_channels.len() > 1 {
            return Err(ParseError::new(
                1,
                format!(
                    "multi_gpu.sync_channels supports at most 1 sync channel per kernel, got {}",
                    mg.sync_channels.len()
                ),
            ));
        }
        for (ch_name, ch_decl) in &mg.sync_channels {
            sync_param_map.insert(
                ch_decl.epoch_param.as_str(),
                (ch_name.clone(), SyncParamRole::Epoch),
            );
            match &ch_decl.kind {
                SyncChannelKind::PeerMailbox {
                    peer_table_param,
                    local_buf_param,
                } => {
                    sync_param_map.insert(
                        peer_table_param.as_str(),
                        (ch_name.clone(), SyncParamRole::MailboxPeerTable),
                    );
                    sync_param_map.insert(
                        local_buf_param.as_str(),
                        (ch_name.clone(), SyncParamRole::MailboxLocalBuf),
                    );
                }
                SyncChannelKind::MulticastCounter {
                    mc_param,
                    local_buf_param,
                } => {
                    sync_param_map.insert(
                        mc_param.as_str(),
                        (ch_name.clone(), SyncParamRole::MulticastCounter),
                    );
                    sync_param_map.insert(
                        local_buf_param.as_str(),
                        (ch_name.clone(), SyncParamRole::MulticastLocalBuf),
                    );
                }
            }
        }
    }

    let mut resolved = Vec::with_capacity(entry.params.len());
    let mut seen_writable_spec_bufs: BTreeSet<(usize, u8)> = BTreeSet::new();
    for (idx, ptx_param) in entry.params.iter().enumerate() {
        let mapped_name = launch
            .arg_map
            .get(idx)
            .map(String::as_str)
            .unwrap_or(ptx_param.name.as_str());

        if let Some(tmap_binding) = launch.tensor_maps.get(mapped_name) {
            let is_by_value_tmap = ptx_param.dtype == "b8"
                && ptx_param.array_len == Some(128)
                && ptx_param.align.unwrap_or(0) >= 64;
            if !is_by_value_tmap {
                return Err(ParseError::new(
                    1,
                    format!(
                        "PTX parameter `{}` bound to tensor map `{mapped_name}` must be `.param .align 64 .b8 [128]`, got align={:?} .{}[{:?}]",
                        ptx_param.name, ptx_param.align, ptx_param.dtype, ptx_param.array_len
                    ),
                ));
            }
            let Some(&spec_idx) = spec_index_by_name.get(tmap_binding.buffer.as_str()) else {
                return Err(ParseError::new(
                    1,
                    format!(
                        "tensor map `{mapped_name}` references unknown OpSpec buffer `{}`",
                        tmap_binding.buffer
                    ),
                ));
            };
            let ParamSpec::Buffer { name, access, .. } = &spec.params[spec_idx] else {
                return Err(ParseError::new(
                    1,
                    format!(
                        "tensor map `{mapped_name}` references non-buffer OpSpec parameter `{}`",
                        tmap_binding.buffer
                    ),
                ));
            };
            if matches!(access, BufferAccess::Out | BufferAccess::InOut)
                && !seen_writable_spec_bufs.insert((spec_idx, 0))
            {
                return Err(ParseError::new(
                    1,
                    format!(
                        "PTX tensor map parameter `{}` aliases writable OpSpec buffer `{name}` already bound to another parameter",
                        ptx_param.name
                    ),
                ));
            }
            resolved.push(ResolvedEntryParam {
                ptx_name: ptx_param.name.clone(),
                target: ResolvedParamTarget::TensorMap {
                    spec_idx,
                    map_name: mapped_name.to_string(),
                },
            });
            continue;
        }

        if ptx_param.array_len.is_some() {
            return Err(ParseError::new(
                1,
                format!(
                    "PTX parameter `{}` uses unsupported `.param` array syntax (declare it in `launch.tensor_maps` for 128B TMA descriptors)",
                    ptx_param.name
                ),
            ));
        }

        if let Some(mg) = &launch.multi_gpu {
            if mapped_name == mg.rank_param {
                if !matches!(ptx_param.dtype.as_str(), "u32" | "s32" | "b32") {
                    return Err(ParseError::new(
                        1,
                        format!(
                            "PTX rank parameter `{}` must have 32-bit integer type, got `.{}`",
                            ptx_param.name, ptx_param.dtype
                        ),
                    ));
                }
                resolved.push(ResolvedEntryParam {
                    ptx_name: ptx_param.name.clone(),
                    target: ResolvedParamTarget::MultiGpuRank,
                });
                continue;
            }
            if let Some(view) = mg.buffer_views.get(mapped_name) {
                if !matches!(ptx_param.dtype.as_str(), "u64" | "b64") {
                    return Err(ParseError::new(
                        1,
                        format!(
                            "PTX multi-GPU buffer view parameter `{}` must have 64-bit pointer type `.u64`/`.b64`, got `.{}`",
                            ptx_param.name, ptx_param.dtype
                        ),
                    ));
                }
                let bname = view.buffer_name();
                let Some(&spec_idx) = spec_index_by_name.get(bname) else {
                    return Err(ParseError::new(
                        1,
                        format!(
                            "multi_gpu.buffer_views[`{mapped_name}`] references unknown OpSpec buffer `{bname}`"
                        ),
                    ));
                };
                let ParamSpec::Buffer { name, access, .. } = &spec.params[spec_idx] else {
                    return Err(ParseError::new(
                        1,
                        format!(
                            "multi_gpu.buffer_views[`{mapped_name}`] references non-buffer OpSpec parameter `{bname}`"
                        ),
                    ));
                };
                let view_tag = match view {
                    SymmetricBufferView::LocalSlice { .. } => 0,
                    SymmetricBufferView::PeerTable { .. } => 1,
                    SymmetricBufferView::Multicast { .. } => 2,
                };
                if matches!(access, BufferAccess::Out | BufferAccess::InOut)
                    && !seen_writable_spec_bufs.insert((spec_idx, view_tag))
                {
                    return Err(ParseError::new(
                        1,
                        format!(
                            "PTX parameter `{}` aliases writable OpSpec buffer `{name}` with identical view kind",
                            ptx_param.name
                        ),
                    ));
                }
                resolved.push(ResolvedEntryParam {
                    ptx_name: ptx_param.name.clone(),
                    target: ResolvedParamTarget::MultiGpuView {
                        spec_idx,
                        view: view.clone(),
                    },
                });
                continue;
            }
            if let Some((channel_name, role)) = sync_param_map.get(mapped_name) {
                if !matches!(ptx_param.dtype.as_str(), "u64" | "b64") {
                    return Err(ParseError::new(
                        1,
                        format!(
                            "PTX sync channel parameter `{}` must have 64-bit pointer type `.u64`/`.b64`, got `.{}`",
                            ptx_param.name, ptx_param.dtype
                        ),
                    ));
                }
                resolved.push(ResolvedEntryParam {
                    ptx_name: ptx_param.name.clone(),
                    target: ResolvedParamTarget::MultiGpuSyncParam {
                        channel_name: channel_name.clone(),
                        role: *role,
                    },
                });
                continue;
            }
        }

        if mapped_name == "zero" {
            if !matches!(
                ptx_param.dtype.as_str(),
                "u32" | "s32" | "b32" | "u64" | "s64" | "b64"
            ) {
                return Err(ParseError::new(
                    1,
                    format!(
                        "PTX parameter `{}` mapped to `zero` has unsupported dtype `.{}` (expected 32/64-bit integer)",
                        ptx_param.name, ptx_param.dtype
                    ),
                ));
            }
            resolved.push(ResolvedEntryParam {
                ptx_name: ptx_param.name.clone(),
                target: ResolvedParamTarget::ZeroConst,
            });
            continue;
        }

        let Some(&spec_idx) = spec_index_by_name.get(mapped_name) else {
            return Err(ParseError::new(
                1,
                format!(
                    "PTX parameter `{}` (mapped to `{mapped_name}`) is not declared in OpSpec.params",
                    ptx_param.name
                ),
            ));
        };

        match &spec.params[spec_idx] {
            ParamSpec::Buffer { name, access, .. } => {
                if !matches!(ptx_param.dtype.as_str(), "u64" | "b64") {
                    return Err(ParseError::new(
                        1,
                        format!(
                            "PTX parameter `{}` bound to buffer `{name}` must have 64-bit pointer type `.u64`/`.b64`, got `.{}`",
                            ptx_param.name, ptx_param.dtype
                        ),
                    ));
                }
                if matches!(access, BufferAccess::Out | BufferAccess::InOut)
                    && !seen_writable_spec_bufs.insert((spec_idx, 0))
                {
                    return Err(ParseError::new(
                        1,
                        format!(
                            "PTX parameter `{}` aliases writable OpSpec buffer `{name}` already bound to another parameter",
                            ptx_param.name
                        ),
                    ));
                }
            }
            ParamSpec::Scalar { name, dtype, .. } => {
                if matches!(dtype, SpecDType::E2m1x2) {
                    return Err(ParseError::new(
                        1,
                        format!(
                            "scalar parameter `{name}` cannot use sub-byte packed dtype `e2m1x2`"
                        ),
                    ));
                }
                let expected_bits = dtype.elem_bytes().saturating_mul(8);
                let actual_bits = ptx_param_width_bits(&ptx_param.dtype);
                if actual_bits != Some(expected_bits) {
                    return Err(ParseError::new(
                        1,
                        format!(
                            "PTX parameter `{}` bound to scalar `{name}` ({dtype:?}, {expected_bits}-bit) has incompatible type `.{}`",
                            ptx_param.name, ptx_param.dtype
                        ),
                    ));
                }
            }
        }

        resolved.push(ResolvedEntryParam {
            ptx_name: ptx_param.name.clone(),
            target: ResolvedParamTarget::SpecParam { spec_idx },
        });
    }

    Ok(resolved)
}
