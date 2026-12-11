//! Pure-CPU recursive `WeightBind` materialization plan and parallel `pread` execution.

use makos_step::{DType, Diagnostic};

use super::{HostTensors, RankAssignment, ShardAxis, WeightBind, checked_shape_product};

/// Maximum concurrent worker threads performing parallel `pread` reads into a host buffer.
const MAX_PREAD_WORKERS: usize = 4;
/// Minimum byte length before splitting a host read across multiple `pread` worker threads.
const MIN_PARALLEL_PREAD_BYTES: usize = 256 * 1024;

// ============================================================================
// Pure-CPU Recursive `WeightBind` Materialization Plan & Parallel `pread`
// ============================================================================

/// Evaluated descriptor of a bound weight tensor after resolving `WeightBind` + `RankAssignment`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedWeightPlan {
    pub dtype: DType,
    pub shape: Vec<u64>,
    pub total_bytes: usize,
    /// Ordered contiguous copy segments `(source_tensor, src_byte_offset, dst_byte_offset, len)`.
    pub segments: Vec<CopySegment>,
}

/// One contiguous byte range copy from a named checkpoint tensor into a destination buffer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CopySegment {
    pub source_name: String,
    pub src_offset: u64,
    pub dst_offset: usize,
    pub len: usize,
}

/// Resolves a recursive [`WeightBind`] against `tensors` and `ranks` into validated metadata
/// and exact contiguous byte copy segments, checking expected `dtype` and `expected_bytes`.
pub fn resolve_weight_bind(
    buffer_name: &str,
    bind: &WeightBind,
    expected_dtype: DType,
    expected_bytes: u64,
    tensors: &dyn HostTensors,
    ranks: &RankAssignment,
) -> Result<ResolvedWeightPlan, Diagnostic> {
    let plan = resolve_node(buffer_name, bind, tensors, ranks, 0)?;
    if plan.dtype != expected_dtype {
        return Err(Diagnostic::weight_artifact(
            format!("buffers.{buffer_name}.dtype"),
            format!("{expected_dtype:?}"),
            format!("{:?}", plan.dtype),
            "bound checkpoint tensor dtype does not match buffer declaration",
        ));
    }
    if plan.total_bytes as u64 != expected_bytes {
        return Err(Diagnostic::weight_artifact(
            format!("buffers.{buffer_name}.size_bytes"),
            format!("{expected_bytes} bytes"),
            format!("{} bytes (shape {:?})", plan.total_bytes, plan.shape),
            "bound checkpoint tensor byte size does not match buffer declaration",
        ));
    }
    Ok(plan)
}

fn resolve_node(
    subject: &str,
    bind: &WeightBind,
    tensors: &dyn HostTensors,
    ranks: &RankAssignment,
    base_dst_offset: usize,
) -> Result<ResolvedWeightPlan, Diagnostic> {
    match bind {
        WeightBind::Tensor { source_name, shard } => {
            let meta = tensors.meta(source_name)?;
            let elem_bytes = meta.dtype.scalar_bytes().ok_or_else(|| {
                Diagnostic::weight_artifact(
                    source_name,
                    "byte-addressable tensor dtype",
                    format!("{:?}", meta.dtype),
                    "sub-byte tensor dtype must be stored packed as U8",
                )
            })? as u64;

            match shard {
                None => {
                    let len = usize::try_from(meta.byte_len).map_err(|_| {
                        Diagnostic::weight_artifact(
                            source_name,
                            "size in usize",
                            meta.byte_len.to_string(),
                            "overflow",
                        )
                    })?;
                    Ok(ResolvedWeightPlan {
                        dtype: meta.dtype,
                        shape: meta.shape,
                        total_bytes: len,
                        segments: vec![CopySegment {
                            source_name: source_name.clone(),
                            src_offset: 0,
                            dst_offset: base_dst_offset,
                            len,
                        }],
                    })
                }
                Some(ws) => {
                    let (rank, world) = ranks.resolve(&ws.group)?;
                    if meta.shape.is_empty() {
                        return Err(Diagnostic::weight_artifact(
                            source_name,
                            "rank >= 1 tensor for sharding",
                            "scalar shape []",
                            "cannot shard a 0-D tensor",
                        ));
                    }
                    let axis_idx = match ws.axis {
                        ShardAxis::Row => 0usize,
                        ShardAxis::Col => {
                            if meta.shape.len() < 2 {
                                return Err(Diagnostic::weight_artifact(
                                    source_name,
                                    "rank >= 2 tensor for Col sharding",
                                    format!("shape {:?}", meta.shape),
                                    "column sharding requires at least 2 dimensions",
                                ));
                            }
                            meta.shape.len() - 1
                        }
                    };
                    let axis_len = meta.shape[axis_idx];
                    if !axis_len.is_multiple_of(u64::from(world)) {
                        return Err(Diagnostic::weight_artifact(
                            source_name,
                            format!(
                                "axis {axis_idx} divisible by group `{}` size {world}",
                                ws.group
                            ),
                            axis_len.to_string(),
                            "tensor sharding dimension is not evenly divisible by group size",
                        ));
                    }
                    let local_axis = axis_len / u64::from(world);
                    let mut out_shape = meta.shape.clone();
                    out_shape[axis_idx] = local_axis;
                    let total_bytes = usize::try_from(
                        checked_shape_product(&out_shape)
                            .and_then(|e| e.checked_mul(elem_bytes))
                            .ok_or_else(|| {
                                Diagnostic::weight_artifact(
                                    source_name,
                                    "size in u64",
                                    "overflow",
                                    "shard size overflow",
                                )
                            })?,
                    )
                    .map_err(|_| {
                        Diagnostic::weight_artifact(
                            source_name,
                            "size in usize",
                            "overflow",
                            "shard size overflow",
                        )
                    })?;

                    let mut segments = Vec::new();
                    match ws.axis {
                        ShardAxis::Row => {
                            let src_offset = u64::from(rank) * (total_bytes as u64);
                            segments.push(CopySegment {
                                source_name: source_name.clone(),
                                src_offset,
                                dst_offset: base_dst_offset,
                                len: total_bytes,
                            });
                        }
                        ShardAxis::Col => {
                            let outer_rows = checked_shape_product(&meta.shape[..axis_idx])
                                .ok_or_else(|| {
                                    Diagnostic::weight_artifact(
                                        source_name,
                                        "outer rows in u64",
                                        "overflow",
                                        "overflow",
                                    )
                                })?;
                            let full_row_bytes =
                                axis_len.checked_mul(elem_bytes).ok_or_else(|| {
                                    Diagnostic::weight_artifact(
                                        source_name,
                                        "full row bytes in u64",
                                        "overflow",
                                        "col shard row stride overflow",
                                    )
                                })?;
                            let local_row_u64 =
                                local_axis.checked_mul(elem_bytes).ok_or_else(|| {
                                    Diagnostic::weight_artifact(
                                        source_name,
                                        "local row bytes in u64",
                                        "overflow",
                                        "col shard local row stride overflow",
                                    )
                                })?;
                            let local_row_bytes = usize::try_from(local_row_u64).map_err(|_| {
                                Diagnostic::weight_artifact(
                                    source_name,
                                    "local row bytes in usize",
                                    local_row_u64.to_string(),
                                    "col shard local row stride exceeds usize",
                                )
                            })?;
                            let col_byte_start =
                                u64::from(rank).checked_mul(local_row_u64).ok_or_else(|| {
                                    Diagnostic::weight_artifact(
                                        source_name,
                                        "col byte offset in u64",
                                        "overflow",
                                        "col shard byte offset overflow",
                                    )
                                })?;
                            for row in 0..outer_rows {
                                let row_usize = usize::try_from(row).map_err(|_| {
                                    Diagnostic::weight_artifact(
                                        source_name,
                                        "row index in usize",
                                        row.to_string(),
                                        "col shard row index exceeds usize",
                                    )
                                })?;
                                let src_offset = row
                                    .checked_mul(full_row_bytes)
                                    .and_then(|v| v.checked_add(col_byte_start))
                                    .ok_or_else(|| {
                                        Diagnostic::weight_artifact(
                                            source_name,
                                            "src offset in u64",
                                            "overflow",
                                            "col shard src offset overflow",
                                        )
                                    })?;
                                let dst_offset = row_usize
                                    .checked_mul(local_row_bytes)
                                    .and_then(|v| base_dst_offset.checked_add(v))
                                    .ok_or_else(|| {
                                        Diagnostic::weight_artifact(
                                            source_name,
                                            "dst offset in usize",
                                            "overflow",
                                            "col shard dst offset overflow",
                                        )
                                    })?;
                                segments.push(CopySegment {
                                    source_name: source_name.clone(),
                                    src_offset,
                                    dst_offset,
                                    len: local_row_bytes,
                                });
                            }
                        }
                    }

                    Ok(ResolvedWeightPlan {
                        dtype: meta.dtype,
                        shape: out_shape,
                        total_bytes,
                        segments,
                    })
                }
            }
        }
        WeightBind::ByGroup { group, per_rank } => {
            let (rank, world) = ranks.resolve(group)?;
            if per_rank.len() != world as usize {
                return Err(Diagnostic::weight_artifact(
                    subject,
                    format!("{world} ByGroup entries for `{group}`"),
                    per_rank.len().to_string(),
                    "ByGroup binding length does not match rank assignment world size",
                ));
            }
            resolve_node(
                subject,
                &per_rank[rank as usize],
                tensors,
                ranks,
                base_dst_offset,
            )
        }
        WeightBind::Concat { sources, axis } => {
            let axis = *axis as usize;
            let mut sub_plans = Vec::with_capacity(sources.len());
            for src in sources {
                sub_plans.push(resolve_node(subject, src, tensors, ranks, 0)?);
            }
            let first = sub_plans.first().ok_or_else(|| {
                Diagnostic::weight_artifact(
                    subject,
                    ">= 1 source",
                    "0 sources",
                    "empty Concat binding",
                )
            })?;
            let dtype = first.dtype;
            let ndim = first.shape.len();
            if axis >= ndim {
                return Err(Diagnostic::weight_artifact(
                    subject,
                    format!("concat axis < {ndim}"),
                    axis.to_string(),
                    "Concat axis out of bounds for source tensor rank",
                ));
            }
            let mut out_shape = first.shape.clone();
            out_shape[axis] = 0;
            for sp in &sub_plans {
                if sp.dtype != dtype {
                    return Err(Diagnostic::weight_artifact(
                        subject,
                        format!("matching Concat dtype {dtype:?}"),
                        format!("{:?}", sp.dtype),
                        "Concat sources have mismatched dtypes",
                    ));
                }
                if sp.shape.len() != ndim {
                    return Err(Diagnostic::weight_artifact(
                        subject,
                        format!("rank {ndim}"),
                        format!("rank {}", sp.shape.len()),
                        "Concat sources have mismatched tensor ranks",
                    ));
                }
                for (d, &expected_dim) in out_shape.iter().enumerate().take(ndim) {
                    if d != axis && sp.shape[d] != expected_dim {
                        return Err(Diagnostic::weight_artifact(
                            subject,
                            format!("matching dim[{d}] = {expected_dim}"),
                            sp.shape[d].to_string(),
                            "Concat sources have mismatched non-concat dimension",
                        ));
                    }
                }
                out_shape[axis] = out_shape[axis].checked_add(sp.shape[axis]).ok_or_else(|| {
                    Diagnostic::weight_artifact(
                        subject,
                        "concat axis length fitting in u64",
                        "overflow",
                        "Concat output axis dimension overflow",
                    )
                })?;
            }

            let elem_bytes = dtype.scalar_bytes().ok_or_else(|| {
                Diagnostic::weight_artifact(
                    subject,
                    "byte-addressable dtype for Concat",
                    format!("{dtype:?}"),
                    "sub-byte dtype cannot be concatenated directly",
                )
            })? as usize;
            let outer_u64 = checked_shape_product(&out_shape[..axis]).ok_or_else(|| {
                Diagnostic::weight_artifact(
                    subject,
                    "outer product fitting in u64",
                    format!("{out_shape:?}"),
                    "Concat outer dimension product overflow",
                )
            })?;
            let inner_u64 = checked_shape_product(&out_shape[axis + 1..]).ok_or_else(|| {
                Diagnostic::weight_artifact(
                    subject,
                    "inner product fitting in u64",
                    format!("{out_shape:?}"),
                    "Concat inner dimension product overflow",
                )
            })?;
            let outer = usize::try_from(outer_u64).map_err(|_| {
                Diagnostic::weight_artifact(
                    subject,
                    "outer dims in usize",
                    outer_u64.to_string(),
                    "Concat outer dimension exceeds usize",
                )
            })?;
            let inner = usize::try_from(inner_u64).map_err(|_| {
                Diagnostic::weight_artifact(
                    subject,
                    "inner dims in usize",
                    inner_u64.to_string(),
                    "Concat inner dimension exceeds usize",
                )
            })?;
            let out_axis_usize = usize::try_from(out_shape[axis]).map_err(|_| {
                Diagnostic::weight_artifact(
                    subject,
                    "concat axis in usize",
                    out_shape[axis].to_string(),
                    "Concat axis length exceeds usize",
                )
            })?;
            let out_row_bytes = out_axis_usize
                .checked_mul(inner)
                .and_then(|v| v.checked_mul(elem_bytes))
                .ok_or_else(|| {
                    Diagnostic::weight_artifact(
                        subject,
                        "row byte stride fitting in usize",
                        "overflow",
                        "Concat output row byte stride overflow",
                    )
                })?;
            let total_bytes = outer.checked_mul(out_row_bytes).ok_or_else(|| {
                Diagnostic::weight_artifact(
                    subject,
                    "total bytes fitting in usize",
                    "overflow",
                    "Concat total byte size overflow",
                )
            })?;

            let mut segments = Vec::new();
            let mut axis_byte_cursor = 0usize;
            for sp in &sub_plans {
                let sp_axis = usize::try_from(sp.shape[axis]).map_err(|_| {
                    Diagnostic::weight_artifact(
                        subject,
                        "source concat axis in usize",
                        sp.shape[axis].to_string(),
                        "Concat source axis exceeds usize",
                    )
                })?;
                let slice_row_bytes = sp_axis
                    .checked_mul(inner)
                    .and_then(|v| v.checked_mul(elem_bytes))
                    .ok_or_else(|| {
                        Diagnostic::weight_artifact(
                            subject,
                            "slice row bytes fitting in usize",
                            "overflow",
                            "Concat source slice row byte stride overflow",
                        )
                    })?;
                let dst_base = base_dst_offset
                    .checked_add(axis_byte_cursor)
                    .ok_or_else(|| {
                        Diagnostic::weight_artifact(
                            subject,
                            "destination offset fitting in usize",
                            "overflow",
                            "Concat destination offset overflow",
                        )
                    })?;
                remap_strided_segments(
                    &sp.segments,
                    slice_row_bytes,
                    out_row_bytes,
                    dst_base,
                    &mut segments,
                );
                axis_byte_cursor =
                    axis_byte_cursor
                        .checked_add(slice_row_bytes)
                        .ok_or_else(|| {
                            Diagnostic::weight_artifact(
                                subject,
                                "axis byte cursor fitting in usize",
                                "overflow",
                                "Concat axis cursor overflow",
                            )
                        })?;
            }

            Ok(ResolvedWeightPlan {
                dtype,
                shape: out_shape,
                total_bytes,
                segments,
            })
        }
        WeightBind::Interleave {
            sources,
            group_size,
        } => {
            let group_size = *group_size as usize;
            let mut sub_plans = Vec::with_capacity(sources.len());
            for src in sources {
                sub_plans.push(resolve_node(subject, src, tensors, ranks, 0)?);
            }
            let first = sub_plans.first().ok_or_else(|| {
                Diagnostic::weight_artifact(
                    subject,
                    ">= 1 source",
                    "0 sources",
                    "empty Interleave binding",
                )
            })?;
            let dtype = first.dtype;
            let elem_bytes = dtype.scalar_bytes().ok_or_else(|| {
                Diagnostic::weight_artifact(
                    subject,
                    "byte-addressable dtype for Interleave",
                    format!("{dtype:?}"),
                    "sub-byte dtype cannot be interleaved directly",
                )
            })? as usize;
            if first.shape.is_empty() {
                return Err(Diagnostic::weight_artifact(
                    subject,
                    "rank >= 1 tensor",
                    "scalar",
                    "Interleave requires rank >= 1 tensors",
                ));
            }
            let dim0 = usize::try_from(first.shape[0]).map_err(|_| {
                Diagnostic::weight_artifact(
                    subject,
                    "dim[0] fitting in usize",
                    first.shape[0].to_string(),
                    "Interleave dim[0] exceeds usize",
                )
            })?;
            if group_size == 0 || !dim0.is_multiple_of(group_size) {
                return Err(Diagnostic::weight_artifact(
                    subject,
                    format!("dim[0] divisible by group_size {group_size}"),
                    dim0.to_string(),
                    "Interleave source dim[0] is not divisible by group_size",
                ));
            }
            for sp in &sub_plans {
                if sp.dtype != dtype || sp.shape != first.shape {
                    return Err(Diagnostic::weight_artifact(
                        subject,
                        format!("identical shape {:?} and dtype {dtype:?}", first.shape),
                        format!("shape {:?}, dtype {:?}", sp.shape, sp.dtype),
                        "Interleave sources must have identical shape and dtype",
                    ));
                }
            }

            let num_sources = sub_plans.len();
            let num_blocks = dim0 / group_size;
            let inner_u64 = checked_shape_product(&first.shape[1..]).ok_or_else(|| {
                Diagnostic::weight_artifact(
                    subject,
                    "inner product fitting in u64",
                    format!("{:?}", first.shape),
                    "Interleave inner dimension product overflow",
                )
            })?;
            let inner_elems = usize::try_from(inner_u64).map_err(|_| {
                Diagnostic::weight_artifact(
                    subject,
                    "inner elements fitting in usize",
                    inner_u64.to_string(),
                    "Interleave inner element count exceeds usize",
                )
            })?;
            let block_bytes = group_size
                .checked_mul(inner_elems)
                .and_then(|v| v.checked_mul(elem_bytes))
                .ok_or_else(|| {
                    Diagnostic::weight_artifact(
                        subject,
                        "interleave block bytes fitting in usize",
                        "overflow",
                        "Interleave block byte size overflow",
                    )
                })?;
            let out_stride_bytes = num_sources.checked_mul(block_bytes).ok_or_else(|| {
                Diagnostic::weight_artifact(
                    subject,
                    "interleave stride fitting in usize",
                    "overflow",
                    "Interleave output stride overflow",
                )
            })?;
            let out_dim0 = (dim0 as u64)
                .checked_mul(num_sources as u64)
                .ok_or_else(|| {
                    Diagnostic::weight_artifact(
                        subject,
                        "interleave dim[0] fitting in u64",
                        "overflow",
                        "Interleave output dim[0] overflow",
                    )
                })?;
            let mut out_shape = first.shape.clone();
            out_shape[0] = out_dim0;
            let total_bytes = num_blocks.checked_mul(out_stride_bytes).ok_or_else(|| {
                Diagnostic::weight_artifact(
                    subject,
                    "total bytes fitting in usize",
                    "overflow",
                    "Interleave total byte size overflow",
                )
            })?;

            let mut segments = Vec::new();
            for (src_idx, sp) in sub_plans.iter().enumerate() {
                let dst_base = src_idx
                    .checked_mul(block_bytes)
                    .and_then(|off| base_dst_offset.checked_add(off))
                    .ok_or_else(|| {
                        Diagnostic::weight_artifact(
                            subject,
                            "interleave dst offset fitting in usize",
                            "overflow",
                            "Interleave destination offset overflow",
                        )
                    })?;
                remap_strided_segments(
                    &sp.segments,
                    block_bytes,
                    out_stride_bytes,
                    dst_base,
                    &mut segments,
                );
            }

            Ok(ResolvedWeightPlan {
                dtype,
                shape: out_shape,
                total_bytes,
                segments,
            })
        }
    }
}

/// Remaps flat child segments (packed densely with row/block width `src_block_bytes`) into a
/// larger strided destination with stride `dst_stride_bytes` starting at `dst_base`.
fn remap_strided_segments(
    child_segments: &[CopySegment],
    src_block_bytes: usize,
    dst_stride_bytes: usize,
    dst_base: usize,
    out: &mut Vec<CopySegment>,
) {
    if src_block_bytes == 0 {
        return;
    }
    if src_block_bytes == dst_stride_bytes {
        for seg in child_segments {
            if seg.len == 0 {
                continue;
            }
            out.push(CopySegment {
                source_name: seg.source_name.clone(),
                src_offset: seg.src_offset,
                dst_offset: dst_base + seg.dst_offset,
                len: seg.len,
            });
        }
        return;
    }
    for seg in child_segments {
        let mut remaining = seg.len;
        let mut cur_child_dst = seg.dst_offset;
        let mut cur_src_off = seg.src_offset;
        while remaining > 0 {
            let block_idx = cur_child_dst / src_block_bytes;
            let in_block = cur_child_dst % src_block_bytes;
            let take = remaining.min(src_block_bytes - in_block);
            out.push(CopySegment {
                source_name: seg.source_name.clone(),
                src_offset: cur_src_off,
                dst_offset: dst_base + block_idx * dst_stride_bytes + in_block,
                len: take,
            });
            remaining -= take;
            cur_child_dst += take;
            cur_src_off += take as u64;
        }
    }
}

/// Materializes a [`ResolvedWeightPlan`] into a contiguous host buffer using multi-threaded
/// `pread` (used both in CPU tests and for host staging).
pub fn materialize_plan_to_host(
    plan: &ResolvedWeightPlan,
    tensors: &dyn HostTensors,
    dst: &mut [u8],
) -> Result<(), Diagnostic> {
    if dst.len() != plan.total_bytes {
        return Err(Diagnostic::caller_api(
            "materialize_plan_to_host",
            format!("{} bytes", plan.total_bytes),
            format!("{} bytes", dst.len()),
            "destination host slice length does not match resolved weight plan",
        ));
    }
    let mut ops: Vec<(&str, u64, usize, usize)> = plan
        .segments
        .iter()
        .filter(|s| s.len > 0)
        .map(|s| (s.source_name.as_str(), s.src_offset, s.dst_offset, s.len))
        .collect();
    ops.sort_by_key(|&(_, _, rel_dst, _)| rel_dst);
    read_disjoint_ops_to_host(tensors, &ops, dst)
}

/// Executes sorted non-overlapping host reads `(source_name, src_offset, rel_dst, len)` into
/// `dst`, automatically parallelizing large single-slice or multi-segment reads across scoped
/// worker threads with zero `unsafe`.
pub fn read_disjoint_ops_to_host(
    tensors: &dyn HostTensors,
    sorted_ops: &[(&str, u64, usize, usize)],
    dst: &mut [u8],
) -> Result<(), Diagnostic> {
    if sorted_ops.len() == 1 && sorted_ops[0].2 == 0 && sorted_ops[0].3 == dst.len() {
        parallel_pread_single_slice(tensors, sorted_ops[0].0, sorted_ops[0].1, dst)
    } else if sorted_ops.len() > 1 && dst.len() >= MIN_PARALLEL_PREAD_BYTES {
        parallel_pread_disjoint_ops(tensors, sorted_ops, dst)
    } else {
        read_disjoint_ops_serial(tensors, sorted_ops, dst)
    }
}

fn read_disjoint_ops_serial(
    tensors: &dyn HostTensors,
    sorted_ops: &[(&str, u64, usize, usize)],
    dst: &mut [u8],
) -> Result<(), Diagnostic> {
    for &(src_name, src_off, rel_dst, len) in sorted_ops {
        if len == 0 {
            continue;
        }
        if rel_dst > dst.len() || len > dst.len() - rel_dst {
            return Err(Diagnostic::weight_artifact(
                src_name,
                format!("segment within destination window ({} bytes)", dst.len()),
                format!("rel_dst={rel_dst}, len={len}"),
                "weight copy segment exceeds destination window",
            ));
        }
        tensors.read_into_host(src_name, src_off, &mut dst[rel_dst..rel_dst + len])?;
    }
    Ok(())
}

fn parallel_pread_single_slice(
    tensors: &dyn HostTensors,
    source_name: &str,
    src_offset: u64,
    dst: &mut [u8],
) -> Result<(), Diagnostic> {
    let workers = MAX_PREAD_WORKERS.min(dst.len().div_ceil(MIN_PARALLEL_PREAD_BYTES));
    if workers <= 1 {
        return tensors.read_into_host(source_name, src_offset, dst);
    }
    let chunk_size = dst.len().div_ceil(workers);
    let results: Vec<Result<(), Diagnostic>> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        for (idx, sub_slice) in dst.chunks_mut(chunk_size).enumerate() {
            let off = src_offset + (idx * chunk_size) as u64;
            handles.push(scope.spawn(move || tensors.read_into_host(source_name, off, sub_slice)));
        }
        handles
            .into_iter()
            .map(|h| {
                h.join().unwrap_or_else(|_| {
                    Err(Diagnostic::weight_artifact(
                        source_name,
                        "clean pread worker thread",
                        "thread panicked",
                        "weight pread worker panicked",
                    ))
                })
            })
            .collect()
    });
    for res in results {
        res?;
    }
    Ok(())
}

/// Executes sorted non-overlapping `pread` sub-operations (`(source_name, src_offset, rel_dst, len)`)
/// in parallel across up to [`MAX_PREAD_WORKERS`] scoped threads without any `unsafe` code.
fn parallel_pread_disjoint_ops(
    tensors: &dyn HostTensors,
    sorted_ops: &[(&str, u64, usize, usize)],
    dst: &mut [u8],
) -> Result<(), Diagnostic> {
    let total_bytes: usize = sorted_ops.iter().map(|&(_, _, _, len)| len).sum();
    let workers = MAX_PREAD_WORKERS
        .min(sorted_ops.len())
        .min(total_bytes.div_ceil(MIN_PARALLEL_PREAD_BYTES));
    if workers <= 1 {
        return read_disjoint_ops_serial(tensors, sorted_ops, dst);
    }

    // Partition `dst` into strictly disjoint `&mut [u8]` slices in sorted destination order.
    let mut slices: Vec<(&str, u64, &mut [u8])> = Vec::with_capacity(sorted_ops.len());
    let mut rest = dst;
    let mut cursor = 0usize;
    for &(src_name, src_off, rel_dst, len) in sorted_ops {
        if len == 0 {
            continue;
        }
        if rel_dst < cursor {
            return Err(Diagnostic::weight_artifact(
                src_name,
                format!("non-overlapping destination offset >= {cursor}"),
                rel_dst.to_string(),
                "overlapping weight copy segments detected during parallel pread",
            ));
        }
        let skip = rel_dst - cursor;
        if skip > rest.len() || len > rest.len() - skip {
            return Err(Diagnostic::weight_artifact(
                src_name,
                format!(
                    "segment within destination window ({} remaining)",
                    rest.len()
                ),
                format!("skip={skip}, len={len}"),
                "weight copy segment exceeds staging window",
            ));
        }
        let (_, tail) = rest.split_at_mut(skip);
        let (target, next_rest) = tail.split_at_mut(len);
        slices.push((src_name, src_off, target));
        rest = next_rest;
        cursor = rel_dst + len;
    }

    // Balance byte load across `workers` buckets while keeping each bucket contiguous.
    let target_per_worker = total_bytes.div_ceil(workers);
    let mut buckets: Vec<Vec<(&str, u64, &mut [u8])>> = Vec::with_capacity(workers);
    let mut cur_bucket = Vec::new();
    let mut cur_bytes = 0usize;
    for item in slices {
        let item_len = item.2.len();
        cur_bytes += item_len;
        cur_bucket.push(item);
        if cur_bytes >= target_per_worker && buckets.len() + 1 < workers {
            buckets.push(std::mem::take(&mut cur_bucket));
            cur_bytes = 0;
        }
    }
    if !cur_bucket.is_empty() {
        buckets.push(cur_bucket);
    }

    let results: Vec<Result<(), Diagnostic>> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(buckets.len());
        for bucket in buckets {
            handles.push(scope.spawn(move || {
                for (src_name, src_off, sub_slice) in bucket {
                    tensors.read_into_host(src_name, src_off, sub_slice)?;
                }
                Ok::<(), Diagnostic>(())
            }));
        }
        handles
            .into_iter()
            .map(|h| {
                h.join().unwrap_or_else(|_| {
                    Err(Diagnostic::weight_artifact(
                        "parallel_pread_disjoint_ops",
                        "clean pread worker thread",
                        "thread panicked",
                        "weight pread worker panicked",
                    ))
                })
            })
            .collect()
    });
    for res in results {
        res?;
    }
    Ok(())
}
