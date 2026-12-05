//! Pure-CPU weight binding resolution, zero-`mmap` multi-threaded `pread` `.safetensors`
//! reading/writing, and deterministic SHA-256 hex digest helpers.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Write;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde::Deserialize;
use sha2::{Digest, Sha256};

use crate::ir::{DType, Diagnostic, ShardAxis, TopologyDecl, WeightBind};

/// Maximum concurrent worker threads performing parallel `pread` reads into a host buffer.
const MAX_PREAD_WORKERS: usize = 4;
/// Minimum byte length before splitting a host read across multiple `pread` worker threads.
const MIN_PARALLEL_PREAD_BYTES: usize = 256 * 1024;

/// Computes a lowercase 64-character hex SHA-256 digest of `bytes`.
pub fn sha256_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let digest: [u8; 32] = Sha256::digest(bytes).into();
    let mut out = String::with_capacity(64);
    for &byte in &digest {
        out.push(HEX[(byte >> 4) as usize] as char);
        out.push(HEX[(byte & 0x0f) as usize] as char);
    }
    out
}

/// Per-rank group assignment for SPMD weight sharding (`WeightShard` and `WeightBind::ByGroup`).
///
/// Single-device runs use [`RankAssignment::single_gpu()`] (rank 0, world_size 1).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RankAssignment {
    groups: BTreeMap<String, (u32, u32)>,
}

impl RankAssignment {
    /// Creates an empty single-device assignment (every group defaults to rank 0 of 1).
    pub fn single_gpu() -> Self {
        Self::default()
    }

    /// Assigns `(rank, world_size)` for topology `group`.
    pub fn with_group(
        mut self,
        group: impl Into<String>,
        rank: u32,
        world_size: u32,
    ) -> Result<Self, Diagnostic> {
        let group = group.into();
        if world_size == 0 || rank >= world_size {
            return Err(Diagnostic::caller_api(
                format!("RankAssignment.{group}"),
                "world_size >= 1 and 0 <= rank < world_size",
                format!("rank={rank}, world_size={world_size}"),
                "invalid rank assignment for topology group",
            ));
        }
        self.groups.insert(group, (rank, world_size));
        Ok(self)
    }

    /// Resolves `(rank, world_size)` for `group`.
    ///
    /// When no explicit topology groups were configured ([`RankAssignment::single_gpu`]), every
    /// group defaults to `(0, 1)` for standalone single-device binding resolution. Multi-device
    /// loads additionally validate all declared groups via [`RankAssignment::for_topology`].
    pub fn resolve(&self, group: &str) -> Result<(u32, u32), Diagnostic> {
        if let Some(&pair) = self.groups.get(group) {
            return Ok(pair);
        }
        if self.groups.is_empty() {
            return Ok((0, 1));
        }
        Err(Diagnostic::caller_api(
            format!("RankAssignment.{group}"),
            "rank assignment for declared topology group",
            "missing",
            "weight binding references topology group with no rank assignment",
        ))
    }

    /// Validates this rank assignment against a `StepGraph`'s declared [`TopologyDecl`] and
    /// materializes an explicit per-group assignment map:
    /// - Topology groups of size `1` default to `(rank = 0, world_size = 1)` when omitted;
    /// - Topology groups of size `> 1` MUST be explicitly assigned with matching `world_size`.
    pub fn for_topology(&self, topology: &TopologyDecl) -> Result<Self, Diagnostic> {
        let mut resolved = self.groups.clone();
        for (group, &expected_world) in &topology.groups {
            match self.groups.get(group) {
                Some(&(rank, world)) => {
                    if world != expected_world || rank >= expected_world {
                        return Err(Diagnostic::caller_api(
                            format!("RankAssignment.{group}"),
                            format!("rank in 0..{expected_world} with world_size={expected_world}"),
                            format!("rank={rank}, world_size={world}"),
                            "rank assignment does not match StepGraph topology group size",
                        ));
                    }
                }
                None if expected_world == 1 => {
                    resolved.insert(group.clone(), (0, 1));
                }
                None => {
                    return Err(Diagnostic::caller_api(
                        format!("RankAssignment.{group}"),
                        format!("explicit rank assignment for world_size={expected_world}"),
                        "missing",
                        "multi-device topology group requires an explicit rank assignment",
                    ));
                }
            }
        }
        Ok(Self { groups: resolved })
    }
}

/// Metadata describing one checkpoint tensor inside a [`HostTensors`] store.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorMeta {
    pub dtype: DType,
    pub shape: Vec<u64>,
    pub byte_len: u64,
}

/// Pure-CPU weight source abstraction for reading checkpoint tensor metadata and host slices.
pub trait HostTensors: Send + Sync {
    /// Returns metadata for tensor `name`, or `WeightArtifact` if absent.
    fn meta(&self, name: &str) -> Result<TensorMeta, Diagnostic>;

    /// Reads exact `dst.len()` bytes starting at `byte_offset` from tensor `name` into host slice `dst`.
    fn read_into_host(
        &self,
        name: &str,
        byte_offset: u64,
        dst: &mut [u8],
    ) -> Result<(), Diagnostic>;

    /// Cumulative bytes read from disk by this tensor source (`0` for memory-resident sources).
    fn bytes_read_from_disk(&self) -> u64;
}

// ============================================================================
// Multi-threaded `pread` Safetensors Reader (Zero `mmap`)
// ============================================================================

enum SafetensorDType {
    Supported(DType),
    Unsupported { raw: String, byte_width: u64 },
}

impl SafetensorDType {
    fn bytes_for_elements(&self, elements: u64) -> Option<u64> {
        match self {
            Self::Supported(dt) => dt.bytes_for_elements(elements),
            Self::Unsupported { byte_width, .. } => elements.checked_mul(*byte_width),
        }
    }
}

struct SafetensorsEntry {
    shard_idx: usize,
    file_data_offset: u64,
    dtype: SafetensorDType,
    shape: Vec<u64>,
    byte_len: u64,
}

#[derive(Deserialize)]
struct RawSafetensorEntry {
    dtype: String,
    shape: Vec<u64>,
    data_offsets: [u64; 2],
}

#[derive(Deserialize)]
struct SafetensorsIndex {
    weight_map: BTreeMap<String, String>,
}

/// Zero-`mmap` HuggingFace `.safetensors` directory / single-file loader using lock-free POSIX
/// `pread` (`FileExt::read_exact_at`) across shard file descriptors.
pub struct SafetensorsDir {
    shards: Vec<(PathBuf, File)>,
    entries: BTreeMap<String, SafetensorsEntry>,
    disk_bytes_read: AtomicU64,
}

impl SafetensorsDir {
    /// Opens a single `.safetensors` file or a directory containing `model.safetensors`,
    /// `model.safetensors.index.json`, or sorted `*.safetensors` shard files.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, Diagnostic> {
        let path = path.as_ref();
        let shard_paths = discover_safetensors_files(path)?;

        let mut shards = Vec::with_capacity(shard_paths.len());
        let mut entries = BTreeMap::new();

        for (shard_idx, shard_path) in shard_paths.into_iter().enumerate() {
            let file = File::open(&shard_path).map_err(|err| {
                Diagnostic::weight_artifact(
                    shard_path.display().to_string(),
                    "readable safetensors file",
                    err.to_string(),
                    "failed to open safetensors shard",
                )
            })?;
            let file_len = file
                .metadata()
                .map_err(|err| {
                    Diagnostic::weight_artifact(
                        shard_path.display().to_string(),
                        "accessible file metadata",
                        err.to_string(),
                        "failed to stat safetensors shard",
                    )
                })?
                .len();

            if file_len < 8 {
                return Err(Diagnostic::weight_artifact(
                    shard_path.display().to_string(),
                    "file size >= 8 bytes",
                    format!("{file_len} bytes"),
                    "truncated safetensors header length prefix",
                ));
            }
            let mut len_buf = [0u8; 8];
            file.read_exact_at(&mut len_buf, 0).map_err(|err| {
                Diagnostic::weight_artifact(
                    shard_path.display().to_string(),
                    "readable 8-byte header length",
                    err.to_string(),
                    "failed to pread safetensors header length",
                )
            })?;
            let header_len = u64::from_le_bytes(len_buf);
            let data_base = 8u64.checked_add(header_len).ok_or_else(|| {
                Diagnostic::weight_artifact(
                    shard_path.display().to_string(),
                    "valid header length",
                    header_len.to_string(),
                    "safetensors header length overflow",
                )
            })?;
            if data_base > file_len {
                return Err(Diagnostic::weight_artifact(
                    shard_path.display().to_string(),
                    format!("header end <= file length {file_len}"),
                    format!("{data_base}"),
                    "safetensors JSON header exceeds file size",
                ));
            }
            let header_usize = usize::try_from(header_len).map_err(|_| {
                Diagnostic::weight_artifact(
                    shard_path.display().to_string(),
                    "header_len fitting in usize",
                    header_len.to_string(),
                    "safetensors header size exceeds usize",
                )
            })?;
            let mut header_bytes = vec![0u8; header_usize];
            file.read_exact_at(&mut header_bytes, 8).map_err(|err| {
                Diagnostic::weight_artifact(
                    shard_path.display().to_string(),
                    format!("{header_usize} header bytes"),
                    err.to_string(),
                    "failed to pread safetensors JSON header",
                )
            })?;

            let raw_map: BTreeMap<String, serde_json::Value> =
                serde_json::from_slice(&header_bytes).map_err(|err| {
                    Diagnostic::weight_artifact(
                        shard_path.display().to_string(),
                        "valid safetensors JSON object",
                        err.to_string(),
                        "failed to parse safetensors JSON header",
                    )
                })?;

            for (tensor_name, val) in raw_map {
                if tensor_name == "__metadata__" {
                    continue;
                }
                let raw_entry: RawSafetensorEntry = serde_json::from_value(val).map_err(|err| {
                    Diagnostic::weight_artifact(
                        format!("{}:{tensor_name}", shard_path.display()),
                        "valid tensor descriptor {dtype, shape, data_offsets}",
                        err.to_string(),
                        "malformed safetensors tensor entry",
                    )
                })?;
                let dtype = parse_safetensors_dtype(&raw_entry.dtype, &tensor_name)?;
                let [start, end] = raw_entry.data_offsets;
                if end < start {
                    return Err(Diagnostic::weight_artifact(
                        &tensor_name,
                        "data_offsets[1] >= data_offsets[0]",
                        format!("[{start}, {end}]"),
                        "inverted safetensors data_offsets",
                    ));
                }
                let byte_len = end - start;
                let abs_end = data_base.checked_add(end).ok_or_else(|| {
                    Diagnostic::weight_artifact(
                        &tensor_name,
                        "in-bounds offset",
                        "overflow",
                        "offset overflow",
                    )
                })?;
                if abs_end > file_len {
                    return Err(Diagnostic::weight_artifact(
                        &tensor_name,
                        format!("tensor end <= file size {file_len}"),
                        abs_end.to_string(),
                        "safetensors tensor payload exceeds file length",
                    ));
                }
                let elem_count = checked_shape_product(&raw_entry.shape).ok_or_else(|| {
                    Diagnostic::weight_artifact(
                        &tensor_name,
                        "element count fitting in u64",
                        format!("{:?}", raw_entry.shape),
                        "tensor shape product overflows u64",
                    )
                })?;
                let expected_bytes = dtype.bytes_for_elements(elem_count).ok_or_else(|| {
                    Diagnostic::weight_artifact(
                        &tensor_name,
                        "byte size fitting in u64",
                        format!("shape={:?}, dtype={}", raw_entry.shape, raw_entry.dtype),
                        "tensor byte size overflows u64",
                    )
                })?;
                if byte_len != expected_bytes {
                    return Err(Diagnostic::weight_artifact(
                        &tensor_name,
                        format!(
                            "{expected_bytes} bytes for shape {:?} {}",
                            raw_entry.shape, raw_entry.dtype
                        ),
                        format!("{byte_len} bytes"),
                        "safetensors data_offsets byte length does not match shape * dtype",
                    ));
                }
                if entries.contains_key(&tensor_name) {
                    return Err(Diagnostic::weight_artifact(
                        &tensor_name,
                        "unique tensor name across shards",
                        "duplicate entry",
                        "duplicate tensor name discovered across safetensors shards",
                    ));
                }
                entries.insert(
                    tensor_name,
                    SafetensorsEntry {
                        shard_idx,
                        file_data_offset: data_base + start,
                        dtype,
                        shape: raw_entry.shape,
                        byte_len,
                    },
                );
            }

            shards.push((shard_path, file));
        }

        Ok(Self {
            shards,
            entries,
            disk_bytes_read: AtomicU64::new(0),
        })
    }

    /// Lists all tensor names discovered across shards in deterministic sorted order.
    pub fn tensor_names(&self) -> Vec<&str> {
        self.entries.keys().map(String::as_str).collect()
    }

    /// Cumulative bytes read from disk via `pread`.
    pub fn bytes_read_from_disk(&self) -> u64 {
        self.disk_bytes_read.load(Ordering::Relaxed)
    }
}

impl HostTensors for SafetensorsDir {
    fn meta(&self, name: &str) -> Result<TensorMeta, Diagnostic> {
        let entry = self.entries.get(name).ok_or_else(|| {
            Diagnostic::weight_artifact(
                name,
                "present tensor in safetensors checkpoint",
                "missing",
                "declared weight tensor not found in safetensors files",
            )
        })?;
        let dtype = match &entry.dtype {
            SafetensorDType::Supported(dt) => *dt,
            SafetensorDType::Unsupported { raw, .. } => {
                return Err(Diagnostic::weight_artifact(
                    name,
                    "supported bound safetensors dtype (F32/F16/BF16/F8_E4M3/F8_E5M2/F8_E8M0/I8/I32/I64/U8/U16/U32/U64)",
                    raw,
                    "bound weight tensor uses an unsupported safetensors dtype",
                ));
            }
        };
        Ok(TensorMeta {
            dtype,
            shape: entry.shape.clone(),
            byte_len: entry.byte_len,
        })
    }

    fn read_into_host(
        &self,
        name: &str,
        byte_offset: u64,
        dst: &mut [u8],
    ) -> Result<(), Diagnostic> {
        let entry = self.entries.get(name).ok_or_else(|| {
            Diagnostic::weight_artifact(
                name,
                "present tensor in safetensors checkpoint",
                "missing",
                "declared weight tensor not found in safetensors files",
            )
        })?;
        let end = byte_offset.checked_add(dst.len() as u64).ok_or_else(|| {
            Diagnostic::weight_artifact(name, "in-bounds read", "overflow", "read offset overflow")
        })?;
        if end > entry.byte_len {
            return Err(Diagnostic::weight_artifact(
                name,
                format!("read end <= {} bytes", entry.byte_len),
                format!("{byte_offset} + {} bytes", dst.len()),
                "weight read exceeds tensor byte length",
            ));
        }
        if dst.is_empty() {
            return Ok(());
        }
        let (shard_path, file) = &self.shards[entry.shard_idx];
        let file_off = entry.file_data_offset + byte_offset;
        file.read_exact_at(dst, file_off).map_err(|err| {
            Diagnostic::weight_artifact(
                format!("{}:{name}", shard_path.display()),
                format!("{} bytes at file offset {file_off}", dst.len()),
                err.to_string(),
                "pread failed while reading safetensors weight payload",
            )
        })?;
        self.disk_bytes_read
            .fetch_add(dst.len() as u64, Ordering::Relaxed);
        Ok(())
    }

    fn bytes_read_from_disk(&self) -> u64 {
        SafetensorsDir::bytes_read_from_disk(self)
    }
}

/// Writes a deterministic `.safetensors` file to `path` (used by tests and fixture generators).
pub fn write_safetensors(
    path: impl AsRef<Path>,
    tensors: &BTreeMap<String, (DType, Vec<u64>, Vec<u8>)>,
) -> Result<(), Diagnostic> {
    let path = path.as_ref();
    let mut header_map = serde_json::Map::new();
    let mut offset = 0u64;
    let mut payloads: Vec<&[u8]> = Vec::with_capacity(tensors.len());

    for (name, (dtype, shape, bytes)) in tensors {
        let elem_count = checked_shape_product(shape).ok_or_else(|| {
            Diagnostic::weight_artifact(
                name,
                "shape product in u64",
                format!("{shape:?}"),
                "overflow",
            )
        })?;
        let expected_len = dtype.bytes_for_elements(elem_count).ok_or_else(|| {
            Diagnostic::weight_artifact(name, "byte len in u64", format!("{shape:?}"), "overflow")
        })?;
        if bytes.len() as u64 != expected_len {
            return Err(Diagnostic::weight_artifact(
                name,
                format!("{expected_len} bytes"),
                format!("{} bytes", bytes.len()),
                "write_safetensors byte buffer length does not match shape * dtype",
            ));
        }
        let start = offset;
        let end = start + expected_len;
        offset = end;

        let mut entry = serde_json::Map::new();
        entry.insert(
            "dtype".to_owned(),
            serde_json::Value::String(dtype_to_safetensors_str(*dtype)?.to_owned()),
        );
        entry.insert(
            "shape".to_owned(),
            serde_json::Value::Array(shape.iter().map(|&d| serde_json::Value::from(d)).collect()),
        );
        entry.insert(
            "data_offsets".to_owned(),
            serde_json::Value::Array(vec![
                serde_json::Value::from(start),
                serde_json::Value::from(end),
            ]),
        );
        header_map.insert(name.clone(), serde_json::Value::Object(entry));
        payloads.push(bytes.as_slice());
    }

    let header_bytes =
        serde_json::to_vec(&serde_json::Value::Object(header_map)).map_err(|err| {
            Diagnostic::weight_artifact(
                path.display().to_string(),
                "serializable safetensors header",
                err.to_string(),
                "failed to serialize safetensors header",
            )
        })?;

    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|err| {
            Diagnostic::weight_artifact(
                parent.display().to_string(),
                "creatable parent directory",
                err.to_string(),
                "failed to create directory for safetensors file",
            )
        })?;
    }
    let mut file = File::create(path).map_err(|err| {
        Diagnostic::weight_artifact(
            path.display().to_string(),
            "writable safetensors file",
            err.to_string(),
            "failed to create safetensors file",
        )
    })?;
    file.write_all(&(header_bytes.len() as u64).to_le_bytes())
        .and_then(|()| file.write_all(&header_bytes))
        .and_then(|()| {
            for payload in payloads {
                file.write_all(payload)?;
            }
            file.flush()
        })
        .map_err(|err| {
            Diagnostic::weight_artifact(
                path.display().to_string(),
                "complete safetensors write",
                err.to_string(),
                "failed writing safetensors file",
            )
        })
}

fn discover_safetensors_files(path: &Path) -> Result<Vec<PathBuf>, Diagnostic> {
    if path.is_file() {
        return Ok(vec![path.to_path_buf()]);
    }
    if !path.is_dir() {
        return Err(Diagnostic::weight_artifact(
            path.display().to_string(),
            "existing safetensors file or directory",
            "missing",
            "safetensors checkpoint path does not exist",
        ));
    }

    let index_path = path.join("model.safetensors.index.json");
    if index_path.is_file() {
        let raw = fs::read(&index_path).map_err(|err| {
            Diagnostic::weight_artifact(
                index_path.display().to_string(),
                "readable model.safetensors.index.json",
                err.to_string(),
                "failed to read safetensors index file",
            )
        })?;
        let index: SafetensorsIndex = serde_json::from_slice(&raw).map_err(|err| {
            Diagnostic::weight_artifact(
                index_path.display().to_string(),
                "valid safetensors index JSON",
                err.to_string(),
                "failed to parse model.safetensors.index.json",
            )
        })?;
        let mut unique: Vec<String> = index.weight_map.into_values().collect();
        unique.sort();
        unique.dedup();
        if unique.is_empty() {
            return Err(Diagnostic::weight_artifact(
                index_path.display().to_string(),
                "at least 1 shard listed in weight_map",
                "0 shards",
                "safetensors index weight_map is empty",
            ));
        }
        return Ok(unique.into_iter().map(|rel| path.join(rel)).collect());
    }

    let mut files = Vec::new();
    let entries = fs::read_dir(path).map_err(|err| {
        Diagnostic::weight_artifact(
            path.display().to_string(),
            "readable directory",
            err.to_string(),
            "failed to list safetensors directory",
        )
    })?;
    for entry in entries {
        let entry = entry.map_err(|err| {
            Diagnostic::weight_artifact(
                path.display().to_string(),
                "readable directory entry",
                err.to_string(),
                "failed reading safetensors directory entry",
            )
        })?;
        let p = entry.path();
        if p.is_file() && p.extension().is_some_and(|ext| ext == "safetensors") {
            files.push(p);
        }
    }
    files.sort();
    if files.is_empty() {
        return Err(Diagnostic::weight_artifact(
            path.display().to_string(),
            "at least one *.safetensors file",
            "0 files",
            "no safetensors files found in checkpoint directory",
        ));
    }
    Ok(files)
}

fn parse_safetensors_dtype(raw: &str, tensor_name: &str) -> Result<SafetensorDType, Diagnostic> {
    match raw {
        "F32" => Ok(SafetensorDType::Supported(DType::F32)),
        "F16" => Ok(SafetensorDType::Supported(DType::F16)),
        "BF16" => Ok(SafetensorDType::Supported(DType::BF16)),
        "F8_E4M3" => Ok(SafetensorDType::Supported(DType::FP8E4M3)),
        "F8_E5M2" => Ok(SafetensorDType::Supported(DType::FP8E5M2)),
        "F8_E8M0" => Ok(SafetensorDType::Supported(DType::FP8E8M0)),
        "I8" => Ok(SafetensorDType::Supported(DType::I8)),
        "I32" => Ok(SafetensorDType::Supported(DType::I32)),
        "I64" => Ok(SafetensorDType::Supported(DType::I64)),
        "U8" => Ok(SafetensorDType::Supported(DType::U8)),
        "U16" => Ok(SafetensorDType::Supported(DType::U16)),
        "U32" => Ok(SafetensorDType::Supported(DType::U32)),
        "U64" => Ok(SafetensorDType::Supported(DType::U64)),
        // Valid standard safetensors dtypes allowed in checkpoints (e.g. auxiliary masks or
        // metadata tensors) without breaking `SafetensorsDir::open`; rejected lazily if bound
        // to an incompatible buffer.
        "BOOL" => Ok(SafetensorDType::Unsupported {
            raw: raw.to_owned(),
            byte_width: 1,
        }),
        "I16" => Ok(SafetensorDType::Unsupported {
            raw: raw.to_owned(),
            byte_width: 2,
        }),
        "F64" | "C64" => Ok(SafetensorDType::Unsupported {
            raw: raw.to_owned(),
            byte_width: 8,
        }),
        other => Err(Diagnostic::weight_artifact(
            tensor_name,
            "recognized safetensors dtype",
            other,
            "unrecognized safetensors dtype",
        )),
    }
}

fn dtype_to_safetensors_str(dtype: DType) -> Result<&'static str, Diagnostic> {
    match dtype {
        DType::F32 => Ok("F32"),
        DType::F16 => Ok("F16"),
        DType::BF16 => Ok("BF16"),
        DType::FP8E4M3 => Ok("F8_E4M3"),
        DType::FP8E5M2 => Ok("F8_E5M2"),
        DType::FP8E8M0 => Ok("F8_E8M0"),
        DType::I8 => Ok("I8"),
        DType::I32 => Ok("I32"),
        DType::I64 => Ok("I64"),
        DType::U8 => Ok("U8"),
        DType::U16 => Ok("U16"),
        DType::U32 => Ok("U32"),
        DType::U64 => Ok("U64"),
        DType::FP4E2M1 => Err(Diagnostic::weight_artifact(
            "write_safetensors",
            "byte-addressable safetensors dtype (pack FP4 as U8)",
            "FP4E2M1",
            "raw FP4E2M1 is stored packed as U8 in safetensors",
        )),
    }
}

/// Computes the checked element count product of a tensor shape.
pub fn checked_shape_product(shape: &[u64]) -> Option<u64> {
    let mut acc = 1u64;
    for &dim in shape {
        acc = acc.checked_mul(dim)?;
    }
    Some(acc)
}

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
        for &(src_name, src_off, rel_dst, len) in sorted_ops {
            tensors.read_into_host(src_name, src_off, &mut dst[rel_dst..rel_dst + len])?;
        }
        return Ok(());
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

#[cfg(test)]
mod tests {
    use crate::ir::{ErrorCategory, WeightShard};

    use super::*;

    fn temp_safetensors_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("makos-step-st-{}-{tag}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn u32_bytes(vals: &[u32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    #[test]
    fn sha256_hex_matches_known_digest() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
    }

    #[test]
    fn safetensors_pread_supports_row_col_shard_concat_interleave_and_by_group() {
        let dir = temp_safetensors_dir("bind_all");
        let st_path = dir.join("model.safetensors");

        // Matrix A: [4, 4] u32 = 0..16
        let a_vals: Vec<u32> = (0..16).collect();
        // Matrix B: [4, 4] u32 = 100..116
        let b_vals: Vec<u32> = (100..116).collect();
        let mut map = BTreeMap::new();
        map.insert("a".to_owned(), (DType::U32, vec![4, 4], u32_bytes(&a_vals)));
        map.insert("b".to_owned(), (DType::U32, vec![4, 4], u32_bytes(&b_vals)));
        write_safetensors(&st_path, &map).unwrap();

        let store = SafetensorsDir::open(&dir).unwrap();
        assert_eq!(store.tensor_names(), vec!["a", "b"]);
        assert_eq!(store.bytes_read_from_disk(), 0);

        let ranks = RankAssignment::single_gpu()
            .with_group("tp", 1, 2)
            .unwrap()
            .with_group("ep", 0, 2)
            .unwrap();

        // 1. Row shard rank 1 of 2 on A[4, 4] -> rows 2..4 = 8..16.
        let row_bind = WeightBind::Tensor {
            source_name: "a".to_owned(),
            shard: Some(WeightShard {
                group: "tp".to_owned(),
                axis: ShardAxis::Row,
            }),
        };
        let plan = resolve_weight_bind("w_row", &row_bind, DType::U32, 32, &store, &ranks).unwrap();
        let mut buf = vec![0u8; plan.total_bytes];
        materialize_plan_to_host(&plan, &store, &mut buf).unwrap();
        assert_eq!(buf, u32_bytes(&[8, 9, 10, 11, 12, 13, 14, 15]));
        assert_eq!(store.bytes_read_from_disk(), 32);

        // 2. Col shard rank 1 of 2 on A[4, 4] -> cols 2..4 of each row.
        let col_bind = WeightBind::Tensor {
            source_name: "a".to_owned(),
            shard: Some(WeightShard {
                group: "tp".to_owned(),
                axis: ShardAxis::Col,
            }),
        };
        let plan = resolve_weight_bind("w_col", &col_bind, DType::U32, 32, &store, &ranks).unwrap();
        let mut buf = vec![0u8; plan.total_bytes];
        materialize_plan_to_host(&plan, &store, &mut buf).unwrap();
        assert_eq!(buf, u32_bytes(&[2, 3, 6, 7, 10, 11, 14, 15]));

        // 3. Concat along axis 1 of col-sharded A and col-sharded B -> [4, 4].
        let concat_bind = WeightBind::Concat {
            sources: vec![
                col_bind.clone(),
                WeightBind::Tensor {
                    source_name: "b".to_owned(),
                    shard: Some(WeightShard {
                        group: "tp".to_owned(),
                        axis: ShardAxis::Col,
                    }),
                },
            ],
            axis: 1,
        };
        let plan =
            resolve_weight_bind("w_cat", &concat_bind, DType::U32, 64, &store, &ranks).unwrap();
        let mut buf = vec![0u8; plan.total_bytes];
        materialize_plan_to_host(&plan, &store, &mut buf).unwrap();
        assert_eq!(
            buf,
            u32_bytes(&[
                2, 3, 102, 103, 6, 7, 106, 107, 10, 11, 110, 111, 14, 15, 114, 115
            ])
        );

        // 4. Interleave with group_size = 2 on A[4, 4] and B[4, 4] -> [8, 4]:
        //    rows: A[0..2], B[0..2], A[2..4], B[2..4].
        let inter_bind = WeightBind::Interleave {
            sources: vec![
                WeightBind::Tensor {
                    source_name: "a".to_owned(),
                    shard: None,
                },
                WeightBind::Tensor {
                    source_name: "b".to_owned(),
                    shard: None,
                },
            ],
            group_size: 2,
        };
        let plan =
            resolve_weight_bind("w_int", &inter_bind, DType::U32, 128, &store, &ranks).unwrap();
        let mut buf = vec![0u8; plan.total_bytes];
        materialize_plan_to_host(&plan, &store, &mut buf).unwrap();
        let mut expected = Vec::new();
        expected.extend_from_slice(&a_vals[0..8]);
        expected.extend_from_slice(&b_vals[0..8]);
        expected.extend_from_slice(&a_vals[8..16]);
        expected.extend_from_slice(&b_vals[8..16]);
        assert_eq!(buf, u32_bytes(&expected));

        // 5. ByGroup selects rank 0 ("a") for ep group.
        let by_group = WeightBind::ByGroup {
            group: "ep".to_owned(),
            per_rank: vec![
                WeightBind::Tensor {
                    source_name: "a".to_owned(),
                    shard: None,
                },
                WeightBind::Tensor {
                    source_name: "b".to_owned(),
                    shard: None,
                },
            ],
        };
        let plan = resolve_weight_bind("w_ep", &by_group, DType::U32, 64, &store, &ranks).unwrap();
        let mut buf = vec![0u8; plan.total_bytes];
        materialize_plan_to_host(&plan, &store, &mut buf).unwrap();
        assert_eq!(buf, u32_bytes(&a_vals));

        // 6. Wrong expected size fails with WeightArtifact.
        let err =
            resolve_weight_bind("w_bad", &by_group, DType::U32, 128, &store, &ranks).unwrap_err();
        assert_eq!(err.category, ErrorCategory::WeightArtifact);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn zero_dim_concat_and_interleave_do_not_panic_on_zero_stride() {
        struct EmptyStore;
        impl HostTensors for EmptyStore {
            fn meta(&self, name: &str) -> Result<TensorMeta, Diagnostic> {
                match name {
                    "empty_a" | "empty_b" => Ok(TensorMeta {
                        dtype: DType::F32,
                        shape: vec![2, 0],
                        byte_len: 0,
                    }),
                    _ => Err(Diagnostic::weight_artifact(
                        name, "present", "missing", "missing",
                    )),
                }
            }
            fn read_into_host(&self, _: &str, _: u64, _: &mut [u8]) -> Result<(), Diagnostic> {
                Ok(())
            }
            fn bytes_read_from_disk(&self) -> u64 {
                0
            }
        }

        let ranks = RankAssignment::single_gpu();
        let cat = WeightBind::Concat {
            sources: vec![
                WeightBind::Tensor {
                    source_name: "empty_a".to_owned(),
                    shard: None,
                },
                WeightBind::Tensor {
                    source_name: "empty_b".to_owned(),
                    shard: None,
                },
            ],
            axis: 1,
        };
        let plan = resolve_weight_bind("cat0", &cat, DType::F32, 0, &EmptyStore, &ranks).unwrap();
        assert_eq!(plan.total_bytes, 0);
        assert!(plan.segments.is_empty());

        let inter = WeightBind::Interleave {
            sources: vec![
                WeightBind::Tensor {
                    source_name: "empty_a".to_owned(),
                    shard: None,
                },
                WeightBind::Tensor {
                    source_name: "empty_b".to_owned(),
                    shard: None,
                },
            ],
            group_size: 1,
        };
        let plan = resolve_weight_bind("int0", &inter, DType::F32, 0, &EmptyStore, &ranks).unwrap();
        assert_eq!(plan.total_bytes, 0);
        assert!(plan.segments.is_empty());
    }

    #[test]
    fn safetensors_allows_unused_f64_i16_bool_and_parallelizes_large_multi_segment_concat() {
        let dir = temp_safetensors_dir("aux_and_parallel");
        let st_path = dir.join("model.safetensors");

        // Build a raw safetensors file containing an unused F64 tensor, an unused BOOL tensor,
        // and two 256 KiB U32 tensors (concatenated >= 512 KiB -> triggers parallel multi-segment pread).
        let n_u32 = 65_536usize; // 256 KiB each
        let a_vals: Vec<u32> = (0..n_u32 as u32).collect();
        let b_vals: Vec<u32> = (0..n_u32 as u32).map(|v| v + 1_000_000).collect();
        let a_bytes = u32_bytes(&a_vals);
        let b_bytes = u32_bytes(&b_vals);
        let f64_bytes = 3.25f64.to_le_bytes();
        let bool_bytes = [1u8, 0u8];

        let mut payload = Vec::new();
        let f64_start = payload.len() as u64;
        payload.extend_from_slice(&f64_bytes);
        let f64_end = payload.len() as u64;

        let bool_start = payload.len() as u64;
        payload.extend_from_slice(&bool_bytes);
        let bool_end = payload.len() as u64;

        let a_start = payload.len() as u64;
        payload.extend_from_slice(&a_bytes);
        let a_end = payload.len() as u64;

        let b_start = payload.len() as u64;
        payload.extend_from_slice(&b_bytes);
        let b_end = payload.len() as u64;

        let header = serde_json::json!({
            "aux.inv_freq": { "dtype": "F64", "shape": [1], "data_offsets": [f64_start, f64_end] },
            "aux.mask": { "dtype": "BOOL", "shape": [2], "data_offsets": [bool_start, bool_end] },
            "part_a": { "dtype": "U32", "shape": [256, 256], "data_offsets": [a_start, a_end] },
            "part_b": { "dtype": "U32", "shape": [256, 256], "data_offsets": [b_start, b_end] }
        });
        let header_bytes = serde_json::to_vec(&header).unwrap();
        let mut raw = Vec::new();
        raw.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        raw.extend_from_slice(&header_bytes);
        raw.extend_from_slice(&payload);
        fs::write(&st_path, raw).unwrap();

        let store = SafetensorsDir::open(&st_path).expect("checkpoint with F64/BOOL must open");
        // Binding an unsupported BOOL tensor fails lazily with WeightArtifact.
        assert_eq!(
            store.meta("aux.mask").unwrap_err().category,
            ErrorCategory::WeightArtifact
        );

        // Large axis-1 concat triggers parallel multi-segment pread cleanly.
        let cat = WeightBind::Concat {
            sources: vec![
                WeightBind::Tensor {
                    source_name: "part_a".to_owned(),
                    shard: None,
                },
                WeightBind::Tensor {
                    source_name: "part_b".to_owned(),
                    shard: None,
                },
            ],
            axis: 1,
        };
        let total = (a_bytes.len() + b_bytes.len()) as u64;
        let plan = resolve_weight_bind(
            "cat_big",
            &cat,
            DType::U32,
            total,
            &store,
            &RankAssignment::single_gpu(),
        )
        .unwrap();
        assert!(plan.segments.len() >= 256);
        let mut out = vec![0u8; plan.total_bytes];
        materialize_plan_to_host(&plan, &store, &mut out).unwrap();
        // Verify row 0: [part_a[0..256], part_b[0..256]].
        let row_bytes = 256 * 4;
        assert_eq!(&out[..row_bytes], &a_bytes[..row_bytes]);
        assert_eq!(&out[row_bytes..2 * row_bytes], &b_bytes[..row_bytes]);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn rank_assignment_single_gpu_defaults_and_topology_validation() {
        let single = RankAssignment::single_gpu();
        assert_eq!(single.resolve("tp").unwrap(), (0, 1));

        let mut topo_single = TopologyDecl::default();
        topo_single.groups.insert("tp".to_owned(), 1);
        let resolved_single = single.for_topology(&topo_single).unwrap();
        assert_eq!(resolved_single.resolve("tp").unwrap(), (0, 1));

        // Multi-device topology group (> 1) MUST NOT silently default to (0, 1).
        let mut topo_multi = TopologyDecl::default();
        topo_multi.groups.insert("tp".to_owned(), 2);
        assert_eq!(
            single.for_topology(&topo_multi).unwrap_err().category,
            ErrorCategory::CallerApi
        );

        // Mismatched world_size must be rejected cleanly.
        let wrong_world = RankAssignment::single_gpu().with_group("tp", 0, 4).unwrap();
        assert_eq!(
            wrong_world.for_topology(&topo_multi).unwrap_err().category,
            ErrorCategory::CallerApi
        );

        // Exact explicit multi-device assignment succeeds, while an unassigned group fails `resolve`.
        let exact = RankAssignment::single_gpu().with_group("tp", 1, 2).unwrap();
        assert_eq!(
            exact
                .for_topology(&topo_multi)
                .unwrap()
                .resolve("tp")
                .unwrap(),
            (1, 2)
        );
        assert_eq!(
            exact.resolve("ep").unwrap_err().category,
            ErrorCategory::CallerApi
        );

        // F8_E8M0 block scales bind natively via WeightBind and round-trip through
        // write_safetensors; BOOL and C64 auxiliary tensors open cleanly and fail lazily only if
        // bound.
        let dir = temp_safetensors_dir("aux_e8m0");
        let st_path = dir.join("model.safetensors");
        let e8m0_vals: [u8; 4] = [0x7f, 0x80, 0x81, 0x7e];
        let header = serde_json::json!({
            "scale.e8m0": { "dtype": "F8_E8M0", "shape": [2, 2], "data_offsets": [0, 4] },
            "aux.bool": { "dtype": "BOOL", "shape": [2], "data_offsets": [4, 6] },
            "aux.c64": { "dtype": "C64", "shape": [1], "data_offsets": [6, 14] }
        });
        let header_bytes = serde_json::to_vec(&header).unwrap();
        let mut raw = Vec::new();
        raw.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        raw.extend_from_slice(&header_bytes);
        raw.extend_from_slice(&e8m0_vals);
        raw.extend_from_slice(&[1u8, 0u8]);
        raw.extend_from_slice(&[0u8; 8]);
        fs::write(&st_path, raw).unwrap();
        let store = SafetensorsDir::open(&st_path).expect("F8_E8M0/BOOL/C64 checkpoint must open");
        let e8m0_meta = store
            .meta("scale.e8m0")
            .expect("F8_E8M0 must be bindable as DType::FP8E8M0");
        assert_eq!(e8m0_meta.dtype, DType::FP8E8M0);
        assert_eq!(e8m0_meta.shape, vec![2, 2]);
        assert_eq!(e8m0_meta.byte_len, 4);
        let e8m0_bind = WeightBind::Tensor {
            source_name: "scale.e8m0".to_owned(),
            shard: None,
        };
        let e8m0_plan = resolve_weight_bind(
            "w_scale_e8m0",
            &e8m0_bind,
            DType::FP8E8M0,
            4,
            &store,
            &RankAssignment::single_gpu(),
        )
        .expect("WeightBind must resolve F8_E8M0 tensor");
        let mut read_back = vec![0u8; 4];
        materialize_plan_to_host(&e8m0_plan, &store, &mut read_back).unwrap();
        assert_eq!(read_back, e8m0_vals);

        let rt_path = dir.join("roundtrip_e8m0.safetensors");
        let mut rt_tensors = BTreeMap::new();
        rt_tensors.insert(
            "scale.e8m0".to_owned(),
            (DType::FP8E8M0, vec![2, 2], e8m0_vals.to_vec()),
        );
        write_safetensors(&rt_path, &rt_tensors).unwrap();
        let rt_store = SafetensorsDir::open(&rt_path).unwrap();
        assert_eq!(rt_store.meta("scale.e8m0").unwrap().dtype, DType::FP8E8M0);
        let mut rt_bytes = vec![0u8; 4];
        rt_store
            .read_into_host("scale.e8m0", 0, &mut rt_bytes)
            .unwrap();
        assert_eq!(rt_bytes, e8m0_vals);

        assert_eq!(
            store.meta("aux.bool").unwrap_err().category,
            ErrorCategory::WeightArtifact
        );
        assert_eq!(
            store.meta("aux.c64").unwrap_err().category,
            ErrorCategory::WeightArtifact
        );
        let _ = fs::remove_dir_all(&dir);
    }
}
