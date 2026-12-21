//! Zero-`mmap` multi-shard `.safetensors` reader and writer using positional `pread`.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Write;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde::Deserialize;

use veriengine_step::{DType, Diagnostic};

use super::{HostTensors, TensorMeta, checked_shape_product};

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
