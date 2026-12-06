//! Native Apache Parquet serialization and validated loading for frozen `e2e-logits` baselines.
//!
//! Schema (one row per conversation):
//! - `source`: `Utf8`
//! - `prompt`: `List<UInt32>`
//! - `output`: `List<UInt32>`
//! - `top_ids`: `List<List<UInt32>>`
//! - `top_logprobs`: `List<List<Float32>>`
//! - `noise`: `List<Float32>` (nullable; present on self-calibrated reference baselines)

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::path::Path;
use std::sync::Arc;

use arrow_array::builder::{Float32Builder, ListBuilder, StringBuilder, UInt32Builder};
use arrow_array::{Array, Float32Array, ListArray, RecordBatch, StringArray, UInt32Array};
use arrow_schema::{DataType, Field, Schema};
use parquet::arrow::ArrowWriter;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::basic::Compression;
use parquet::file::metadata::KeyValue;
use parquet::file::properties::WriterProperties;

use crate::corpus::{CorpusTier, sha256_hex_bytes};
use crate::e2e_logits::{LogitsBaseline, LogitsBaselineMeta, LogitsConversationRow};
use crate::error::VerifyError;
use crate::runner::RecordSampling;

const FORMAT_VERSION_KEY: &str = "makos.format_version";
const FORMAT_VERSION_VALUE: &str = "1";
const MANIFEST_SHA_KEY: &str = "makos.manifest_sha256";
const CORPUS_TIER_KEY: &str = "makos.corpus_tier";
const CORPUS_SHA_KEY: &str = "makos.corpus_sha256";
const TOP_K_KEY: &str = "makos.top_k";
const VOCAB_SIZE_KEY: &str = "makos.vocab_size";
const SAMPLING_JSON_KEY: &str = "makos.sampling_json";

fn baseline_schema() -> Arc<Schema> {
    let u32_item = Arc::new(Field::new("item", DataType::UInt32, false));
    let f32_item = Arc::new(Field::new("item", DataType::Float32, false));
    let u32_list_item = Arc::new(Field::new(
        "item",
        DataType::List(Arc::clone(&u32_item)),
        false,
    ));
    let f32_list_item = Arc::new(Field::new(
        "item",
        DataType::List(Arc::clone(&f32_item)),
        false,
    ));

    Arc::new(Schema::new(vec![
        Field::new("source", DataType::Utf8, false),
        Field::new("prompt", DataType::List(Arc::clone(&u32_item)), false),
        Field::new("output", DataType::List(Arc::clone(&u32_item)), false),
        Field::new("top_ids", DataType::List(u32_list_item), false),
        Field::new("top_logprobs", DataType::List(f32_list_item), false),
        Field::new("noise", DataType::List(f32_item), true),
    ]))
}

/// Computes the lowercase 64-hex SHA-256 digest of a file on disk and optionally verifies it
/// against `expected_sha256`.
pub fn verify_file_sha256(
    path: &Path,
    expected_sha256: Option<&str>,
) -> Result<String, VerifyError> {
    let bytes = fs::read(path).map_err(|err| {
        VerifyError::caller_api(
            path.display().to_string(),
            "readable file",
            err.to_string(),
            "failed to read file for SHA-256 verification",
        )
    })?;
    let actual = sha256_hex_bytes(&bytes);
    if let Some(expected) = expected_sha256 {
        let normalized = expected.trim().to_ascii_lowercase();
        if actual != normalized {
            return Err(VerifyError::verify(
                format!("{}.sha256", path.display()),
                normalized,
                actual,
                "frozen baseline Parquet SHA-256 mismatch",
            ));
        }
    }
    Ok(actual)
}

/// Writes a validated [`LogitsBaseline`] to an Apache Parquet file and returns the lowercase
/// 64-hex SHA-256 digest of the written file.
pub fn write_baseline_parquet(
    path: &Path,
    baseline: &LogitsBaseline,
) -> Result<String, VerifyError> {
    baseline.validate()?;
    let schema = baseline_schema();

    let mut source_b = StringBuilder::new();
    let mut prompt_b = ListBuilder::new(UInt32Builder::new()).with_field(Arc::new(Field::new(
        "item",
        DataType::UInt32,
        false,
    )));
    let mut output_b = ListBuilder::new(UInt32Builder::new()).with_field(Arc::new(Field::new(
        "item",
        DataType::UInt32,
        false,
    )));
    let inner_u32_field = Arc::new(Field::new("item", DataType::UInt32, false));
    let mut top_ids_b = ListBuilder::new(
        ListBuilder::new(UInt32Builder::new()).with_field(Arc::clone(&inner_u32_field)),
    )
    .with_field(Arc::new(Field::new(
        "item",
        DataType::List(inner_u32_field),
        false,
    )));
    let inner_f32_field = Arc::new(Field::new("item", DataType::Float32, false));
    let mut top_lp_b = ListBuilder::new(
        ListBuilder::new(Float32Builder::new()).with_field(Arc::clone(&inner_f32_field)),
    )
    .with_field(Arc::new(Field::new(
        "item",
        DataType::List(Arc::clone(&inner_f32_field)),
        false,
    )));
    let mut noise_b = ListBuilder::new(Float32Builder::new()).with_field(inner_f32_field);

    for row in &baseline.rows {
        source_b.append_value(&row.source);

        for &tok in &row.prompt {
            prompt_b.values().append_value(tok);
        }
        prompt_b.append(true);

        for &tok in &row.output {
            output_b.values().append_value(tok);
        }
        output_b.append(true);

        for step_ids in &row.top_ids {
            let inner = top_ids_b.values();
            for &id in step_ids {
                inner.values().append_value(id);
            }
            inner.append(true);
        }
        top_ids_b.append(true);

        for step_lps in &row.top_logprobs {
            let inner = top_lp_b.values();
            for &lp in step_lps {
                inner.values().append_value(lp);
            }
            inner.append(true);
        }
        top_lp_b.append(true);

        if let Some(ref noise_vals) = row.noise {
            for &n in noise_vals {
                noise_b.values().append_value(n);
            }
            noise_b.append(true);
        } else {
            noise_b.append(false);
        }
    }

    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(source_b.finish()),
            Arc::new(prompt_b.finish()),
            Arc::new(output_b.finish()),
            Arc::new(top_ids_b.finish()),
            Arc::new(top_lp_b.finish()),
            Arc::new(noise_b.finish()),
        ],
    )
    .map_err(|err| {
        VerifyError::verify(
            "parquet.record_batch",
            "valid Arrow RecordBatch",
            err.to_string(),
            "failed to build Arrow RecordBatch for logits baseline",
        )
    })?;

    let sampling_json = serde_json::to_string(&baseline.meta.sampling).map_err(|err| {
        VerifyError::verify(
            "parquet.metadata.sampling",
            "serializable RecordSampling",
            err.to_string(),
            "failed to serialize sampling metadata",
        )
    })?;

    let kv_meta = vec![
        KeyValue::new(
            FORMAT_VERSION_KEY.to_owned(),
            Some(FORMAT_VERSION_VALUE.to_owned()),
        ),
        KeyValue::new(
            MANIFEST_SHA_KEY.to_owned(),
            Some(baseline.meta.manifest_sha256.clone()),
        ),
        KeyValue::new(
            CORPUS_TIER_KEY.to_owned(),
            Some(baseline.meta.corpus_tier.as_str().to_owned()),
        ),
        KeyValue::new(
            CORPUS_SHA_KEY.to_owned(),
            Some(baseline.meta.corpus_sha256.clone()),
        ),
        KeyValue::new(TOP_K_KEY.to_owned(), Some(baseline.meta.top_k.to_string())),
        KeyValue::new(
            VOCAB_SIZE_KEY.to_owned(),
            Some(baseline.meta.vocab_size.to_string()),
        ),
        KeyValue::new(SAMPLING_JSON_KEY.to_owned(), Some(sampling_json)),
    ];

    let props = WriterProperties::builder()
        .set_compression(Compression::SNAPPY)
        .set_key_value_metadata(Some(kv_meta))
        .build();

    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|err| {
            VerifyError::caller_api(
                parent.display().to_string(),
                "creatable output directory",
                err.to_string(),
                "failed to create parent directory for baseline Parquet",
            )
        })?;
    }

    let file = File::create(path).map_err(|err| {
        VerifyError::caller_api(
            path.display().to_string(),
            "writable Parquet path",
            err.to_string(),
            "failed to create baseline Parquet file",
        )
    })?;

    let mut writer = ArrowWriter::try_new(file, schema, Some(props)).map_err(|err| {
        VerifyError::verify(
            path.display().to_string(),
            "valid Parquet ArrowWriter",
            err.to_string(),
            "failed to initialize Parquet writer",
        )
    })?;
    writer.write(&batch).map_err(|err| {
        VerifyError::verify(
            path.display().to_string(),
            "successful Parquet write",
            err.to_string(),
            "failed to write baseline RecordBatch to Parquet",
        )
    })?;
    writer.close().map_err(|err| {
        VerifyError::verify(
            path.display().to_string(),
            "closed Parquet footer",
            err.to_string(),
            "failed to flush Parquet footer",
        )
    })?;

    verify_file_sha256(path, None)
}

/// Reads and fully validates a frozen `e2e-logits` Parquet baseline, verifying its optional
/// pinned SHA-256 digest before parsing.
pub fn read_baseline_parquet(
    path: &Path,
    expected_sha256: Option<&str>,
) -> Result<(LogitsBaseline, String), VerifyError> {
    let file_sha = verify_file_sha256(path, expected_sha256)?;
    let file = File::open(path).map_err(|err| {
        VerifyError::caller_api(
            path.display().to_string(),
            "readable Parquet file",
            err.to_string(),
            "failed to open baseline Parquet file",
        )
    })?;

    let builder = ParquetRecordBatchReaderBuilder::try_new(file).map_err(|err| {
        VerifyError::verify(
            path.display().to_string(),
            "valid Parquet file",
            err.to_string(),
            "failed to open Parquet metadata",
        )
    })?;

    let mut kv_map: BTreeMap<String, String> = BTreeMap::new();
    if let Some(kvs) = builder.metadata().file_metadata().key_value_metadata() {
        for kv in kvs {
            if let Some(ref val) = kv.value {
                kv_map.insert(kv.key.clone(), val.clone());
            }
        }
    }

    let format_ver = require_meta(&kv_map, FORMAT_VERSION_KEY, path)?;
    if format_ver != FORMAT_VERSION_VALUE {
        return Err(VerifyError::verify(
            format!("{}.{FORMAT_VERSION_KEY}", path.display()),
            FORMAT_VERSION_VALUE,
            format_ver,
            "unsupported baseline Parquet format version",
        ));
    }
    let manifest_sha256 = require_meta(&kv_map, MANIFEST_SHA_KEY, path)?.to_owned();
    let corpus_tier = CorpusTier::parse(require_meta(&kv_map, CORPUS_TIER_KEY, path)?)?;
    let corpus_sha256 = require_meta(&kv_map, CORPUS_SHA_KEY, path)?.to_owned();
    let top_k: usize = require_meta(&kv_map, TOP_K_KEY, path)?
        .parse()
        .map_err(|err| {
            VerifyError::verify(
                format!("{}.{TOP_K_KEY}", path.display()),
                "positive integer",
                format!("{err}"),
                "invalid top_k metadata in baseline Parquet",
            )
        })?;
    let vocab_size: usize = require_meta(&kv_map, VOCAB_SIZE_KEY, path)?
        .parse()
        .map_err(|err| {
            VerifyError::verify(
                format!("{}.{VOCAB_SIZE_KEY}", path.display()),
                "positive integer",
                format!("{err}"),
                "invalid vocab_size metadata in baseline Parquet",
            )
        })?;
    let sampling_raw = require_meta(&kv_map, SAMPLING_JSON_KEY, path)?;
    let sampling: RecordSampling = serde_json::from_str(sampling_raw).map_err(|err| {
        VerifyError::verify(
            format!("{}.{SAMPLING_JSON_KEY}", path.display()),
            "valid RecordSampling JSON",
            err.to_string(),
            "failed to parse sampling metadata in baseline Parquet",
        )
    })?;

    let reader = builder.build().map_err(|err| {
        VerifyError::verify(
            path.display().to_string(),
            "valid Parquet record batch reader",
            err.to_string(),
            "failed to construct Parquet reader",
        )
    })?;

    let mut rows = Vec::new();
    for batch_res in reader {
        let batch = batch_res.map_err(|err| {
            VerifyError::verify(
                path.display().to_string(),
                "readable Parquet record batch",
                err.to_string(),
                "corrupted or unreadable Parquet batch",
            )
        })?;

        let source_col = downcast_col::<StringArray>(&batch, "source", path)?;
        let prompt_col = downcast_col::<ListArray>(&batch, "prompt", path)?;
        let output_col = downcast_col::<ListArray>(&batch, "output", path)?;
        let top_ids_col = downcast_col::<ListArray>(&batch, "top_ids", path)?;
        let top_lp_col = downcast_col::<ListArray>(&batch, "top_logprobs", path)?;
        let noise_col = downcast_col::<ListArray>(&batch, "noise", path)?;

        for row_idx in 0..batch.num_rows() {
            let source = source_col.value(row_idx).to_owned();
            let prompt = read_u32_list(prompt_col, row_idx, "prompt", path)?;
            let output = read_u32_list(output_col, row_idx, "output", path)?;
            let top_ids = read_nested_u32_list(top_ids_col, row_idx, "top_ids", path)?;
            let top_logprobs = read_nested_f32_list(top_lp_col, row_idx, "top_logprobs", path)?;
            let noise = if noise_col.is_null(row_idx) {
                None
            } else {
                Some(read_f32_list(noise_col, row_idx, "noise", path)?)
            };

            rows.push(LogitsConversationRow {
                source,
                prompt,
                output,
                top_ids,
                top_logprobs,
                noise,
            });
        }
    }

    let baseline = LogitsBaseline {
        meta: LogitsBaselineMeta {
            manifest_sha256,
            corpus_tier,
            corpus_sha256,
            top_k,
            vocab_size,
            sampling,
        },
        rows,
    };
    baseline.validate()?;
    Ok((baseline, file_sha))
}

fn require_meta<'a>(
    map: &'a BTreeMap<String, String>,
    key: &str,
    path: &Path,
) -> Result<&'a str, VerifyError> {
    map.get(key).map(String::as_str).ok_or_else(|| {
        VerifyError::verify(
            format!("{}.{key}", path.display()),
            format!("present Parquet metadata key `{key}`"),
            "missing",
            "baseline Parquet is missing required metadata",
        )
    })
}

fn downcast_col<'a, T: 'static>(
    batch: &'a RecordBatch,
    name: &str,
    path: &Path,
) -> Result<&'a T, VerifyError> {
    let col = batch.column_by_name(name).ok_or_else(|| {
        VerifyError::verify(
            format!("{}.{name}", path.display()),
            format!("column `{name}`"),
            "missing",
            "baseline Parquet missing required column",
        )
    })?;
    col.as_any().downcast_ref::<T>().ok_or_else(|| {
        VerifyError::verify(
            format!("{}.{name}", path.display()),
            std::any::type_name::<T>(),
            format!("{:?}", col.data_type()),
            "unexpected Arrow column data type in baseline Parquet",
        )
    })
}

fn read_u32_list(
    col: &ListArray,
    row_idx: usize,
    name: &str,
    path: &Path,
) -> Result<Vec<u32>, VerifyError> {
    let arr = col.value(row_idx);
    let u32s = arr.as_any().downcast_ref::<UInt32Array>().ok_or_else(|| {
        VerifyError::verify(
            format!("{}.{name}[{row_idx}]", path.display()),
            "UInt32Array",
            format!("{:?}", arr.data_type()),
            "unexpected list element type",
        )
    })?;
    Ok(u32s.values().to_vec())
}

fn read_f32_list(
    col: &ListArray,
    row_idx: usize,
    name: &str,
    path: &Path,
) -> Result<Vec<f32>, VerifyError> {
    let arr = col.value(row_idx);
    let f32s = arr.as_any().downcast_ref::<Float32Array>().ok_or_else(|| {
        VerifyError::verify(
            format!("{}.{name}[{row_idx}]", path.display()),
            "Float32Array",
            format!("{:?}", arr.data_type()),
            "unexpected list element type",
        )
    })?;
    Ok(f32s.values().to_vec())
}

fn read_nested_u32_list(
    col: &ListArray,
    row_idx: usize,
    name: &str,
    path: &Path,
) -> Result<Vec<Vec<u32>>, VerifyError> {
    let outer = col.value(row_idx);
    let inner_lists = outer.as_any().downcast_ref::<ListArray>().ok_or_else(|| {
        VerifyError::verify(
            format!("{}.{name}[{row_idx}]", path.display()),
            "ListArray<UInt32Array>",
            format!("{:?}", outer.data_type()),
            "unexpected nested list type",
        )
    })?;
    let mut out = Vec::with_capacity(inner_lists.len());
    for i in 0..inner_lists.len() {
        out.push(read_u32_list(inner_lists, i, name, path)?);
    }
    Ok(out)
}

fn read_nested_f32_list(
    col: &ListArray,
    row_idx: usize,
    name: &str,
    path: &Path,
) -> Result<Vec<Vec<f32>>, VerifyError> {
    let outer = col.value(row_idx);
    let inner_lists = outer.as_any().downcast_ref::<ListArray>().ok_or_else(|| {
        VerifyError::verify(
            format!("{}.{name}[{row_idx}]", path.display()),
            "ListArray<Float32Array>",
            format!("{:?}", outer.data_type()),
            "unexpected nested list type",
        )
    })?;
    let mut out = Vec::with_capacity(inner_lists.len());
    for i in 0..inner_lists.len() {
        out.push(read_f32_list(inner_lists, i, name, path)?);
    }
    Ok(out)
}
