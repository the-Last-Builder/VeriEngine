#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]
#![cfg_attr(
    not(test),
    deny(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::todo,
        clippy::unimplemented,
        clippy::unreachable,
        clippy::fn_params_excessive_bools,
        clippy::dbg_macro,
    )
)]

//! Minimal standalone CLI binary entrypoint wiring the 2-layer exact-oracle Toy model
//! into the frontend-free `makos-cli` runner (`verify`, `run`, `record`, `test`, `diff`).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use makos::app::{
    ModelRuntimeBundle, ModelTokenizer, is_weightless_command, run_cli_args,
    run_weightless_with_package, try_parse_cli_env,
};
use makos::model::ChatMessage;
use makos::step::{DType, Diagnostic, ModuleKind, sha256_hex};
use makos_model_package_template::{
    KV_STATE_NAME, REC_STATE_NAME, TOY_GRAPH_NAME, ToyKernelArtifact, ToyKernelBundle,
    ToyModelConfig, ToyModelPackage, ToyWeights,
};

struct ToyByteTokenizer {
    vocab_size: usize,
}

impl ToyByteTokenizer {
    fn new(vocab_size: usize) -> Self {
        Self { vocab_size }
    }

    fn encode_bytes(&self, bytes: &[u8]) -> Vec<u32> {
        let modulo = (self.vocab_size.saturating_sub(1)).max(1);
        let mut out: Vec<u32> = bytes
            .iter()
            .take(32)
            .map(|&b| ((b as usize % modulo) + 1) as u32)
            .collect();
        if out.is_empty() {
            out.push(1);
        }
        out
    }
}

impl ModelTokenizer for ToyByteTokenizer {
    fn encode_conversation(&self, messages: &[ChatMessage]) -> Result<Vec<u32>, Diagnostic> {
        let mut raw = Vec::new();
        for m in messages {
            raw.extend_from_slice(m.role.as_str().as_bytes());
            raw.push(b':');
            raw.extend_from_slice(m.content.as_bytes());
            raw.push(b'\n');
        }
        Ok(self.encode_bytes(&raw))
    }

    fn encode_text(&self, text: &str) -> Result<Vec<u32>, Diagnostic> {
        Ok(self.encode_bytes(text.as_bytes()))
    }

    fn decode_tokens(&self, tokens: &[u32]) -> Result<String, Diagnostic> {
        let joined: Vec<String> = tokens.iter().map(u32::to_string).collect();
        Ok(format!("[{}]", joined.join(", ")))
    }
}

fn load_artifact_or_placeholder(dir: &Path, name: &str, target_sm: &str) -> ToyKernelArtifact {
    let path = dir.join(name);
    let sha256 = fs::read(&path)
        .map(|bytes| sha256_hex(&bytes))
        .unwrap_or_else(|_| std::iter::repeat_n('0', 64).collect());
    ToyKernelArtifact {
        sha256,
        source: name.to_owned(),
        kind: ModuleKind::Cubin,
        target_sm: target_sm.to_owned(),
    }
}

fn main() -> ExitCode {
    // Stage 1: Parse CLI arguments first so `--help` / invalid usage exit with zero disk I/O.
    let cli_args = match try_parse_cli_env() {
        Ok(args) => args,
        Err(code) => return ExitCode::from(code as u8),
    };

    let cfg = ToyModelConfig {
        max_context_tokens: 128,
        ..ToyModelConfig::default()
    };
    let target_sm = std::env::var("MAKOS_TARGET_ARCH").unwrap_or_else(|_| "sm_120".to_owned());
    let artifact_dir = std::env::var("MAKOS_TOY_ARTIFACTS")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("kernels/out"));

    let bundle_kernels = ToyKernelBundle {
        init: load_artifact_or_placeholder(&artifact_dir, "toy_init_kernels.cubin", &target_sm),
        step: load_artifact_or_placeholder(&artifact_dir, "toy_kernels.cubin", &target_sm),
    };
    let pkg = match ToyModelPackage::try_new(cfg.clone(), bundle_kernels) {
        Ok(p) => p,
        Err(err) => {
            eprintln!("error: invalid ToyModelConfig: {err}");
            return ExitCode::from(2);
        }
    };

    // Stage 2: Execute weightless subcommands (`verify`, `workload`, `recipe`, `sandbox`,
    // `sandbox-worker`) without creating or opening safetensors weights.
    if is_weightless_command(&cli_args.command) {
        let code = run_weightless_with_package(&pkg, TOY_GRAPH_NAME, &[artifact_dir], &cli_args);
        return ExitCode::from(code as u8);
    }

    // Stage 3: Materialize deterministic weights on demand and execute GPU/runtime subcommands.
    let weights_path = std::env::var("MAKOS_TOY_WEIGHTS")
        .map(PathBuf::from)
        .unwrap_or_else(|_| artifact_dir.join("toy.safetensors"));

    if !weights_path.exists() {
        let weights = ToyWeights::deterministic(&cfg);
        if let Some(parent) = weights_path.parent()
            && !parent.as_os_str().is_empty()
        {
            let _ = fs::create_dir_all(parent);
        }
        if let Err(err) = weights.write_safetensors_file(&cfg, &weights_path) {
            eprintln!("error: failed to materialize deterministic Toy weights: {err}");
            return ExitCode::from(2);
        }
    }

    let tokenizer = ToyByteTokenizer::new(cfg.vocab_size as usize);
    let bundle = ModelRuntimeBundle {
        package: Box::new(pkg),
        vocab_size: cfg.vocab_size as usize,
        eos_token_ids: vec![0],
        default_graph_name: TOY_GRAPH_NAME.to_owned(),
        weights_path,
        artifact_roots: vec![artifact_dir],
        layout_tag: "toy-f32-ref".to_owned(),
        max_batch_tokens: cfg.max_batch_tokens as usize,
        max_batch_seqs: cfg.max_batch_seqs as usize,
        kv_pool_pages: 64,
        per_seq_slots: 8,
        state_dtypes: BTreeMap::from([
            (KV_STATE_NAME.to_owned(), DType::F32),
            (REC_STATE_NAME.to_owned(), DType::F32),
        ]),
        device_ordinal: 0,
    };

    let code = run_cli_args(&bundle, &tokenizer, &cli_args);
    ExitCode::from(code as u8)
}
