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

//! Standalone CLI entrypoint for the multi-GPU topology template supporting `--devices` SPMD
//! execution and isolated 1-GPU worker self-dispatch via `try_parse_cli_env`.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use veriengine::Diagnostic;
use veriengine::app::{
    ModelRuntimeBundle, run_cli_args, run_weightless_with_package, try_parse_cli_env,
};
use veriengine::model::{ChatMessage, ModelTokenizer};
use veriengine::step::{ModuleKind, sha256_hex};
use veriengine_topology_template::{
    TopologyKernelArtifact, TopologyModelConfig, TopologyModelPackage, TopologyWeights,
};

struct ByteTokenizer {
    vocab_size: usize,
}

impl ByteTokenizer {
    fn encode_bytes(&self, bytes: &[u8]) -> Vec<u32> {
        let modulo = self.vocab_size.saturating_sub(1).max(1);
        let mut out: Vec<u32> = bytes
            .iter()
            .take(16)
            .map(|&b| ((b as usize % modulo) + 1) as u32)
            .collect();
        if out.is_empty() {
            out.push(1);
        }
        out
    }
}

impl ModelTokenizer for ByteTokenizer {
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

fn load_artifact(dir: &Path, target_sm: &str) -> TopologyKernelArtifact {
    let path = dir.join("topology_kernels.cubin");
    let sha256 = fs::read(&path)
        .map(|bytes| sha256_hex(&bytes))
        .unwrap_or_else(|_| std::iter::repeat_n('0', 64).collect());
    TopologyKernelArtifact {
        sha256,
        source: "topology_kernels.cubin".to_owned(),
        kind: ModuleKind::Cubin,
        target_sm: target_sm.to_owned(),
    }
}

fn main() -> ExitCode {
    let cli = match try_parse_cli_env() {
        Ok(args) => args,
        Err(code) => return ExitCode::from(code as u8),
    };
    let tp_world = std::env::var("VERIENGINE_TP_WORLD")
        .ok()
        .and_then(|s| s.parse::<u32>().ok())
        .unwrap_or(1);
    let target_sm = std::env::var("VERIENGINE_TARGET_ARCH").unwrap_or_else(|_| "sm_90".to_owned());
    let artifact_dir = std::env::var("VERIENGINE_TOPO_ARTIFACTS")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("kernels/out"));

    let cfg = TopologyModelConfig {
        tp_world,
        ..TopologyModelConfig::default()
    };
    let kernel = load_artifact(&artifact_dir, &target_sm);
    let pkg = match TopologyModelPackage::try_new(cfg.clone(), &kernel) {
        Ok(p) => p,
        Err(err) => {
            eprintln!("error: failed constructing topology package: {err}");
            return ExitCode::from(2);
        }
    };
    if cli.is_weightless() {
        let code = run_weightless_with_package(&pkg, &[artifact_dir], &cli);
        return ExitCode::from(code as u8);
    }

    let weights_path = std::env::temp_dir().join(format!(
        "veriengine-topology-weights-{}.safetensors",
        std::process::id()
    ));
    let weights = TopologyWeights::deterministic(&cfg);
    if let Err(err) = weights.write_safetensors_file(&weights_path) {
        eprintln!("error: failed writing topology weights: {err}");
        return ExitCode::from(2);
    }
    let bundle = ModelRuntimeBundle::new(Box::new(pkg), weights_path, cfg.vocab_size as usize)
        .with_artifact_roots(vec![artifact_dir])
        .with_batch_limits(cfg.max_batch_tokens, cfg.max_batch_seqs)
        .with_state_capacity(64, 16);
    let tokenizer = ByteTokenizer {
        vocab_size: cfg.vocab_size as usize,
    };
    let code = run_cli_args(&bundle, &tokenizer, &cli);
    ExitCode::from(code as u8)
}
