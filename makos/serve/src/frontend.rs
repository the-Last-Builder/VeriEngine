//! Tokenizer, Jinja chat-template rendering, `History::Boundary` projection, and UTF-8 safe
//! incremental detokenization.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use std::sync::Arc;

use makos_contract::{Diagnostic, History, ModelTokenizer};
use minijinja::value::Kwargs;
use minijinja::{
    Environment, Error as JinjaError, ErrorKind as JinjaErrorKind, Value as JinjaValue,
};
use openai_protocol::chat::{ChatMessage, MessageContent};
use openai_protocol::common::{ContentPart, Tool};
use serde::Deserialize;
use serde_json::{Map as JsonMap, Value as JsonValue};
use tokenizers::Tokenizer;

use crate::error::ServeError;

const CHAT_TEMPLATE_NAME: &str = "chat";
const DETOK_CONTEXT_TOKENS: usize = 6;

/// Default sampling hyperparameters optionally loaded from `generation_config.json`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DefaultSampling {
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<u32>,
}

/// Configuration for chat-template rendering and special EOS tokens.
#[derive(Clone, Debug, Default)]
pub struct ChatTemplateConfig {
    /// Optional Jinja chat template source.
    pub template: Option<String>,
    /// Optional beginning-of-sequence token string passed into template context as `bos_token`.
    pub bos_token: Option<String>,
    /// Optional end-of-sequence token string passed into template context as `eos_token`.
    pub eos_token: Option<String>,
    /// Extra EOS token IDs recognized as natural generation stop conditions.
    pub eos_token_ids: Vec<u32>,
    /// Optional default value for `enable_thinking` when the request omits it.
    pub default_enable_thinking: Option<bool>,
    /// Optional default sampling hyperparameters used when the client omits them.
    pub default_sampling: DefaultSampling,
}

/// Output of rendering and tokenizing a chat conversation.
#[must_use]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RenderedChat {
    /// Rendered prompt text prior to tokenization.
    pub prompt_text: String,
    /// Prompt token sequence submitted to the scheduler.
    pub prompt_tokens: Vec<u32>,
    /// Exact turn-boundary offsets aligned to completed prior assistant turns.
    pub history: History,
    /// Whether the rendered generation prompt ends inside an opened `<think>` tag.
    pub prompt_starts_reasoning: bool,
}

#[derive(Deserialize)]
struct TokenizerConfigFile {
    chat_template: Option<ChatTemplateField>,
    bos_token: Option<SpecialTokenField>,
    eos_token: Option<SpecialTokenField>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum ChatTemplateField {
    Single(String),
    Named(Vec<NamedChatTemplate>),
}

#[derive(Deserialize)]
struct NamedChatTemplate {
    name: String,
    template: String,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum SpecialTokenField {
    Text(String),
    Object { content: String },
}

impl SpecialTokenField {
    fn into_string(self) -> String {
        match self {
            Self::Text(s) => s,
            Self::Object { content } => content,
        }
    }
}

#[derive(Deserialize)]
struct ModelConfigEos {
    eos_token_id: Option<EosTokenIdField>,
}

#[derive(Deserialize)]
struct GenerationConfigFile {
    eos_token_id: Option<EosTokenIdField>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<u32>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum EosTokenIdField {
    Single(u32),
    Multiple(Vec<u32>),
}

struct CompiledChatTemplate {
    env: Environment<'static>,
    bos_token: Option<String>,
    eos_token: Option<String>,
}

/// Model-agnostic text frontend owning the tokenizer and optional Jinja chat template.
#[must_use]
pub struct TextFrontend {
    tokenizer: Arc<Tokenizer>,
    chat_template: Option<CompiledChatTemplate>,
    eos_token_ids: BTreeSet<u32>,
    special_tokens: BTreeSet<String>,
    default_enable_thinking: Option<bool>,
    default_sampling: DefaultSampling,
}

impl TextFrontend {
    /// Loads `tokenizer.json` and optional `tokenizer_config.json` / `chat_template.jinja` /
    /// `config.json` from `dir`.
    pub fn from_dir(dir: &Path) -> Result<Self, ServeError> {
        let tokenizer_path = dir.join("tokenizer.json");
        let tokenizer = Tokenizer::from_file(&tokenizer_path).map_err(|err| {
            ServeError::config(format!(
                "failed to load tokenizer from {}: {err}",
                tokenizer_path.display()
            ))
        })?;

        let mut cfg = ChatTemplateConfig::default();

        let tok_cfg_path = dir.join("tokenizer_config.json");
        if tok_cfg_path.is_file() {
            let raw = fs::read_to_string(&tok_cfg_path).map_err(|err| {
                ServeError::config(format!("failed to read {}: {err}", tok_cfg_path.display()))
            })?;
            let parsed: TokenizerConfigFile = serde_json::from_str(&raw).map_err(|err| {
                ServeError::config(format!("failed to parse {}: {err}", tok_cfg_path.display()))
            })?;
            cfg.template = match parsed.chat_template {
                Some(ChatTemplateField::Single(tpl)) if !tpl.trim().is_empty() => Some(tpl),
                Some(ChatTemplateField::Named(list)) => list
                    .iter()
                    .find(|item| item.name == "default")
                    .or_else(|| list.first())
                    .map(|item| item.template.clone())
                    .filter(|tpl| !tpl.trim().is_empty()),
                _ => None,
            };
            cfg.bos_token = parsed.bos_token.map(SpecialTokenField::into_string);
            cfg.eos_token = parsed.eos_token.map(SpecialTokenField::into_string);
        }

        if cfg.template.is_none() {
            let jinja_path = dir.join("chat_template.jinja");
            if jinja_path.is_file() {
                let tpl = fs::read_to_string(&jinja_path).map_err(|err| {
                    ServeError::config(format!("failed to read {}: {err}", jinja_path.display()))
                })?;
                if !tpl.trim().is_empty() {
                    cfg.template = Some(tpl);
                }
            }
        }

        let model_cfg_path = dir.join("config.json");
        if model_cfg_path.is_file() {
            let raw = fs::read_to_string(&model_cfg_path).map_err(|err| {
                ServeError::config(format!(
                    "failed to read {}: {err}",
                    model_cfg_path.display()
                ))
            })?;
            if let Ok(parsed) = serde_json::from_str::<ModelConfigEos>(&raw) {
                match parsed.eos_token_id {
                    Some(EosTokenIdField::Single(id)) => cfg.eos_token_ids.push(id),
                    Some(EosTokenIdField::Multiple(ids)) => cfg.eos_token_ids.extend(ids),
                    None => {}
                }
            }
        }

        let gen_cfg_path = dir.join("generation_config.json");
        if gen_cfg_path.is_file() {
            let raw = fs::read_to_string(&gen_cfg_path).map_err(|err| {
                ServeError::config(format!("failed to read {}: {err}", gen_cfg_path.display()))
            })?;
            if let Ok(parsed) = serde_json::from_str::<GenerationConfigFile>(&raw) {
                match parsed.eos_token_id {
                    Some(EosTokenIdField::Single(id)) => cfg.eos_token_ids.push(id),
                    Some(EosTokenIdField::Multiple(ids)) => cfg.eos_token_ids.extend(ids),
                    None => {}
                }
                if parsed
                    .temperature
                    .is_some_and(|t| t.is_finite() && t >= 0.0)
                {
                    cfg.default_sampling.temperature = parsed.temperature;
                }
                if parsed
                    .top_p
                    .is_some_and(|p| p.is_finite() && p > 0.0 && p <= 1.0)
                {
                    cfg.default_sampling.top_p = parsed.top_p;
                }
                if parsed.top_k.is_some_and(|k| k > 0) {
                    cfg.default_sampling.top_k = parsed.top_k;
                }
            }
        }

        Self::from_parts(tokenizer, cfg)
    }

    /// Constructs a [`TextFrontend`] directly from a HuggingFace `tokenizer.json` payload and
    /// template config without exposing `tokenizers::Tokenizer` across the public SDK boundary.
    pub fn from_tokenizer_json(
        tokenizer_json: &str,
        config: ChatTemplateConfig,
    ) -> Result<Self, ServeError> {
        let tokenizer = Tokenizer::from_bytes(tokenizer_json.as_bytes())
            .map_err(|err| ServeError::config(format!("failed to parse tokenizer JSON: {err}")))?;
        Self::from_parts(tokenizer, config)
    }

    /// Constructs a [`TextFrontend`] directly from an in-memory tokenizer and template config.
    pub(crate) fn from_parts(
        tokenizer: Tokenizer,
        config: ChatTemplateConfig,
    ) -> Result<Self, ServeError> {
        let mut eos_token_ids: BTreeSet<u32> = config.eos_token_ids.into_iter().collect();
        if let Some(ref eos_str) = config.eos_token
            && let Some(id) = tokenizer.token_to_id(eos_str)
        {
            eos_token_ids.insert(id);
        }

        let chat_template = match config.template {
            Some(source) => {
                let normalized = strip_generation_tags(&source);
                let mut env = Environment::new();
                minijinja_contrib::add_to_environment(&mut env);
                env.set_unknown_method_callback(
                    minijinja_contrib::pycompat::unknown_method_callback,
                );
                env.add_function(
                    "raise_exception",
                    |message: String| -> Result<String, JinjaError> {
                        Err(JinjaError::new(JinjaErrorKind::InvalidOperation, message))
                    },
                );
                env.add_filter("tojson", filter_tojson);
                env.add_filter("dictsort", filter_dictsort);
                env.add_template_owned(CHAT_TEMPLATE_NAME.to_owned(), normalized)
                    .map_err(|err| {
                        ServeError::config(format!("invalid chat template syntax: {err}"))
                    })?;
                Some(CompiledChatTemplate {
                    env,
                    bos_token: config.bos_token,
                    eos_token: config.eos_token,
                })
            }
            None => None,
        };

        let special_tokens: BTreeSet<String> = tokenizer
            .get_added_tokens_decoder()
            .values()
            .filter(|tok| tok.special)
            .map(|tok| tok.content.clone())
            .collect();

        Ok(Self {
            tokenizer: Arc::new(tokenizer),
            chat_template,
            eos_token_ids,
            special_tokens,
            default_enable_thinking: config.default_enable_thinking,
            default_sampling: config.default_sampling,
        })
    }

    /// Default sampling hyperparameters loaded from `generation_config.json` (if any).
    pub fn default_sampling(&self) -> DefaultSampling {
        self.default_sampling
    }

    /// Looks up the numeric token ID for `token`, if present in the tokenizer vocabulary.
    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.tokenizer.token_to_id(token)
    }

    /// Returns the set of recognized natural EOS token IDs.
    pub fn eos_token_ids(&self) -> &BTreeSet<u32> {
        &self.eos_token_ids
    }

    /// Returns the set of special token strings declared by the loaded tokenizer.
    pub fn special_tokens(&self) -> &BTreeSet<String> {
        &self.special_tokens
    }

    /// Returns `true` if a Jinja chat template is configured.
    pub fn has_chat_template(&self) -> bool {
        self.chat_template.is_some()
    }

    /// Encodes `text` into token IDs.
    pub fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>, ServeError> {
        let encoding = self
            .tokenizer
            .encode(text, add_special_tokens)
            .map_err(|err| ServeError::Internal {
                message: format!("tokenizer encode failed: {err}"),
            })?;
        Ok(encoding.get_ids().to_vec())
    }

    /// Detokenizes a token sequence into UTF-8 text.
    pub fn detokenize(
        &self,
        tokens: &[u32],
        skip_special_tokens: bool,
    ) -> Result<String, ServeError> {
        self.tokenizer
            .decode(tokens, skip_special_tokens)
            .map_err(|err| ServeError::Internal {
                message: format!("tokenizer detokenization failed: {err}"),
            })
    }

    /// Creates a stateful UTF-8 safe incremental detokenizer.
    pub fn incremental_detokenizer(&self, skip_special_tokens: bool) -> IncrementalDetokenizer {
        IncrementalDetokenizer::new(Arc::clone(&self.tokenizer), skip_special_tokens)
    }

    /// Renders a chat conversation, tokenizes it, and optionally computes exact
    /// [`History::Boundary`] offsets for completed prior assistant turns when
    /// `compute_turn_boundaries` is enabled (required only by engines carrying `PerSeq` state).
    pub(crate) fn render_chat(
        &self,
        messages: &[ChatMessage],
        tools: Option<&[Tool]>,
        add_generation_prompt: bool,
        continue_final_message: bool,
        extra_kwargs: &BTreeMap<String, JsonValue>,
        compute_turn_boundaries: bool,
    ) -> Result<RenderedChat, ServeError> {
        if messages.is_empty() {
            return Err(ServeError::bad_request(
                Some("messages"),
                "empty_messages",
                "messages must contain at least one message",
            ));
        }

        let normalized_messages: Vec<JsonValue> = messages
            .iter()
            .enumerate()
            .map(|(idx, msg)| normalize_chat_message(msg, idx))
            .collect::<Result<Vec<_>, _>>()?;

        let tools_json = tools
            .filter(|t| !t.is_empty())
            .map(serde_json::to_value)
            .transpose()
            .map_err(|err| ServeError::Internal {
                message: format!("failed to serialize tools for chat template: {err}"),
            })?;

        let effective_add_gen = if continue_final_message {
            false
        } else {
            add_generation_prompt
        };

        let mut merged_kwargs = extra_kwargs.clone();
        if let Some(default_thinking) = self.default_enable_thinking {
            merged_kwargs
                .entry("enable_thinking".to_owned())
                .or_insert(JsonValue::Bool(default_thinking));
        }

        let prompt_text = self.render_messages_raw(
            &normalized_messages,
            tools_json.as_ref(),
            effective_add_gen,
            &merged_kwargs,
        )?;
        let add_special_tokens = !self.has_chat_template();
        let prompt_tokens = self.encode(&prompt_text, add_special_tokens)?;

        let history = if compute_turn_boundaries {
            let mut turn_end_tokens = Vec::new();
            let mut prev_boundary = 0usize;
            for (idx, msg) in messages.iter().enumerate() {
                if idx + 1 >= messages.len() {
                    break;
                }
                if !matches!(msg, ChatMessage::Assistant { .. }) {
                    continue;
                }
                let prefix_text = match self.render_messages_raw(
                    &normalized_messages[..=idx],
                    tools_json.as_ref(),
                    false,
                    &merged_kwargs,
                ) {
                    Ok(text) => text,
                    Err(_) => continue,
                };
                let Ok(prefix_tokens) = self.encode(&prefix_text, add_special_tokens) else {
                    continue;
                };
                let len = prefix_tokens.len();
                if len > prev_boundary
                    && len < prompt_tokens.len()
                    && prompt_tokens.starts_with(&prefix_tokens)
                {
                    turn_end_tokens.push(len);
                    prev_boundary = len;
                }
            }

            if turn_end_tokens.is_empty() {
                History::Flat
            } else {
                History::Boundary { turn_end_tokens }
            }
        } else {
            History::Flat
        };

        let prompt_starts_reasoning = prompt_text.trim_end().ends_with("<think>");

        Ok(RenderedChat {
            prompt_text,
            prompt_tokens,
            history,
            prompt_starts_reasoning,
        })
    }

    /// Renders a model-agnostic `ChatMessage` conversation through the loaded chat template
    /// and tokenizer.
    pub fn render_contract_chat(
        &self,
        messages: &[makos_contract::ChatMessage],
        add_generation_prompt: bool,
        compute_turn_boundaries: bool,
    ) -> Result<RenderedChat, ServeError> {
        if messages.is_empty() {
            return Err(ServeError::bad_request(
                Some("messages"),
                "empty_messages",
                "messages must contain at least one message",
            ));
        }

        let normalized_messages: Vec<JsonValue> = messages
            .iter()
            .map(|msg| {
                serde_json::json!({
                    "role": msg.role.as_str(),
                    "content": msg.content,
                })
            })
            .collect();

        let mut merged_kwargs = BTreeMap::new();
        if let Some(default_thinking) = self.default_enable_thinking {
            merged_kwargs.insert(
                "enable_thinking".to_owned(),
                JsonValue::Bool(default_thinking),
            );
        }

        let prompt_text = self.render_messages_raw(
            &normalized_messages,
            None,
            add_generation_prompt,
            &merged_kwargs,
        )?;
        let add_special_tokens = !self.has_chat_template();
        let prompt_tokens = self.encode(&prompt_text, add_special_tokens)?;

        let history = if compute_turn_boundaries {
            let mut turn_end_tokens = Vec::new();
            let mut prev_boundary = 0usize;
            for (idx, msg) in messages.iter().enumerate() {
                if idx + 1 >= messages.len() {
                    break;
                }
                if msg.role != makos_contract::ChatRole::Assistant {
                    continue;
                }
                let prefix_text = match self.render_messages_raw(
                    &normalized_messages[..=idx],
                    None,
                    false,
                    &merged_kwargs,
                ) {
                    Ok(text) => text,
                    Err(_) => continue,
                };
                let Ok(prefix_tokens) = self.encode(&prefix_text, add_special_tokens) else {
                    continue;
                };
                let len = prefix_tokens.len();
                if len > prev_boundary
                    && len < prompt_tokens.len()
                    && prompt_tokens.starts_with(&prefix_tokens)
                {
                    turn_end_tokens.push(len);
                    prev_boundary = len;
                }
            }
            if turn_end_tokens.is_empty() {
                History::Flat
            } else {
                History::Boundary { turn_end_tokens }
            }
        } else {
            History::Flat
        };

        let prompt_starts_reasoning = prompt_text.trim_end().ends_with("<think>");

        Ok(RenderedChat {
            prompt_text,
            prompt_tokens,
            history,
            prompt_starts_reasoning,
        })
    }

    fn render_messages_raw(
        &self,
        messages: &[JsonValue],
        tools: Option<&JsonValue>,
        add_generation_prompt: bool,
        extra_kwargs: &BTreeMap<String, JsonValue>,
    ) -> Result<String, ServeError> {
        let Some(ref compiled) = self.chat_template else {
            return Ok(render_fallback_chat(messages, add_generation_prompt));
        };

        let mut ctx = JsonMap::new();
        ctx.insert("messages".to_owned(), JsonValue::Array(messages.to_vec()));
        ctx.insert(
            "add_generation_prompt".to_owned(),
            JsonValue::Bool(add_generation_prompt),
        );
        if let Some(tools_val) = tools {
            ctx.insert("tools".to_owned(), tools_val.clone());
        }
        if let Some(ref bos) = compiled.bos_token {
            ctx.insert("bos_token".to_owned(), JsonValue::String(bos.clone()));
        }
        if let Some(ref eos) = compiled.eos_token {
            ctx.insert("eos_token".to_owned(), JsonValue::String(eos.clone()));
        }
        for (k, v) in extra_kwargs {
            ctx.insert(k.clone(), v.clone());
        }

        let template = compiled
            .env
            .get_template(CHAT_TEMPLATE_NAME)
            .map_err(|err| ServeError::Internal {
                message: format!("compiled chat template missing: {err}"),
            })?;
        template
            .render(JinjaValue::from_serialize(&ctx))
            .map_err(|err| {
                ServeError::bad_request(
                    Some("messages"),
                    "chat_template_error",
                    format!("failed to render chat template: {err}"),
                )
            })
    }
}

impl ModelTokenizer for TextFrontend {
    fn encode_conversation(
        &self,
        messages: &[makos_contract::ChatMessage],
    ) -> Result<Vec<u32>, Diagnostic> {
        self.render_contract_chat(messages, true, false)
            .map(|rendered| rendered.prompt_tokens)
            .map_err(|err| {
                Diagnostic::caller_api(
                    "TextFrontend::encode_conversation",
                    "valid chat conversation",
                    err.to_string(),
                    "failed to render and tokenize chat conversation",
                )
            })
    }

    fn encode_text(&self, text: &str) -> Result<Vec<u32>, Diagnostic> {
        self.encode(text, true).map_err(|err| {
            Diagnostic::caller_api(
                "TextFrontend::encode_text",
                "valid UTF-8 text input",
                err.to_string(),
                "failed to tokenize text input",
            )
        })
    }

    fn decode_tokens(&self, tokens: &[u32]) -> Result<String, Diagnostic> {
        self.detokenize(tokens, true).map_err(|err| {
            Diagnostic::caller_api(
                "TextFrontend::detokenize",
                "valid token ID sequence",
                err.to_string(),
                "failed to detokenize token IDs",
            )
        })
    }
}

fn normalize_message_content(content: &MessageContent, index: usize) -> Result<String, ServeError> {
    match content {
        MessageContent::Text(text) => Ok(text.clone()),
        MessageContent::Parts(parts) => {
            let mut joined = String::new();
            for part in parts {
                match part {
                    ContentPart::Text { text } => joined.push_str(text),
                    _ => {
                        return Err(ServeError::bad_request(
                            Some("messages"),
                            "unsupported_multimodal_content",
                            format!(
                                "messages[{index}] contains non-text content part, which is not supported"
                            ),
                        ));
                    }
                }
            }
            Ok(joined)
        }
    }
}

fn normalize_chat_message(msg: &ChatMessage, index: usize) -> Result<JsonValue, ServeError> {
    let mut obj = JsonMap::new();
    match msg {
        ChatMessage::System { content, name, .. } => {
            obj.insert("role".to_owned(), JsonValue::String("system".to_owned()));
            obj.insert(
                "content".to_owned(),
                JsonValue::String(normalize_message_content(content, index)?),
            );
            if let Some(name) = name {
                obj.insert("name".to_owned(), JsonValue::String(name.clone()));
            }
        }
        ChatMessage::Developer { content, name, .. } => {
            obj.insert("role".to_owned(), JsonValue::String("system".to_owned()));
            obj.insert(
                "content".to_owned(),
                JsonValue::String(normalize_message_content(content, index)?),
            );
            if let Some(name) = name {
                obj.insert("name".to_owned(), JsonValue::String(name.clone()));
            }
        }
        ChatMessage::Root { content, name } => {
            obj.insert("role".to_owned(), JsonValue::String("system".to_owned()));
            obj.insert(
                "content".to_owned(),
                JsonValue::String(normalize_message_content(content, index)?),
            );
            if let Some(name) = name {
                obj.insert("name".to_owned(), JsonValue::String(name.clone()));
            }
        }
        ChatMessage::User { content, name, .. } => {
            obj.insert("role".to_owned(), JsonValue::String("user".to_owned()));
            obj.insert(
                "content".to_owned(),
                JsonValue::String(normalize_message_content(content, index)?),
            );
            if let Some(name) = name {
                obj.insert("name".to_owned(), JsonValue::String(name.clone()));
            }
        }
        ChatMessage::Assistant {
            content,
            name,
            tool_calls,
            reasoning,
            ..
        } => {
            obj.insert("role".to_owned(), JsonValue::String("assistant".to_owned()));
            if let Some(content) = content {
                obj.insert(
                    "content".to_owned(),
                    JsonValue::String(normalize_message_content(content, index)?),
                );
            } else {
                obj.insert("content".to_owned(), JsonValue::Null);
            }
            if let Some(name) = name {
                obj.insert("name".to_owned(), JsonValue::String(name.clone()));
            }
            if let Some(ref reasoning_text) = reasoning.text {
                obj.insert(
                    "reasoning_content".to_owned(),
                    JsonValue::String(reasoning_text.clone()),
                );
            }
            if let Some(calls) = tool_calls {
                let mut calls_json =
                    serde_json::to_value(calls).map_err(|err| ServeError::Internal {
                        message: format!("failed to serialize assistant tool calls: {err}"),
                    })?;
                canonicalize_tool_call_arguments(&mut calls_json);
                obj.insert("tool_calls".to_owned(), calls_json);
            }
        }
        ChatMessage::Tool {
            content,
            tool_call_id,
        } => {
            obj.insert("role".to_owned(), JsonValue::String("tool".to_owned()));
            obj.insert(
                "content".to_owned(),
                JsonValue::String(normalize_message_content(content, index)?),
            );
            obj.insert(
                "tool_call_id".to_owned(),
                JsonValue::String(tool_call_id.clone()),
            );
        }
        ChatMessage::Function { content, name } => {
            obj.insert("role".to_owned(), JsonValue::String("function".to_owned()));
            obj.insert(
                "content".to_owned(),
                content
                    .as_ref()
                    .map(|c| JsonValue::String(c.clone()))
                    .unwrap_or(JsonValue::Null),
            );
            obj.insert("name".to_owned(), JsonValue::String(name.clone()));
        }
    }
    Ok(JsonValue::Object(obj))
}

fn render_fallback_chat(messages: &[JsonValue], add_generation_prompt: bool) -> String {
    let mut out = String::new();
    for msg in messages {
        let role = msg
            .get("role")
            .and_then(JsonValue::as_str)
            .unwrap_or("user");
        let content = msg
            .get("content")
            .and_then(JsonValue::as_str)
            .unwrap_or_default();
        out.push_str(role);
        out.push_str(": ");
        out.push_str(content);
        out.push('\n');
    }
    if add_generation_prompt {
        out.push_str("assistant: ");
    }
    out
}

/// Sliding-window incremental detokenizer that preserves tokenizer spacing context and holds
/// incomplete multi-byte UTF-8 replacement sequences until subsequent tokens complete them.
pub struct IncrementalDetokenizer {
    tokenizer: Arc<Tokenizer>,
    skip_special_tokens: bool,
    tokens: Vec<u32>,
    prefix_offset: usize,
    read_offset: usize,
}

impl IncrementalDetokenizer {
    /// Creates a new empty incremental detokenizer.
    pub(crate) fn new(tokenizer: Arc<Tokenizer>, skip_special_tokens: bool) -> Self {
        Self {
            tokenizer,
            skip_special_tokens,
            tokens: Vec::new(),
            prefix_offset: 0,
            read_offset: 0,
        }
    }

    /// Appends one generated token and returns any newly completed UTF-8 text chunk.
    pub fn push(&mut self, token_id: u32) -> Result<String, ServeError> {
        self.tokens.push(token_id);
        self.emit_delta(false)
    }

    /// Flushes any trailing buffered tokens at end of generation.
    pub fn finish(&mut self) -> Result<String, ServeError> {
        if self.read_offset >= self.tokens.len() {
            return Ok(String::new());
        }
        self.emit_delta(true)
    }

    /// Returns all tokens accumulated so far.
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    fn emit_delta(&mut self, force_flush: bool) -> Result<String, ServeError> {
        let prefix_text = self
            .tokenizer
            .decode(
                &self.tokens[self.prefix_offset..self.read_offset],
                self.skip_special_tokens,
            )
            .map_err(|err| ServeError::Internal {
                message: format!("incremental detokenization failed: {err}"),
            })?;
        let new_text = self
            .tokenizer
            .decode(&self.tokens[self.prefix_offset..], self.skip_special_tokens)
            .map_err(|err| ServeError::Internal {
                message: format!("incremental detokenization failed: {err}"),
            })?;

        if !force_flush && new_text.ends_with('\u{FFFD}') {
            return Ok(String::new());
        }

        let delta = if new_text.len() > prefix_text.len() && new_text.starts_with(&prefix_text) {
            new_text[prefix_text.len()..].to_owned()
        } else if force_flush || new_text.len() > prefix_text.len() {
            let common = common_char_prefix_bytes(&prefix_text, &new_text);
            new_text[common..].to_owned()
        } else {
            String::new()
        };

        if !delta.is_empty()
            || force_flush
            || self.tokens.len().saturating_sub(self.read_offset) > DETOK_CONTEXT_TOKENS
        {
            self.prefix_offset = self.read_offset;
            self.read_offset = self.tokens.len();
        }
        Ok(delta)
    }
}

fn common_char_prefix_bytes(a: &str, b: &str) -> usize {
    let mut byte_len = 0usize;
    for (ca, cb) in a.chars().zip(b.chars()) {
        if ca != cb {
            break;
        }
        byte_len += ca.len_utf8();
    }
    byte_len
}

fn canonicalize_tool_call_arguments(calls_json: &mut JsonValue) {
    let Some(items) = calls_json.as_array_mut() else {
        return;
    };
    for call in items {
        let Some(func) = call.get_mut("function").and_then(JsonValue::as_object_mut) else {
            continue;
        };
        let Some(args_val) = func.get_mut("arguments") else {
            continue;
        };
        let Some(raw) = args_val.as_str() else {
            continue;
        };
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            *args_val = JsonValue::Object(JsonMap::new());
        } else if let Ok(parsed @ JsonValue::Object(_)) = serde_json::from_str::<JsonValue>(trimmed)
        {
            *args_val = parsed;
        }
    }
}

/// Strips Jinja `{% generation %}` / `{% endgeneration %}` training-mask directives (including
/// optional whitespace-trim markers `{%- ... -%}`) so standard inference templates compile cleanly.
fn strip_generation_tags(source: &str) -> String {
    let mut out = String::with_capacity(source.len());
    let mut rest = source;
    while let Some(open_idx) = rest.find("{%") {
        out.push_str(&rest[..open_idx]);
        let after_open = &rest[open_idx + 2..];
        let Some(close_rel) = after_open.find("%}") else {
            out.push_str(&rest[open_idx..]);
            return out;
        };
        let raw_inner = &after_open[..close_rel];
        let trim_before = raw_inner.starts_with('-');
        let trim_after = raw_inner.ends_with('-');
        let trimmed = raw_inner
            .trim_start_matches(['-', '+'])
            .trim_end_matches(['-', '+'])
            .trim();
        let after_tag = &after_open[close_rel + 2..];
        if trimmed == "generation" || trimmed == "endgeneration" {
            if trim_before {
                let new_len = out.trim_end_matches(char::is_whitespace).len();
                out.truncate(new_len);
            }
            rest = if trim_after {
                after_tag.trim_start_matches(char::is_whitespace)
            } else {
                after_tag
            };
        } else {
            out.push_str(&rest[open_idx..open_idx + 2 + close_rel + 2]);
            rest = after_tag;
        }
    }
    out.push_str(rest);
    out
}

fn filter_tojson(
    value: JinjaValue,
    indent_arg: Option<JinjaValue>,
    kwargs: Kwargs,
) -> Result<JinjaValue, JinjaError> {
    let sort_keys: bool = kwargs.get("sort_keys").unwrap_or(false);
    let separators: Option<Vec<String>> = kwargs.get("separators")?;
    let kw_indent: Option<JinjaValue> = kwargs.get("indent")?;
    let _ensure_ascii: Option<bool> = kwargs.get("ensure_ascii")?;
    kwargs.assert_all_used()?;

    let indent_spaces = parse_json_indent(kw_indent.or(indent_arg))?;
    let (item_sep, key_sep) = match separators {
        Some(ref pair) if pair.len() == 2 => (pair[0].as_str(), pair[1].as_str()),
        Some(ref pair) => {
            return Err(JinjaError::new(
                JinjaErrorKind::InvalidOperation,
                format!(
                    "tojson separators must contain 2 strings, got {}",
                    pair.len()
                ),
            ));
        }
        None if indent_spaces.is_some() => (",", ": "),
        None => (", ", ": "),
    };

    let json_val = serde_json::to_value(&value).map_err(|err| {
        JinjaError::new(
            JinjaErrorKind::InvalidOperation,
            format!("failed to serialize value as JSON: {err}"),
        )
    })?;

    let mut out = String::new();
    format_json_value(
        &json_val,
        sort_keys,
        item_sep,
        key_sep,
        indent_spaces,
        0,
        &mut out,
    )?;
    Ok(JinjaValue::from_safe_string(out))
}

fn parse_json_indent(val: Option<JinjaValue>) -> Result<Option<usize>, JinjaError> {
    let Some(v) = val else {
        return Ok(None);
    };
    if v.is_none() || v.is_undefined() {
        return Ok(None);
    }
    if v.kind() == minijinja::value::ValueKind::Bool {
        return Ok(v.is_true().then_some(2));
    }
    if let Ok(n) = usize::try_from(v.clone()) {
        return Ok(Some(n));
    }
    Err(JinjaError::new(
        JinjaErrorKind::InvalidOperation,
        format!("invalid tojson indent value: {v}"),
    ))
}

fn format_json_value(
    val: &JsonValue,
    sort_keys: bool,
    item_sep: &str,
    key_sep: &str,
    indent: Option<usize>,
    depth: usize,
    out: &mut String,
) -> Result<(), JinjaError> {
    match val {
        JsonValue::Null | JsonValue::Bool(_) | JsonValue::Number(_) | JsonValue::String(_) => {
            let encoded = serde_json::to_string(val).map_err(|err| {
                JinjaError::new(
                    JinjaErrorKind::InvalidOperation,
                    format!("JSON scalar serialization failed: {err}"),
                )
            })?;
            out.push_str(&encoded);
        }
        JsonValue::Array(items) => {
            out.push('[');
            if !items.is_empty() {
                for (idx, item) in items.iter().enumerate() {
                    if idx > 0 {
                        out.push_str(item_sep);
                    }
                    if let Some(step) = indent {
                        out.push('\n');
                        for _ in 0..step.saturating_mul(depth + 1) {
                            out.push(' ');
                        }
                    }
                    format_json_value(item, sort_keys, item_sep, key_sep, indent, depth + 1, out)?;
                }
                if let Some(step) = indent {
                    out.push('\n');
                    for _ in 0..step.saturating_mul(depth) {
                        out.push(' ');
                    }
                }
            }
            out.push(']');
        }
        JsonValue::Object(map) => {
            out.push('{');
            if !map.is_empty() {
                let mut entries: Vec<(&String, &JsonValue)> = map.iter().collect();
                if sort_keys {
                    entries.sort_by_key(|(a, _)| *a);
                }
                for (idx, (k, v)) in entries.into_iter().enumerate() {
                    if idx > 0 {
                        out.push_str(item_sep);
                    }
                    if let Some(step) = indent {
                        out.push('\n');
                        for _ in 0..step.saturating_mul(depth + 1) {
                            out.push(' ');
                        }
                    }
                    let encoded_key = serde_json::to_string(k).map_err(|err| {
                        JinjaError::new(
                            JinjaErrorKind::InvalidOperation,
                            format!("JSON key serialization failed: {err}"),
                        )
                    })?;
                    out.push_str(&encoded_key);
                    out.push_str(key_sep);
                    format_json_value(v, sort_keys, item_sep, key_sep, indent, depth + 1, out)?;
                }
                if let Some(step) = indent {
                    out.push('\n');
                    for _ in 0..step.saturating_mul(depth) {
                        out.push(' ');
                    }
                }
            }
            out.push('}');
        }
    }
    Ok(())
}

fn filter_dictsort(value: JinjaValue, kwargs: Kwargs) -> Result<JinjaValue, JinjaError> {
    let case_sensitive: bool = kwargs.get("case_sensitive").unwrap_or(false);
    let by: String = kwargs
        .get::<Option<String>>("by")?
        .unwrap_or_else(|| "key".to_owned());
    let reverse: bool = kwargs.get("reverse").unwrap_or(false);
    kwargs.assert_all_used()?;

    if by != "key" && by != "value" {
        return Err(JinjaError::new(
            JinjaErrorKind::InvalidOperation,
            format!("dictsort `by` must be 'key' or 'value', got '{by}'"),
        ));
    }

    let mut pairs: Vec<(JinjaValue, JinjaValue)> = Vec::new();
    for key in value.try_iter()? {
        let item = value.get_item(&key)?;
        pairs.push((key, item));
    }

    let sort_key = |v: &JinjaValue| -> String {
        let raw = v
            .as_str()
            .map(str::to_owned)
            .unwrap_or_else(|| v.to_string());
        if case_sensitive {
            raw
        } else {
            raw.to_lowercase()
        }
    };

    pairs.sort_by(|(ka, va), (kb, vb)| {
        let ord = if by == "value" {
            sort_key(va)
                .cmp(&sort_key(vb))
                .then_with(|| sort_key(ka).cmp(&sort_key(kb)))
        } else {
            sort_key(ka).cmp(&sort_key(kb))
        };
        if reverse { ord.reverse() } else { ord }
    });

    Ok(JinjaValue::from_iter(
        pairs.into_iter().map(|(k, v)| JinjaValue::from(vec![k, v])),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use minijinja::context;

    #[test]
    fn strip_generation_tags_removes_only_training_markers() {
        let tpl = "{%- if role == 'assistant' -%}{%- generation -%}{{- body -}}{%- endgeneration -%}{%- endif -%}";
        let stripped = strip_generation_tags(tpl);
        assert_eq!(
            stripped,
            "{%- if role == 'assistant' -%}{{- body -}}{%- endif -%}"
        );

        let spaced =
            "{% if x %}\n  {%- generation -%}\n  hello\n  {%- endgeneration -%}\n{% endif %}";
        assert_eq!(strip_generation_tags(spaced), "{% if x %}hello{% endif %}");
    }

    #[test]
    fn canonicalize_tool_call_arguments_parses_json_object_strings() {
        let mut calls = serde_json::json!([
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "search", "arguments": "{\"q\":\"rust\",\"n\":2}"}
            },
            {
                "id": "call_2",
                "type": "function",
                "function": {"name": "ping", "arguments": "  "}
            }
        ]);
        canonicalize_tool_call_arguments(&mut calls);
        assert_eq!(
            calls[0]["function"]["arguments"],
            serde_json::json!({"q": "rust", "n": 2})
        );
        assert_eq!(calls[1]["function"]["arguments"], serde_json::json!({}));
    }

    #[test]
    fn jinja_tojson_and_dictsort_filters_match_standard_behavior() {
        let mut env = Environment::new();
        env.add_filter("tojson", filter_tojson);
        env.add_filter("dictsort", filter_dictsort);

        env.add_template(
            "t",
            concat!(
                "{{ obj | tojson(sort_keys=true, separators=(',', ':')) }}|",
                "{% for k, v in obj | dictsort(case_sensitive=true) %}{{ k }}={{ v }};{% endfor %}|",
                "{{ obj | tojson(2) }}|",
                "{{ num | tojson }}",
            ),
        )
        .unwrap();

        let obj = serde_json::json!({"b": 2, "A": 1, "a": 3});
        let rendered = env
            .get_template("t")
            .unwrap()
            .render(context!(obj => obj, num => 42))
            .unwrap();
        let parts: Vec<&str> = rendered.split('|').collect();
        assert_eq!(parts[0], r#"{"A":1,"a":3,"b":2}"#);
        assert_eq!(parts[1], "A=1;a=3;b=2;");
        assert!(parts[2].contains("\n  \"A\": 1"));
        assert_eq!(parts[3], "42");
    }

    #[test]
    fn render_contract_chat_renders_template_and_computes_turn_boundaries() {
        let mut vocab: Vec<(&str, u32)> = vec![
            ("<unk>", 0),
            ("user", 1),
            ("assistant", 2),
            ("hello", 3),
            ("world", 4),
            ("followup", 5),
        ];
        let vocab_json: serde_json::Value = serde_json::Value::Object(
            vocab
                .drain(..)
                .map(|(k, v)| (k.to_owned(), serde_json::Value::from(v)))
                .collect(),
        );
        let tok_json = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": { "type": "Whitespace" },
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": vocab_json,
                "unk_token": "<unk>"
            }
        });
        let tokenizer = Tokenizer::from_bytes(tok_json.to_string().as_bytes()).unwrap();
        let cfg = ChatTemplateConfig {
            template: Some(
                "{% for m in messages %}{{ m.role }} {{ m.content }} {% endfor %}{% if add_generation_prompt %}assistant {% endif %}"
                    .to_owned(),
            ),
            ..ChatTemplateConfig::default()
        };
        let frontend = TextFrontend::from_parts(tokenizer, cfg).unwrap();

        assert!(frontend.render_contract_chat(&[], true, false).is_err());

        let msgs = vec![
            makos_contract::ChatMessage {
                role: makos_contract::ChatRole::User,
                content: "hello".to_owned(),
            },
            makos_contract::ChatMessage {
                role: makos_contract::ChatRole::Assistant,
                content: "world".to_owned(),
            },
            makos_contract::ChatMessage {
                role: makos_contract::ChatRole::User,
                content: "followup".to_owned(),
            },
        ];
        let rendered = frontend.render_contract_chat(&msgs, true, true).unwrap();
        assert_eq!(rendered.prompt_tokens, vec![1, 3, 2, 4, 1, 5, 2]);
        assert_eq!(
            rendered.history,
            History::Boundary {
                turn_end_tokens: vec![4],
            }
        );

        let tok: &dyn ModelTokenizer = &frontend;
        assert_eq!(
            tok.encode_conversation(&msgs).unwrap(),
            rendered.prompt_tokens
        );
        assert_eq!(tok.encode_text("hello world").unwrap(), vec![3, 4]);
        assert_eq!(tok.decode_tokens(&[3, 4]).unwrap(), "hello world");
    }
}
