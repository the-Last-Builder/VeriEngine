//! Stop-sequence tracking and streaming/complete reasoning & tool-call parsing built on upstream
//! `reasoning-parser` and `tool-parser` crates.

use std::collections::BTreeSet;
use std::sync::Arc;

use openai_protocol::common::{
    FunctionCallDelta, FunctionCallResponse, Tool, ToolCall, ToolCallDelta,
};
use reasoning_parser::{ParserFactory as ReasoningParserFactory, ReasoningParser};
use tool_parser::types::ToolCallItem;
use tool_parser::{ParserFactory as ToolParserFactory, ToolParser};

use crate::error::ServeError;

/// Result of pushing one text chunk into [`StopTracker`].
#[must_use]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StopStep {
    /// Text guaranteed not to be part of a stop sequence and safe to emit immediately.
    pub emit: String,
    /// Matched stop sequence if generation should halt.
    pub matched: Option<String>,
}

/// Incremental stop-sequence detector holding back only minimal partial stop prefixes so partial
/// stop strings are never leaked into SSE streams.
#[must_use]
#[derive(Clone, Debug)]
pub struct StopTracker {
    stops: Vec<String>,
    no_stop_trim: bool,
    pending: String,
    stopped: bool,
}

impl StopTracker {
    /// Creates a stop tracker for the given non-empty stop strings.
    pub fn new(stops: Vec<String>, no_stop_trim: bool) -> Self {
        let filtered = stops.into_iter().filter(|s| !s.is_empty()).collect();
        Self {
            stops: filtered,
            no_stop_trim,
            pending: String::new(),
            stopped: false,
        }
    }

    /// Returns `true` if a stop sequence has already matched.
    pub fn is_stopped(&self) -> bool {
        self.stopped
    }

    /// Feeds one newly detokenized text chunk and returns safe-to-emit text plus any matched stop.
    pub fn push(&mut self, chunk: &str) -> StopStep {
        if self.stopped || chunk.is_empty() {
            return StopStep::default();
        }
        if self.stops.is_empty() {
            return StopStep {
                emit: chunk.to_owned(),
                matched: None,
            };
        }

        self.pending.push_str(chunk);

        let mut earliest: Option<(usize, &str)> = None;
        for stop in &self.stops {
            if let Some(pos) = self.pending.find(stop.as_str()) {
                match earliest {
                    None => earliest = Some((pos, stop.as_str())),
                    Some((best_pos, best_stop))
                        if pos < best_pos || (pos == best_pos && stop.len() > best_stop.len()) =>
                    {
                        earliest = Some((pos, stop.as_str()));
                    }
                    _ => {}
                }
            }
        }

        if let Some((pos, matched_str)) = earliest {
            let matched = matched_str.to_owned();
            let cut = if self.no_stop_trim {
                pos + matched.len()
            } else {
                pos
            };
            let emit = self.pending[..cut].to_owned();
            self.pending.clear();
            self.stopped = true;
            return StopStep {
                emit,
                matched: Some(matched),
            };
        }

        let holdback = longest_stop_prefix_suffix(&self.pending, &self.stops);
        let safe_len = self.pending.len().saturating_sub(holdback);
        if safe_len == 0 {
            return StopStep::default();
        }
        let emit = self.pending[..safe_len].to_owned();
        self.pending.drain(..safe_len);
        StopStep {
            emit,
            matched: None,
        }
    }

    /// Flushes any held-back partial prefix when the stream ends naturally without matching a stop.
    pub fn flush(&mut self) -> String {
        if self.stopped {
            return String::new();
        }
        std::mem::take(&mut self.pending)
    }
}

fn longest_stop_prefix_suffix(pending: &str, stops: &[String]) -> usize {
    let mut best = 0usize;
    for stop in stops {
        let max_len = pending.len().min(stop.len().saturating_sub(1));
        for (idx, _) in pending.char_indices() {
            let suffix_len = pending.len() - idx;
            if suffix_len > max_len || suffix_len <= best {
                continue;
            }
            if stop.starts_with(&pending[idx..]) {
                best = suffix_len;
                break;
            }
        }
    }
    best
}

/// Shared upstream parser factories validated once at startup.
pub struct ParserFactories {
    reasoning: ReasoningParserFactory,
    tool: ToolParserFactory,
}

impl Default for ParserFactories {
    fn default() -> Self {
        Self::new()
    }
}

impl ParserFactories {
    /// Initializes upstream reasoning and tool parser registries.
    pub fn new() -> Self {
        Self {
            reasoning: ReasoningParserFactory::new(),
            tool: ToolParserFactory::new(),
        }
    }

    /// Validates that an optional reasoning parser name exists in the registry.
    pub fn validate_reasoning_parser(&self, name: Option<&str>) -> Result<(), ServeError> {
        if let Some(parser_name) = name
            && self
                .reasoning
                .registry()
                .create_parser(parser_name)
                .is_none()
        {
            return Err(ServeError::config(format!(
                "unknown reasoning parser '{parser_name}'; available parsers: {}",
                self.reasoning.list_parsers().join(", ")
            )));
        }
        Ok(())
    }

    /// Validates that an optional tool parser name exists in the registry.
    pub fn validate_tool_parser(&self, name: Option<&str>) -> Result<(), ServeError> {
        if let Some(parser_name) = name
            && !self.tool.has_parser(parser_name)
        {
            let mut available = self.tool.list_parsers();
            available.sort();
            return Err(ServeError::config(format!(
                "unknown tool parser '{parser_name}'; available parsers: {}",
                available.join(", ")
            )));
        }
        Ok(())
    }

    /// Instantiates a fresh reasoning parser for one request.
    pub fn create_reasoning(&self, name: Option<&str>) -> Option<Box<dyn ReasoningParser>> {
        name.and_then(|n| self.reasoning.registry().create_parser(n))
    }

    /// Instantiates a fresh tool parser for one request.
    pub fn create_tool(&self, name: Option<&str>) -> Option<Box<dyn ToolParser>> {
        name.and_then(|n| self.tool.registry().create_parser(n))
    }

    /// Returns whether the selected reasoning parser requires preserving special tokens during
    /// detokenization.
    pub fn reasoning_requires_special_tokens(&self, name: Option<&str>) -> bool {
        self.create_reasoning(name)
            .is_some_and(|parser| parser.requires_special_tokens())
    }

    /// Returns whether the selected tool parser relies on any special token declared by the
    /// loaded tokenizer as a tool-call marker.
    pub fn tool_requires_special_tokens(
        &self,
        name: Option<&str>,
        special_tokens: &BTreeSet<String>,
    ) -> bool {
        self.create_tool(name).is_some_and(|parser| {
            special_tokens
                .iter()
                .any(|tok| parser.has_tool_markers(tok))
        })
    }
}

/// Incremental parsed delta for one chat streaming step.
#[derive(Clone, Debug, Default)]
pub struct ParsedChatDelta {
    pub reasoning: Option<String>,
    pub content: Option<String>,
    pub tool_calls: Vec<ToolCallDelta>,
}

impl ParsedChatDelta {
    /// Returns `true` when no reasoning, content, or tool-call delta is present.
    pub fn is_empty(&self) -> bool {
        self.reasoning.is_none() && self.content.is_none() && self.tool_calls.is_empty()
    }
}

/// Outcome of feeding one chunk into [`ChatStreamParser`].
#[derive(Clone, Debug, Default)]
pub struct ChatFeedOutcome {
    pub delta: ParsedChatDelta,
    pub matched_stop: Option<String>,
}

/// Complete parsed chat message for non-streaming responses.
#[derive(Clone, Debug, Default)]
pub struct ParsedChatComplete {
    pub reasoning: Option<String>,
    pub content: Option<String>,
    pub tool_calls: Vec<ToolCall>,
}

/// Stateful per-request streaming pipeline composing stop-sequence holdback, reasoning extraction,
/// and incremental tool-call parsing.
pub struct ChatStreamParser {
    request_tag: u64,
    stop: StopTracker,
    reasoning: Option<Box<dyn ReasoningParser>>,
    stream_reasoning: bool,
    buffered_reasoning: String,
    tool: Option<Box<dyn ToolParser>>,
    tools: Arc<[Tool]>,
    seen_tool_indices: BTreeSet<usize>,
    emitted_tool_calls: bool,
}

/// Configuration for constructing a [`ChatStreamParser`].
pub struct ChatStreamParserConfig<'a> {
    pub request_tag: u64,
    pub stop: StopTracker,
    pub reasoning_parser_name: Option<&'a str>,
    pub separate_reasoning: bool,
    pub stream_reasoning: bool,
    pub prompt_starts_reasoning: bool,
    pub tool_parser_name: Option<&'a str>,
    pub tools: Arc<[Tool]>,
    pub parse_tools: bool,
}

impl ChatStreamParser {
    /// Builds a streaming chat output processor for one request.
    pub fn new(factories: &ParserFactories, cfg: ChatStreamParserConfig<'_>) -> Self {
        let mut reasoning = if cfg.separate_reasoning {
            factories.create_reasoning(cfg.reasoning_parser_name)
        } else {
            None
        };
        if let Some(ref mut parser) = reasoning
            && cfg.prompt_starts_reasoning
        {
            parser.mark_reasoning_started();
            parser.mark_think_start_stripped();
        }

        let tool = if cfg.parse_tools && !cfg.tools.is_empty() {
            factories.create_tool(cfg.tool_parser_name)
        } else {
            None
        };

        Self {
            request_tag: cfg.request_tag,
            stop: cfg.stop,
            reasoning,
            stream_reasoning: cfg.stream_reasoning,
            buffered_reasoning: String::new(),
            tool,
            tools: cfg.tools,
            seen_tool_indices: BTreeSet::new(),
            emitted_tool_calls: false,
        }
    }

    /// Returns `true` if any tool calls have been parsed during this stream.
    pub fn has_tool_calls(&self) -> bool {
        self.emitted_tool_calls
    }

    /// Feeds one newly detokenized text chunk through stop, reasoning, and tool parsers.
    pub async fn feed(&mut self, chunk: &str) -> Result<ChatFeedOutcome, ServeError> {
        let stop_step = self.stop.push(chunk);
        let delta = if stop_step.emit.is_empty() {
            ParsedChatDelta::default()
        } else {
            self.process_safe_text(&stop_step.emit).await?
        };
        Ok(ChatFeedOutcome {
            delta,
            matched_stop: stop_step.matched,
        })
    }

    /// Flushes all buffered stop, reasoning, and tool parser state at end of generation.
    pub async fn finish(&mut self) -> Result<ParsedChatDelta, ServeError> {
        let mut out = ParsedChatDelta::default();

        let remaining_stop = self.stop.flush();
        if !remaining_stop.is_empty() {
            let step_delta = self.process_safe_text(&remaining_stop).await?;
            merge_delta(&mut out, step_delta);
        }

        let mut trailing_normal = String::new();
        if let Some(ref mut reasoning_parser) = self.reasoning {
            let flushed = reasoning_parser
                .flush()
                .map_err(|err| ServeError::Internal {
                    message: format!("reasoning parser flush failed: {err}"),
                })?;
            self.record_reasoning(&mut out, flushed.reasoning_text);
            trailing_normal.push_str(&flushed.normal_text);
        }
        if !self.buffered_reasoning.is_empty() {
            let buffered = std::mem::take(&mut self.buffered_reasoning);
            append_opt(&mut out.reasoning, buffered);
        }

        if !trailing_normal.is_empty() {
            let tool_delta = self.process_normal_text(&trailing_normal).await?;
            merge_delta(&mut out, tool_delta);
        }

        if let Some(ref mut tool_parser) = self.tool {
            let unstreamed_normal = tool_parser.take_unstreamed_normal_text();
            if !unstreamed_normal.is_empty() {
                append_opt(&mut out.content, unstreamed_normal);
            }
            if let Some(unstreamed_calls) = tool_parser.get_unstreamed_tool_args() {
                for item in unstreamed_calls {
                    out.tool_calls.push(self.convert_tool_item(item));
                }
            }
        }

        Ok(out)
    }

    async fn process_safe_text(&mut self, text: &str) -> Result<ParsedChatDelta, ServeError> {
        let mut out = ParsedChatDelta::default();
        let normal_text = if let Some(ref mut reasoning_parser) = self.reasoning {
            let parsed = reasoning_parser
                .parse_reasoning_streaming_incremental(text)
                .map_err(|err| ServeError::Internal {
                    message: format!("reasoning parser failed: {err}"),
                })?;
            self.record_reasoning(&mut out, parsed.reasoning_text);
            if !parsed.normal_text.is_empty() && !self.buffered_reasoning.is_empty() {
                let buffered = std::mem::take(&mut self.buffered_reasoning);
                append_opt(&mut out.reasoning, buffered);
            }
            parsed.normal_text
        } else {
            text.to_owned()
        };

        if !normal_text.is_empty() {
            let tool_delta = self.process_normal_text(&normal_text).await?;
            merge_delta(&mut out, tool_delta);
        }
        Ok(out)
    }

    async fn process_normal_text(
        &mut self,
        normal_text: &str,
    ) -> Result<ParsedChatDelta, ServeError> {
        let mut out = ParsedChatDelta::default();
        if let Some(ref mut tool_parser) = self.tool {
            let parsed = tool_parser
                .parse_incremental(normal_text, &self.tools)
                .await
                .map_err(|err| ServeError::Internal {
                    message: format!("tool parser failed: {err}"),
                })?;
            if !parsed.normal_text.is_empty() {
                append_opt(&mut out.content, parsed.normal_text);
            }
            for item in parsed.calls {
                out.tool_calls.push(self.convert_tool_item(item));
            }
        } else if !normal_text.is_empty() {
            append_opt(&mut out.content, normal_text.to_owned());
        }
        Ok(out)
    }

    fn record_reasoning(&mut self, out: &mut ParsedChatDelta, text: String) {
        if text.is_empty() {
            return;
        }
        if self.stream_reasoning {
            append_opt(&mut out.reasoning, text);
        } else {
            self.buffered_reasoning.push_str(&text);
        }
    }

    fn convert_tool_item(&mut self, item: ToolCallItem) -> ToolCallDelta {
        self.emitted_tool_calls = true;
        let first_seen = self.seen_tool_indices.insert(item.tool_index);
        let id = if first_seen {
            Some(format!("call_{}_{}", self.request_tag, item.tool_index))
        } else {
            None
        };
        let tool_type = if first_seen {
            Some("function".to_owned())
        } else {
            None
        };
        let arguments = if item.parameters.is_empty() && item.name.is_some() {
            Some(String::new())
        } else if item.parameters.is_empty() {
            None
        } else {
            Some(item.parameters)
        };
        let index = u32::try_from(item.tool_index).unwrap_or(u32::MAX);
        ToolCallDelta {
            index,
            id,
            tool_type,
            function: Some(FunctionCallDelta {
                name: item.name,
                arguments,
            }),
        }
    }
}

/// Parses a complete non-streaming chat generation into reasoning, content, and tool calls.
#[allow(clippy::too_many_arguments)]
pub async fn parse_chat_complete(
    request_tag: u64,
    text: &str,
    factories: &ParserFactories,
    reasoning_parser_name: Option<&str>,
    separate_reasoning: bool,
    prompt_starts_reasoning: bool,
    tool_parser_name: Option<&str>,
    tools: &[Tool],
    parse_tools: bool,
) -> Result<ParsedChatComplete, ServeError> {
    let (reasoning, normal_text) = if separate_reasoning {
        if let Some(mut reasoning_parser) = factories.create_reasoning(reasoning_parser_name) {
            if prompt_starts_reasoning {
                reasoning_parser.mark_reasoning_started();
                reasoning_parser.mark_think_start_stripped();
            }
            let parsed = reasoning_parser
                .detect_and_parse_reasoning(text)
                .map_err(|err| ServeError::Internal {
                    message: format!("reasoning parser failed: {err}"),
                })?;
            let reasoning_opt =
                (!parsed.reasoning_text.is_empty()).then_some(parsed.reasoning_text);
            (reasoning_opt, parsed.normal_text)
        } else {
            (None, text.to_owned())
        }
    } else {
        (None, text.to_owned())
    };

    if parse_tools
        && !tools.is_empty()
        && let Some(tool_parser) = factories.create_tool(tool_parser_name)
    {
        let (remaining_text, calls) = tool_parser
            .parse_complete_with_tools(&normal_text, tools)
            .await
            .map_err(|err| ServeError::Internal {
                message: format!("tool parser failed: {err}"),
            })?;
        let tool_calls: Vec<ToolCall> = calls
            .into_iter()
            .enumerate()
            .map(|(idx, call)| ToolCall {
                id: format!("call_{request_tag}_{idx}"),
                tool_type: "function".to_owned(),
                function: FunctionCallResponse {
                    name: call.function.name,
                    arguments: Some(call.function.arguments),
                },
            })
            .collect();
        let content = if !tool_calls.is_empty() && remaining_text.trim().is_empty() {
            None
        } else {
            Some(remaining_text)
        };
        return Ok(ParsedChatComplete {
            reasoning,
            content,
            tool_calls,
        });
    }

    Ok(ParsedChatComplete {
        reasoning,
        content: Some(normal_text),
        tool_calls: Vec::new(),
    })
}

fn append_opt(target: &mut Option<String>, addition: String) {
    if addition.is_empty() {
        return;
    }
    match target {
        Some(existing) => existing.push_str(&addition),
        None => *target = Some(addition),
    }
}

fn merge_delta(dst: &mut ParsedChatDelta, src: ParsedChatDelta) {
    if let Some(r) = src.reasoning {
        append_opt(&mut dst.reasoning, r);
    }
    if let Some(c) = src.content {
        append_opt(&mut dst.content, c);
    }
    dst.tool_calls.extend(src.tool_calls);
}
