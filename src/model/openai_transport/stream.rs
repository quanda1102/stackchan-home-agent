//! Chat Completions SSE parsing and stream event types.

use async_stream::stream;
use futures::StreamExt;
use std::collections::HashMap;

use super::super::OpenAiTransportError;
use super::ToolCall;
use super::Usage;
use super::usage::estimator::estimate_usage;

// ============================================================================
// Stream parsing state
// ============================================================================

/// Accumulated state for one streaming response.
struct StreamState {
    /// In-progress tool calls keyed by provider index.
    tool_builders: HashMap<usize, ToolCallBuilder>,
    /// Generated characters used for fallback token estimation.
    completion_chars: usize,
    /// Provider-reported usage, when present.
    api_usage: Option<Usage>,
}

#[derive(Default)]
struct ToolCallBuilder {
    id: Option<String>,
    name: Option<String>,
    arguments: String,
}

impl ToolCallBuilder {
    fn build(&self) -> Option<ToolCall> {
        Some(ToolCall {
            id: self.id.clone()?,
            name: self.name.clone()?,
            arguments: self.arguments.clone(),
        })
    }
}

impl StreamState {
    fn new() -> Self {
        Self {
            tool_builders: HashMap::new(),
            completion_chars: 0,
            api_usage: None,
        }
    }

    /// Converts one decoded JSON chunk into stream events.
    fn process_json(&mut self, chunk: serde_json::Value) -> Vec<StreamEvent> {
        let mut events = Vec::new();

        // Decode choice deltas first.
        if let Some(choices) = chunk.get("choices").and_then(|c| c.as_array()) {
            for choice in choices {
                events.extend(self.process_choice(choice));
            }
        }

        // Usage commonly arrives in the final chunk.
        if let Some(u) = chunk.get("usage") {
            self.api_usage = parse_usage_from_json(u);
        }

        events
    }

    /// Converts one choice delta into events.
    fn process_choice(&mut self, choice: &serde_json::Value) -> Vec<StreamEvent> {
        let mut events = Vec::new();
        let delta = &choice["delta"];

        // Assistant text.
        if let Some(content) = delta.get("content").and_then(|c| c.as_str())
            && !content.is_empty()
        {
            self.completion_chars += content.len();
            events.push(StreamEvent::Content(content.to_string()));
        }

        // Reasoning text exposed by compatible reasoning models.
        if let Some(r) = delta
            .get("reasoning")
            .and_then(|c| c.as_str())
            .or_else(|| delta.get("reasoning_content").and_then(|c| c.as_str()))
            && !r.is_empty()
        {
            self.completion_chars += r.len();
            events.push(StreamEvent::Reasoning(r.to_string()));
        }

        // Tool-call fragments.
        if let Some(tool_calls) = delta.get("tool_calls").and_then(|c| c.as_array()) {
            for tc in tool_calls {
                events.push(self.process_tool_call(tc));
            }
        }

        if let Some(reason) = choice
            .get("finish_reason")
            .and_then(|value| value.as_str())
            .filter(|reason| *reason != "null")
        {
            events.push(StreamEvent::Finished(reason.to_owned()));
        }

        events
    }

    /// Accumulate a tool-call fragment. An id and name can arrive before the
    /// arguments are complete, so completion is emitted only in `finalize`.
    fn process_tool_call(&mut self, tc: &serde_json::Value) -> StreamEvent {
        let idx = tc.get("index").and_then(|i| i.as_u64()).unwrap_or(0) as usize;
        let id = tc
            .get("id")
            .and_then(|value| value.as_str())
            .map(str::to_owned);
        let function = tc.get("function");
        let name = function
            .and_then(|value| value.get("name"))
            .and_then(|value| value.as_str())
            .map(str::to_owned);
        let arguments = function
            .and_then(|value| value.get("arguments"))
            .and_then(|value| value.as_str())
            .map(str::to_owned);
        let builder = self.tool_builders.entry(idx).or_default();

        // Merge this fragment into the indexed call.
        if let Some(id) = &id {
            builder.id = Some(id.clone());
        }
        if let Some(name) = &name {
            builder.name = Some(name.clone());
        }
        if let Some(arguments) = &arguments {
            builder.arguments.push_str(arguments);
        }

        StreamEvent::ToolCallDelta {
            index: idx,
            id,
            name,
            arguments,
        }
    }

    /// Finalizes pending tool calls and usage at stream termination.
    fn finalize(&mut self, messages_text: &Option<String>) -> Vec<StreamEvent> {
        let mut events = Vec::new();

        // Complete any tool calls still buffered at stream end.
        for (_, builder) in self.tool_builders.drain() {
            if let Some(tc) = builder.build() {
                events.push(StreamEvent::ToolCallComplete(tc));
            }
        }

        // Prefer provider usage and otherwise estimate it locally.
        let usage = self
            .api_usage
            .take()
            .unwrap_or_else(|| estimate_usage(messages_text, self.completion_chars));
        events.push(StreamEvent::Usage(usage));

        events
    }
}

// ============================================================================
// SSE framing helpers
// ============================================================================

/// Extracts one SSE frame and the number of consumed bytes.
fn try_extract_line(buffer: &str) -> Option<(String, usize)> {
    // Prefer the standard double-newline separator.
    if let Some(pos) = buffer.find("\n\n") {
        let line = buffer[..pos].to_string();
        return Some((line, pos + 2));
    }
    // Accept a single newline from less strict compatible servers.
    if let Some(pos) = buffer.find('\n') {
        let line = buffer[..pos].to_string();
        if line.starts_with("data: ") {
            return Some((line, pos + 1));
        }
    }
    None
}

/// Parses provider token usage.
fn parse_usage_from_json(u: &serde_json::Value) -> Option<Usage> {
    let prompt = u.get("prompt_tokens")?.as_u64()?;
    let completion = u.get("completion_tokens")?.as_u64()?;
    let total = u.get("total_tokens")?.as_u64()?;
    Some(Usage {
        prompt_tokens: prompt,
        completion_tokens: completion,
        total_tokens: total,
    })
}
// ============================================================================
// StreamEvent — Chat Completions
// ============================================================================

/// Low-level Chat Completions stream event.
#[derive(Debug, Clone)]
pub enum StreamEvent {
    /// Assistant text delta.
    Content(String),

    /// Reasoning delta from a reasoning-capable model.
    Reasoning(String),

    /// Tool-call fragment accumulated until stream completion.
    ToolCallDelta {
        index: usize,
        id: Option<String>,
        name: Option<String>,
        arguments: Option<String>,
    },

    /// Complete tool call.
    ToolCallComplete(ToolCall),

    /// Provider finish reason for the current choice.
    Finished(String),

    /// Token usage emitted at stream end.
    Usage(Usage),

    /// Successful end of stream.
    Done,

    /// Transport or decoding error.
    Error(OpenAiTransportError),
}

/// Chat Completions stream backed by an HTTP SSE response.
pub struct MessageStream {
    inner: futures::stream::BoxStream<'static, StreamEvent>,
}

impl MessageStream {
    /// Creates a stream from an HTTP response.
    pub fn new(response: reqwest::Response) -> Self {
        Self::with_context(response, None)
    }

    /// Creates a stream with prompt text for fallback usage estimation.
    pub fn with_context(response: reqwest::Response, messages_text: Option<String>) -> Self {
        let stream = stream! {
            let mut byte_stream = response.bytes_stream();
            let mut buffer = String::new();
            let mut state = StreamState::new();

            // The outer loop owns I/O; StreamState owns protocol accumulation.
            while let Some(chunk) = byte_stream.next().await {
                // Surface transport failures as typed stream events.
                let bytes = match chunk {
                    Ok(b) => b,
                    Err(e) => {
                        yield StreamEvent::Error(OpenAiTransportError::Http(e.to_string()));
                        continue;
                    }
                };

                // Append bytes to the SSE buffer.
                buffer.push_str(&String::from_utf8_lossy(&bytes));

                // Drain all complete frames.
                while let Some((line, consumed)) = try_extract_line(&buffer) {
                    buffer = buffer[consumed..].to_string();

                    if line.is_empty() { continue; }

                    // Strip the SSE data prefix.
                    let data = match line.strip_prefix("data: ").or_else(|| line.strip_prefix("data:")) {
                        Some(d) => d,
                        None => continue,
                    };

                    // OpenAI-compatible end marker.
                    if data == "[DONE]" {
                        for event in state.finalize(&messages_text) {
                            yield event;
                        }
                        yield StreamEvent::Done;
                        return;
                    }

                    // Decode one JSON event payload.
                    let chunk: serde_json::Value = match serde_json::from_str(data) {
                        Ok(c) => c,
                        Err(e) => {
                            yield StreamEvent::Error(OpenAiTransportError::Json(e.to_string()));
                            continue;
                        }
                    };

                    // Delegate semantic accumulation to the state machine.
                    for event in state.process_json(chunk) {
                        yield event;
                    }
                }
            }

            // Gracefully finalize servers that close without a [DONE] marker.
            for event in state.finalize(&messages_text) {
                yield event;
            }
            yield StreamEvent::Done;
        };

        Self {
            inner: stream.boxed(),
        }
    }

    /// Creates a message stream from an existing boxed stream.
    pub fn from_stream(stream: futures::stream::BoxStream<'static, StreamEvent>) -> Self {
        Self { inner: stream }
    }

    /// Returns the next event.
    pub async fn next(&mut self) -> Option<StreamEvent> {
        self.inner.next().await
    }

    /// Collects all assistant text deltas.
    pub async fn collect_content(self) -> Result<String, OpenAiTransportError> {
        let mut content = String::new();
        let mut s = self.inner;
        while let Some(event) = s.next().await {
            match event {
                StreamEvent::Content(delta) => content.push_str(&delta),
                StreamEvent::Error(e) => return Err(e),
                StreamEvent::Done => break,
                _ => {}
            }
        }
        Ok(content)
    }

    /// Returns the underlying boxed stream.
    pub fn into_stream(self) -> futures::stream::BoxStream<'static, StreamEvent> {
        self.inner
    }
}

#[cfg(test)]
mod tests {
    use super::{StreamEvent, StreamState};
    use serde_json::json;

    #[test]
    fn finalizes_tool_call_only_after_all_argument_deltas_arrive() {
        let mut state = StreamState::new();

        let first = state.process_json(json!({
            "choices": [{"delta": {"tool_calls": [{
                "index": 0,
                "id": "call_1",
                "function": {"name": "read_file", "arguments": "{\"path\":\""}
            }]}}]
        }));
        let second = state.process_json(json!({
            "choices": [{"delta": {"tool_calls": [{
                "index": 0,
                "function": {"arguments": "Cargo.toml\"}"}
            }]}}]
        }));

        assert!(
            !first
                .iter()
                .any(|event| matches!(event, StreamEvent::ToolCallComplete(_)))
        );
        assert!(
            !second
                .iter()
                .any(|event| matches!(event, StreamEvent::ToolCallComplete(_)))
        );

        let events = state.finalize(&None);
        let call = events
            .into_iter()
            .find_map(|event| match event {
                StreamEvent::ToolCallComplete(call) => Some(call),
                _ => None,
            })
            .expect("a completed tool call");

        assert_eq!(call.id, "call_1");
        assert_eq!(call.name, "read_file");
        assert_eq!(call.arguments, r#"{"path":"Cargo.toml"}"#);
    }
}
