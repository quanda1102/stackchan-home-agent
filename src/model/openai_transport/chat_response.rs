//! Decoded Chat Completions response types.

use serde::Deserialize;

use super::super::OpenAiTransportError;
use super::ToolCall;
use super::Usage;

// ============================================================================
// Chat Completion Response
// ============================================================================

/// Decoded `/v1/chat/completions` response with the raw JSON retained for
/// compatible-server extensions.
#[derive(Debug, Clone)]
pub struct ChatCompletionResponse {
    /// Original response JSON.
    pub raw: serde_json::Value,

    /// Provider response ID.
    pub id: String,

    /// Object type, usually `chat.completion`.
    pub object: String,

    /// Model name returned by the provider.
    pub model: String,

    /// Provider creation timestamp.
    pub created: u64,

    /// Assistant text.
    pub content: Option<String>,

    /// Optional reasoning text.
    pub reasoning_content: Option<String>,

    /// Complete tool calls.
    pub tool_calls: Vec<ToolCall>,

    /// Finish reason such as `stop`, `length`, or `tool_calls`.
    pub finish_reason: Option<String>,

    /// Provider token usage.
    pub usage: Option<Usage>,
}

impl ChatCompletionResponse {
    /// Decodes a response from its raw JSON representation.
    pub fn from_raw(raw: serde_json::Value) -> Result<Self, OpenAiTransportError> {
        let id = raw["id"].as_str().unwrap_or_default().to_string();
        let object = raw["object"]
            .as_str()
            .unwrap_or("chat.completion")
            .to_string();
        let model = raw["model"].as_str().unwrap_or_default().to_string();
        let created = raw["created"].as_u64().unwrap_or(0);

        let message = &raw["choices"][0]["message"];
        let content = message["content"].as_str().map(String::from);
        let reasoning_content = message["reasoning_content"].as_str().map(String::from);

        let tool_calls: Vec<ToolCall> = if let Some(calls) = message["tool_calls"].as_array() {
            calls
                .iter()
                .filter_map(|call| {
                    let id = call["id"].as_str()?.to_string();
                    let name = call["function"]["name"].as_str()?.to_string();
                    let arguments = call["function"]["arguments"].as_str()?.to_string();
                    Some(ToolCall {
                        id,
                        name,
                        arguments,
                    })
                })
                .collect()
        } else {
            Vec::new()
        };

        let finish_reason = raw["choices"][0]["finish_reason"]
            .as_str()
            .map(String::from);

        let usage = raw.get("usage").and_then(|u| {
            Some(Usage {
                prompt_tokens: u["prompt_tokens"].as_u64()?,
                completion_tokens: u["completion_tokens"].as_u64()?,
                total_tokens: u["total_tokens"].as_u64()?,
            })
        });

        Ok(ChatCompletionResponse {
            raw,
            id,
            object,
            model,
            created,
            content,
            reasoning_content,
            tool_calls,
            finish_reason,
            usage,
        })
    }

    /// Returns whether the response contains tool calls.
    pub fn has_tool_calls(&self) -> bool {
        !self.tool_calls.is_empty()
    }

    /// Returns the first tool call, if any.
    pub fn first_tool_call(&self) -> Option<&ToolCall> {
        self.tool_calls.first()
    }

    /// Returns an assistant wire message suitable for conversation history.
    pub fn assistant_message(&self) -> serde_json::Value {
        if self.has_tool_calls() {
            serde_json::json!({
                "role": "assistant",
                "content": self.content,
                "tool_calls": self.raw["choices"][0]["message"]["tool_calls"]
            })
        } else {
            serde_json::json!({
                "role": "assistant",
                "content": self.content
            })
        }
    }
}

impl<'de> Deserialize<'de> for ChatCompletionResponse {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let raw = serde_json::Value::deserialize(deserializer)?;
        Self::from_raw(raw).map_err(serde::de::Error::custom)
    }
}
