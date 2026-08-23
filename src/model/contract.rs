use std::pin::Pin;

use async_trait::async_trait;
use futures_core::Stream;
use serde_json::Value;
use thiserror::Error;

use crate::msg::{Message, Role};

use super::ModelError;

/// Provider-neutral contract for a chat-capable model.
///
/// The request is owned so a returned stream cannot borrow the session history
/// or the transport connection that initiated it.
#[async_trait]
pub trait Model: Send + Sync {
    /// Produces one complete assistant response.
    async fn complete(&self, request: ModelRequest) -> Result<ModelResponse, ModelError>;

    /// Starts a provider-neutral event stream for one model request.
    async fn stream(&self, request: ModelRequest) -> Result<ModelStream, ModelError>;
}

/// A `'static'`, sendable model event stream suitable for an agent event loop.
pub type ModelStream = Pin<Box<dyn Stream<Item = Result<ModelEvent, ModelError>> + Send>>;

/// Complete, provider-neutral input to a model invocation.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelRequest {
    pub messages: Vec<Message>,
    pub tools: Vec<ModelToolDefinition>,
    pub options: GenerationOptions,
}

impl ModelRequest {
    /// Creates a request with no tools and default generation options.
    pub fn new(messages: Vec<Message>) -> Result<Self, ModelRequestError> {
        if messages.is_empty() {
            return Err(ModelRequestError::EmptyMessages);
        }
        Ok(Self {
            messages,
            tools: Vec::new(),
            options: GenerationOptions::default(),
        })
    }

    /// Adds the model-visible tools for this request.
    #[must_use]
    pub fn with_tools(mut self, tools: Vec<ModelToolDefinition>) -> Self {
        self.tools = tools;
        self
    }

    /// Replaces the default generation options.
    #[must_use]
    pub fn with_options(mut self, options: GenerationOptions) -> Self {
        self.options = options;
        self
    }
}

/// Provider-neutral generation options. Provider extensions belong to their
/// adapter configuration, not to this cross-provider request contract.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct GenerationOptions {
    pub temperature: Option<f32>,
    pub max_tokens: Option<u32>,
    pub top_p: Option<f32>,
    pub stop: Vec<String>,
}

impl GenerationOptions {
    /// Starts an options builder with no provider-neutral fields set.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets sampling temperature.
    #[must_use]
    pub fn temperature(mut self, temperature: f32) -> Self {
        self.temperature = Some(temperature);
        self
    }

    /// Caps completion tokens.
    #[must_use]
    pub fn max_tokens(mut self, max_tokens: u32) -> Self {
        self.max_tokens = Some(max_tokens);
        self
    }

    /// Sets nucleus sampling probability.
    #[must_use]
    pub fn top_p(mut self, top_p: f32) -> Self {
        self.top_p = Some(top_p);
        self
    }

    /// Replaces stop sequences.
    #[must_use]
    pub fn stop(mut self, stop: Vec<String>) -> Self {
        self.stop = stop;
        self
    }
}

/// A tool offered to the model independently of any provider's wire schema.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelToolDefinition {
    pub name: ToolName,
    pub description: String,
    pub input_schema: Value,
}

impl ModelToolDefinition {
    /// Creates a tool definition whose input schema must be a JSON object.
    pub fn new(
        name: impl Into<String>,
        description: impl Into<String>,
        input_schema: Value,
    ) -> Result<Self, ModelRequestError> {
        if !input_schema.is_object() {
            return Err(ModelRequestError::ToolSchemaMustBeObject);
        }
        Ok(Self {
            name: ToolName::new(name)?,
            description: description.into(),
            input_schema,
        })
    }
}

/// Type-safe identifier assigned by a model to one tool invocation.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ToolCallId(String);

impl ToolCallId {
    /// Validates and stores a non-empty tool call identifier.
    pub fn new(value: impl Into<String>) -> Result<Self, ModelRequestError> {
        let value = value.into();
        if value.trim().is_empty() {
            return Err(ModelRequestError::EmptyToolCallId);
        }
        Ok(Self(value))
    }

    /// Borrows the provider-assigned identifier.
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Consumes the ID as an owned string.
    pub fn into_inner(self) -> String {
        self.0
    }
}

/// Type-safe public name of a callable tool.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ToolName(String);

impl ToolName {
    /// Validates and stores a non-empty tool name.
    pub fn new(value: impl Into<String>) -> Result<Self, ModelRequestError> {
        let value = value.into();
        if value.trim().is_empty() {
            return Err(ModelRequestError::EmptyToolName);
        }
        Ok(Self(value))
    }

    /// Borrows the tool name.
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Consumes the name as an owned string.
    pub fn into_inner(self) -> String {
        self.0
    }
}

/// A complete tool invocation emitted by a model.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolCall {
    pub id: ToolCallId,
    pub name: ToolName,
    pub arguments: Value,
}

impl ToolCall {
    /// Creates a call with object-shaped arguments, as expected by tools.
    pub fn new(
        id: impl Into<String>,
        name: impl Into<String>,
        arguments: Value,
    ) -> Result<Self, ModelRequestError> {
        if !arguments.is_object() {
            return Err(ModelRequestError::ToolArgumentsMustBeObject);
        }
        Ok(Self {
            id: ToolCallId::new(id)?,
            name: ToolName::new(name)?,
            arguments,
        })
    }
}

/// A complete response from a non-streaming model call.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelResponse {
    pub message: Message,
    pub usage: Option<Usage>,
    pub model: String,
    pub finish_reason: FinishReason,
}

impl ModelResponse {
    /// Validates that a provider returned an assistant message.
    pub fn new(
        message: Message,
        usage: Option<Usage>,
        model: impl Into<String>,
        finish_reason: FinishReason,
    ) -> Result<Self, ModelResponseError> {
        if message.role != Role::Assistant {
            return Err(ModelResponseError::ResponseMustBeAssistant);
        }
        Ok(Self {
            message,
            usage,
            model: model.into(),
            finish_reason,
        })
    }
}

/// Events that an adapter can emit while building an assistant response.
#[derive(Debug, Clone, PartialEq)]
pub enum ModelEvent {
    TextDelta(String),
    ThinkingDelta(String),
    ToolCallDelta {
        index: usize,
        id: Option<ToolCallId>,
        name: Option<ToolName>,
        arguments_delta: String,
    },
    ToolCallComplete(ToolCall),
    Usage(Usage),
    Finished(FinishReason),
}

/// Provider-neutral terminal reason for a successful model stream or response.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FinishReason {
    Stop,
    ToolCalls,
    Length,
    ContentFilter,
    Other(String),
}

/// Token accounting surfaced by providers when available.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Usage {
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub total_tokens: u64,
}

/// Invalid cross-provider request data.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum ModelRequestError {
    #[error("a model request requires at least one message")]
    EmptyMessages,
    #[error("tool name cannot be empty")]
    EmptyToolName,
    #[error("tool call ID cannot be empty")]
    EmptyToolCallId,
    #[error("tool input schema must be a JSON object")]
    ToolSchemaMustBeObject,
    #[error("tool arguments must be a JSON object")]
    ToolArgumentsMustBeObject,
}

/// Invalid data returned by a provider after decoding succeeds.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum ModelResponseError {
    #[error("a model response must contain an assistant message")]
    ResponseMustBeAssistant,
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use crate::msg::{ContentBlock, Message, Role};

    use super::{
        FinishReason, ModelEvent, ModelRequest, ModelRequestError, ModelResponse,
        ModelResponseError, ModelToolDefinition, ToolCall, ToolName,
    };

    #[test]
    fn rejects_empty_request_and_non_object_tool_schema() {
        assert_eq!(
            ModelRequest::new(Vec::new()),
            Err(ModelRequestError::EmptyMessages)
        );
        assert_eq!(
            ModelToolDefinition::new("read_file", "reads a file", json!("not a schema")),
            Err(ModelRequestError::ToolSchemaMustBeObject)
        );
    }

    #[test]
    fn distinguishes_incomplete_and_complete_tool_call_events() {
        let delta = ModelEvent::ToolCallDelta {
            index: 0,
            id: None,
            name: Some(ToolName::new("read_file").expect("tool name is valid")),
            arguments_delta: r#"{\"path\":\"Cargo"#.into(),
        };
        let completed = ModelEvent::ToolCallComplete(
            ToolCall::new("call_1", "read_file", json!({ "path": "Cargo.toml" }))
                .expect("complete tool call is valid"),
        );

        assert!(matches!(delta, ModelEvent::ToolCallDelta { .. }));
        assert!(matches!(completed, ModelEvent::ToolCallComplete(_)));
    }

    #[test]
    fn rejects_a_non_assistant_response() {
        let message = Message::new(
            Role::User,
            vec![ContentBlock::text("hello").expect("text is non-empty")],
        )
        .expect("message content is non-empty");

        assert_eq!(
            ModelResponse::new(message, None, "local", FinishReason::Stop),
            Err(ModelResponseError::ResponseMustBeAssistant)
        );
    }
}
