use std::time::Instant;

use async_trait::async_trait;
use futures_util::StreamExt;
use serde_json::{Value, json};

use crate::msg::{ContentBlock, Message, Role};
use crate::observability::SERVICE_NAME;

use super::openai_transport::{ChatCompletionRequest, OpenAiTransportClient, StreamEvent};
use super::{
    CoreToolCall, CoreUsage as Usage, FinishReason, FormatterError, Model, ModelError, ModelEvent,
    ModelRequest, ModelResponse, ModelResponseError, ModelStream, OpenAiCompatFormatter,
};

/// Endpoint-specific options outside the portable model request contract.
#[derive(Debug, Clone, Default)]
pub struct OpenAiCompatOptions {
    pub presence_penalty: Option<f32>,
    pub frequency_penalty: Option<f32>,
    pub enable_thinking: Option<bool>,
}

/// Core-model adapter that delegates OpenAI-compatible HTTP/SSE work to the
/// maintained OpenAI-compatible transport layer.
pub struct OpenAiCompatModel {
    client: OpenAiTransportClient,
    model_name: String,
    options: OpenAiCompatOptions,
    formatter: OpenAiCompatFormatter,
}

impl OpenAiCompatModel {
    pub fn new(base_url: impl Into<String>, model_name: impl Into<String>) -> Self {
        Self::with_config(base_url, model_name, None)
    }

    pub fn with_config(
        base_url: impl Into<String>,
        model_name: impl Into<String>,
        api_key: Option<String>,
    ) -> Self {
        let mut builder = OpenAiTransportClient::builder().base_url(base_url.into());
        if let Some(key) = api_key {
            builder = builder.api_key(key);
        }
        Self {
            client: builder.build(),
            model_name: model_name.into(),
            options: OpenAiCompatOptions::default(),
            formatter: OpenAiCompatFormatter,
        }
    }

    #[must_use]
    pub fn with_options(mut self, options: OpenAiCompatOptions) -> Self {
        self.options = options;
        self
    }
}

#[async_trait]
impl Model for OpenAiCompatModel {
    async fn complete(&self, request: ModelRequest) -> Result<ModelResponse, ModelError> {
        let started = Instant::now();
        let message_count = request.messages.len();
        let tool_count = request.tools.len();
        tracing::debug!(
            service = SERVICE_NAME,
            component = "model.openai",
            event = "model.request_started",
            outcome = "started",
            operation = "complete",
            model = %self.model_name,
            message_count,
            tool_count,
            "model request started"
        );
        let request = self.formatter.format(&request).map_err(formatter_error)?;
        let response = apply_options(
            self.client
                .chat
                .completions()
                .create()
                .model(&self.model_name)
                .messages(json!(request.messages)),
            &request.options,
            &self.options,
            false,
            request.tools,
        )
        .send()
        .await
        .map_err(transport_error)?;
        let message = assistant_message(
            response.content,
            response.reasoning_content,
            response.tool_calls,
        )?;
        let result = ModelResponse::new(
            message,
            response.usage.map(map_usage),
            response.model,
            finish_reason(response.finish_reason.as_deref()),
        )
        .map_err(response_error);
        tracing::debug!(
            service = SERVICE_NAME,
            component = "model.openai",
            event = "model.request_completed",
            outcome = if result.is_ok() { "ok" } else { "error" },
            operation = "complete",
            model = %self.model_name,
            duration_ms = started.elapsed().as_millis() as u64,
            "model request completed"
        );
        result
    }

    async fn stream(&self, request: ModelRequest) -> Result<ModelStream, ModelError> {
        let started = Instant::now();
        let message_count = request.messages.len();
        let tool_count = request.tools.len();
        tracing::debug!(
            service = SERVICE_NAME,
            component = "model.openai",
            event = "model.stream_open_started",
            outcome = "started",
            model = %self.model_name,
            message_count,
            tool_count,
            "model stream open started"
        );
        let request = self.formatter.format(&request).map_err(formatter_error)?;
        let stream = apply_options(
            self.client
                .chat
                .completions()
                .create()
                .model(&self.model_name)
                .messages(json!(request.messages)),
            &request.options,
            &self.options,
            true,
            request.tools,
        )
        .send_stream()
        .await
        .map_err(transport_error)?;
        tracing::debug!(
            service = SERVICE_NAME,
            component = "model.openai",
            event = "model.stream_open_completed",
            outcome = "ok",
            model = %self.model_name,
            duration_ms = started.elapsed().as_millis() as u64,
            "model stream opened"
        );
        Ok(stream
            .into_stream()
            .filter_map(|event| async move { map_stream_event(event) })
            .boxed())
    }
}

fn apply_options(
    mut request: ChatCompletionRequest,
    options: &super::GenerationOptions,
    endpoint: &OpenAiCompatOptions,
    stream: bool,
    tools: Vec<Value>,
) -> ChatCompletionRequest {
    if !tools.is_empty() {
        request = request.tools(json!(tools));
    }
    if let Some(value) = options.temperature {
        request = request.temperature(value);
    }
    if let Some(value) = options.max_tokens {
        request = request.max_tokens(value);
    }
    if let Some(value) = options.top_p {
        request = request.top_p(value);
    }
    if !options.stop.is_empty() {
        request = request.stop(json!(options.stop));
    }
    let mut extra = serde_json::Map::new();
    if stream {
        extra.insert("stream_options".into(), json!({ "include_usage": true }));
    }
    if let Some(value) = endpoint.presence_penalty {
        extra.insert("presence_penalty".into(), json!(value));
    }
    if let Some(value) = endpoint.frequency_penalty {
        extra.insert("frequency_penalty".into(), json!(value));
    }
    if let Some(value) = endpoint.enable_thinking {
        extra.insert(
            "chat_template_kwargs".into(),
            json!({ "enable_thinking": value }),
        );
    }
    if !extra.is_empty() {
        request = request.extra(Value::Object(extra));
    }
    request
}

fn assistant_message(
    content: Option<String>,
    reasoning: Option<String>,
    calls: Vec<super::openai_transport::ToolCall>,
) -> Result<Message, ModelError> {
    let mut blocks = Vec::new();
    if let Some(text) = content.filter(|text| !text.is_empty()) {
        blocks.push(ContentBlock::Text { text });
    }
    if let Some(thinking) = reasoning.filter(|text| !text.is_empty()) {
        blocks.push(ContentBlock::Thinking { thinking });
    }
    for call in calls {
        let arguments = serde_json::from_str(&call.arguments)
            .map_err(|error| protocol(&format!("invalid tool arguments: {error}")))?;
        blocks.push(ContentBlock::tool_call(call.id, call.name, arguments).map_err(message_error)?);
    }
    Message::new(Role::Assistant, blocks).map_err(message_error)
}

fn map_stream_event(event: StreamEvent) -> Option<Result<ModelEvent, ModelError>> {
    match event {
        StreamEvent::Content(value) => Some(Ok(ModelEvent::TextDelta(value))),
        StreamEvent::Reasoning(value) => Some(Ok(ModelEvent::ThinkingDelta(value))),
        StreamEvent::ToolCallComplete(call) => Some(
            serde_json::from_str(&call.arguments)
                .map_err(|error| protocol(&error.to_string()))
                .and_then(|arguments| {
                    CoreToolCall::new(call.id, call.name, arguments)
                        .map_err(|error| protocol(&error.to_string()))
                })
                .map(ModelEvent::ToolCallComplete),
        ),
        StreamEvent::ToolCallDelta {
            index,
            id,
            name,
            arguments,
        } => Some(
            id.map(super::ToolCallId::new)
                .transpose()
                .and_then(|id| {
                    name.map(super::ToolName::new)
                        .transpose()
                        .map(|name| (id, name))
                })
                .map_err(|error| protocol(&error.to_string()))
                .map(|(id, name)| ModelEvent::ToolCallDelta {
                    index,
                    id,
                    name,
                    arguments_delta: arguments.unwrap_or_default(),
                }),
        ),
        StreamEvent::Finished(reason) => {
            Some(Ok(ModelEvent::Finished(finish_reason(Some(&reason)))))
        }
        StreamEvent::Usage(value) => Some(Ok(ModelEvent::Usage(map_usage(value)))),
        StreamEvent::Done => None,
        StreamEvent::Error(error) => Some(Err(ModelError::Transport {
            message: error.to_string(),
        })),
    }
}

fn map_usage(value: super::openai_transport::Usage) -> Usage {
    Usage {
        prompt_tokens: value.prompt_tokens,
        completion_tokens: value.completion_tokens,
        total_tokens: value.total_tokens,
    }
}
fn finish_reason(value: Option<&str>) -> FinishReason {
    match value {
        None | Some("stop") => FinishReason::Stop,
        Some("tool_calls") => FinishReason::ToolCalls,
        Some("length") => FinishReason::Length,
        Some("content_filter") => FinishReason::ContentFilter,
        Some(other) => FinishReason::Other(other.into()),
    }
}
fn protocol(message: &str) -> ModelError {
    ModelError::Protocol {
        message: message.into(),
    }
}
fn transport_error(error: impl ToString) -> ModelError {
    ModelError::Transport {
        message: error.to_string(),
    }
}
fn formatter_error(error: FormatterError) -> ModelError {
    protocol(&error.to_string())
}
fn response_error(error: ModelResponseError) -> ModelError {
    protocol(&error.to_string())
}
fn message_error(error: crate::msg::MessageError) -> ModelError {
    protocol(&error.to_string())
}
