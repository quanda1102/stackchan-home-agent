use serde_json::{Map, Value, json};
use thiserror::Error;

use crate::msg::{ContentBlock, ImageSource, Message, Role};

use super::{GenerationOptions, ModelRequest, ModelToolDefinition};

/// Pure mapping from the core model contract to the OpenAI-compatible chat
/// wire shape. HTTP transport belongs to the model adapter, not this formatter.
#[derive(Debug, Default)]
pub struct OpenAiCompatFormatter;

impl OpenAiCompatFormatter {
    /// Maps a provider-neutral request into owned OpenAI-compatible JSON values.
    pub fn format(&self, request: &ModelRequest) -> Result<OpenAiChatRequest, FormatterError> {
        let mut messages = Vec::with_capacity(request.messages.len());
        for message in &request.messages {
            messages.extend(format_message(message)?);
        }

        let tools = request.tools.iter().map(format_tool).collect::<Vec<_>>();

        Ok(OpenAiChatRequest {
            messages,
            tools,
            options: request.options.clone(),
        })
    }
}

/// Ready-to-send OpenAI-compatible request data, excluding provider endpoint
/// and authentication configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct OpenAiChatRequest {
    pub messages: Vec<Value>,
    pub tools: Vec<Value>,
    pub options: GenerationOptions,
}

fn format_message(message: &Message) -> Result<Vec<Value>, FormatterError> {
    match message.role {
        Role::System | Role::User => Ok(vec![format_user_or_system(message)?]),
        Role::Assistant => Ok(vec![format_assistant(message)?]),
        Role::Tool => Ok(vec![format_tool_result(message)?]),
    }
}

fn format_user_or_system(message: &Message) -> Result<Value, FormatterError> {
    let mut parts = Vec::with_capacity(message.content.len());
    let mut has_image = false;

    for block in &message.content {
        match block {
            ContentBlock::Text { text } => parts.push(json!({ "type": "text", "text": text })),
            ContentBlock::Image { source } => {
                has_image = true;
                parts.push(format_image_part(source));
            }
            ContentBlock::Thinking { .. } => return Err(FormatterError::ThinkingOutsideAssistant),
            ContentBlock::ToolCall { .. } => return Err(FormatterError::ToolCallOutsideAssistant),
            ContentBlock::ToolResult { .. } => return Err(FormatterError::ToolResultOutsideTool),
        }
    }

    let content = if has_image {
        Value::Array(parts)
    } else {
        let text = parts
            .iter()
            .filter_map(|part| part.get("text").and_then(Value::as_str))
            .collect::<String>();
        Value::String(text)
    };
    let role = match message.role {
        Role::System => "system",
        Role::User => "user",
        _ => return Err(FormatterError::UnexpectedRole),
    };

    Ok(message_object(role, content, message.name.as_deref()))
}

fn format_assistant(message: &Message) -> Result<Value, FormatterError> {
    let mut text = String::new();
    let mut reasoning = String::new();
    let mut tool_calls = Vec::new();

    for block in &message.content {
        match block {
            ContentBlock::Text { text: value } => text.push_str(value),
            ContentBlock::Thinking { thinking } => reasoning.push_str(thinking),
            ContentBlock::ToolCall {
                id,
                name,
                arguments,
            } => {
                let arguments = serde_json::to_string(arguments)?;
                tool_calls.push(json!({
                    "id": id,
                    "type": "function",
                    "function": { "name": name, "arguments": arguments },
                }));
            }
            ContentBlock::ToolResult { .. } => return Err(FormatterError::ToolResultOutsideTool),
            ContentBlock::Image { .. } => return Err(FormatterError::ImageOutsideUserOrSystem),
        }
    }

    let content = if text.is_empty() {
        Value::Null
    } else {
        Value::String(text)
    };
    let mut object = message_object("assistant", content, message.name.as_deref());
    let object = object
        .as_object_mut()
        .ok_or(FormatterError::UnexpectedMessageShape)?;
    if !reasoning.is_empty() {
        object.insert("reasoning_content".into(), Value::String(reasoning));
    }
    if !tool_calls.is_empty() {
        object.insert("tool_calls".into(), Value::Array(tool_calls));
    }
    Ok(object.clone().into())
}

fn format_tool_result(message: &Message) -> Result<Value, FormatterError> {
    if message.content.len() != 1 {
        return Err(FormatterError::ToolMessageMustContainOneResult);
    }
    let ContentBlock::ToolResult {
        tool_call_id,
        content,
        ..
    } = &message.content[0]
    else {
        return Err(FormatterError::ToolMessageMustContainOneResult);
    };

    let mut object = Map::new();
    object.insert("role".into(), Value::String("tool".into()));
    object.insert("tool_call_id".into(), Value::String(tool_call_id.clone()));
    object.insert(
        "content".into(),
        Value::String(serde_json::to_string(content)?),
    );
    if let Some(name) = &message.name {
        object.insert("name".into(), Value::String(name.clone()));
    }
    Ok(Value::Object(object))
}

fn format_image_part(source: &ImageSource) -> Value {
    let url = match source {
        ImageSource::Url { url, .. } => url.clone(),
        ImageSource::Base64 { data, media_type } => format!("data:{media_type};base64,{data}"),
    };
    json!({ "type": "image_url", "image_url": { "url": url } })
}

fn message_object(role: &str, content: Value, name: Option<&str>) -> Value {
    let mut object = Map::new();
    object.insert("role".into(), Value::String(role.into()));
    object.insert("content".into(), content);
    if let Some(name) = name {
        object.insert("name".into(), Value::String(name.into()));
    }
    Value::Object(object)
}

fn format_tool(tool: &ModelToolDefinition) -> Value {
    json!({
        "type": "function",
        "function": {
            "name": tool.name.as_str(),
            "description": tool.description,
            "parameters": tool.input_schema,
        },
    })
}

/// Core content that cannot be represented by the OpenAI-compatible chat API.
#[derive(Debug, Error)]
pub enum FormatterError {
    #[error("thinking content is only valid in an assistant message")]
    ThinkingOutsideAssistant,
    #[error("tool calls are only valid in an assistant message")]
    ToolCallOutsideAssistant,
    #[error("tool results are only valid in a tool message")]
    ToolResultOutsideTool,
    #[error("image content is only valid in system or user messages")]
    ImageOutsideUserOrSystem,
    #[error("a tool message must contain exactly one tool result")]
    ToolMessageMustContainOneResult,
    #[error("formatter received an unexpected message role")]
    UnexpectedRole,
    #[error("formatter built an invalid JSON message object")]
    UnexpectedMessageShape,
    #[error("failed to serialize JSON content: {0}")]
    Json(#[from] serde_json::Error),
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use crate::msg::{ContentBlock, ImageSource, Message, Role};

    use super::{FormatterError, OpenAiCompatFormatter};
    use crate::model::{ModelRequest, ModelToolDefinition};

    #[test]
    fn preserves_assistant_tool_call_before_its_tool_result() {
        let assistant = Message::new(
            Role::Assistant,
            vec![
                ContentBlock::thinking("I need to read it").expect("thinking is non-empty"),
                ContentBlock::tool_call("call_1", "read_file", json!({ "path": "Cargo.toml" }))
                    .expect("tool call is valid"),
            ],
        )
        .expect("assistant message is non-empty");
        let result = Message::tool_result("call_1", json!({ "success": true }), false)
            .expect("tool result is valid");
        let request = ModelRequest::new(vec![assistant, result]).expect("request is non-empty");

        let formatted = OpenAiCompatFormatter
            .format(&request)
            .expect("request formats");

        assert_eq!(formatted.messages[0]["role"], "assistant");
        assert_eq!(formatted.messages[0]["tool_calls"][0]["id"], "call_1");
        assert_eq!(formatted.messages[1]["role"], "tool");
        assert_eq!(formatted.messages[1]["tool_call_id"], "call_1");
        assert_eq!(formatted.messages[1]["content"], r#"{"success":true}"#);
    }

    #[test]
    fn formats_base64_image_as_an_openai_content_part() {
        let message = Message::new(
            Role::User,
            vec![ContentBlock::Image {
                source: ImageSource::base64("aGVsbG8=", "image/png")
                    .expect("base64 image is valid"),
            }],
        )
        .expect("user message is non-empty");
        let request = ModelRequest::new(vec![message]).expect("request is non-empty");

        let formatted = OpenAiCompatFormatter
            .format(&request)
            .expect("request formats");

        assert_eq!(formatted.messages[0]["content"][0]["type"], "image_url");
        assert_eq!(
            formatted.messages[0]["content"][0]["image_url"]["url"],
            "data:image/png;base64,aGVsbG8="
        );
    }

    #[test]
    fn rejects_thinking_in_a_user_message() {
        let message = Message::new(
            Role::User,
            vec![ContentBlock::thinking("private").expect("thinking is non-empty")],
        )
        .expect("user message is non-empty");
        let request = ModelRequest::new(vec![message]).expect("request is non-empty");

        let error = OpenAiCompatFormatter
            .format(&request)
            .expect_err("invalid role/block combination must fail");

        assert!(matches!(error, FormatterError::ThinkingOutsideAssistant));
    }

    #[test]
    fn formats_core_tool_schema() {
        let request = ModelRequest::new(vec![
            Message::text(Role::User, "read my config").expect("text is non-empty"),
        ])
        .expect("request is non-empty")
        .with_tools(vec![
            ModelToolDefinition::new(
                "read_file",
                "Read one UTF-8 file",
                json!({ "type": "object", "properties": { "path": { "type": "string" } } }),
            )
            .expect("object schema is valid"),
        ]);

        let formatted = OpenAiCompatFormatter
            .format(&request)
            .expect("request formats");
        assert_eq!(formatted.tools[0]["type"], "function");
        assert_eq!(formatted.tools[0]["function"]["name"], "read_file");
    }
}
