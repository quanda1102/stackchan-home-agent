use std::collections::BTreeMap;

use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use thiserror::Error;
use url::Url;
use uuid::Uuid;

/// Role is a runtime concept, deliberately independent of a model provider's
/// wire format. A formatter owns the mapping to OpenAI, Ollama, or another API.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

/// An owned prompt/history value. The session store owns these values, so no
/// stream or model adapter may retain references to a live session.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Message {
    pub id: String,
    pub role: Role,
    pub content: Vec<ContentBlock>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metadata: BTreeMap<String, Value>,
}

impl Message {
    pub fn new(role: Role, content: Vec<ContentBlock>) -> Result<Self, MessageError> {
        if content.is_empty() {
            return Err(MessageError::EmptyContent);
        }
        Ok(Self {
            id: Uuid::new_v4().to_string(),
            role,
            content,
            name: None,
            metadata: BTreeMap::new(),
        })
    }

    pub fn text(role: Role, text: impl Into<String>) -> Result<Self, MessageError> {
        Self::new(role, vec![ContentBlock::text(text)?])
    }

    pub fn tool_result(
        tool_call_id: impl Into<String>,
        content: Value,
        is_error: bool,
    ) -> Result<Self, MessageError> {
        Self::new(
            Role::Tool,
            vec![ContentBlock::tool_result(tool_call_id, content, is_error)?],
        )
    }

    pub fn with_name(mut self, name: impl Into<String>) -> Result<Self, MessageError> {
        let name = name.into();
        if name.trim().is_empty() {
            return Err(MessageError::EmptyName);
        }
        self.name = Some(name);
        Ok(self)
    }
}

/// Stable, provider-neutral message content. `type` is deliberately tagged so
/// persisted session data can be inspected and migrated safely.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentBlock {
    Text {
        text: String,
    },
    Thinking {
        thinking: String,
    },
    ToolCall {
        id: String,
        name: String,
        arguments: Value,
    },
    ToolResult {
        tool_call_id: String,
        content: Value,
        is_error: bool,
    },
    Image {
        source: ImageSource,
    },
}

impl ContentBlock {
    pub fn text(text: impl Into<String>) -> Result<Self, MessageError> {
        let text = text.into();
        if text.is_empty() {
            return Err(MessageError::EmptyText);
        }
        Ok(Self::Text { text })
    }

    pub fn thinking(thinking: impl Into<String>) -> Result<Self, MessageError> {
        let thinking = thinking.into();
        if thinking.is_empty() {
            return Err(MessageError::EmptyThinking);
        }
        Ok(Self::Thinking { thinking })
    }

    pub fn tool_call(
        id: impl Into<String>,
        name: impl Into<String>,
        arguments: Value,
    ) -> Result<Self, MessageError> {
        let id = non_empty(id.into(), "tool call id")?;
        let name = non_empty(name.into(), "tool name")?;
        Ok(Self::ToolCall {
            id,
            name,
            arguments,
        })
    }

    pub fn tool_result(
        tool_call_id: impl Into<String>,
        content: Value,
        is_error: bool,
    ) -> Result<Self, MessageError> {
        Ok(Self::ToolResult {
            tool_call_id: non_empty(tool_call_id.into(), "tool call id")?,
            content,
            is_error,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ImageSource {
    Url { url: String, media_type: String },
    Base64 { data: String, media_type: String },
}

impl ImageSource {
    pub fn url(url: impl AsRef<str>, media_type: impl Into<String>) -> Result<Self, MessageError> {
        let parsed = Url::parse(url.as_ref()).map_err(|_| MessageError::InvalidImageUrl)?;
        if !matches!(parsed.scheme(), "http" | "https") {
            return Err(MessageError::InvalidImageUrl);
        }
        Ok(Self::Url {
            url: parsed.to_string(),
            media_type: non_empty(media_type.into(), "image media type")?,
        })
    }

    pub fn base64(
        data: impl Into<String>,
        media_type: impl Into<String>,
    ) -> Result<Self, MessageError> {
        let data = data.into();
        BASE64
            .decode(&data)
            .map_err(|_| MessageError::InvalidBase64)?;
        Ok(Self::Base64 {
            data,
            media_type: non_empty(media_type.into(), "image media type")?,
        })
    }
}

fn non_empty(value: String, field: &'static str) -> Result<String, MessageError> {
    if value.trim().is_empty() {
        return Err(MessageError::EmptyField(field));
    }
    Ok(value)
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum MessageError {
    #[error("a message must contain at least one content block")]
    EmptyContent,
    #[error("text block cannot be empty")]
    EmptyText,
    #[error("thinking block cannot be empty")]
    EmptyThinking,
    #[error("message name cannot be empty")]
    EmptyName,
    #[error("{0} cannot be empty")]
    EmptyField(&'static str),
    #[error("image URL must use http or https")]
    InvalidImageUrl,
    #[error("image data is not valid base64")]
    InvalidBase64,
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::{ContentBlock, ImageSource, Message, MessageError, Role};

    #[test]
    fn serializes_stable_tagged_blocks() {
        let message = Message::new(
            Role::Assistant,
            vec![
                ContentBlock::thinking("checking the file").expect("non-empty thinking is valid"),
                ContentBlock::tool_call("call_1", "read_file", json!({ "path": "Cargo.toml" }))
                    .expect("a complete tool call is valid"),
            ],
        )
        .expect("assistant content is non-empty");

        let json = serde_json::to_value(&message).expect("message serializes");
        assert_eq!(json["role"], "assistant");
        assert_eq!(json["content"][0]["type"], "thinking");
        assert_eq!(json["content"][1]["type"], "tool_call");
        assert_eq!(
            serde_json::from_value::<Message>(json).expect("message deserializes"),
            message
        );
    }

    #[test]
    fn tool_result_retains_its_call_id() {
        let message = Message::tool_result("call_42", json!({ "success": true }), false)
            .expect("tool result with call id is valid");
        assert_eq!(message.role, Role::Tool);
        assert_eq!(
            message.content[0],
            ContentBlock::ToolResult {
                tool_call_id: "call_42".into(),
                content: json!({ "success": true }),
                is_error: false,
            }
        );
    }

    #[test]
    fn constructors_reject_invalid_content_boundaries() {
        assert_eq!(ContentBlock::text(""), Err(MessageError::EmptyText));
        assert_eq!(
            ImageSource::url("file:///secret.png", "image/png"),
            Err(MessageError::InvalidImageUrl)
        );
        assert_eq!(
            ImageSource::base64("not base64", "image/png"),
            Err(MessageError::InvalidBase64)
        );
    }
}
