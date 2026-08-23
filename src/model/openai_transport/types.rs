#[path = "chat_response.rs"]
pub(crate) mod chat;
#[path = "stream.rs"]
pub(crate) mod stream;
#[path = "usage.rs"]
pub(crate) mod usage;

pub use chat::ChatCompletionResponse;
pub use stream::{MessageStream, StreamEvent};
pub use usage::Usage;

use super::OpenAiTransportError;
use serde::{Deserialize, Serialize};

// ============================================================================
// Tool Call
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,

    pub name: String,

    pub arguments: String,
}

impl ToolCall {
    pub fn parse_args(&self) -> Result<serde_json::Value, OpenAiTransportError> {
        Ok(serde_json::from_str(&self.arguments)?)
    }

    pub fn parse_args_as<T: for<'de> Deserialize<'de>>(&self) -> Result<T, OpenAiTransportError> {
        Ok(serde_json::from_str(&self.arguments)?)
    }

    pub fn result<T: Serialize>(&self, content: T) -> serde_json::Value {
        serde_json::json!({
            "role": "tool",
            "tool_call_id": self.id,
            "content": serde_json::to_string(&content).unwrap_or_default()
        })
    }
}
