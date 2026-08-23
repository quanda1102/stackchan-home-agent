mod contract;
mod error;
mod formatter;
mod openai;
pub mod openai_transport;

pub use contract::{
    FinishReason, GenerationOptions, Model, ModelEvent, ModelRequest, ModelRequestError,
    ModelResponse, ModelResponseError, ModelStream, ModelToolDefinition, ToolCall as CoreToolCall,
    ToolCallId, ToolName, Usage as CoreUsage,
};
pub use error::ModelError;
pub use formatter::{FormatterError, OpenAiChatRequest, OpenAiCompatFormatter};
pub use openai::{OpenAiCompatModel, OpenAiCompatOptions};
