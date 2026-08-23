//! Low-level OpenAI-compatible HTTP and SSE transport.
//!
//! This module is intentionally separate from the provider-neutral `Model`
//! contract. It is reusable by the OpenAI-compatible adapter.

#[path = "openai_transport/chat.rs"]
mod chat;
#[path = "openai_transport/client.rs"]
mod client;
#[path = "openai_transport/error.rs"]
mod error;
#[path = "openai_transport/request.rs"]
mod request;
#[path = "openai_transport/types.rs"]
mod types;

pub use chat::{Chat, ChatCompletionRequest, ChatCompletions};
pub use client::{OpenAiTransportClient, OpenAiTransportClientBuilder};
pub use error::OpenAiTransportError;
pub use types::*;
