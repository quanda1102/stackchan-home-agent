use thiserror::Error;

#[derive(Error, Debug)]
pub enum ModelError {
    #[error("model transport failed: {message}")]
    Transport { message: String },

    #[error("model HTTP request failed (status {status}): {body}")]
    Http { status: u16, body: String },

    #[error("failed to decode model response: {0}")]
    Decode(#[from] serde_json::Error),

    #[error("model protocol violation: {message}")]
    Protocol { message: String },

    #[error("model request was cancelled")]
    Cancelled,
}
