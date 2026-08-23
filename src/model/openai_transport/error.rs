//! Errors produced by the low-level OpenAI-compatible transport.

use thiserror::Error;

#[derive(Debug, Error, Clone)]
pub enum OpenAiTransportError {
    #[error("HTTP request failed: {0}")]
    Http(String),

    #[error("JSON error: {0}")]
    Json(String),

    #[error("API error (status {status_code}): {message}")]
    ApiError {
        status_code: u16,
        message: String,
        error_type: Option<String>,
    },

    #[error("Stream error: {0}")]
    Stream(String),

    #[error("Connection timeout")]
    Timeout,

    #[error("Model not found: {0}")]
    ModelNotFound(String),

    #[error("Missing required parameter: {0}")]
    MissingParameter(String),

    #[error("No response content")]
    NoContent,

    #[error("Invalid response format: {0}")]
    InvalidResponse(String),

    #[error("{0}")]
    Other(String),
}

impl From<reqwest::Error> for OpenAiTransportError {
    fn from(err: reqwest::Error) -> Self {
        OpenAiTransportError::Http(err.to_string())
    }
}

impl From<serde_json::Error> for OpenAiTransportError {
    fn from(err: serde_json::Error) -> Self {
        OpenAiTransportError::Json(err.to_string())
    }
}

impl OpenAiTransportError {
    pub fn api(status_code: u16, message: impl Into<String>) -> Self {
        Self::ApiError {
            status_code,
            message: message.into(),
            error_type: None,
        }
    }

    pub fn api_error(status_code: u16, message: impl Into<String>) -> Self {
        Self::api(status_code, message)
    }

    pub fn api_with_type(
        status_code: u16,
        message: impl Into<String>,
        error_type: impl Into<String>,
    ) -> Self {
        Self::ApiError {
            status_code,
            message: message.into(),
            error_type: Some(error_type.into()),
        }
    }

    pub fn is_retryable(&self) -> bool {
        match self {
            Self::Timeout => true,
            Self::ApiError { status_code, .. } => {
                matches!(status_code, 429 | 500 | 502 | 503 | 504)
            }
            _ => false,
        }
    }
}
