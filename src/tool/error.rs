use std::path::PathBuf;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum ToolError {
    #[error("unknown tool: {0}")]
    UnknownTool(String),

    #[error("invalid arguments for tool `{tool}`: {message}")]
    InvalidArguments { tool: String, message: String },

    #[error("path escapes workspace: {0}")]
    PathOutsideWorkspace(PathBuf),

    #[error("path does not exist: {0}")]
    PathNotFound(PathBuf),

    #[error("command timed out after {seconds} seconds")]
    Timeout { seconds: u64 },

    #[error("tool execution cancelled")]
    Cancelled,

    #[error("tool output exceeded {limit} bytes")]
    OutputTooLarge { limit: usize },

    #[error("tool execution failed: {0}")]
    Execution(String),

    #[error(transparent)]
    Io(#[from] std::io::Error),

    #[error(transparent)]
    Json(#[from] serde_json::Error),
}

pub type ToolResult<T> = Result<T, ToolError>;
