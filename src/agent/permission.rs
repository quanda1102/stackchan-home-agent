use async_trait::async_trait;
use thiserror::Error;

use crate::model::CoreToolCall;

use super::SessionId;

/// Context presented to a human or policy engine before a tool executes.
#[derive(Debug, Clone)]
pub struct ToolPermissionRequest {
    pub session_id: SessionId,
    pub step: usize,
    pub call: CoreToolCall,
}

/// Decision returned by a tool permission handler.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolPermissionDecision {
    Allow,
    Deny { reason: String },
}

/// Async boundary for human-in-the-loop and automated tool policies.
#[async_trait]
pub trait ToolPermission: Send + Sync {
    /// Resolves whether the requested tool invocation may execute.
    async fn authorize(
        &self,
        request: &ToolPermissionRequest,
    ) -> Result<ToolPermissionDecision, ToolPermissionError>;
}

/// Default policy used when no permission layer is configured.
#[derive(Debug, Default)]
pub struct AllowAllTools;

#[async_trait]
impl ToolPermission for AllowAllTools {
    async fn authorize(
        &self,
        _request: &ToolPermissionRequest,
    ) -> Result<ToolPermissionDecision, ToolPermissionError> {
        Ok(ToolPermissionDecision::Allow)
    }
}

/// Failure in the permission mechanism itself, distinct from a denied call.
#[derive(Debug, Error)]
pub enum ToolPermissionError {
    #[error("tool permission handler failed: {0}")]
    Handler(String),
}
