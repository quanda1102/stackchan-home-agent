use super::{AgentError, AgentEvent};
use crate::observability::SERVICE_NAME;

/// Synchronous, non-mutating lifecycle observer for tracing and metrics.
///
/// Implementations should enqueue or record quickly; expensive export work
/// belongs in a background task. Middleware cannot alter turn semantics.
pub trait AgentMiddleware: Send + Sync {
    /// Observes one successfully produced lifecycle event.
    fn on_event(&self, event: &AgentEvent);

    /// Observes a terminal stream error.
    fn on_error(&self, _error: &AgentError) {}
}

/// Production-safe structured lifecycle logging without prompt or response content.
#[derive(Debug, Default)]
pub struct TracingAgentMiddleware;

impl AgentMiddleware for TracingAgentMiddleware {
    fn on_event(&self, event: &AgentEvent) {
        match event {
            AgentEvent::Started { user_message } => tracing::info!(
                service = SERVICE_NAME,
                component = "agent",
                event = "agent.stream_started",
                outcome = "started",
                input_blocks = user_message.content.len(),
                "agent event stream started"
            ),
            AgentEvent::ToolFinished { execution } => tracing::info!(
                service = SERVICE_NAME,
                component = "agent",
                event = "agent.tool_finished",
                outcome = "ok",
                step = execution.step,
                tool_name = %execution.tool_name,
                tool_call_id = %execution.tool_call_id,
                "agent tool step finished"
            ),
            AgentEvent::Completed(result) => tracing::info!(
                service = SERVICE_NAME,
                component = "agent",
                event = "agent.stream_completed",
                outcome = "ok",
                steps = result.steps,
                output_chars = result.final_answer.chars().count(),
                tool_execution_count = result.tool_executions.len(),
                "agent event stream completed"
            ),
            _ => {}
        }
    }

    fn on_error(&self, error: &AgentError) {
        tracing::error!(
            service = SERVICE_NAME,
            component = "agent",
            event = "agent.stream_completed",
            outcome = if matches!(error, AgentError::Cancelled) {
                "cancelled"
            } else {
                "error"
            },
            error = %error,
            "agent event stream failed"
        );
    }
}
