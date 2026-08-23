use std::{sync::Arc, time::Instant};

use serde_json::Value;

use crate::model::CoreToolCall as ToolCall;
use crate::observability::SERVICE_NAME;
use crate::tools::context::ToolContext;
use crate::tools::error::{ToolError, ToolResult};
use crate::tools::output::ToolOutput;
use crate::tools::registry::ToolRegistry;

pub struct ToolRouter {
    registry: Arc<ToolRegistry>,
}

impl ToolRouter {
    pub fn new(registry: Arc<ToolRegistry>) -> Self {
        Self { registry }
    }

    pub fn definitions(&self) -> Vec<crate::tools::definition::ToolDefinition> {
        self.registry.definitions()
    }

    pub fn names(&self) -> Vec<String> {
        self.registry.names()
    }

    pub async fn execute(
        &self,
        context: &ToolContext,
        call: &ToolCall,
    ) -> ToolResult<ToolExecutionResult> {
        let started = Instant::now();
        let argument_count = call.arguments.as_object().map_or(0, serde_json::Map::len);
        tracing::info!(
            service = SERVICE_NAME,
            component = "agent.tool",
            event = "tool.execution_started",
            outcome = "started",
            tool_name = call.name.as_str(),
            tool_call_id = call.id.as_str(),
            argument_count,
            "tool execution started"
        );
        if context.cancellation_token.is_cancelled() {
            tracing::warn!(
                service = SERVICE_NAME,
                component = "agent.tool",
                event = "tool.execution_completed",
                outcome = "cancelled",
                tool_name = call.name.as_str(),
                tool_call_id = call.id.as_str(),
                duration_ms = started.elapsed().as_millis() as u64,
                "tool execution cancelled"
            );
            return Err(ToolError::Cancelled);
        }

        let tool_name = call.name.as_str();

        let Some(tool) = self.registry.get(tool_name) else {
            tracing::warn!(
                service = SERVICE_NAME,
                component = "agent.tool",
                event = "tool.execution_completed",
                outcome = "error",
                tool_name,
                tool_call_id = call.id.as_str(),
                error_kind = "unknown_tool",
                duration_ms = started.elapsed().as_millis() as u64,
                "tool execution failed"
            );
            return Err(ToolError::UnknownTool(tool_name.to_owned()));
        };

        let arguments: Value = call.arguments.clone();

        let output = match tool.execute(context, arguments).await {
            Ok(output) => output,
            Err(error) => {
                tracing::warn!(
                    service = SERVICE_NAME,
                    component = "agent.tool",
                    event = "tool.execution_completed",
                    outcome = "error",
                    tool_name,
                    tool_call_id = call.id.as_str(),
                    duration_ms = started.elapsed().as_millis() as u64,
                    error = %error,
                    "tool execution failed"
                );
                return Err(error);
            }
        };
        tracing::info!(
            service = SERVICE_NAME,
            component = "agent.tool",
            event = "tool.execution_completed",
            outcome = if output.success { "ok" } else { "error" },
            tool_name,
            tool_call_id = call.id.as_str(),
            output_bytes = output.to_model_content().len(),
            duration_ms = started.elapsed().as_millis() as u64,
            "tool execution completed"
        );

        Ok(ToolExecutionResult {
            tool_call_id: call.id.as_str().to_owned(),
            tool_name: tool_name.to_owned(),
            output,
        })
    }

    /// Converts tool failures into model-visible results instead of aborting the turn.
    pub async fn execute_safe(
        &self,
        context: &ToolContext,
        call: &ToolCall,
    ) -> ToolExecutionResult {
        match self.execute(context, call).await {
            Ok(result) => result,
            Err(error) => ToolExecutionResult {
                tool_call_id: call.id.as_str().to_owned(),
                tool_name: call.name.as_str().to_owned(),
                output: ToolOutput::failure(error.to_string()),
            },
        }
    }
}

#[derive(Debug)]
pub struct ToolExecutionResult {
    pub tool_call_id: String,
    pub tool_name: String,
    pub output: ToolOutput,
}
