use async_trait::async_trait;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::tools::Tool;
use crate::tools::context::ToolContext;
use crate::tools::definition::ToolDefinition;
use crate::tools::error::{ToolError, ToolResult};
use crate::tools::output::ToolOutput;

pub struct WriteFileTool;

#[derive(Debug, Deserialize)]
struct WriteFileArguments {
    path: String,
    content: String,
}

#[async_trait]
impl Tool for WriteFileTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition::new(
            "write_file",
            "Create or replace a UTF-8 text file inside the workspace.",
            json!({
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Path relative to the workspace root"
                    },
                    "content": {
                        "type": "string"
                    }
                },
                "required": ["path", "content"],
                "additionalProperties": false
            }),
        )
        .expect("write_file has a static object JSON schema")
    }

    async fn execute(&self, context: &ToolContext, arguments: Value) -> ToolResult<ToolOutput> {
        let arguments: WriteFileArguments =
            serde_json::from_value(arguments).map_err(|error| ToolError::InvalidArguments {
                tool: "write_file".into(),
                message: error.to_string(),
            })?;

        let path = context.resolve_writable_path(&arguments.path)?;

        tokio::fs::write(&path, arguments.content.as_bytes()).await?;

        Ok(ToolOutput::success(json!({
            "path": arguments.path,
            "bytes_written": arguments.content.len()
        })))
    }
}
