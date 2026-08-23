use async_trait::async_trait;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::tools::Tool;
use crate::tools::context::ToolContext;
use crate::tools::definition::ToolDefinition;
use crate::tools::error::{ToolError, ToolResult};
use crate::tools::output::ToolOutput;

pub struct ReadFileTool;

#[derive(Debug, Deserialize)]
struct ReadFileArguments {
    path: String,

    #[serde(default)]
    start_line: Option<usize>,

    #[serde(default)]
    end_line: Option<usize>,
}

#[async_trait]
impl Tool for ReadFileTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition::new(
            "read_file",
            "Read a UTF-8 text file inside the workspace. Line numbers are 1-based.",
            json!({
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Path relative to the workspace root"
                    },
                    "start_line": {
                        "type": "integer",
                        "minimum": 1
                    },
                    "end_line": {
                        "type": "integer",
                        "minimum": 1
                    }
                },
                "required": ["path"],
                "additionalProperties": false
            }),
        )
        .expect("read_file has a static object JSON schema")
    }

    async fn execute(&self, context: &ToolContext, arguments: Value) -> ToolResult<ToolOutput> {
        let arguments: ReadFileArguments =
            serde_json::from_value(arguments).map_err(|error| ToolError::InvalidArguments {
                tool: "read_file".into(),
                message: error.to_string(),
            })?;

        let path = context.resolve_existing_path(&arguments.path)?;
        let content = tokio::fs::read_to_string(&path).await?;

        if content.len() > context.max_output_bytes {
            return Err(ToolError::OutputTooLarge {
                limit: context.max_output_bytes,
            });
        }

        let lines: Vec<&str> = content.lines().collect();

        let start = arguments.start_line.unwrap_or(1);
        let end = arguments.end_line.unwrap_or(lines.len());

        if start == 0 || end < start {
            return Err(ToolError::InvalidArguments {
                tool: "read_file".into(),
                message: "invalid line range".into(),
            });
        }

        let selected = lines
            .iter()
            .enumerate()
            .filter(|(index, _)| {
                let line_number = index + 1;
                line_number >= start && line_number <= end
            })
            .map(|(index, line)| format!("{:>6} | {}", index + 1, line))
            .collect::<Vec<_>>()
            .join("\n");

        Ok(ToolOutput::success(json!({
            "path": arguments.path,
            "start_line": start,
            "end_line": end.min(lines.len()),
            "content": selected
        })))
    }
}
