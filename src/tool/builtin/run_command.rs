use std::process::Stdio;

use async_trait::async_trait;
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::process::Command;
use tokio::time::timeout;

use crate::tools::Tool;
use crate::tools::context::ToolContext;
use crate::tools::definition::ToolDefinition;
use crate::tools::error::{ToolError, ToolResult};
use crate::tools::output::ToolOutput;

pub struct RunCommandTool;

#[derive(Debug, Deserialize)]
struct RunCommandArguments {
    command: String,

    #[serde(default)]
    args: Vec<String>,

    #[serde(default)]
    working_directory: Option<String>,
}

#[async_trait]
impl Tool for RunCommandTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition::new(
            "run_command",
            "Run a command inside the workspace and return stdout, stderr and exit code.",
            json!({
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "Executable name, for example cargo"
                    },
                    "args": {
                        "type": "array",
                        "items": {
                            "type": "string"
                        }
                    },
                    "working_directory": {
                        "type": "string",
                        "description": "Directory relative to the workspace root"
                    }
                },
                "required": ["command"],
                "additionalProperties": false
            }),
        )
        .expect("run_command has a static object JSON schema")
    }

    async fn execute(&self, context: &ToolContext, arguments: Value) -> ToolResult<ToolOutput> {
        let arguments: RunCommandArguments =
            serde_json::from_value(arguments).map_err(|error| ToolError::InvalidArguments {
                tool: "run_command".into(),
                message: error.to_string(),
            })?;

        let working_directory = match arguments.working_directory {
            Some(path) => context.resolve_existing_path(path)?,
            None => context.workspace_root().to_path_buf(),
        };

        let mut command = Command::new(&arguments.command);

        command
            .args(&arguments.args)
            .current_dir(&working_directory)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);

        let child = command.spawn()?;

        let output = tokio::select! {
            _ = context.cancellation_token.cancelled() => {
                return Err(ToolError::Cancelled);
            }

            result = timeout(context.command_timeout, child.wait_with_output()) => {
                match result {
                    Ok(output) => output?,
                    Err(_) => {
                        return Err(ToolError::Timeout {
                            seconds: context.command_timeout.as_secs(),
                        });
                    }
                }
            }
        };

        let total_size = output.stdout.len() + output.stderr.len();

        if total_size > context.max_output_bytes {
            return Err(ToolError::OutputTooLarge {
                limit: context.max_output_bytes,
            });
        }

        let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
        let stderr = String::from_utf8_lossy(&output.stderr).into_owned();

        Ok(ToolOutput::success(json!({
            "command": arguments.command,
            "args": arguments.args,
            "exit_code": output.status.code(),
            "success": output.status.success(),
            "stdout": stdout,
            "stderr": stderr
        })))
    }
}
