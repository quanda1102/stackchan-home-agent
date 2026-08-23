use std::{
    collections::{BTreeMap, HashSet},
    path::PathBuf,
    sync::Arc,
    time::Instant,
};

use async_trait::async_trait;
use rmcp::{
    Peer, RoleClient, ServiceError, ServiceExt,
    model::{
        CallToolRequestParams, CallToolResult, ClientRequest, ContentBlock, Request, ServerResult,
        Tool as RemoteTool,
    },
    service::{ClientInitializeError, PeerRequestOptions, RunningService},
    transport::TokioChildProcess,
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use thiserror::Error;

use crate::observability::SERVICE_NAME;
use crate::tool::{Tool, ToolContext, ToolRegistry, definition::ToolDefinition, error::ToolError};

const TOOL_NAME_LIMIT: usize = 64;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct McpStdioServerConfig {
    pub name: String,
    pub command: String,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    #[serde(default)]
    pub cwd: Option<PathBuf>,
    #[serde(default)]
    pub inherit_env: bool,
}

impl McpStdioServerConfig {
    fn validate(&self) -> Result<(), McpError> {
        if self.name.is_empty()
            || !self
                .name
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
        {
            return Err(McpError::InvalidConfig(
                "server name must contain only ASCII letters, numbers, `_`, or `-`".into(),
            ));
        }
        if self.command.trim().is_empty() {
            return Err(McpError::InvalidConfig(
                "server command must not be empty".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Error)]
pub enum McpError {
    #[error("invalid MCP configuration: {0}")]
    InvalidConfig(String),

    #[error("failed to spawn MCP server: {0}")]
    Spawn(#[from] std::io::Error),

    #[error("MCP protocol error: {0}")]
    Protocol(#[from] ServiceError),

    #[error("MCP initialization failed: {0}")]
    Initialize(#[source] Box<ClientInitializeError>),

    #[error("invalid tool `{tool}` from MCP server `{server}`: {message}")]
    InvalidTool {
        server: String,
        tool: String,
        message: String,
    },

    #[error("MCP server `{server}` exposes colliding tool name `{tool}`")]
    ToolNameCollision { server: String, tool: String },

    #[error("failed to close MCP server task: {0}")]
    Shutdown(#[from] tokio::task::JoinError),
}

impl From<ClientInitializeError> for McpError {
    fn from(error: ClientInitializeError) -> Self {
        Self::Initialize(Box::new(error))
    }
}

pub struct McpConnection {
    server_name: String,
    service: RunningService<RoleClient, ()>,
    tools: Vec<Arc<dyn Tool>>,
}

impl McpConnection {
    pub async fn connect(config: McpStdioServerConfig) -> Result<Self, McpError> {
        let started = Instant::now();
        config.validate()?;
        tracing::info!(
            service = SERVICE_NAME,
            component = "mcp",
            event = "mcp.connection_started",
            outcome = "started",
            server_name = %config.name,
            command = %config.command,
            argument_count = config.args.len(),
            inherit_env = config.inherit_env,
            "connecting MCP server"
        );

        let mut command = tokio::process::Command::new(&config.command);
        command.args(&config.args);
        if !config.inherit_env {
            let path = std::env::var_os("PATH");
            command.env_clear();
            if let Some(path) = path {
                command.env("PATH", path);
            }
        }
        command.envs(&config.env);
        if let Some(cwd) = &config.cwd {
            command.current_dir(cwd);
        }

        let transport = TokioChildProcess::new(command)?;
        let service = ().serve(transport).await?;
        let remote_tools = service.list_all_tools().await?;
        let caller: Arc<dyn McpCaller> = Arc::new(RmcpCaller {
            peer: service.peer().clone(),
        });
        let tools = adapt_tools(&config.name, remote_tools, caller)?;

        tracing::info!(
            service = SERVICE_NAME,
            component = "mcp",
            event = "mcp.connection_completed",
            outcome = "ok",
            server_name = %config.name,
            tool_count = tools.len(),
            duration_ms = started.elapsed().as_millis() as u64,
            "MCP server connected"
        );

        Ok(Self {
            server_name: config.name,
            service,
            tools,
        })
    }

    pub fn server_name(&self) -> &str {
        &self.server_name
    }

    pub fn tool_count(&self) -> usize {
        self.tools.len()
    }

    pub fn register_tools(&self, registry: &mut ToolRegistry) -> Result<(), ToolError> {
        self.tools
            .iter()
            .try_for_each(|tool| registry.register_arc(tool.clone()))
    }

    pub async fn close(&mut self) -> Result<(), McpError> {
        let started = Instant::now();
        self.service.close().await?;
        tracing::info!(
            service = SERVICE_NAME,
            component = "mcp",
            event = "mcp.connection_closed",
            outcome = "ok",
            server_name = %self.server_name,
            duration_ms = started.elapsed().as_millis() as u64,
            "MCP server connection closed"
        );
        Ok(())
    }
}

#[derive(Debug)]
struct RemoteCallResult {
    value: Value,
    is_error: bool,
    error_message: Option<String>,
}

#[derive(Debug, Error)]
enum McpCallError {
    #[error("MCP request was cancelled")]
    Cancelled,

    #[error("MCP request timed out after {seconds} seconds")]
    Timeout { seconds: u64 },

    #[error(transparent)]
    Protocol(#[from] ServiceError),

    #[error("MCP server returned an unsupported tools/call response")]
    UnsupportedResponse,

    #[error("failed to decode MCP response channel: {0}")]
    ResponseChannel(#[from] tokio::sync::oneshot::error::RecvError),

    #[error("failed to serialize MCP tool result: {0}")]
    Serialize(#[from] serde_json::Error),
}

#[async_trait]
trait McpCaller: Send + Sync {
    async fn call(
        &self,
        remote_name: &str,
        arguments: Map<String, Value>,
        context: &ToolContext,
    ) -> Result<RemoteCallResult, McpCallError>;
}

struct RmcpCaller {
    peer: Peer<RoleClient>,
}

#[async_trait]
impl McpCaller for RmcpCaller {
    async fn call(
        &self,
        remote_name: &str,
        arguments: Map<String, Value>,
        context: &ToolContext,
    ) -> Result<RemoteCallResult, McpCallError> {
        let started = Instant::now();
        tracing::debug!(
            service = SERVICE_NAME,
            component = "mcp",
            event = "mcp.tool_call_started",
            outcome = "started",
            remote_tool_name = remote_name,
            argument_count = arguments.len(),
            "MCP tool call started"
        );
        if context.cancellation_token.is_cancelled() {
            return Err(McpCallError::Cancelled);
        }

        let params = CallToolRequestParams::new(remote_name.to_owned()).with_arguments(arguments);
        let request = ClientRequest::CallToolRequest(Request::new(params));
        let mut handle = self
            .peer
            .send_cancellable_request(request, PeerRequestOptions::no_options())
            .await?;

        let response = tokio::select! {
            biased;
            _ = context.cancellation_token.cancelled() => {
                handle.cancel(Some("agent turn cancelled".into())).await?;
                return Err(McpCallError::Cancelled);
            }
            _ = tokio::time::sleep(context.command_timeout) => {
                handle.cancel(Some("agent tool timeout".into())).await?;
                return Err(McpCallError::Timeout {
                    seconds: context.command_timeout.as_secs(),
                });
            }
            response = &mut handle.rx => response??,
        };

        match response {
            ServerResult::CallToolResult(result) => {
                let result = remote_call_result(result)?;
                tracing::debug!(
                    service = SERVICE_NAME,
                    component = "mcp",
                    event = "mcp.tool_call_completed",
                    outcome = if result.is_error { "error" } else { "ok" },
                    remote_tool_name = remote_name,
                    output_bytes = serde_json::to_vec(&result.value)?.len(),
                    duration_ms = started.elapsed().as_millis() as u64,
                    "MCP tool call completed"
                );
                Ok(result)
            }
            _ => Err(McpCallError::UnsupportedResponse),
        }
    }
}

struct McpTool {
    definition: ToolDefinition,
    remote_name: String,
    caller: Arc<dyn McpCaller>,
}

#[async_trait]
impl Tool for McpTool {
    fn definition(&self) -> ToolDefinition {
        self.definition.clone()
    }

    async fn execute(
        &self,
        context: &ToolContext,
        arguments: Value,
    ) -> Result<crate::tool::output::ToolOutput, ToolError> {
        let arguments =
            arguments
                .as_object()
                .cloned()
                .ok_or_else(|| ToolError::InvalidArguments {
                    tool: self.definition.name.as_str().to_owned(),
                    message: "arguments must be a JSON object".into(),
                })?;

        match self
            .caller
            .call(&self.remote_name, arguments, context)
            .await
        {
            Ok(result) if serde_json::to_vec(&result.value)?.len() > context.max_output_bytes => {
                Err(ToolError::OutputTooLarge {
                    limit: context.max_output_bytes,
                })
            }
            Ok(result) if result.is_error => {
                Ok(crate::tool::output::ToolOutput::failure_with_content(
                    result
                        .error_message
                        .unwrap_or_else(|| "MCP tool reported an error".into()),
                    result.value,
                ))
            }
            Ok(result) => Ok(crate::tool::output::ToolOutput::success(result.value)),
            Err(McpCallError::Cancelled) => Err(ToolError::Cancelled),
            Err(McpCallError::Timeout { seconds }) => Err(ToolError::Timeout { seconds }),
            Err(error) => Err(ToolError::Execution(error.to_string())),
        }
    }
}

fn adapt_tools(
    server: &str,
    remote_tools: Vec<RemoteTool>,
    caller: Arc<dyn McpCaller>,
) -> Result<Vec<Arc<dyn Tool>>, McpError> {
    let mut names = HashSet::new();
    remote_tools
        .into_iter()
        .map(|remote| {
            let remote_name = remote.name.into_owned();
            let exposed_name = exposed_tool_name(server, &remote_name);
            if !names.insert(exposed_name.clone()) {
                return Err(McpError::ToolNameCollision {
                    server: server.to_owned(),
                    tool: exposed_name,
                });
            }
            let description = remote.description.map_or_else(
                || format!("Tool `{remote_name}` provided by MCP server `{server}`."),
                |description| format!("[MCP: {server}] {description}"),
            );
            let definition = ToolDefinition::new(
                exposed_name,
                description,
                Value::Object((*remote.input_schema).clone()),
            )
            .map_err(|error| McpError::InvalidTool {
                server: server.to_owned(),
                tool: remote_name.clone(),
                message: error.to_string(),
            })?;
            Ok(Arc::new(McpTool {
                definition,
                remote_name,
                caller: caller.clone(),
            }) as Arc<dyn Tool>)
        })
        .collect()
}

fn exposed_tool_name(server: &str, remote_name: &str) -> String {
    let remote = remote_name
        .chars()
        .map(|character| {
            if character.is_ascii_alphanumeric() || matches!(character, '_' | '-') {
                character
            } else {
                '_'
            }
        })
        .collect::<String>();
    let mut name = format!("mcp__{server}__{remote}");
    name.truncate(TOOL_NAME_LIMIT);
    name
}

fn remote_call_result(result: CallToolResult) -> Result<RemoteCallResult, McpCallError> {
    let is_error = result.is_error.unwrap_or(false);
    let error_message = is_error.then(|| {
        result
            .content
            .iter()
            .filter_map(ContentBlock::as_text)
            .map(|content| content.text.as_str())
            .collect::<Vec<_>>()
            .join("\n")
    });
    Ok(RemoteCallResult {
        value: serde_json::to_value(result)?,
        is_error,
        error_message: error_message.filter(|message| !message.is_empty()),
    })
}

#[cfg(test)]
mod tests;
