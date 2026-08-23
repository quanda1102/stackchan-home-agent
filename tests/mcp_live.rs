use std::sync::Arc;

use agentrs::{
    mcp::{McpConnection, McpStdioServerConfig},
    model::CoreToolCall,
    tool::{ToolContext, ToolRegistry, ToolRouter},
};
use anyhow::{Context, Result, ensure};
use serde_json::json;
use tokio_util::sync::CancellationToken;

const EVERYTHING_SERVER_VERSION: &str = "2026.7.4";

/// Opt-in interoperability test against the official MCP reference server.
///
/// Run with:
/// `cargo test --test mcp_live -- --ignored --nocapture`
#[tokio::test]
#[ignore = "requires Node.js and downloads the official MCP reference server"]
async fn calls_echo_over_real_stdio_transport() -> Result<()> {
    let config = McpStdioServerConfig {
        name: "everything".into(),
        command: "npx".into(),
        args: vec![
            "-y".into(),
            format!("@modelcontextprotocol/server-everything@{EVERYTHING_SERVER_VERSION}"),
        ],
        env: Default::default(),
        cwd: None,
        inherit_env: false,
    };
    let mut connection = McpConnection::connect(config)
        .await
        .context("connect official Everything MCP server")?;
    let mut registry = ToolRegistry::new();
    connection.register_tools(&mut registry)?;
    let router = ToolRouter::new(Arc::new(registry));
    ensure!(
        router
            .names()
            .iter()
            .any(|name| name == "mcp__everything__echo"),
        "official server did not advertise its echo tool"
    );

    let call = CoreToolCall::new(
        "live-echo",
        "mcp__everything__echo",
        json!({"message": "agentrs-live-smoke"}),
    )?;
    let context = ToolContext::new(std::env::current_dir()?, CancellationToken::new())?;
    let result = router.execute(&context, &call).await?;

    ensure!(result.output.success, "echo returned a tool-level error");
    let content = result
        .output
        .content
        .context("echo result did not contain MCP content")?;
    ensure!(
        content.to_string().contains("agentrs-live-smoke"),
        "echo result lost the request payload"
    );

    connection.close().await?;
    Ok(())
}
