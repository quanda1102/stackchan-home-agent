use std::sync::Arc;

use rmcp::model::{CallToolResult, ContentBlock, Tool as RemoteTool};
use serde_json::{Map, Value, json};
use tokio::sync::Mutex;
use tokio_util::sync::CancellationToken;

use super::{McpCallError, McpCaller, McpError, RemoteCallResult, adapt_tools, remote_call_result};
use crate::tool::ToolContext;

struct RecordingCaller {
    calls: Mutex<Vec<(String, Map<String, Value>)>>,
    result: Mutex<Option<Result<RemoteCallResult, McpCallError>>>,
}

#[async_trait::async_trait]
impl McpCaller for RecordingCaller {
    async fn call(
        &self,
        remote_name: &str,
        arguments: Map<String, Value>,
        context: &ToolContext,
    ) -> Result<RemoteCallResult, McpCallError> {
        if context.cancellation_token.is_cancelled() {
            return Err(McpCallError::Cancelled);
        }
        self.calls
            .lock()
            .await
            .push((remote_name.to_owned(), arguments));
        self.result
            .lock()
            .await
            .take()
            .ok_or(McpCallError::UnsupportedResponse)?
    }
}

fn remote_tool(name: &'static str) -> RemoteTool {
    RemoteTool::new(
        name,
        "remote description",
        Map::from_iter([("type".into(), Value::String("object".into()))]),
    )
}

fn context(token: CancellationToken) -> ToolContext {
    ToolContext::new(std::env::temp_dir(), token).expect("temporary directory must exist")
}

#[tokio::test]
async fn maps_schema_name_and_call_without_losing_remote_name() {
    let caller = Arc::new(RecordingCaller {
        calls: Mutex::new(Vec::new()),
        result: Mutex::new(Some(Ok(RemoteCallResult {
            value: json!({"content": [{"type": "text", "text": "42"}]}),
            is_error: false,
            error_message: None,
        }))),
    });
    let tools = adapt_tools("math", vec![remote_tool("add/numbers")], caller.clone())
        .expect("valid MCP tool");
    let tool = tools.first().expect("one adapted tool");

    assert_eq!(tool.definition().name.as_str(), "mcp__math__add_numbers");
    assert_eq!(tool.definition().input_schema, json!({"type": "object"}));
    let output = tool
        .execute(
            &context(CancellationToken::new()),
            json!({"a": 19, "b": 23}),
        )
        .await
        .expect("successful remote call");
    assert!(output.success);

    let calls = caller.calls.lock().await;
    assert_eq!(calls[0].0, "add/numbers");
    assert_eq!(
        calls[0].1,
        json!({"a": 19, "b": 23})
            .as_object()
            .cloned()
            .expect("object")
    );
}

#[tokio::test]
async fn preserves_mcp_tool_error_content_for_the_model() {
    let mapped = remote_call_result(CallToolResult::error(vec![ContentBlock::text(
        "query returned no rows",
    )]))
    .expect("serializable result");
    let caller = Arc::new(RecordingCaller {
        calls: Mutex::new(Vec::new()),
        result: Mutex::new(Some(Ok(mapped))),
    });
    let tool = adapt_tools("db", vec![remote_tool("query")], caller)
        .expect("valid MCP tool")
        .remove(0);

    let output = tool
        .execute(&context(CancellationToken::new()), json!({}))
        .await
        .expect("tool-level MCP errors are model-visible output");
    assert!(!output.success);
    assert_eq!(output.error.as_deref(), Some("query returned no rows"));
    assert!(output.content.is_some());
}

#[tokio::test]
async fn maps_turn_cancellation_to_tool_cancellation() {
    let caller = Arc::new(RecordingCaller {
        calls: Mutex::new(Vec::new()),
        result: Mutex::new(None),
    });
    let tool = adapt_tools("slow", vec![remote_tool("wait")], caller)
        .expect("valid MCP tool")
        .remove(0);
    let token = CancellationToken::new();
    token.cancel();

    let error = tool
        .execute(&context(token), json!({}))
        .await
        .expect_err("cancelled turn must cancel the MCP call");
    assert!(matches!(error, crate::tool::error::ToolError::Cancelled));
}

#[tokio::test]
async fn enforces_the_shared_tool_output_limit() {
    let caller = Arc::new(RecordingCaller {
        calls: Mutex::new(Vec::new()),
        result: Mutex::new(Some(Ok(RemoteCallResult {
            value: json!({"content": "too large"}),
            is_error: false,
            error_message: None,
        }))),
    });
    let tool = adapt_tools("large", vec![remote_tool("result")], caller)
        .expect("valid MCP tool")
        .remove(0);
    let context = context(CancellationToken::new()).with_max_output_bytes(1);

    let error = tool
        .execute(&context, json!({}))
        .await
        .expect_err("oversized MCP output must be rejected");
    assert!(matches!(
        error,
        crate::tool::error::ToolError::OutputTooLarge { limit: 1 }
    ));
}

#[test]
fn rejects_names_that_collide_after_provider_safe_normalization() {
    let caller = Arc::new(RecordingCaller {
        calls: Mutex::new(Vec::new()),
        result: Mutex::new(None),
    });
    let error = match adapt_tools(
        "server",
        vec![remote_tool("same/name"), remote_tool("same_name")],
        caller,
    ) {
        Ok(_) => panic!("normalized collisions must be rejected"),
        Err(error) => error,
    };
    assert!(matches!(error, McpError::ToolNameCollision { .. }));
}
