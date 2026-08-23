use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use futures_util::{StreamExt, stream};
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;

use crate::model::{
    CoreToolCall, FinishReason, Model, ModelError, ModelEvent, ModelRequest, ModelResponse,
    ModelStream,
};
use crate::tool::definition::ToolDefinition;
use crate::tool::error::ToolResult;
use crate::tool::output::ToolOutput;
use crate::tool::{Tool, ToolContext, ToolRegistry, ToolRouter};

use super::{Agent, AgentError, AgentEvent, FINALIZE_ANSWER_TOOL};
use crate::agent::{
    AgentMiddleware, InterruptedToolStatus, InterruptionPhase, ToolPermission,
    ToolPermissionDecision, ToolPermissionError, ToolPermissionRequest,
};
use crate::msg::{ContentBlock, Role};

struct MockModel {
    streams: Mutex<VecDeque<Vec<Result<ModelEvent, ModelError>>>>,
}

impl MockModel {
    fn new(streams: Vec<Vec<Result<ModelEvent, ModelError>>>) -> Self {
        Self {
            streams: Mutex::new(streams.into()),
        }
    }
}

#[async_trait]
impl Model for MockModel {
    async fn complete(&self, _request: ModelRequest) -> Result<ModelResponse, ModelError> {
        Err(ModelError::Protocol {
            message: "streaming tests do not call complete".into(),
        })
    }

    async fn stream(&self, _request: ModelRequest) -> Result<ModelStream, ModelError> {
        let events = self
            .streams
            .lock()
            .map_err(|error| ModelError::Protocol {
                message: error.to_string(),
            })?
            .pop_front()
            .ok_or_else(|| ModelError::Protocol {
                message: "mock has no stream remaining".into(),
            })?;
        Ok(stream::iter(events).boxed())
    }
}

struct EchoTool;

struct CancelAfterSuccessTool;

struct NeverCompletesTool;

struct DenyAllTools;

#[async_trait]
impl ToolPermission for DenyAllTools {
    async fn authorize(
        &self,
        _request: &ToolPermissionRequest,
    ) -> Result<ToolPermissionDecision, ToolPermissionError> {
        Ok(ToolPermissionDecision::Deny {
            reason: "test policy".into(),
        })
    }
}

struct FailingPermission;

#[derive(Default)]
struct RecordingMiddleware {
    events: AtomicUsize,
    errors: AtomicUsize,
}

impl AgentMiddleware for RecordingMiddleware {
    fn on_event(&self, _event: &AgentEvent) {
        self.events.fetch_add(1, Ordering::Relaxed);
    }

    fn on_error(&self, _error: &AgentError) {
        self.errors.fetch_add(1, Ordering::Relaxed);
    }
}

#[async_trait]
impl ToolPermission for FailingPermission {
    async fn authorize(
        &self,
        _request: &ToolPermissionRequest,
    ) -> Result<ToolPermissionDecision, ToolPermissionError> {
        Err(ToolPermissionError::Handler("offline".into()))
    }
}

#[async_trait]
impl Tool for EchoTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition::new(
            "echo",
            "Returns its input",
            json!({
                "type": "object",
                "properties": { "value": { "type": "string" } },
                "required": ["value"]
            }),
        )
        .expect("echo has a static object schema")
    }

    async fn execute(&self, _context: &ToolContext, arguments: Value) -> ToolResult<ToolOutput> {
        Ok(ToolOutput::success(arguments))
    }
}

#[async_trait]
impl Tool for CancelAfterSuccessTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition::new(
            "cancel_after_success",
            "Completes a side effect, then cancels its turn",
            json!({"type": "object", "properties": {}}),
        )
        .expect("cancellation tool has a static object schema")
    }

    async fn execute(&self, context: &ToolContext, _arguments: Value) -> ToolResult<ToolOutput> {
        context.cancellation_token.cancel();
        Ok(ToolOutput::success(json!({"side_effect": "completed"})))
    }
}

#[async_trait]
impl Tool for NeverCompletesTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition::new(
            "never_completes",
            "Represents an in-flight side effect",
            json!({"type": "object", "properties": {}}),
        )
        .expect("blocking tool has a static object schema")
    }

    async fn execute(&self, _context: &ToolContext, _arguments: Value) -> ToolResult<ToolOutput> {
        std::future::pending().await
    }
}

fn context(token: CancellationToken) -> ToolContext {
    ToolContext::new(
        std::env::current_dir().expect("test process has a current directory"),
        token,
    )
    .expect("workspace root exists")
}

fn agent(streams: Vec<Vec<Result<ModelEvent, ModelError>>>, registry: ToolRegistry) -> Agent {
    Agent::new(
        "test-agent",
        "You are a test agent.",
        Arc::new(MockModel::new(streams)),
        Arc::new(ToolRouter::new(Arc::new(registry))),
    )
}

#[tokio::test]
async fn streams_text_and_commits_only_on_completion() {
    let agent = agent(
        vec![vec![
            Ok(ModelEvent::TextDelta("hel".into())),
            Ok(ModelEvent::TextDelta("lo".into())),
            Ok(ModelEvent::Finished(FinishReason::Stop)),
        ]],
        ToolRegistry::new(),
    );
    let mut session = agent.new_session().expect("session is valid");
    let context = context(CancellationToken::new());
    let mut events = agent.run_turn_stream(&mut session, &context, "hi");
    let mut text_deltas = Vec::new();
    let mut completed = false;
    while let Some(event) = events.next().await {
        match event.expect("turn succeeds") {
            AgentEvent::TextDelta { delta, .. } => text_deltas.push(delta),
            AgentEvent::Completed(result) => {
                completed = true;
                assert_eq!(result.final_answer, "hello");
            }
            _ => {}
        }
    }
    drop(events);
    assert_eq!(text_deltas, ["hel", "lo"]);
    assert!(completed);
    assert_eq!(session.history().len(), 3);
}

#[tokio::test]
async fn executes_tool_then_continues_to_final_answer() {
    let call = CoreToolCall::new("call_1", "echo", json!({ "value": "hello" }))
        .expect("tool call is valid");
    let mut registry = ToolRegistry::new();
    registry
        .register(EchoTool)
        .expect("tool registration succeeds");
    let agent = agent(
        vec![
            vec![
                Ok(ModelEvent::ToolCallComplete(call)),
                Ok(ModelEvent::Finished(FinishReason::ToolCalls)),
            ],
            vec![
                Ok(ModelEvent::TextDelta("done".into())),
                Ok(ModelEvent::Finished(FinishReason::Stop)),
            ],
        ],
        registry,
    );
    let mut session = agent.new_session().expect("session is valid");
    let result = agent
        .run_turn(&mut session, &context(CancellationToken::new()), "echo")
        .await
        .expect("turn succeeds");

    assert_eq!(result.final_answer, "done");
    assert_eq!(result.steps, 2);
    assert_eq!(result.tool_executions.len(), 1);
    assert_eq!(session.history().len(), 5);
}

#[tokio::test]
async fn separates_candidate_text_from_tools_disabled_final_deltas() {
    let finalize = CoreToolCall::new("final_1", FINALIZE_ANSWER_TOOL, json!({}))
        .expect("finalizer call is valid");
    let echo =
        CoreToolCall::new("call_1", "echo", json!({"value": "fact"})).expect("echo call is valid");
    let mut registry = ToolRegistry::new();
    registry
        .register(EchoTool)
        .expect("tool registration succeeds");
    let agent = agent(
        vec![
            vec![
                Ok(ModelEvent::ToolCallComplete(echo)),
                Ok(ModelEvent::Finished(FinishReason::ToolCalls)),
            ],
            vec![
                Ok(ModelEvent::TextDelta("candidate text".into())),
                Ok(ModelEvent::ToolCallComplete(finalize)),
                Ok(ModelEvent::Finished(FinishReason::ToolCalls)),
            ],
            vec![
                Ok(ModelEvent::TextDelta("[happy] Final ".into())),
                Ok(ModelEvent::TextDelta("answer.".into())),
                Ok(ModelEvent::Finished(FinishReason::Stop)),
            ],
        ],
        registry,
    )
    .with_final_answer_streaming(true);
    let mut session = agent.new_session().expect("session is valid");
    let context = context(CancellationToken::new());
    let mut events = agent.run_turn_stream(&mut session, &context, "answer me");
    let mut candidate = String::new();
    let mut final_text = String::new();
    let mut final_started = false;
    while let Some(event) = events.next().await {
        match event.expect("turn succeeds") {
            AgentEvent::TextDelta { delta, .. } => candidate.push_str(&delta),
            AgentEvent::FinalAnswerStarted { .. } => final_started = true,
            AgentEvent::FinalTextDelta { delta, .. } => final_text.push_str(&delta),
            AgentEvent::Completed(result) => {
                assert_eq!(result.final_answer, "[happy] Final answer.");
                assert_eq!(result.steps, 3);
                assert_eq!(result.tool_executions.len(), 1);
            }
            _ => {}
        }
    }
    drop(events);
    assert_eq!(candidate, "candidate text");
    assert_eq!(final_text, "[happy] Final answer.");
    assert!(final_started);
    assert_eq!(session.history().len(), 7);
}

#[tokio::test]
async fn rejects_tool_calls_from_the_final_answer_stream_and_rolls_back() {
    let finalize = CoreToolCall::new("final_1", FINALIZE_ANSWER_TOOL, json!({}))
        .expect("finalizer call is valid");
    let illegal = CoreToolCall::new("call_2", "late_tool", json!({}))
        .expect("late tool call is structurally valid");
    let agent = agent(
        vec![
            vec![
                Ok(ModelEvent::ToolCallComplete(finalize)),
                Ok(ModelEvent::Finished(FinishReason::ToolCalls)),
            ],
            vec![
                Ok(ModelEvent::TextDelta("must not commit".into())),
                Ok(ModelEvent::ToolCallComplete(illegal)),
            ],
        ],
        ToolRegistry::new(),
    )
    .with_final_answer_streaming(true);
    let mut session = agent.new_session().expect("session is valid");
    let error = agent
        .run_turn(
            &mut session,
            &context(CancellationToken::new()),
            "answer me",
        )
        .await
        .expect_err("final stream tool call must fail");
    assert!(matches!(error, AgentError::ToolCallDuringFinalAnswer));
    assert_eq!(session.history().len(), 1);
}

#[tokio::test]
async fn unknown_tool_becomes_a_tool_result() {
    let call = CoreToolCall::new("call_1", "missing", json!({})).expect("tool call is valid");
    let agent = agent(
        vec![
            vec![
                Ok(ModelEvent::ToolCallComplete(call)),
                Ok(ModelEvent::Finished(FinishReason::ToolCalls)),
            ],
            vec![
                Ok(ModelEvent::TextDelta("recovered".into())),
                Ok(ModelEvent::Finished(FinishReason::Stop)),
            ],
        ],
        ToolRegistry::new(),
    );
    let mut session = agent.new_session().expect("session is valid");
    let result = agent
        .run_turn(
            &mut session,
            &context(CancellationToken::new()),
            "use missing tool",
        )
        .await
        .expect("tool failure is model-visible, not fatal");

    assert_eq!(result.final_answer, "recovered");
    assert_eq!(result.tool_executions[0].output["success"], false);
}

#[tokio::test]
async fn cancellation_preserves_user_input_and_records_an_interruption() {
    let agent = agent(Vec::new(), ToolRegistry::new());
    let mut session = agent.new_session().expect("session is valid");
    let token = CancellationToken::new();
    token.cancel();

    let error = agent
        .run_turn(&mut session, &context(token), "cancel me")
        .await
        .expect_err("cancelled turn fails");

    assert!(matches!(error, AgentError::Cancelled));
    assert_eq!(session.history().len(), 3);
    assert_eq!(session.history()[1].role, Role::User);
    assert!(matches!(
        &session.history()[1].content[0],
        ContentBlock::Text { text } if text == "cancel me"
    ));
    assert_eq!(session.history()[2].role, Role::System);
    assert_eq!(
        session.history()[2].name.as_deref(),
        Some("turn_interruption")
    );
    assert!(matches!(
        &session.history()[2].content[0],
        ContentBlock::Text { text } if text.contains("before generation started")
    ));
    assert_eq!(session.interrupted_turns().len(), 1);
    assert_eq!(
        session.interrupted_turns()[0].phase,
        InterruptionPhase::BeforeGeneration
    );
    assert_eq!(session.interrupted_turns()[0].emitted_final_chars, 0);
    assert!(session.interrupted_turns()[0].tool_executions.is_empty());
}

#[tokio::test]
async fn dropping_a_cancelled_planning_stream_discards_partial_assistant_text() {
    let agent = agent(
        vec![vec![Ok(ModelEvent::TextDelta(
            "private incomplete plan".into(),
        ))]],
        ToolRegistry::new(),
    );
    let mut session = agent.new_session().expect("session is valid");
    let token = CancellationToken::new();
    let context = context(token.clone());
    let mut events = agent.run_turn_stream(&mut session, &context, "remember my request");
    assert!(matches!(
        events.next().await,
        Some(Ok(AgentEvent::Started { .. }))
    ));
    assert!(matches!(
        events.next().await,
        Some(Ok(AgentEvent::TextDelta { .. }))
    ));

    token.cancel();
    drop(events);

    assert_eq!(session.interrupted_turns().len(), 1);
    assert_eq!(
        session.interrupted_turns()[0].phase,
        InterruptionPhase::Planning
    );
    assert!(session.history().iter().all(|message| {
        message.content.iter().all(|block| {
            !matches!(block, ContentBlock::Text { text } if text.contains("private incomplete"))
        })
    }));
}

#[tokio::test]
async fn cancellation_after_a_completed_tool_journals_its_possible_side_effect() {
    let call = CoreToolCall::new("side_effect_1", "cancel_after_success", json!({}))
        .expect("tool call is valid");
    let mut registry = ToolRegistry::new();
    registry
        .register(CancelAfterSuccessTool)
        .expect("tool registration succeeds");
    let agent = agent(
        vec![vec![
            Ok(ModelEvent::ToolCallComplete(call)),
            Ok(ModelEvent::Finished(FinishReason::ToolCalls)),
        ]],
        registry,
    );
    let mut session = agent.new_session().expect("session is valid");

    let error = agent
        .run_turn(
            &mut session,
            &context(CancellationToken::new()),
            "perform a side effect",
        )
        .await
        .expect_err("tool cancels the surrounding turn");

    assert!(matches!(error, AgentError::Cancelled));
    let interruption = &session.interrupted_turns()[0];
    assert_eq!(interruption.phase, InterruptionPhase::ToolExecution);
    assert_eq!(interruption.tool_executions.len(), 1);
    assert_eq!(
        interruption.tool_executions[0].tool_name,
        "cancel_after_success"
    );
    assert_eq!(
        interruption.tool_executions[0].status,
        InterruptedToolStatus::Completed
    );
    assert_eq!(
        interruption.tool_executions[0]
            .output
            .as_ref()
            .expect("completed tool retains output")["success"],
        true
    );
    assert!(matches!(
        &session.history()[2].content[0],
        ContentBlock::Text { text }
            if text.contains("external side effects may have occurred")
    ));
}

#[tokio::test]
async fn dropping_an_in_flight_tool_records_an_unknown_outcome() {
    let call =
        CoreToolCall::new("in_flight_1", "never_completes", json!({})).expect("tool call is valid");
    let mut registry = ToolRegistry::new();
    registry
        .register(NeverCompletesTool)
        .expect("tool registration succeeds");
    let agent = agent(
        vec![vec![
            Ok(ModelEvent::ToolCallComplete(call)),
            Ok(ModelEvent::Finished(FinishReason::ToolCalls)),
        ]],
        registry,
    );
    let mut session = agent.new_session().expect("session is valid");
    let token = CancellationToken::new();
    let context = context(token.clone());
    let mut events = agent.run_turn_stream(&mut session, &context, "start side effect");
    loop {
        let event = events
            .next()
            .await
            .expect("tool start is emitted")
            .expect("turn has not failed yet");
        if matches!(event, AgentEvent::ToolStarted { .. }) {
            break;
        }
    }

    token.cancel();
    drop(events);

    let execution = &session.interrupted_turns()[0].tool_executions[0];
    assert_eq!(execution.status, InterruptedToolStatus::OutcomeUnknown);
    assert!(execution.output.is_none());
    assert!(matches!(
        &session.history()[2].content[0],
        ContentBlock::Text { text } if text.contains("outcome unknown")
    ));
}

#[tokio::test]
async fn dropping_a_cancelled_final_stream_marks_partial_delivery_without_committing_it() {
    let finalize = CoreToolCall::new("final_1", FINALIZE_ANSWER_TOOL, json!({}))
        .expect("finalizer call is valid");
    let agent = agent(
        vec![
            vec![
                Ok(ModelEvent::ToolCallComplete(finalize)),
                Ok(ModelEvent::Finished(FinishReason::ToolCalls)),
            ],
            vec![Ok(ModelEvent::TextDelta("partial final".into()))],
        ],
        ToolRegistry::new(),
    )
    .with_final_answer_streaming(true);
    let mut session = agent.new_session().expect("session is valid");
    let token = CancellationToken::new();
    let context = context(token.clone());
    let mut events = agent.run_turn_stream(&mut session, &context, "answer carefully");
    loop {
        let event = events
            .next()
            .await
            .expect("final delta is emitted")
            .expect("turn has not failed yet");
        if matches!(event, AgentEvent::FinalTextDelta { .. }) {
            break;
        }
    }

    token.cancel();
    drop(events);

    let interruption = &session.interrupted_turns()[0];
    assert_eq!(interruption.phase, InterruptionPhase::FinalAnswer);
    assert_eq!(interruption.emitted_final_chars, "partial final".len());
    assert!(session.history().iter().all(|message| {
        message
            .content
            .iter()
            .all(|block| !matches!(block, ContentBlock::Text { text } if text == "partial final"))
    }));
    assert!(matches!(
        &session.history()[2].content[0],
        ContentBlock::Text { text } if text.contains("may have been delivered")
    ));
}

#[tokio::test]
async fn max_steps_rolls_back_session_history() {
    let call = CoreToolCall::new("call_1", "missing", json!({})).expect("tool call is valid");
    let agent = agent(
        vec![vec![
            Ok(ModelEvent::ToolCallComplete(call)),
            Ok(ModelEvent::Finished(FinishReason::ToolCalls)),
        ]],
        ToolRegistry::new(),
    )
    .with_max_steps(1);
    let mut session = agent.new_session().expect("session is valid");

    let error = agent
        .run_turn(
            &mut session,
            &context(CancellationToken::new()),
            "loop forever",
        )
        .await
        .expect_err("turn must respect its step limit");

    assert!(matches!(error, AgentError::MaxStepsExceeded(1)));
    assert_eq!(session.history().len(), 1);
}

#[tokio::test]
async fn denied_tool_call_becomes_model_visible_result() {
    let call = CoreToolCall::new("call_1", "echo", json!({ "value": "blocked" }))
        .expect("tool call is valid");
    let mut registry = ToolRegistry::new();
    registry
        .register(EchoTool)
        .expect("tool registration succeeds");
    let agent = agent(
        vec![
            vec![
                Ok(ModelEvent::ToolCallComplete(call)),
                Ok(ModelEvent::Finished(FinishReason::ToolCalls)),
            ],
            vec![
                Ok(ModelEvent::TextDelta("permission handled".into())),
                Ok(ModelEvent::Finished(FinishReason::Stop)),
            ],
        ],
        registry,
    )
    .with_tool_permission(Arc::new(DenyAllTools));
    let mut session = agent.new_session().expect("session is valid");

    let result = agent
        .run_turn(&mut session, &context(CancellationToken::new()), "try tool")
        .await
        .expect("denial is returned to the model");

    assert_eq!(result.final_answer, "permission handled");
    assert_eq!(result.tool_executions[0].output["success"], false);
    assert!(
        result.tool_executions[0].output["error"]
            .as_str()
            .is_some_and(|error| error.contains("test policy"))
    );
}

#[tokio::test]
async fn permission_handler_failure_rolls_back_history() {
    let call = CoreToolCall::new("call_1", "echo", json!({ "value": "hello" }))
        .expect("tool call is valid");
    let agent = agent(
        vec![vec![
            Ok(ModelEvent::ToolCallComplete(call)),
            Ok(ModelEvent::Finished(FinishReason::ToolCalls)),
        ]],
        ToolRegistry::new(),
    )
    .with_tool_permission(Arc::new(FailingPermission));
    let mut session = agent.new_session().expect("session is valid");

    let error = agent
        .run_turn(&mut session, &context(CancellationToken::new()), "try tool")
        .await
        .expect_err("handler failure aborts the turn");

    assert!(matches!(error, AgentError::Permission(_)));
    assert_eq!(session.history().len(), 1);
}

#[tokio::test]
async fn middleware_observes_events_and_terminal_errors() {
    let recorder = Arc::new(RecordingMiddleware::default());
    let agent = agent(Vec::new(), ToolRegistry::new()).with_middleware(recorder.clone());
    let mut session = agent.new_session().expect("session is valid");
    let token = CancellationToken::new();
    token.cancel();

    let error = agent
        .run_turn(&mut session, &context(token), "cancel me")
        .await
        .expect_err("cancelled turn fails");

    assert!(matches!(error, AgentError::Cancelled));
    assert_eq!(recorder.events.load(Ordering::Relaxed), 1);
    assert_eq!(recorder.errors.load(Ordering::Relaxed), 1);
}
