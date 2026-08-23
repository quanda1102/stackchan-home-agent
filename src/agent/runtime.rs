use std::pin::Pin;
use std::sync::Arc;
use std::time::Instant;

use async_stream::try_stream;
use futures_core::Stream;
use futures_util::StreamExt;
use serde_json::Value;
use serde_json::json;
use thiserror::Error;
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use crate::model::{
    CoreToolCall, CoreUsage, FinishReason, GenerationOptions, Model, ModelError, ModelEvent,
    ModelRequest, ToolCallId, ToolName,
};
use crate::msg::{ContentBlock, Message, MessageError, Role};
use crate::observability::SERVICE_NAME;
use crate::tool::output::ToolOutput;
use crate::tool::{ToolContext, ToolRouter};

use super::{
    AgentMiddleware, AgentSession, AllowAllTools, InterruptedToolExecution, InterruptedToolStatus,
    InterruptedTurn, InterruptionPhase, MemoryPolicy, ToolPermission, ToolPermissionDecision,
    ToolPermissionError, ToolPermissionRequest,
};

const DEFAULT_MAX_STEPS: usize = 20;
const FINALIZE_ANSWER_TOOL: &str = "finalize_answer";

/// Stateful ReAct runtime. A session owns history while this type owns shared,
/// immutable dependencies that can serve many sessions.
pub struct Agent {
    name: String,
    model: Arc<dyn Model>,
    tools: Arc<ToolRouter>,
    system_prompt: String,
    max_steps: usize,
    memory_policy: MemoryPolicy,
    generation_options: GenerationOptions,
    stream_final_answer: bool,
    permission: Arc<dyn ToolPermission>,
    middleware: Vec<Arc<dyn AgentMiddleware>>,
}

impl Agent {
    /// Creates an agent with a fresh session created by [`Self::new_session`].
    pub fn new(
        name: impl Into<String>,
        system_prompt: impl Into<String>,
        model: Arc<dyn Model>,
        tools: Arc<ToolRouter>,
    ) -> Self {
        Self {
            name: name.into(),
            model,
            tools,
            system_prompt: system_prompt.into(),
            max_steps: DEFAULT_MAX_STEPS,
            memory_policy: MemoryPolicy::default(),
            generation_options: GenerationOptions::default(),
            stream_final_answer: false,
            permission: Arc::new(AllowAllTools),
            middleware: Vec::new(),
        }
    }

    /// Limits one ReAct turn to a finite number of model/tool iterations.
    #[must_use]
    pub fn with_max_steps(mut self, max_steps: usize) -> Self {
        self.max_steps = max_steps;
        self
    }

    /// Sets the completed-turn retention policy for new sessions.
    #[must_use]
    pub fn with_memory_policy(mut self, memory_policy: MemoryPolicy) -> Self {
        self.memory_policy = memory_policy;
        self
    }

    /// Sets provider-neutral generation options for every ReAct step.
    #[must_use]
    pub fn with_generation_options(mut self, options: GenerationOptions) -> Self {
        self.generation_options = options;
        self
    }

    /// Adds a terminal planning tool followed by a tools-disabled final stream.
    #[must_use]
    pub fn with_final_answer_streaming(mut self, enabled: bool) -> Self {
        self.stream_final_answer = enabled;
        self
    }

    /// Installs an async tool permission or human-in-the-loop handler.
    #[must_use]
    pub fn with_tool_permission(mut self, permission: Arc<dyn ToolPermission>) -> Self {
        self.permission = permission;
        self
    }

    /// Adds a non-mutating lifecycle observer for tracing or metrics.
    #[must_use]
    pub fn with_middleware(mut self, middleware: Arc<dyn AgentMiddleware>) -> Self {
        self.middleware.push(middleware);
        self
    }

    /// Returns the agent display name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Starts isolated in-memory conversation state.
    pub fn new_session(&self) -> Result<AgentSession, AgentError> {
        let system =
            Message::text(Role::System, &self.system_prompt).map_err(AgentError::Message)?;
        Ok(AgentSession::new(system, self.memory_policy))
    }

    /// Runs one turn by collecting the canonical streaming event loop.
    pub async fn run_turn(
        &self,
        session: &mut AgentSession,
        context: &ToolContext,
        user_input: impl Into<String> + Send,
    ) -> Result<AgentTurnResult, AgentError> {
        let mut events = self.run_turn_stream(session, context, user_input);
        let mut completed = None;
        while let Some(event) = events.next().await {
            if let AgentEvent::Completed(result) = event? {
                completed = Some(result);
            }
        }
        completed.ok_or(AgentError::MissingCompletionEvent)
    }

    /// Streams one atomic ReAct turn. Session history is committed immediately
    /// before the terminal [`AgentEvent::Completed`] event and is unchanged on
    /// every error or cancellation path.
    pub fn run_turn_stream<'a>(
        &'a self,
        session: &'a mut AgentSession,
        context: &'a ToolContext,
        user_input: impl Into<String> + Send + 'a,
    ) -> AgentEventStream<'a> {
        let user_input = user_input.into();
        let stream = try_stream! {
            let mut history = session.history().to_vec();
            let user_message = Message::text(Role::User, user_input).map_err(AgentError::Message)?;
            history.push(user_message.clone());
            let mut turn = TurnTransaction::new(
                session,
                user_message.clone(),
                context.cancellation_token.clone(),
            );
            let mut executions = Vec::new();
            let mut last_usage = None;
            yield AgentEvent::Started { user_message };

            for step in 1..=self.max_steps {
                ensure_not_cancelled(context)?;
                turn.set_phase(InterruptionPhase::Planning);
                let mut definitions = self.tools.definitions();
                if self.stream_final_answer {
                    definitions.push(finalize_answer_definition()?);
                }
                let request = ModelRequest::new(history.clone())
                    .map_err(|error| AgentError::ModelProtocol(error.to_string()))?
                    .with_tools(definitions)
                    .with_options(self.generation_options.clone());
                let model_started = Instant::now();
                tracing::debug!(
                    service = SERVICE_NAME,
                    component = "agent.react",
                    event = "agent.model_step_started",
                    outcome = "started",
                    session_id = turn.session_id().as_str(),
                    agent_name = %self.name,
                    step,
                    history_messages = history.len(),
                    tool_count = request.tools.len(),
                    "ReAct model step started"
                );
                let mut model_stream = self.model.stream(request).await.map_err(AgentError::Model)?;
                let mut text = String::new();
                let mut thinking = String::new();
                let mut calls = Vec::new();
                let mut finish_reason = None;

                while let Some(event) = model_stream.next().await {
                    ensure_not_cancelled(context)?;
                    match event.map_err(AgentError::Model)? {
                        ModelEvent::TextDelta(delta) => {
                            text.push_str(&delta);
                            yield AgentEvent::TextDelta { step, delta };
                        }
                        ModelEvent::ThinkingDelta(delta) => {
                            thinking.push_str(&delta);
                            yield AgentEvent::ThinkingDelta { step, delta };
                        }
                        ModelEvent::ToolCallDelta { index, id, name, arguments_delta } => {
                            yield AgentEvent::ToolCallDelta { step, index, id, name, arguments_delta };
                        }
                        ModelEvent::ToolCallComplete(call) => {
                            yield AgentEvent::ToolRequested { step, call: call.clone() };
                            calls.push(call);
                        }
                        ModelEvent::Usage(usage) => {
                            last_usage = Some(usage);
                            yield AgentEvent::Usage { step, usage };
                        }
                        ModelEvent::Finished(reason) => finish_reason = Some(reason),
                    }
                }

                let assistant = assistant_message(&text, &thinking, &calls)?;
                tracing::debug!(
                    service = SERVICE_NAME,
                    component = "agent.react",
                    event = "agent.model_step_completed",
                    outcome = "ok",
                    session_id = turn.session_id().as_str(),
                    agent_name = %self.name,
                    step,
                    output_chars = text.chars().count(),
                    thinking_chars = thinking.chars().count(),
                    tool_call_count = calls.len(),
                    duration_ms = model_started.elapsed().as_millis() as u64,
                    "ReAct model step completed"
                );
                history.push(assistant.clone());
                let reason = finish_reason.unwrap_or({
                    if calls.is_empty() { FinishReason::Stop } else { FinishReason::ToolCalls }
                });

                let finalizer_calls = calls
                    .iter()
                    .filter(|call| call.name.as_str() == FINALIZE_ANSWER_TOOL)
                    .count();
                if finalizer_calls > 0 {
                    if !self.stream_final_answer || calls.len() != 1 {
                        Err(AgentError::InvalidFinalization)?;
                    }
                    let finalizer = &calls[0];
                    history.push(Message::tool_result(
                        finalizer.id.as_str(),
                        json!({"ready": true, "instruction": "Produce the final user-facing answer now."}),
                        false,
                    ).map_err(AgentError::Message)?);
                    let final_step = step + 1;
                    turn.set_phase(InterruptionPhase::FinalAnswer);
                    tracing::info!(
                        service = SERVICE_NAME,
                        component = "agent.react",
                        event = "agent.final_answer_started",
                        outcome = "started",
                        session_id = turn.session_id().as_str(),
                        agent_name = %self.name,
                        step = final_step,
                        "tools-disabled final answer started"
                    );
                    yield AgentEvent::FinalAnswerStarted { step: final_step };
                    let request = ModelRequest::new(history.clone())
                        .map_err(|error| AgentError::ModelProtocol(error.to_string()))?
                        .with_options(self.generation_options.clone());
                    let mut final_stream = self.model.stream(request).await.map_err(AgentError::Model)?;
                    let mut final_text = String::new();
                    let mut final_thinking = String::new();
                    let mut final_reason = None;
                    while let Some(event) = final_stream.next().await {
                        ensure_not_cancelled(context)?;
                        match event.map_err(AgentError::Model)? {
                            ModelEvent::TextDelta(delta) => {
                                final_text.push_str(&delta);
                                turn.record_final_delta(&delta);
                                yield AgentEvent::FinalTextDelta { step: final_step, delta };
                            }
                            ModelEvent::ThinkingDelta(delta) => {
                                final_thinking.push_str(&delta);
                                yield AgentEvent::ThinkingDelta { step: final_step, delta };
                            }
                            ModelEvent::Usage(usage) => {
                                last_usage = Some(usage);
                                yield AgentEvent::Usage { step: final_step, usage };
                            }
                            ModelEvent::Finished(reason) => final_reason = Some(reason),
                            ModelEvent::ToolCallDelta { .. } | ModelEvent::ToolCallComplete(_) => {
                                Err(AgentError::ToolCallDuringFinalAnswer)?;
                            }
                        }
                    }
                    let final_assistant = assistant_message(&final_text, &final_thinking, &[])?;
                    let final_answer = extract_text(&final_assistant)?;
                    history.push(final_assistant);
                    turn.commit(history);
                    let result = AgentTurnResult {
                        final_answer,
                        steps: final_step,
                        history: turn.history().to_vec(),
                        tool_executions: executions,
                        usage: last_usage,
                        finish_reason: final_reason.unwrap_or(FinishReason::Stop),
                    };
                    tracing::info!(
                        service = SERVICE_NAME,
                        component = "agent.react",
                        event = "agent.final_answer_completed",
                        outcome = "ok",
                        session_id = turn.session_id().as_str(),
                        agent_name = %self.name,
                        step = final_step,
                        output_chars = result.final_answer.chars().count(),
                        tool_execution_count = result.tool_executions.len(),
                        "tools-disabled final answer completed"
                    );
                    yield AgentEvent::Completed(result);
                    return;
                }

                if calls.is_empty() {
                    let final_answer = extract_text(&assistant)?;
                    turn.commit(history);
                    let committed_history = turn.history().to_vec();
                    let result = AgentTurnResult {
                        final_answer,
                        steps: step,
                        history: committed_history,
                        tool_executions: executions,
                        usage: last_usage,
                        finish_reason: reason,
                    };
                    yield AgentEvent::Completed(result);
                    return;
                }

                for call in calls {
                    turn.set_phase(InterruptionPhase::ToolExecution);
                    ensure_not_cancelled(context)?;
                    let permission_request = ToolPermissionRequest {
                        session_id: turn.session_id().clone(),
                        step,
                        call: call.clone(),
                    };
                    yield AgentEvent::PermissionRequested {
                        request: permission_request.clone(),
                    };
                    let decision = tokio::select! {
                        _ = context.cancellation_token.cancelled() => {
                            Err(AgentError::Cancelled)
                        }
                        result = self.permission.authorize(&permission_request) => {
                            result.map_err(AgentError::Permission)
                        }
                    }?;
                    yield AgentEvent::PermissionResolved {
                        request: permission_request,
                        decision: decision.clone(),
                    };

                    let execution = match decision {
                        ToolPermissionDecision::Allow => {
                            turn.record_tool_started(&call);
                            yield AgentEvent::ToolStarted {
                                step,
                                tool_call_id: call.id.clone(),
                                tool_name: call.name.clone(),
                            };
                            self.tools.execute_safe(context, &call).await
                        }
                        ToolPermissionDecision::Deny { reason } => {
                            crate::tool::router::ToolExecutionResult {
                                tool_call_id: call.id.as_str().to_owned(),
                                tool_name: call.name.as_str().to_owned(),
                                output: ToolOutput::failure(format!("tool call denied: {reason}")),
                            }
                        }
                    };
                    let output = serde_json::to_value(&execution.output)
                        .map_err(|error| AgentError::ToolOutput(error.to_string()))?;
                    history.push(Message::tool_result(
                        execution.tool_call_id.clone(),
                        output.clone(),
                        !execution.output.success,
                    ).map_err(AgentError::Message)?);
                    let execution = AgentToolExecution {
                        step,
                        tool_call_id: execution.tool_call_id,
                        tool_name: execution.tool_name,
                        output,
                    };
                    turn.record_tool_completed(&execution);
                    executions.push(execution.clone());
                    yield AgentEvent::ToolFinished { execution };
                }
            }
            Err(AgentError::MaxStepsExceeded(self.max_steps))?;
        };
        let middleware = &self.middleware;
        Box::pin(stream.map(move |item| {
            for observer in middleware {
                match &item {
                    Ok(event) => observer.on_event(event),
                    Err(error) => observer.on_error(error),
                }
            }
            item
        }))
    }
}

/// Borrowing event stream for one running agent turn.
pub type AgentEventStream<'a> =
    Pin<Box<dyn Stream<Item = Result<AgentEvent, AgentError>> + Send + 'a>>;

/// Provider-neutral lifecycle events consumed by CLI, voice, and observability adapters.
#[derive(Debug, Clone)]
pub enum AgentEvent {
    Started {
        user_message: Message,
    },
    TextDelta {
        step: usize,
        delta: String,
    },
    FinalAnswerStarted {
        step: usize,
    },
    FinalTextDelta {
        step: usize,
        delta: String,
    },
    ThinkingDelta {
        step: usize,
        delta: String,
    },
    ToolCallDelta {
        step: usize,
        index: usize,
        id: Option<ToolCallId>,
        name: Option<ToolName>,
        arguments_delta: String,
    },
    ToolRequested {
        step: usize,
        call: CoreToolCall,
    },
    PermissionRequested {
        request: ToolPermissionRequest,
    },
    PermissionResolved {
        request: ToolPermissionRequest,
        decision: ToolPermissionDecision,
    },
    ToolStarted {
        step: usize,
        tool_call_id: ToolCallId,
        tool_name: ToolName,
    },
    ToolFinished {
        execution: AgentToolExecution,
    },
    Usage {
        step: usize,
        usage: CoreUsage,
    },
    Completed(AgentTurnResult),
}

/// Successful output of one atomic ReAct turn.
#[derive(Debug, Clone)]
pub struct AgentTurnResult {
    pub final_answer: String,
    pub steps: usize,
    pub history: Vec<Message>,
    pub tool_executions: Vec<AgentToolExecution>,
    pub usage: Option<CoreUsage>,
    pub finish_reason: FinishReason,
}

/// One tool execution recorded during a ReAct turn.
#[derive(Debug, Clone)]
pub struct AgentToolExecution {
    pub step: usize,
    pub tool_call_id: String,
    pub tool_name: String,
    pub output: Value,
}

/// Failures that prevent a turn from being committed to session memory.
#[derive(Debug, Error)]
pub enum AgentError {
    #[error("model failed: {0}")]
    Model(#[from] ModelError),
    #[error("message is invalid: {0}")]
    Message(#[from] MessageError),
    #[error("model protocol violation: {0}")]
    ModelProtocol(String),
    #[error("failed to serialize tool output: {0}")]
    ToolOutput(String),
    #[error("agent turn was cancelled")]
    Cancelled,
    #[error("agent exceeded maximum number of steps: {0}")]
    MaxStepsExceeded(usize),
    #[error("model returned no final text and no tool calls")]
    EmptyAssistantResponse,
    #[error("agent stream ended without a completion event")]
    MissingCompletionEvent,
    #[error("finalize_answer must be the only tool call in its planning step")]
    InvalidFinalization,
    #[error("model attempted a tool call during the tools-disabled final answer")]
    ToolCallDuringFinalAnswer,
    #[error(transparent)]
    Permission(#[from] ToolPermissionError),
}

fn finalize_answer_definition() -> Result<crate::model::ModelToolDefinition, AgentError> {
    crate::model::ModelToolDefinition::new(
        FINALIZE_ANSWER_TOOL,
        "Call this as the only tool when all information gathering and other tool calls are complete. The runtime will then open a tools-disabled stream for the final user-facing answer.",
        json!({"type": "object", "properties": {}, "additionalProperties": false}),
    )
    .map_err(|error| AgentError::ModelProtocol(error.to_string()))
}

struct TurnTransaction<'a> {
    id: String,
    session: &'a mut AgentSession,
    user_message: Message,
    phase: InterruptionPhase,
    emitted_final_chars: usize,
    tool_executions: Vec<InterruptedToolExecution>,
    cancellation: CancellationToken,
    committed: bool,
}

impl<'a> TurnTransaction<'a> {
    fn new(
        session: &'a mut AgentSession,
        user_message: Message,
        cancellation: CancellationToken,
    ) -> Self {
        Self {
            id: Uuid::new_v4().to_string(),
            session,
            user_message,
            phase: InterruptionPhase::BeforeGeneration,
            emitted_final_chars: 0,
            tool_executions: Vec::new(),
            cancellation,
            committed: false,
        }
    }

    fn session_id(&self) -> &super::SessionId {
        self.session.id()
    }

    fn history(&self) -> &[Message] {
        self.session.history()
    }

    fn set_phase(&mut self, phase: InterruptionPhase) {
        self.phase = phase;
    }

    fn record_final_delta(&mut self, delta: &str) {
        self.emitted_final_chars = self
            .emitted_final_chars
            .saturating_add(delta.chars().count());
    }

    fn record_tool_started(&mut self, call: &CoreToolCall) {
        self.tool_executions.push(InterruptedToolExecution {
            tool_call_id: call.id.as_str().to_owned(),
            tool_name: call.name.as_str().to_owned(),
            status: InterruptedToolStatus::OutcomeUnknown,
            output: None,
        });
    }

    fn record_tool_completed(&mut self, execution: &AgentToolExecution) {
        if let Some(record) = self
            .tool_executions
            .iter_mut()
            .find(|record| record.tool_call_id == execution.tool_call_id)
        {
            record.status = InterruptedToolStatus::Completed;
            record.output = Some(execution.output.clone());
            return;
        }
        self.tool_executions.push(InterruptedToolExecution {
            tool_call_id: execution.tool_call_id.clone(),
            tool_name: execution.tool_name.clone(),
            status: InterruptedToolStatus::Completed,
            output: Some(execution.output.clone()),
        });
    }

    fn commit(&mut self, history: Vec<Message>) {
        self.session.commit(history);
        self.committed = true;
    }
}

impl Drop for TurnTransaction<'_> {
    fn drop(&mut self) {
        if self.committed || !self.cancellation.is_cancelled() {
            return;
        }
        let interruption = InterruptedTurn {
            id: self.id.clone(),
            user_message: self.user_message.clone(),
            phase: self.phase,
            emitted_final_chars: self.emitted_final_chars,
            tool_executions: self.tool_executions.clone(),
        };
        self.session.record_interruption(interruption);
        tracing::info!(
            service = SERVICE_NAME,
            component = "agent.memory",
            event = "agent.turn_interruption_recorded",
            outcome = "ok",
            session_id = self.session.id().as_str(),
            turn_id = %self.id,
            phase = ?self.phase,
            emitted_final_chars = self.emitted_final_chars,
            completed_tool_count = self.tool_executions.len(),
            "cancelled turn recorded in session memory"
        );
    }
}

fn ensure_not_cancelled(context: &ToolContext) -> Result<(), AgentError> {
    if context.cancellation_token.is_cancelled() {
        return Err(AgentError::Cancelled);
    }
    Ok(())
}

fn assistant_message(
    text: &str,
    thinking: &str,
    calls: &[CoreToolCall],
) -> Result<Message, AgentError> {
    let mut content = Vec::new();
    if !thinking.is_empty() {
        content.push(ContentBlock::Thinking {
            thinking: thinking.into(),
        });
    }
    if !text.is_empty() {
        content.push(ContentBlock::Text { text: text.into() });
    }
    content.extend(calls.iter().map(|call| ContentBlock::ToolCall {
        id: call.id.as_str().into(),
        name: call.name.as_str().into(),
        arguments: call.arguments.clone(),
    }));
    Message::new(Role::Assistant, content).map_err(AgentError::Message)
}

fn extract_text(message: &Message) -> Result<String, AgentError> {
    let text = message
        .content
        .iter()
        .filter_map(|block| match block {
            ContentBlock::Text { text } => Some(text.as_str()),
            _ => None,
        })
        .collect::<String>();
    if text.trim().is_empty() {
        return Err(AgentError::EmptyAssistantResponse);
    }
    Ok(text)
}

#[cfg(test)]
mod tests;
