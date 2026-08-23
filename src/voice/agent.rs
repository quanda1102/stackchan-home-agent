use std::{collections::HashMap, sync::Arc};

use async_trait::async_trait;
use futures_util::StreamExt;
use thiserror::Error;
use tokio::sync::{Mutex, RwLock, mpsc};
use tokio_util::sync::CancellationToken;

use crate::{
    agent::{Agent, AgentError, AgentEvent, AgentSession},
    tool::ToolContext,
    transport::xiaozhi::XiaozhiSessionId,
};

/// Voice-facing agent boundary with conversation state keyed by wire session.
#[async_trait]
pub trait VoiceAgent: Send + Sync {
    async fn connected(&self, session_id: &XiaozhiSessionId) -> Result<(), VoiceAgentError>;

    async fn stream_reply(
        &self,
        session_id: &XiaozhiSessionId,
        transcript: String,
        cancellation: CancellationToken,
        events: mpsc::Sender<VoiceAgentEvent>,
    ) -> Result<String, VoiceAgentError>;

    async fn disconnected(&self, session_id: &XiaozhiSessionId);
}

/// Deltas that are guaranteed to belong to a tools-disabled final response.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VoiceAgentEvent {
    FinalAnswerStarted,
    FinalTextDelta(String),
}

/// Bridges the core ReAct agent and its atomic memory into voice orchestration.
pub struct AgentVoiceBackend {
    agent: Arc<Agent>,
    tool_context: ToolContext,
    sessions: RwLock<HashMap<XiaozhiSessionId, Arc<Mutex<AgentSession>>>>,
}

impl AgentVoiceBackend {
    /// Creates a bridge. The context's cancellation token is replaced per turn.
    pub fn new(agent: Arc<Agent>, tool_context: ToolContext) -> Self {
        Self {
            agent,
            tool_context,
            sessions: RwLock::new(HashMap::new()),
        }
    }
}

#[async_trait]
impl VoiceAgent for AgentVoiceBackend {
    async fn connected(&self, session_id: &XiaozhiSessionId) -> Result<(), VoiceAgentError> {
        let session = self.agent.new_session().map_err(VoiceAgentError::Agent)?;
        self.sessions
            .write()
            .await
            .insert(session_id.clone(), Arc::new(Mutex::new(session)));
        Ok(())
    }

    async fn stream_reply(
        &self,
        session_id: &XiaozhiSessionId,
        transcript: String,
        cancellation: CancellationToken,
        events: mpsc::Sender<VoiceAgentEvent>,
    ) -> Result<String, VoiceAgentError> {
        let session = self
            .sessions
            .read()
            .await
            .get(session_id)
            .cloned()
            .ok_or_else(|| VoiceAgentError::UnknownSession(session_id.as_str().to_owned()))?;
        let context = self
            .tool_context
            .with_cancellation_token(cancellation.clone());
        let mut session = session.lock().await;
        let mut stream = self
            .agent
            .run_turn_stream(&mut session, &context, transcript);
        let mut final_started = false;
        let mut completed = None;
        loop {
            let event = tokio::select! {
                () = cancellation.cancelled() => return Err(VoiceAgentError::Cancelled),
                event = stream.next() => event,
            };
            let Some(event) = event else { break };
            match event.map_err(VoiceAgentError::Agent)? {
                AgentEvent::FinalAnswerStarted { .. } => {
                    final_started = true;
                    send_event(&events, VoiceAgentEvent::FinalAnswerStarted, &cancellation).await?;
                }
                AgentEvent::FinalTextDelta { delta, .. } => {
                    send_event(
                        &events,
                        VoiceAgentEvent::FinalTextDelta(delta),
                        &cancellation,
                    )
                    .await?;
                }
                AgentEvent::Completed(result) => completed = Some(result.final_answer),
                _ => {}
            }
        }
        let answer = completed.ok_or(VoiceAgentError::MissingCompletion)?;
        if !final_started {
            send_event(&events, VoiceAgentEvent::FinalAnswerStarted, &cancellation).await?;
            send_event(
                &events,
                VoiceAgentEvent::FinalTextDelta(answer.clone()),
                &cancellation,
            )
            .await?;
        }
        Ok(answer)
    }

    async fn disconnected(&self, session_id: &XiaozhiSessionId) {
        self.sessions.write().await.remove(session_id);
    }
}

/// Agent failure surfaced at the voice boundary.
#[derive(Debug, Error)]
pub enum VoiceAgentError {
    #[error("voice agent session {0:?} does not exist")]
    UnknownSession(String),
    #[error("voice agent turn was cancelled")]
    Cancelled,
    #[error("voice agent stream ended without a completion event")]
    MissingCompletion,
    #[error("voice final-answer consumer is closed")]
    EventConsumerClosed,
    #[error(transparent)]
    Agent(#[from] AgentError),
    #[error("voice agent backend failed: {0}")]
    Backend(String),
}

async fn send_event(
    events: &mpsc::Sender<VoiceAgentEvent>,
    event: VoiceAgentEvent,
    cancellation: &CancellationToken,
) -> Result<(), VoiceAgentError> {
    tokio::select! {
        () = cancellation.cancelled() => Err(VoiceAgentError::Cancelled),
        result = events.send(event) => result.map_err(|_| VoiceAgentError::EventConsumerClosed),
    }
}
