use std::collections::HashMap;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use thiserror::Error;
use tokio::sync::RwLock;
use uuid::Uuid;

use crate::msg::{ContentBlock, Message, Role};

const WARBLE_MAX_DIALOGUE_TURNS: usize = 8;

/// Stable identifier for an agent conversation.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct SessionId(String);

impl SessionId {
    /// Creates a unique session identifier.
    pub fn new() -> Self {
        Self(Uuid::new_v4().to_string())
    }

    /// Borrows the identifier string.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl Default for SessionId {
    fn default() -> Self {
        Self::new()
    }
}

/// Retention policy applied whenever a completed turn is committed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryPolicy {
    max_turns: usize,
}

impl MemoryPolicy {
    /// Creates a policy that retains the latest `max_turns` user-led turns.
    pub fn new(max_turns: usize) -> Result<Self, SessionError> {
        if max_turns == 0 {
            return Err(SessionError::ZeroMaxTurns);
        }
        Ok(Self { max_turns })
    }

    /// Returns the maximum retained user turns.
    pub fn max_turns(&self) -> usize {
        self.max_turns
    }
}

impl Default for MemoryPolicy {
    fn default() -> Self {
        Self {
            max_turns: WARBLE_MAX_DIALOGUE_TURNS,
        }
    }
}

/// Mutable, in-process view of one conversation.
#[derive(Debug, Clone)]
pub struct AgentSession {
    id: SessionId,
    revision: u64,
    history: Vec<Message>,
    interrupted_turns: Vec<InterruptedTurn>,
    policy: MemoryPolicy,
}

impl AgentSession {
    pub(crate) fn new(system_message: Message, policy: MemoryPolicy) -> Self {
        Self {
            id: SessionId::new(),
            revision: 0,
            history: vec![system_message],
            interrupted_turns: Vec::new(),
            policy,
        }
    }

    /// Restores a session from a persisted snapshot.
    pub fn from_snapshot(snapshot: SessionSnapshot) -> Result<Self, SessionError> {
        if snapshot.history.is_empty() {
            return Err(SessionError::EmptyHistory);
        }
        Ok(Self {
            id: snapshot.id,
            revision: snapshot.revision,
            history: snapshot.history,
            interrupted_turns: snapshot.interrupted_turns,
            policy: snapshot.policy,
        })
    }

    /// Returns this session's stable identifier.
    pub fn id(&self) -> &SessionId {
        &self.id
    }

    /// Returns the persistence revision used for optimistic concurrency.
    pub fn revision(&self) -> u64 {
        self.revision
    }

    /// Borrows committed conversation history.
    pub fn history(&self) -> &[Message] {
        &self.history
    }

    /// Returns structured records for turns that were cancelled before completion.
    pub fn interrupted_turns(&self) -> &[InterruptedTurn] {
        &self.interrupted_turns
    }

    /// Creates an owned persistence snapshot.
    pub fn snapshot(&self) -> SessionSnapshot {
        SessionSnapshot {
            id: self.id.clone(),
            revision: self.revision,
            history: self.history.clone(),
            interrupted_turns: self.interrupted_turns.clone(),
            policy: self.policy,
        }
    }

    pub(crate) fn commit(&mut self, history: Vec<Message>) {
        self.history = trim_history(history, self.policy.max_turns);
    }

    pub(crate) fn record_interruption(&mut self, interruption: InterruptedTurn) {
        if self
            .interrupted_turns
            .iter()
            .any(|existing| existing.id == interruption.id)
        {
            return;
        }
        let mut marker = Message {
            id: Uuid::new_v4().to_string(),
            role: Role::System,
            content: vec![ContentBlock::Text {
                text: interruption.context_marker(),
            }],
            name: Some("turn_interruption".into()),
            metadata: Default::default(),
        };
        marker
            .metadata
            .insert("event".into(), serde_json::json!("turn_interrupted"));
        marker
            .metadata
            .insert("turn_id".into(), serde_json::json!(interruption.id));
        marker
            .metadata
            .insert("phase".into(), serde_json::json!(interruption.phase));
        let mut history = self.history.clone();
        history.push(interruption.user_message.clone());
        history.push(marker);
        self.history = trim_history(history, self.policy.max_turns);
        self.interrupted_turns.push(interruption);
        let excess = self
            .interrupted_turns
            .len()
            .saturating_sub(self.policy.max_turns);
        if excess > 0 {
            self.interrupted_turns.drain(..excess);
        }
    }

    fn mark_persisted(&mut self, revision: u64) {
        self.revision = revision;
    }
}

/// Serializable state stored outside the running agent.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionSnapshot {
    pub id: SessionId,
    pub revision: u64,
    pub history: Vec<Message>,
    #[serde(default)]
    pub interrupted_turns: Vec<InterruptedTurn>,
    pub policy: MemoryPolicy,
}

/// Stage at which a user turn stopped before it could commit an answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InterruptionPhase {
    BeforeGeneration,
    Planning,
    ToolExecution,
    FinalAnswer,
}

/// A tool execution that completed before its surrounding turn was cancelled.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InterruptedToolExecution {
    pub tool_call_id: String,
    pub tool_name: String,
    pub status: InterruptedToolStatus,
    pub output: Option<serde_json::Value>,
}

/// What is known about a tool invocation when its surrounding turn is cancelled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InterruptedToolStatus {
    Completed,
    OutcomeUnknown,
}

/// Durable audit record for a cancelled turn.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InterruptedTurn {
    pub id: String,
    pub user_message: Message,
    pub phase: InterruptionPhase,
    pub emitted_final_chars: usize,
    pub tool_executions: Vec<InterruptedToolExecution>,
}

impl InterruptedTurn {
    fn context_marker(&self) -> String {
        let phase = match self.phase {
            InterruptionPhase::BeforeGeneration => "before generation started",
            InterruptionPhase::Planning => "during planning",
            InterruptionPhase::ToolExecution => "during tool execution",
            InterruptionPhase::FinalAnswer => "during the final answer",
        };
        let delivery = if self.emitted_final_chars > 0 {
            " A partial final response may have been delivered; do not assume it was complete."
        } else {
            " No complete assistant answer was produced."
        };
        let tools = if self.tool_executions.is_empty() {
            String::new()
        } else {
            let outcomes = self
                .tool_executions
                .iter()
                .map(|execution| {
                    let outcome = match execution.status {
                        InterruptedToolStatus::OutcomeUnknown => "outcome unknown",
                        InterruptedToolStatus::Completed
                            if execution
                                .output
                                .as_ref()
                                .and_then(|output| output["success"].as_bool())
                                == Some(true) =>
                        {
                            "ok"
                        }
                        InterruptedToolStatus::Completed => "error",
                    };
                    format!("{} ({outcome})", execution.tool_name)
                })
                .collect::<Vec<_>>()
                .join(", ");
            format!(
                " Completed tool executions before cancellation: {outcomes}. Their external side effects may have occurred."
            )
        };
        format!("The previous user turn was interrupted {phase}.{delivery}{tools}")
    }
}

/// Persistence boundary for conversation sessions.
#[async_trait]
pub trait SessionStore: Send + Sync {
    /// Loads the latest session version.
    async fn load(&self, id: &SessionId) -> Result<Option<AgentSession>, SessionStoreError>;

    /// Saves a session if its revision still matches the stored version.
    async fn save(&self, session: &mut AgentSession) -> Result<(), SessionStoreError>;

    /// Deletes a session and returns whether it existed.
    async fn delete(&self, id: &SessionId) -> Result<bool, SessionStoreError>;
}

/// Process-local session store used before a durable backend is configured.
#[derive(Debug, Default)]
pub struct InMemorySessionStore {
    sessions: RwLock<HashMap<SessionId, SessionSnapshot>>,
}

impl InMemorySessionStore {
    /// Creates an empty store.
    pub fn new() -> Self {
        Self::default()
    }
}

#[async_trait]
impl SessionStore for InMemorySessionStore {
    async fn load(&self, id: &SessionId) -> Result<Option<AgentSession>, SessionStoreError> {
        self.sessions
            .read()
            .await
            .get(id)
            .cloned()
            .map(AgentSession::from_snapshot)
            .transpose()
            .map_err(SessionStoreError::InvalidSession)
    }

    async fn save(&self, session: &mut AgentSession) -> Result<(), SessionStoreError> {
        let snapshot = session.snapshot();
        let mut sessions = self.sessions.write().await;
        let actual = sessions.get(&snapshot.id).map(|stored| stored.revision);
        let expected = snapshot.revision;
        let matches = match actual {
            Some(revision) => revision == expected,
            None => expected == 0,
        };
        if !matches {
            return Err(SessionStoreError::RevisionConflict { expected, actual });
        }
        let revision = expected + 1;
        sessions.insert(
            snapshot.id.clone(),
            SessionSnapshot {
                revision,
                ..snapshot
            },
        );
        session.mark_persisted(revision);
        Ok(())
    }

    async fn delete(&self, id: &SessionId) -> Result<bool, SessionStoreError> {
        Ok(self.sessions.write().await.remove(id).is_some())
    }
}

fn trim_history(history: Vec<Message>, max_turns: usize) -> Vec<Message> {
    let user_indices = history
        .iter()
        .enumerate()
        .filter_map(|(index, message)| (message.role == Role::User).then_some(index))
        .collect::<Vec<_>>();
    if user_indices.len() <= max_turns {
        return history;
    }
    let cutoff = user_indices[user_indices.len() - max_turns];
    history[..cutoff]
        .iter()
        .filter(|message| message.role == Role::System)
        .cloned()
        .chain(history[cutoff..].iter().cloned())
        .collect()
}

/// Invalid session state.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum SessionError {
    #[error("memory policy must retain at least one turn")]
    ZeroMaxTurns,
    #[error("session history cannot be empty")]
    EmptyHistory,
}

/// Session persistence failure.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum SessionStoreError {
    #[error("session revision conflict: expected {expected}, actual {actual:?}")]
    RevisionConflict { expected: u64, actual: Option<u64> },
    #[error("stored session is invalid: {0}")]
    InvalidSession(#[from] SessionError),
}

#[cfg(test)]
mod tests {
    use crate::msg::{Message, Role};

    use super::{
        AgentSession, InMemorySessionStore, InterruptedTurn, InterruptionPhase, MemoryPolicy,
        SessionSnapshot, SessionStore, SessionStoreError,
    };

    fn message(role: Role, text: &str) -> Message {
        Message::text(role, text).expect("test text is non-empty")
    }

    #[test]
    fn trims_complete_user_led_turns_and_preserves_system_message() {
        let mut session = AgentSession::new(
            message(Role::System, "system"),
            MemoryPolicy::new(2).expect("policy is valid"),
        );
        session.commit(vec![
            message(Role::System, "system"),
            message(Role::User, "u1"),
            message(Role::Assistant, "a1"),
            message(Role::User, "u2"),
            message(Role::Assistant, "a2"),
            message(Role::User, "u3"),
            message(Role::Assistant, "a3"),
        ]);

        let texts = session
            .history()
            .iter()
            .flat_map(|message| &message.content)
            .filter_map(|block| match block {
                crate::msg::ContentBlock::Text { text } => Some(text.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(texts, ["system", "u2", "a2", "u3", "a3"]);
    }

    #[tokio::test]
    async fn detects_concurrent_session_writes() {
        let store = InMemorySessionStore::new();
        let mut original =
            AgentSession::new(message(Role::System, "system"), MemoryPolicy::default());
        store
            .save(&mut original)
            .await
            .expect("initial save succeeds");
        let mut first = store
            .load(original.id())
            .await
            .expect("load succeeds")
            .expect("session exists");
        let mut stale = first.clone();

        store.save(&mut first).await.expect("first update succeeds");
        let error = store
            .save(&mut stale)
            .await
            .expect_err("stale update must fail");

        assert_eq!(
            error,
            SessionStoreError::RevisionConflict {
                expected: 1,
                actual: Some(2),
            }
        );
        assert_eq!(stale.revision(), 1);
    }

    #[test]
    fn snapshot_round_trip_preserves_interruptions_and_reads_legacy_state() {
        let mut session =
            AgentSession::new(message(Role::System, "system"), MemoryPolicy::default());
        session.record_interruption(InterruptedTurn {
            id: "turn-1".into(),
            user_message: message(Role::User, "interrupted request"),
            phase: InterruptionPhase::Planning,
            emitted_final_chars: 0,
            tool_executions: Vec::new(),
        });
        let encoded = serde_json::to_value(session.snapshot()).expect("snapshot serializes");
        let restored = AgentSession::from_snapshot(
            serde_json::from_value(encoded.clone()).expect("snapshot deserializes"),
        )
        .expect("snapshot is valid");
        assert_eq!(restored.interrupted_turns(), session.interrupted_turns());

        let mut legacy = encoded;
        legacy
            .as_object_mut()
            .expect("snapshot is an object")
            .remove("interrupted_turns");
        let legacy: SessionSnapshot =
            serde_json::from_value(legacy).expect("legacy snapshot deserializes");
        assert!(legacy.interrupted_turns.is_empty());
    }
}
