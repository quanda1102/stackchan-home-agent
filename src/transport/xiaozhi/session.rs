use std::time::Duration;

use serde::{Deserialize, Serialize};
use thiserror::Error;
use uuid::Uuid;

use super::protocol::{
    AUDIO_FRAME_MS, ClientHello, ClientMessage, DOWNSTREAM_SAMPLE_HZ, ListenMode, ListenState,
    PROTOCOL_VERSION, ServerAudio, ServerHello, ServerMessage, Tts, TtsState, UPSTREAM_CHANNELS,
    UPSTREAM_FORMAT, UPSTREAM_SAMPLE_HZ,
};

/// Maximum time in which the device must complete its hello handshake.
pub const HELLO_TIMEOUT: Duration = Duration::from_secs(10);
/// Inbound inactivity timeout shared with the Xiaozhi firmware.
pub const IDLE_TIMEOUT: Duration = Duration::from_secs(120);

/// Wire-session identifier issued to one connected device.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct XiaozhiSessionId(String);

impl XiaozhiSessionId {
    /// Creates a fresh UUID session identifier.
    pub fn new() -> Self {
        Self(Uuid::new_v4().to_string())
    }

    /// Borrows the wire value.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl Default for XiaozhiSessionId {
    fn default() -> Self {
        Self::new()
    }
}

/// Handshake phase of a device connection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionPhase {
    AwaitingHello,
    Ready,
}

/// Side effects requested by the pure session state machine.
#[derive(Debug, Clone, PartialEq)]
pub enum SessionCommand {
    Send(ServerMessage),
    CancelTurn,
    ResetAudio,
    DispatchAudio,
    WakeDetected(String),
    FlushAudio,
    DropDeviceMcp,
}

/// Pure control state for one Xiaozhi WebSocket connection.
#[derive(Debug)]
pub struct XiaozhiSession {
    id: XiaozhiSessionId,
    phase: SessionPhase,
    listen_mode: ListenMode,
    listening: bool,
}

impl XiaozhiSession {
    /// Creates a session waiting for the device hello frame.
    pub fn new() -> Self {
        Self::with_id(XiaozhiSessionId::new())
    }

    /// Creates a session with an explicit ID, useful at adapter boundaries.
    pub fn with_id(id: XiaozhiSessionId) -> Self {
        Self {
            id,
            phase: SessionPhase::AwaitingHello,
            listen_mode: ListenMode::Auto,
            listening: false,
        }
    }

    /// Returns the wire-session identifier.
    pub fn id(&self) -> &XiaozhiSessionId {
        &self.id
    }

    /// Returns the current handshake phase.
    pub fn phase(&self) -> SessionPhase {
        self.phase
    }

    /// Returns the normalized listening mode.
    pub fn listen_mode(&self) -> ListenMode {
        self.listen_mode
    }

    /// Reports whether the latest listen transition is active.
    pub fn is_listening(&self) -> bool {
        self.listening
    }

    /// Validates and applies one client text frame, returning ordered effects.
    pub fn handle(
        &mut self,
        message: ClientMessage,
    ) -> Result<Vec<SessionCommand>, SessionProtocolError> {
        match (self.phase, message) {
            (SessionPhase::AwaitingHello, ClientMessage::Hello(hello)) => self.accept_hello(hello),
            (SessionPhase::AwaitingHello, _) => Err(SessionProtocolError::HandshakeRequired),
            (SessionPhase::Ready, ClientMessage::Hello(_)) => {
                Err(SessionProtocolError::DuplicateHello)
            }
            (SessionPhase::Ready, ClientMessage::Listen(listen)) => {
                self.validate_session(&listen.session_id)?;
                if let Some(mode) = listen.mode {
                    self.listen_mode = mode.normalized();
                }
                match listen.state {
                    ListenState::Start => {
                        self.listening = true;
                        Ok(vec![SessionCommand::CancelTurn, SessionCommand::ResetAudio])
                    }
                    ListenState::Stop => {
                        self.listening = false;
                        Ok(vec![SessionCommand::DispatchAudio])
                    }
                    ListenState::Detect => Ok(vec![SessionCommand::WakeDetected(
                        listen.text.unwrap_or_default(),
                    )]),
                }
            }
            (SessionPhase::Ready, ClientMessage::Abort(abort)) => {
                self.validate_session(&abort.session_id)?;
                self.listening = false;
                Ok(vec![
                    SessionCommand::CancelTurn,
                    SessionCommand::FlushAudio,
                    SessionCommand::Send(ServerMessage::Tts(Tts {
                        session_id: self.id.0.clone(),
                        state: TtsState::Stop,
                        text: None,
                    })),
                ])
            }
            (SessionPhase::Ready, ClientMessage::Mcp(mcp)) => {
                self.validate_session(&mcp.session_id)?;
                Ok(vec![SessionCommand::DropDeviceMcp])
            }
        }
    }

    fn accept_hello(
        &mut self,
        hello: ClientHello,
    ) -> Result<Vec<SessionCommand>, SessionProtocolError> {
        if hello.version != PROTOCOL_VERSION {
            return Err(SessionProtocolError::UnsupportedVersion(hello.version));
        }
        if hello.transport != "websocket" {
            return Err(SessionProtocolError::UnsupportedTransport(hello.transport));
        }
        let audio = hello.audio_params;
        if audio.format != UPSTREAM_FORMAT
            || audio.sample_rate != UPSTREAM_SAMPLE_HZ
            || audio.channels != UPSTREAM_CHANNELS
            || audio.frame_duration != AUDIO_FRAME_MS
        {
            return Err(SessionProtocolError::UnsupportedAudio {
                format: audio.format,
                sample_rate: audio.sample_rate,
                channels: audio.channels,
                frame_duration: audio.frame_duration,
            });
        }

        self.phase = SessionPhase::Ready;
        Ok(vec![SessionCommand::Send(ServerMessage::Hello(
            ServerHello {
                transport: "websocket".into(),
                session_id: self.id.0.clone(),
                audio_params: ServerAudio {
                    sample_rate: DOWNSTREAM_SAMPLE_HZ,
                    frame_duration: AUDIO_FRAME_MS,
                },
            },
        ))])
    }

    fn validate_session(&self, actual: &str) -> Result<(), SessionProtocolError> {
        if actual == self.id.as_str() {
            Ok(())
        } else {
            Err(SessionProtocolError::SessionMismatch {
                expected: self.id.0.clone(),
                actual: actual.to_owned(),
            })
        }
    }
}

impl Default for XiaozhiSession {
    fn default() -> Self {
        Self::new()
    }
}

/// Protocol violation detected before any I/O side effect is executed.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum SessionProtocolError {
    #[error("client hello must be the first text frame")]
    HandshakeRequired,
    #[error("client hello was already accepted")]
    DuplicateHello,
    #[error("unsupported Xiaozhi protocol version {0}")]
    UnsupportedVersion(u32),
    #[error("unsupported transport {0:?}")]
    UnsupportedTransport(String),
    #[error(
        "unsupported upstream audio: format={format}, rate={sample_rate}, channels={channels}, frame_ms={frame_duration}"
    )]
    UnsupportedAudio {
        format: String,
        sample_rate: u32,
        channels: u8,
        frame_duration: u32,
    },
    #[error("session ID mismatch: expected {expected:?}, received {actual:?}")]
    SessionMismatch { expected: String, actual: String },
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use serde_json::json;

    use super::*;
    use crate::transport::xiaozhi::{Abort, ClientAudio, Listen, Mcp};

    fn hello() -> ClientMessage {
        ClientMessage::Hello(ClientHello {
            version: PROTOCOL_VERSION,
            features: BTreeMap::from([("mcp".into(), json!(true))]),
            transport: "websocket".into(),
            audio_params: ClientAudio {
                format: UPSTREAM_FORMAT.into(),
                sample_rate: UPSTREAM_SAMPLE_HZ,
                channels: UPSTREAM_CHANNELS,
                frame_duration: AUDIO_FRAME_MS,
            },
        })
    }

    fn ready_session() -> XiaozhiSession {
        let mut session = XiaozhiSession::new();
        session.handle(hello()).expect("valid hello");
        session
    }

    #[test]
    fn hello_moves_to_ready_and_emits_canonical_reply() {
        let mut session = XiaozhiSession::new();
        let commands = session.handle(hello()).expect("valid hello");

        assert_eq!(session.phase(), SessionPhase::Ready);
        assert_eq!(commands.len(), 1);
        let SessionCommand::Send(ServerMessage::Hello(reply)) = &commands[0] else {
            panic!("expected server hello")
        };
        assert_eq!(reply.session_id, session.id().as_str());
        assert_eq!(reply.audio_params.sample_rate, DOWNSTREAM_SAMPLE_HZ);
        assert_eq!(reply.audio_params.frame_duration, AUDIO_FRAME_MS);
    }

    #[test]
    fn rejects_non_hello_before_handshake_and_duplicate_hello() {
        let mut session = XiaozhiSession::new();
        let listen = ClientMessage::Listen(Listen {
            session_id: session.id().as_str().into(),
            state: ListenState::Start,
            mode: Some(ListenMode::Auto),
            text: None,
        });
        assert_eq!(
            session.handle(listen),
            Err(SessionProtocolError::HandshakeRequired)
        );
        session.handle(hello()).expect("valid hello");
        assert_eq!(
            session.handle(hello()),
            Err(SessionProtocolError::DuplicateHello)
        );
    }

    #[test]
    fn listen_start_normalizes_realtime_and_orders_reset() {
        let mut session = ready_session();
        let commands = session
            .handle(ClientMessage::Listen(Listen {
                session_id: session.id().as_str().into(),
                state: ListenState::Start,
                mode: Some(ListenMode::Realtime),
                text: None,
            }))
            .expect("valid listen");

        assert_eq!(session.listen_mode(), ListenMode::Auto);
        assert!(session.is_listening());
        assert_eq!(
            commands,
            vec![SessionCommand::CancelTurn, SessionCommand::ResetAudio]
        );
    }

    #[test]
    fn abort_cancels_flushes_and_stops_tts_in_order() {
        let mut session = ready_session();
        let commands = session
            .handle(ClientMessage::Abort(Abort {
                session_id: session.id().as_str().into(),
                reason: Some("wake_word_detected".into()),
            }))
            .expect("valid abort");

        assert_eq!(commands[0], SessionCommand::CancelTurn);
        assert_eq!(commands[1], SessionCommand::FlushAudio);
        assert_eq!(
            commands[2],
            SessionCommand::Send(ServerMessage::Tts(Tts {
                session_id: session.id().as_str().into(),
                state: TtsState::Stop,
                text: None,
            }))
        );
        assert!(!session.is_listening());
    }

    #[test]
    fn rejects_wrong_session_and_drops_device_mcp() {
        let mut session = ready_session();
        let wrong = session.handle(ClientMessage::Mcp(Mcp {
            session_id: "another-session".into(),
            payload: json!({}),
        }));
        assert!(matches!(
            wrong,
            Err(SessionProtocolError::SessionMismatch { .. })
        ));

        let commands = session
            .handle(ClientMessage::Mcp(Mcp {
                session_id: session.id().as_str().into(),
                payload: json!({"jsonrpc": "2.0"}),
            }))
            .expect("matching session");
        assert_eq!(commands, vec![SessionCommand::DropDeviceMcp]);
    }

    #[test]
    fn detect_preserves_warble_wake_echo_behavior() {
        let mut session = ready_session();
        let commands = session
            .handle(ClientMessage::Listen(Listen {
                session_id: session.id().as_str().into(),
                state: ListenState::Detect,
                mode: None,
                text: Some("hello stackchan".into()),
            }))
            .expect("valid detect");
        assert_eq!(
            commands,
            vec![SessionCommand::WakeDetected("hello stackchan".into())]
        );
    }
}
