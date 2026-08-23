use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Canonical OTA bootstrap endpoint.
pub const OTA_PATH: &str = "/xiaozhi/ota/";
/// Canonical WebSocket endpoint.
pub const WS_PATH: &str = "/xiaozhi/v1/";
/// Default OTA HTTP port used by warble.
pub const OTA_PORT: u16 = 8003;
/// Default Xiaozhi WebSocket port used by warble.
pub const WS_PORT: u16 = 8000;
/// Xiaozhi binary framing version supported by this adapter.
pub const PROTOCOL_VERSION: u32 = 1;
/// Device-to-server Opus sample rate.
pub const UPSTREAM_SAMPLE_HZ: u32 = 16_000;
/// Server-to-device Opus sample rate.
pub const DOWNSTREAM_SAMPLE_HZ: u32 = 24_000;
/// Number of upstream audio channels.
pub const UPSTREAM_CHANNELS: u8 = 1;
/// Audio codec advertised by the device.
pub const UPSTREAM_FORMAT: &str = "opus";
/// Duration of one Opus packet in milliseconds.
pub const AUDIO_FRAME_MS: u32 = 60;

/// A typed text frame sent by the Xiaozhi device.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum ClientMessage {
    Hello(ClientHello),
    Listen(Listen),
    Abort(Abort),
    Mcp(Mcp),
}

/// Initial device handshake payload.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClientHello {
    pub version: u32,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub features: BTreeMap<String, Value>,
    pub transport: String,
    pub audio_params: ClientAudio,
}

/// Upstream audio parameters advertised by the device.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClientAudio {
    pub format: String,
    pub sample_rate: u32,
    pub channels: u8,
    pub frame_duration: u32,
}

/// Device listen state transition.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Listen {
    pub session_id: String,
    pub state: ListenState,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode: Option<ListenMode>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
}

/// Listen state values defined by the Xiaozhi firmware.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ListenState {
    Start,
    Stop,
    Detect,
}

/// Device-side listening mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ListenMode {
    Auto,
    Manual,
    Realtime,
}

impl ListenMode {
    /// Maps unsupported realtime/AEC mode to warble's auto behavior.
    pub fn normalized(self) -> Self {
        match self {
            Self::Realtime => Self::Auto,
            mode => mode,
        }
    }
}

/// User interruption frame.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Abort {
    pub session_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// Device IoT passthrough payload. It is not external agent MCP.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Mcp {
    pub session_id: String,
    pub payload: Value,
}

/// A typed text frame sent to the Xiaozhi device.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum ServerMessage {
    Hello(ServerHello),
    Stt(Stt),
    Tts(Tts),
    Llm(Llm),
    Alert(Alert),
}

impl ServerMessage {
    /// Returns the target wire-session ID when the frame carries one.
    pub fn session_id(&self) -> Option<&str> {
        match self {
            Self::Hello(message) => Some(&message.session_id),
            Self::Stt(message) => Some(&message.session_id),
            Self::Tts(message) => Some(&message.session_id),
            Self::Llm(message) => Some(&message.session_id),
            Self::Alert(_) => None,
        }
    }
}

/// Server handshake reply. Deliberately omits `features` to avoid MCP negotiation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ServerHello {
    pub transport: String,
    pub session_id: String,
    pub audio_params: ServerAudio,
}

/// Downstream audio parameters selected by the server.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ServerAudio {
    pub sample_rate: u32,
    pub frame_duration: u32,
}

/// User transcript displayed by the device.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Stt {
    pub session_id: String,
    pub text: String,
}

/// Device speech-state transition.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Tts {
    pub session_id: String,
    pub state: TtsState,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
}

/// Server TTS states understood by the firmware.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TtsState {
    Start,
    SentenceStart,
    Stop,
}

/// Optional assistant emotion update.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Llm {
    pub session_id: String,
    pub emotion: Emotion,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
}

/// Face expressions rendered by the StackChan firmware and accepted by warble.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Emotion {
    Neutral,
    Happy,
    Laughing,
    Angry,
    Sad,
    Crying,
    Doubtful,
}

/// Device alert popup. This frame intentionally has no session ID.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Alert {
    pub status: String,
    pub message: String,
    pub emotion: String,
}

/// OTA bootstrap response returned before the WebSocket is opened.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OtaResponse {
    pub server_time: ServerTime,
    pub firmware: FirmwareBlock,
    pub websocket: WebSocketBlock,
}

impl OtaResponse {
    /// Builds the no-upgrade response used by warble, echoing the device version.
    pub fn new(
        timestamp: i64,
        timezone_offset: i32,
        device_version: impl Into<String>,
        websocket_url: impl Into<String>,
    ) -> Self {
        Self {
            server_time: ServerTime {
                timestamp,
                timezone_offset,
            },
            firmware: FirmwareBlock {
                version: device_version.into(),
                url: String::new(),
            },
            websocket: WebSocketBlock {
                url: websocket_url.into(),
                token: String::new(),
            },
        }
    }
}

/// Device-visible server time values in the OTA response.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ServerTime {
    pub timestamp: i64,
    pub timezone_offset: i32,
}

/// Firmware metadata in the OTA response.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FirmwareBlock {
    pub version: String,
    pub url: String,
}

/// WebSocket connection metadata in the OTA response.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WebSocketBlock {
    pub url: String,
    pub token: String,
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn decodes_canonical_client_hello() {
        let wire = json!({
            "type": "hello",
            "version": 1,
            "features": {"mcp": true},
            "transport": "websocket",
            "audio_params": {
                "format": "opus",
                "sample_rate": 16000,
                "channels": 1,
                "frame_duration": 60
            }
        });

        let message: ClientMessage = serde_json::from_value(wire).expect("valid hello");
        let ClientMessage::Hello(hello) = message else {
            panic!("expected hello")
        };
        assert_eq!(hello.version, PROTOCOL_VERSION);
        assert_eq!(hello.features.get("mcp"), Some(&json!(true)));
        assert_eq!(hello.audio_params.sample_rate, UPSTREAM_SAMPLE_HZ);
    }

    #[test]
    fn listen_and_tts_match_wire_schema() {
        let listen: ClientMessage = serde_json::from_value(json!({
            "session_id": "session-1",
            "type": "listen",
            "state": "start",
            "mode": "realtime"
        }))
        .expect("valid listen");
        assert_eq!(
            listen,
            ClientMessage::Listen(Listen {
                session_id: "session-1".into(),
                state: ListenState::Start,
                mode: Some(ListenMode::Realtime),
                text: None,
            })
        );

        let tts = ServerMessage::Tts(Tts {
            session_id: "session-1".into(),
            state: TtsState::SentenceStart,
            text: Some("hello".into()),
        });
        assert_eq!(
            serde_json::to_value(tts).expect("serializable tts"),
            json!({
                "type": "tts",
                "session_id": "session-1",
                "state": "sentence_start",
                "text": "hello"
            })
        );
    }

    #[test]
    fn server_hello_omits_mcp_features() {
        let hello = ServerMessage::Hello(ServerHello {
            transport: "websocket".into(),
            session_id: "session-1".into(),
            audio_params: ServerAudio {
                sample_rate: DOWNSTREAM_SAMPLE_HZ,
                frame_duration: AUDIO_FRAME_MS,
            },
        });

        assert_eq!(
            serde_json::to_value(hello).expect("serializable hello"),
            json!({
                "type": "hello",
                "transport": "websocket",
                "session_id": "session-1",
                "audio_params": {"sample_rate": 24000, "frame_duration": 60}
            })
        );
    }

    #[test]
    fn ota_response_echoes_version_without_upgrade_url() {
        let response = OtaResponse::new(
            1_723_456_789_000,
            420,
            "1.2.3",
            "ws://host:8000/xiaozhi/v1/",
        );
        assert_eq!(
            serde_json::to_value(response).expect("serializable OTA response"),
            json!({
                "server_time": {"timestamp": 1_723_456_789_000_i64, "timezone_offset": 420},
                "firmware": {"version": "1.2.3", "url": ""},
                "websocket": {"url": "ws://host:8000/xiaozhi/v1/", "token": ""}
            })
        );
    }

    #[test]
    fn rejects_unknown_listen_state() {
        let result = serde_json::from_value::<ClientMessage>(json!({
            "type": "listen",
            "session_id": "session-1",
            "state": "paused"
        }));
        assert!(result.is_err());
    }
}
