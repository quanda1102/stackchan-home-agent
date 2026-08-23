//! Xiaozhi/StackChan protocol types and session control.

mod protocol;
mod server;
mod session;
mod websocket;

pub use protocol::{
    AUDIO_FRAME_MS, Abort, Alert, ClientAudio, ClientHello, ClientMessage, DOWNSTREAM_SAMPLE_HZ,
    Emotion, FirmwareBlock, Listen, ListenMode, ListenState, Llm, Mcp, OTA_PATH, OTA_PORT,
    OtaResponse, PROTOCOL_VERSION, ServerAudio, ServerHello, ServerMessage, ServerTime, Stt, Tts,
    TtsState, UPSTREAM_CHANNELS, UPSTREAM_FORMAT, UPSTREAM_SAMPLE_HZ, WS_PATH, WS_PORT,
    WebSocketBlock,
};
pub use server::{ServerConfigError, XiaozhiServer, XiaozhiServerConfig};
pub use session::{
    HELLO_TIMEOUT, IDLE_TIMEOUT, SessionCommand, SessionPhase, SessionProtocolError,
    XiaozhiSession, XiaozhiSessionId,
};
pub use websocket::{
    DeviceConnection, NoopSessionHandler, OutboundError, SessionHandler, SessionHandlerError,
    XiaozhiOutbound,
};
