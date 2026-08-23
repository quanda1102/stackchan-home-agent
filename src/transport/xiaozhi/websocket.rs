use std::{
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::Instant,
};

use async_trait::async_trait;
use axum::{
    body::Bytes,
    extract::{
        State, WebSocketUpgrade,
        ws::{Message, WebSocket},
    },
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
};
use thiserror::Error;
use tokio::{sync::mpsc, time};

use super::{
    ClientMessage, HELLO_TIMEOUT, IDLE_TIMEOUT, PROTOCOL_VERSION, ServerMessage, SessionCommand,
    SessionProtocolError, XiaozhiSession, XiaozhiSessionId,
};
use crate::observability::SERVICE_NAME;

const OUTBOUND_QUEUE_CAPACITY: usize = 64;

/// Identity extracted from the WebSocket request and server handshake.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceConnection {
    pub session_id: XiaozhiSessionId,
    pub device_id: String,
    pub client_id: String,
    pub protocol_version: u32,
}

/// Voice-orchestration boundary driven by an established device connection.
#[async_trait]
pub trait SessionHandler: Send + Sync {
    /// Registers a connection and its typed outbound channel.
    async fn connected(
        &self,
        _connection: &DeviceConnection,
        _outbound: XiaozhiOutbound,
    ) -> Result<(), SessionHandlerError> {
        Ok(())
    }

    /// Handles an ordered control command not already written by the adapter.
    async fn command(
        &self,
        _connection: &DeviceConnection,
        _command: SessionCommand,
    ) -> Result<(), SessionHandlerError> {
        Ok(())
    }

    /// Accepts one raw protocol-v1 Opus packet.
    async fn audio(
        &self,
        _connection: &DeviceConnection,
        _packet: Bytes,
    ) -> Result<(), SessionHandlerError> {
        Ok(())
    }

    /// Observes connection teardown. Implementations should release session resources.
    async fn disconnected(&self, _connection: &DeviceConnection) {}

    /// Observes a transport or protocol failure, including failures before hello.
    async fn failed(&self, _session_id: &XiaozhiSessionId, _error: &str) {}
}

/// Handler used when only transport smoke-testing is required.
#[derive(Debug, Default)]
pub struct NoopSessionHandler;

#[async_trait]
impl SessionHandler for NoopSessionHandler {}

/// Cloneable typed sender. The WebSocket task remains the sole socket writer.
#[derive(Debug, Clone)]
pub struct XiaozhiOutbound {
    session_id: XiaozhiSessionId,
    sender: mpsc::Sender<OutboundFrame>,
    audio_epoch: Arc<AtomicU64>,
}

impl XiaozhiOutbound {
    /// Returns the connection this channel targets.
    pub fn session_id(&self) -> &XiaozhiSessionId {
        &self.session_id
    }

    /// Queues a typed text frame.
    pub async fn send(&self, message: ServerMessage) -> Result<(), OutboundError> {
        if let Some(actual) = message.session_id()
            && actual != self.session_id.as_str()
        {
            return Err(OutboundError::SessionMismatch {
                expected: self.session_id.as_str().to_owned(),
                actual: actual.to_owned(),
            });
        }
        self.sender
            .send(OutboundFrame::Text(message))
            .await
            .map_err(|_| OutboundError::ConnectionClosed)
    }

    /// Queues one downstream raw Opus packet.
    pub async fn send_audio(&self, packet: Bytes) -> Result<(), OutboundError> {
        let epoch = self.audio_epoch.load(Ordering::Acquire);
        self.sender
            .send(OutboundFrame::Audio { epoch, packet })
            .await
            .map_err(|_| OutboundError::ConnectionClosed)
    }
}

#[derive(Debug)]
enum OutboundFrame {
    Text(ServerMessage),
    Audio { epoch: u64, packet: Bytes },
}

/// Failure to enqueue output after a connection has ended.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum OutboundError {
    #[error("Xiaozhi connection is closed")]
    ConnectionClosed,
    #[error("outbound session ID mismatch: expected {expected:?}, received {actual:?}")]
    SessionMismatch { expected: String, actual: String },
}

/// Error returned by a voice-session handler.
#[derive(Debug, Error)]
#[error("Xiaozhi session handler failed: {message}")]
pub struct SessionHandlerError {
    message: String,
}

impl SessionHandlerError {
    /// Creates an orchestration error without leaking implementation types.
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

#[derive(Clone)]
pub(crate) struct WebSocketState {
    handler: Arc<dyn SessionHandler>,
}

impl WebSocketState {
    pub(crate) fn new(handler: Arc<dyn SessionHandler>) -> Self {
        Self { handler }
    }
}

pub(crate) async fn websocket_upgrade(
    State(state): State<WebSocketState>,
    headers: HeaderMap,
    upgrade: WebSocketUpgrade,
) -> Response {
    let identity = match RequestIdentity::from_headers(&headers) {
        Ok(identity) => identity,
        Err(status) => {
            tracing::warn!(
                service = SERVICE_NAME,
                component = "transport.websocket",
                event = "websocket.upgrade_rejected",
                outcome = "error",
                status = status.as_u16(),
                "Xiaozhi WebSocket upgrade rejected"
            );
            return status.into_response();
        }
    };
    upgrade
        .on_upgrade(move |socket| run_connection(socket, identity, state.handler))
        .into_response()
}

struct RequestIdentity {
    device_id: String,
    client_id: String,
    protocol_version: u32,
}

impl RequestIdentity {
    fn from_headers(headers: &HeaderMap) -> Result<Self, StatusCode> {
        let protocol_version = required_header(headers, "protocol-version")?
            .parse::<u32>()
            .map_err(|_| StatusCode::BAD_REQUEST)?;
        if protocol_version != PROTOCOL_VERSION {
            return Err(StatusCode::BAD_REQUEST);
        }
        Ok(Self {
            device_id: required_header(headers, "device-id")?.to_owned(),
            client_id: required_header(headers, "client-id")?.to_owned(),
            protocol_version,
        })
    }
}

fn required_header<'a>(headers: &'a HeaderMap, name: &str) -> Result<&'a str, StatusCode> {
    headers
        .get(name)
        .and_then(|value| value.to_str().ok())
        .filter(|value| !value.is_empty())
        .ok_or(StatusCode::BAD_REQUEST)
}

async fn run_connection(
    mut socket: WebSocket,
    identity: RequestIdentity,
    handler: Arc<dyn SessionHandler>,
) {
    let started = Instant::now();
    let session = XiaozhiSession::new();
    let session_id = session.id().clone();
    tracing::info!(
        service = SERVICE_NAME,
        component = "transport.websocket",
        event = "websocket.connection_opened",
        outcome = "started",
        session_id = session_id.as_str(),
        device_id = %identity.device_id,
        client_id = %identity.client_id,
        protocol_version = identity.protocol_version,
        "Xiaozhi WebSocket connection opened"
    );
    let result = connection_loop(&mut socket, identity, handler.as_ref(), session).await;
    if let Err(error) = &result {
        tracing::warn!(
            service = SERVICE_NAME,
            component = "transport.websocket",
            event = "websocket.connection_failed",
            outcome = "error",
            session_id = session_id.as_str(),
            duration_ms = started.elapsed().as_millis() as u64,
            error = %error,
            "Xiaozhi WebSocket connection failed"
        );
        handler.failed(&session_id, &error.to_string()).await;
    }
    let outcome = if result.is_ok() { "ok" } else { "error" };
    if let Ok(connection) | Err(ConnectionFailure::Established(connection, _)) = result {
        handler.disconnected(&connection).await;
    }
    let _ = socket.send(Message::Close(None)).await;
    tracing::info!(
        service = SERVICE_NAME,
        component = "transport.websocket",
        event = "websocket.connection_closed",
        outcome,
        session_id = session_id.as_str(),
        duration_ms = started.elapsed().as_millis() as u64,
        "Xiaozhi WebSocket connection closed"
    );
}

async fn connection_loop(
    socket: &mut WebSocket,
    identity: RequestIdentity,
    handler: &dyn SessionHandler,
    mut session: XiaozhiSession,
) -> Result<DeviceConnection, ConnectionFailure> {
    let first = time::timeout(HELLO_TIMEOUT, socket.recv())
        .await
        .map_err(|_| ConnectionFailure::HandshakeTimeout)?
        .ok_or(ConnectionFailure::DisconnectedBeforeHello)?
        .map_err(ConnectionFailure::WebSocket)?;
    let Message::Text(text) = first else {
        return Err(ConnectionFailure::HelloMustBeText);
    };
    let hello = serde_json::from_str::<ClientMessage>(&text).map_err(ConnectionFailure::Decode)?;
    let commands = session.handle(hello).map_err(ConnectionFailure::Protocol)?;
    write_state_commands(socket, commands)
        .await
        .map_err(ConnectionFailure::WebSocket)?;

    let connection = DeviceConnection {
        session_id: session.id().clone(),
        device_id: identity.device_id,
        client_id: identity.client_id,
        protocol_version: identity.protocol_version,
    };
    tracing::info!(
        service = SERVICE_NAME,
        component = "transport.websocket",
        event = "websocket.handshake_completed",
        outcome = "ok",
        session_id = connection.session_id.as_str(),
        device_id = %connection.device_id,
        client_id = %connection.client_id,
        protocol_version = connection.protocol_version,
        "Xiaozhi WebSocket handshake completed"
    );
    let (outbound_tx, mut outbound_rx) = mpsc::channel(OUTBOUND_QUEUE_CAPACITY);
    let audio_epoch = Arc::new(AtomicU64::new(0));
    handler
        .connected(
            &connection,
            XiaozhiOutbound {
                session_id: connection.session_id.clone(),
                sender: outbound_tx.clone(),
                audio_epoch: Arc::clone(&audio_epoch),
            },
        )
        .await
        .map_err(|error| ConnectionFailure::Established(connection.clone(), error.into()))?;

    let idle = time::sleep(IDLE_TIMEOUT);
    tokio::pin!(idle);
    // Keep the queue open even when an observer does not retain its sender.
    let _outbound_guard = outbound_tx;
    loop {
        tokio::select! {
            inbound = socket.recv() => {
                let Some(inbound) = inbound else { return Ok(connection); };
                let inbound = inbound.map_err(|error| established(&connection, error))?;
                idle.as_mut().reset(time::Instant::from_std(Instant::now() + IDLE_TIMEOUT));
                match inbound {
                    Message::Text(text) => {
                        let message = serde_json::from_str(&text)
                            .map_err(|error| established(&connection, error))?;
                        let commands = session.handle(message)
                            .map_err(|error| established(&connection, error))?;
                        execute_commands(
                            socket,
                            &connection,
                            handler,
                            &audio_epoch,
                            commands,
                        ).await?;
                    }
                    Message::Binary(packet) => handler.audio(&connection, packet).await
                        .map_err(|error| ConnectionFailure::Established(connection.clone(), error.into()))?,
                    Message::Ping(payload) => socket.send(Message::Pong(payload)).await
                        .map_err(|error| established(&connection, error))?,
                    Message::Pong(_) => {}
                    Message::Close(_) => return Ok(connection),
                }
            }
            outbound = outbound_rx.recv() => {
                let Some(outbound) = outbound else { return Ok(connection); };
                write_outbound(socket, &connection.session_id, &audio_epoch, outbound).await
                    .map_err(|error| established(&connection, error))?;
            }
            () = &mut idle => {
                return Err(ConnectionFailure::Established(
                    connection,
                    EstablishedError::IdleTimeout,
                ));
            }
        }
    }
}

async fn execute_commands(
    socket: &mut WebSocket,
    connection: &DeviceConnection,
    handler: &dyn SessionHandler,
    audio_epoch: &AtomicU64,
    commands: Vec<SessionCommand>,
) -> Result<(), ConnectionFailure> {
    for command in commands {
        match command {
            SessionCommand::Send(message) => write_server_message(socket, message)
                .await
                .map_err(|error| established(connection, error))?,
            SessionCommand::FlushAudio => {
                let previous_epoch = audio_epoch.fetch_add(1, Ordering::AcqRel);
                tracing::info!(
                    service = SERVICE_NAME,
                    component = "transport.audio",
                    event = "audio.epoch_advanced",
                    outcome = "ok",
                    session_id = connection.session_id.as_str(),
                    previous_epoch,
                    audio_epoch = previous_epoch.saturating_add(1),
                    "queued audio from older turns invalidated"
                );
            }
            command => handler
                .command(connection, command)
                .await
                .map_err(|error| {
                    ConnectionFailure::Established(connection.clone(), error.into())
                })?,
        }
    }
    Ok(())
}

async fn write_state_commands(
    socket: &mut WebSocket,
    commands: Vec<SessionCommand>,
) -> Result<(), axum::Error> {
    for command in commands {
        if let SessionCommand::Send(message) = command {
            write_server_message(socket, message).await?;
        }
    }
    Ok(())
}

async fn write_outbound(
    socket: &mut WebSocket,
    session_id: &XiaozhiSessionId,
    audio_epoch: &AtomicU64,
    frame: OutboundFrame,
) -> Result<(), axum::Error> {
    match frame {
        OutboundFrame::Text(message) => write_server_message(socket, message).await,
        OutboundFrame::Audio { epoch, packet } if is_current_audio_epoch(audio_epoch, epoch) => {
            socket.send(Message::Binary(packet)).await
        }
        OutboundFrame::Audio { epoch, .. } => {
            tracing::info!(
                service = SERVICE_NAME,
                component = "transport.audio",
                event = "audio.stale_packet_dropped",
                outcome = "dropped",
                session_id = session_id.as_str(),
                packet_epoch = epoch,
                audio_epoch = audio_epoch.load(Ordering::Acquire),
                "stale downstream audio packet dropped"
            );
            Ok(())
        }
    }
}

fn is_current_audio_epoch(audio_epoch: &AtomicU64, packet_epoch: u64) -> bool {
    packet_epoch == audio_epoch.load(Ordering::Acquire)
}

async fn write_server_message(
    socket: &mut WebSocket,
    message: ServerMessage,
) -> Result<(), axum::Error> {
    let json = serde_json::to_string(&message).map_err(axum::Error::new)?;
    socket.send(Message::Text(json.into())).await
}

fn established(
    connection: &DeviceConnection,
    error: impl Into<EstablishedError>,
) -> ConnectionFailure {
    ConnectionFailure::Established(connection.clone(), error.into())
}

#[derive(Debug, Error)]
enum ConnectionFailure {
    #[error("device did not send hello within the handshake deadline")]
    HandshakeTimeout,
    #[error("device disconnected before hello")]
    DisconnectedBeforeHello,
    #[error("first WebSocket frame must be a text hello")]
    HelloMustBeText,
    #[error("WebSocket failed before hello: {0}")]
    WebSocket(axum::Error),
    #[error("invalid hello JSON: {0}")]
    Decode(serde_json::Error),
    #[error("hello protocol violation: {0}")]
    Protocol(SessionProtocolError),
    #[error("established connection failed: {1}")]
    Established(DeviceConnection, EstablishedError),
}

#[derive(Debug, Error)]
enum EstablishedError {
    #[error("connection was idle for too long")]
    IdleTimeout,
    #[error(transparent)]
    WebSocket(#[from] axum::Error),
    #[error(transparent)]
    Decode(#[from] serde_json::Error),
    #[error(transparent)]
    Protocol(#[from] SessionProtocolError),
    #[error(transparent)]
    Handler(#[from] SessionHandlerError),
}

#[cfg(test)]
mod tests;
