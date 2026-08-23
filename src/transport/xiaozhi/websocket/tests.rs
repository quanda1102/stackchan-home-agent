use std::{sync::Arc, time::Duration};

use axum::{
    body::Body,
    http::{HeaderValue, Request},
};
use futures_util::{SinkExt, StreamExt};
use serde_json::{Value, json};
use tokio::{net::TcpListener, sync::mpsc};
use tokio_tungstenite::{
    connect_async,
    tungstenite::{Message as ClientWsMessage, client::IntoClientRequest},
};
use tower::ServiceExt;

use super::*;
use crate::transport::xiaozhi::{Stt, WS_PATH, XiaozhiServer, XiaozhiServerConfig};

#[derive(Debug)]
enum HandlerEvent {
    Connected(DeviceConnection),
    Command(SessionCommand),
    Audio(Bytes),
    Disconnected,
}

struct RecordingHandler {
    events: mpsc::UnboundedSender<HandlerEvent>,
}

#[async_trait]
impl SessionHandler for RecordingHandler {
    async fn connected(
        &self,
        connection: &DeviceConnection,
        _outbound: XiaozhiOutbound,
    ) -> Result<(), SessionHandlerError> {
        let _ = self
            .events
            .send(HandlerEvent::Connected(connection.clone()));
        Ok(())
    }

    async fn command(
        &self,
        _connection: &DeviceConnection,
        command: SessionCommand,
    ) -> Result<(), SessionHandlerError> {
        let _ = self.events.send(HandlerEvent::Command(command));
        Ok(())
    }

    async fn audio(
        &self,
        _connection: &DeviceConnection,
        packet: Bytes,
    ) -> Result<(), SessionHandlerError> {
        let _ = self.events.send(HandlerEvent::Audio(packet));
        Ok(())
    }

    async fn disconnected(&self, _connection: &DeviceConnection) {
        let _ = self.events.send(HandlerEvent::Disconnected);
    }
}

async fn next_event(events: &mut mpsc::UnboundedReceiver<HandlerEvent>) -> HandlerEvent {
    time::timeout(Duration::from_secs(1), events.recv())
        .await
        .expect("handler event timeout")
        .expect("handler channel open")
}

#[tokio::test]
async fn websocket_upgrade_requires_canonical_identity_headers() {
    let server = XiaozhiServer::new(XiaozhiServerConfig::default(), Arc::new(NoopSessionHandler));
    let response = server
        .websocket_router()
        .oneshot(
            Request::builder()
                .uri(WS_PATH)
                .body(Body::empty())
                .expect("valid request"),
        )
        .await
        .expect("router response");
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
}

#[test]
fn rejects_unsupported_protocol_header() {
    let headers = HeaderMap::from_iter([
        (
            "protocol-version".parse().expect("header name"),
            "2".parse().expect("header value"),
        ),
        (
            "device-id".parse().expect("header name"),
            "aa:bb".parse().expect("header value"),
        ),
        (
            "client-id".parse().expect("header name"),
            "client".parse().expect("header value"),
        ),
    ]);
    assert!(matches!(
        RequestIdentity::from_headers(&headers),
        Err(StatusCode::BAD_REQUEST)
    ));
}

#[tokio::test]
async fn outbound_rejects_a_message_for_another_session() {
    let (sender, _receiver) = mpsc::channel(1);
    let outbound = XiaozhiOutbound {
        session_id: XiaozhiSessionId::new(),
        sender,
        audio_epoch: Arc::new(AtomicU64::new(0)),
    };
    let error = outbound
        .send(ServerMessage::Stt(Stt {
            session_id: XiaozhiSessionId::new().as_str().to_owned(),
            text: "hello".into(),
        }))
        .await
        .expect_err("cross-session output must fail");
    assert!(matches!(error, OutboundError::SessionMismatch { .. }));
}

#[test]
fn audio_epoch_fences_packets_queued_before_abort() {
    let epoch = AtomicU64::new(7);
    assert!(is_current_audio_epoch(&epoch, 7));

    epoch.fetch_add(1, Ordering::AcqRel);

    assert!(!is_current_audio_epoch(&epoch, 7));
    assert!(is_current_audio_epoch(&epoch, 8));
}

#[tokio::test]
async fn routes_a_real_websocket_session_in_wire_order() {
    let (event_tx, mut event_rx) = mpsc::unbounded_channel();
    let server = XiaozhiServer::new(
        XiaozhiServerConfig::default(),
        Arc::new(RecordingHandler { events: event_tx }),
    );
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind test listener");
    let address = listener.local_addr().expect("listener address");
    let shutdown = tokio_util::sync::CancellationToken::new();
    let serve_shutdown = shutdown.clone();
    let serve_task = tokio::spawn(async move {
        axum::serve(listener, server.websocket_router())
            .with_graceful_shutdown(serve_shutdown.cancelled_owned())
            .await
            .expect("serve test websocket");
    });

    let mut request = format!("ws://{address}{WS_PATH}")
        .into_client_request()
        .expect("valid WebSocket request");
    request
        .headers_mut()
        .insert("protocol-version", HeaderValue::from_static("1"));
    request
        .headers_mut()
        .insert("device-id", HeaderValue::from_static("aa:bb:cc:dd:ee:ff"));
    request
        .headers_mut()
        .insert("client-id", HeaderValue::from_static("client-1"));
    let (mut socket, _) = connect_async(request).await.expect("connect websocket");

    socket
        .send(ClientWsMessage::Text(
            json!({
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
            })
            .to_string()
            .into(),
        ))
        .await
        .expect("send hello");
    let hello = socket
        .next()
        .await
        .expect("server hello frame")
        .expect("server hello read");
    let ClientWsMessage::Text(hello) = hello else {
        panic!("server hello must be text")
    };
    let hello: Value = serde_json::from_str(&hello).expect("server hello JSON");
    let session_id = hello["session_id"]
        .as_str()
        .expect("server session ID")
        .to_owned();
    assert_eq!(hello["type"], "hello");
    assert_eq!(hello["audio_params"]["sample_rate"], 24_000);
    let HandlerEvent::Connected(connection) = next_event(&mut event_rx).await else {
        panic!("expected connected event")
    };
    assert_eq!(connection.session_id.as_str(), session_id);
    assert_eq!(connection.device_id, "aa:bb:cc:dd:ee:ff");

    socket
        .send(ClientWsMessage::Binary(vec![1, 2, 3].into()))
        .await
        .expect("send opus packet");
    let HandlerEvent::Audio(packet) = next_event(&mut event_rx).await else {
        panic!("expected audio event")
    };
    assert_eq!(packet.as_ref(), [1, 2, 3]);

    socket
        .send(ClientWsMessage::Text(
            json!({
                "type": "listen",
                "session_id": session_id,
                "state": "start",
                "mode": "auto"
            })
            .to_string()
            .into(),
        ))
        .await
        .expect("send listen start");
    assert!(matches!(
        next_event(&mut event_rx).await,
        HandlerEvent::Command(SessionCommand::CancelTurn)
    ));
    assert!(matches!(
        next_event(&mut event_rx).await,
        HandlerEvent::Command(SessionCommand::ResetAudio)
    ));

    socket
        .send(ClientWsMessage::Text(
            json!({"type": "abort", "session_id": session_id})
                .to_string()
                .into(),
        ))
        .await
        .expect("send abort");
    assert!(matches!(
        next_event(&mut event_rx).await,
        HandlerEvent::Command(SessionCommand::CancelTurn)
    ));
    let stop = socket
        .next()
        .await
        .expect("TTS stop frame")
        .expect("TTS stop read");
    let ClientWsMessage::Text(stop) = stop else {
        panic!("TTS stop must be text")
    };
    assert_eq!(
        serde_json::from_str::<Value>(&stop).expect("TTS stop JSON"),
        json!({"type": "tts", "session_id": session_id, "state": "stop"})
    );

    socket.close(None).await.expect("close client websocket");
    assert!(matches!(
        next_event(&mut event_rx).await,
        HandlerEvent::Disconnected
    ));
    shutdown.cancel();
    serve_task.await.expect("join test server");
}
