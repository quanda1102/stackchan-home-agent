use std::{sync::Arc, time::Duration};

use agentrs::transport::xiaozhi::{
    OTA_PATH, SessionHandler, WS_PATH, XiaozhiServer, XiaozhiServerConfig,
};
use anyhow::{Context, Result, bail};
use axum::{
    Json, Router,
    body::{Body, Bytes},
    extract::State,
    http::{HeaderMap, HeaderValue, Response, header},
    routing::post,
};
use futures_util::{SinkExt, StreamExt};
use serde_json::{Value, json};
use tokio::{
    net::{TcpListener, TcpStream},
    sync::{Mutex, mpsc},
    task::JoinHandle,
    time,
};
use tokio_tungstenite::{
    MaybeTlsStream, WebSocketStream, connect_async,
    tungstenite::{Message, client::IntoClientRequest},
};
use tokio_util::sync::CancellationToken;

const DEVICE_ID: &str = "aa:bb:cc:dd:ee:ff";
const CLIENT_ID: &str = "integration-client";

#[derive(Clone)]
struct MockServiceState {
    asr_delay: Duration,
    first_model_delay: Duration,
    model_step: Arc<Mutex<usize>>,
    model_requests: mpsc::UnboundedSender<Value>,
    whisper_requests: mpsc::UnboundedSender<(HeaderMap, Bytes)>,
    piper_requests: mpsc::UnboundedSender<(HeaderMap, Value)>,
    piper_wav: Arc<Vec<u8>>,
}

pub struct MockServiceEvents {
    pub model_requests: mpsc::UnboundedReceiver<Value>,
    pub whisper_requests: mpsc::UnboundedReceiver<(HeaderMap, Bytes)>,
    pub piper_requests: mpsc::UnboundedReceiver<(HeaderMap, Value)>,
}

pub struct MockServices {
    pub base_url: String,
    shutdown: CancellationToken,
    task: JoinHandle<Result<(), std::io::Error>>,
}

impl MockServices {
    pub async fn close(self) -> Result<()> {
        self.shutdown.cancel();
        self.task.await.context("join mock service task")??;
        Ok(())
    }
}

pub async fn spawn_mock_services_with_delays(
    asr_delay: Duration,
    first_model_delay: Duration,
) -> Result<(MockServices, MockServiceEvents)> {
    let (model_tx, model_rx) = mpsc::unbounded_channel();
    let (whisper_tx, whisper_rx) = mpsc::unbounded_channel();
    let (piper_tx, piper_rx) = mpsc::unbounded_channel();
    let state = MockServiceState {
        asr_delay,
        first_model_delay,
        model_step: Arc::new(Mutex::new(0)),
        model_requests: model_tx,
        whisper_requests: whisper_tx,
        piper_requests: piper_tx,
        piper_wav: Arc::new(encode_wav_mono16(&vec![120; 1_440], 24_000)),
    };
    let router = Router::new()
        .route("/inference", post(whisper_handler))
        .route("/v1/audio/speech", post(piper_handler))
        .route("/v1/chat/completions", post(model_handler))
        .with_state(state);
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .context("bind mock service listener")?;
    let address = listener.local_addr().context("read mock service address")?;
    let shutdown = CancellationToken::new();
    let serve_shutdown = shutdown.clone();
    let task = tokio::spawn(async move {
        axum::serve(listener, router)
            .with_graceful_shutdown(serve_shutdown.cancelled_owned())
            .await
    });
    Ok((
        MockServices {
            base_url: format!("http://{address}"),
            shutdown,
            task,
        },
        MockServiceEvents {
            model_requests: model_rx,
            whisper_requests: whisper_rx,
            piper_requests: piper_rx,
        },
    ))
}

async fn whisper_handler(
    State(state): State<MockServiceState>,
    headers: HeaderMap,
    body: Bytes,
) -> Json<Value> {
    let _ = state.whisper_requests.send((headers, body));
    time::sleep(state.asr_delay).await;
    Json(json!({"text": "inspect the pipeline"}))
}

async fn piper_handler(
    State(state): State<MockServiceState>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response<Body> {
    let _ = state.piper_requests.send((headers, body));
    Response::builder()
        .header(header::CONTENT_TYPE, "audio/wav")
        .body(Body::from(state.piper_wav.as_ref().clone()))
        .expect("static Piper response is valid")
}

async fn model_handler(
    State(state): State<MockServiceState>,
    Json(body): Json<Value>,
) -> Response<Body> {
    let _ = state.model_requests.send(body);
    let mut step = state.model_step.lock().await;
    if *step == 0 {
        time::sleep(state.first_model_delay).await;
    }
    let response = match *step {
        0 => tool_call_stream(
            Some("private planning text that must never reach TTS"),
            "call_echo",
            "echo_probe",
            r#"{"value":"probe"}"#,
        ),
        1 => tool_call_stream(None, "call_finalize", "finalize_answer", "{}"),
        2 => text_stream(&["[happy]Pipeline ", "works."]),
        unexpected => format!(
            "data: {}\n\ndata: [DONE]\n\n",
            json!({"error": {"message": format!("unexpected model request {unexpected}")}})
        ),
    };
    *step += 1;
    Response::builder()
        .header(header::CONTENT_TYPE, "text/event-stream")
        .body(Body::from(response))
        .expect("static model response is valid")
}

fn tool_call_stream(content: Option<&str>, id: &str, name: &str, arguments: &str) -> String {
    let first = json!({
        "choices": [{
            "delta": {
                "content": content,
                "tool_calls": [{
                    "index": 0,
                    "id": id,
                    "function": {"name": name, "arguments": arguments}
                }]
            },
            "finish_reason": null
        }]
    });
    let finished = json!({
        "choices": [{"delta": {}, "finish_reason": "tool_calls"}]
    });
    format!("data: {first}\n\ndata: {finished}\n\ndata: [DONE]\n\n")
}

fn text_stream(deltas: &[&str]) -> String {
    let mut response = String::new();
    for delta in deltas {
        let chunk = json!({
            "choices": [{"delta": {"content": delta}, "finish_reason": null}]
        });
        response.push_str(&format!("data: {chunk}\n\n"));
    }
    response.push_str(&format!(
        "data: {}\n\ndata: [DONE]\n\n",
        json!({"choices": [{"delta": {}, "finish_reason": "stop"}]})
    ));
    response
}

fn encode_wav_mono16(samples: &[i16], sample_rate: u32) -> Vec<u8> {
    let data_len = samples.len().saturating_mul(2) as u32;
    let mut wav = Vec::with_capacity(44 + data_len as usize);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36_u32.saturating_add(data_len)).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16_u32.to_le_bytes());
    wav.extend_from_slice(&1_u16.to_le_bytes());
    wav.extend_from_slice(&1_u16.to_le_bytes());
    wav.extend_from_slice(&sample_rate.to_le_bytes());
    wav.extend_from_slice(&sample_rate.saturating_mul(2).to_le_bytes());
    wav.extend_from_slice(&2_u16.to_le_bytes());
    wav.extend_from_slice(&16_u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_len.to_le_bytes());
    for sample in samples {
        wav.extend_from_slice(&sample.to_le_bytes());
    }
    wav
}

pub struct VoiceServer {
    pub ota_url: String,
    shutdown: CancellationToken,
    task: JoinHandle<Result<(), std::io::Error>>,
}

impl VoiceServer {
    pub async fn spawn(handler: Arc<dyn SessionHandler>) -> Result<Self> {
        let ota_listener = TcpListener::bind("127.0.0.1:0")
            .await
            .context("bind OTA integration listener")?;
        let websocket_listener = TcpListener::bind("127.0.0.1:0")
            .await
            .context("bind voice integration listener")?;
        let ota_address = ota_listener
            .local_addr()
            .context("read OTA listener address")?;
        let websocket_address = websocket_listener
            .local_addr()
            .context("read voice listener address")?;
        let websocket_url = format!("ws://{websocket_address}{WS_PATH}");
        let config =
            XiaozhiServerConfig::new(ota_address, websocket_address, &websocket_url, 7 * 60)?;
        let server = XiaozhiServer::new(config, handler);
        let ota_router = server.ota_router();
        let websocket_router = server.websocket_router();
        let shutdown = CancellationToken::new();
        let serve_shutdown = shutdown.clone();
        let task = tokio::spawn(async move {
            let ota = axum::serve(ota_listener, ota_router)
                .with_graceful_shutdown(serve_shutdown.clone().cancelled_owned());
            let websocket = axum::serve(websocket_listener, websocket_router)
                .with_graceful_shutdown(serve_shutdown.cancelled_owned());
            tokio::try_join!(ota, websocket)?;
            Ok(())
        });
        Ok(Self {
            ota_url: format!("http://{ota_address}{OTA_PATH}"),
            shutdown,
            task,
        })
    }

    pub async fn close(self) -> Result<()> {
        self.shutdown.cancel();
        self.task.await.context("join voice server task")??;
        Ok(())
    }
}

#[derive(Debug)]
pub enum DeviceEvent {
    Text(Value),
    Audio(Vec<u8>),
}

pub struct FakeStackChan {
    socket: WebSocketStream<MaybeTlsStream<TcpStream>>,
    pub session_id: String,
}

impl FakeStackChan {
    pub async fn bootstrap_and_connect(ota_url: &str) -> Result<Self> {
        let response = reqwest::Client::new()
            .post(ota_url)
            .header("device-id", DEVICE_ID)
            .header("client-id", CLIENT_ID)
            .header("device-version", "integration-firmware")
            .json(&json!({"application": {"version": "ignored-fallback"}}))
            .send()
            .await
            .context("request OTA bootstrap")?
            .error_for_status()
            .context("OTA bootstrap status")?
            .json::<Value>()
            .await
            .context("decode OTA bootstrap")?;
        ensure_ota_contract(&response)?;
        let websocket_url = response["websocket"]["url"]
            .as_str()
            .context("OTA response omitted websocket.url")?;
        Self::connect(websocket_url).await
    }

    pub async fn connect(websocket_url: &str) -> Result<Self> {
        let mut request = websocket_url
            .into_client_request()
            .context("build StackChan websocket request")?;
        let headers = request.headers_mut();
        headers.insert("protocol-version", HeaderValue::from_static("1"));
        headers.insert("device-id", HeaderValue::from_static(DEVICE_ID));
        headers.insert("client-id", HeaderValue::from_static(CLIENT_ID));
        let (mut socket, _) = connect_async(request)
            .await
            .context("connect fake StackChan")?;
        socket
            .send(Message::Text(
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
            .context("send StackChan hello")?;
        let hello = next_message(&mut socket).await?;
        let Message::Text(hello) = hello else {
            bail!("server hello was not a text frame")
        };
        let hello: Value = serde_json::from_str(&hello).context("decode server hello")?;
        let session_id = hello["session_id"]
            .as_str()
            .context("server hello omitted session_id")?
            .to_owned();
        Ok(Self { socket, session_id })
    }

    pub async fn send_turn(&mut self, opus_packet: Vec<u8>) -> Result<()> {
        self.send_control(json!({
            "type": "listen",
            "session_id": self.session_id,
            "state": "start",
            "mode": "auto"
        }))
        .await?;
        self.socket
            .send(Message::Binary(opus_packet.into()))
            .await
            .context("send StackChan Opus packet")?;
        self.send_control(json!({
            "type": "listen",
            "session_id": self.session_id,
            "state": "stop"
        }))
        .await
    }

    pub async fn collect_until_tts_stop(&mut self) -> Result<Vec<DeviceEvent>> {
        let mut events = Vec::new();
        loop {
            let frame = next_message(&mut self.socket).await?;
            match frame {
                Message::Text(text) => {
                    let value: Value =
                        serde_json::from_str(&text).context("decode device event")?;
                    let stopped = value["type"] == "tts" && value["state"] == "stop";
                    events.push(DeviceEvent::Text(value));
                    if stopped {
                        return Ok(events);
                    }
                }
                Message::Binary(packet) => events.push(DeviceEvent::Audio(packet.to_vec())),
                Message::Close(frame) => bail!("voice server closed early: {frame:?}"),
                _ => {}
            }
        }
    }

    pub async fn abort(&mut self) -> Result<()> {
        self.send_control(json!({
            "type": "abort",
            "session_id": self.session_id
        }))
        .await
    }

    pub async fn close(mut self) -> Result<()> {
        self.socket.close(None).await.context("close StackChan")
    }

    async fn send_control(&mut self, value: Value) -> Result<()> {
        self.socket
            .send(Message::Text(value.to_string().into()))
            .await
            .context("send StackChan control frame")
    }
}

fn ensure_ota_contract(response: &Value) -> Result<()> {
    if response["firmware"]["version"] != "integration-firmware" {
        bail!("OTA response did not preserve the device firmware version")
    }
    if response["firmware"]["url"] != "" {
        bail!("OTA response unexpectedly requested a firmware upgrade")
    }
    if response["server_time"]["timezone_offset"] != 420 {
        bail!("OTA response used the wrong timezone offset")
    }
    Ok(())
}

async fn next_message(socket: &mut WebSocketStream<MaybeTlsStream<TcpStream>>) -> Result<Message> {
    time::timeout(Duration::from_secs(3), socket.next())
        .await
        .context("websocket frame timeout")?
        .context("websocket closed")?
        .context("read websocket frame")
}

pub async fn next_event<T>(receiver: &mut mpsc::UnboundedReceiver<T>) -> Result<T> {
    time::timeout(Duration::from_secs(3), receiver.recv())
        .await
        .context("mock service event timeout")?
        .context("mock service event channel closed")
}

pub fn encode_upstream_opus() -> Result<Vec<u8>> {
    let mut encoder = opus::Encoder::new(16_000, opus::Channels::Mono, opus::Application::Voip)
        .context("create upstream Opus encoder")?;
    encoder
        .encode_vec(&vec![200; 960], 4_000)
        .context("encode upstream Opus frame")
}

pub fn has_text_event(events: &[DeviceEvent], expected: &Value) -> bool {
    events
        .iter()
        .any(|event| matches!(event, DeviceEvent::Text(value) if value == expected))
}

pub fn text_events(events: &[DeviceEvent]) -> impl Iterator<Item = &Value> {
    events.iter().filter_map(|event| match event {
        DeviceEvent::Text(value) => Some(value),
        DeviceEvent::Audio(_) => None,
    })
}
