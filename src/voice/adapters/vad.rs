use std::{
    sync::{Arc, Mutex as StdMutex},
    time::Duration,
};

use async_trait::async_trait;
use bytes::Bytes;
use futures_util::{SinkExt, StreamExt};
use serde::Deserialize;
use tokio::{
    sync::{Mutex, RwLock, mpsc},
    time,
};
use tokio_tungstenite::{connect_async, tungstenite::Message};
use tokio_util::sync::CancellationToken;
use url::Url;

use crate::voice::{VadError, VadEvent, VoiceActivityDetector, VoiceActivityDetectorFactory};

const DEFAULT_DIAL_TIMEOUT: Duration = Duration::from_secs(2);
const DEFAULT_FEED_QUEUE_DEPTH: usize = 32;
const EVENT_QUEUE_DEPTH: usize = 8;

/// Query parameters and queue policy accepted by warble's Silero VAD shim.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SileroVadConfig {
    pub threshold: f64,
    pub min_silence_ms: u32,
    pub speech_pad_ms: u32,
    pub min_speech_ms: u32,
    pub dial_timeout: Duration,
    pub feed_queue_depth: usize,
}

impl Default for SileroVadConfig {
    fn default() -> Self {
        Self {
            threshold: 0.5,
            min_silence_ms: 600,
            speech_pad_ms: 30,
            min_speech_ms: 250,
            dial_timeout: DEFAULT_DIAL_TIMEOUT,
            feed_queue_depth: DEFAULT_FEED_QUEUE_DEPTH,
        }
    }
}

/// Factory for one lazy Silero WebSocket stream per connected device.
#[derive(Debug, Clone)]
pub struct SileroVadFactory {
    endpoint: String,
    config: SileroVadConfig,
}

impl SileroVadFactory {
    /// Validates and stores the VAD endpoint and query options.
    pub fn new(endpoint: impl AsRef<str>, config: SileroVadConfig) -> Result<Self, VadError> {
        if config.feed_queue_depth == 0 {
            return Err(VadError(
                "feed queue depth must be greater than zero".into(),
            ));
        }
        if !(0.0..=1.0).contains(&config.threshold) {
            return Err(VadError("threshold must be between 0 and 1".into()));
        }
        let endpoint = build_url(endpoint.as_ref(), config)?;
        Ok(Self { endpoint, config })
    }
}

impl VoiceActivityDetectorFactory for SileroVadFactory {
    fn detector(&self) -> Result<Arc<dyn VoiceActivityDetector>, VadError> {
        let (events_tx, events_rx) = mpsc::channel(EVENT_QUEUE_DEPTH);
        Ok(Arc::new(SileroVad {
            endpoint: self.endpoint.clone(),
            config: self.config,
            feed: RwLock::new(None),
            active: StdMutex::new(None),
            events_tx,
            events_rx: Mutex::new(events_rx),
        }))
    }
}

struct SileroVad {
    endpoint: String,
    config: SileroVadConfig,
    feed: RwLock<Option<mpsc::Sender<Bytes>>>,
    active: StdMutex<Option<CancellationToken>>,
    events_tx: mpsc::Sender<Result<VadEvent, VadError>>,
    events_rx: Mutex<mpsc::Receiver<Result<VadEvent, VadError>>>,
}

#[async_trait]
impl VoiceActivityDetector for SileroVad {
    async fn feed(&self, samples: &[i16], sample_rate: u32) -> Result<(), VadError> {
        if sample_rate != 16_000 {
            return Err(VadError(format!(
                "Silero VAD requires 16000 Hz PCM, received {sample_rate}"
            )));
        }
        if samples.is_empty() {
            return Ok(());
        }
        let sender = self
            .feed
            .read()
            .await
            .clone()
            .ok_or_else(|| VadError("VAD utterance has not been reset".into()))?;
        let bytes = samples
            .iter()
            .flat_map(|sample| sample.to_le_bytes())
            .collect::<Vec<_>>();
        sender
            .try_send(Bytes::from(bytes))
            .map_err(|error| VadError(format!("VAD feed queue unavailable: {error}")))
    }

    async fn next_event(&self) -> Result<VadEvent, VadError> {
        self.events_rx
            .lock()
            .await
            .recv()
            .await
            .ok_or_else(|| VadError("VAD event stream closed".into()))?
    }

    async fn reset(&self) -> Result<(), VadError> {
        let previous = self
            .active
            .lock()
            .map_err(|error| VadError(error.to_string()))?
            .take();
        if let Some(previous) = previous {
            previous.cancel();
        }
        *self.feed.write().await = None;
        let mut events = self.events_rx.lock().await;
        while events.try_recv().is_ok() {}
        drop(events);

        let connection = time::timeout(self.config.dial_timeout, connect_async(&self.endpoint))
            .await
            .map_err(|_| VadError("VAD connection timed out".into()))?
            .map_err(|error| VadError(format!("VAD connection failed: {error}")))?
            .0;
        let (feed_tx, feed_rx) = mpsc::channel(self.config.feed_queue_depth);
        let cancellation = CancellationToken::new();
        *self.feed.write().await = Some(feed_tx);
        *self
            .active
            .lock()
            .map_err(|error| VadError(error.to_string()))? = Some(cancellation.clone());
        tokio::spawn(run_vad_connection(
            connection,
            feed_rx,
            self.events_tx.clone(),
            cancellation,
        ));
        Ok(())
    }
}

impl Drop for SileroVad {
    fn drop(&mut self) {
        if let Ok(mut active) = self.active.lock()
            && let Some(cancellation) = active.take()
        {
            cancellation.cancel();
        }
    }
}

async fn run_vad_connection(
    mut connection: tokio_tungstenite::WebSocketStream<
        tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>,
    >,
    mut feed: mpsc::Receiver<Bytes>,
    events: mpsc::Sender<Result<VadEvent, VadError>>,
    cancellation: CancellationToken,
) {
    loop {
        tokio::select! {
            () = cancellation.cancelled() => {
                let _ = connection.close(None).await;
                return;
            }
            packet = feed.recv() => {
                let Some(packet) = packet else { return; };
                if let Err(error) = connection.send(Message::Binary(packet)).await {
                    send_vad_error(&events, &cancellation, error.to_string()).await;
                    return;
                }
            }
            incoming = connection.next() => {
                match incoming {
                    Some(Ok(Message::Text(text))) => {
                        if let Some(event) = parse_event(&text)
                            && events.send(Ok(event)).await.is_err()
                        {
                            return;
                        }
                    }
                    Some(Ok(Message::Ping(payload))) => {
                        if connection.send(Message::Pong(payload)).await.is_err() {
                            return;
                        }
                    }
                    Some(Ok(Message::Close(_))) | None => {
                        send_vad_error(&events, &cancellation, "VAD connection closed".into()).await;
                        return;
                    }
                    Some(Err(error)) => {
                        send_vad_error(&events, &cancellation, error.to_string()).await;
                        return;
                    }
                    Some(Ok(_)) => {}
                }
            }
        }
    }
}

async fn send_vad_error(
    events: &mpsc::Sender<Result<VadEvent, VadError>>,
    cancellation: &CancellationToken,
    message: String,
) {
    if !cancellation.is_cancelled() {
        let _ = events.send(Err(VadError(message))).await;
    }
}

#[derive(Deserialize)]
struct SileroEvent {
    event: String,
}

fn parse_event(text: &str) -> Option<VadEvent> {
    match serde_json::from_str::<SileroEvent>(text)
        .ok()?
        .event
        .as_str()
    {
        "speech_start" => Some(VadEvent::SpeechStart),
        "speech_end" => Some(VadEvent::SpeechEnd),
        _ => None,
    }
}

fn build_url(endpoint: &str, config: SileroVadConfig) -> Result<String, VadError> {
    let mut url = Url::parse(endpoint).map_err(|error| VadError(error.to_string()))?;
    if !matches!(url.scheme(), "ws" | "wss") {
        return Err(VadError("VAD endpoint must use ws or wss".into()));
    }
    let mut query = url.query_pairs_mut();
    query.append_pair("threshold", &format!("{:.2}", config.threshold));
    query.append_pair("min_silence_ms", &config.min_silence_ms.to_string());
    query.append_pair("speech_pad_ms", &config.speech_pad_ms.to_string());
    query.append_pair("min_speech_ms", &config.min_speech_ms.to_string());
    drop(query);
    Ok(url.into())
}

#[cfg(test)]
mod tests;
