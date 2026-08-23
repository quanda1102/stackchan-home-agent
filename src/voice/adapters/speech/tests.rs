use std::sync::Arc;

use axum::{
    Json, Router,
    body::{Body, Bytes},
    extract::{Path, State},
    http::{HeaderMap, Response, header},
    routing::post,
};
use serde_json::{Value, json};
use tokio::{net::TcpListener, sync::mpsc, time};

use super::*;

#[derive(Clone)]
struct TestState {
    whisper_requests: mpsc::UnboundedSender<(HeaderMap, Bytes)>,
    piper_requests: mpsc::UnboundedSender<(HeaderMap, Value)>,
    piper_wav: Arc<Vec<u8>>,
}

async fn whisper_handler(
    State(state): State<TestState>,
    headers: HeaderMap,
    body: Bytes,
) -> Json<Value> {
    let _ = state.whisper_requests.send((headers, body));
    Json(json!({"text": " hello stackchan "}))
}

async fn slow_whisper_handler(
    State(state): State<TestState>,
    headers: HeaderMap,
    body: Bytes,
) -> Json<Value> {
    let _ = state.whisper_requests.send((headers, body));
    time::sleep(Duration::from_secs(5)).await;
    Json(json!({"text": "stale transcript"}))
}

async fn piper_handler(
    State(state): State<TestState>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response<Body> {
    let _ = state.piper_requests.send((headers, body));
    Response::builder()
        .header(header::CONTENT_TYPE, "audio/wav")
        .body(Body::from(state.piper_wav.as_ref().clone()))
        .expect("valid Piper response")
}

async fn slow_piper_handler(
    State(state): State<TestState>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response<Body> {
    let _ = state.piper_requests.send((headers, body));
    let wav = Arc::clone(&state.piper_wav);
    let stream = async_stream::stream! {
        yield Ok::<Bytes, std::io::Error>(Bytes::copy_from_slice(&wav[..12]));
        time::sleep(Duration::from_secs(5)).await;
        yield Ok(Bytes::copy_from_slice(&wav[12..]));
    };
    Response::builder()
        .header(header::CONTENT_TYPE, "audio/wav")
        .body(Body::from_stream(stream))
        .expect("valid slow Piper response")
}

async fn cancel_piper_handler(Path(job_id): Path<String>) -> Json<Value> {
    Json(json!({
        "job_id": job_id,
        "state": "cancelled",
        "resource_reclaimed": true,
        "cancel_latency_ms": 12,
        "worker_generation": 7
    }))
}

#[test]
fn wav_round_trip_preserves_pcm_and_rate() {
    let samples = vec![i16::MIN, -10, 0, 10, i16::MAX];
    let wav = encode_wav_mono16(&samples, 16_000).expect("encode WAV");
    let (decoded, rate) = decode_wav_mono16(&wav).expect("decode WAV");
    assert_eq!(decoded, samples);
    assert_eq!(rate, 16_000);
}

#[test]
fn rejects_stereo_wav() {
    let mut wav = encode_wav_mono16(&[1, 2], 16_000).expect("encode WAV");
    wav[22..24].copy_from_slice(&2_u16.to_le_bytes());
    assert!(decode_wav_mono16(&wav).is_err());
}

#[tokio::test]
async fn clients_match_warble_http_contracts() {
    let piper_samples = vec![10, 20, 30];
    let piper_wav = encode_wav_mono16(&piper_samples, 22_050).expect("encode Piper WAV");
    let (whisper_tx, mut whisper_rx) = mpsc::unbounded_channel();
    let (piper_tx, mut piper_rx) = mpsc::unbounded_channel();
    let state = TestState {
        whisper_requests: whisper_tx,
        piper_requests: piper_tx,
        piper_wav: Arc::new(piper_wav),
    };
    let router = Router::new()
        .route("/inference", post(whisper_handler))
        .route("/v1/audio/speech", post(piper_handler))
        .with_state(state);
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind speech test server");
    let address = listener.local_addr().expect("speech test address");
    let shutdown = CancellationToken::new();
    let serve_shutdown = shutdown.clone();
    let serve_task = tokio::spawn(async move {
        axum::serve(listener, router)
            .with_graceful_shutdown(serve_shutdown.cancelled_owned())
            .await
            .expect("serve speech test endpoints");
    });

    let recognizer = WhisperSpeechRecognizer::new(format!("http://{address}/inference"))
        .expect("valid Whisper URL");
    let asr_context = SpeechJobContext::recognition("session-1", "turn-1");
    let transcript = recognizer
        .transcribe(
            asr_context.clone(),
            vec![1, -1],
            16_000,
            CancellationToken::new(),
        )
        .await
        .expect("Whisper response");
    assert_eq!(transcript, "hello stackchan");
    let (headers, body) = time::timeout(Duration::from_secs(1), whisper_rx.recv())
        .await
        .expect("Whisper request timeout")
        .expect("Whisper request channel open");
    assert!(
        headers[header::CONTENT_TYPE]
            .to_str()
            .expect("multipart content type")
            .starts_with("multipart/form-data; boundary=")
    );
    assert!(
        body.windows(b"audio.wav".len())
            .any(|part| part == b"audio.wav")
    );
    assert!(
        body.windows(b"whisper-1".len())
            .any(|part| part == b"whisper-1")
    );
    assert!(body.windows(4).any(|part| part == b"RIFF"));
    assert_speech_headers(&headers, &asr_context);

    let synthesizer = PiperSpeechSynthesizer::new(
        format!("http://{address}/v1/audio/speech"),
        Some("en_US-lessac-medium".into()),
    )
    .expect("valid Piper URL");
    let tts_context = SpeechJobContext::synthesis("session-1", "turn-1", 1);
    let audio = synthesizer
        .synthesize(
            tts_context.clone(),
            "Hello there.".into(),
            CancellationToken::new(),
        )
        .await
        .expect("Piper response");
    assert_eq!(audio.samples, piper_samples);
    assert_eq!(audio.sample_rate, 22_050);
    let (headers, request) = time::timeout(Duration::from_secs(1), piper_rx.recv())
        .await
        .expect("Piper request timeout")
        .expect("Piper request channel open");
    assert_eq!(
        request,
        json!({"input": "Hello there.", "voice": "en_US-lessac-medium"})
    );
    assert_speech_headers(&headers, &tts_context);

    shutdown.cancel();
    serve_task.await.expect("join speech test server");
}

#[tokio::test]
async fn piper_body_read_stops_promptly_after_cancellation() {
    let piper_wav = encode_wav_mono16(&[10, 20, 30], 22_050).expect("encode Piper WAV");
    let (whisper_tx, _whisper_rx) = mpsc::unbounded_channel();
    let (piper_tx, mut piper_rx) = mpsc::unbounded_channel();
    let state = TestState {
        whisper_requests: whisper_tx,
        piper_requests: piper_tx,
        piper_wav: Arc::new(piper_wav),
    };
    let router = Router::new()
        .route("/v1/audio/speech", post(slow_piper_handler))
        .route(
            "/v1/jobs/{*job_id}",
            axum::routing::delete(cancel_piper_handler),
        )
        .with_state(state);
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind slow speech test server");
    let address = listener.local_addr().expect("slow speech test address");
    let server_shutdown = CancellationToken::new();
    let serve_shutdown = server_shutdown.clone();
    let serve_task = tokio::spawn(async move {
        axum::serve(listener, router)
            .with_graceful_shutdown(serve_shutdown.cancelled_owned())
            .await
            .expect("serve slow speech endpoint");
    });

    let synthesizer = PiperSpeechSynthesizer::new(
        format!("http://{address}/v1/audio/speech"),
        Some("en_US-lessac-medium".into()),
    )
    .expect("valid Piper URL");
    let cancellation = CancellationToken::new();
    let request_cancellation = cancellation.clone();
    let request = tokio::spawn(async move {
        synthesizer
            .synthesize(
                SpeechJobContext::synthesis("session-1", "turn-1", 1),
                "A deliberately slow sentence.".into(),
                request_cancellation,
            )
            .await
    });
    time::timeout(Duration::from_secs(1), piper_rx.recv())
        .await
        .expect("Piper request timeout")
        .expect("Piper request channel open");
    cancellation.cancel();

    let error = time::timeout(Duration::from_millis(250), request)
        .await
        .expect("cancelled Piper body read remained active")
        .expect("join cancelled Piper request")
        .expect_err("cancelled Piper request must fail");
    assert_eq!(error.0, "request cancelled");

    server_shutdown.cancel();
    serve_task.await.expect("join slow speech test server");
}

#[tokio::test]
async fn whisper_request_confirms_remote_reclamation_after_cancellation() {
    let (whisper_tx, mut whisper_rx) = mpsc::unbounded_channel();
    let (piper_tx, _piper_rx) = mpsc::unbounded_channel();
    let state = TestState {
        whisper_requests: whisper_tx,
        piper_requests: piper_tx,
        piper_wav: Arc::new(Vec::new()),
    };
    let router = Router::new()
        .route("/inference", post(slow_whisper_handler))
        .route(
            "/v1/jobs/{*job_id}",
            axum::routing::delete(cancel_piper_handler),
        )
        .with_state(state);
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind slow Whisper test server");
    let address = listener.local_addr().expect("slow Whisper test address");
    let server_shutdown = CancellationToken::new();
    let serve_shutdown = server_shutdown.clone();
    let serve_task = tokio::spawn(async move {
        axum::serve(listener, router)
            .with_graceful_shutdown(serve_shutdown.cancelled_owned())
            .await
            .expect("serve slow Whisper endpoint");
    });

    let recognizer = WhisperSpeechRecognizer::new(format!("http://{address}/inference"))
        .expect("valid Whisper URL");
    let cancellation = CancellationToken::new();
    let request_cancellation = cancellation.clone();
    let request = tokio::spawn(async move {
        recognizer
            .transcribe(
                SpeechJobContext::recognition("session-1", "turn-1"),
                vec![1, 2, 3],
                16_000,
                request_cancellation,
            )
            .await
    });
    time::timeout(Duration::from_secs(1), whisper_rx.recv())
        .await
        .expect("Whisper request timeout")
        .expect("Whisper request channel open");
    cancellation.cancel();

    let error = time::timeout(Duration::from_millis(250), request)
        .await
        .expect("cancelled Whisper request remained active")
        .expect("join cancelled Whisper request")
        .expect_err("cancelled Whisper request must fail");
    assert_eq!(error.0, "request cancelled");

    server_shutdown.cancel();
    serve_task.await.expect("join slow Whisper test server");
}

fn assert_speech_headers(headers: &HeaderMap, context: &SpeechJobContext) {
    assert_eq!(headers[SESSION_ID_HEADER], context.session_id);
    assert_eq!(headers[TURN_ID_HEADER], context.turn_id);
    assert_eq!(headers[JOB_ID_HEADER], context.job_id);
}
