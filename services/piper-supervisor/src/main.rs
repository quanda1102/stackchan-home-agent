mod contract;
mod supervisor;

use std::{net::SocketAddr, sync::Arc};

use agentrs::observability::{LogFormat, LoggingConfig};
use anyhow::{Context, Result};
use axum::{
    Json, Router,
    extract::{Path, State},
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use serde_json::json;
use tokio::net::TcpListener;

use contract::{JobResponse, SpeechRequest};
use supervisor::{PiperSupervisor, SupervisorConfig, SupervisorError};

const SERVICE_NAME: &str = "agentrs-piper";

#[tokio::main]
async fn main() -> Result<()> {
    agentrs::observability::init(&LoggingConfig {
        format: LogFormat::Json,
        filter: std::env::var("PIPER_LOG_LEVEL").unwrap_or_else(|_| "info".into()),
    })?;
    let supervisor = PiperSupervisor::start(SupervisorConfig::from_env()?).await?;
    let router = Router::new()
        .route("/health", get(health))
        .route("/v1/audio/speech", post(speech))
        .route("/v1/jobs/{*job_id}", get(inspect_job).delete(cancel_job))
        .with_state(Arc::clone(&supervisor));
    let address = std::env::var("PIPER_BIND_ADDRESS")
        .unwrap_or_else(|_| "0.0.0.0:8001".into())
        .parse::<SocketAddr>()
        .context("parse PIPER_BIND_ADDRESS")?;
    let listener = TcpListener::bind(address).await?;
    tracing::info!(
        service = SERVICE_NAME,
        component = "tts.supervisor",
        event = "tts.listener_bound",
        outcome = "ok",
        address = %address,
        "Piper supervisor listener bound"
    );
    axum::serve(listener, router)
        .with_graceful_shutdown(shutdown_signal())
        .await?;
    supervisor.shutdown().await;
    Ok(())
}

async fn health(State(supervisor): State<Arc<PiperSupervisor>>) -> Response {
    let ready = supervisor.ready_count();
    let configured = supervisor.worker_count();
    let status = if ready == configured {
        "ok"
    } else {
        "degraded"
    };
    let code = if ready > 0 {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    };
    (
        code,
        Json(json!({
            "status": status,
            "ready_workers": ready,
            "configured_workers": configured,
        })),
    )
        .into_response()
}

async fn inspect_job(
    State(supervisor): State<Arc<PiperSupervisor>>,
    Path(job_id): Path<String>,
) -> Result<Json<JobResponse>, ApiError> {
    Ok(Json(supervisor.inspect(&job_id).await?))
}

async fn cancel_job(
    State(supervisor): State<Arc<PiperSupervisor>>,
    Path(job_id): Path<String>,
) -> Result<Json<JobResponse>, ApiError> {
    Ok(Json(supervisor.cancel(&job_id, "explicit_request").await?))
}

async fn speech(
    State(supervisor): State<Arc<PiperSupervisor>>,
    headers: HeaderMap,
    Json(input): Json<SpeechRequest>,
) -> Result<Response, ApiError> {
    if input.input.trim().is_empty() {
        return Ok(([("content-type", "audio/wav")], silent_wav()).into_response());
    }
    let session_id = header(&headers, "x-agentrs-session-id").unwrap_or("unknown");
    let turn_id = header(&headers, "x-agentrs-turn-id").unwrap_or("unknown");
    let job_id = header(&headers, "x-agentrs-job-id")
        .map(str::to_owned)
        .unwrap_or_else(|| format!("tts:compat:{}", uuid::Uuid::new_v4()));
    let audio = supervisor
        .synthesize(
            job_id,
            session_id.to_owned(),
            turn_id.to_owned(),
            input.input,
            input.voice,
        )
        .await?;
    Ok(([("content-type", "audio/wav")], audio).into_response())
}

fn header<'a>(headers: &'a HeaderMap, name: &str) -> Option<&'a str> {
    headers.get(name).and_then(|value| value.to_str().ok())
}

fn silent_wav() -> Vec<u8> {
    let sample_rate = 22_050_u32;
    let samples = sample_rate / 20;
    let data_len = samples * 2;
    let mut wav = Vec::with_capacity(44 + data_len as usize);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data_len).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16_u32.to_le_bytes());
    wav.extend_from_slice(&1_u16.to_le_bytes());
    wav.extend_from_slice(&1_u16.to_le_bytes());
    wav.extend_from_slice(&sample_rate.to_le_bytes());
    wav.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    wav.extend_from_slice(&2_u16.to_le_bytes());
    wav.extend_from_slice(&16_u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_len.to_le_bytes());
    wav.resize(44 + data_len as usize, 0);
    wav
}

async fn shutdown_signal() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};

        let mut terminate = match signal(SignalKind::terminate()) {
            Ok(signal) => signal,
            Err(_) => {
                let _ = tokio::signal::ctrl_c().await;
                return;
            }
        };
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {}
            _ = terminate.recv() => {}
        }
    }
    #[cfg(not(unix))]
    let _ = tokio::signal::ctrl_c().await;
}

struct ApiError {
    status: StatusCode,
    message: String,
}

impl From<SupervisorError> for ApiError {
    fn from(error: SupervisorError) -> Self {
        let status = match error {
            SupervisorError::JobNotFound(_) => StatusCode::NOT_FOUND,
            SupervisorError::DuplicateJob(_) => StatusCode::CONFLICT,
            SupervisorError::Cancelled => StatusCode::CONFLICT,
            SupervisorError::QueueFull => StatusCode::TOO_MANY_REQUESTS,
            _ => StatusCode::INTERNAL_SERVER_ERROR,
        };
        Self {
            status,
            message: error.to_string(),
        }
    }
}

impl From<serde_json::Error> for ApiError {
    fn from(error: serde_json::Error) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            message: error.to_string(),
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.status, Json(json!({"error": self.message}))).into_response()
    }
}
